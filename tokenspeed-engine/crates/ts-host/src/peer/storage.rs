// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Startup adapter for the optional prepared L3 source broker.

use parking_lot::Mutex;
use pyo3::prelude::*;
use serde_json::Value;
use std::{path::Path, sync::Arc, time::Duration};
use ts_control::peer::{storage as source, storage_servicer, wire::Stamp, PeerSettings};
use ts_scheduler::Scheduler;

pub(super) struct Settings {
    knobs: Value,
    l3: ts_l3::Settings,
    grain: i32,
}

fn prepare_timeout_us(knobs: &Value) -> Result<i64, String> {
    knobs["rpc_timeout_ms"]
        .as_u64()
        .filter(|&ms| ms > 0 && ms <= 10_000)
        .map(|ms| (ms * 1000) as i64)
        .ok_or_else(|| "direct L3 RPC timeout must be 1..10000ms".into())
}

/// Optional reader quotas; providers still enforce their physical arena limits.
fn source_limit(knobs: &Value, key: &str) -> Result<u64, String> {
    match &knobs[key] {
        Value::Null => Ok(u64::MAX),
        value => value
            .as_u64()
            .filter(|&n| n > 0)
            .ok_or_else(|| format!("invalid direct L3 {key}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{prepare_timeout_us, source_limit};
    use serde_json::json;

    #[test]
    fn preparation_uses_the_existing_rpc_budget() {
        assert_eq!(
            prepare_timeout_us(&json!({"rpc_timeout_ms": 2000})),
            Ok(2_000_000)
        );
        for value in [json!(0), json!(-1), json!(true), json!(10001)] {
            assert!(prepare_timeout_us(&json!({"rpc_timeout_ms": value})).is_err());
        }
    }

    #[test]
    fn optional_source_quota_preserves_explicit_limits() {
        assert_eq!(source_limit(&json!({"bytes": null}), "bytes"), Ok(u64::MAX));
        assert_eq!(
            source_limit(&json!({"bytes": 2_147_483_648u64}), "bytes"),
            Ok(2_147_483_648)
        );
        for value in [json!(0), json!(-1), json!(true), json!("unlimited")] {
            assert!(source_limit(&json!({"bytes": value}), "bytes").is_err());
        }
    }
}
impl Settings {
    pub(super) fn prepare_timeout_us(&self) -> Result<i64, String> {
        prepare_timeout_us(&self.knobs)
    }

    pub(super) fn from_python(value: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if value.is_none() {
            return Ok(None);
        }
        let raw: String = value.getattr("config")?.extract()?;
        Ok(Some(Self {
            knobs: serde_json::from_str(&raw)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?,
            l3: ts_l3::Settings::from_python(&value.getattr("l3")?)?,
            grain: value.getattr("prefix_granularity")?.extract()?,
        }))
    }

    pub(super) fn start(
        self,
        peer: &PeerSettings,
        members: usize,
        scheduler: Arc<Mutex<Scheduler>>,
        registered: Option<Arc<ts_control::peer::registered::Replica>>,
        catalog: Option<ts_control::peer::catalog::Catalog>,
    ) -> Result<storage_servicer::Service, String> {
        let number = |key: &str| {
            self.knobs[key]
                .as_u64()
                .ok_or_else(|| format!("invalid direct L3 {key}"))
        };
        let string = |key: &str| {
            self.knobs[key]
                .as_str()
                .map(str::to_owned)
                .ok_or_else(|| format!("invalid direct L3 {key}"))
        };
        let master = string("master")?;
        let tenant = string("tenant")?;
        match &self.l3.store {
            ts_l3::settings::StoreSettings::Mooncake { setup, .. }
                if setup.master_server_address == master && setup.tenant_id == tenant => {}
            _ => {
                return Err(
                    "direct L3 reader and PUT executor must share master and tenant".into(),
                );
            }
        }
        if self.grain <= 0 {
            return Err("direct peer landing needs a positive grain".into());
        }
        if self.l3.layout.groups.iter().any(|g| g.shard_count != 1) && registered.is_none() {
            return Err("sharded direct L3 requires the registered cache layout".into());
        }
        if let Some(layout) = &registered {
            if layout.members.len() != members
                || layout.contract.group_specs.len() != self.l3.layout.groups.len()
                || layout
                    .contract
                    .group_specs
                    .iter()
                    .zip(&self.l3.layout.groups)
                    .any(|(spec, group)| spec.shard_count != group.shard_count as i64)
            {
                return Err("direct L3 and registered Peer cache layouts disagree".into());
            }
        }
        let source_budget_bytes = source_limit(&self.knobs, "source_budget_bytes")?;
        let limits = source::Limits {
            max_query_keys: number("max_query_keys")? as usize,
            max_candidates: number("max_candidates")? as usize,
            max_prepare_bytes: source_limit(&self.knobs, "max_prepare_bytes")?
                .min(source_budget_bytes),
            max_source_batch_bytes: if self.knobs["max_source_batch_bytes"].is_null() {
                0
            } else {
                number("max_source_batch_bytes")?
            },
            max_source_batches: if self.knobs["max_source_batches"].is_null() {
                usize::MAX
            } else {
                usize::try_from(number("max_source_batches")?).map_err(|e| e.to_string())?
            },
        };
        let max_restore =
            i32::try_from(number("max_restore_tokens")?).map_err(|e| e.to_string())?;
        let layouts: Vec<_> = (0..members)
            .map(|rank| {
                let mut layout = self.l3.layout.clone();
                layout.tp_rank = rank;
                layout.owner_rank = rank
                    % layout
                        .groups
                        .iter()
                        .map(|g| g.shard_count)
                        .max()
                        .unwrap_or(1);
                layout
            })
            .collect();
        tracing::info!(
            members,
            page_size = self.grain,
            groups = ?self.l3.layout.groups,
            "L3 lookup source geometry"
        );
        let namespace = self.l3.namespace.clone();
        let grain = self.grain;
        let local_scheduler = scheduler.clone();
        let local_prefix: storage_servicer::LocalPrefix = Arc::new(move |prompt| {
            local_scheduler
                .lock()
                .local_prefix_tokens_from_hashes(
                    &prompt.tokens,
                    &prompt.prefix_hashes,
                    prompt.max_tokens,
                )
                .map_err(|error| source::Error(error.to_string()))
        });
        let context = source::LookupContext {
            scheduler,
            layouts,
            registered,
            catalog,
            grain,
            max_restore,
            limits,
        };
        let planner: storage_servicer::Planner = Arc::new(move |prompt, weight_version, reused| {
            let prefix = ts_l3::keys::key_prefix(
                &namespace.deployment_id,
                weight_version,
                if namespace.has_draft {
                    weight_version
                } else {
                    ""
                },
            );
            context.plan(prompt, weight_version, &prefix, reused)
        });

        let name = format!("l3@{}", peer.name);
        let settings = storage_servicer::Settings {
            stamp: Stamp {
                name: name.clone(),
                incarnation: peer.incarnation,
                identity: format!("{}/{}", peer.deployment_id, peer.weight_version),
            },
            weight_version: self.l3.weight_version.clone(),
            members,
            limits,
            max_records: number("max_records")? as usize,
            query_workers: number("query_workers")? as usize,
            query_timeout: Duration::from_millis(number("query_timeout_ms")?),
            min_extra_tokens: i32::try_from(number("min_fetch_tokens")?)
                .map_err(|e| e.to_string())?,
            record_lifetime: Duration::from_millis(number("record_lifetime_ms")?),
        };
        let backend = source::Mooncake {
            client: ts_mooncake::offload::Client::load(Path::new(&string("library")?))
                .map_err(|e| e.to_string())?,
            master,
            tenant,
            timeout: Duration::from_millis(number("rpc_timeout_ms")?),
        };
        let budget = source::SourceBudget::new(source_budget_bytes).map_err(|e| e.to_string())?;
        let service =
            storage_servicer::Service::start(settings, planner, local_prefix, backend, budget)
                .map_err(|e| e.to_string())?;
        tracing::info!(
            endpoint = name,
            max_restore_tokens = max_restore,
            "direct L3 source broker up"
        );
        Ok(service)
    }
}
