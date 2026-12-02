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

//! Long-context complete and sparse checkpoint matching using the real scheduler.

#[path = "support/prefix_master.rs"]
mod prefix_master;
use parking_lot::Mutex;
use pyo3::{prelude::*, types::PyDict};
use std::{
    collections::HashSet,
    ffi::CString,
    sync::{Arc, Once},
    time::{Duration, Instant},
};
use ts_control::peer::storage::{self, Backend, Error, Limits, LookupContext};
use ts_l3::layout::{GroupLayout, HostLayout};
use ts_mooncake::offload;
use ts_scheduler::Scheduler;
fn interpreter() {
    static START: Once = Once::new();
    START.call_once(|| {
        std::env::set_var("PYTHONHOME", env!("TS_CONTROL_TEST_PYTHONHOME"));
        Python::initialize();
        Python::attach(|py| {
            let module = ts_scheduler::python_module(py).unwrap();
            py.import("sys")
                .unwrap()
                .getattr("modules")
                .unwrap()
                .set_item("tokenspeed_scheduler.tokenspeed_scheduler_ext", module)
                .unwrap();
            let package = concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../../tokenspeed-scheduler/python"
            );
            py.import("sys")
                .unwrap()
                .getattr("path")
                .unwrap()
                .call_method1("insert", (0, package))
                .unwrap();
        });
    });
}
struct Present {
    keys: HashSet<String>,
    allowed_queries: Option<HashSet<String>>,
}
impl Backend for Present {
    fn query_prefix(
        &self,
        request: &ts_mooncake::offload::PrefixQuery,
        _deadline: std::time::Instant,
    ) -> Result<ts_mooncake::offload::PrefixResult, Error> {
        prefix_master::query(request, |keys| self.query(keys)).map_err(Error)
    }

    type Prepared = offload::PreparedLease;
    fn query(&self, keys: &[String]) -> Result<Vec<Vec<offload::Replica>>, Error> {
        if self
            .allowed_queries
            .as_ref()
            .is_some_and(|allowed| keys.iter().any(|key| !allowed.contains(key)))
        {
            return Err(Error(
                "cold history must not query later pages or State".into(),
            ));
        }
        Ok(keys
            .iter()
            .map(|k| {
                if self.keys.contains(k) {
                    vec![offload::Replica {
                        endpoint: "provider".into(),
                        bytes: 16,
                        generation: [1, 1],
                    }]
                } else {
                    vec![]
                }
            })
            .collect())
    }
    fn prepare(
        &self,
        _: &str,
        _: &[String],
        _: &[u64],
        _: &[[u64; 2]],
    ) -> Result<Self::Prepared, Error> {
        Err(Error("metadata-only measurement".into()))
    }
}
#[test]
fn long_prefix_lookup_profile() {
    interpreter();
    for length in [8192, 32768, 102400, 1048448] {
        let scheduler = Python::attach(|py| {
            let code = r#"
import tokenspeed_scheduler as ts
cfg=ts.SchedulerConfig()
cfg.prefix_granularity=128
cfg.max_scheduled_tokens=1048576
cfg.max_batch_size=8
cfg.max_resident_requests=8
cfg.num_device_pages=1024
cfg.num_snapshot_pages=1
cfg.disable_l2_cache=True
cfg.state_checkpoint_in_forward=True
cfg.cache_groups=[ts.CacheGroupConfig("full",128,1024,ts.AttnKind.Full),ts.CacheGroupConfig("state",0,1024,ts.AttnKind.State,checkpoint_granularity=128),ts.CacheGroupConfig("swa",128,1024,ts.AttnKind.SlidingWindow,sliding_window_tokens=1024)]
result=ts.Scheduler(cfg)
"#;
            let globals = PyDict::new(py);
            py.run(&CString::new(code).unwrap(), Some(&globals), None)
                .unwrap();
            Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
        });
        let limits = Limits {
            max_query_keys: std::env::var("L3_TEST_QUERY_KEYS")
                .ok()
                .map(|v| v.parse().unwrap())
                .unwrap_or(8192),
            max_candidates: 8,
            max_prepare_bytes: u64::MAX,
            max_source_batch_bytes: 128 * 1024 * 1024,
            max_source_batches: usize::MAX,
        };
        let context = LookupContext {
            scheduler: Arc::new(Mutex::new(scheduler)),
            layouts: (0..8)
                .map(|rank| HostLayout {
                    groups: vec![
                        GroupLayout {
                            packing: 1,
                            block_bytes: 16,
                            shard_count: 8,
                        },
                        GroupLayout {
                            packing: 1,
                            block_bytes: 16,
                            shard_count: 1,
                        },
                        GroupLayout {
                            packing: 1,
                            block_bytes: 16,
                            shard_count: 1,
                        },
                    ],
                    lcm_block_bytes: 48,
                    num_lcm_blocks: 1024,
                    owner_rank: rank,
                    tp_rank: rank,
                })
                .collect(),
            registered: None,
            catalog: None,
            grain: 128,
            max_restore: 1048576,
            limits,
        };
        let prompt = ts_control::peer::wire::Prompt {
            tokens: (0..length).collect(),
            prefix_hashes: (0..length / 128)
                .map(|i| format!("{i:016x}").repeat(4))
                .collect(),
            max_tokens: length,
        };
        for scenario in [
            "full",
            "sparse-state",
            "partial-history",
            "history-gap-with-cached-suffix",
            "partial-sparse-state",
            "empty",
        ] {
            let start = Instant::now();
            let plan = context.plan(&prompt, "v1", "profile", &[]).unwrap();
            let plan_us = start.elapsed().as_micros();
            let objects = plan.objects.len();
            let checkpoint = if scenario == "full" { length } else { 8192 };
            let hash = &prompt.prefix_hashes[(checkpoint / 128 - 1) as usize];
            let persisted = context.inventory(&prompt, "v1", "profile", &[]).unwrap();
            let partial = context
                .plan(
                    &ts_control::peer::wire::Prompt {
                        max_tokens: checkpoint,
                        ..prompt.clone()
                    },
                    "v1",
                    "profile",
                    &[],
                )
                .unwrap();
            let backend = Present {
                allowed_queries: (scenario == "empty").then(|| {
                    plan.objects
                        .iter()
                        .filter(|o| o.group_id == 0 && o.slot == 0)
                        .map(|o| o.key.to_string())
                        .collect()
                }),
                keys: if scenario == "empty" {
                    HashSet::new()
                } else if scenario == "partial-history" {
                    partial.objects.iter().map(|o| o.key.to_string()).collect()
                } else if scenario == "history-gap-with-cached-suffix" {
                    persisted
                        .objects
                        .iter()
                        .filter(|o| o.group_id != 0 || o.slot != checkpoint / 128)
                        .map(|o| o.key.to_string())
                        .collect()
                } else if scenario == "partial-sparse-state" {
                    persisted
                        .objects
                        .iter()
                        .filter(|o| match o.group_id {
                            0 => o.slot < (length / 2).max(checkpoint) / 128,
                            1 => o.key.contains(hash),
                            _ => true,
                        })
                        .map(|o| o.key.to_string())
                        .collect()
                } else {
                    persisted
                        .objects
                        .iter()
                        .filter(|o| scenario == "full" || o.group_id != 1 || o.key.contains(hash))
                        .map(|o| o.key.to_string())
                        .collect()
                },
            };
            let start = Instant::now();
            let hit = storage::query_inventory(
                &backend,
                plan,
                &[],
                limits,
                Instant::now() + Duration::from_secs(30),
            )
            .unwrap();
            let query_us = start.elapsed().as_micros();
            if scenario == "empty" {
                assert!(hit.is_none());
            } else {
                assert_eq!(hit.unwrap().num_tokens(), checkpoint);
            }
            eprintln!("L3_LOOKUP_PROFILE keys={} tokens={length} scenario={scenario} objects={objects} plan_us={plan_us} probe_us={query_us}",limits.max_query_keys);
        }
    }
}
