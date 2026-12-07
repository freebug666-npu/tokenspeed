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

//! Reconnect the Host store to the current compact-index leader.
#![allow(unsafe_code)]
use crate::{
    hf3fs_usrbio::{UsrBioConfig, UsrBioStore},
    HostBuffer, IoResult, Range, Store, StoreError,
};
use libloading::Library;
use serde::Deserialize;
use std::{
    ffi::{c_char, CStr, CString},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

type Resolve = unsafe extern "C" fn(*const c_char, *const c_char, i32) -> *mut c_char;
type Free = unsafe extern "C" fn(*mut c_char);
struct Discovery {
    _library: Library,
    resolve: Resolve,
    free: Free,
}
#[derive(Deserialize)]
struct View {
    endpoint: Option<String>,
    view_version: Option<u64>,
    error: Option<String>,
}
impl Discovery {
    fn load(path: &Path) -> Result<Self, StoreError> {
        unsafe {
            let library = Library::new(path).map_err(failed)?;
            let resolve = *library
                .get::<Resolve>(b"ts_mooncake_discovery_resolve_namespace\0")
                .map_err(failed)?;
            let free = *library
                .get::<Free>(b"ts_mooncake_discovery_free\0")
                .map_err(failed)?;
            Ok(Self {
                _library: library,
                resolve,
                free,
            })
        }
    }
    fn resolve(&self, config: &UsrBioConfig) -> Result<(String, u64), StoreError> {
        let entry = CString::new(
            config
                .metadata_server_url
                .as_deref()
                .ok_or_else(|| failed("missing etcd entry"))?,
        )
        .map_err(failed)?;
        let cluster = CString::new(config.metadata_cluster_id.as_str()).map_err(failed)?;
        let timeout = i32::try_from(config.metadata_timeout_ms).map_err(failed)?;
        if !(1..=10000).contains(&timeout) {
            return Err(failed("discovery timeout must be 1..10000ms"));
        }
        let view: View = unsafe {
            let raw = (self.resolve)(entry.as_ptr(), cluster.as_ptr(), timeout);
            if raw.is_null() {
                return Err(failed("SDK discovery returned no result"));
            }
            let decoded = serde_json::from_slice(CStr::from_ptr(raw).to_bytes());
            (self.free)(raw);
            decoded.map_err(failed)?
        };
        if let Some(error) = view.error {
            return Err(failed(error));
        }
        let endpoint = view.endpoint.ok_or_else(|| failed("no ready leader"))?;
        let uri: ureq::http::Uri = endpoint.parse().map_err(failed)?;
        if uri.scheme_str() != Some("http")
            || uri.authority().is_none()
            || uri.authority().is_some_and(|a| a.as_str().contains('@'))
            || uri.path() != "/"
            || uri.query().is_some()
        {
            return Err(failed("leader advertised an invalid HTTP origin"));
        }
        let version = view
            .view_version
            .filter(|v| *v != 0)
            .ok_or_else(|| failed("no leadership generation"))?;
        Ok((endpoint.trim_end_matches('/').to_owned(), version))
    }
}
fn failed(error: impl std::fmt::Display) -> StoreError {
    StoreError(format!("3FS discovery: {error}"))
}

struct Target {
    endpoint: String,
    version: u64,
    store: Arc<UsrBioStore>,
    checked: Instant,
}
/// Each job retains its old client until its native accesses end. A new
/// leadership generation constructs fresh rings, handles and lookup caches;
/// old segment IDs can never be sent to a new empty catalog.
pub(crate) struct DiscoveredStore {
    directory: PathBuf,
    config: UsrBioConfig,
    discovery: Discovery,
    target: Mutex<Option<Target>>,
    metrics: Mutex<Option<Arc<ts_metrics::L3StageMetrics>>>,
}
impl DiscoveredStore {
    pub(crate) fn connect(directory: &Path, config: UsrBioConfig) -> Result<Self, StoreError> {
        if !config.metadata_cluster_id.starts_with("hf3fs-") {
            return Err(failed("independent hf3fs- namespace required"));
        }
        let library = config
            .metadata_discovery_library
            .as_ref()
            .ok_or_else(|| failed("SDK discovery library required"))?;
        let store = Self {
            directory: directory.to_owned(),
            discovery: Discovery::load(library)?,
            config,
            target: Mutex::new(None),
            metrics: Mutex::new(None),
        };
        store.current()?;
        Ok(store)
    }
    fn current(&self) -> Result<Arc<UsrBioStore>, StoreError> {
        let mut target = self.target.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(current) = target.as_ref() {
            if current.checked.elapsed() < Duration::from_millis(250) {
                return Ok(current.store.clone());
            }
        }
        let (endpoint, version) = self.discovery.resolve(&self.config)?;
        if let Some(current) = target.as_mut() {
            if current.endpoint == endpoint && current.version == version {
                current.checked = Instant::now();
                return Ok(current.store.clone());
            }
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_millis(self.config.metadata_timeout_ms)))
            .proxy(None)
            .max_redirects(0)
            .build()
            .into();
        #[derive(Deserialize)]
        struct Session {
            epoch: String,
        }
        let session: Session = agent
            .get(format!("{endpoint}/v3/session"))
            .call()
            .map_err(failed)?
            .body_mut()
            .read_json()
            .map_err(failed)?;
        let mut config = self.config.clone();
        config.metadata_server_url = Some(endpoint.clone());
        let store = Arc::new(UsrBioStore::connect_at_epoch(
            &self.directory,
            config,
            Some(&session.epoch),
        )?);
        if let Some(metrics) = self
            .metrics
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            store.observe_with(metrics.clone());
        }
        tracing::info!(%endpoint, version, epoch = %session.epoch, "3FS index leader connected; isolated catalog generation");
        *target = Some(Target {
            endpoint,
            version,
            store: store.clone(),
            checked: Instant::now(),
        });
        Ok(store)
    }
}
impl Store for DiscoveredStore {
    fn observe_with(&self, metrics: Arc<ts_metrics::L3StageMetrics>) {
        let target = self.target.lock().unwrap_or_else(|e| e.into_inner());
        *self.metrics.lock().unwrap_or_else(|e| e.into_inner()) = Some(metrics.clone());
        if let Some(target) = target.as_ref() {
            target.store.observe_with(metrics);
        }
    }
    fn metadata_get(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        self.current()?.metadata_get(key)
    }
    fn metadata_put(&self, key: &str, bytes: &[u8]) -> Result<(), StoreError> {
        self.current()?.metadata_put(key, bytes)
    }
    fn failures_retire(&self) -> bool {
        true
    }
    fn batch_exists(&self, keys: &[String]) -> Result<Vec<bool>, StoreError> {
        self.current()?.batch_exists(keys)
    }
    fn batch_get_into(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        self.current()?.batch_get_into(keys, host, ranges)
    }
    fn batch_put_from(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        self.current()?.batch_put_from(keys, host, ranges)
    }
    fn remove_by_prefix(&self, prefix: &str) -> bool {
        match self.current() {
            Ok(store) => store.remove_by_prefix(prefix),
            Err(error) => {
                tracing::warn!(%error, "3FS clear could not discover a leader");
                false
            }
        }
    }
    fn close(&self) {
        if let Some(target) = self
            .target
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            target.store.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires real 3FS, SDK etcd discovery, and the dedicated failover driver"]
    fn native_leader_switch_preserves_payload_integrity() {
        let directory =
            PathBuf::from(std::env::var("TS_HF3FS_TEST_DIRECTORY").expect("task directory"));
        let marker = PathBuf::from(
            std::env::var("TS_HF3FS_SWITCH_MARKER").expect("driver completion marker"),
        );
        assert!(!marker.exists(), "use a fresh driver marker");
        let config = UsrBioConfig {
            library: PathBuf::from(
                std::env::var("TS_HF3FS_TEST_LIBRARY").expect("native USRBIO library"),
            ),
            entries: 16,
            buffer_bytes: 8 << 20,
            timeout_ms: 10000,
            segment_bytes: 64 << 20,
            read_rings: 2,
            metadata_server_url: Some(
                std::env::var("TS_HF3FS_TEST_METADATA_URL").expect("etcd entry"),
            ),
            metadata_timeout_ms: 5000,
            metadata_cluster_id: std::env::var("TS_HF3FS_TEST_CLUSTER")
                .expect("independent test cluster"),
            metadata_discovery_library: Some(PathBuf::from(
                std::env::var("TOKENSPEED_MOONCAKE_DISCOVERY_LIBRARY").expect("SDK companion"),
            )),
            group_kinds: vec!["full_history".into(), "state".into()],
            seal_idle_ms: 5000,
            fd_idle_ms: 1000,
        };
        let store =
            DiscoveredStore::connect(&directory, config).expect("initial leader connection");
        let prefix = format!("tsl3-{}", "a".repeat(64));
        let hash = "b".repeat(64);
        let keys = vec![
            format!("{prefix}_{hash}|g0|o0|r0|c0"),
            format!("{prefix}_{hash}|g1|o0|r0|c0"),
        ];
        let expected: Vec<u8> = (0..(1536 << 10)).map(|i| (i % 251) as u8).collect();
        let ranges = [
            Range {
                offset: 0,
                size: 256 << 10,
            },
            Range {
                offset: 256 << 10,
                size: 1280 << 10,
            },
        ];
        let source = HostBuffer {
            base: expected.as_ptr() as usize,
            len: expected.len(),
        };
        let put = store.batch_put_from(&keys, source, &ranges).unwrap();
        assert!(put.retired && put.success == [true, true]);
        let mut restored = vec![0u8; expected.len()];
        let destination = HostBuffer {
            base: restored.as_mut_ptr() as usize,
            len: restored.len(),
        };
        let read = store.batch_get_into(&keys, destination, &ranges).unwrap();
        assert!(read.retired && read.success == [true, true]);
        assert_eq!(restored, expected);
        println!("3FS-FAILOVER-READY");
        let deadline = Instant::now() + Duration::from_secs(90);
        while !marker.exists() {
            assert!(
                Instant::now() < deadline,
                "driver did not complete leader takeover"
            );
            std::thread::sleep(Duration::from_millis(100));
        }
        assert_eq!(
            store.batch_exists(&keys).unwrap(),
            [false, false],
            "an empty new catalog must not reuse old locations"
        );
        let miss = store.batch_get_into(&keys, destination, &ranges).unwrap();
        assert!(miss.retired && miss.success == [false, false]);
        let put = store.batch_put_from(&keys, source, &ranges).unwrap();
        assert!(put.retired && put.success == [true, true]);
        restored.fill(0);
        let read = store.batch_get_into(&keys, destination, &ranges).unwrap();
        assert!(read.retired && read.success == [true, true]);
        assert_eq!(restored, expected);
        println!("3FS-FAILOVER-PAYLOAD-PASSED bytes={}", expected.len());
    }
}
