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
    sync::{Arc, Condvar, Mutex},
    thread::{self, JoinHandle},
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

type LeaderView = (String, u64);

struct ViewState {
    value: Result<LeaderView, String>,
    checked: Instant,
    stopped: bool,
}

struct SharedView {
    state: Mutex<ViewState>,
    changed: Condvar,
}

// A panic must wake readers waiting for an expired view as well as close.
struct ViewWorkerExit(Arc<SharedView>);
impl Drop for ViewWorkerExit {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap_or_else(|e| e.into_inner());
        state.stopped = true;
        self.0.changed.notify_all();
    }
}

/// Refresh before the existing freshness bound, without holding up unrelated
/// reads/writes on periodic etcd I/O. An expired view still waits for refresh;
/// a failed refresh is an error, never permission to reuse an old leader.
struct CachedDiscovery {
    shared: Arc<SharedView>,
    worker: Mutex<Option<JoinHandle<()>>>,
    max_age: Duration,
}
impl CachedDiscovery {
    fn start(
        mut resolve: impl FnMut() -> Result<LeaderView, StoreError> + Send + 'static,
        period: Duration,
        max_age: Duration,
    ) -> Result<Self, StoreError> {
        assert!(!period.is_zero() && period < max_age);
        let value = resolve()?;
        let shared = Arc::new(SharedView {
            state: Mutex::new(ViewState {
                value: Ok(value),
                checked: Instant::now(),
                stopped: false,
            }),
            changed: Condvar::new(),
        });
        let refresh = shared.clone();
        let worker = thread::Builder::new()
            .name("ts-l3-discovery".into())
            .spawn(move || {
                let _exit = ViewWorkerExit(refresh.clone());
                loop {
                    let state = refresh.state.lock().unwrap_or_else(|e| e.into_inner());
                    let (state, _) = refresh
                        .changed
                        .wait_timeout_while(state, period, |state| !state.stopped)
                        .unwrap_or_else(|e| e.into_inner());
                    if state.stopped {
                        break;
                    }
                    drop(state);
                    let value = resolve().map_err(|error| error.0);
                    let mut state = refresh.state.lock().unwrap_or_else(|e| e.into_inner());
                    if state.stopped {
                        break;
                    }
                    state.value = value;
                    state.checked = Instant::now();
                    refresh.changed.notify_all();
                }
            })
            .map_err(failed)?;
        Ok(Self {
            shared,
            worker: Mutex::new(Some(worker)),
            max_age,
        })
    }

    fn current(&self) -> Result<LeaderView, StoreError> {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            if state.stopped {
                return Err(failed("discovery worker stopped"));
            }
            if state.checked.elapsed() < self.max_age {
                return state.value.clone().map_err(StoreError);
            }
            state = self
                .shared
                .changed
                .wait(state)
                .unwrap_or_else(|e| e.into_inner());
        }
    }

    fn close(&self) {
        {
            let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.stopped = true;
            self.shared.changed.notify_all();
        }
        if let Some(worker) = self.worker.lock().unwrap_or_else(|e| e.into_inner()).take() {
            let _ = worker.join();
        }
    }
}
impl Drop for CachedDiscovery {
    fn drop(&mut self) {
        self.close();
    }
}

struct Target {
    endpoint: String,
    version: u64,
    store: Arc<UsrBioStore>,
}
/// Each job retains its old client until its native accesses end. A new
/// leadership generation constructs fresh rings, handles and lookup caches;
/// old segment IDs can never be sent to a new empty catalog.
pub(crate) struct DiscoveredStore {
    directory: PathBuf,
    config: UsrBioConfig,
    discovery: CachedDiscovery,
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
        let resolver = Discovery::load(library)?;
        let discovery_config = config.clone();
        let discovery = CachedDiscovery::start(
            move || resolver.resolve(&discovery_config),
            Duration::from_millis(125),
            Duration::from_millis(250),
        )?;
        let store = Self {
            directory: directory.to_owned(),
            discovery,
            config,
            target: Mutex::new(None),
            metrics: Mutex::new(None),
        };
        store.current()?;
        Ok(store)
    }
    fn current(&self) -> Result<Arc<UsrBioStore>, StoreError> {
        let mut target = self.target.lock().unwrap_or_else(|e| e.into_inner());
        // Read after acquiring the target lock: an older caller waiting on
        // this lock must not switch a newer target back to its previous view.
        let (endpoint, version) = self.discovery.current()?;
        if let Some(current) = target.as_ref() {
            if current.endpoint == endpoint && current.version == version {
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
    fn query_prefix(
        &self,
        keys: &[String],
        query: &crate::prefix::PrefixQuery,
    ) -> Result<Vec<Option<bool>>, StoreError> {
        self.current()?.query_prefix(keys, query)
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
        self.discovery.close();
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
    fn fresh_discovery_does_not_wait_for_periodic_refresh() {
        use std::sync::mpsc;
        let (started, entered) = mpsc::channel();
        let (release, waiting) = mpsc::channel();
        let mut calls = 0;
        let cache = Arc::new(
            CachedDiscovery::start(
                move || {
                    calls += 1;
                    if calls == 2 {
                        started.send(()).unwrap();
                        waiting.recv().unwrap();
                    }
                    Ok((format!("http://leader-{calls}"), calls))
                },
                Duration::from_millis(1),
                Duration::from_secs(60),
            )
            .unwrap(),
        );
        entered.recv_timeout(Duration::from_secs(5)).unwrap();
        let reader_cache = cache.clone();
        let (returned, result) = mpsc::channel();
        let reader = thread::spawn(move || returned.send(reader_cache.current()).unwrap());
        let cached = result.recv_timeout(Duration::from_secs(1));
        // Release even on a broken fast path, so the test and Drop cannot hang.
        release.send(()).unwrap();
        reader.join().unwrap();
        assert_eq!(cached.unwrap().unwrap(), ("http://leader-1".into(), 1));
        cache.close();
        assert!(cache.current().is_err());
    }

    #[test]
    fn expired_discovery_waits_for_a_new_view() {
        use std::sync::mpsc;
        let (started, entered) = mpsc::channel();
        let (release, waiting) = mpsc::channel();
        let mut calls = 0;
        let cache = Arc::new(
            CachedDiscovery::start(
                move || {
                    calls += 1;
                    if calls == 2 {
                        started.send(()).unwrap();
                        waiting.recv().unwrap();
                    }
                    Ok((format!("http://leader-{calls}"), calls))
                },
                Duration::from_millis(1),
                Duration::from_millis(2),
            )
            .unwrap(),
        );
        entered.recv_timeout(Duration::from_secs(5)).unwrap();
        thread::sleep(Duration::from_millis(5));
        let reader_cache = cache.clone();
        let (returned, result) = mpsc::channel();
        let reader = thread::spawn(move || returned.send(reader_cache.current()).unwrap());
        assert!(result.recv_timeout(Duration::from_millis(10)).is_err());
        release.send(()).unwrap();
        let view = result
            .recv_timeout(Duration::from_secs(5))
            .unwrap()
            .unwrap();
        assert!(view.1 >= 2, "expired leader must not be returned: {view:?}");
        reader.join().unwrap();
        cache.close();
    }

    #[test]
    fn failed_discovery_refresh_does_not_keep_the_old_leader() {
        use std::sync::mpsc;
        let (started, entered) = mpsc::channel();
        let (release, waiting) = mpsc::channel();
        let mut calls = 0;
        let cache = CachedDiscovery::start(
            move || {
                calls += 1;
                if calls == 2 {
                    started.send(()).unwrap();
                    waiting.recv().unwrap();
                }
                if calls > 1 {
                    Err(failed("no ready leader"))
                } else {
                    Ok(("http://leader-1".into(), 1))
                }
            },
            Duration::from_millis(1),
            Duration::from_secs(60),
        )
        .unwrap();
        entered.recv_timeout(Duration::from_secs(5)).unwrap();
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Err(error) = cache.current() {
                assert!(error.0.contains("no ready leader"));
                break;
            }
            assert!(Instant::now() < deadline);
            thread::yield_now();
        }
        cache.close();
    }

    #[test]
    #[ignore = "requires real 3FS, SDK discovery and an isolated test directory"]
    fn native_periodic_discovery_query_latency() {
        use sha2::{Digest, Sha256};
        let directory = PathBuf::from(std::env::var("TS_HF3FS_TEST_DIRECTORY").unwrap());
        let config = UsrBioConfig {
            library: PathBuf::from(std::env::var("TS_HF3FS_TEST_LIBRARY").unwrap()),
            entries: 16,
            buffer_bytes: 8 << 20,
            timeout_ms: 10000,
            segment_bytes: 64 << 20,
            read_rings: 2,
            metadata_server_url: Some(std::env::var("TS_HF3FS_TEST_METADATA_URL").unwrap()),
            metadata_timeout_ms: 5000,
            metadata_cluster_id: std::env::var("TS_HF3FS_TEST_CLUSTER").unwrap(),
            metadata_discovery_library: Some(PathBuf::from(
                std::env::var("TOKENSPEED_MOONCAKE_DISCOVERY_LIBRARY").unwrap(),
            )),
            group_kinds: vec!["full_history".into(), "state".into()],
            seal_idle_ms: 5000,
            fd_idle_ms: 1000,
        };
        let library = config.metadata_discovery_library.as_ref().unwrap();
        let resolver = Discovery::load(library).unwrap();
        let view = resolver.resolve(&config).unwrap();
        let mut direct_config = config.clone();
        direct_config.metadata_server_url = Some(view.0.clone());
        let session: serde_json::Value = ureq::get(format!("{}/v3/session", view.0))
            .call()
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap();
        let direct = UsrBioStore::connect_at_epoch(
            &directory,
            direct_config,
            Some(session["epoch"].as_str().unwrap()),
        )
        .unwrap();
        let prefix = format!(
            "tsl3-{:x}",
            Sha256::digest(
                format!(
                    "discovery-latency-{}-{:?}",
                    std::process::id(),
                    Instant::now()
                )
                .as_bytes()
            )
        );
        let key = |n: usize| {
            format!(
                "{prefix}_{:x}|g{}|o0|r0|c0",
                Sha256::digest(n.to_string().as_bytes()),
                n % 2
            )
        };
        let all_hit = std::env::var_os("TS_HF3FS_BENCH_ALL_HIT").is_some();
        let (count, size) = if all_hit { (2048, 4096) } else { (2, 1 << 20) };
        let written: Vec<_> = (0..count).map(key).collect();
        let source: Vec<u8> = (0..count * size).map(|i| (i % 251) as u8).collect();
        let ranges: Vec<_> = (0..count)
            .map(|i| Range {
                offset: i * size,
                size,
            })
            .collect();
        let result = direct
            .batch_put_from(
                &written,
                HostBuffer {
                    base: source.as_ptr() as usize,
                    len: source.len(),
                },
                &ranges,
            )
            .unwrap();
        assert!(result.retired && result.success == vec![true; written.len()]);
        let batches: Vec<_> = [16, 512, 2048]
            .into_iter()
            .map(|size| (0..size).map(key).collect::<Vec<_>>())
            .collect();
        let expected: Vec<_> = batches
            .iter()
            .map(|keys| {
                (0..keys.len())
                    .map(|i| i < written.len())
                    .collect::<Vec<_>>()
            })
            .collect();
        let mut before = Vec::new();
        for (keys, expected) in batches.iter().zip(&expected) {
            for _ in 0..6 {
                thread::sleep(Duration::from_millis(1050));
                let start = Instant::now();
                assert_eq!(resolver.resolve(&config).unwrap(), view);
                assert_eq!(&direct.batch_exists(keys).unwrap(), expected);
                before.push((keys.len(), start.elapsed().as_secs_f64() * 1000.0));
            }
        }
        let store = DiscoveredStore::connect(&directory, config).unwrap();
        let mut after = Vec::new();
        for (keys, expected) in batches.iter().zip(&expected) {
            for _ in 0..6 {
                thread::sleep(Duration::from_millis(1050));
                let start = Instant::now();
                assert_eq!(&store.batch_exists(keys).unwrap(), expected);
                after.push((keys.len(), start.elapsed().as_secs_f64() * 1000.0));
            }
        }
        let mut restored = vec![0; source.len()];
        let result = store
            .batch_get_into(
                &written,
                HostBuffer {
                    base: restored.as_mut_ptr() as usize,
                    len: restored.len(),
                },
                &ranges,
            )
            .unwrap();
        assert!(result.retired && result.success == vec![true; written.len()]);
        assert_eq!(source, restored);
        store.close();
        direct.close();
        println!(
            "DISCOVERY_LATENCY {}",
            serde_json::json!({"sync_refresh_ms":before,"background_refresh_ms":after,"verified_bytes":source.len(),"all_hit":all_hit})
        );
    }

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
