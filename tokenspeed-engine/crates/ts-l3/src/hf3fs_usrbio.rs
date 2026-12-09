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

//! Immutable typed segments, native USRBIO payloads and a compact metadata service.
use crate::{
    hf3fs_index::IndexDirectory,
    hf3fs_metadata::MetadataClient,
    hf3fs_native::{Api, RegisteredFile, Request, Ring},
    HostBuffer, IoResult, Range, Store, StoreError,
};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{Arc, Condvar, Mutex, OnceLock},
    thread::JoinHandle,
    time::{Duration, Instant},
};

/// Explicit resource and layout settings for one rank's native 3FS client.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UsrBioConfig {
    /// Native libhf3fs_api_shared.so.
    pub library: PathBuf,
    /// Maximum requests in one native submission.
    pub entries: usize,
    /// Registered staging bytes per ring.
    pub buffer_bytes: usize,
    /// Native completion deadline.
    pub timeout_ms: u64,
    /// Maximum segment extent, including control records.
    pub segment_bytes: usize,
    /// Independent read lanes.
    pub read_rings: usize,
    /// Metadata origin. Required; no per-key filesystem index fallback.
    pub metadata_server_url: Option<String>,
    /// Complete RPC deadline.
    pub metadata_timeout_ms: u64,
    /// Independent etcd election namespace for the upper 3FS index.
    pub metadata_cluster_id: String,
    /// SDK companion implementing namespaced discovery, when using etcd.
    pub metadata_discovery_library: Option<PathBuf>,
    /// Group kinds in the scheduler's physical group order.
    pub group_kinds: Vec<String>,
    /// Idle writer segments are sealed by maintenance.
    pub seal_idle_ms: u64,
    /// Idle registered file handles expire even without new requests.
    pub fd_idle_ms: u64,
}
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Location {
    pub(crate) segment: String,
    pub(crate) offset: usize,
    pub(crate) size: usize,
    pub(crate) segment_id: u32,
}
impl Location {
    pub(crate) fn valid(&self) -> bool {
        self.segment_id > 0
            && self.segment.len() == 32
            && self.segment.bytes().all(|b| b.is_ascii_hexdigit())
            && self.size > 0
            && self
                .offset
                .checked_add(self.size)
                .is_some_and(|end| end <= u32::MAX as usize)
    }
}
fn failed(error: std::io::Error) -> StoreError {
    StoreError(format!("3FS file: {error}"))
}
fn unique() -> Result<String, StoreError> {
    let mut bytes = [0u8; 16];
    File::open("/dev/urandom")
        .and_then(|mut f| f.read_exact(&mut bytes))
        .map_err(failed)?;
    Ok(bytes.iter().map(|b| format!("{b:02x}")).collect())
}
fn aligned(value: usize) -> usize {
    (value + 4095) & !4095
}
const MAX_SEGMENT_KEYS: usize = 4096;
const READER_FILE_CACHE_CAPACITY: usize = 32;
struct Segment {
    id: u32,
    name: String,
    file: Arc<RegisteredFile>,
    used: usize,
    keys: Vec<[u8; 32]>,
    frame: Option<usize>,
    updated: Instant,
    closed: bool,
}
struct Writer {
    ring: Ring,
    segments: BTreeMap<(String, String), Segment>,
}
struct Reader {
    ring: Ring,
    files: VecDeque<(PathBuf, Instant, Arc<RegisteredFile>)>,
}
struct ReadLanes {
    available: Mutex<VecDeque<usize>>,
    ready: Condvar,
}
impl ReadLanes {
    fn new(count: usize) -> Self {
        Self {
            available: Mutex::new((0..count).collect()),
            ready: Condvar::new(),
        }
    }
    fn acquire(&self) -> Result<ReadLane<'_>, StoreError> {
        let poisoned = |_| StoreError("3FS reader lane pool poisoned".into());
        let mut available = self.available.lock().map_err(poisoned)?;
        loop {
            if let Some(index) = available.pop_front() {
                return Ok(ReadLane { pool: self, index });
            }
            available = self.ready.wait(available).map_err(poisoned)?;
        }
    }
}
struct ReadLane<'a> {
    pool: &'a ReadLanes,
    index: usize,
}
impl Drop for ReadLane<'_> {
    fn drop(&mut self) {
        // Reuse the freed lane, including on errors and unwind. Never wait
        // on a busy round-robin lane while another lane sits idle.
        let mut available = self
            .pool
            .available
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        available.push_back(self.index);
        drop(available);
        self.pool.ready.notify_one();
    }
}

fn seal(metadata: &MetadataClient, segment: &mut Segment) -> Result<(), StoreError> {
    let mut footer = b"TS3FM03\0".to_vec();
    footer.extend((segment.keys.len() as u32).to_le_bytes());
    for key in &segment.keys {
        footer.extend(key);
    }
    let checksum = Sha256::digest(&footer);
    footer.extend(checksum);
    let offset = aligned(segment.used);
    segment.closed = true;
    segment
        .file
        .file
        .write_all_at(&footer, offset as u64)
        .map_err(failed)?;
    let end = offset + footer.len();
    segment.file.file.set_len(end as u64).map_err(failed)?;
    segment.file.file.sync_all().map_err(failed)?;
    metadata.seal(segment.id, end, offset, footer.len())?;
    tracing::debug!(
        id = segment.id,
        objects = segment.keys.len(),
        bytes = end,
        "3FS segment sealed"
    );
    Ok(())
}
fn seal_stream(
    metadata: &MetadataClient,
    writer: &mut Writer,
    key: &(String, String),
) -> Result<(), StoreError> {
    if !writer.ring.healthy() {
        return Err(StoreError(
            "3FS unresolved write I/O prevents sealing".into(),
        ));
    }
    if let Some(mut segment) = writer.segments.remove(key) {
        seal(metadata, &mut segment)?;
    }
    Ok(())
}
/// Native Host-only 3FS backend, sharing the existing executor and scheduler path.
pub struct UsrBioStore {
    metrics: OnceLock<Arc<ts_metrics::L3StageMetrics>>,
    index: IndexDirectory,
    metadata: Arc<MetadataClient>,
    config: UsrBioConfig,
    api: Arc<Api>,
    query_locations: Mutex<HashMap<String, (Instant, Location)>>,
    writer: Arc<Mutex<Writer>>,
    readers: Arc<Vec<Mutex<Reader>>>,
    read_lanes: ReadLanes,
    touches: Arc<Mutex<HashSet<u32>>>,
    stop: Arc<(Mutex<bool>, Condvar)>,
    maintenance: Mutex<Option<JoinHandle<()>>>,
}
impl UsrBioStore {
    /// Require a real 3FS mount, explicit group types and a live metadata service.
    pub fn connect(directory: &Path, config: UsrBioConfig) -> Result<Self, StoreError> {
        Self::connect_at_epoch(directory, config, None)
    }

    pub(crate) fn connect_at_epoch(
        directory: &Path,
        config: UsrBioConfig,
        epoch: Option<&str>,
    ) -> Result<Self, StoreError> {
        if config.entries == 0
            || config.entries > 4096
            || config.buffer_bytes == 0
            || config.buffer_bytes > 1 << 30
            || config.segment_bytes < config.buffer_bytes
            || config.segment_bytes > u32::MAX as usize
            || config.read_rings == 0
            || config.read_rings > 8
            || config.timeout_ms == 0
            || config.timeout_ms > 3600000
            || config.metadata_timeout_ms == 0
            || config.metadata_timeout_ms > 3600000
            || config.group_kinds.is_empty()
            || config
                .group_kinds
                .iter()
                .any(|kind| !matches!(kind.as_str(), "full_history" | "state" | "sliding_window"))
            || config.seal_idle_ms == 0
            || config.fd_idle_ms == 0
        {
            return Err(StoreError(
                "invalid 3FS resource bounds or group kinds".into(),
            ));
        }
        let url = config
            .metadata_server_url
            .as_deref()
            .ok_or_else(|| StoreError("3FS requires a metadata service".into()))?;
        let validated = IndexDirectory::connect(directory)?;
        let api = Api::load(&config.library)?;
        let mount = api.mount(&validated.directory)?;
        let mut root = validated.directory.join("usrbio-segment-v3");
        if let Some(epoch) = epoch {
            if epoch.len() != 32 || !epoch.bytes().all(|b| b.is_ascii_hexdigit()) {
                return Err(StoreError("invalid discovered 3FS catalog epoch".into()));
            }
            root = root.join("epochs").join(epoch);
        }
        fs::create_dir_all(&root).map_err(failed)?;
        let index = IndexDirectory::connect(&root)?;
        let metadata = Arc::new(MetadataClient::connect(
            url,
            config.metadata_timeout_ms,
            &root,
        )?);
        if epoch.is_some_and(|epoch| epoch != metadata.epoch()) {
            return Err(StoreError(
                "3FS leadership changed during client construction".into(),
            ));
        }
        let make_ring = |read| {
            Ring::new(
                api.clone(),
                &mount,
                read,
                config.entries,
                config.buffer_bytes,
                config.timeout_ms,
            )
        };
        let writer = Arc::new(Mutex::new(Writer {
            ring: make_ring(false)?,
            segments: BTreeMap::new(),
        }));
        let readers = Arc::new(
            (0..config.read_rings)
                .map(|_| {
                    Ok(Mutex::new(Reader {
                        ring: make_ring(true)?,
                        files: VecDeque::new(),
                    }))
                })
                .collect::<Result<Vec<_>, StoreError>>()?,
        );
        let touches = Arc::new(Mutex::new(HashSet::<u32>::new()));
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let read_lanes = ReadLanes::new(config.read_rings);
        let (m, w, r, t, s) = (
            metadata.clone(),
            writer.clone(),
            readers.clone(),
            touches.clone(),
            stop.clone(),
        );
        let idle = Duration::from_millis(config.seal_idle_ms);
        let fd_idle = Duration::from_millis(config.fd_idle_ms);
        let worker = std::thread::Builder::new()
            .name("3fs-maintenance".into())
            .spawn(move || loop {
                if *s.0.lock().unwrap_or_else(|e| e.into_inner()) {
                    break;
                }
                let used: Vec<_> =
                    std::mem::take(&mut *t.lock().unwrap_or_else(|e| e.into_inner()))
                        .into_iter()
                        .collect();
                if let Err(error) = m.touch(&used) {
                    tracing::warn!(%error,"3FS touch failed");
                }
                if let Ok(mut writer) = w.try_lock() {
                    let keys: Vec<_> = writer
                        .segments
                        .iter()
                        .filter(|(_, segment)| segment.updated.elapsed() >= idle || segment.closed)
                        .map(|(key, _)| key.clone())
                        .collect();
                    for key in keys {
                        if let Err(error) = seal_stream(&m, &mut writer, &key) {
                            tracing::warn!(%error,"3FS idle seal failed");
                        }
                    }
                }
                for reader in &*r {
                    if let Ok(mut reader) = reader.try_lock() {
                        reader
                            .files
                            .retain(|(_, accessed, _)| accessed.elapsed() < fd_idle);
                    }
                }
                let ids = if let Ok(writer) = w.try_lock() {
                    if writer.ring.healthy() {
                        writer
                            .segments
                            .values()
                            .map(|segment| segment.id)
                            .collect::<Vec<_>>()
                    } else {
                        Vec::new()
                    }
                } else {
                    Vec::new()
                };
                match m.heartbeat(&ids) {
                    Ok(retired) if !retired.is_empty() => {
                        if let Ok(mut writer) = w.lock() {
                            writer
                                .segments
                                .retain(|_, segment| !retired.contains(&segment.id));
                        }
                    }
                    Ok(_) => {}
                    Err(error) => tracing::warn!(%error, "3FS writer heartbeat failed"),
                }
                let guard = s.0.lock().unwrap_or_else(|e| e.into_inner());
                if *guard {
                    break;
                }
                drop(s.1.wait_timeout(guard, Duration::from_secs(1)));
            })
            .map_err(failed)?;
        Ok(Self {
            metrics: OnceLock::new(),
            index,
            metadata,
            api,
            config,
            writer,
            readers,
            read_lanes,
            query_locations: Mutex::new(HashMap::new()),
            touches,
            stop,
            maintenance: Mutex::new(Some(worker)),
        })
    }
    fn remember_query_locations(
        &self,
        keys: &[String],
        locations: Vec<Option<Location>>,
    ) -> Result<Vec<bool>, StoreError> {
        let now = Instant::now();
        let mut hints = self
            .query_locations
            .lock()
            .map_err(|_| StoreError("3FS hint lock poisoned".into()))?;
        if hints.len().saturating_add(keys.len()) > 65536 {
            hints.retain(|_, (expires, _)| *expires > now);
        }
        for (key, location) in keys.iter().zip(&locations) {
            if let Some(location) = location {
                if hints.len() < 65536 || hints.contains_key(key) {
                    hints.insert(
                        key.clone(),
                        (
                            now + Duration::from_millis(self.config.metadata_timeout_ms),
                            location.clone(),
                        ),
                    );
                }
            }
        }
        Ok(locations
            .into_iter()
            .map(|location| location.is_some())
            .collect())
    }
    fn locations(&self, keys: &[String]) -> Result<Vec<Option<Location>>, StoreError> {
        for key in keys {
            self.index.key_namespace(key)?;
        }
        self.metadata.lookup(keys)
    }
    fn namespace(&self, key: &str) -> Result<PathBuf, StoreError> {
        self.index.namespace_path(key)
    }
    fn stream(&self, key: &str) -> Result<(String, String), StoreError> {
        let prefix = self.index.key_namespace(key)?;
        let group = key
            .split('|')
            .find_map(|part| part.strip_prefix('g'))
            .ok_or_else(|| StoreError("missing physical group".into()))?
            .parse::<usize>()
            .map_err(|_| StoreError("invalid physical group".into()))?;
        let kind = self
            .config
            .group_kinds
            .get(group)
            .ok_or_else(|| StoreError("unknown 3FS cache group".into()))?;
        Ok((prefix.to_owned(), kind.clone()))
    }
    fn restore_locations(&self, keys: &[String]) -> Result<Vec<Option<Location>>, StoreError> {
        let mut result = vec![None; keys.len()];
        let mut missing = Vec::new();
        let mut positions = Vec::new();
        let now = Instant::now();
        {
            let mut hints = self
                .query_locations
                .lock()
                .map_err(|_| StoreError("metadata hints lock poisoned".into()))?;
            for (i, key) in keys.iter().enumerate() {
                if let Some((_, location)) = hints.remove(key).filter(|(expires, _)| *expires > now)
                {
                    result[i] = Some(location);
                } else {
                    missing.push(key.clone());
                    positions.push(i);
                }
            }
        }
        if !missing.is_empty() {
            for (position, location) in positions.into_iter().zip(self.locations(&missing)?) {
                result[position] = location;
            }
        }
        tracing::debug!(
            keys = keys.len(),
            reused = keys.len() - missing.len(),
            queried = missing.len(),
            "3FS metadata query-to-get reuse"
        );
        Ok(result)
    }
}
impl Store for UsrBioStore {
    fn observe_with(&self, metrics: Arc<ts_metrics::L3StageMetrics>) {
        let _ = self.metrics.set(metrics);
    }
    fn metadata_get(&self, key: &str) -> Result<Option<Vec<u8>>, StoreError> {
        use sha2::Digest;
        let digest = sha2::Sha256::digest(key.as_bytes());
        let path = self
            .index
            .directory
            .join("layouts")
            .join(format!("{digest:x}"));
        let file = match File::open(path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(failed(error)),
        };
        let mut bytes = Vec::new();
        file.take(crate::store::MAX_METADATA_BYTES as u64 + 1)
            .read_to_end(&mut bytes)
            .map_err(failed)?;
        if bytes.len() > crate::store::MAX_METADATA_BYTES {
            return Err(StoreError(
                "3FS layout record exceeds metadata bound".into(),
            ));
        }
        Ok(Some(bytes))
    }

    fn metadata_put(&self, key: &str, bytes: &[u8]) -> Result<(), StoreError> {
        use sha2::Digest;
        if bytes.len() > crate::store::MAX_METADATA_BYTES {
            return Err(StoreError(
                "3FS layout record exceeds metadata bound".into(),
            ));
        }
        // Small immutable deployment descriptors, never KV payload or a per-key index.
        let directory = self.index.directory.join("layouts");
        fs::create_dir_all(&directory).map_err(failed)?;
        let digest = sha2::Sha256::digest(key.as_bytes());
        let path = directory.join(format!("{digest:x}"));
        let temporary = directory.join(format!(".layout-{}", unique()?));
        let result = (|| {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            match fs::hard_link(&temporary, &path) {
                Ok(()) => File::open(&directory)?.sync_all(),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(error) => Err(error),
            }
        })();
        if let Err(error) = fs::remove_file(&temporary) {
            if error.kind() != std::io::ErrorKind::NotFound {
                tracing::warn!(%error, "3FS layout temporary cleanup failed");
            }
        }
        result.map_err(failed)?;
        if self.metadata_get(key)?.as_deref() != Some(bytes) {
            return Err(StoreError("3FS immutable layout record differs".into()));
        }
        Ok(())
    }

    // Native DMA touches only owned staging memory; Host is copied while the
    // synchronous call is active, even when native I/O must be quarantined.

    fn failures_retire(&self) -> bool {
        true
    }
    fn batch_exists(&self, keys: &[String]) -> Result<Vec<bool>, StoreError> {
        let started = Instant::now();
        let result = self.locations(keys);
        if let Some(metrics) = self.metrics.get() {
            metrics.observe(
                "query",
                "metadata_lookup",
                if result.is_ok() { "ok" } else { "error" },
                started.elapsed().as_secs_f64(),
            );
        }
        let locations = result?;
        self.remember_query_locations(keys, locations)
    }
    fn query_prefix(
        &self,
        keys: &[String],
        query: &crate::prefix::PrefixQuery,
    ) -> Result<Vec<Option<bool>>, StoreError> {
        let started = Instant::now();
        let result = self.metadata.resolve_prefix(keys, query);
        if let Some(metrics) = self.metrics.get() {
            metrics.observe(
                "query",
                "metadata_lookup",
                if result.is_ok() { "ok" } else { "error" },
                started.elapsed().as_secs_f64(),
            );
        }
        let (locations, examined) = result?;
        let flags = self.remember_query_locations(keys, locations)?;
        Ok(flags
            .into_iter()
            .zip(examined)
            .map(|(hit, checked)| checked.then_some(hit))
            .collect())
    }
    fn batch_put_from(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        if keys.len() != ranges.len() {
            return Err(StoreError("ragged 3FS put".into()));
        }
        // Deduplication does not prepare a GET. Keep its locations out of the
        // bounded query-to-read hints and attribute its latency to writes.
        let started = Instant::now();
        let locations = self.locations(keys);
        if let Some(metrics) = self.metrics.get() {
            metrics.observe(
                "put",
                "metadata_lookup",
                if locations.is_ok() { "ok" } else { "error" },
                started.elapsed().as_secs_f64(),
            );
        }
        let mut success: Vec<bool> = locations?.iter().map(Option::is_some).collect();
        let mut streams: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
        for (i, (key, range)) in keys.iter().zip(ranges).enumerate() {
            host.address(*range);
            if range.size == 0 || range.size > self.config.buffer_bytes {
                return Err(StoreError("invalid 3FS object size".into()));
            }
            if !success[i] {
                streams.entry(self.stream(key)?).or_default().push(i);
            }
        }
        let waiting_writer = Instant::now();
        let mut writer = self
            .writer
            .lock()
            .map_err(|_| StoreError("3FS writer lock poisoned".into()))?;
        if let Some(metrics) = self.metrics.get() {
            metrics.observe(
                "put",
                "ring_wait",
                "ok",
                waiting_writer.elapsed().as_secs_f64(),
            );
        }
        if !writer.ring.healthy() {
            return Err(StoreError(
                "3FS writer quarantined after unresolved I/O".into(),
            ));
        }
        for (stream, positions) in streams {
            let mut cursor = 0;
            while cursor < positions.len() {
                let preparing = Instant::now();
                if writer
                    .segments
                    .get(&stream)
                    .is_some_and(|segment| segment.closed)
                {
                    seal_stream(&self.metadata, &mut writer, &stream)?;
                }
                if !writer.segments.contains_key(&stream) {
                    let directory = self.index.directory.join(&stream.0).join("segments");
                    fs::create_dir_all(&directory).map_err(failed)?;
                    let name = unique()?;
                    let id = self.metadata.register(
                        &stream.0,
                        &name,
                        &stream.1,
                        self.config.segment_bytes,
                    )?;
                    let file = OpenOptions::new()
                        .create_new(true)
                        .read(true)
                        .write(true)
                        .open(directory.join(&name))
                        .map_err(failed)?;
                    file.set_len(self.config.segment_bytes as u64)
                        .map_err(failed)?;
                    writer.segments.insert(
                        stream.clone(),
                        Segment {
                            id,
                            name,
                            file: self.api.file(file)?,
                            used: 0,
                            keys: Vec::new(),
                            frame: None,
                            updated: Instant::now(),
                            closed: false,
                        },
                    );
                }
                let segment = writer.segments.get(&stream).expect("active stream");
                let mut end = segment.used;
                let mut payload = 0;
                let mut requests = Vec::new();
                let mut publications = Vec::new();
                let mut frame_records = Vec::new();
                for &i in &positions[cursor..] {
                    if requests.len() == self.config.entries
                        || segment.keys.len() + requests.len() == MAX_SEGMENT_KEYS
                    {
                        break;
                    }
                    let range = ranges[i];
                    let offset = aligned(end);
                    let next = offset + range.size;
                    let count = requests.len() + 1;
                    let frame_end = aligned(next) + 52 + 40 * count;
                    let footer_end = aligned(frame_end) + 44 + 32 * (segment.keys.len() + count);
                    if payload + range.size > self.config.buffer_bytes
                        || footer_end > self.config.segment_bytes
                    {
                        break;
                    }
                    requests.push(Request {
                        file: segment.file.clone(),
                        offset,
                        range,
                    });
                    publications.push((
                        keys[i].clone(),
                        Location {
                            segment_id: segment.id,
                            segment: segment.name.clone(),
                            offset,
                            size: range.size,
                        },
                    ));
                    frame_records.push((Sha256::digest(keys[i].as_bytes()), offset, range.size));
                    end = next;
                    payload += range.size;
                }
                if requests.is_empty() {
                    if segment.keys.is_empty() {
                        return Err(StoreError(
                            "3FS segment cannot fit object and manifest".into(),
                        ));
                    }
                    seal_stream(&self.metadata, &mut writer, &stream)?;
                    continue;
                }
                let prepared = Instant::now();
                let written = writer.ring.run(host, &requests);
                let finished = Instant::now();
                if let Some(metrics) = self.metrics.get() {
                    let outcome = if written.is_ok() { "ok" } else { "error" };
                    metrics.observe(
                        "put",
                        "file_prepare",
                        outcome,
                        (prepared - preparing).as_secs_f64(),
                    );
                    metrics.observe(
                        "put",
                        "native_io",
                        outcome,
                        (finished - prepared).as_secs_f64(),
                    );
                }
                let completed = written?;
                drop(requests);
                let segment = writer.segments.get_mut(&stream).expect("active stream");
                let offset = aligned(end);
                let mut frame = b"TS3FR03\0".to_vec();
                frame.extend(
                    segment
                        .frame
                        .map(|offset| offset as u64)
                        .unwrap_or(u64::MAX)
                        .to_le_bytes(),
                );
                frame.extend((frame_records.len() as u32).to_le_bytes());
                for (key, offset, size) in &frame_records {
                    frame.extend(key);
                    frame.extend((*offset as u32).to_le_bytes());
                    frame.extend((*size as u32).to_le_bytes());
                }
                let checksum = Sha256::digest(&frame);
                frame.extend(checksum);
                let persisting = Instant::now();
                segment
                    .file
                    .file
                    .write_all_at(&frame, offset as u64)
                    .map_err(failed)?;
                segment.file.file.sync_all().map_err(failed)?;
                if let Some(metrics) = self.metrics.get() {
                    metrics.observe(
                        "put",
                        "manifest_sync",
                        "ok",
                        persisting.elapsed().as_secs_f64(),
                    );
                }
                segment.used = offset + frame.len();
                segment.frame = Some(offset);
                segment.updated = Instant::now();
                segment.keys.extend(
                    frame_records
                        .iter()
                        .map(|(key, _, _)| -> [u8; 32] { (*key).into() }),
                );
                let ready: Vec<_> = publications
                    .into_iter()
                    .zip(&completed)
                    .filter_map(|(record, ok)| ok.then_some(record))
                    .collect();
                let publishing = Instant::now();
                let publication = self
                    .metadata
                    .publish(&ready, segment.id, offset, frame.len());
                if let Some(metrics) = self.metrics.get() {
                    metrics.observe(
                        "put",
                        "metadata_publish",
                        if publication.is_ok() { "ok" } else { "error" },
                        publishing.elapsed().as_secs_f64(),
                    );
                }
                if let Err(error) = publication {
                    writer.segments.remove(&stream);
                    return Err(error);
                }
                for (&i, ok) in positions[cursor..].iter().zip(&completed) {
                    success[i] = *ok;
                }
                cursor += completed.len();
            }
        }
        Ok(IoResult {
            success,
            retired: true,
            object_failures: vec![false; keys.len()],
        })
    }
    fn batch_get_into(
        &self,
        keys: &[String],
        host: HostBuffer,
        ranges: &[Range],
    ) -> Result<IoResult, StoreError> {
        if keys.len() != ranges.len() {
            return Err(StoreError("ragged 3FS USRBIO get".into()));
        }
        let started = Instant::now();
        let locations = self.restore_locations(keys)?;
        let located = Instant::now();
        let lease = self.read_lanes.acquire()?;
        let lane = lease.index;
        // The reader guard drops before the lane lease makes it available.
        let mut reader = self.readers[lane]
            .lock()
            .map_err(|_| StoreError("3FS reader lock poisoned".into()))?;
        let locked = Instant::now();
        let mut requests = Vec::new();
        let mut positions = Vec::new();
        let mut success = vec![false; keys.len()];
        let mut object_failures = vec![false; keys.len()];
        for (i, (key, &range)) in keys.iter().zip(ranges).enumerate() {
            host.address(range);
            let Some(location) = &locations[i] else {
                object_failures[i] = true;
                continue;
            };
            if location.size != range.size {
                object_failures[i] = true;
                continue;
            }
            let path = self
                .namespace(key)?
                .join("segments")
                .join(&location.segment);
            let file = if let Some((_, accessed, f)) =
                reader.files.iter_mut().find(|(p, _, _)| p == &path)
            {
                *accessed = Instant::now();
                f.clone()
            } else {
                let f = match File::open(&path) {
                    Ok(f) => f,
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                        object_failures[i] = true;
                        continue;
                    }
                    Err(e) => return Err(failed(e)),
                };
                let f = self.api.file(f)?;
                if reader.files.len() == READER_FILE_CACHE_CAPACITY {
                    reader.files.pop_front();
                }
                reader.files.push_back((path, Instant::now(), f.clone()));
                f
            };
            if location.offset as u64 + location.size as u64 > file.size {
                object_failures[i] = true;
                continue;
            }
            requests.push(Request {
                file,
                offset: location.offset,
                range,
            });
            positions.push(i);
        }
        let prepared = Instant::now();
        let read = reader.ring.run(host, &requests);
        let finished = Instant::now();
        if let Some(metrics) = self.metrics.get() {
            let outcome = if read.is_ok() { "ok" } else { "error" };
            for (stage, duration) in [
                ("location_hint", located - started),
                ("ring_wait", locked - located),
                ("file_prepare", prepared - locked),
                ("native_io", finished - prepared),
            ] {
                metrics.observe("get", stage, outcome, duration.as_secs_f64());
            }
        }
        for (i, ok) in positions.into_iter().zip(read?) {
            success[i] = ok;
        }
        if let Ok(mut touches) = self.touches.lock() {
            for (location, ok) in locations.iter().zip(&success) {
                if *ok && touches.len() < 65536 {
                    if let Some(location) = location {
                        touches.insert(location.segment_id);
                    }
                }
            }
        }
        tracing::debug!(
            lane,
            objects = requests.len(),
            lock_ms = (locked - located).as_secs_f64() * 1000.0,
            metadata_ms = (located - started).as_secs_f64() * 1000.0,
            file_ms = (prepared - locked).as_secs_f64() * 1000.0,
            io_ms = prepared.elapsed().as_secs_f64() * 1000.0,
            "3FS read stages"
        );
        Ok(IoResult {
            success,
            retired: true,
            object_failures,
        })
    }

    fn remove_by_prefix(&self, prefix: &str) -> bool {
        self.query_locations
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
        let Ok(mut writer) = self.writer.lock() else {
            return false;
        };
        let streams: Vec<_> = writer
            .segments
            .keys()
            .filter(|(ns, _)| format!("{ns}_") == prefix)
            .cloned()
            .collect();
        for stream in streams {
            if seal_stream(&self.metadata, &mut writer, &stream).is_err() {
                return false;
            }
        }
        for reader in &*self.readers {
            let Ok(mut reader) = reader.lock() else {
                return false;
            };
            reader.files.clear();
        }
        if let Err(error) = self.metadata.clear(prefix) {
            tracing::warn!(%error,"3FS clear failed");
            return false;
        }
        true
    }
    fn close(&self) {
        *self.stop.0.lock().unwrap_or_else(|e| e.into_inner()) = true;
        self.stop.1.notify_all();
        if let Some(worker) = self
            .maintenance
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
        {
            let _ = worker.join();
        }
        if let Ok(mut writer) = self.writer.lock() {
            let streams: Vec<_> = writer.segments.keys().cloned().collect();
            for stream in streams {
                if let Err(error) = seal_stream(&self.metadata, &mut writer, &stream) {
                    tracing::warn!(%error,"3FS final seal failed");
                }
            }
        }
        for reader in &*self.readers {
            if let Ok(mut reader) = reader.lock() {
                reader.files.clear();
            }
        }
    }
}
impl Drop for UsrBioStore {
    fn drop(&mut self) {
        self.close();
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn freed_lane_is_available_while_another_lane_is_busy() {
        let lanes = ReadLanes::new(2);
        let busy = lanes.acquire().unwrap();
        let fast = lanes.acquire().unwrap();
        let id = fast.index;
        drop(fast);
        assert_eq!(lanes.acquire().unwrap().index, id);
        drop(busy);
    }
}
