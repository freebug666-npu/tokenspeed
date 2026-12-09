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

//! Batched location and segment lifecycle protocol; payloads stay in 3FS.
use crate::{hf3fs_usrbio::Location, StoreError};
use serde::{de::DeserializeOwned, Deserialize};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{self, OpenOptions},
    io::Write,
    path::Path,
    time::Duration,
};

pub(crate) struct MetadataClient {
    agent: ureq::Agent,
    url: String,
    storage_id: String,
    epoch: String,
}
#[derive(Deserialize)]
struct Reply {
    count: u64,
    id: u32,
}
fn failed(error: impl std::fmt::Display) -> StoreError {
    StoreError(format!("3FS metadata: {error}"))
}
// Directory-wide identities, not per-object files. Never overwrite a live identity.
fn marker(root: &Path, name: &str, value: &str) -> Result<String, StoreError> {
    let path = root.join(name);
    if !path.exists() {
        let temporary = root.join(format!(".{name}-{}", std::process::id()));
        let result = (|| {
            let mut f = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary)?;
            f.write_all(value.as_bytes())?;
            f.sync_all()?;
            match fs::hard_link(&temporary, &path) {
                Ok(()) => fs::File::open(root)?.sync_all(),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => Ok(()),
                Err(e) => Err(e),
            }
        })();
        // Only unlink a temporary created by this call, including after publication.
        if result.is_ok() {
            fs::remove_file(&temporary).map_err(failed)?;
        }
        result.map_err(failed)?;
    }
    fs::read_to_string(path).map_err(failed)
}
impl MetadataClient {
    pub(crate) fn epoch(&self) -> &str {
        &self.epoch
    }
    pub(crate) fn connect(url: &str, timeout_ms: u64, root: &Path) -> Result<Self, StoreError> {
        let uri: ureq::http::Uri = url.parse().map_err(failed)?;
        if uri.scheme_str() != Some("http")
            || uri.authority().is_none()
            || uri.authority().is_some_and(|a| a.as_str().contains('@'))
            || uri.path() != "/"
            || uri.query().is_some()
        {
            return Err(failed("expected an HTTP origin"));
        }
        let proposed = fs::read_to_string("/proc/sys/kernel/random/uuid")
            .map_err(failed)?
            .trim()
            .replace('-', "");
        let storage_id = marker(root, ".store-id", &proposed)?;
        if storage_id.len() != 32 || !storage_id.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(failed("invalid storage identity"));
        }
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_millis(timeout_ms)))
            .proxy(None)
            .max_redirects(0)
            .build()
            .into();
        #[derive(Deserialize)]
        struct Session {
            epoch: String,
        }
        let session: Session = agent
            .get(format!("{}/v3/session", url.trim_end_matches('/')))
            .call()
            .map_err(failed)?
            .body_mut()
            .read_json()
            .map_err(failed)?;
        if session.epoch.len() != 32 || !session.epoch.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(failed("invalid catalog epoch"));
        }
        if marker(root, ".catalog-epoch", &session.epoch)? != session.epoch {
            return Err(failed("Master restarted without metadata recovery; reconcile old files/quota before reuse"));
        }
        let client = Self {
            agent,
            url: url.trim_end_matches('/').to_owned(),
            storage_id,
            epoch: session.epoch,
        };
        client.lookup(&[])?;
        Ok(client)
    }
    fn post<T: DeserializeOwned>(
        &self,
        operation: &str,
        mut body: serde_json::Value,
    ) -> Result<T, StoreError> {
        body["epoch"] = json!(self.epoch);
        body["storage_id"] = json!(self.storage_id);
        self.agent
            .post(format!("{}/v3/{operation}", self.url))
            .send_json(body)
            .map_err(failed)?
            .body_mut()
            .read_json()
            .map_err(failed)
    }
    pub(crate) fn lookup(&self, keys: &[String]) -> Result<Vec<Option<Location>>, StoreError> {
        let mut groups: BTreeMap<&str, Vec<(usize, [u8; 32])>> = BTreeMap::new();
        if keys.is_empty() {
            groups.insert("", Vec::new());
        }
        for (position, key) in keys.iter().enumerate() {
            let (prefix, _) = key
                .split_once('_')
                .ok_or_else(|| failed("invalid namespace"))?;
            groups
                .entry(prefix)
                .or_default()
                .push((position, Sha256::digest(key.as_bytes()).into()));
        }
        let mut locations = vec![None; keys.len()];
        for (prefix, group) in groups {
            let found = self.lookup_group(prefix, &group)?;
            for ((position, _), location) in group.iter().zip(found) {
                locations[*position] = location;
            }
        }
        Ok(locations)
    }
    fn lookup_group(
        &self,
        prefix: &str,
        group: &[(usize, [u8; 32])],
    ) -> Result<Vec<Option<Location>>, StoreError> {
        let mut out = Vec::with_capacity(group.len());
        // The generic API serves independent objects (including PUT dedup).
        // Prefix dependency ordering belongs to resolve-prefix, not this API.
        for part in group.chunks(65536) {
            out.extend(self.lookup_frame(prefix, part)?);
        }
        Ok(out)
    }
    fn lookup_frame(
        &self,
        prefix: &str,
        group: &[(usize, [u8; 32])],
    ) -> Result<Vec<Option<Location>>, StoreError> {
        self.lookup_frame_using(&self.agent, prefix, group)
    }
    fn lookup_frame_using(
        &self,
        agent: &ureq::Agent,
        prefix: &str,
        group: &[(usize, [u8; 32])],
    ) -> Result<Vec<Option<Location>>, StoreError> {
        let mut body = b"3FR3".to_vec();
        body.extend(self.epoch.as_bytes());
        body.extend(self.storage_id.as_bytes());
        body.extend((prefix.len() as u32).to_le_bytes());
        body.extend(prefix.as_bytes());
        body.extend((group.len() as u32).to_le_bytes());
        for (_, key) in group {
            body.extend(key);
        }
        let bytes = agent
            .post(format!("{}/v3/resolve", self.url))
            .send(body.as_slice())
            .map_err(failed)?
            .body_mut()
            .read_to_vec()
            .map_err(failed)?;
        Self::decode_locations(&bytes, group.len(), false).map(|(locations, _)| locations)
    }
    fn decode_locations(
        bytes: &[u8],
        count: usize,
        allow_unexamined: bool,
    ) -> Result<(Vec<Option<Location>>, Vec<bool>), StoreError> {
        let mut locations = vec![None; count];
        let mut examined = vec![true; count];
        if bytes.len() < 8
            || &bytes[..4] != b"3FL3"
            || u32::from_le_bytes(bytes[4..8].try_into().expect("count")) as usize != count
        {
            return Err(failed("invalid binary lookup response"));
        }
        let mut remaining = &bytes[8..];
        for position in 0..count {
            let Some((&present, tail)) = remaining.split_first() else {
                return Err(failed("truncated lookup"));
            };
            remaining = tail;
            match present {
                0 => {}
                2 if allow_unexamined => {
                    examined[position] = false;
                }
                1 => {
                    if remaining.len() < 44 {
                        return Err(failed("truncated location"));
                    }
                    let location = Location {
                        segment_id: u32::from_le_bytes(remaining[..4].try_into().expect("id")),
                        segment: std::str::from_utf8(&remaining[4..36])
                            .map_err(failed)?
                            .to_owned(),
                        offset: u32::from_le_bytes(remaining[36..40].try_into().expect("offset"))
                            as usize,
                        size: u32::from_le_bytes(remaining[40..44].try_into().expect("length"))
                            as usize,
                    };
                    if !location.valid() {
                        return Err(failed("invalid location"));
                    }
                    locations[position] = Some(location);
                    remaining = &remaining[44..];
                }
                _ => return Err(failed("invalid presence marker")),
            }
        }
        if !remaining.is_empty() {
            return Err(failed("trailing lookup data"));
        }
        Ok((locations, examined))
    }
    pub(crate) fn resolve_prefix(
        &self,
        keys: &[String],
        query: &crate::prefix::PrefixQuery,
    ) -> Result<(Vec<Option<Location>>, Vec<bool>), StoreError> {
        query.validate(keys.len())?;
        if keys.len() > 65536 {
            return Err(failed("prefix inventory exceeds protocol bound"));
        }
        let prefix = keys
            .first()
            .and_then(|key| key.split_once('_').map(|v| v.0))
            .ok_or_else(|| failed("empty prefix inventory"))?;
        if prefix.len() > 255
            || keys
                .iter()
                .any(|key| key.split_once('_').map(|v| v.0) != Some(prefix))
        {
            return Err(failed("prefix query spans namespaces"));
        }
        let mut body = b"3FP3".to_vec();
        body.extend(self.epoch.as_bytes());
        body.extend(self.storage_id.as_bytes());
        body.extend((prefix.len() as u32).to_le_bytes());
        body.extend(prefix.as_bytes());
        body.extend((keys.len() as u32).to_le_bytes());
        let mut namespace_hash = Sha256::new();
        namespace_hash.update(prefix.as_bytes());
        namespace_hash.update(b"_");
        for key in keys {
            // The immutable namespace prefix is shared by every object. Cloning
            // its hash state preserves the existing digest exactly.
            let mut hash = namespace_hash.clone();
            hash.update(&key.as_bytes()[prefix.len() + 1..]);
            body.extend(hash.finalize());
        }
        body.extend((query.history.len() as u32).to_le_bytes());
        for item in &query.history {
            body.extend(item.before_tokens.to_le_bytes());
            body.extend(item.end_tokens.to_le_bytes());
            body.extend((item.key_index as u32).to_le_bytes());
        }
        body.extend((query.checkpoints.len() as u32).to_le_bytes());
        for point in &query.checkpoints {
            body.extend(point.tokens.to_le_bytes());
            body.extend((point.key_indices.len() as u32).to_le_bytes());
            for &index in &point.key_indices {
                body.extend((index as u32).to_le_bytes());
            }
        }
        let bytes = self
            .agent
            .post(format!("{}/v3/resolve-prefix", self.url))
            .send(body.as_slice())
            .map_err(failed)?
            .body_mut()
            .read_to_vec()
            .map_err(failed)?;
        if bytes.len() < 16
            || &bytes[..4] != b"3FQ3"
            || u32::from_le_bytes(bytes[12..16].try_into().expect("count")) as usize != keys.len()
        {
            return Err(failed("invalid prefix response"));
        }
        // Reuse the exact location parser; no second RPC, hashing, or descriptor preparation.
        let mut frame = b"3FL3".to_vec();
        frame.extend(&bytes[12..]);
        Self::decode_locations(&frame, keys.len(), true)
    }
    pub(crate) fn register(
        &self,
        prefix: &str,
        uuid: &str,
        kind: &str,
        capacity: usize,
    ) -> Result<u32, StoreError> {
        let reply: Reply = self.post(
            "register",
            json!({"prefix":prefix,"uuid":uuid,"kind":kind,"capacity":capacity}),
        )?;
        if reply.id == 0 {
            return Err(failed("invalid segment id"));
        }
        Ok(reply.id)
    }
    pub(crate) fn seal(
        &self,
        id: u32,
        bytes: usize,
        manifest_offset: usize,
        manifest_bytes: usize,
    ) -> Result<(), StoreError> {
        let _:Reply=self.post("seal",json!({"id":id,"bytes":bytes,"manifest_offset":manifest_offset,"manifest_bytes":manifest_bytes}))?;
        Ok(())
    }
    pub(crate) fn publish(
        &self,
        records: &[(String, Location)],
        id: u32,
        frame_offset: usize,
        frame_bytes: usize,
    ) -> Result<(), StoreError> {
        let reply:Reply=self.post("publish",json!({"records":records,"id":id,"manifest_offset":frame_offset,"manifest_bytes":frame_bytes}))?;
        if reply.count != records.len() as u64 {
            return Err(failed("incomplete publication"));
        }
        Ok(())
    }
    pub(crate) fn touch(&self, ids: &[u32]) -> Result<(), StoreError> {
        if ids.is_empty() {
            return Ok(());
        }
        let _: Reply = self.post("touch", json!({"ids":ids}))?;
        Ok(())
    }
    pub(crate) fn heartbeat(&self, ids: &[u32]) -> Result<Vec<u32>, StoreError> {
        if ids.is_empty() {
            return Ok(Vec::new());
        }
        #[derive(Deserialize)]
        struct Status {
            retired: Vec<u32>,
        }
        let status: Status = self.post("heartbeat", json!({"ids": ids}))?;
        Ok(status.retired)
    }
    pub(crate) fn clear(&self, prefix: &str) -> Result<(), StoreError> {
        let prefix = prefix
            .strip_suffix('_')
            .ok_or_else(|| failed("clear requires complete namespace prefix"))?;
        let _: Reply = self.post("clear", json!({"prefix":prefix}))?;
        Ok(())
    }
}

#[cfg(test)]
mod wire_tests {
    use super::*;
    use std::{
        io::{BufRead, BufReader, Read},
        net::TcpListener,
        sync::{
            atomic::{AtomicUsize, Ordering},
            Arc, Condvar, Mutex,
        },
        thread,
        time::Instant,
    };

    struct Server {
        client: MetadataClient,
        task: thread::JoinHandle<()>,
        seen: Arc<AtomicUsize>,
        peak: Arc<AtomicUsize>,
    }
    fn server(expected: usize, fail: Option<&'static str>, sparse: bool, parallel: bool) -> Server {
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = socket.local_addr().unwrap();
        socket.set_nonblocking(true).unwrap();
        let seen = Arc::new(AtomicUsize::new(0));
        let pending = Arc::new(AtomicUsize::new(0));
        let peak = Arc::new(AtomicUsize::new(0));
        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let task = {
            let seen = seen.clone();
            let peak = peak.clone();
            thread::spawn(move || {
                let mut jobs = Vec::new();
                let deadline = Instant::now() + Duration::from_secs(3);
                while jobs.len() < expected {
                    let (socket, _) = match socket.accept() {
                        Ok(v) => v,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            assert!(Instant::now() < deadline, "missing namespace request");
                            thread::sleep(Duration::from_millis(1));
                            continue;
                        }
                        Err(e) => panic!("{e}"),
                    };
                    let seen = seen.clone();
                    let pending = pending.clone();
                    let peak = peak.clone();
                    let gate = gate.clone();
                    jobs.push(thread::spawn(move || {
                        socket
                            .set_read_timeout(Some(Duration::from_secs(2)))
                            .unwrap();
                        let mut r = BufReader::new(socket);
                        let mut length = 0;
                        loop {
                            let mut line = String::new();
                            r.read_line(&mut line).unwrap();
                            assert!(!line.is_empty());
                            if line == "\r\n" {
                                break;
                            }
                            if let Some((name, value)) = line.split_once(':') {
                                if name.eq_ignore_ascii_case("content-length") {
                                    length = value.trim().parse().unwrap();
                                }
                            }
                        }
                        let mut body = vec![0; length];
                        r.read_exact(&mut body).unwrap();
                        assert_eq!(&body[..4], b"3FR3");
                        let n = u32::from_le_bytes(body[68..72].try_into().unwrap()) as usize;
                        let prefix = std::str::from_utf8(&body[72..72 + n]).unwrap();
                        let rows =
                            u32::from_le_bytes(body[72 + n..76 + n].try_into().unwrap()) as usize;
                        let active = pending.fetch_add(1, Ordering::SeqCst) + 1;
                        peak.fetch_max(active, Ordering::SeqCst);
                        let total = seen.fetch_add(1, Ordering::SeqCst) + 1;
                        let (m, cv) = &*gate;
                        let mut open = m.lock().unwrap();
                        if total >= if parallel { expected.min(8) } else { 1 } {
                            *open = true;
                            cv.notify_all();
                        }
                        let (open, _) = cv
                            .wait_timeout_while(open, Duration::from_millis(1200), |v| !*v)
                            .unwrap();
                        assert!(*open, "wire parts were queried serially");
                        drop(open);
                        let mut reply = b"3FL3".to_vec();
                        reply.extend((rows as u32).to_le_bytes());
                        for i in 0..rows {
                            let hash = &body[76 + n + i * 32..108 + n + i * 32];
                            if sparse && hash[0] == 0 {
                                reply.push(0);
                                continue;
                            }
                            reply.push(1);
                            reply.extend((prefix.as_bytes()[0] as u32).to_le_bytes());
                            reply.extend(
                                hash[..16]
                                    .iter()
                                    .map(|v| format!("{v:02x}"))
                                    .collect::<String>()
                                    .as_bytes(),
                            );
                            reply.extend(((i * 128) as u32).to_le_bytes());
                            reply.extend(128u32.to_le_bytes());
                        }
                        let status = if fail == Some(prefix) {
                            "503 Service Unavailable"
                        } else {
                            "200 OK"
                        };
                        let socket = r.get_mut();
                        write!(
                            socket,
                            "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            reply.len()
                        )
                        .unwrap();
                        socket.write_all(&reply).unwrap();
                        pending.fetch_sub(1, Ordering::SeqCst);
                    }));
                }
                for task in jobs {
                    task.join().unwrap();
                }
            })
        };
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(2)))
            .proxy(None)
            .build()
            .into();
        Server {
            client: MetadataClient {
                agent,
                url: format!("http://{address}"),
                storage_id: "0".repeat(32),
                epoch: "1".repeat(32),
            },
            task,
            seen,
            peak,
        }
    }

    #[test]
    fn independent_objects_preserve_exact_key_order_and_missing_rows() {
        let server = server(1, None, true, false);
        let keys: Vec<_> = (0..1025).map(|i| format!("a_{i}")).collect();
        let rows = server.client.lookup(&keys).unwrap();
        server.task.join().unwrap();
        assert_eq!(rows.len(), keys.len());
        let mut missing = 0;
        for (key, row) in keys.iter().zip(rows) {
            let hash = Sha256::digest(key.as_bytes());
            if hash[0] == 0 {
                assert!(row.is_none());
                missing += 1;
            } else {
                assert_eq!(row.unwrap().segment, format!("{hash:x}")[..32]);
            }
        }
        assert!(missing > 0);
        assert_eq!(server.seen.load(Ordering::SeqCst), 1);
        assert_eq!(server.peak.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn small_query_uses_one_inline_rpc() {
        let server = server(1, None, false, false);
        let rows = server.client.lookup(&["a_0".into(), "a_1".into()]).unwrap();
        server.task.join().unwrap();
        assert_eq!(rows.len(), 2);
        assert_eq!(server.seen.load(Ordering::SeqCst), 1);
        assert_eq!(server.peak.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn malformed_reply_returns_no_partial_lookup() {
        let server = server(1, Some("a"), false, false);
        let keys: Vec<_> = (0..1536).map(|i| format!("a_{i}")).collect();
        let result = server.client.lookup(&keys);
        server.task.join().unwrap();
        assert!(result.is_err());
        assert_eq!(server.seen.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn independent_objects_do_not_create_parallel_resolve_requests() {
        let server = server(1, None, false, false);
        let keys: Vec<_> = (0..8192).map(|i| format!("a_{i}")).collect();
        let rows = server.client.lookup(&keys).unwrap();
        server.task.join().unwrap();
        assert_eq!(rows.len(), 8192);
        assert_eq!(server.seen.load(Ordering::SeqCst), 1);
        assert_eq!(server.peak.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn multiple_namespaces_retain_the_original_key_mapping() {
        let server = server(3, None, false, false);
        let keys = ["c_0", "a_1", "b_0", "a_0"].map(str::to_owned);
        let rows = server.client.lookup(&keys).unwrap();
        server.task.join().unwrap();
        for (key, row) in keys.iter().zip(rows) {
            assert_eq!(
                row.unwrap().segment,
                format!("{:x}", Sha256::digest(key.as_bytes()))[..32]
            );
        }
        assert_eq!(server.peak.load(Ordering::SeqCst), 1);
    }
}

#[cfg(test)]
mod wire_native_tests {
    use super::*;
    use crate::{
        hf3fs_usrbio::{UsrBioConfig, UsrBioStore},
        HostBuffer, Range, Store,
    };
    use std::{path::PathBuf, thread, time::Instant};
    #[test]
    #[ignore = "requires real 3FS, a metadata Master and an isolated test directory"]
    fn native_wire_parallel_latency() {
        // Keep the original per-key preparation in the timed baseline too.
        fn baseline(
            client: &MetadataClient,
            keys: &[String],
        ) -> Result<Vec<Option<Location>>, StoreError> {
            let mut groups: BTreeMap<&str, Vec<(usize, [u8; 32])>> = BTreeMap::new();
            for (position, key) in keys.iter().enumerate() {
                let (prefix, _) = key
                    .split_once('_')
                    .ok_or_else(|| failed("invalid namespace"))?;
                groups
                    .entry(prefix)
                    .or_default()
                    .push((position, Sha256::digest(key.as_bytes()).into()));
            }
            let mut out = vec![None; keys.len()];
            for (prefix, group) in groups {
                let rows = client.lookup_frame(prefix, &group)?;
                for ((position, _), row) in group.iter().zip(rows) {
                    out[*position] = row;
                }
            }
            Ok(out)
        }

        let directory = PathBuf::from(std::env::var("TS_HF3FS_TEST_DIRECTORY").unwrap());
        let url = std::env::var("TS_HF3FS_TEST_METADATA_URL").unwrap();
        let session: serde_json::Value = ureq::get(format!("{url}/v3/session"))
            .call()
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap();
        let epoch = session["epoch"].as_str().unwrap();
        let config = UsrBioConfig {
            library: PathBuf::from(std::env::var("TS_HF3FS_TEST_LIBRARY").unwrap()),
            entries: 16,
            buffer_bytes: 8 << 20,
            timeout_ms: 10000,
            segment_bytes: 64 << 20,
            read_rings: 2,
            metadata_server_url: Some(url.clone()),
            metadata_timeout_ms: 5000,
            metadata_cluster_id: "".into(),
            metadata_discovery_library: None,
            group_kinds: vec!["full_history".into(), "state".into()],
            seal_idle_ms: 5000,
            fd_idle_ms: 1000,
        };
        let store = UsrBioStore::connect_at_epoch(&directory, config, Some(epoch)).unwrap();
        let prefix = format!(
            "tsl3-{:x}",
            Sha256::digest(format!("wire-{}-{:?}", std::process::id(), Instant::now()).as_bytes())
        );
        let key = |n: usize| {
            format!(
                "{prefix}_{:x}|g{}|o0|r0|c0",
                Sha256::digest(n.to_string().as_bytes()),
                n % 2
            )
        };
        let written: Vec<_> = (0..2048).map(key).collect();
        let source: Vec<u8> = (0..2048 * 4096).map(|i| (i % 251) as u8).collect();
        let ranges: Vec<_> = (0..2048)
            .map(|i| Range {
                offset: i * 4096,
                size: 4096,
            })
            .collect();
        let result = store
            .batch_put_from(
                &written,
                HostBuffer {
                    base: source.as_ptr() as usize,
                    len: source.len(),
                },
                &ranges,
            )
            .unwrap();
        assert!(result.retired && result.success.iter().all(|v| *v));
        let root = directory.join("usrbio-segment-v3/epochs").join(epoch);
        let parallel = MetadataClient::connect(&url, 5000, &root).unwrap();
        let mut samples = Vec::new();
        for n in [16, 512, 2048] {
            for pattern in ["hit", "alternating", "miss"] {
                let keys: Vec<_> = (0..n)
                    .map(|i| {
                        key(
                            if pattern == "miss" || (pattern == "alternating" && i % 2 == 1) {
                                4096 + i
                            } else {
                                i
                            },
                        )
                    })
                    .collect();
                let expected: Vec<_> = (0..n)
                    .map(|i| pattern == "hit" || (pattern == "alternating" && i % 2 == 0))
                    .collect();
                for idle in [false, true] {
                    // Ordinary and bulk pools preserve their own connection state.
                    // Both use the exact same already-selected keys and responses.
                    for _ in 0..4 {
                        assert_eq!(
                            baseline(&parallel, &keys)
                                .unwrap()
                                .iter()
                                .map(Option::is_some)
                                .collect::<Vec<_>>(),
                            expected
                        );
                        assert_eq!(
                            parallel
                                .lookup(&keys)
                                .unwrap()
                                .iter()
                                .map(Option::is_some)
                                .collect::<Vec<_>>(),
                            expected
                        );
                    }
                    for sample in 0..4 {
                        for mode in if sample % 2 == 0 {
                            [false, true]
                        } else {
                            [true, false]
                        } {
                            if idle {
                                thread::sleep(Duration::from_millis(1050));
                            }
                            let started = Instant::now();
                            let found = if mode {
                                parallel.lookup(&keys).unwrap()
                            } else {
                                baseline(&parallel, &keys).unwrap()
                            };
                            let ms = started.elapsed().as_secs_f64() * 1000.;
                            assert_eq!(
                                found.iter().map(Option::is_some).collect::<Vec<_>>(),
                                expected
                            );
                            samples.push(serde_json::json!({"keys":n,"pattern":pattern,"idle":idle,"parallel":mode,"sample":sample,"ms":ms}));
                        }
                    }
                }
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
        assert!(result.retired && result.success.iter().all(|v| *v));
        assert_eq!(source, restored);
        store.close();
        println!(
            "WIRE_LATENCY {}",
            serde_json::json!({"samples":samples,"verified_bytes":source.len()})
        );
    }
}

#[cfg(test)]
mod prefix_integration_tests {
    use super::*;
    use crate::prefix::{CheckpointDependency, HistoryDependency, PrefixQuery};
    use std::{
        net::TcpListener,
        process::{Command, Stdio},
        time::Instant,
    };
    struct Master(std::process::Child);
    impl Drop for Master {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    #[test]
    #[ignore = "requires the separately built local 3FS index executable"]
    fn real_master_prefix_contract_and_long_request_latency() {
        let executable = std::env::var("TS_TEST_3FS_INDEX_BINARY").expect("local index executable");
        let socket = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = socket.local_addr().unwrap().port();
        drop(socket);
        let _master = Master(
            Command::new(executable)
                .args([
                    "--bind",
                    "127.0.0.1",
                    "--port",
                    &port.to_string(),
                    "--threads",
                    "2",
                    "--persistence-mode",
                    "memory",
                    "--gc-mode",
                    "off",
                    "--quota-bytes",
                    "1073741824",
                    "--max-keys",
                    "500000",
                    "--max-memory-bytes",
                    "134217728",
                ])
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        );
        struct Directory(std::path::PathBuf);
        impl Drop for Directory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let root = Directory(std::env::temp_dir().join(format!(
                "ts-prefix-wire-{}",
                fs::read_to_string("/proc/sys/kernel/random/uuid")
                    .unwrap()
                    .trim()
            )));
        fs::create_dir(&root.0).unwrap();
        let url = format!("http://127.0.0.1:{port}");
        let deadline = Instant::now() + Duration::from_secs(5);
        let client = loop {
            match MetadataClient::connect(&url, 5000, &root.0) {
                Ok(client) => break client,
                Err(error) => {
                    assert!(Instant::now() < deadline, "{error}");
                    std::thread::sleep(Duration::from_millis(10));
                }
            }
        };
        let prefix = format!("tsl3-{}", "b".repeat(64));
        for pages in [16usize, 128, 782, 3907, 7813] {
            let keys: Vec<_> = (0..pages * 3)
                .map(|i| format!("{prefix}_n{pages}-k{i}"))
                .collect();
            let uuid = format!("{pages:032x}");
            let segment = client
                .register(&prefix, &uuid, "full_history", pages * 256)
                .unwrap();
            for pattern in [
                "all",
                "middle_gap",
                "late_gap",
                "short_state",
                "sparse_state",
                "miss",
            ] {
                // Use fresh immutable keys per pattern; no cross-request result cache.
                let suffix = format!("-{}", pattern);
                let objects: Vec<_> = keys.iter().map(|k| format!("{k}{suffix}")).collect();
                let full_limit = match pattern {
                    "middle_gap" => pages / 2,
                    "late_gap" => pages - 1,
                    "miss" => 0,
                    _ => pages,
                };
                let present: Vec<_> = (0..pages * 3)
                    .map(|i| {
                        if i < pages {
                            i < full_limit
                        } else {
                            let boundary = (i - pages) / 2 + 1;
                            match pattern {
                                "short_state" => boundary == pages.min(64),
                                "sparse_state" => boundary % 17 == 0,
                                "miss" => false,
                                _ => true,
                            }
                        }
                    })
                    .collect();
                let records: Vec<_> = objects
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| present[*i])
                    .map(|(i, key)| {
                        (
                            key.clone(),
                            Location {
                                segment: uuid.clone(),
                                offset: i * 64,
                                size: 64,
                                segment_id: segment,
                            },
                        )
                    })
                    .collect();
                if !records.is_empty() {
                    client.publish(&records, segment, pages * 192, 32).unwrap();
                }
                let query = PrefixQuery {
                    history: (0..pages)
                        .map(|i| HistoryDependency {
                            before_tokens: (i * 128) as u32,
                            end_tokens: ((i + 1) * 128) as u32,
                            key_index: i,
                        })
                        .collect(),
                    checkpoints: (1..=pages)
                        .rev()
                        .map(|i| CheckpointDependency {
                            tokens: (i * 128) as u32,
                            key_indices: vec![pages + (i - 1) * 2, pages + (i - 1) * 2 + 1],
                        })
                        .collect(),
                };
                let expected = query.select(&present).unwrap();
                let mut times = Vec::new();
                for _ in 0..100 {
                    let started = Instant::now();
                    let (found, examined) = client.resolve_prefix(&objects, &query).unwrap();
                    times.push(started.elapsed().as_secs_f64() * 1000.0);
                    assert_eq!(found.len(), examined.len());
                    if full_limit == 0 {
                        assert_eq!(examined.iter().filter(|&&v| v).count(), 1);
                    }
                    assert_eq!(
                        found.iter().map(Option::is_some).collect::<Vec<_>>(),
                        expected,
                        "{pages}/{pattern}"
                    );
                }
                times.sort_by(f64::total_cmp);
                println!(
                    "PREFIX_WIRE pages={pages} pattern={pattern} p50_ms={:.3} p95_ms={:.3}",
                    times[50], times[94]
                );
            }
        }
        let original = client.epoch.clone();
        let stale = MetadataClient {
            agent: client.agent.clone(),
            url: client.url.clone(),
            storage_id: client.storage_id.clone(),
            epoch: "0".repeat(32),
        };
        let query = PrefixQuery {
            history: vec![],
            checkpoints: vec![],
        };
        assert!(stale
            .resolve_prefix(&[format!("{prefix}_stale")], &query)
            .is_err());
        assert_eq!(client.epoch, original);
    }
}
