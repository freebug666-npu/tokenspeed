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

//! Bounded native SSD metadata and prepare/release RPCs.
//!
//! Calls block and belong on storage/read workers, never the control thread.
//! A prepared lease owns registered memory at the storage provider. Only a
//! `ReadingLease` exposes addresses: dropping it without proof of retirement
//! leaves cleanup to the provider's GC, rather than freeing a DMA source early.

use serde::{de::DeserializeOwned, Deserialize};
use serde_json::{json, Value};
use std::{
    ffi::{c_char, c_int, CStr, CString},
    path::Path,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

/// A protocol, transport, or bounded-input error.
#[derive(Debug, thiserror::Error)]
#[error("offload RPC: {0}")]
pub struct Error(pub String);

/// A complete SSD replica the master reports. This is not a source pin.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct Replica {
    /// Provider RPC endpoint for preparation and release.
    pub endpoint: String,
    /// Exact object size at the SSD replica.
    pub bytes: u64,
    /// Exact SSD incarnation; [0, 0] denotes the legacy unversioned layout.
    pub generation: [u64; 2],
}

mod prefix_key;
pub use prefix_key::PrefixKey;

/// One immutable object named by a combined prefix query.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PrefixObject {
    /// Immutable object key.
    pub key: PrefixKey,
    /// Expected complete object size in bytes.
    pub size: u64,
}
/// Required object indices at one logical position.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PrefixEntry {
    /// Logical token boundary.
    pub position: i32,
    /// Object indices or protected result rows.
    pub objects: Vec<u32>,
}
/// A coherent source layout, with ascending Full KV and descending checkpoints.
#[derive(Debug, Clone, serde::Serialize)]
pub struct PrefixLayout {
    /// Largest candidate boundary in this source layout.
    pub max_tokens: i32,
    /// Prefix page granularity in tokens.
    pub page_size: i32,
    /// Ascending Full KV pages.
    pub full_kv: Vec<PrefixEntry>,
    /// Descending checkpoint dependency groups.
    pub checkpoints: Vec<PrefixEntry>,
}
/// Keys are shared by index; no Full prefix is copied for every State candidate.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct PrefixQuery {
    /// Maximum metadata keys per internal Master batch, not a token cap.
    pub max_batch_objects: usize,
    /// Object indices or protected result rows.
    pub objects: Vec<PrefixObject>,
    /// Independent coherent source layouts.
    pub layouts: Vec<PrefixLayout>,
}
/// Only protected readable replicas are returned by the combined RPC.
#[derive(Debug, Clone)]
pub struct PrefixResult {
    /// Object indices or protected result rows.
    pub objects: Vec<(usize, Vec<Replica>)>,
    /// Confirmed continuous Full upper bound per source layout.
    pub full_tokens: Vec<i32>,
    /// Largest complete checkpoint per source layout.
    pub checkpoint_tokens: Vec<i32>,
    /// Unique objects whose metadata was inspected.
    pub queried_objects: u64,
    /// Unique objects successfully protected for reading.
    pub protected_objects: u64,
}

/// Memory prepared at one storage owner under its native buffer lease.
#[derive(Debug, Clone, Deserialize, PartialEq, Eq)]
pub struct Ready {
    /// Opaque local handle bound to the original provider connection.
    pub batch_id: u64,
    /// Registered object addresses, in preparation key order.
    pub addresses: Vec<u64>,
    /// Transfer engine session registering the addresses.
    pub session: String,
    /// Provider buffer lifetime advertised by preparation.
    pub ttl_ms: u64,
}

type Call = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char) -> *mut c_char;
type Free = unsafe extern "C" fn(*mut c_char);

type PrefixBinaryCall =
    unsafe extern "C" fn(*const c_char, *const c_char, *const u8, usize, *mut usize) -> *mut c_char;

fn endpoint_parts(endpoint: &str, metadata: bool) -> Result<(CString, CString), Error> {
    let (host, port) = if metadata && endpoint.starts_with("etcd://") {
        (endpoint, "")
    } else {
        let (host, port) = endpoint
            .rsplit_once(':')
            .ok_or_else(|| Error("invalid endpoint".into()))?;
        if host.is_empty() || port.parse::<u16>().ok().is_none_or(|p| p == 0) {
            return Err(Error("invalid endpoint".into()));
        }
        (host, port)
    };
    let host = CString::new(host.trim_start_matches('[').trim_end_matches(']'))
        .map_err(|e| Error(e.to_string()))?;
    let port = CString::new(port).map_err(|e| Error(e.to_string()))?;
    Ok((host, port))
}

struct Response<'a> {
    ptr: *mut c_char,
    client: &'a Client,
}
impl<'a> Response<'a> {
    fn new(ptr: *mut c_char, client: &'a Client) -> Result<Self, Error> {
        if ptr.is_null() {
            return Err(Error("bridge allocation failed".into()));
        }
        Ok(Self { ptr, client })
    }
}
impl Drop for Response<'_> {
    fn drop(&mut self) {
        unsafe { (self.client.free)(self.ptr) };
    }
}

#[derive(Deserialize)]
struct PrefixRow {
    index: usize,
    ssd: Vec<Replica>,
}

#[derive(Deserialize)]
struct PrefixReply {
    objects: Vec<PrefixRow>,
    full_tokens: Vec<i32>,
    checkpoint_tokens: Vec<i32>,
    queried_objects: u64,
    protected_objects: u64,
    timing_seconds: std::collections::HashMap<String, f64>,
    error: Option<Value>,
    remote_error: Option<Value>,
}

fn encode_prefix_request(
    query: &PrefixQuery,
    tenant: &str,
    timeout: Duration,
    compact: bool,
) -> Result<Vec<u8>, Error> {
    fn count(out: &mut Vec<u8>, n: usize) -> Result<(), Error> {
        let n = u32::try_from(n).map_err(|_| Error("prefix binary count overflow".into()))?;
        out.extend(n.to_le_bytes());
        Ok(())
    }
    fn entries(out: &mut Vec<u8>, entries: &[PrefixEntry]) -> Result<(), Error> {
        count(out, entries.len())?;
        for entry in entries {
            out.extend(entry.position.to_le_bytes());
            count(out, entry.objects.len())?;
            for &i in &entry.objects {
                out.extend(i.to_le_bytes());
            }
        }
        Ok(())
    }
    let mut out = Vec::with_capacity(query.objects.len() * if compact { 24 } else { 128 });
    out.extend((timeout_ms(timeout)? as u32).to_le_bytes());
    count(&mut out, query.max_batch_objects)?;
    count(&mut out, tenant.len())?;
    out.extend_from_slice(tenant.as_bytes());
    if compact {
        let direct =
            query
                .objects
                .first()
                .and_then(|o| o.key.table())
                .and_then(|(table, index)| {
                    (index == 0
                        && table.objects.len() == query.objects.len()
                        && query.objects.iter().enumerate().all(|(i, o)| {
                            o.key
                                .table()
                                .is_some_and(|(t, j)| std::ptr::eq(table, t) && i == j)
                        }))
                    .then_some(table)
                });
        if let Some(table) = direct {
            for (kind, values) in table.dictionaries.iter().enumerate() {
                if values
                    .iter()
                    .any(|value| !prefix_key::valid_component(value, kind))
                {
                    return Err(Error("invalid compact query component".into()));
                }
                count(&mut out, values.len())?;
                for value in values {
                    count(&mut out, value.len())?;
                    out.extend_from_slice(value.as_bytes());
                }
            }
            count(&mut out, query.objects.len())?;
            for (object, parts) in query.objects.iter().zip(&table.objects) {
                let [p, h, s] = parts.names;
                if table.dictionaries[0][p as usize].len()
                    + table.dictionaries[1][h as usize].len()
                    + table.dictionaries[2][s as usize].len()
                    + 1
                    > 4096
                {
                    return Err(Error("oversized compact query key".into()));
                }
                out.extend(p.to_le_bytes());
                out.extend(h.to_le_bytes());
                out.extend(s.to_le_bytes());
                out.extend(object.size.to_le_bytes());
            }
        } else {
            #[derive(Default)]
            struct Dictionary<'a> {
                values: Vec<&'a str>,
                content: std::collections::HashMap<&'a str, u32>,
                pointers: std::collections::HashMap<*const str, u32>,
            }
            impl<'a> Dictionary<'a> {
                fn intern(&mut self, value: &'a str) -> u32 {
                    let ptr = value as *const str;
                    if let Some(&index) = self.pointers.get(&ptr) {
                        return index;
                    }
                    let next = self.values.len() as u32;
                    let index = *self.content.entry(value).or_insert_with(|| {
                        self.values.push(value);
                        next
                    });
                    self.pointers.insert(ptr, index);
                    index
                }
            }
            let mut prefixes = Dictionary::default();
            let mut hashes = Dictionary::default();
            let mut suffixes = Dictionary::default();
            let mut objects = Vec::with_capacity(query.objects.len());
            for object in &query.objects {
                let (prefix, hash, suffix) = object
                    .key
                    .components()
                    .ok_or_else(|| Error("compact query requires component keys".into()))?;
                if prefix
                    .len()
                    .saturating_add(hash.len())
                    .saturating_add(suffix.len())
                    .saturating_add(1)
                    > 4096
                {
                    return Err(Error("oversized compact query key".into()));
                }
                objects.push((
                    prefixes.intern(prefix),
                    hashes.intern(hash),
                    suffixes.intern(suffix),
                    object.size,
                ));
            }
            for (kind, dictionary) in [&prefixes, &hashes, &suffixes].into_iter().enumerate() {
                if dictionary
                    .values
                    .iter()
                    .any(|value| !prefix_key::valid_component(value, kind))
                {
                    return Err(Error("invalid compact query component".into()));
                }
                count(&mut out, dictionary.values.len())?;
                for value in &dictionary.values {
                    count(&mut out, value.len())?;
                    out.extend_from_slice(value.as_bytes());
                }
            }
            count(&mut out, objects.len())?;
            for (prefix, hash, suffix, size) in objects {
                out.extend(prefix.to_le_bytes());
                out.extend(hash.to_le_bytes());
                out.extend(suffix.to_le_bytes());
                out.extend(size.to_le_bytes());
            }
        }
    } else {
        count(&mut out, query.objects.len())?;
        for object in &query.objects {
            count(&mut out, object.key.len())?;
            out.extend_from_slice(object.key.as_bytes());
            out.extend(object.size.to_le_bytes());
        }
    }
    count(&mut out, query.layouts.len())?;
    for layout in &query.layouts {
        out.extend(layout.max_tokens.to_le_bytes());
        out.extend(layout.page_size.to_le_bytes());
        entries(&mut out, &layout.full_kv)?;
        entries(&mut out, &layout.checkpoints)?;
    }
    Ok(out)
}

fn decode_prefix_reply(mut bytes: &[u8], max_objects: usize) -> Result<PrefixReply, Error> {
    fn truncated() -> Error {
        Error("truncated prefix binary reply".into())
    }
    fn field<const N: usize>(bytes: &mut &[u8]) -> Result<[u8; N], Error> {
        let (value, rest) = bytes.split_first_chunk::<N>().ok_or_else(truncated)?;
        *bytes = rest;
        Ok(*value)
    }
    fn count(bytes: &mut &[u8], limit: usize, item_min_bytes: usize) -> Result<usize, Error> {
        let value = u32::from_le_bytes(field(bytes)?) as usize;
        if value > limit || value > bytes.len() / item_min_bytes {
            return Err(Error("invalid prefix binary reply count".into()));
        }
        Ok(value)
    }
    match field::<1>(&mut bytes)? {
        [0] => {}
        [1] => return Err(Error(String::from_utf8_lossy(bytes).into_owned())),
        _ => return Err(Error("invalid prefix binary reply status".into())),
    }
    let queried_objects = u64::from_le_bytes(field(&mut bytes)?);
    let protected_objects = u64::from_le_bytes(field(&mut bytes)?);
    let mut timing_seconds = std::collections::HashMap::new();
    for phase in ["discovery", "connect", "rpc"] {
        timing_seconds.insert(phase.into(), f64::from_le_bytes(field(&mut bytes)?));
    }
    let layouts = count(&mut bytes, 16, 8)?;
    let full_tokens: Vec<_> = (0..layouts)
        .map(|_| field(&mut bytes).map(i32::from_le_bytes))
        .collect::<Result<_, _>>()?;
    let checkpoint_tokens: Vec<_> = (0..layouts)
        .map(|_| field(&mut bytes).map(i32::from_le_bytes))
        .collect::<Result<_, _>>()?;
    let rows = count(&mut bytes, max_objects, 8)?;
    let mut objects = Vec::with_capacity(rows);
    for _ in 0..rows {
        let index = u32::from_le_bytes(field(&mut bytes)?) as usize;
        let replicas = count(&mut bytes, usize::MAX, 28)?;
        let mut ssd = Vec::with_capacity(replicas);
        for _ in 0..replicas {
            let size = u64::from_le_bytes(field(&mut bytes)?);
            let generation = [
                u64::from_le_bytes(field(&mut bytes)?),
                u64::from_le_bytes(field(&mut bytes)?),
            ];
            let length = count(&mut bytes, 4096, 1)?;
            let (endpoint, rest) = bytes.split_at(length);
            let endpoint = std::str::from_utf8(endpoint)
                .map_err(|e| Error(e.to_string()))?
                .to_owned();
            bytes = rest;
            ssd.push(Replica {
                endpoint,
                bytes: size,
                generation,
            });
        }
        objects.push(PrefixRow { index, ssd });
    }
    if !bytes.is_empty() {
        return Err(Error("trailing prefix binary reply".into()));
    }
    Ok(PrefixReply {
        objects,
        full_tokens,
        checkpoint_tokens,
        queried_objects,
        protected_objects,
        timing_seconds,
        error: None,
        remote_error: None,
    })
}

/// Optional observer for native metadata discovery, connect and RPC durations.
pub type QueryObserver = Arc<dyn Fn(&str, f64) + Send + Sync>;

/// The separately loaded, SDK-compatible RPC bridge. No device resources.
pub struct Client {
    call: Call,
    prefix_call: Option<Call>,
    prefix_binary: Option<PrefixBinaryCall>,
    prefix_compact: Option<PrefixBinaryCall>,
    free: Free,
    observer: Mutex<Option<QueryObserver>>,
    query_key_limit: usize,
    prefix_query_supported: bool,
    _library: libloading::Library,
}

fn query_rows(objects: Vec<Value>) -> Result<Vec<Vec<Replica>>, Error> {
    objects
        .into_iter()
        .map(|row| {
            if matches!(row.get("error").and_then(Value::as_i64), Some(-704 | -703)) {
                return Ok(Vec::new());
            }
            if let Some(error) = row.get("error") {
                return Err(Error(error.to_string()));
            }
            let replicas: Vec<Replica> = serde_json::from_value(
                row.get("ssd")
                    .cloned()
                    .ok_or_else(|| Error("missing replica list".into()))?,
            )
            .map_err(|e| Error(e.to_string()))?;
            if replicas
                .iter()
                .any(|r| r.endpoint.is_empty() || r.bytes == 0)
            {
                return Err(Error("malformed SSD descriptor".into()));
            }
            Ok(replicas)
        })
        .collect()
}

impl Client {
    /// Load `native/mooncake-offload`'s explicitly selected library.
    pub fn load(path: &Path) -> Result<Arc<Self>, Error> {
        // SAFETY: the bridge initializes only client-side RPC statics. Symbols
        // implement the C signatures in native/mooncake-offload/client.cpp.
        unsafe {
            let library = libloading::Library::new(path).map_err(|e| Error(e.to_string()))?;
            let abi = library
                .get::<unsafe extern "C" fn() -> c_int>(b"ts_mooncake_offload_abi")
                .map_err(|e| Error(e.to_string()))?;
            if abi() != 4 {
                return Err(Error("unsupported client ABI".into()));
            }
            Ok(Arc::new(Self {
                call: *library
                    .get(b"ts_mooncake_offload_call")
                    .map_err(|e| Error(e.to_string()))?,
                prefix_call: library
                    .get::<Call>(b"ts_mooncake_offload_prefix_call")
                    .ok()
                    .map(|call| *call),
                prefix_binary: library
                    .get::<PrefixBinaryCall>(b"ts_mooncake_offload_prefix_binary_v1")
                    .ok()
                    .map(|call| *call),
                prefix_compact: library
                    .get::<PrefixBinaryCall>(b"ts_mooncake_offload_prefix_binary_v2")
                    .ok()
                    .map(|call| *call),
                free: *library
                    .get(b"ts_mooncake_offload_free")
                    .map_err(|e| Error(e.to_string()))?,
                observer: Mutex::new(None),
                query_key_limit: match library
                    .get::<unsafe extern "C" fn() -> u64>(b"ts_mooncake_offload_query_key_limit")
                {
                    Ok(limit) => usize::try_from(limit())
                        .ok()
                        .filter(|n| (1..=8192).contains(n))
                        .ok_or_else(|| Error("invalid native query key limit".into()))?,
                    Err(_) => 1024,
                },
                prefix_query_supported: library
                    .get::<unsafe extern "C" fn() -> u64>(
                        b"ts_mooncake_offload_prefix_query_version",
                    )
                    .is_ok_and(|version| version() == 1),
                _library: library,
            }))
        }
    }

    /// Install query timing observation independently of the storage protocol.
    pub fn set_query_observer(&self, observer: Option<QueryObserver>) {
        *self.observer.lock().unwrap() = observer;
    }

    fn invoke<T: DeserializeOwned>(&self, endpoint: &str, request: Value) -> Result<T, Error> {
        let metadata = matches!(request["mode"].as_str(), Some("query" | "prefix_query"));
        self.invoke_encoded(
            endpoint,
            metadata,
            self.call,
            request.to_string().into_bytes(),
            |bytes| {
                let value: Value =
                    serde_json::from_slice(bytes).map_err(|e| Error(e.to_string()))?;
                if let Some(error) = value.get("error").or_else(|| value.get("remote_error")) {
                    return Err(Error(error.to_string()));
                }
                serde_json::from_value(value).map_err(|e| Error(e.to_string()))
            },
        )
    }

    fn invoke_encoded<T>(
        &self,
        endpoint: &str,
        metadata: bool,
        call: Call,
        request: Vec<u8>,
        decode: impl FnOnce(&[u8]) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let (host, port) = endpoint_parts(endpoint, metadata)?;
        let request = CString::new(request).map_err(|e| Error(e.to_string()))?;
        // SAFETY: every input outlives the synchronous call. The bridge returns
        // a NUL-terminated allocation freed once through its own allocator.
        let response = unsafe { call(host.as_ptr(), port.as_ptr(), request.as_ptr()) };
        let response = Response::new(response, self)?;
        decode(unsafe { CStr::from_ptr(response.ptr) }.to_bytes())
    }

    /// Only complete SSD locations, in input key order. A missing key or one
    /// without an SSD replica has an empty row; other master errors propagate.
    pub fn query(
        &self,
        endpoint: &str,
        tenant: &str,
        keys: &[String],
        timeout: Duration,
    ) -> Result<Vec<Vec<Replica>>, Error> {
        validate_keys(tenant, keys, 8192)?;
        let started = Instant::now();
        let mut rows = Vec::with_capacity(keys.len());
        for batch in keys.chunks(self.query_key_limit) {
            let remaining = timeout
                .checked_sub(started.elapsed())
                .filter(|d| !d.is_zero())
                .ok_or_else(|| Error("metadata query deadline elapsed".into()))?;
            rows.extend(self.query_batch(endpoint, tenant, batch, remaining)?);
        }
        Ok(rows)
    }

    fn query_batch(
        &self,
        endpoint: &str,
        tenant: &str,
        keys: &[String],
        timeout: Duration,
    ) -> Result<Vec<Vec<Replica>>, Error> {
        #[derive(Deserialize)]
        struct Reply {
            objects: Vec<Value>,
            #[serde(default)]
            timing_seconds: std::collections::HashMap<String, f64>,
        }
        let reply: Reply = self.invoke(
            endpoint,
            json!({"mode":"query", "tenant":tenant,
            "keys":keys, "timeout_ms":timeout_ms(timeout)?}),
        )?;
        if reply.objects.len() != keys.len() {
            return Err(Error("query column mismatch".into()));
        }
        if let Some(observer) = self.observer.lock().unwrap().as_ref() {
            for stage in ["discovery", "connect", "rpc"] {
                if let Some(&seconds) = reply
                    .timing_seconds
                    .get(stage)
                    .filter(|s| s.is_finite() && **s >= 0.)
                {
                    observer(stage, seconds);
                }
            }
        }
        query_rows(reply.objects)
    }

    /// Ordered Full discovery, sparse checkpoint matching and read protection
    /// in one Master RPC. Unsupported native adapters fail explicitly.
    pub fn query_prefix(
        &self,
        endpoint: &str,
        tenant: &str,
        query: &PrefixQuery,
        timeout: Duration,
    ) -> Result<PrefixResult, Error> {
        if !self.prefix_query_supported {
            return Err(Error(
                "native SDK lacks combined prefix query support".into(),
            ));
        }
        let compact = self.prefix_compact.is_some()
            && query.objects.iter().all(|o| o.key.components().is_some());
        if tenant.is_empty()
            || tenant.len() > 4096
            || tenant.contains('\0')
            || query.max_batch_objects == 0
            || query.max_batch_objects > 8192
            || query
                .objects
                .iter()
                .any(|o| o.size == 0 || (!compact && !o.key.valid()))
        {
            return Err(Error("invalid combined query keys or tenant".into()));
        }
        if query.objects.len() > 1_048_576 || query.layouts.is_empty() || query.layouts.len() > 16 {
            return Err(Error("invalid combined prefix query bounds".into()));
        }
        #[derive(serde::Serialize)]
        struct Request<'a> {
            mode: &'static str,
            tenant: &'a str,
            objects: &'a [PrefixObject],
            layouts: &'a [PrefixLayout],
            max_batch_objects: usize,
            timeout_ms: u64,
        }
        let encode_started = std::time::Instant::now();
        let mut encode_seconds = 0.;
        let mut adapter_seconds = 0.;
        let mut decode_seconds = 0.;
        let binary = if compact {
            self.prefix_compact
        } else {
            self.prefix_binary
        };
        let reply = if let Some(call) = binary {
            let (host, port) = endpoint_parts(endpoint, true)?;
            let request = encode_prefix_request(query, tenant, timeout, compact)?;
            encode_seconds = encode_started.elapsed().as_secs_f64();
            let mut size = 0;
            let call_started = std::time::Instant::now();
            // SAFETY: the SDK consumes these buffers synchronously. It returns
            // one allocation and its readable length, released via `free`.
            let ptr = unsafe {
                call(
                    host.as_ptr(),
                    port.as_ptr(),
                    request.as_ptr(),
                    request.len(),
                    &mut size,
                )
            };
            let response = Response::new(ptr, self)?;
            adapter_seconds = call_started.elapsed().as_secs_f64();
            if size > 128 * 1024 * 1024 {
                return Err(Error("oversized prefix binary response".into()));
            }
            // SAFETY: `response` owns the SDK's `size` readable bytes.
            let decode_started = std::time::Instant::now();
            let result = decode_prefix_reply(
                unsafe { std::slice::from_raw_parts(response.ptr.cast(), size) },
                query.objects.len(),
            )?;
            decode_seconds = decode_started.elapsed().as_secs_f64();
            result
        } else {
            let body = serde_json::to_vec(&Request {
                mode: "prefix_query",
                tenant,
                objects: &query.objects,
                layouts: &query.layouts,
                max_batch_objects: query.max_batch_objects,
                timeout_ms: timeout_ms(timeout)?,
            })
            .map_err(|e| Error(e.to_string()))?;
            self.invoke_encoded::<PrefixReply>(
                endpoint,
                true,
                self.prefix_call.unwrap_or(self.call),
                body,
                |bytes| {
                    serde_json::from_slice(bytes).map_err(|e| {
                        let message =
                            serde_json::from_slice::<Value>(bytes)
                                .ok()
                                .and_then(|value| {
                                    value
                                        .get("error")
                                        .or_else(|| value.get("remote_error"))
                                        .map(Value::to_string)
                                });
                        Error(message.unwrap_or_else(|| e.to_string()))
                    })
                },
            )?
        };
        if let Some(error) = reply.error.or(reply.remote_error) {
            return Err(Error(error.to_string()));
        }
        if binary.is_some() {
            if let Some(observer) = self.observer.lock().unwrap().as_ref() {
                observer("encode", encode_seconds);
                observer("adapter", adapter_seconds);
                observer("decode", decode_seconds);
            }
        }
        for stage in ["discovery", "connect", "rpc"] {
            if let Some(&seconds) = reply
                .timing_seconds
                .get(stage)
                .filter(|v| v.is_finite() && **v >= 0.)
            {
                if let Some(observer) = self.observer.lock().unwrap().as_ref() {
                    observer(stage, seconds);
                }
            }
        }
        if reply.full_tokens.len() != query.layouts.len()
            || reply.checkpoint_tokens.len() != query.layouts.len()
        {
            return Err(Error("prefix result layout count mismatch".into()));
        }
        for (i, layout) in query.layouts.iter().enumerate() {
            let full = reply.full_tokens[i];
            let point = reply.checkpoint_tokens[i];
            if layout.page_size <= 0
                || full < 0
                || full > layout.max_tokens
                || full % layout.page_size != 0
                || point < 0
                || point > full
                || (point > 0 && !layout.checkpoints.iter().any(|p| p.position == point))
            {
                return Err(Error("invalid combined prefix boundary".into()));
            }
        }
        if reply.protected_objects > reply.queried_objects
            || reply.queried_objects > query.objects.len() as u64
        {
            return Err(Error("invalid prefix query accounting".into()));
        }
        let mut seen = vec![false; query.objects.len()];
        let mut objects = Vec::with_capacity(reply.objects.len());
        for PrefixRow { index, ssd } in reply.objects {
            let seen = seen
                .get_mut(index)
                .ok_or_else(|| Error("invalid prefix object index".into()))?;
            if std::mem::replace(seen, true) {
                return Err(Error("duplicate prefix object index".into()));
            }
            if ssd.is_empty()
                || ssd
                    .iter()
                    .any(|r| r.endpoint.is_empty() || r.bytes != query.objects[index].size)
            {
                return Err(Error("invalid protected prefix object".into()));
            }
            objects.push((index, ssd));
        }
        Ok(PrefixResult {
            objects,
            full_tokens: reply.full_tokens,
            checkpoint_tokens: reply.checkpoint_tokens,
            queried_objects: reply.queried_objects,
            protected_objects: reply.protected_objects,
        })
    }

    /// Prepare packed objects without supplying or allocating any L1/L2
    /// destination. The provider enforces its own bounded staging arena.
    pub fn prepare(
        self: &Arc<Self>,
        endpoint: &str,
        tenant: &str,
        keys: &[String],
        sizes: &[u64],
        generations: &[[u64; 2]],
        timeout: Duration,
    ) -> Result<PreparedLease, Error> {
        validate_keys(tenant, keys, 1024)?;
        if sizes.len() != keys.len()
            || generations.len() != keys.len()
            || sizes.iter().any(|n| *n == 0)
            || sizes
                .iter()
                .try_fold(0u64, |a, b| a.checked_add(*b))
                .is_none_or(|n| n > (1 << 31))
        {
            return Err(Error("invalid prepare sizes".into()));
        }
        let began = Instant::now();
        let ready: Ready = self.invoke(
            endpoint,
            json!({"mode":"prepare", "tenant":tenant,
            "keys":keys, "sizes":sizes, "generations":generations,
            "timeout_ms":timeout_ms(timeout)?}),
        )?;
        // The native lease starts at or after dispatch, so this earlier local
        // deadline is conservative and needs no synchronized provider clock.
        let expires = began
            .checked_add(Duration::from_millis(ready.ttl_ms))
            .ok_or_else(|| Error("lease deadline overflow".into()))?;
        let lease = PreparedLease {
            client: self.clone(),
            endpoint: endpoint.into(),
            ready,
            expires,
            release_on_drop: true,
            timeout,
        };
        if lease.ready.addresses.len() != keys.len()
            || lease.ready.session.is_empty()
            || lease.ready.ttl_ms == 0
            || lease
                .ready
                .addresses
                .iter()
                .zip(sizes)
                .any(|(a, n)| *a == 0 || a.checked_add(*n).is_none())
        {
            return Err(Error("malformed prepared source".into()));
        }
        Ok(lease)
    }

    fn release(&self, endpoint: &str, id: u64, timeout: Duration) -> Result<bool, Error> {
        #[derive(Deserialize)]
        struct Reply {
            released: bool,
        }
        let reply: Reply = self.invoke(
            endpoint,
            json!({"mode":"release", "batch_id":id,
            "timeout_ms":timeout_ms(timeout)?}),
        )?;
        Ok(reply.released)
    }
}

fn timeout_ms(timeout: Duration) -> Result<u64, Error> {
    let millis =
        u64::try_from(timeout.as_millis()).map_err(|_| Error("RPC timeout overflow".into()))?;
    if !(1..=10000).contains(&millis) {
        return Err(Error("RPC timeout outside 1..=10000 ms".into()));
    }
    Ok(millis)
}

fn validate_keys(tenant: &str, keys: &[String], max_keys: usize) -> Result<(), Error> {
    if tenant.is_empty()
        || tenant.len() > 4096
        || tenant.contains('\0')
        || keys.is_empty()
        || keys.len() > max_keys
        || keys
            .iter()
            .any(|key| key.is_empty() || key.len() > 4096 || key.contains('\0'))
    {
        return Err(Error("invalid bounded object query".into()));
    }
    Ok(())
}

/// Prepared source ownership before admission or after confirmed retirement.
/// Drop releases unused sources; it must run on an I/O worker.
pub struct PreparedLease {
    client: Arc<Client>,
    endpoint: String,
    ready: Ready,
    expires: Instant,
    release_on_drop: bool,
    timeout: Duration,
}

impl PreparedLease {
    /// Called on the read worker after ordinary admission and the Device fence.
    /// Use the provider's lease; there is no independent minimum read budget.
    pub fn begin_read(mut self) -> Result<ReadingLease, Error> {
        if Instant::now() >= self.expires {
            return Err(Error("source lease expired before read".into()));
        }
        self.release_on_drop = false;
        Ok(ReadingLease(self))
    }

    /// Confirm that the source remained leased through a completed read.
    /// False or an RPC error forbids publishing the destination prefix.
    pub fn release(mut self) -> Result<bool, Error> {
        self.release_on_drop = false;
        // Expiry invalidates the bytes even if the provider's periodic GC has
        // not reclaimed them yet. Native accesses must already have retired.
        let live = Instant::now() < self.expires;
        let released = self
            .client
            .release(&self.endpoint, self.ready.batch_id, self.timeout)?;
        Ok(live && released && Instant::now() < self.expires)
    }
}

impl Drop for PreparedLease {
    fn drop(&mut self) {
        if self.release_on_drop {
            // Cancellation before DMA, or after explicit retirement. Failure
            // leaves the provider's native TTL cleanup in charge.
            let _ = self
                .client
                .release(&self.endpoint, self.ready.batch_id, self.timeout);
        }
    }
}

/// A submitted read owns its source lease. A cancelled/failed read without
/// retirement proof deliberately sends no early release. Its caller must also
/// quarantine destination pages until the transport proves writes have stopped.
pub struct ReadingLease(PreparedLease);

impl ReadingLease {
    /// The registered sources held for this read.
    pub fn source(&self) -> &Ready {
        &self.0.ready
    }

    /// The read backend has proved every native access ended, not merely that
    /// a request deadline elapsed or a cancellation was requested.
    pub fn retired(mut self) -> PreparedLease {
        self.0.release_on_drop = true;
        self.0
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn compact_codec_roundtrips_shared_components_and_object_indices() {
        use std::sync::Arc;
        let mut query = PrefixQuery {
            max_batch_objects: 4096,
            ..Default::default()
        };
        // Equal text allocated separately must also refer to one dictionary value.
        for (hash, suffix) in [
            ("abc", "|g0|o0|r0|c0"),
            ("def", "|g0|o0|r0|c0"),
            ("abc", "|g1|o0|r0|c0"),
        ] {
            query.objects.push(PrefixObject {
                key: PrefixKey::parts(Arc::from("ns"), Arc::from(hash), Arc::from(suffix)),
                size: 16,
            });
        }
        query.layouts.push(PrefixLayout {
            max_tokens: 256,
            page_size: 128,
            full_kv: vec![
                PrefixEntry {
                    position: 128,
                    objects: vec![0],
                },
                PrefixEntry {
                    position: 256,
                    objects: vec![1],
                },
            ],
            checkpoints: vec![PrefixEntry {
                position: 128,
                objects: vec![2],
            }],
        });
        let wire = encode_prefix_request(&query, "tenant", Duration::from_secs(1), true).unwrap();
        let mut indexed = query.clone();
        let parts = query
            .objects
            .iter()
            .map(|object| {
                let (p, h, s) = object.key.components().unwrap();
                (Arc::from(p), Arc::from(h), Arc::from(s))
            })
            .collect();
        for (object, key) in indexed.objects.iter_mut().zip(PrefixKey::shared(parts)) {
            object.key = key;
        }
        assert_eq!(
            encode_prefix_request(&indexed, "tenant", Duration::from_secs(1), true).unwrap(),
            wire
        );

        struct Reader<'a>(&'a [u8]);
        impl Reader<'_> {
            fn take(&mut self, n: usize) -> &[u8] {
                let (a, b) = self.0.split_at(n);
                self.0 = b;
                a
            }
            fn u32(&mut self) -> u32 {
                u32::from_le_bytes(self.take(4).try_into().unwrap())
            }
            fn text(&mut self) -> String {
                let n = self.u32() as usize;
                String::from_utf8(self.take(n).to_vec()).unwrap()
            }
            fn dict(&mut self) -> Vec<String> {
                (0..self.u32()).map(|_| self.text()).collect()
            }
        }
        let mut reader = Reader(&wire);
        assert_eq!(reader.u32(), 1000);
        assert_eq!(reader.u32(), 4096);
        assert_eq!(reader.text(), "tenant");
        let prefixes = reader.dict();
        let hashes = reader.dict();
        let suffixes = reader.dict();
        assert_eq!(prefixes.len(), 1);
        assert_eq!(hashes.len(), 2);
        assert_eq!(suffixes.len(), 2);
        assert_eq!(reader.u32(), query.objects.len() as u32);
        for object in &query.objects {
            let p = reader.u32() as usize;
            let h = reader.u32() as usize;
            let s = reader.u32() as usize;
            let bytes = u64::from_le_bytes(reader.take(8).try_into().unwrap());
            assert_eq!(
                format!("{}_{}{}", prefixes[p], hashes[h], suffixes[s]),
                object.key.as_str()
            );
            assert_eq!(bytes, object.size);
        }
        assert_eq!(reader.u32(), 1);
        assert_eq!(reader.u32(), 256);
        assert_eq!(reader.u32(), 128);
        for entries in [&query.layouts[0].full_kv, &query.layouts[0].checkpoints] {
            assert_eq!(reader.u32(), entries.len() as u32);
            for entry in entries {
                assert_eq!(reader.u32(), entry.position as u32);
                assert_eq!(reader.u32(), entry.objects.len() as u32);
                for &index in &entry.objects {
                    assert_eq!(reader.u32(), index);
                }
            }
        }
        assert!(reader.0.is_empty());
        assert!(encode_prefix_request(
            &PrefixQuery {
                objects: vec![PrefixObject {
                    key: "literal".into(),
                    size: 1
                }],
                ..Default::default()
            },
            "tenant",
            Duration::from_secs(1),
            true
        )
        .is_err());
    }

    use super::*;
    #[test]
    fn combined_query_preserves_positions_and_uses_one_transport_call() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn rpc(
            _: *const c_char,
            _: *const c_char,
            raw: *const c_char,
        ) -> *mut c_char {
            CALLS.fetch_add(1, Ordering::SeqCst);
            let input: Value =
                serde_json::from_str(unsafe { CStr::from_ptr(raw) }.to_str().unwrap()).unwrap();
            let mode = input["mode"] == "prefix_query"
                && input["max_batch_objects"] == 64
                && input["layouts"][0]["page_size"] == 64
                && input["layouts"][0]["checkpoints"][0]["position"] == 128;
            let index = if input["tenant"] == "bad-index" { 1 } else { 0 };
            let endpoint = if input["tenant"] == "empty-provider" {
                ""
            } else {
                "provider"
            };
            let row =
                json!({"index":index,"ssd":[{"endpoint":endpoint,"bytes":16,"generation":[1,2]}]});
            let objects = if input["tenant"] == "duplicate" {
                vec![row.clone(), row]
            } else {
                vec![row]
            };
            let reply = if input["tenant"] == "remote-error" {
                json!({"remote_error":"deadline elapsed"})
            } else if mode {
                json!({"objects":objects,"full_tokens":[128],"checkpoint_tokens":[128],
                "queried_objects":1,"protected_objects":1,"timing_seconds":{}})
            } else {
                json!({"error":"request contract changed"})
            };
            CString::new(reply.to_string()).unwrap().into_raw()
        }
        unsafe extern "C" fn free(raw: *mut c_char) {
            drop(unsafe { CString::from_raw(raw) });
        }
        let client = Client {
            call: rpc,
            prefix_call: Some(rpc),
            prefix_binary: None,
            prefix_compact: None,
            free,
            observer: Mutex::new(None),
            query_key_limit: 1024,
            prefix_query_supported: true,
            _library: libloading::os::unix::Library::this().into(),
        };
        let query = PrefixQuery {
            max_batch_objects: 64,
            objects: vec![PrefixObject {
                key: "kv".into(),
                size: 16,
            }],
            layouts: vec![PrefixLayout {
                max_tokens: 128,
                page_size: 64,
                full_kv: vec![PrefixEntry {
                    position: 64,
                    objects: vec![0],
                }],
                checkpoints: vec![PrefixEntry {
                    position: 128,
                    objects: vec![0],
                }],
            }],
        };
        let reply = client
            .query_prefix("127.0.0.1:1234", "test", &query, Duration::from_secs(1))
            .unwrap();
        assert_eq!(CALLS.load(Ordering::SeqCst), 1);
        assert_eq!(reply.objects[0].0, 0);
        assert_eq!(reply.objects[0].1[0].generation, [1, 2]);
        assert_eq!(reply.full_tokens, [128]);
        assert_eq!(reply.checkpoint_tokens, [128]);
        for tenant in ["bad-index", "duplicate", "empty-provider"] {
            assert!(client
                .query_prefix("127.0.0.1:1234", tenant, &query, Duration::from_secs(1))
                .is_err());
        }
        let error = client
            .query_prefix(
                "127.0.0.1:1234",
                "remote-error",
                &query,
                Duration::from_secs(1),
            )
            .unwrap_err();
        assert!(error.to_string().contains("deadline elapsed"));
    }

    #[test]
    fn older_query_limit_splits_batches_without_reordering_rows() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        static CALLS: AtomicUsize = AtomicUsize::new(0);
        unsafe extern "C" fn rpc(
            _: *const c_char,
            _: *const c_char,
            body: *const c_char,
        ) -> *mut c_char {
            let input: Value =
                serde_json::from_str(unsafe { CStr::from_ptr(body) }.to_str().unwrap()).unwrap();
            let keys = input["keys"].as_array().unwrap();
            assert!(keys.len() <= 1024);
            CALLS.fetch_add(1, Ordering::SeqCst);
            let objects: Vec<_> = keys
                .iter()
                .map(|key| json!({"ssd":[{"endpoint":key,"bytes":16,"generation":[1,1]}]}))
                .collect();
            CString::new(json!({"objects":objects}).to_string())
                .unwrap()
                .into_raw()
        }
        unsafe extern "C" fn free(raw: *mut c_char) {
            drop(unsafe { CString::from_raw(raw) });
        }
        let client = Client {
            prefix_query_supported: false,
            call: rpc,
            prefix_call: None,
            prefix_binary: None,
            prefix_compact: None,
            free,
            observer: Mutex::new(None),
            query_key_limit: 1024,
            _library: libloading::os::unix::Library::this().into(),
        };
        let keys: Vec<_> = (0..3000).map(|i| format!("provider-{i}")).collect();
        let rows = client
            .query("127.0.0.1:1234", "test", &keys, Duration::from_secs(1))
            .unwrap();
        assert_eq!(CALLS.load(Ordering::SeqCst), 3);
        assert_eq!(rows.len(), keys.len());
        for (key, row) in keys.iter().zip(rows) {
            assert_eq!(row[0].endpoint, *key);
        }
    }

    #[test]
    fn combined_query_supports_one_million_tokens_with_many_physical_shards() {
        // Mock only the remote SDK call. Exercise Client's real count checks,
        // compact encoder, binary response decoder and boundary validation.
        unsafe extern "C" fn compact(
            _: *const c_char,
            _: *const c_char,
            bytes: *const u8,
            length: usize,
            size: *mut usize,
        ) -> *mut c_char {
            let wire = unsafe { std::slice::from_raw_parts(bytes.cast::<u8>(), length) };
            let mut offset = 8;
            let count = |offset: &mut usize| {
                let value = u32::from_le_bytes(wire[*offset..*offset + 4].try_into().unwrap());
                *offset += 4;
                value as usize
            };
            let tenant = count(&mut offset);
            offset += tenant;
            for _ in 0..3 {
                for _ in 0..count(&mut offset) {
                    let length = count(&mut offset);
                    offset += length;
                }
            }
            assert_eq!(count(&mut offset), 8192 * 65);
            let mut response = [0u8; 57];
            // One layout, no cached objects: all other fields are zero.
            response[41..45].copy_from_slice(&1u32.to_le_bytes());
            unsafe { *size = response.len() };
            Box::into_raw(Box::new(response)).cast::<c_char>()
        }
        unsafe extern "C" fn unused(
            _: *const c_char,
            _: *const c_char,
            _: *const c_char,
        ) -> *mut c_char {
            std::ptr::null_mut()
        }
        unsafe extern "C" fn free(raw: *mut c_char) {
            drop(unsafe { Box::from_raw(raw.cast::<[u8; 57]>()) });
        }
        let client = Client {
            call: unused,
            prefix_call: None,
            prefix_binary: None,
            prefix_compact: Some(compact),
            free,
            observer: Mutex::new(None),
            query_key_limit: 4096,
            prefix_query_supported: true,
            _library: libloading::os::unix::Library::this().into(),
        };
        let keys = PrefixKey::indexed(
            vec![Arc::from("model-weight")],
            (0..8192).map(|i| Arc::from(format!("{i:064x}"))).collect(),
            (0..65)
                .map(|i| Arc::from(format!("|g{i}|o0|r0|c0")))
                .collect(),
            (0..8192)
                .flat_map(|h| (0..65).map(move |s| (0, h, s)))
                .collect(),
        )
        .unwrap();
        let request = PrefixQuery {
            max_batch_objects: 4096,
            objects: keys
                .into_iter()
                .map(|key| PrefixObject { key, size: 16 })
                .collect(),
            layouts: vec![PrefixLayout {
                max_tokens: 1_048_576,
                page_size: 128,
                full_kv: (0..8192)
                    .map(|i| PrefixEntry {
                        position: (i + 1) * 128,
                        objects: vec![i as u32 * 65],
                    })
                    .collect(),
                checkpoints: vec![PrefixEntry {
                    position: 1_048_576,
                    objects: vec![8191 * 65 + 1],
                }],
            }],
        };
        let result = client
            .query_prefix("127.0.0.1:1234", "test", &request, Duration::from_secs(1))
            .unwrap();
        assert_eq!(result.full_tokens, vec![0]);
        assert_eq!(result.checkpoint_tokens, vec![0]);
        assert!(result.objects.is_empty());
    }

    #[test]
    fn provider_lifetime_controls_admission_and_publication() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static RELEASES: AtomicUsize = AtomicUsize::new(0);
        // Substitute only the remote release RPC; exercise real lease guards.
        unsafe extern "C" fn release(
            _: *const c_char,
            _: *const c_char,
            _: *const c_char,
        ) -> *mut c_char {
            RELEASES.fetch_add(1, Ordering::SeqCst);
            CString::new(r#"{"released":true}"#).unwrap().into_raw()
        }
        unsafe extern "C" fn free(raw: *mut c_char) {
            drop(unsafe { CString::from_raw(raw) });
        }
        let client = Arc::new(Client {
            prefix_call: None,
            prefix_binary: None,
            prefix_compact: None,
            prefix_query_supported: false,
            call: release,
            free,
            observer: Mutex::new(None),
            query_key_limit: 1024,
            _library: libloading::os::unix::Library::this().into(),
        });
        let lease = |expires| PreparedLease {
            client: client.clone(),
            endpoint: "127.0.0.1:1234".into(),
            ready: Ready {
                batch_id: 1,
                addresses: vec![4096],
                session: "provider".into(),
                ttl_ms: 1000,
            },
            expires,
            release_on_drop: true,
            timeout: Duration::from_secs(1),
        };
        // A live lease shorter than the former five-second budget can read.
        let reading = lease(Instant::now() + Duration::from_secs(1))
            .begin_read()
            .unwrap();
        assert_eq!(reading.source().addresses, vec![4096]);
        assert!(reading.retired().release().unwrap());
        assert_eq!(RELEASES.load(Ordering::SeqCst), 1);

        assert!(lease(Instant::now()).begin_read().is_err());
        assert_eq!(RELEASES.load(Ordering::SeqCst), 2);

        let mut reading = lease(Instant::now() + Duration::from_secs(1))
            .begin_read()
            .unwrap();
        reading.0.expires = Instant::now();
        assert!(!reading.retired().release().unwrap());
        assert_eq!(RELEASES.load(Ordering::SeqCst), 3);

        // Cancellation without native retirement must not release the source.
        drop(
            lease(Instant::now() + Duration::from_secs(1))
                .begin_read()
                .unwrap(),
        );
        assert_eq!(RELEASES.load(Ordering::SeqCst), 3);
    }

    #[test]
    #[ignore = "requires TS_OFFLOAD_TEST_FIXTURE naming an isolated SSD object and native bridge"]
    fn native_query_and_source_lease_lifecycle() {
        #[derive(Deserialize)]
        struct Fixture {
            library: String,
            master: String,
            tenant: String,
            key: String,
            bytes: u64,
        }
        let path = std::env::var("TS_OFFLOAD_TEST_FIXTURE").expect("explicit test fixture");
        let fixture: Fixture = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let client = Client::load(Path::new(&fixture.library)).unwrap();
        let timeout = Duration::from_secs(2);
        let rows = client
            .query(
                &fixture.master,
                &fixture.tenant,
                &[
                    fixture.key.clone(),
                    format!("{}-missing-lease-test", fixture.key),
                ],
                timeout,
            )
            .unwrap();
        assert!(rows[1].is_empty());
        let owner = rows[0]
            .iter()
            .find(|r| r.bytes == fixture.bytes)
            .expect("SSD replica");
        let prepare = || {
            client
                .prepare(
                    &owner.endpoint,
                    &fixture.tenant,
                    std::slice::from_ref(&fixture.key),
                    &[fixture.bytes],
                    &[owner.generation],
                    timeout,
                )
                .unwrap()
        };

        let unused = prepare();
        let id = unused.ready.batch_id;
        drop(unused);
        assert!(!client.release(&owner.endpoint, id, timeout).unwrap());

        let mut lease = prepare();
        let id = lease.ready.batch_id;
        lease.expires = Instant::now();
        assert!(lease.begin_read().is_err());
        assert!(!client.release(&owner.endpoint, id, timeout).unwrap());

        let reading = prepare().begin_read().unwrap();
        assert_eq!(reading.source().addresses.len(), 1);
        let id = reading.source().batch_id;
        // This contract test submits no actual DMA. Dropping a guard in its
        // submitted state must nevertheless not release a possible DMA source.
        drop(reading);
        assert!(client.release(&owner.endpoint, id, timeout).unwrap());

        let reading = prepare().begin_read().unwrap();
        let id = reading.source().batch_id;
        assert!(reading.retired().release().unwrap());
        assert!(!client.release(&owner.endpoint, id, timeout).unwrap());

        // A live short lease may start immediately; no fixed five-second
        // budget is required. Expiry before completion must reject publication.
        let mut lease = prepare();
        lease.expires = Instant::now() + Duration::from_millis(100);
        let mut reading = lease.begin_read().unwrap();
        reading.0.expires = Instant::now();
        assert!(!reading.retired().release().unwrap());
    }

    #[test]
    fn unavailable_object_rows_do_not_discard_other_complete_results() {
        let rows = query_rows(vec![
            json!({"error":-703}),
            json!({"ssd":[{"endpoint":"provider:1","bytes":16,"generation":[1,2]}]}),
            json!({"error":-704}),
        ])
        .unwrap();
        assert!(rows[0].is_empty());
        assert_eq!(rows[1][0].bytes, 16);
        assert!(rows[2].is_empty());
        assert!(query_rows(vec![json!({"error":-800})]).is_err());
        assert!(query_rows(vec![
            json!({"ssd":[{"endpoint":"","bytes":16,"generation":[1,2]}]})
        ])
        .is_err());
    }

    #[test]
    fn inputs_and_timeouts_are_bounded_before_native_calls() {
        assert!(validate_keys("default", &["object".into()], 8192).is_ok());
        assert!(validate_keys("default", &["a\0b".into()], 8192).is_err());
        assert!(validate_keys("default", &vec!["key".into(); 1025], 1024).is_err());
        assert!(validate_keys("default", &vec!["key".into(); 8192], 8192).is_ok());
        assert!(validate_keys("default", &vec!["key".into(); 8193], 8192).is_err());
        assert!(validate_keys("", &["object".into()], 8192).is_err());
        assert!(timeout_ms(Duration::ZERO).is_err());
        assert!(timeout_ms(Duration::from_secs(11)).is_err());
        assert_eq!(timeout_ms(Duration::from_millis(200)).unwrap(), 200);
    }
}
