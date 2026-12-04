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

//! Complete-prefix SSD lookup and source preparation, independent of admission.
//!
//! These methods run on I/O workers. They own only bounded source leases and
//! immutable metadata; ordinary peer admission owns all destination pages.
//! No L3 object list is published into a router's hot-cache index.

use std::{
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use ts_l3::{keys::object_key, layout::HostLayout};
use ts_mooncake::offload::{self, Ready, Replica};
use ts_scheduler::Scheduler;

use crate::peer::{prepared::PreparedObject, read::ReadOutcome};

/// A bounded query, shape, or source-lifetime failure. No prefix is published.
#[derive(Debug, thiserror::Error)]
#[error("L3 prepared prefix: {0}")]
pub struct Error(pub String);

impl From<offload::Error> for Error {
    fn from(error: offload::Error) -> Self {
        Self(error.to_string())
    }
}

/// One rank's dependency at a complete resumable boundary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Object {
    /// Persistent object key, including namespace and shard identity.
    pub key: offload::PrefixKey,
    /// Reader member owning this destination shard.
    pub rank: usize,
    /// Cache group index.
    pub group_id: u32,
    /// Logical page slot, including the ordinary State slot.
    pub slot: i32,
    /// Full packed object size, including fields and padding.
    pub bytes: u64,
    /// Field slices selected by the existing Peer layout planner.
    pub fragments: Arc<[super::prepared::StoredFragment]>,
}

/// Identity and size needed to query an object, without a transfer description.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QueryObject<'a> {
    /// Persistent namespace, content and shard identity.
    pub key: &'a offload::PrefixKey,
    /// Representative reader of this physical object.
    pub rank: usize,
    /// Cache group index in the reader layout.
    pub group_id: u32,
    /// Logical landing block index, or the State slot.
    pub slot: i32,
    /// Expected packed source size.
    pub bytes: u64,
}
#[derive(Debug, Clone, Copy)]
struct QueryTag {
    rank: usize,
    group_id: u32,
    slot: i32,
}

/// Logical landing information borrowing the request's single key inventory.
pub struct QueryInventory {
    request: Arc<offload::PrefixQuery>,
    tags: Vec<QueryTag>,
}
impl QueryInventory {
    fn new(request: Arc<offload::PrefixQuery>, tags: Vec<QueryTag>) -> Self {
        assert_eq!(
            request.objects.len(),
            tags.len(),
            "query landing tags match object identities"
        );
        Self { request, tags }
    }
    /// Number of physical objects in query order.
    pub fn len(&self) -> usize {
        self.tags.len()
    }
    /// Whether there are no physical dependencies.
    pub fn is_empty(&self) -> bool {
        self.tags.is_empty()
    }
    /// Borrow identities and their representative landing coordinates.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = QueryObject<'_>> {
        self.request
            .objects
            .iter()
            .zip(&self.tags)
            .map(|(object, tag)| QueryObject {
                key: &object.key,
                rank: tag.rank,
                group_id: tag.group_id,
                slot: tag.slot,
                bytes: object.size,
            })
    }
}

/// Immutable complete dependencies. Construction never reserves L1 or L2.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefixPlan {
    /// Exact complete boundary, not a raw Full-attention overlap.
    pub num_tokens: i32,
    /// Replica member count, including owners with no missing fields.
    pub members: usize,
    /// Dependencies across all members; shared physical objects may repeat.
    pub objects: Vec<Object>,
}

impl PrefixPlan {
    /// Use the scheduler's existing Full/SWA/State dependency planner and the
    /// persistent L3 key format. Call while holding the scheduler only for
    /// metadata construction, then release it before any network operation.
    pub fn from_scheduler(
        scheduler: &Scheduler,
        tokens: &[i32],
        boundary: i32,
        key_prefix: &str,
        layouts: &[HostLayout],
        max_keys: usize,
    ) -> Result<Option<Self>, Error> {
        if layouts.is_empty() || key_prefix.is_empty() || max_keys == 0 || max_keys > 1_048_576 {
            return Err(Error("invalid prefix metadata budget or namespace".into()));
        }
        let metadata = scheduler
            .storage_prefix_plan(tokens, boundary, max_keys)
            .map_err(|e| Error(e.to_string()))?;
        Self::from_metadata(&metadata, key_prefix, layouts, max_keys)
    }

    /// Preserve the request's content hashes; never rehash a peer's media or
    /// tenant-sensitive prefix as plain token IDs. The boundary is full-page.
    pub fn from_prompt(
        scheduler: &Scheduler,
        prompt: &super::wire::Prompt,
        boundary: i32,
        key_prefix: &str,
        layouts: &[HostLayout],
        max_keys: usize,
    ) -> Result<Option<Self>, Error> {
        if layouts.is_empty() || key_prefix.is_empty() || max_keys == 0 || max_keys > 1_048_576 {
            return Err(Error("invalid prefix metadata budget or namespace".into()));
        }
        let metadata = scheduler
            .storage_prefix_plan_from_hashes(
                &prompt.tokens,
                &prompt.prefix_hashes,
                boundary,
                max_keys,
            )
            .map_err(|e| Error(e.to_string()))?;
        Self::from_metadata(&metadata, key_prefix, layouts, max_keys)
    }

    /// Expand logical metadata through the existing rank/packed-block layout.
    pub fn from_metadata(
        metadata: &ts_scheduler::StoragePrefixPlanView,
        key_prefix: &str,
        layouts: &[HostLayout],
        max_keys: usize,
    ) -> Result<Option<Self>, Error> {
        if metadata.max_tokens <= 0 {
            return Ok(None);
        }
        let mut objects = Vec::new();
        let mut keys = HashSet::new();
        for (rank, layout) in layouts.iter().enumerate() {
            for object in &metadata.objects {
                let key = &object.key;
                let shard = layout
                    .key_rank(key.group_id)
                    .map_err(|e| Error(e.to_string()))?;
                let key_string = object_key(
                    key_prefix,
                    &key.content_hash,
                    key.group_id,
                    key.page_offset,
                    shard,
                );
                keys.insert(key_string.clone());
                if keys.len() > max_keys {
                    return Ok(None);
                }
                let bytes = layout
                    .block_bytes(key.group_id)
                    .map_err(|e| Error(e.to_string()))? as u64;
                objects.push(Object {
                    key: key_string.into(),
                    rank,
                    group_id: key.group_id,
                    slot: object.slot,
                    bytes,
                    fragments: Arc::from([]),
                });
            }
        }
        Ok(Some(Self {
            num_tokens: metadata.max_tokens,
            members: layouts.len(),
            objects,
        }))
    }
}

/// A State object's checkpoint and stable physical shard identity.
pub struct Checkpoint {
    /// Prefix boundary in tokens.
    pub num_tokens: i32,
    /// Source layout containing the complete checkpoint.
    pub layout: usize,
    /// Physical key identity with its content hash removed.
    pub family: usize,
}

type QueryRows = HashMap<String, Vec<Replica>>;

struct HistoryPage {
    // A missing Full object rules out this page and every later checkpoint.
    before_tokens: i32,
    group_id: u32,
    slot: i32,
    objects: Vec<Arc<Object>>,
}
struct History {
    max_tokens: i32,
    layouts: Vec<Vec<HistoryPage>>,
}
impl History {
    fn upper_bound(&self, known: &QueryRows, reused: &[ts_scheduler::PeerPageSlotView]) -> i32 {
        let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
        self.layouts
            .iter()
            .map(|pages| {
                let mut boundary = self.max_tokens;
                for page in pages {
                    if reused.contains(&(page.group_id, page.slot)) {
                        continue;
                    }
                    if page.objects.iter().any(|object| {
                        known.get(object.key.as_str()).is_some_and(|rows| {
                            !rows
                                .iter()
                                .any(|row| row.bytes == object.bytes && !row.endpoint.is_empty())
                        })
                    }) {
                        boundary = boundary.min(page.before_tokens);
                    }
                }
                boundary
            })
            .max()
            .unwrap_or(self.max_tokens)
    }
}

type IndexedResolver = dyn Fn(
        &dyn Fn(usize) -> bool,
        &[ts_scheduler::PeerPageSlotView],
    ) -> Result<Option<PrefixPlan>, Error>
    + Send
    + Sync;

/// Exact request-local ordinals, with dense storage only within the existing
/// object's workspace budget. Sparse identity spaces retain the hash map.
enum ObjectOrdinals {
    Dense { stride: usize, values: Vec<u32> },
    Sparse(HashMap<(u32, u32), u32>),
}
impl ObjectOrdinals {
    fn new(families: usize, contents: usize, expected: usize) -> Self {
        match families.checked_mul(contents) {
            Some(size) if size <= expected && size > 0 => Self::Dense {
                stride: contents,
                values: vec![u32::MAX; size],
            },
            _ => Self::Sparse(HashMap::with_capacity(expected)),
        }
    }
    fn get_or_insert_with(&mut self, key: (u32, u32), make: impl FnOnce() -> u32) -> u32 {
        match self {
            Self::Dense { stride, values } => {
                let value = &mut values[key.0 as usize * *stride + key.1 as usize];
                if *value == u32::MAX {
                    *value = make();
                }
                *value
            }
            Self::Sparse(values) => *values.entry(key).or_insert_with(make),
        }
    }
    fn get(&self, key: (u32, u32)) -> Option<u32> {
        match self {
            Self::Dense { stride, values } => {
                if key.1 as usize >= *stride {
                    return None;
                }
                let index = (key.0 as usize)
                    .checked_mul(*stride)?
                    .checked_add(key.1 as usize)?;
                values
                    .get(index)
                    .copied()
                    .filter(|&value| value != u32::MAX)
            }
            Self::Sparse(values) => values.get(&key).copied(),
        }
    }
    fn insert(&mut self, key: (u32, u32), value: u32) {
        match self {
            Self::Dense { stride, values } => {
                values[key.0 as usize * *stride + key.1 as usize] = value
            }
            Self::Sparse(values) => {
                values.insert(key, value);
            }
        }
    }
}

enum DependencyIndices {
    Contiguous(std::ops::Range<u32>),
    Shared(std::ops::Range<usize>),
}
impl DependencyIndices {
    fn new(indices: &[u32], shared: &mut Vec<u32>) -> Self {
        let first = indices.first().copied().unwrap_or(0);
        if let Some(end) = u32::try_from(indices.len())
            .ok()
            .and_then(|n| first.checked_add(n))
            .filter(|&end| indices.iter().copied().eq(first..end))
        {
            Self::Contiguous(first..end)
        } else {
            let first = shared.len();
            shared.extend_from_slice(indices);
            Self::Shared(first..shared.len())
        }
    }
    fn len(&self) -> usize {
        match self {
            Self::Contiguous(range) => (range.end - range.start) as usize,
            Self::Shared(range) => range.len(),
        }
    }
    fn append_to(&self, shared: &[u32], output: &mut Vec<u32>) {
        match self {
            Self::Contiguous(range) => output.extend(range.clone()),
            Self::Shared(range) => output.extend_from_slice(&shared[range.clone()]),
        }
    }
    fn all(&self, shared: &[u32], available: impl FnMut(u32) -> bool) -> bool {
        match self {
            Self::Contiguous(range) => range.clone().all(available),
            Self::Shared(range) => shared[range.clone()].iter().copied().all(available),
        }
    }
}

fn checkpoint_indices<'a>(
    dependencies: impl Iterator<Item = &'a DependencyIndices>,
    shared: &[u32],
    capacity: usize,
) -> Vec<u32> {
    let mut indices = Vec::with_capacity(capacity);
    let mut ranges = Vec::with_capacity(dependencies.size_hint().0);
    let mut has_shared = false;
    for dependency in dependencies {
        match dependency {
            DependencyIndices::Contiguous(range) if !range.is_empty() => ranges.push(range.clone()),
            DependencyIndices::Contiguous(_) => {}
            DependencyIndices::Shared(range) => {
                has_shared = true;
                indices.extend_from_slice(&shared[range.clone()]);
            }
        }
    }
    // Rank sets usually form ranges. Sort the ranges and merge their union,
    // instead of sorting every rank reference at every checkpoint.
    ranges.sort_unstable_by_key(|range| range.start);
    let mut previous_end = 0;
    for range in ranges {
        indices.extend(range.start.max(previous_end)..range.end);
        previous_end = previous_end.max(range.end);
    }
    if has_shared {
        indices.sort_unstable();
        indices.dedup();
    }
    indices
}

/// One linear object inventory and the native matcher's interpretation of hits.
pub struct LookupPlan {
    request: Option<Arc<offload::PrefixQuery>>,
    indexed_resolve: Option<Arc<IndexedResolver>>,
    /// Build the sparse inventory only when the complete boundary is unavailable.
    pub recovery: Option<Arc<dyn Fn(&QueryRows) -> Result<LookupPlan, Error> + Send + Sync>>,
    history: Option<Arc<History>>,
    /// Absolute logical bound of this inventory, including its resource budget.
    pub max_tokens: i32,
    /// Physical objects in logical prefix order, possibly shared across ranks.
    pub objects: QueryInventory,
    /// Checkpoint bounds for the legacy per-key query path.
    pub fallback_tokens: HashMap<String, Checkpoint>,
    /// Prefix-closed Full groups; sliding-window holes do not bound State search.
    pub full_history_groups: HashSet<u32>,
    /// Resolve available physical keys and already supplied hot pages into one prefix.
    pub resolve: Arc<
        dyn Fn(
                &QueryInventory,
                &dyn Fn(&str) -> bool,
                &[ts_scheduler::PeerPageSlotView],
            ) -> Result<Option<PrefixPlan>, Error>
            + Send
            + Sync,
    >,
}

impl From<Vec<PrefixPlan>> for LookupPlan {
    fn from(candidates: Vec<PrefixPlan>) -> Self {
        let mut fallback_tokens: HashMap<String, Checkpoint> = HashMap::new();
        let mut families = HashMap::new();
        for candidate in &candidates {
            for object in &candidate.objects {
                let next = families.len();
                let family = *families
                    .entry((object.group_id, object.rank))
                    .or_insert(next);
                fallback_tokens
                    .entry(object.key.to_string())
                    .and_modify(|bound| {
                        bound.num_tokens = bound.num_tokens.min(candidate.num_tokens)
                    })
                    .or_insert(Checkpoint {
                        num_tokens: candidate.num_tokens,
                        layout: 0,
                        family,
                    });
            }
        }
        let mut request = offload::PrefixQuery::default();
        let mut tags = Vec::new();
        for object in candidates.iter().flat_map(|p| &p.objects) {
            request.objects.push(offload::PrefixObject {
                key: object.key.clone(),
                size: object.bytes,
            });
            tags.push(QueryTag {
                rank: object.rank,
                group_id: object.group_id,
                slot: object.slot,
            });
        }
        Self {
            request: None,
            indexed_resolve: None,
            recovery: None,
            history: None,
            max_tokens: candidates.iter().map(|p| p.num_tokens).max().unwrap_or(0),
            objects: QueryInventory::new(Arc::new(request), tags),
            fallback_tokens,
            full_history_groups: HashSet::new(),
            resolve: Arc::new(move |_, hits, reused| {
                let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
                Ok(candidates
                    .iter()
                    .find(|p| {
                        p.objects.iter().all(|o| {
                            hits(&o.key) || (o.slot >= 0 && reused.contains(&(o.group_id, o.slot)))
                        })
                    })
                    .cloned())
            }),
        }
    }
}

/// Query each physical key once, in bounded RPC batches. Failed object rows are
/// unavailable facts; only the native matcher decides whether a prefix resumes.
/// Query the complete boundary before building sparse checkpoint metadata.
/// Cache rows only within this attempt: fallback does not repeat Master RPCs,
/// while every later business request observes fresh metadata/protection.
pub fn query_inventory<B: Backend>(
    backend: &B,
    mut plan: LookupPlan,
    reused: &[ts_scheduler::PeerPageSlotView],
    limits: Limits,
    deadline: std::time::Instant,
) -> Result<Option<Hit>, Error> {
    if limits.max_query_keys == 0 || limits.max_query_keys > 8192 {
        return Err(Error("invalid query batch size".into()));
    }
    if let Some(request) = plan.request.as_ref() {
        return combined_query(backend, &plan, request, reused, limits, deadline);
    }
    struct Cached<'a, B: Backend> {
        backend: &'a B,
        rows: Mutex<HashMap<String, Vec<Replica>>>,
    }
    impl<B: Backend> Backend for Cached<'_, B> {
        type Prepared = B::Prepared;
        fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error> {
            let missing: Vec<_> = {
                let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
                keys.iter()
                    .filter(|key| !rows.contains_key(*key))
                    .cloned()
                    .collect()
            };
            if !missing.is_empty() {
                let found = self.backend.query(&missing)?;
                if found.len() != missing.len() {
                    return Err(Error("query result shape mismatch".into()));
                }
                let mut rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
                rows.extend(missing.into_iter().zip(found));
            }
            let rows = self.rows.lock().unwrap_or_else(|e| e.into_inner());
            Ok(keys.iter().map(|key| rows[key].clone()).collect())
        }
        fn prepare(
            &self,
            endpoint: &str,
            keys: &[String],
            bytes: &[u64],
            generations: &[[u64; 2]],
        ) -> Result<Self::Prepared, Error> {
            self.backend.prepare(endpoint, keys, bytes, generations)
        }
    }
    let backend = Cached {
        backend,
        rows: Mutex::new(HashMap::new()),
    };
    let mut best: Option<Hit> = None;
    loop {
        let recovery = plan.recovery.take();
        let first_query_keys = if recovery.is_some() { 128 } else { 1024 };
        let bound = plan.max_tokens;
        let known = backend
            .rows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        let next = query_one_inventory(
            &backend,
            plan,
            reused,
            limits,
            first_query_keys,
            deadline,
            &known,
        )?;
        if let Some(next) = next {
            if best
                .as_ref()
                .is_none_or(|hit| hit.num_tokens() < next.num_tokens())
            {
                best = Some(next);
            }
        }
        if best.as_ref().is_some_and(|hit| hit.num_tokens() >= bound)
            || std::time::Instant::now() >= deadline
        {
            return Ok(best);
        }
        let Some(recover) = recovery else {
            return Ok(best);
        };
        let known = backend
            .rows
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        plan = recover(&known)?;
    }
}

fn combined_query<B: Backend>(
    backend: &B,
    plan: &LookupPlan,
    request: &offload::PrefixQuery,
    reused: &[ts_scheduler::PeerPageSlotView],
    limits: Limits,
    deadline: std::time::Instant,
) -> Result<Option<Hit>, Error> {
    let _span = ts_scheduler::profile::span("L3::query_inventory");
    // A caller may compose Peer coverage after inventory construction. Apply
    // it to this transaction without changing the immutable key indices.
    let reused_pages: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
    let supplied: HashSet<u32> = plan
        .objects
        .tags
        .iter()
        .enumerate()
        .filter_map(|(i, tag)| {
            (tag.slot >= 0 && reused_pages.contains(&(tag.group_id, tag.slot))).then_some(i as u32)
        })
        .collect();
    let needs_trim = !supplied.is_empty()
        && request
            .layouts
            .iter()
            .flat_map(|l| l.full_kv.iter().chain(&l.checkpoints))
            .flat_map(|entry| &entry.objects)
            .any(|i| supplied.contains(i));
    let mut trimmed;
    let request = if needs_trim {
        trimmed = request.clone();
        for layout in &mut trimmed.layouts {
            for entry in layout.full_kv.iter_mut().chain(&mut layout.checkpoints) {
                entry.objects.retain(|i| !supplied.contains(i));
            }
        }
        &trimmed
    } else {
        request
    };
    let started = Instant::now();
    let reply = {
        let _span = ts_scheduler::profile::span("L3::master_query");
        backend.query_prefix(request, deadline)?
    };
    tracing::info!(
        stage = "master_query",
        wall_ms = started.elapsed().as_secs_f64() * 1000.,
        objects = request.objects.len(),
        layouts = request.layouts.len(),
        returned_objects = reply.objects.len(),
        "L3 query phase"
    );
    if reply.objects.is_empty() {
        return Ok(None);
    }
    let mut locations = HashMap::with_capacity(reply.objects.len());
    let mut available_indices = vec![false; request.objects.len()];
    for (index, rows) in reply.objects {
        let object = request
            .objects
            .get(index)
            .ok_or_else(|| Error("prefix result index outside request".into()))?;
        let replica = rows
            .into_iter()
            .filter(|r| r.bytes == object.size && !r.endpoint.is_empty())
            .min_by(|a, b| a.endpoint.cmp(&b.endpoint))
            .ok_or_else(|| Error("invalid protected prefix replica".into()))?;
        available_indices[index] = true;
        if locations
            .insert(object.key.as_str(), Some(replica))
            .is_some()
        {
            return Err(Error("duplicate protected prefix result".into()));
        }
    }
    let selected = if let Some(resolve) = &plan.indexed_resolve {
        resolve(&|index| available_indices[index], reused)?
    } else {
        (plan.resolve)(&plan.objects, &|key| locations.contains_key(key), reused)?
    };
    let Some(mut selected) = selected else {
        return Ok(None);
    };
    let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
    selected
        .objects
        .retain(|o| o.slot < 0 || !reused.contains(&(o.group_id, o.slot)));
    let mut unique = Vec::new();
    let mut bytes = 0u64;
    for object in &selected.objects {
        let Some(replica) = locations.get_mut(object.key.as_str()) else {
            return Err(Error("native prefix selected an unprotected object".into()));
        };
        // Several target ranks can use the same persistent object.
        if let Some(replica) = replica.take() {
            bytes = bytes
                .checked_add(replica.bytes)
                .ok_or_else(|| Error("prefix byte count overflow".into()))?;
            unique.push((object.key.to_string(), replica));
        }
    }
    if unique.is_empty() || bytes > limits.max_prepare_bytes {
        return Ok(None);
    }
    unique.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    Ok(Some(Hit {
        plan: selected,
        unique,
        bytes,
    }))
}

fn query_one_inventory<B: Backend>(
    backend: &B,
    plan: LookupPlan,
    reused: &[ts_scheduler::PeerPageSlotView],
    limits: Limits,
    first_query_keys: usize,
    deadline: std::time::Instant,
    known: &HashMap<String, Vec<Replica>>,
) -> Result<Option<Hit>, Error> {
    if limits.max_query_keys == 0 || limits.max_query_keys > 8192 {
        return Err(Error("invalid query batch size".into()));
    }
    let reused_pages: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
    let is_reused = |group, slot| slot >= 0 && reused_pages.contains(&(group, slot));
    struct ObjectIndex {
        bytes: u64,
        position: usize,
    }
    let mut keys = Vec::new();
    let mut inventory: HashMap<String, ObjectIndex> = HashMap::new();
    let mut checkpoint_families: HashMap<(usize, usize), Vec<usize>> = HashMap::new();
    for object in plan.objects.iter() {
        if is_reused(object.group_id, object.slot) {
            continue;
        }
        if let Some(index) = inventory.get(object.key.as_str()) {
            if index.bytes != object.bytes {
                return Err(Error("conflicting object sizes".into()));
            }
        } else {
            let position = keys.len();
            inventory.insert(
                object.key.to_string(),
                ObjectIndex {
                    bytes: object.bytes,
                    position,
                },
            );
            if let Some(checkpoint) = plan.fallback_tokens.get(object.key.as_str()) {
                checkpoint_families
                    .entry((checkpoint.layout, checkpoint.family))
                    .or_default()
                    .push(position);
            }
            keys.push(object.key.to_string());
        }
    }
    let mut locations = HashMap::new();
    let mut checked = HashSet::new();
    let mut missed_checkpoints: Vec<&Checkpoint> = Vec::new();
    for (key, rows) in known {
        let Some(object) = inventory.get(key) else {
            continue;
        };
        if let Some(replica) = rows
            .iter()
            .filter(|r| r.bytes == object.bytes && !r.endpoint.is_empty())
            .min_by(|a, b| a.endpoint.cmp(&b.endpoint))
        {
            locations.insert(key.clone(), replica.clone());
        } else if let Some(checkpoint) = plan.fallback_tokens.get(key) {
            missed_checkpoints.push(checkpoint);
        }
        checked.insert(key.clone());
    }

    let mut possible: Option<PrefixPlan> = None;
    loop {
        if possible.is_none() {
            if std::time::Instant::now() >= deadline {
                break;
            }
            possible = (plan.resolve)(
                &plan.objects,
                &|key| {
                    inventory.contains_key(key)
                        && (!checked.contains(key) || locations.contains_key(key))
                },
                reused,
            )?;
        }
        let Some(candidate) = possible.as_ref() else {
            break;
        };
        if candidate
            .objects
            .iter()
            .all(|o| is_reused(o.group_id, o.slot) || locations.contains_key(o.key.as_str()))
        {
            break;
        }
        if std::time::Instant::now() >= deadline {
            break;
        }
        // The native matcher has already accounted for history holes, local
        // pages, State boundaries and byte budgets. Prioritize dependencies
        // of its best remaining prefix, preserving the inventory's KV order.
        let needed: HashSet<_> = candidate
            .objects
            .iter()
            .filter(|o| !is_reused(o.group_id, o.slot))
            .map(|o| o.key.as_str())
            .collect();
        // Check the first missing history page before a large suffix. A cold
        // layout can then be ruled out without querying its later KV or State.
        // Once that page is confirmed, the rest stays a large batched query.
        let mut first_history_slots = HashMap::<u32, i32>::new();
        for object in candidate.objects.iter().filter(|o| {
            plan.full_history_groups.contains(&o.group_id) && !is_reused(o.group_id, o.slot)
        }) {
            first_history_slots
                .entry(object.group_id)
                .and_modify(|slot| *slot = (*slot).min(object.slot))
                .or_insert(object.slot);
        }
        let history_probe: HashSet<_> = candidate
            .objects
            .iter()
            .filter(|o| first_history_slots.get(&o.group_id) == Some(&o.slot))
            .filter(|o| !is_reused(o.group_id, o.slot) && !checked.contains(o.key.as_str()))
            .map(|o| o.key.as_str())
            .collect();
        let mut positions: Vec<_> = needed
            .iter()
            .filter(|key| history_probe.is_empty() || history_probe.contains(**key))
            .filter_map(|key| (!checked.contains(*key)).then(|| inventory[*key].position))
            .collect();
        positions.sort_unstable();
        positions.truncate(
            if checked.len() < limits.max_query_keys.min(first_query_keys) {
                limits.max_query_keys.min(first_query_keys)
            } else if checked.len() < limits.max_query_keys.min(1024) {
                limits.max_query_keys.min(1024)
            } else {
                limits.max_query_keys
            },
        );
        let mut batch: Vec<_> = positions.into_iter().map(|i| keys[i].clone()).collect();
        // Once the history is confirmed, batch lower checkpoints so sparse
        // State does not cost one RPC per boundary. A cold complete prefix
        // first queries only its own dependencies, without speculative keys.
        let history_ready = candidate
            .objects
            .iter()
            .filter(|o| plan.full_history_groups.contains(&o.group_id))
            .all(|o| is_reused(o.group_id, o.slot) || locations.contains_key(o.key.as_str()));
        let checkpoint_pending = candidate.objects.iter().any(|o| {
            plan.fallback_tokens.contains_key(o.key.as_str())
                && !locations.contains_key(o.key.as_str())
        });
        if !checked.is_empty()
            && history_ready
            && checkpoint_pending
            && batch.len() < limits.max_query_keys
        {
            let source = candidate.objects.iter().find_map(|o| {
                plan.fallback_tokens
                    .get(o.key.as_str())
                    .map(|entry| entry.layout)
            });
            // Probe the same physical shard that ruled out a higher checkpoint.
            // Other groups and owners remain mandatory in the selected plan.
            let family = missed_checkpoints
                .iter()
                .copied()
                .filter(|entry| {
                    Some(entry.layout) == source && entry.num_tokens >= candidate.num_tokens
                })
                .min_by_key(|entry| (entry.num_tokens, entry.family))
                .map(|entry| (entry.layout, entry.family));
            if let Some(family) = family.and_then(|key| checkpoint_families.get(&key)) {
                batch.extend(
                    family
                        .iter()
                        .map(|&i| &keys[i])
                        .filter(|key| {
                            !checked.contains(*key)
                                && !needed.contains(key.as_str())
                                && plan.fallback_tokens.get(*key).is_some_and(|entry| {
                                    Some(entry.layout) == source
                                        && entry.num_tokens < candidate.num_tokens
                                })
                        })
                        .take(limits.max_query_keys - batch.len())
                        .cloned(),
                );
            }
        }
        if batch.is_empty() {
            return Err(Error(
                "unresolved prefix has no unqueried dependencies".into(),
            ));
        }
        let rows = backend.query(&batch)?;
        if rows.len() != batch.len() {
            return Err(Error("query result shape mismatch".into()));
        }
        let mut required_missing = false;
        for (key, row) in batch.iter().zip(rows) {
            if let Some(replica) = row
                .into_iter()
                .filter(|r| r.bytes == inventory[key].bytes && !r.endpoint.is_empty())
                .min_by(|a, b| a.endpoint.cmp(&b.endpoint))
            {
                locations.insert(key.clone(), replica);
            } else {
                required_missing |= needed.contains(key.as_str());
                if let Some(checkpoint) = plan.fallback_tokens.get(key) {
                    missed_checkpoints.push(checkpoint);
                }
            }
        }
        checked.extend(batch.iter().cloned());
        // Positive rows do not change the optimistic boundary. Reusing it
        // avoids rebuilding all rank dependencies after every RPC. A required
        // miss invalidates it immediately; sparse State still searches lower.
        if required_missing {
            possible = None;
        }
    }
    // Revalidate once against current local pages as well as confirmed L3
    // rows. Querying never pins local KV; eviction during I/O must not turn an
    // optimistic plan into a published hit. This also recovers a shorter fully
    // confirmed checkpoint if the query deadline expired between RPCs.
    let selected = (plan.resolve)(&plan.objects, &|key| locations.contains_key(key), reused)?;
    let Some(mut selected) = selected else {
        return Ok(None);
    };
    selected.objects.retain(|o| !is_reused(o.group_id, o.slot));
    let mut unique = BTreeMap::new();
    for object in &selected.objects {
        let Some(replica) = locations.get(object.key.as_str()) else {
            return Err(Error("matched dependency absent from query results".into()));
        };
        unique.insert(object.key.to_string(), replica.clone());
    }
    let bytes = unique
        .values()
        .try_fold(0u64, |n, r| n.checked_add(r.bytes))
        .ok_or_else(|| Error("prefix byte count overflow".into()))?;
    if unique.is_empty() || bytes > limits.max_prepare_bytes {
        return Ok(None);
    }
    Ok(Some(Hit {
        plan: selected,
        unique: unique.into_iter().collect(),
        bytes,
    }))
}

/// Immutable layout context shared by metadata queries and CPU integration tests.
#[derive(Clone)]
pub struct LookupContext {
    /// Scheduler metadata; never held during backend calls.
    pub scheduler: Arc<parking_lot::Mutex<Scheduler>>,
    /// Reader member layouts.
    pub layouts: Vec<HostLayout>,
    /// Registered field/ownership contract for cross-layout reads.
    pub registered: Option<Arc<super::registered::Replica>>,
    /// Bounded address-free source layout catalog.
    pub catalog: Option<super::catalog::Catalog>,
    /// Shared prefix hash granularity.
    pub grain: i32,
    /// Maximum logical restoration boundary.
    pub max_restore: i32,
    /// Backend batch and source limits.
    pub limits: Limits,
}
impl LookupContext {
    /// Build an ordered inventory and use the native recovery matcher on results.
    pub fn plan(
        &self,
        prompt: &super::wire::Prompt,
        weight_version: &str,
        prefix: &str,
        reused: &[ts_scheduler::PeerPageSlotView],
    ) -> Result<LookupPlan, Error> {
        self.inventory(prompt, weight_version, prefix, reused)
    }

    /// Inventory Full KV and checkpoint dependencies for one Master query.
    pub fn inventory(
        &self,
        prompt: &super::wire::Prompt,
        weight_version: &str,
        prefix: &str,
        reused: &[ts_scheduler::PeerPageSlotView],
    ) -> Result<LookupPlan, Error> {
        let boundary = prompt.max_tokens.min(self.max_restore) / self.grain * self.grain;
        if boundary <= 0 || self.layouts.is_empty() {
            return Ok(Vec::<PrefixPlan>::new().into());
        }
        let started = Instant::now();
        let metadata = {
            let waiting = ts_scheduler::profile::span("L3::inventory_lock");
            let scheduler = self.scheduler.lock();
            drop(waiting);
            let locked = started.elapsed();
            let exporting = ts_scheduler::profile::span("L3::inventory_export");
            let result = scheduler
                .storage_query_objects_from_hashes(&prompt.tokens, &prompt.prefix_hashes, boundary)
                .map_err(|e| Error(e.to_string()));
            drop(exporting);
            drop(scheduler);
            tracing::info!(
                stage = "inventory_export",
                wall_ms = started.elapsed().as_secs_f64() * 1000.,
                lock_ms = locked.as_secs_f64() * 1000.,
                tokens = boundary,
                "L3 query phase"
            );
            result?
        };
        self.plan_metadata(prompt, weight_version, prefix, reused, metadata)
    }

    fn plan_metadata(
        &self,
        prompt: &super::wire::Prompt,
        weight_version: &str,
        prefix: &str,
        reused: &[ts_scheduler::PeerPageSlotView],
        mut metadata: ts_scheduler::StoragePrefixPlanView,
    ) -> Result<LookupPlan, Error> {
        let started = Instant::now();
        let _span = ts_scheduler::profile::span("L3::physical_inventory");
        let scheduler = &self.scheduler;
        let layouts = &self.layouts;
        let registered = &self.registered;
        let members = layouts.len();
        let grain = self.grain;
        let max_restore = self.max_restore;
        let limits = self.limits;
        let stored = self
            .catalog
            .as_ref()
            .map(|c| c.snapshot())
            .unwrap_or_default();
        let mut boundary = prompt.max_tokens.min(max_restore) / grain * grain;
        if boundary <= 0 || members == 0 {
            return Ok(Vec::<PrefixPlan>::new().into());
        }
        let (state_groups, full_history_groups) = {
            let scheduler = scheduler.lock();
            (
                scheduler
                    .state_cache_groups()
                    .into_iter()
                    .collect::<HashSet<_>>(),
                scheduler
                    .full_history_cache_groups()
                    .into_iter()
                    .collect::<HashSet<_>>(),
            )
        };
        // Bound physical expansion by the existing byte budget before making
        // one object per checkpoint and reader rank. Costs are optimistic over
        // source layouts; actual presence and per-layout costs are checked later.
        let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
        let group_count = layouts[0].groups.len();
        let is_state: Vec<_> = (0..group_count)
            .map(|g| state_groups.contains(&(g as u32)))
            .collect();
        let is_full: Vec<_> = (0..group_count)
            .map(|g| full_history_groups.contains(&(g as u32)))
            .collect();
        let mut required_counts = vec![0u64; group_count];
        let mut object_counts = vec![0usize; group_count];
        for object in &metadata.objects {
            let group = object.key.group_id as usize;
            let count = object_counts
                .get_mut(group)
                .ok_or_else(|| Error("query group outside reader layout".into()))?;
            *count += 1;
            if reused.contains(&(object.key.group_id, object.slot)) {
                continue;
            }
            if is_state[group] {
                required_counts[group] = 1;
            } else if is_full[group] {
                required_counts[group] += 1;
            }
        }
        let mut group_costs = HashMap::new();
        for (group, &count) in object_counts.iter().enumerate() {
            if count == 0 {
                continue;
            }
            let group = group as u32;
            let mut physical = HashMap::new();
            for layout in layouts {
                let rank = layout.key_rank(group).map_err(|e| Error(e.to_string()))?;
                let bytes = layout
                    .block_bytes(group)
                    .map_err(|e| Error(e.to_string()))? as u64;
                if physical.insert(rank, bytes).is_some_and(|old| old != bytes) {
                    return Err(Error("conflicting source group sizes".into()));
                }
            }
            let bytes = physical
                .values()
                .try_fold(0u64, |sum, &bytes| sum.checked_add(bytes))
                .ok_or_else(|| Error("source cost overflow".into()))?;
            group_costs.insert(group, bytes);
        }
        // Full history and one State checkpoint are a cheap admission trigger.
        // The exact matcher below includes window ranges and current local hits.
        let base_cost = |costs: &HashMap<u32, u64>| -> Result<u64, Error> {
            required_counts
                .iter()
                .enumerate()
                .try_fold(0u64, |sum, (group, &count)| {
                    if count == 0 {
                        return Ok(sum);
                    }
                    count
                        .checked_mul(costs[&(group as u32)])
                        .and_then(|bytes| sum.checked_add(bytes))
                        .ok_or_else(|| Error("source cost overflow".into()))
                })
        };
        if base_cost(&group_costs)? > limits.max_prepare_bytes {
            if let Some(target) = registered {
                for layout in &stored {
                    if layout.semantic != target.semantic || layout.weight_version != weight_version
                    {
                        continue;
                    }
                    let source = layout.contract();
                    for (&group, bytes) in &mut group_costs {
                        let Some(target_group) = target.contract.group_specs.get(group as usize)
                        else {
                            continue;
                        };
                        if let Some(index) = source
                            .group_specs
                            .iter()
                            .position(|g| g.group_id == target_group.group_id)
                        {
                            *bytes = (*bytes).min(layout.groups[index].bytes);
                        }
                    }
                }
            }
            if base_cost(&group_costs)? > limits.max_prepare_bytes {
                let hits: Vec<_> = metadata
                    .objects
                    .iter()
                    .map(|object| object.key.clone())
                    .collect();
                let costs: Vec<_> = metadata
                    .objects
                    .iter()
                    .map(|object| {
                        if reused.contains(&(object.key.group_id, object.slot)) {
                            0
                        } else {
                            group_costs[&object.key.group_id]
                        }
                    })
                    .collect();
                let scheduler = scheduler.lock();
                let feasible = scheduler
                    .resumable_storage_objects_with_budget(
                        &prompt.tokens,
                        &prompt.prefix_hashes,
                        boundary,
                        &hits,
                        &costs,
                        limits.max_prepare_bytes,
                    )
                    .map_err(|e| Error(e.to_string()))?
                    .max_tokens;
                if feasible <= 0 {
                    return Ok(Vec::<PrefixPlan>::new().into());
                }
                if feasible < boundary {
                    boundary = feasible;
                    metadata = scheduler
                        .storage_query_objects_from_hashes(
                            &prompt.tokens,
                            &prompt.prefix_hashes,
                            boundary,
                        )
                        .map_err(|e| Error(e.to_string()))?;
                    object_counts.fill(0);
                    for object in &metadata.objects {
                        object_counts[object.key.group_id as usize] += 1;
                    }
                }
            }
        }
        // Build field/ownership routes once per group, not one full transfer
        // description for every possible State boundary.
        struct Template {
            object: Object,
            key_group: u32,
            key_rank: i64,
            suffixes: Vec<(i32, Arc<str>, u32)>,
        }
        impl Template {
            fn key(&self, prefix: &str, hash: &str, offset: i32) -> String {
                let Ok(index) = self
                    .suffixes
                    .binary_search_by_key(&offset, |(offset, _, _)| *offset)
                else {
                    // Native matching can also describe a local dependency;
                    // an ordinal outside the queried inventory keeps exactly
                    // the ordinary key format.
                    return object_key(prefix, hash, self.key_group, offset, self.key_rank);
                };
                let suffix = &self.suffixes[index].1;
                let mut key = String::with_capacity(prefix.len() + hash.len() + suffix.len() + 1);
                key.push_str(prefix);
                key.push('_');
                key.push_str(hash);
                key.push_str(suffix);
                key
            }
        }
        struct SourceLayout {
            prefix: Arc<str>,
            groups: HashMap<u32, Vec<Template>>,
            physical: HashMap<u32, Vec<usize>>,
        }
        impl SourceLayout {
            fn new(prefix: String, templates: Vec<Template>) -> Self {
                let mut groups = HashMap::<u32, Vec<Template>>::new();
                for template in templates {
                    groups
                        .entry(template.object.group_id)
                        .or_default()
                        .push(template);
                }
                let physical = groups
                    .iter()
                    .map(|(&group, values)| {
                        let mut seen = HashSet::new();
                        (
                            group,
                            values
                                .iter()
                                .enumerate()
                                .filter_map(|(i, t)| {
                                    seen.insert((t.key_group, t.key_rank)).then_some(i)
                                })
                                .collect(),
                        )
                    })
                    .collect();
                Self {
                    prefix: prefix.into(),
                    groups,
                    physical,
                }
            }
        }
        let mut seen_groups = HashSet::new();
        let representative = ts_scheduler::StoragePrefixPlanView {
            max_tokens: boundary,
            checkpoints: Vec::new(),
            objects: metadata
                .objects
                .iter()
                .filter(|o| seen_groups.insert(o.key.group_id))
                .cloned()
                .collect(),
        };
        let mut sources = Vec::new();
        if let Some(plan) = PrefixPlan::from_metadata(&representative, prefix, layouts, 1_048_576)?
        {
            let mut templates = Vec::new();
            for object in plan.objects {
                let key_rank = layouts[object.rank]
                    .key_rank(object.group_id)
                    .map_err(|e| Error(e.to_string()))?;
                templates.push(Template {
                    key_group: object.group_id,
                    key_rank,
                    suffixes: Vec::new(),
                    object,
                });
            }
            sources.push(SourceLayout::new(prefix.to_owned(), templates));
        }
        if let Some(target) = registered {
            for layout in &stored {
                let sample = match layout.plan(&representative, target, weight_version, 1_048_576) {
                    Ok(Some(plan)) => plan,
                    Ok(None) => continue,
                    Err(error) => {
                        tracing::debug!(%error, "incompatible persistent source layout");
                        continue;
                    }
                };
                let source = layout.contract();
                let source_prefix = ts_l3::keys::key_prefix(
                    &layout.deployment_id,
                    weight_version,
                    if layout.has_draft { weight_version } else { "" },
                );
                let mut templates = Vec::new();
                for object in sample.objects {
                    let name = &target.contract.group_specs[object.group_id as usize].group_id;
                    let key_group = source
                        .group_specs
                        .iter()
                        .position(|g| &g.group_id == name)
                        .ok_or_else(|| Error("missing persistent source group".into()))?
                        as u32;
                    templates.push(Template {
                        object,
                        key_group,
                        key_rank: 0,
                        suffixes: Vec::new(),
                    });
                }
                sources.push(SourceLayout::new(source_prefix, templates));
            }
        }
        // Namespace, ownership and page ordinal are constant across content
        // hashes. Format that suffix once for each actual layout/ordinal,
        // instead of repeating integer formatting for every candidate page.
        let offsets = page_offsets_by_group(
            group_count,
            metadata
                .objects
                .iter()
                .map(|object| (object.key.group_id, object.key.page_offset)),
        );
        let mut suffix_names = Vec::<Arc<str>>::new();
        let mut suffix_ids = HashMap::new();
        for source in &mut sources {
            for (&group, templates) in &mut source.groups {
                for template in templates {
                    template.suffixes = offsets[group as usize]
                        .iter()
                        .map(|&offset| {
                            let text: Arc<str> = format!(
                                "|g{}|o{offset}|r{}|c0",
                                template.key_group, template.key_rank
                            )
                            .into();
                            let next = suffix_names.len() as u32;
                            let id = *suffix_ids.entry(text.clone()).or_insert_with(|| {
                                suffix_names.push(text.clone());
                                next
                            });
                            (offset, text, id)
                        })
                        .collect();
                    template
                        .suffixes
                        .sort_unstable_by_key(|(offset, _, _)| *offset);
                }
            }
        }
        struct Dependencies {
            indices: DependencyIndices,
            bytes: u64,
        }
        struct SourceDependencies {
            indices: Vec<u32>,
            logical: Vec<Dependencies>,
        }
        // Full, State and window objects at the same boundary share one hash
        // ordinal. Rank/source expansion below never hashes that string again.
        let hash_started = Instant::now();
        let source_setup_ms = started.elapsed().as_secs_f64() * 1000.;
        let mut hashes = HashMap::<String, u32>::new();
        let mut hash_names = Vec::<Arc<str>>::new();
        let mut previous_hash = None;
        let hash_indices: Vec<_> = metadata
            .objects
            .iter()
            .map(|logical| {
                let hash = logical.key.content_hash.as_str();
                if let Some((previous, index)) = previous_hash {
                    if previous == hash {
                        return index;
                    }
                }
                let index = if let Some(&index) = hashes.get(hash) {
                    index
                } else {
                    let index = hash_names.len() as u32;
                    hash_names.push(hash.into());
                    hashes.insert(logical.key.content_hash.clone(), index);
                    index
                };
                previous_hash = Some((hash, index));
                index
            })
            .collect();
        let unique_hashes = hash_names.len();
        let mut boundaries = vec![0; unique_hashes];
        for (i, hash) in prompt.prefix_hashes.iter().enumerate() {
            if let Some(&index) = hashes.get(hash.as_str()) {
                boundaries[index as usize] = (i as i32 + 1) * grain;
            }
        }
        if boundaries.contains(&0) {
            return Err(Error("query object hash outside prompt prefix".into()));
        }
        let mut request = offload::PrefixQuery {
            max_batch_objects: limits.max_query_keys,
            ..Default::default()
        };
        let mut families = HashMap::new();
        let mut contents = HashMap::new();
        let mut previous_content = None;
        let content_indices: Vec<_> = metadata
            .objects
            .iter()
            .zip(&hash_indices)
            .map(|(o, &hash)| {
                let key = (hash, o.key.page_offset);
                if let Some((previous, index)) = previous_content {
                    if previous == key {
                        return index;
                    }
                }
                let next = contents.len() as u32;
                let index = *contents.entry(key).or_insert(next);
                previous_content = Some((key, index));
                index
            })
            .collect();
        let hash_index_ms = hash_started.elapsed().as_secs_f64() * 1000.;
        let source_family_ids: Vec<HashMap<_, Vec<u32>>> = sources
            .iter()
            .map(|source| {
                source
                    .groups
                    .iter()
                    .map(|(&group, templates)| {
                        (
                            group,
                            templates
                                .iter()
                                .map(|t| {
                                    let next = families.len() as u32;
                                    *families
                                        .entry((source.prefix.as_ref(), t.key_group, t.key_rank))
                                        .or_insert(next)
                                })
                                .collect(),
                        )
                    })
                    .collect()
            })
            .collect();
        let physical_counts: Vec<usize> = sources
            .iter()
            .map(|source| {
                object_counts
                    .iter()
                    .enumerate()
                    .filter(|(_, &count)| count != 0)
                    .map(|(group, &count)| count * source.physical[&(group as u32)].len())
                    .sum()
            })
            .collect();
        let total_physical: usize = physical_counts.iter().sum();
        if total_physical > u32::MAX as usize {
            return Err(Error("query inventory index exceeds u32 range".into()));
        }
        let mut object_indices =
            ObjectOrdinals::new(families.len(), contents.len(), total_physical);
        let mut object_sizes = Vec::with_capacity(total_physical);
        let mut key_components = Vec::with_capacity(total_physical);
        let mut query_tags = Vec::with_capacity(total_physical);
        let mut prefix_names = Vec::<Arc<str>>::new();
        let mut prefix_ids = HashMap::new();
        let source_prefixes: Vec<_> = sources
            .iter()
            .map(|source| {
                let next = prefix_names.len() as u32;
                *prefix_ids.entry(source.prefix.clone()).or_insert_with(|| {
                    prefix_names.push(source.prefix.clone());
                    next
                })
            })
            .collect();
        let mut choices = Vec::<SourceDependencies>::with_capacity(sources.len());
        let mut object_expansion_ms = 0.;
        let mut checkpoint_dependencies_ms = 0.;
        for (source_index, source) in sources.iter().enumerate() {
            let objects_started = Instant::now();
            // Consecutive rank indices need only a range. Shared/reordered
            // identities retain their exact references in one source buffer.
            let mut physical_indices = Vec::new();
            let mut rank_indices =
                Vec::with_capacity(source.physical.values().map(Vec::len).max().unwrap_or(0));
            let mut dependencies = Vec::with_capacity(metadata.objects.len());
            let mut full = BTreeMap::<i32, Vec<u32>>::new();
            let family_ids = &source_family_ids[source_index];
            // Group/rank routes are constant across every content hash. Resolve
            // the maps once instead of repeating them for each logical object.
            let physical_groups: Vec<_> = (0..group_count)
                .map(|group| {
                    let group = group as u32;
                    source.physical.get(&group).map(|physical| {
                        physical
                            .iter()
                            .map(|&index| {
                                (&source.groups[&group][index], family_ids[&group][index])
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for (logical_index, logical) in metadata.objects.iter().enumerate() {
                let group = logical.key.group_id;
                let is_state = is_state[group as usize];
                let is_full = is_full[group as usize];
                let supplied =
                    logical.slot >= 0 && reused.contains(&(group, logical.slot)) && !is_state;
                rank_indices.clear();
                let mut bytes = 0u64;
                if !supplied {
                    let physical = physical_groups[group as usize]
                        .as_ref()
                        .ok_or_else(|| Error("missing physical query group".into()))?;
                    let hash = hash_indices[logical_index];
                    let suffix = physical[0]
                        .0
                        .suffixes
                        .binary_search_by_key(&logical.key.page_offset, |(offset, _, _)| *offset)
                        .map_err(|_| Error("missing query object ordinal".into()))?;
                    for &(template, family) in physical {
                        let identity = (family, content_indices[logical_index]);
                        let index = object_indices.get_or_insert_with(identity, || {
                            key_components.push((
                                source_prefixes[source_index],
                                hash,
                                template.suffixes[suffix].2,
                            ));
                            let index = object_sizes.len() as u32;
                            object_sizes.push(template.object.bytes);
                            query_tags.push(QueryTag {
                                slot: logical.slot,
                                rank: template.object.rank,
                                group_id: template.object.group_id,
                            });
                            index
                        });
                        if object_sizes[index as usize] != template.object.bytes {
                            return Err(Error("conflicting persistent object sizes".into()));
                        }
                        bytes = bytes
                            .checked_add(template.object.bytes)
                            .ok_or_else(|| Error("prefix cost overflow".into()))?;
                        rank_indices.push(index);
                    }
                }
                let indices = DependencyIndices::new(&rank_indices, &mut physical_indices);
                if is_full && !supplied {
                    indices.append_to(
                        &physical_indices,
                        full.entry(boundaries[hash_indices[logical_index] as usize])
                            .or_default(),
                    );
                }
                dependencies.push(Dependencies { indices, bytes });
            }
            object_expansion_ms += objects_started.elapsed().as_secs_f64() * 1000.;
            let checkpoints_started = Instant::now();
            let mut checkpoints = Vec::with_capacity(metadata.checkpoints.len());
            for point in &metadata.checkpoints {
                if point.max_tokens > boundary {
                    continue;
                }
                let references = point
                    .object_indices
                    .iter()
                    .map(|&i| dependencies[i].indices.len())
                    .sum();
                let indices = checkpoint_indices(
                    point
                        .object_indices
                        .iter()
                        .map(|&i| &dependencies[i].indices),
                    &physical_indices,
                    references,
                );
                checkpoints.push(offload::PrefixEntry {
                    position: point.max_tokens,
                    objects: indices,
                });
            }
            checkpoints.sort_unstable_by_key(|p| std::cmp::Reverse(p.position));
            request.layouts.push(offload::PrefixLayout {
                max_tokens: boundary,
                page_size: grain,
                full_kv: full
                    .into_iter()
                    .map(|(position, mut objects)| {
                        objects.sort_unstable();
                        objects.dedup();
                        offload::PrefixEntry { position, objects }
                    })
                    .collect(),
                checkpoints,
            });
            checkpoint_dependencies_ms += checkpoints_started.elapsed().as_secs_f64() * 1000.;
            choices.push(SourceDependencies {
                indices: physical_indices,
                logical: dependencies,
            });
        }
        let key_table_started = Instant::now();
        request.objects = object_sizes
            .into_iter()
            .zip(offload::PrefixKey::indexed(
                prefix_names,
                hash_names,
                suffix_names,
                key_components,
            )?)
            .map(|(size, key)| offload::PrefixObject { key, size })
            .collect();
        let key_table_ms = key_table_started.elapsed().as_secs_f64() * 1000.;
        // The final transfer plan is materialized only for the selected hit.
        let resolver_index_started = Instant::now();
        metadata.checkpoints.clear();
        if metadata.objects.len() > u32::MAX as usize {
            return Err(Error("query inventory index exceeds u32 range".into()));
        }
        let mut logical_indices =
            ObjectOrdinals::new(group_count, contents.len(), metadata.objects.len());
        for (i, object) in metadata.objects.iter().enumerate() {
            logical_indices.insert((object.key.group_id, content_indices[i]), i as u32);
        }
        let prompt = prompt.clone();
        let resolver = scheduler.clone();
        let resolver_index_ms = resolver_index_started.elapsed().as_secs_f64() * 1000.;
        tracing::info!(
            stage = "physical_inventory",
            wall_ms = started.elapsed().as_secs_f64() * 1000.,
            logical_objects = metadata.objects.len(),
            unique_hashes,
            physical_objects = request.objects.len(),
            layouts = request.layouts.len(),
            source_setup_ms,
            hash_index_ms,
            object_expansion_ms,
            checkpoint_dependencies_ms,
            key_table_ms,
            resolver_index_ms,
            checkpoint_candidates = request
                .layouts
                .iter()
                .map(|l| l.checkpoints.len())
                .sum::<usize>(),
            "L3 query phase"
        );
        let indexed_resolve: Arc<IndexedResolver> = Arc::new(move |available, reused| {
            let reused: HashSet<_> = reused.iter().map(|p| (p.group_id, p.slot)).collect();
            let mut best: Option<PrefixPlan> = None;
            for (variant, source) in sources.iter().enumerate() {
                let mut hits = Vec::new();
                let mut costs = Vec::new();
                for (i, logical) in metadata.objects.iter().enumerate() {
                    let choice = &choices[variant];
                    let dep = &choice.logical[i];
                    let supplied =
                        logical.slot >= 0 && reused.contains(&(logical.key.group_id, logical.slot));
                    if supplied || dep.indices.all(&choice.indices, |i| available(i as usize)) {
                        hits.push(logical.key.clone());
                        costs.push(if supplied { 0 } else { dep.bytes });
                    }
                }
                let match_started = Instant::now();
                let matched = {
                    let waiting = ts_scheduler::profile::span("L3::match_lock");
                    let scheduler = resolver.lock();
                    drop(waiting);
                    let lock_time = match_started.elapsed();
                    let matching = ts_scheduler::profile::span("L3::match");
                    let result = scheduler
                        .resumable_storage_objects_with_budget(
                            &prompt.tokens,
                            &prompt.prefix_hashes,
                            boundary,
                            &hits,
                            &costs,
                            limits.max_prepare_bytes,
                        )
                        .map_err(|e| Error(e.to_string()));
                    drop(matching);
                    drop(scheduler);
                    tracing::info!(
                        stage = "native_match",
                        wall_ms = match_started.elapsed().as_secs_f64() * 1000.,
                        lock_ms = lock_time.as_secs_f64() * 1000.,
                        variant,
                        "L3 query phase"
                    );
                    result?
                };
                if matched.max_tokens <= best.as_ref().map_or(0, |p| p.num_tokens) {
                    continue;
                }
                let mut objects = Vec::new();
                for dependency in matched.objects {
                    if dependency.slot >= 0
                        && reused.contains(&(dependency.key.group_id, dependency.slot))
                    {
                        continue;
                    }
                    let hash = hashes
                        .get(dependency.key.content_hash.as_str())
                        .ok_or_else(|| {
                            Error("native match requires an unqueried dependency".into())
                        })?;
                    let content = contents
                        .get(&(*hash, dependency.key.page_offset))
                        .ok_or_else(|| {
                            Error("native match requires an unqueried dependency".into())
                        })?;
                    let logical = logical_indices
                        .get((dependency.key.group_id, *content))
                        .ok_or_else(|| {
                            Error("native match requires an unqueried dependency".into())
                        })?;
                    let choice = &choices[variant];
                    if !choice.logical[logical as usize]
                        .indices
                        .all(&choice.indices, |i| available(i as usize))
                    {
                        return Err(Error(
                            "native match requires an unavailable dependency".into(),
                        ));
                    }
                    for template in &source.groups[&dependency.key.group_id] {
                        let key = template.key(
                            &source.prefix,
                            &dependency.key.content_hash,
                            dependency.key.page_offset,
                        );
                        objects.push(Object {
                            key: key.into(),
                            slot: dependency.slot,
                            rank: template.object.rank,
                            group_id: template.object.group_id,
                            bytes: template.object.bytes,
                            fragments: template.object.fragments.clone(),
                        });
                    }
                }
                best = Some(PrefixPlan {
                    num_tokens: matched.max_tokens,
                    members,
                    objects,
                });
            }
            Ok(best)
        });
        let request = Arc::new(request);
        let objects = QueryInventory::new(request.clone(), query_tags);
        Ok(LookupPlan {
            request: Some(request),
            indexed_resolve: Some(indexed_resolve.clone()),
            objects,
            recovery: None,
            history: None,
            max_tokens: boundary,
            fallback_tokens: HashMap::new(),
            full_history_groups,
            resolve: Arc::new(move |inventory, available, reused| {
                indexed_resolve(
                    &|index| available(inventory.request.objects[index].key.as_str()),
                    reused,
                )
            }),
        })
    }
}

/// Backend source ownership before the read. Dropping this releases unused
/// staging; implementations must not expose addresses before `begin_read`.
pub trait PreparedSource: Send {
    /// The source ownership once reads may have been submitted.
    type Reading: ReadingSource;
    /// Check the remaining source TTL before any native read is submitted.
    fn begin_read(self) -> Result<Self::Reading, Error>;
}

/// An issued source lease. Drop must NOT release it before native retirement.
pub trait ReadingSource: Send {
    /// The registered source descriptors in preparation key order.
    fn source(&self) -> &Ready;
    /// Called only after every reader retired; confirms the lease was alive.
    fn release_retired(self) -> Result<bool, Error>;
}

impl PreparedSource for offload::PreparedLease {
    type Reading = offload::ReadingLease;
    fn begin_read(self) -> Result<Self::Reading, Error> {
        offload::PreparedLease::begin_read(self).map_err(Into::into)
    }
}
impl ReadingSource for offload::ReadingLease {
    fn source(&self) -> &Ready {
        offload::ReadingLease::source(self)
    }
    fn release_retired(self) -> Result<bool, Error> {
        self.retired().release().map_err(Into::into)
    }
}

/// Only the storage network is abstracted; planning and lifetime logic are shared.
pub trait Backend: Send + Sync {
    /// Observe optional native metadata stages without exposing scheduler state.
    fn observe_queries(&self, _observer: Option<offload::QueryObserver>) {}
    /// Prepared source ownership.
    type Prepared: PreparedSource;
    /// Complete SSD replicas, in input key order. Empty rows are misses.
    fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error>;
    /// One ordered Full KV and sparse-checkpoint transaction, including renewal.
    fn query_prefix(
        &self,
        _request: &offload::PrefixQuery,
        _deadline: std::time::Instant,
    ) -> Result<offload::PrefixResult, Error> {
        Err(Error(
            "backend does not implement combined prefix queries".into(),
        ))
    }
    /// Prepare exactly these objects at one provider without reader destinations.
    fn prepare(
        &self,
        endpoint: &str,
        keys: &[String],
        bytes: &[u64],
        generations: &[[u64; 2]],
    ) -> Result<Self::Prepared, Error>;
}

/// The deployed Mooncake SDK, selected explicitly at startup.
pub struct Mooncake {
    /// Native RPC adapter loaded separately from the transfer engine.
    pub client: Arc<offload::Client>,
    /// Master RPC endpoint.
    pub master: String,
    /// Object tenant.
    pub tenant: String,
    /// Per-RPC deadline, including connection setup.
    pub timeout: Duration,
}

impl Backend for Mooncake {
    fn observe_queries(&self, observer: Option<offload::QueryObserver>) {
        self.client.set_query_observer(observer);
    }
    type Prepared = offload::PreparedLease;
    fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error> {
        self.client
            .query(&self.master, &self.tenant, keys, self.timeout)
            .map_err(Into::into)
    }
    fn query_prefix(
        &self,
        request: &offload::PrefixQuery,
        deadline: std::time::Instant,
    ) -> Result<offload::PrefixResult, Error> {
        let remaining = deadline
            .checked_duration_since(std::time::Instant::now())
            .ok_or_else(|| Error("metadata query deadline elapsed".into()))?;
        self.client
            .query_prefix(
                &self.master,
                &self.tenant,
                request,
                self.timeout.min(remaining),
            )
            .map_err(Into::into)
    }
    fn prepare(
        &self,
        endpoint: &str,
        keys: &[String],
        bytes: &[u64],
        generations: &[[u64; 2]],
    ) -> Result<Self::Prepared, Error> {
        self.client
            .prepare(
                endpoint,
                &self.tenant,
                keys,
                bytes,
                generations,
                self.timeout,
            )
            .map_err(Into::into)
    }
}

/// One bounded request's source work. These are not inference memory limits.
#[derive(Debug, Clone, Copy)]
pub struct Limits {
    /// Unique object keys across all candidate boundaries.
    pub max_query_keys: usize,
    /// Candidate complete boundaries, longest first.
    pub max_candidates: usize,
    /// Bytes staged for this request, deduplicated across owners.
    pub max_prepare_bytes: u64,
    /// Bytes in each provider prepare RPC, within the provider's arena limit.
    pub max_source_batch_bytes: u64,
    /// Provider batches per request, bounding RPC and lease bookkeeping.
    pub max_source_batches: usize,
}

/// Source staging reserved by this reader, including unknown native lifetimes.
#[derive(Clone)]
pub struct SourceBudget(Arc<Mutex<BudgetState>>);

struct BudgetState {
    limit: u64,
    held: u64,
    quarantined: u64,
}
struct Credit {
    budget: SourceBudget,
    bytes: u64,
}

impl SourceBudget {
    /// An explicit byte budget shared by all preparations on this worker.
    pub fn new(limit: u64) -> Result<Self, Error> {
        if limit == 0 {
            return Err(Error("zero source staging budget".into()));
        }
        Ok(Self(Arc::new(Mutex::new(BudgetState {
            limit,
            held: 0,
            quarantined: 0,
        }))))
    }
    /// (held bytes, bytes withheld after unproven retirement).
    pub fn usage(&self) -> (u64, u64) {
        let state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        (state.held, state.quarantined)
    }
    /// Advisory remaining bytes; only reserve performs admission.
    pub fn available(&self) -> u64 {
        let state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        state.limit - state.held
    }
    fn reserve(&self, bytes: u64) -> Option<Credit> {
        let mut state = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let held = state.held.checked_add(bytes)?;
        if held > state.limit {
            return None;
        }
        state.held = held;
        Some(Credit {
            budget: self.clone(),
            bytes,
        })
    }
}
impl Credit {
    fn quarantine(mut self) {
        let mut state = self.budget.0.lock().unwrap_or_else(|e| e.into_inner());
        state.quarantined += self.bytes;
        // Keep the charge until worker restart. A timer is not DMA retirement.
        self.bytes = 0;
    }
}
impl Drop for Credit {
    fn drop(&mut self) {
        self.budget.0.lock().unwrap_or_else(|e| e.into_inner()).held -= self.bytes;
    }
}

/// A queried complete boundary. It owns no source lease or destination pages.
pub struct Hit {
    plan: PrefixPlan,
    unique: Vec<(String, Replica)>,
    bytes: u64,
}
impl Hit {
    /// Prepare only the pages ordinary admission actually needs. Query may
    /// have included pages that became local while the metadata was in flight.
    pub fn restrict_to(
        mut self,
        destinations: &[ts_scheduler::PeerPageSlotView],
    ) -> Result<Self, Error> {
        let available: HashSet<_> = self
            .plan
            .objects
            .iter()
            .map(|object| (object.rank, object.group_id, object.slot))
            .collect();
        for destination in destinations {
            for rank in 0..self.plan.members {
                if !available.contains(&(rank, destination.group_id, destination.slot)) {
                    return Err(Error(format!(
                        "admitted destination missing from storage plan: rank={rank} group={} slot={} boundary={} planned_objects={}",
                        destination.group_id,
                        destination.slot,
                        self.plan.num_tokens,
                        self.plan.objects.len()
                    )));
                }
            }
        }
        let needed: HashSet<_> = destinations
            .iter()
            .map(|page| (page.group_id, page.slot))
            .collect();
        self.plan
            .objects
            .retain(|object| needed.contains(&(object.group_id, object.slot)));
        if self.plan.objects.is_empty() {
            return Err(Error("empty storage preparation".into()));
        }
        let keys: HashSet<_> = self
            .plan
            .objects
            .iter()
            .map(|object| object.key.as_str())
            .collect();
        self.unique.retain(|(key, _)| keys.contains(key.as_str()));
        self.bytes = self
            .unique
            .iter()
            .try_fold(0u64, |sum, (_, replica)| sum.checked_add(replica.bytes))
            .ok_or_else(|| Error("prefix byte count overflow".into()))?;
        Ok(self)
    }

    /// Exact boundary to consider in a routing/admission cost estimate.
    pub fn num_tokens(&self) -> i32 {
        self.plan.num_tokens
    }
    /// Bytes copied to all reader owners, including replicated destinations.
    pub fn transfer_bytes(&self) -> Result<u64, Error> {
        self.plan.objects.iter().try_fold(0u64, |n, object| {
            let bytes = if object.fragments.is_empty() {
                object.bytes
            } else {
                object.fragments.iter().try_fold(0u64, |sum, fragment| {
                    fragment
                        .bytes
                        .checked_mul(fragment.rows)
                        .and_then(|bytes| sum.checked_add(bytes))
                        .ok_or_else(|| Error("fragment transfer byte count overflow".into()))
                })?
            };
            n.checked_add(bytes)
                .ok_or_else(|| Error("prefix transfer byte count overflow".into()))
        })
    }
    /// Physical bytes to stage, deduplicated across logical owners.
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Query only the supplied bounded complete-boundary candidates. A Full hit
/// without its SWA/State/owner dependencies cannot become a hit.
pub fn query<B: Backend>(
    backend: &B,
    candidates: &[PrefixPlan],
    limits: Limits,
) -> Result<Option<Hit>, Error> {
    if limits.max_query_keys == 0
        || limits.max_query_keys > 8192
        || limits.max_candidates == 0
        || limits.max_prepare_bytes == 0
        || limits.max_source_batch_bytes > (1 << 31)
        || limits.max_source_batches == 0
        || candidates.len() > limits.max_candidates
    {
        return Err(Error("invalid or exceeded source limits".into()));
    }
    let mut keys = Vec::new();
    let mut sizes = HashMap::new();
    let mut previous = i32::MAX;
    let mut members = None;
    for (index, plan) in candidates.iter().enumerate() {
        if candidates[..index].contains(plan) {
            return Err(Error("duplicate complete-boundary candidate".into()));
        }
        if plan.num_tokens <= 0
            || plan.num_tokens > previous
            || plan.members == 0
            || members.is_some_and(|n| n != plan.members)
            || plan.objects.is_empty()
        {
            return Err(Error(
                "invalid complete-boundary candidate order/shape".into(),
            ));
        }
        previous = plan.num_tokens;
        members = Some(plan.members);
        let mut slots = HashSet::new();
        for object in &plan.objects {
            if object.rank >= plan.members
                || object.slot < 0
                || object.bytes == 0
                || object.key.is_empty()
                || !slots.insert((object.rank, object.group_id, object.slot))
            {
                return Err(Error("invalid or duplicated prefix dependency".into()));
            }
            if let Some(bytes) = sizes.insert(object.key.to_string(), object.bytes) {
                if bytes != object.bytes {
                    return Err(Error("conflicting object sizes".into()));
                }
            } else {
                keys.push(object.key.to_string());
                if keys.len() > limits.max_query_keys {
                    return Err(Error("query key budget exceeded".into()));
                }
            }
        }
        if (0..plan.members).any(|rank| !plan.objects.iter().any(|o| o.rank == rank)) {
            return Err(Error("missing owner's dependency plan".into()));
        }
    }
    if keys.is_empty() {
        return Ok(None);
    }
    let rows = backend.query(&keys)?;
    if rows.len() != keys.len() {
        return Err(Error("query result shape mismatch".into()));
    }
    let locations: HashMap<_, _> = keys.into_iter().zip(rows).collect();
    for plan in candidates {
        let mut selected = BTreeMap::new();
        let mut complete = true;
        for object in &plan.objects {
            let location = locations[object.key.as_str()]
                .iter()
                .filter(|r| r.bytes == object.bytes && !r.endpoint.is_empty())
                .min_by(|a, b| a.endpoint.cmp(&b.endpoint));
            let Some(replica) = location else {
                complete = false;
                break;
            };
            selected.insert(object.key.to_string(), replica.clone());
        }
        if !complete {
            continue;
        }
        let bytes = selected
            .values()
            .try_fold(0u64, |sum, replica| sum.checked_add(replica.bytes))
            .ok_or_else(|| Error("prefix byte count overflow".into()))?;
        if bytes > limits.max_prepare_bytes {
            continue;
        }
        return Ok(Some(Hit {
            plan: plan.clone(),
            bytes,
            unique: selected.into_iter().collect(),
        }));
    }
    Ok(None)
}

struct Batch<S> {
    keys: Vec<String>,
    source: S,
}

/// Prepared source buffers waiting for ordinary L1 admission. Dropping an
/// unadmitted prefix releases sources and credits; it never touches L1/L2.
pub struct PreparedPrefix<P: PreparedSource> {
    plan: PrefixPlan,
    batches: Vec<Batch<P>>,
    credit: Credit,
}

type PrepareJob = (String, Vec<String>, Vec<u64>, Vec<[u64; 2]>);

fn prepare_jobs(unique: Vec<(String, Replica)>, limits: Limits) -> Result<Vec<PrepareJob>, Error> {
    // A source object is indivisible in the provider RPC. Adapt an omitted
    // batch size to the largest object, rather than rejecting a TP1 State
    // whose packed object is larger than the nominal batch. Explicit caps
    // remain hard limits; the native RPC and provider arena still bound it.
    let max_source_batch_bytes = if limits.max_source_batch_bytes == 0 {
        unique
            .iter()
            .map(|(_, replica)| replica.bytes)
            .max()
            .unwrap_or(0)
            .max(128 * 1024 * 1024)
    } else {
        limits.max_source_batch_bytes
    };
    if max_source_batch_bytes > 1 << 31 {
        return Err(Error(
            "source object exceeds native prepare capacity".into(),
        ));
    }
    let mut by_owner: BTreeMap<String, Vec<(String, Replica)>> = BTreeMap::new();
    for (key, replica) in unique {
        by_owner
            .entry(replica.endpoint.clone())
            .or_default()
            .push((key, replica));
    }
    let mut jobs = Vec::new();
    for (endpoint, objects) in by_owner {
        let mut keys = Vec::new();
        let mut sizes = Vec::new();
        let mut generations = Vec::new();
        let mut total = 0u64;
        for (key, replica) in objects {
            let bytes = replica.bytes;
            if bytes > max_source_batch_bytes {
                return Err(Error("object exceeds source batch capacity".into()));
            }
            if keys.len() == 1024 || total > max_source_batch_bytes - bytes {
                jobs.push((
                    endpoint.clone(),
                    std::mem::take(&mut keys),
                    std::mem::take(&mut sizes),
                    std::mem::take(&mut generations),
                ));
                total = 0;
            }
            keys.push(key);
            sizes.push(bytes);
            generations.push(replica.generation);
            total += bytes;
        }
        if !keys.is_empty() {
            jobs.push((endpoint, keys, sizes, generations));
        }
    }
    if jobs.len() > limits.max_source_batches {
        return Err(Error("source batch budget exceeded".into()));
    }
    Ok(jobs)
}

/// Stage a queried hit. Errors unwind all earlier source batches. The caller
/// must discard stale hits and reacquire on a later attempt, not publish them.
pub fn prepare<B: Backend>(
    backend: &B,
    hit: Hit,
    limits: Limits,
    budget: &SourceBudget,
) -> Result<Option<PreparedPrefix<B::Prepared>>, Error> {
    let Some(credit) = budget.reserve(hit.bytes) else {
        return Ok(None);
    };
    if hit.bytes > limits.max_prepare_bytes
        || limits.max_source_batch_bytes > (1 << 31)
        || limits.max_source_batches == 0
    {
        return Err(Error("invalid preparation limits".into()));
    }
    let started = Instant::now();
    let jobs = prepare_jobs(hit.unique, limits)?;
    let plan_seconds = started.elapsed().as_secs_f64();
    let requested_batches = jobs.len();
    let mut rpc_seconds = 0.;
    let mut completed_batches = 0;
    let result = (|| {
        let mut batches = Vec::new();
        for (endpoint, keys, sizes, generations) in jobs {
            let called = Instant::now();
            let result = backend.prepare(&endpoint, &keys, &sizes, &generations);
            rpc_seconds += called.elapsed().as_secs_f64();
            let source = result?;
            completed_batches += 1;
            batches.push(Batch { keys, source });
        }
        Ok::<_, Error>(batches)
    })();
    // One summary per preparation, not per object or batch. RPC time includes
    // provider staging; its server-side queue/I/O timers are nested within it.
    tracing::info!(
        event = "ts_l3_source_batches",
        requested_batches,
        completed_batches,
        bytes = hit.bytes,
        plan_s = plan_seconds,
        rpc_s = rpc_seconds,
        total_s = started.elapsed().as_secs_f64(),
        success = result.is_ok(),
        "L3 source batch preparation"
    );
    let batches = result?;
    Ok(Some(PreparedPrefix {
        plan: hit.plan,
        batches,
        credit,
    }))
}

impl<P: PreparedSource> PreparedPrefix<P> {
    /// Boundary prepared for admission. It is not published in the reader cache.
    pub fn num_tokens(&self) -> i32 {
        self.plan.num_tokens
    }
    /// After ordinary admission and its Device fence, reject expired source
    /// leases before exposing addresses. On partial failure no read was submitted.
    pub fn begin_read(self) -> Result<ReadingPrefix<P::Reading>, Error> {
        let mut batches: Vec<Batch<P::Reading>> = Vec::new();
        for batch in self.batches {
            match batch.source.begin_read() {
                Ok(source) => batches.push(Batch {
                    keys: batch.keys,
                    source,
                }),
                Err(error) => {
                    for batch in batches {
                        let _ = batch.source.release_retired();
                    }
                    return Err(error);
                }
            }
        }
        Ok(ReadingPrefix {
            plan: self.plan,
            batches,
            credit: Some(self.credit),
            retired: false,
        })
    }
}

/// Sources possibly in use by native readers. Dropping without `finish` keeps
/// leases at their providers and quarantines credits. The caller must also
/// keep destination pages until native retirement or terminate the worker.
pub struct ReadingPrefix<R: ReadingSource> {
    plan: PrefixPlan,
    batches: Vec<Batch<R>>,
    credit: Option<Credit>,
    retired: bool,
}

/// Facts to feed into ordinary landing agreement; only Complete publishes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Completion {
    /// Every owner read and retired, and every provider confirmed its live lease.
    Complete,
    /// Safe to retry/recompute: no writes remain, but some bytes are not vouched for.
    FailedRetired,
    /// Destination ownership must be retained; do not turn a timeout into success.
    Unretired,
}

impl<R: ReadingSource> ReadingPrefix<R> {
    /// The exact boundary represented by these sources.
    pub fn num_tokens(&self) -> i32 {
        self.plan.num_tokens
    }
    /// Immutable sources for one rank's admitted destinations. This includes
    /// all dependencies; ordinary admission may already hold some of them.
    pub fn objects(&self, rank: usize) -> Result<Vec<PreparedObject>, Error> {
        if rank >= self.plan.members {
            return Err(Error("unknown read owner".into()));
        }
        let mut sources = HashMap::new();
        for batch in &self.batches {
            let source = batch.source.source();
            if source.addresses.len() != batch.keys.len() || source.session.is_empty() {
                return Err(Error("prepared source shape mismatch".into()));
            }
            for (key, address) in batch.keys.iter().zip(&source.addresses) {
                sources.insert(key.as_str(), (source.session.as_str(), *address));
            }
        }
        self.plan
            .objects
            .iter()
            .filter(|o| o.rank == rank)
            .map(|o| {
                let (session, address) = sources
                    .get(o.key.as_str())
                    .ok_or_else(|| Error("missing prepared dependency".into()))?;
                if *address == 0 || address.checked_add(o.bytes).is_none() {
                    return Err(Error("invalid prepared address range".into()));
                }
                Ok(PreparedObject {
                    group_id: o.group_id,
                    slot: o.slot,
                    session: (*session).into(),
                    address: *address,
                    bytes: o.bytes,
                    fragments: o.fragments.to_vec(),
                })
            })
            .collect()
    }
    /// Apply the agreed outcomes, one per reader member. A malformed/missing
    /// report cannot prove retirement. Release all retired sources even if one
    /// provider has restarted, expired its lease or failed its release RPC.
    pub fn finish(mut self, outcomes: &[ReadOutcome]) -> Completion {
        if outcomes.len() != self.plan.members || outcomes.iter().any(|o| !o.retired()) {
            return Completion::Unretired;
        }
        self.retired = true;
        let mut complete = outcomes.iter().all(|o| o.succeeded());
        for batch in self.batches.drain(..) {
            complete &= batch.source.release_retired().unwrap_or(false);
        }
        if complete {
            Completion::Complete
        } else {
            Completion::FailedRetired
        }
    }
}
impl<R: ReadingSource> Drop for ReadingPrefix<R> {
    fn drop(&mut self) {
        if !self.retired {
            if let Some(credit) = self.credit.take() {
                credit.quarantine();
            }
        }
    }
}

// Group IDs are the scheduler's dense layout indices. Keep every distinct
// offset, but avoid hashing identical offsets repeated across candidate rows.
fn page_offsets_by_group(
    group_count: usize,
    objects: impl IntoIterator<Item = (u32, i32)>,
) -> Vec<HashSet<i32>> {
    let mut offsets = vec![HashSet::new(); group_count];
    let mut previous = vec![None; group_count];
    for (group, offset) in objects {
        let group = group as usize;
        if previous[group] != Some(offset) {
            offsets[group].insert(offset);
            previous[group] = Some(offset);
        }
    }
    offsets
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::peer::{
        geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
        prepared::read_spans,
        read::{Arena, PageReader},
    };
    use ts_scheduler::PeerPageView;

    #[test]
    fn page_offsets_keep_all_values_across_repeated_and_interleaved_groups() {
        let objects = [
            (2, 0),
            (0, 3),
            (2, 0),
            (0, 3),
            (2, -1),
            (2, 0),
            (0, i32::MAX),
            (2, i32::MIN),
            (0, 3),
            (2, i32::MIN),
        ];
        for reverse in [false, true] {
            let mut order = objects.to_vec();
            if reverse {
                order.reverse();
            }
            let offsets = page_offsets_by_group(4, order);
            assert_eq!(offsets[0], HashSet::from([3, i32::MAX]));
            assert!(offsets[1].is_empty());
            assert_eq!(offsets[2], HashSet::from([0, -1, i32::MIN]));
            assert!(offsets[3].is_empty());
        }
        assert!(page_offsets_by_group(0, []).is_empty());
    }

    #[test]
    fn query_inventory_owns_keys_and_preserves_distinct_landings() {
        let mut request = offload::PrefixQuery::default();
        request.objects = offload::PrefixKey::shared(vec![
            ("prefix".into(), "hash".into(), "|g0|o0|r0|c0".into()),
            ("prefix".into(), "hash".into(), "|g1|o0|r7|c0".into()),
        ])
        .into_iter()
        .enumerate()
        .map(|(i, key)| offload::PrefixObject {
            key,
            size: 16 * (i as u64 + 1),
        })
        .collect();
        let owner = Arc::new(request);
        let inventory = QueryInventory::new(
            owner.clone(),
            vec![
                QueryTag {
                    rank: 0,
                    group_id: 0,
                    slot: 31,
                },
                QueryTag {
                    rank: 7,
                    group_id: 1,
                    slot: 1,
                },
            ],
        );
        drop(owner);
        let observed: Vec<_> = inventory
            .iter()
            .map(|o| (o.key.to_string(), o.rank, o.group_id, o.slot, o.bytes))
            .collect();
        assert_eq!(
            observed,
            vec![
                ("prefix_hash|g0|o0|r0|c0".into(), 0, 0, 31, 16),
                ("prefix_hash|g1|o0|r7|c0".into(), 7, 1, 1, 32),
            ]
        );
        let key = inventory.iter().next().unwrap().key.clone();
        drop(inventory);
        assert_eq!(key.as_str(), "prefix_hash|g0|o0|r0|c0");
    }

    #[test]
    fn dependency_ranges_preserve_shared_shards_order_and_missing_members() {
        let mut shared = Vec::new();
        for indices in [
            vec![],
            vec![5],
            vec![3, 4, 5, 6],
            vec![7, 2, 9],
            vec![2, 3, 3],
            vec![u32::MAX],
        ] {
            let range = DependencyIndices::new(&indices, &mut shared);
            let mut restored = Vec::new();
            range.append_to(&shared, &mut restored);
            assert_eq!(restored, indices);
            assert_eq!(range.len(), indices.len());
            assert!(range.all(&shared, |_| true));
            for &missing in &indices {
                assert!(!range.all(&shared, |index| index != missing));
            }
        }
    }

    #[test]
    fn checkpoint_ranges_merge_overlaps_and_keep_noncontiguous_dependencies() {
        for entries in [
            vec![],
            vec![vec![]],
            vec![vec![7, 8, 9], vec![1, 2, 3], vec![3, 4, 5]],
            vec![vec![7, 2, 9], vec![2, 3, 4], vec![9, 1, 9]],
            vec![vec![u32::MAX], vec![u32::MAX], vec![0, 1]],
        ] {
            let mut shared = Vec::new();
            let dependencies: Vec<_> = entries
                .iter()
                .map(|entry| DependencyIndices::new(entry, &mut shared))
                .collect();
            let expected: std::collections::BTreeSet<_> =
                entries.iter().flatten().copied().collect();
            for reverse in [false, true] {
                let mut order: Vec<_> = dependencies.iter().collect();
                if reverse {
                    order.reverse();
                }
                assert_eq!(
                    checkpoint_indices(
                        order.into_iter(),
                        &shared,
                        entries.iter().map(Vec::len).sum()
                    ),
                    expected.iter().copied().collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn object_ordinals_preserve_exact_identity_and_first_insertion() {
        for (families, contents, expected) in [(3, 17, 51), (1000, 2000, 100)] {
            let mut ordinals = ObjectOrdinals::new(families, contents, expected);
            let mut reference = HashMap::new();
            let mut created = 0;
            for round in 0..3 {
                for content in (0..17).rev() {
                    for family in [2, 0, 1, 0] {
                        let key = (family, content);
                        let next = reference.len() as u32;
                        let wanted = *reference.entry(key).or_insert(next);
                        let got = ordinals.get_or_insert_with(key, || {
                            created += 1;
                            next
                        });
                        assert_eq!(got, wanted, "round={round} key={key:?}");
                    }
                }
            }
            assert_eq!(created, reference.len());
            for (&key, &value) in &reference {
                assert_eq!(ordinals.get(key), Some(value));
            }
            assert_eq!(ordinals.get((3, 0)), None);
            assert_eq!(ordinals.get((0, contents as u32)), None);
            assert_eq!(ordinals.get((u32::MAX, u32::MAX)), None);
            ordinals.insert((1, 0), 1234);
            assert_eq!(ordinals.get((1, 0)), Some(1234));
        }
        // An overflowing or empty Cartesian space must not allocate a dense
        // table or turn unrelated pairs into the same identity.
        for (families, contents) in [(usize::MAX, 2), (0, 0)] {
            let mut values = ObjectOrdinals::new(families, contents, 0);
            assert_eq!(values.get_or_insert_with((0, 0), || 7), 7);
            assert_eq!(values.get_or_insert_with((1, 0), || 9), 9);
            assert_eq!(values.get_or_insert_with((0, 0), || 11), 7);
        }
    }

    // Substitute only the remote storage provider. Source bytes are copied by
    // the same scatter planner used for native reads, using a real CPU arena.
    #[derive(Default)]
    struct State {
        queries: usize,
        next: u64,
        live: HashSet<u64>,
        calls: usize,
        fail_call: Option<usize>,
        expire_call: Option<usize>,
    }
    #[derive(Clone)]
    struct Store {
        state: Arc<Mutex<State>>,
        values: BTreeMap<String, (String, Vec<u8>)>,
        arena: Arena,
    }
    struct Prepared {
        store: Store,
        id: u64,
        ready: Ready,
        expires: bool,
        release: bool,
    }
    struct Reading(Prepared);
    impl Drop for Prepared {
        fn drop(&mut self) {
            if self.release {
                self.store.state.lock().unwrap().live.remove(&self.id);
            }
        }
    }
    impl PreparedSource for Prepared {
        type Reading = Reading;
        fn begin_read(mut self) -> Result<Reading, Error> {
            if self.expires {
                return Err(Error("source TTL too short".into()));
            }
            self.release = false;
            Ok(Reading(self))
        }
    }
    impl ReadingSource for Reading {
        fn source(&self) -> &Ready {
            &self.0.ready
        }
        fn release_retired(self) -> Result<bool, Error> {
            Ok(self.0.store.state.lock().unwrap().live.remove(&self.0.id))
        }
    }
    impl Backend for Store {
        type Prepared = Prepared;
        fn query(&self, keys: &[String]) -> Result<Vec<Vec<Replica>>, Error> {
            self.state.lock().unwrap().queries += 1;
            Ok(keys
                .iter()
                .map(|key| {
                    self.values
                        .get(key)
                        .map(|(endpoint, bytes)| {
                            vec![Replica {
                                endpoint: endpoint.clone(),
                                bytes: bytes.len() as u64,
                                generation: [1, key.len() as u64],
                            }]
                        })
                        .unwrap_or_default()
                })
                .collect())
        }
        fn prepare(
            &self,
            endpoint: &str,
            keys: &[String],
            sizes: &[u64],
            generations: &[[u64; 2]],
        ) -> Result<Prepared, Error> {
            let mut state = self.state.lock().unwrap();
            state.calls += 1;
            if state.fail_call == Some(state.calls) {
                return Err(Error("source arena full".into()));
            }
            state.next += 1;
            let id = state.next;
            let expires = state.expire_call == Some(state.calls);
            state.live.insert(id);
            let mut addresses = Vec::new();
            assert_eq!(generations.len(), keys.len());
            for (i, (key, bytes)) in keys.iter().zip(sizes).enumerate() {
                assert_eq!(generations[i], [1, key.len() as u64]);
                let (owner, value) = &self.values[key];
                assert_eq!(owner, endpoint);
                assert_eq!(value.len() as u64, *bytes);
                let address = id * 1024 + i as u64 * 64;
                self.arena.write(address, value);
                addresses.push(address);
            }
            Ok(Prepared {
                store: self.clone(),
                id,
                expires,
                release: true,
                ready: Ready {
                    batch_id: id,
                    addresses,
                    session: endpoint.into(),
                    ttl_ms: 60_000,
                },
            })
        }
    }
    fn store() -> Store {
        Store {
            state: Arc::new(Mutex::new(State::default())),
            arena: Arena::new(100_000),
            values: BTreeMap::from([
                ("full".into(), ("owner-a".into(), vec![11; 16])),
                ("state".into(), ("owner-b".into(), vec![22; 16])),
            ]),
        }
    }
    const LIMITS: Limits = Limits {
        max_query_keys: 8,
        max_candidates: 4,
        max_prepare_bytes: 1024,
        max_source_batch_bytes: 64,
        max_source_batches: 4,
    };
    fn plan(members: usize) -> PrefixPlan {
        PrefixPlan {
            num_tokens: 128,
            members,
            objects: (0..members)
                .flat_map(|rank| {
                    [
                        Object {
                            key: "full".into(),
                            rank,
                            group_id: 0,
                            slot: 0,
                            bytes: 16,
                            fragments: Arc::from([]),
                        },
                        Object {
                            key: "state".into(),
                            rank,
                            group_id: 1,
                            slot: 0,
                            bytes: 16,
                            fragments: Arc::from([]),
                        },
                    ]
                })
                .collect(),
        }
    }
    fn prepared(store: &Store, budget: &SourceBudget, members: usize) -> PreparedPrefix<Prepared> {
        let hit = query(store, &[plan(members)], LIMITS).unwrap().unwrap();
        prepare(store, hit, LIMITS, budget).unwrap().unwrap()
    }

    #[test]
    fn automatic_prepare_batch_fits_one_large_object_and_honors_explicit_caps() {
        let objects = vec![
            (
                "state".into(),
                Replica {
                    endpoint: "source".into(),
                    bytes: 203 * 1024 * 1024,
                    generation: [1, 1],
                },
            ),
            (
                "kv".into(),
                Replica {
                    endpoint: "source".into(),
                    bytes: 1024 * 1024,
                    generation: [1, 1],
                },
            ),
        ];
        let automatic = Limits {
            max_source_batch_bytes: 0,
            max_source_batches: usize::MAX,
            ..LIMITS
        };
        let jobs = prepare_jobs(objects.clone(), automatic).unwrap();
        assert_eq!(jobs.len(), 2);
        assert_eq!(jobs[0].2, vec![203 * 1024 * 1024]);
        assert!(prepare_jobs(
            objects.clone(),
            Limits {
                max_source_batch_bytes: 128 * 1024 * 1024,
                ..automatic
            }
        )
        .is_err());
        assert_eq!(
            prepare_jobs(
                objects.clone(),
                Limits {
                    max_source_batch_bytes: 256 * 1024 * 1024,
                    ..automatic
                }
            )
            .unwrap()
            .len(),
            1
        );
        assert!(prepare_jobs(
            objects,
            Limits {
                max_source_batches: 1,
                ..automatic
            }
        )
        .is_err());
    }

    #[test]
    fn admitted_pages_keep_every_rank_and_drop_unneeded_sources() {
        let backend = store();
        let hit = query(&backend, &[plan(2)], LIMITS).unwrap().unwrap();
        let destination = ts_scheduler::PeerPageSlotView {
            group_id: 0,
            slot: 0,
        };
        let hit = hit.restrict_to(&[destination]).unwrap();
        assert_eq!(hit.bytes(), 16);
        assert_eq!(hit.plan.objects.len(), 2);
        assert!(hit.plan.objects.iter().all(|object| object.group_id == 0));
        let hit = query(&backend, &[plan(2)], LIMITS).unwrap().unwrap();
        assert!(hit
            .restrict_to(&[ts_scheduler::PeerPageSlotView {
                group_id: 9,
                slot: 0
            }])
            .is_err());
    }

    #[test]
    fn inventory_stops_after_checked_dependencies_rule_out_the_suffix() {
        let backend = store();
        let mut candidate = plan(1);
        candidate.objects[0].key = "missing-first-kv".into();
        for slot in 2..32 {
            candidate.objects.push(Object {
                key: format!("later-{slot}").into(),
                rank: 0,
                group_id: 0,
                slot,
                bytes: 16,
                fragments: Arc::from([]),
            });
        }
        let limits = Limits {
            max_query_keys: 2,
            ..LIMITS
        };
        let result = query_inventory(
            &backend,
            vec![candidate].into(),
            &[],
            limits,
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap();
        assert!(result.is_none());
        assert_eq!(backend.state.lock().unwrap().queries, 1);
    }

    fn history_page(key: &str, before_tokens: i32, rank: usize) -> HistoryPage {
        HistoryPage {
            before_tokens,
            group_id: 0,
            slot: before_tokens / 128,
            objects: vec![Arc::new(Object {
                key: key.into(),
                rank,
                group_id: 0,
                slot: before_tokens / 128,
                bytes: 16,
                fragments: Arc::from([]),
            })],
        }
    }
    #[test]
    fn history_gaps_preserve_unqueried_and_alternative_source_layouts() {
        let history = History {
            max_tokens: 1024,
            layouts: vec![
                vec![history_page("a", 128, 0)],
                vec![history_page("b", 512, 0)],
            ],
        };
        let mut known = QueryRows::new();
        assert_eq!(history.upper_bound(&known, &[]), 1024);
        known.insert("a".into(), Vec::new());
        assert_eq!(history.upper_bound(&known, &[]), 1024);
        known.insert("b".into(), Vec::new());
        assert_eq!(history.upper_bound(&known, &[]), 512);
        // A State miss is not a missing Full page.
        known.insert("state".into(), Vec::new());
        assert_eq!(history.upper_bound(&known, &[]), 512);
    }
    #[test]
    fn history_bounds_require_every_owner_and_validate_object_sizes() {
        let mut page = history_page("rank0", 256, 0);
        page.objects.extend(history_page("rank1", 256, 1).objects);
        let history = History {
            max_tokens: 1024,
            layouts: vec![vec![page]],
        };
        let replica = |bytes| Replica {
            endpoint: "provider".into(),
            bytes,
            generation: [1, 1],
        };
        let mut known = QueryRows::from([
            ("rank0".into(), vec![replica(16)]),
            ("rank1".into(), vec![replica(15)]),
        ]);
        assert_eq!(history.upper_bound(&known, &[]), 256);
        known.get_mut("rank1").unwrap()[0] = replica(16);
        assert_eq!(history.upper_bound(&known, &[]), 1024);
        known.get_mut("rank1").unwrap()[0].endpoint.clear();
        assert_eq!(history.upper_bound(&known, &[]), 256);
        assert_eq!(
            history.upper_bound(
                &known,
                &[ts_scheduler::PeerPageSlotView {
                    group_id: 0,
                    slot: 2
                }]
            ),
            1024
        );
    }

    #[test]
    fn inventory_batches_unique_physical_keys_without_losing_rank_coverage() {
        let backend = store();
        let limits = Limits {
            max_query_keys: 1,
            ..LIMITS
        };
        let hit = query_inventory(
            &backend,
            vec![plan(2)].into(),
            &[],
            limits,
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
        assert_eq!(backend.state.lock().unwrap().queries, 2);
    }

    #[test]
    fn inventory_skips_dependencies_of_a_prefix_already_ruled_out() {
        let backend = store();
        let mut long = plan(1);
        long.num_tokens = 102_400;
        long.objects[1].key = "missing-history-page".into();
        for slot in 2..1024 {
            long.objects.push(Object {
                key: format!("unreachable-state-{slot}").into(),
                rank: 0,
                group_id: 1,
                slot: 1,
                bytes: 16,
                fragments: Arc::from([]),
            });
        }
        let hit = query_inventory(
            &backend,
            vec![long, plan(1)].into(),
            &[],
            Limits {
                max_query_keys: 2,
                ..LIMITS
            },
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
        assert_eq!(backend.state.lock().unwrap().queries, 2);
    }

    #[test]
    fn inventory_batches_lower_state_checkpoints_when_snapshots_are_sparse() {
        let backend = store();
        let candidates: Vec<_> = (1..=4)
            .rev()
            .map(|page| {
                let mut candidate = plan(1);
                candidate.num_tokens = page * 128;
                candidate.objects[1].slot = 1;
                if page != 1 {
                    candidate.objects[1].key = format!("absent-state-{page}").into();
                }
                candidate
            })
            .collect();
        let hit = query_inventory(
            &backend,
            candidates.into(),
            &[],
            LIMITS,
            std::time::Instant::now() + Duration::from_secs(1),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
        assert_eq!(backend.state.lock().unwrap().queries, 2);
    }

    #[test]
    fn a_raw_full_hit_without_the_checkpoint_is_not_a_resumable_hit() {
        let mut backend = store();
        backend.values.remove("state");
        assert!(query(&backend, &[plan(2)], LIMITS).unwrap().is_none());
        assert_eq!(backend.state.lock().unwrap().calls, 0);
    }
    #[test]
    fn only_a_complete_shorter_candidate_can_replace_an_incomplete_longer_one() {
        let backend = store();
        let mut long = plan(1);
        long.num_tokens = 256;
        long.objects[1].key = "state-at-256".into();
        let hit = query(&backend, &[long, plan(1)], LIMITS).unwrap().unwrap();
        assert_eq!(hit.num_tokens(), 128);
        assert_eq!(hit.bytes(), 32);
    }
    #[test]
    fn query_checks_all_owners_and_exact_object_sizes() {
        let backend = store();
        let mut candidate = plan(2);
        candidate.objects[3].key = "state-owner-1-missing".into();
        assert!(query(&backend, &[candidate], LIMITS).unwrap().is_none());
        let mut candidate = plan(1);
        candidate.objects[0].bytes = 15;
        assert!(query(&backend, &[candidate], LIMITS).unwrap().is_none());
    }
    #[test]
    fn queued_sources_are_bounded_and_cancellation_releases_them() {
        let backend = store();
        let budget = SourceBudget::new(32).unwrap();
        let ready = prepared(&backend, &budget, 2);
        assert_eq!(budget.usage(), (32, 0), "shared objects charged once");
        let hit = query(&backend, &[plan(1)], LIMITS).unwrap().unwrap();
        assert!(prepare(&backend, hit, LIMITS, &budget).unwrap().is_none());
        assert_eq!(backend.state.lock().unwrap().live.len(), 2);
        drop(ready);
        assert_eq!(budget.usage(), (0, 0));
        assert!(backend.state.lock().unwrap().live.is_empty());
    }
    #[test]
    fn partial_prepare_or_ttl_failure_releases_all_unused_sources() {
        for expire in [false, true] {
            let backend = store();
            let budget = SourceBudget::new(64).unwrap();
            if expire {
                backend.state.lock().unwrap().expire_call = Some(2);
            } else {
                backend.state.lock().unwrap().fail_call = Some(2);
            }
            let hit = query(&backend, &[plan(1)], LIMITS).unwrap().unwrap();
            let ready = prepare(&backend, hit, LIMITS, &budget);
            if expire {
                assert!(ready.unwrap().unwrap().begin_read().is_err());
            } else {
                assert!(ready.is_err());
            }
            assert!(backend.state.lock().unwrap().live.is_empty());
            assert_eq!(budget.usage(), (0, 0));
        }
    }
    #[test]
    fn unretired_or_missing_owner_reports_never_release_or_recycle_the_sources() {
        for outcomes in [
            vec![ReadOutcome::Unretired],
            vec![],
            vec![ReadOutcome::Complete, ReadOutcome::Complete],
        ] {
            let backend = store();
            let budget = SourceBudget::new(64).unwrap();
            let read = prepared(&backend, &budget, 1).begin_read().unwrap();
            assert_eq!(read.finish(&outcomes), Completion::Unretired);
            assert_eq!(backend.state.lock().unwrap().live.len(), 2);
            assert_eq!(budget.usage(), (32, 32));
        }
    }
    #[test]
    fn source_expiry_or_owner_read_failure_prevents_publication() {
        for expire in [false, true] {
            let backend = store();
            let budget = SourceBudget::new(64).unwrap();
            let read = prepared(&backend, &budget, 2).begin_read().unwrap();
            if expire {
                backend.state.lock().unwrap().live.remove(&1);
            }
            let outcome = if expire {
                ReadOutcome::Complete
            } else {
                ReadOutcome::FailedRetired
            };
            assert_eq!(
                read.finish(&[ReadOutcome::Complete, outcome]),
                Completion::FailedRetired
            );
            assert!(backend.state.lock().unwrap().live.is_empty());
            assert_eq!(budget.usage(), (0, 0));
        }
    }
    #[test]
    fn prepared_objects_from_multiple_owners_land_directly_and_release_together() {
        let backend = store();
        let budget = SourceBudget::new(64).unwrap();
        let read = prepared(&backend, &budget, 2).begin_read().unwrap();
        for rank in 0..2 {
            let base = 50_000 + rank as u64 * 1024;
            let geometry = RankGeometry {
                session: "reader".into(),
                push: None,
                host: Some(HostPool {
                    address: 0,
                    groups: (0..2)
                        .map(|_| HostGroup {
                            parent_bytes: 16,
                            packing: 1,
                            block_bytes: 16,
                            field_offsets: vec![("state-or-kv".into(), 0)],
                        })
                        .collect(),
                }),
                device: (0..2)
                    .map(|group_id| DeviceField {
                        group_id,
                        field_id: "state-or-kv".into(),
                        address: base + group_id as u64 * 256,
                        page_stride: 32,
                        bytes: 16,
                    })
                    .collect(),
            };
            let destinations: Vec<_> = (0..2)
                .map(|group_id| PeerPageView {
                    group_id,
                    slot: 0,
                    tier: ts_scheduler::PeerTier::Device,
                    block_id: 1,
                })
                .collect();
            let sources = read.objects(rank).unwrap();
            for (session, spans) in read_spans(&sources, &geometry, &destinations).unwrap() {
                assert_eq!(
                    backend.arena.read_outcome(&session, &spans),
                    ReadOutcome::Complete
                );
            }
            for group in 0..2 {
                assert_eq!(
                    backend.arena.read_bytes(base + group * 256 + 32, 16),
                    vec![11 * (group as u8 + 1); 16]
                );
                assert_eq!(
                    backend.arena.read_bytes(base + group * 256 + 48, 16),
                    vec![0; 16],
                    "padding untouched"
                );
            }
        }
        assert_eq!(
            read.finish(&[ReadOutcome::Complete; 2]),
            Completion::Complete
        );
        assert!(backend.state.lock().unwrap().live.is_empty());
        assert_eq!(budget.usage(), (0, 0));
    }
    #[test]
    fn bounded_queries_and_prepares_reject_before_staging() {
        let backend = store();
        assert!(query(
            &backend,
            &[plan(1)],
            Limits {
                max_query_keys: 1,
                ..LIMITS
            }
        )
        .is_err());
        assert!(query(&backend, &[plan(1), plan(1)], LIMITS).is_err());
        assert!(query(
            &backend,
            &[plan(1)],
            Limits {
                max_prepare_bytes: 31,
                ..LIMITS
            }
        )
        .unwrap()
        .is_none());
        let hit = query(&backend, &[plan(1)], LIMITS).unwrap().unwrap();
        let budget = SourceBudget::new(64).unwrap();
        assert!(prepare(
            &backend,
            hit,
            Limits {
                max_source_batches: 1,
                ..LIMITS
            },
            &budget
        )
        .is_err());
        assert_eq!(backend.state.lock().unwrap().calls, 0);
        assert_eq!(budget.usage(), (0, 0));
    }
    #[test]
    fn equal_boundary_layouts_require_one_complete_variant() {
        let mut backend = store();
        let mut private = plan(1);
        for object in &mut private.objects {
            object.key = format!("private-{}", object.key).into();
        }
        let shared = plan(1);
        let hit = query(&backend, &[private.clone(), shared.clone()], LIMITS)
            .unwrap()
            .unwrap();
        assert_eq!(hit.num_tokens(), 128);
        backend.values.remove("state");
        backend
            .values
            .insert("private-state".into(), ("owner-b".into(), vec![22; 16]));
        // Full in Decode's layout plus State in Prefill's layout is not a checkpoint.
        assert!(query(&backend, &[private, shared], LIMITS)
            .unwrap()
            .is_none());
    }
    #[test]
    fn sliced_network_bytes_do_not_reduce_source_staging_budget() {
        let backend = store();
        let mut candidate = plan(2);
        for object in &mut candidate.objects {
            object.fragments = Arc::from([super::super::prepared::StoredFragment {
                field: "state".into(),
                source_offset: 0,
                target_offset: 0,
                source_stride: 8,
                target_stride: 2,
                bytes: 2,
                rows: 2,
            }]);
        }
        let hit = query(&backend, &[candidate], LIMITS).unwrap().unwrap();
        assert_eq!(hit.bytes(), 32);
        assert_eq!(hit.transfer_bytes().unwrap(), 16);
    }
}
