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

//! Two replicas sharing a prefix through their peer endpoints on this host:
//! real schedulers, real sockets, and memory both replicas address through
//! one arena (`docs/rfcs/0004-peer-prefix-sharing.md`).

use std::{
    ffi::CString,
    sync::{mpsc, Arc, Once},
    time::{Duration, Instant},
};

use parking_lot::Mutex;
use pyo3::{prelude::*, types::PyDict};
use ts_control::peer::read::PageReader;
use ts_control::peer::{
    geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
    landing::Timeouts,
    net::PeerNet,
    push::{PagePusher, PushItem},
    read::Arena,
    registered::{Member, Replica as RegisteredLayout},
    v1::Message,
    Peer, PeerListener, PeerSettings, PeerTransfers,
};
use ts_scheduler::{ForwardEvent, ForwardEventKind, PeerFetchView, RequestSpec, Scheduler};

const PAGE: i32 = 16;
const PAGE_BYTES: u64 = 64;
const PAGES: u64 = 64;
const HOLDER_BASE: u64 = 4096;
const READER_BASE: u64 = 100_000;
/// A Host-landing reader's Host pool: one page per block.
const READER_HOST_BASE: u64 = 150_000;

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

/// Where a replica lands peer prefixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Landing {
    Device,
    /// Into a Host pool of `PAGES` one-page blocks, before admission.
    Host,
}

/// A replica's scheduler in `role` (`Fused` or `P`), landing as `landing`.
fn scheduler(
    name: &str,
    incarnation: u64,
    role: &str,
    landing: Landing,
    timeout_us: i64,
    pages: u64,
    soft_pin_us: i64,
) -> Scheduler {
    interpreter();
    let host = match landing {
        Landing::Device => "cfg.disable_l2_cache = True".to_owned(),
        Landing::Host => format!(
            "cfg.disable_l2_cache = False\n\
             cfg.num_host_pages = {pages}\n\
             cfg.host_group_packing = [1]\n\
             cfg.host_write_policy = ts.SchedulerConfig.HostWritePolicy.WriteBack"
        ),
    };
    let tier = match landing {
        Landing::Device => {
            "landing_tier=ts.PeerLandingTier.Device, max_host_landing_blocks=0, host_ready_timeout_us=0, versioned_shards=True"
                .to_owned()
        }
        Landing::Host => format!(
            "landing_tier=ts.PeerLandingTier.Host, max_host_landing_blocks={}, \
             host_ready_timeout_us=1_000_000, versioned_shards=True",
            pages - 1
        ),
    };
    Python::attach(|py| {
        let code = format!(
            r#"
import tokenspeed_scheduler as ts
cfg = ts.SchedulerConfig()
cfg.role = ts.SchedulerConfig.Role.{role}
cfg.prefix_granularity = {PAGE}
cfg.max_scheduled_tokens = max(512, {pages} * {PAGE})
cfg.max_batch_size = 8
cfg.max_resident_requests = 8
cfg.num_device_pages = {pages}
cfg.num_snapshot_pages = 1
{host}
cfg.cache_groups = [ts.CacheGroupConfig(group_id="full_attention", block_granularity={PAGE},
                                        total_pages={pages}, attn_kind=ts.AttnKind.Full,
                                        transfer_policy=ts.CacheTransferPolicy.FullSuffix)]
cfg.peer_config = ts.PeerConfig(name="{name}", incarnation={incarnation}, max_leases=8,
                                soft_pin_us={soft_pin_us}, hard_pin_us=1_000_000,
                                lookup_timeout_us={timeout_us}, min_fetch_tokens={PAGE},
                                {tier})
result = ts.Scheduler(cfg)
"#
        );
        let globals = PyDict::new(py);
        py.run(&CString::new(code).unwrap(), Some(&globals), None)
            .unwrap();
        Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
    })
}

fn geometry(base: u64) -> RankGeometry {
    RankGeometry {
        session: "local".into(),
        device: vec![DeviceField {
            group_id: 0,
            field_id: "layer.0.kv".into(),
            address: base,
            page_stride: PAGE_BYTES,
            bytes: PAGE_BYTES,
        }],
        host: None,
        push: None,
    }
}

/// A Host-landing reader's geometry: its Device fields and a Host pool of
/// one-page blocks at `host_base`.
fn geometry_with_host(base: u64, host_base: u64) -> RankGeometry {
    RankGeometry {
        host: Some(HostPool {
            address: host_base,
            groups: vec![HostGroup {
                parent_bytes: PAGE_BYTES,
                packing: 1,
                block_bytes: PAGE_BYTES,
                field_offsets: vec![("layer.0.kv".into(), 0)],
            }],
        }),
        ..geometry(base)
    }
}

/// A replica whose holders never push: none of them has a Disk tier.
struct NoPushes;

impl PagePusher for NoPushes {
    fn push(
        &self,
        _: (u64, u64),
        _: &str,
        _: &str,
        _: Duration,
        _: Vec<PushItem>,
    ) -> Result<(), String> {
        Err("no holder pushes".into())
    }
}

struct FixtureSettings {
    pages: u64,
    soft_pin_us: i64,
    peer: PeerSettings,
}

fn settings(name: &str, weight_version: &str) -> FixtureSettings {
    use std::sync::atomic::{AtomicU64, Ordering};
    static NEXT_INCARNATION: AtomicU64 = AtomicU64::new(1);
    FixtureSettings {
        pages: PAGES,
        soft_pin_us: 1_000_000,
        peer: PeerSettings {
            name: name.to_owned(),
            incarnation: NEXT_INCARNATION.fetch_add(1, Ordering::Relaxed),
            deployment_id: "deployment".into(),
            weight_version: weight_version.to_owned(),
            timeouts: Timeouts {
                answer_us: 1_000_000,
                quarantine_us: 10_000,
                push_us: 1_000_000,
            },
            record_lifetime: Duration::from_secs(5),
        },
    }
}

/// One single-member replica.
struct Replica {
    name: String,
    scheduler: Arc<Mutex<Scheduler>>,
    peer: Peer,
    decisions: Vec<(String, &'static str)>,
    landed: Vec<(String, i32, i32)>,
}

impl Replica {
    fn start(weight_version: &str, base: u64, arena: &Arena) -> Self {
        Self::start_as(weight_version, base, arena, "Fused")
    }

    fn start_as(weight_version: &str, base: u64, arena: &Arena, role: &str) -> Self {
        let listener = PeerListener::bind("127.0.0.1", 0).unwrap();
        let name = format!("127.0.0.1:{}", listener.port());
        Self::with_listener(settings(&name, weight_version), listener, base, arena, role)
    }

    fn with_listener(
        settings: FixtureSettings,
        listener: PeerListener,
        base: u64,
        arena: &Arena,
        role: &str,
    ) -> Self {
        Self::with_landing(
            settings,
            listener,
            geometry(base),
            arena,
            role,
            Landing::Device,
        )
    }

    /// A Fused replica landing into Host, its pool at `host_base`.
    fn start_host_landing(weight_version: &str, base: u64, host_base: u64, arena: &Arena) -> Self {
        let listener = PeerListener::bind("127.0.0.1", 0).unwrap();
        let name = format!("127.0.0.1:{}", listener.port());
        Self::with_landing(
            settings(&name, weight_version),
            listener,
            geometry_with_host(base, host_base),
            arena,
            "Fused",
            Landing::Host,
        )
    }

    fn with_landing(
        settings: FixtureSettings,
        listener: PeerListener,
        geometry: RankGeometry,
        arena: &Arena,
        role: &str,
        landing: Landing,
    ) -> Self {
        Self::with_reader(
            settings,
            listener,
            geometry,
            Arc::new(arena.clone()),
            role,
            landing,
        )
    }

    fn with_reader(
        settings: FixtureSettings,
        listener: PeerListener,
        geometry: RankGeometry,
        reader: Arc<dyn PageReader>,
        role: &str,
        landing: Landing,
    ) -> Self {
        let scheduler = Arc::new(Mutex::new(scheduler(
            &settings.peer.name,
            settings.peer.incarnation,
            role,
            landing,
            settings.peer.timeouts.answer_us,
            settings.pages,
            settings.soft_pin_us,
        )));
        let name = settings.peer.name.clone();
        let contract = serde_json::json!({
            "plan": {"prefix_granularity": PAGE, "lcm_block_bytes": PAGE_BYTES, "num_lcm_blocks": settings.pages-1,
                "groups": [{"group_id":"full_attention","cache_blocks_per_lcm_block":1,"page_count":settings.pages}],
                "planes": [{"plane_id":"kv","bytes_per_lcm_block":PAGE_BYTES,"arena_offset_bytes":0}],
                "fields": [{"group_id":"full_attention","field_id":"layer.0.kv","plane_id":"kv",
                    "shape":[PAGE,4],"dtype":"uint8","field_offset_bytes":0,"page_stride_bytes":PAGE_BYTES}],
                "resident_block_bytes":null},
            "group_specs":[{"group_id":"full_attention","attn_kind":"full_history","rows_per_page":PAGE,
                "entry_stride_tokens":1,"sliding_window_tokens":null,"replayable":false,
                "transfer_policy":"full_suffix","shard_count":1}],
            "transfer_schema":{"fields":[]},"field_addresses":null
        });
        let base = geometry.device[0].address;
        let mut regions = vec![(base, settings.pages * PAGE_BYTES)];
        if let Some(host) = &geometry.host {
            regions.push((host.address, settings.pages * PAGE_BYTES));
        }
        let member = Member {
            geometry,
            bounds: vec![settings.pages as i64],
            disk_bounds: vec![],
            regions,
        };
        let layout = RegisteredLayout::register(
            [*settings.peer.weight_version.as_bytes().last().unwrap(); 32],
            contract.to_string().as_bytes(),
            &[member.encode(0)],
            true,
        )
        .unwrap();
        let peer = Peer::start(
            settings.peer,
            0,
            Arc::new(layout),
            Some(listener),
            scheduler.clone(),
            PeerTransfers {
                reader,
                pusher: Arc::new(NoPushes),
            },
            300_000,
        )
        .unwrap();
        Self {
            name,
            scheduler,
            peer,
            decisions: Vec::new(),
            landed: Vec::new(),
        }
    }

    fn enable_logical_metrics(&mut self) {
        let exporter = ts_metrics::Exporter::new(&Default::default()).unwrap();
        let metrics = ts_metrics::PeerMetrics::new(
            &exporter,
            &ts_metrics::EngineLabels {
                model_name: "test".into(),
                app_key: String::new(),
                dp_rank: 0,
            },
        );
        self.peer.set_metrics(Some(Arc::new(metrics)), None);
    }

    /// One round as the control loop runs it: the agreement at the head,
    /// then the plan, its landings and lookups dispatched, and its device
    /// work reported done at once (its reads start with the next
    /// agreement). Returns the plan's prefill rows, as (request, prefix
    /// extended), and its landings.
    fn round(&mut self) -> (Vec<(String, i32)>, Vec<PeerFetchView>) {
        let (rows, fetches, _) = self.round_with_device();
        (rows, fetches)
    }

    /// `round`, and whether its plan went to the data plane.
    fn round_with_device(&mut self) -> (Vec<(String, i32)>, Vec<PeerFetchView>, bool) {
        let report = self.peer.report();
        let round = self
            .peer
            .agree_with_scheduler(&[report], &mut self.scheduler.lock())
            .unwrap();
        self.decisions.extend(round.decisions);
        self.landed.extend(round.landed);
        let mut scheduler = self.scheduler.lock();
        scheduler.advance_peer(round.now_us, &round.events).unwrap();
        let plan = scheduler.next_execution_plan(true, false);
        let fetches = plan.peer_fetches();
        let lookups = scheduler.take_peer_lookups();
        drop(scheduler);
        self.peer
            .dispatch(fetches.clone(), lookups, round.now_us)
            .unwrap();
        // The data plane reports the fence of every plan it runs, as the
        // control loop hands it the plans that need the device.
        let needs_device = plan.needs_device();
        if needs_device && !fetches.is_empty() {
            self.peer.fence().ready();
        }
        let rows = plan
            .forward_batches()
            .into_iter()
            .flat_map(|batch| {
                let extends = batch.num_extends;
                batch
                    .request_ids
                    .into_iter()
                    .zip(batch.extend_prefix_lens)
                    .take(extends)
                    .collect::<Vec<_>>()
            })
            .collect();
        (rows, fetches, needs_device)
    }

    fn advance(&self, events: &[ForwardEvent]) {
        self.scheduler.lock().advance(events).unwrap();
    }
}

fn event(kind: ForwardEventKind, request_id: &str, tokens: Vec<i32>) -> ForwardEvent {
    ForwardEvent {
        kind,
        request_id: request_id.to_owned(),
        tokens,
        spec_candidate_ids: Vec::new(),
        reserve_num_tokens: 0,
        bootstrap_token: -1,
    }
}

fn spec(request_id: &str, tokens: Vec<i32>, holder: &str) -> RequestSpec {
    RequestSpec {
        admission_id: 0,
        request_id: request_id.to_owned(),
        session_id: String::new(),
        cache_group_id: String::new(),
        shared_prefix_tokens: Vec::new(),
        peer_holder: holder.to_owned(),
        tokens,
        max_new_tokens: 4,
        max_cached_prefix_tokens: i32::MAX,
    }
}

/// The holder computes `tokens` and finishes, publishing them; each of its
/// pages holds its block id as a byte pattern.
fn holder_computes(holder: &mut Replica, tokens: &[i32], arena: &Arena) {
    for block in 1..PAGES {
        arena.write(
            HOLDER_BASE + block * PAGE_BYTES,
            &[block as u8; PAGE_BYTES as usize],
        );
    }
    holder
        .scheduler
        .lock()
        .submit_requests(&[spec("h", tokens.to_vec(), "")])
        .unwrap();
    let (rows, _) = holder.round();
    assert_eq!(rows, vec![("h".to_owned(), 0)]);
    holder.advance(&[
        event(ForwardEventKind::ExtendResult, "h", vec![7]),
        event(ForwardEventKind::Finish, "h", Vec::new()),
    ]);
    holder.round();
}

/// Runs both replicas' rounds until the reader prefills `request`; returns
/// the prefix it extends and the landings the reader's plans carried.
fn rounds_until_prefill(
    reader: &mut Replica,
    holder: Option<&mut Replica>,
    request: &str,
) -> (i32, Vec<PeerFetchView>) {
    let mut holder = holder;
    let mut landings = Vec::new();
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(10) {
        if let Some(holder) = holder.as_deref_mut() {
            holder.round();
        }
        let (rows, fetches) = reader.round();
        landings.extend(fetches);
        if let Some((_, prefix)) = rows.into_iter().find(|(rid, _)| rid == request) {
            return (prefix, landings);
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    panic!("the reader never prefilled {request}");
}

#[test]
fn a_reader_lands_the_holders_prefix_byte_for_byte_and_computes_the_rest() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v1", HOLDER_BASE, &arena);
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    reader.enable_logical_metrics();
    let tokens: Vec<i32> = (1..=6 * PAGE).collect();
    holder_computes(&mut holder, &tokens, &arena);

    let mut longer = tokens.clone();
    longer.extend(1000..1000 + PAGE);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", longer, &holder.name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, Some(&mut holder), "r");

    assert_eq!(landings.len(), 1, "one landing");
    let landing = &landings[0];
    assert_eq!(landing.begin_tokens, 0);
    assert_eq!(
        prefix, landing.end_tokens,
        "it computes on from the landed boundary"
    );
    assert!(landing.end_tokens >= 5 * PAGE);
    // Every destination holds one of the holder's pages, byte for byte.
    for destination in &landing.destinations {
        let page = arena.read_bytes(
            READER_BASE + destination.block_id as u64 * PAGE_BYTES,
            PAGE_BYTES as usize,
        );
        assert!(
            page[0] != 0 && page.iter().all(|&byte| byte == page[0]),
            "slot {}",
            destination.slot
        );
    }
    // The holder applied the release at its next head.
    holder.round();
    let stats = holder.scheduler.lock().peer_stats();
    assert_eq!((stats.leases, stats.pinned_blocks), (0, 0));
    assert_eq!(
        reader.scheduler.lock().peer_stats().landed_tokens,
        landing.end_tokens as u64
    );
    assert_eq!(reader.landed, vec![("r".into(), 0, prefix)]);
    assert!(reader.decisions.contains(&("r".into(), "admission")));
}

#[test]
fn a_reader_landing_into_host_admits_the_prefix_as_a_host_hit() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v1", HOLDER_BASE, &arena);
    let mut reader = Replica::start_host_landing("v1", READER_BASE, READER_HOST_BASE, &arena);
    let tokens: Vec<i32> = (1..=6 * PAGE).collect();
    holder_computes(&mut holder, &tokens, &arena);

    let mut longer = tokens.clone();
    longer.extend(1000..1000 + PAGE);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", longer, &holder.name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, Some(&mut holder), "r");

    // Host destinations are reserved before admission, outside the Device plan.
    assert!(landings.is_empty());
    assert!(prefix >= 5 * PAGE);
    assert_eq!(reader.landed, vec![("r".into(), 0, prefix)]);
    let copied = (0..PAGES)
        .map(|i| arena.read_bytes(READER_HOST_BASE + i * PAGE_BYTES, PAGE_BYTES as usize))
        .filter(|p| p[0] != 0 && p.iter().all(|b| *b == p[0]))
        .count();
    assert_eq!(copied, (prefix / PAGE) as usize);
}

/// A prefill replica reads a prefix too, and its landing's plan goes to the
/// data plane although it prepays no decode room and so zeroes, copies and
/// computes nothing else: the reads start from the fence the data plane
/// reports for that plan.
#[test]
fn a_prefill_replica_lands_a_prefix_from_a_plan_with_no_other_device_work() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v1", HOLDER_BASE, &arena);
    let mut reader = Replica::start_as("v1", READER_BASE, &arena, "P");
    let tokens: Vec<i32> = (1..=6 * PAGE).collect();
    holder_computes(&mut holder, &tokens, &arena);

    let mut longer = tokens.clone();
    longer.extend(1000..1000 + PAGE);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", longer, &holder.name)])
        .unwrap();
    reader.advance(&[event(ForwardEventKind::PdBootstrapped, "r", Vec::new())]);
    let start = Instant::now();
    let mut landing_plans = Vec::new();
    while start.elapsed() < Duration::from_secs(10) {
        holder.round();
        let (rows, fetches, needs_device) = reader.round_with_device();
        if !fetches.is_empty() {
            landing_plans.push(needs_device);
        }
        if let Some((_, prefix)) = rows.into_iter().find(|(rid, _)| rid == "r") {
            assert_eq!(
                landing_plans,
                [true],
                "one landing, from a plan the data plane runs"
            );
            assert!(
                prefix >= 5 * PAGE,
                "it computes on from the landed boundary"
            );
            return;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    panic!("the prefill replica never prefilled r; landing plans {landing_plans:?}");
}

#[test]
fn a_reader_cannot_pin_device_pages_during_replay_retirement() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v1", HOLDER_BASE, &arena);
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    let tokens: Vec<i32> = (1..=6 * PAGE).collect();
    holder_computes(&mut holder, &tokens, &arena);

    let mut longer = tokens;
    longer.extend(1000..1000 + PAGE);
    holder.peer.block_device_pins(true);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("blocked", longer.clone(), &holder.name)])
        .unwrap();
    let (prefix, fetches) = rounds_until_prefill(&mut reader, Some(&mut holder), "blocked");
    // A reader reserves the landing before it asks the holder to pin.
    assert_eq!(fetches.len(), 1);
    assert_eq!(prefix, 0);
    assert_eq!(reader.scheduler.lock().peer_stats().landed_tokens, 0);
    for destination in &fetches[0].destinations {
        let page = arena.read_bytes(
            READER_BASE + destination.block_id as u64 * PAGE_BYTES,
            PAGE_BYTES as usize,
        );
        assert!(page.iter().all(|&byte| byte == 0));
    }

    reader.advance(&[
        event(ForwardEventKind::ExtendResult, "blocked", vec![7]),
        event(ForwardEventKind::Abort, "blocked", Vec::new()),
    ]);
    holder.peer.block_device_pins(false);
    // Local prefill populated the first reader. A cold reader exercises another remote PIN.
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("ready", longer, &holder.name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, Some(&mut holder), "ready");
    assert_eq!(landings.len(), 1);
    assert!(prefix >= 5 * PAGE);
    assert_eq!(prefix, landings[0].end_tokens);
}

#[test]
fn a_holder_that_never_answers_leaves_the_reader_to_compute() {
    let arena = Arena::new(200_000);
    // Hold a real endpoint without a servicer, so no other test can answer it.
    let silent = PeerListener::bind("127.0.0.1", 0).unwrap();
    let silent_name = format!("127.0.0.1:{}", silent.port());
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    reader.enable_logical_metrics();
    let tokens: Vec<i32> = (1..=4 * PAGE).collect();
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", tokens, &silent_name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, None, "r");
    assert_eq!((prefix, landings.len()), (0, 0));
    assert!(reader.decisions.contains(&("r".into(), "lookup_timeout")));
}

#[test]
fn a_lost_layout_query_does_not_disable_later_landings() {
    let arena = Arena::new(200_000);
    let (incoming, received) = mpsc::channel();
    let proxy = PeerNet::start("127.0.0.1", 0, incoming).unwrap();
    let holder_name = format!("127.0.0.1:{}", proxy.port());
    let listener = PeerListener::bind("127.0.0.1", 0).unwrap();
    let holder_endpoint = format!("127.0.0.1:{}", listener.port());
    let mut holder = Replica::with_listener(
        settings(&holder_name, "v1"),
        listener,
        HOLDER_BASE,
        &arena,
        "Fused",
    );
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    let prefixes: Vec<Vec<i32>> = [1, 1001]
        .into_iter()
        .map(|first| (first..first + 6 * PAGE).collect())
        .collect();
    for tokens in &prefixes {
        holder_computes(&mut holder, tokens, &arena);
    }
    let mut dropped_layout = false;
    for (index, tokens) in prefixes.into_iter().enumerate() {
        let request = format!("r{index}");
        let mut longer = tokens;
        longer.extend(2001..2001 + PAGE);
        reader
            .scheduler
            .lock()
            .submit_requests(&[spec(&request, longer, &holder_name)])
            .unwrap();
        let start = Instant::now();
        let (prefix, landings) = loop {
            assert!(start.elapsed() < Duration::from_secs(10));
            for frames in received.try_iter() {
                let message = Message::decode(frames.last().unwrap(), false).unwrap();
                // Drop one real message, then restore the network path.
                if matches!(message, Message::LayoutReq(..)) && !dropped_layout {
                    dropped_layout = true;
                } else {
                    proxy.versioned(&holder_endpoint, &message).unwrap();
                }
            }
            holder.round();
            let (rows, _) = reader.round();
            if let Some((_, prefix)) = rows.into_iter().find(|(id, _)| id == &request) {
                break (prefix, reader.scheduler.lock().peer_stats().landed_tokens);
            }
            std::thread::sleep(Duration::from_millis(2));
        };
        if index == 0 {
            assert!(dropped_layout);
            assert_eq!((prefix, landings), (0, 0));
        } else {
            assert!(prefix >= 5 * PAGE, "the recovered holder must be reusable");
            assert_eq!(landings, prefix as u64);
        }
        reader.advance(&[
            event(ForwardEventKind::ExtendResult, &request, vec![7]),
            event(ForwardEventKind::Finish, &request, Vec::new()),
        ]);
        reader.round();
    }
}

#[test]
fn an_empty_holder_returns_a_lookup_miss() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v1", HOLDER_BASE, &arena);
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    reader.enable_logical_metrics();
    let tokens = (1..=4 * PAGE).collect();
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", tokens, &holder.name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, Some(&mut holder), "r");
    assert_eq!((prefix, landings.len()), (0, 0));
    assert_eq!(reader.decisions, vec![("r".into(), "lookup_miss")]);
}

#[test]
fn a_holder_of_another_namespace_is_never_read() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v2", HOLDER_BASE, &arena);
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    reader.enable_logical_metrics();
    let tokens: Vec<i32> = (1..=6 * PAGE).collect();
    holder_computes(&mut holder, &tokens, &arena);
    let mut longer = tokens.clone();
    longer.extend(1000..1000 + PAGE);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", longer, &holder.name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, Some(&mut holder), "r");
    assert_eq!((prefix, landings.len()), (0, 0));
    assert!(reader.decisions.contains(&("r".into(), "incompatible")));
}

#[test]
fn a_holder_that_moved_to_new_weights_is_no_longer_read() {
    let arena = Arena::new(200_000);
    let mut holder = Replica::start("v1", HOLDER_BASE, &arena);
    let mut reader = Replica::start("v1", READER_BASE, &arena);
    let tokens: Vec<i32> = (1..=6 * PAGE).collect();
    holder_computes(&mut holder, &tokens, &arena);
    holder.peer.invalidate();

    let mut longer = tokens.clone();
    longer.extend(1000..1000 + PAGE);
    reader
        .scheduler
        .lock()
        .submit_requests(&[spec("r", longer, &holder.name)])
        .unwrap();
    let (prefix, landings) = rounds_until_prefill(&mut reader, Some(&mut holder), "r");
    assert_eq!((prefix, landings.len()), (0, 0));
}

#[test]
fn registered_discovery_routes_to_each_dp_replica_through_the_node_port() {
    use ts_collective::{Listener, Mesh};
    let listeners = [(); 2].map(|_| Listener::bind("127.0.0.1").unwrap());
    let addresses = listeners
        .each_ref()
        .map(|l| format!("127.0.0.1:{}", l.port().unwrap()));
    let mut bound = std::thread::scope(|scope| {
        let threads = listeners
            .into_iter()
            .enumerate()
            .map(|(rank, listener)| {
                let addresses = &addresses;
                scope.spawn(move || {
                    let mut mesh =
                        Mesh::connect(rank, listener, addresses, Duration::from_secs(5)).unwrap();
                    PeerListener::bind_node(&mut mesh, 7, &[(0, 0), (1, 1)], "127.0.0.1", 0)
                        .unwrap()
                })
            })
            .collect::<Vec<_>>();
        threads
            .into_iter()
            .map(|t| t.join().unwrap())
            .collect::<Vec<_>>()
    });
    let port = bound[0].port();
    let public = format!("127.0.0.1:{port}");
    let arena = Arena::new(200_000);
    let sibling = Replica::with_listener(
        settings(&format!("{public}/1"), "v1"),
        bound.pop().unwrap(),
        READER_BASE,
        &arena,
        "Fused",
    );
    let leader = Replica::with_listener(
        settings(&public, "v1"),
        bound.pop().unwrap(),
        HOLDER_BASE,
        &arena,
        "Fused",
    );
    let _busy = leader.scheduler.lock();
    let (tx, replies) = mpsc::channel();
    let client = ts_pd::Sockets::start_at("127.0.0.1", 0, tx).unwrap();
    let address = format!("127.0.0.1:{}", client.port());
    for (rank, expected) in [(0u32, leader.name), (1, sibling.name)] {
        let frame = Message::LayoutReq(17, address.clone()).encode();
        let mut obsolete = frame.clone();
        obsolete[1] -= 1;
        for payload in [obsolete, frame] {
            client
                .send(
                    "127.0.0.1",
                    port,
                    vec![
                        bytes::Bytes::copy_from_slice(&rank.to_be_bytes()),
                        bytes::Bytes::from_static(b"q"),
                        payload.into(),
                    ],
                )
                .unwrap();
        }
        let reply = replies.recv_timeout(Duration::from_secs(5)).unwrap();
        let Some(Message::LayoutReply(17, generation, ..)) = Message::decode(&reply[1], true)
        else {
            panic!("expected a registered layout")
        };
        assert_eq!(generation.name, expected);
    }
    assert!(matches!(
        replies.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
}

#[path = "support/prefix_master.rs"]
mod prefix_master;
#[test]
fn state_shards_reuse_page_hashes_across_granularities() {
    use std::collections::HashSet;
    use ts_control::peer::storage::{Limits, LookupContext};
    use ts_l3::layout::{GroupLayout, HostLayout};

    interpreter();
    for grain in [64, 128, 256] {
        for width in [1, 8] {
            let scheduler = Python::attach(|py| {
                let code = format!(
                    r#"
import tokenspeed_scheduler as ts
cfg = ts.SchedulerConfig()
cfg.prefix_granularity = {grain}
cfg.max_scheduled_tokens = {scheduled}
cfg.max_batch_size = 8
cfg.max_resident_requests = 8
cfg.num_device_pages = 64
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.state_checkpoint_in_forward = True
cfg.cache_groups = [ts.CacheGroupConfig("full", {grain}, 64, ts.AttnKind.Full),
                    ts.CacheGroupConfig("state", 0, 64, ts.AttnKind.State, checkpoint_granularity={grain})]
result = ts.Scheduler(cfg)
"#,
                    scheduled = 32 * grain,
                );
                let globals = PyDict::new(py);
                py.run(&CString::new(code).unwrap(), Some(&globals), None)
                    .unwrap();
                Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
            });
            let prompt = ts_control::peer::wire::Prompt {
                tokens: (0..17 * grain + 13).collect(),
                prefix_hashes: (1..=17).map(|i| format!("{i:064x}")).collect(),
                max_tokens: 17 * grain + 13,
            };
            let context = LookupContext {
                scheduler: Arc::new(Mutex::new(scheduler)),
                layouts: (0..width)
                    .map(|rank| HostLayout {
                        groups: vec![
                            GroupLayout {
                                packing: 1,
                                block_bytes: 16,
                                shard_count: width,
                            },
                            GroupLayout {
                                packing: 1,
                                block_bytes: 32,
                                shard_count: 1,
                            },
                        ],
                        lcm_block_bytes: 48,
                        num_lcm_blocks: 64,
                        owner_rank: rank,
                        tp_rank: rank,
                    })
                    .collect(),
                registered: None,
                catalog: None,
                grain,
                max_restore: prompt.max_tokens,
                limits: Limits {
                    max_query_keys: 8192,
                    max_candidates: 1,
                    max_prepare_bytes: u64::MAX,
                    max_source_batch_bytes: 1024,
                    max_source_batches: usize::MAX,
                },
            };
            let plan = context.inventory(&prompt, "v1", "shared", &[]).unwrap();
            assert_eq!(plan.max_tokens, 17 * grain);
            let expected: HashSet<_> = prompt
                .prefix_hashes
                .iter()
                .flat_map(|hash| {
                    std::iter::once(format!("shared_{hash}|g0|o0|r0|c0")).chain(
                        (0..width).map(move |rank| format!("shared_{hash}|g1|o0|r{rank}|c0")),
                    )
                })
                .collect();
            let actual: HashSet<_> = plan
                .objects
                .iter()
                .map(|object| object.key.to_string())
                .collect();
            assert_eq!(actual, expected);
            assert_eq!(plan.objects.len(), 17 * (width + 1));
            for hash in &prompt.prefix_hashes {
                let shards: Vec<_> = plan
                    .objects
                    .iter()
                    .filter(|object| {
                        object.group_id == 1 && object.key.components().unwrap().1 == hash
                    })
                    .collect();
                assert_eq!(shards.len(), width);
                assert!(shards.iter().all(|object| object.bytes == 32));
            }
            let reused = [ts_scheduler::PeerPageSlotView {
                group_id: 0,
                slot: 0,
            }];
            let plan = context.inventory(&prompt, "v1", "shared", &reused).unwrap();
            assert_eq!(plan.objects.len(), expected.len() - 1);
            assert!(plan
                .objects
                .iter()
                .all(|object| object.group_id != 0 || object.slot != 0));
        }
    }
}

#[test]
fn sparse_state_checkpoints_use_native_group_kinds() {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use ts_control::peer::storage::{self, Backend, Error, Limits, LookupContext};
    use ts_l3::layout::{GroupLayout, HostLayout};
    use ts_mooncake::offload;

    interpreter();
    for num_state_groups in [1usize, 7] {
        let scheduler = Python::attach(|py| {
            let code = r#"
import tokenspeed_scheduler as ts
cfg = ts.SchedulerConfig()
cfg.prefix_granularity = 128
cfg.max_scheduled_tokens = 102400
cfg.max_batch_size = 8
cfg.max_resident_requests = 8
cfg.num_device_pages = 1024
cfg.num_snapshot_pages = 1
cfg.disable_l2_cache = True
cfg.state_checkpoint_in_forward = True
cfg.cache_groups = [ts.CacheGroupConfig("full", 128, 1024, ts.AttnKind.Full)] + [ts.CacheGroupConfig("state" + str(i), 0, 1024, ts.AttnKind.State, checkpoint_granularity=128) for i in range(STATE_GROUPS)] + [ts.CacheGroupConfig("swa", 128, 1024, ts.AttnKind.SlidingWindow, sliding_window_tokens=1024)]
result = ts.Scheduler(cfg)
"#;
            let globals = PyDict::new(py);
            py.run(
                &CString::new(code.replace("STATE_GROUPS", &num_state_groups.to_string())).unwrap(),
                Some(&globals),
                None,
            )
            .unwrap();
            Scheduler::from_python(&globals.get_item("result").unwrap().unwrap()).unwrap()
        });
        assert_eq!(
            scheduler.state_cache_groups(),
            (1..=num_state_groups as u32).collect::<Vec<_>>()
        );
        assert_eq!(scheduler.full_history_cache_groups(), [0]);
        let prompt = ts_control::peer::wire::Prompt {
            tokens: (0..102_400).collect(),
            prefix_hashes: (0..800).map(|i| format!("{i:016x}").repeat(4)).collect(),
            max_tokens: 102_400,
        };
        let limits = Limits {
            max_query_keys: 1024,
            max_candidates: 1,
            max_prepare_bytes: 1 << 20,
            max_source_batch_bytes: 1 << 20,
            max_source_batches: 1,
        };
        let context = LookupContext {
            scheduler: Arc::new(Mutex::new(scheduler)),
            layouts: (0..8)
                .map(|rank| HostLayout {
                    groups: std::iter::once(GroupLayout {
                        packing: 1,
                        block_bytes: 16,
                        shard_count: 8,
                    })
                    .chain((0..num_state_groups).map(|_| GroupLayout {
                        packing: 1,
                        block_bytes: 16,
                        shard_count: 1,
                    }))
                    .chain(std::iter::once(GroupLayout {
                        packing: 1,
                        block_bytes: 16,
                        shard_count: 1,
                    }))
                    .collect(),
                    lcm_block_bytes: 16 * (num_state_groups + 2),
                    num_lcm_blocks: 1024,
                    owner_rank: rank,
                    tp_rank: rank,
                })
                .collect(),
            registered: None,
            catalog: None,
            grain: 128,
            max_restore: 102_400,
            limits,
        };
        let plan = context.inventory(&prompt, "v1", "test", &[]).unwrap();
        assert!(plan
            .objects
            .iter()
            .filter(|o| (1..=num_state_groups as u32).contains(&o.group_id))
            .all(|o| o.slot == 1));
        struct QueryOnly {
            keys: HashSet<String>,
            calls: AtomicUsize,
            queried_keys: AtomicUsize,
        }
        impl Backend for QueryOnly {
            fn query_prefix(
                &self,
                request: &ts_mooncake::offload::PrefixQuery,
                _deadline: std::time::Instant,
            ) -> Result<ts_mooncake::offload::PrefixResult, Error> {
                prefix_master::query(request, |keys| self.query(keys)).map_err(Error)
            }

            type Prepared = offload::PreparedLease;
            fn query(&self, keys: &[String]) -> Result<Vec<Vec<offload::Replica>>, Error> {
                self.calls.fetch_add(1, Ordering::Relaxed);
                self.queried_keys.fetch_add(keys.len(), Ordering::Relaxed);
                Ok(keys
                    .iter()
                    .map(|key| {
                        if self.keys.contains(key) {
                            vec![offload::Replica {
                                endpoint: "provider".into(),
                                bytes: 16,
                                generation: [1, 1],
                            }]
                        } else {
                            Vec::new()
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
                Err(Error("query-only test backend".into()))
            }
        }
        // Full history exists through 100K, but only the 8K State checkpoint exists.
        let backend = QueryOnly {
            keys: plan
                .objects
                .iter()
                .filter(|o| {
                    !(1..=num_state_groups as u32).contains(&o.group_id)
                        || o.key.contains(&prompt.prefix_hashes[63])
                })
                .map(|o| o.key.to_string())
                .collect(),
            calls: AtomicUsize::new(0),
            queried_keys: AtomicUsize::new(0),
        };
        let hit = storage::query_inventory(
            &backend,
            plan,
            &[],
            limits,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 8192);
        assert_eq!(hit.bytes(), (128 + 8 * num_state_groups) as u64 * 16);
        assert!(
            backend.calls.load(Ordering::Relaxed) <= 4,
            "sparse checkpoints must be batched"
        );

        // A cold full hit should not query speculative lower State checkpoints.
        let complete_plan = context.inventory(&prompt, "v1", "test", &[]).unwrap();
        let mut complete = QueryOnly {
            keys: backend.keys,
            calls: AtomicUsize::new(0),
            queried_keys: AtomicUsize::new(0),
        };
        complete.keys.extend(
            complete_plan
                .objects
                .iter()
                .filter(|o| {
                    (1..=num_state_groups as u32).contains(&o.group_id)
                        && o.key.contains(&prompt.prefix_hashes[799])
                })
                .map(|o| o.key.to_string()),
        );
        let hit = storage::query_inventory(
            &complete,
            complete_plan,
            &[],
            limits,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 102_400);
        assert_eq!(hit.bytes(), (864 + 8 * num_state_groups) as u64 * 16);
        assert_eq!(
            complete.queried_keys.load(Ordering::Relaxed),
            864 + 8 * num_state_groups
        );

        // A representative hit never substitutes for another owner's missing State.
        let partial_plan = context.inventory(&prompt, "v1", "test", &[]).unwrap();
        let missing = partial_plan
            .objects
            .iter()
            .find(|o| {
                (1..=num_state_groups as u32).contains(&o.group_id)
                    && o.rank == 7
                    && o.key.contains(&prompt.prefix_hashes[799])
            })
            .unwrap()
            .key
            .clone();
        let mut partial = QueryOnly {
            keys: complete.keys,
            calls: AtomicUsize::new(0),
            queried_keys: AtomicUsize::new(0),
        };
        assert!(partial.keys.remove(missing.as_str()));
        let hit = storage::query_inventory(
            &partial,
            partial_plan,
            &[],
            limits,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 8192);
        assert_eq!(hit.bytes(), (128 + 8 * num_state_groups) as u64 * 16);

        // Local KV pages cover their actual slots, never every page offset zero.
        let hot_plan = context.inventory(&prompt, "v1", "test", &[]).unwrap();
        let hot = QueryOnly {
            keys: hot_plan
                .objects
                .iter()
                .filter(|o| o.group_id != 0)
                .map(|o| o.key.to_string())
                .collect(),
            calls: AtomicUsize::new(0),
            queried_keys: AtomicUsize::new(0),
        };
        let reused: Vec<_> = (0..64)
            .map(|slot| ts_scheduler::PeerPageSlotView { group_id: 0, slot })
            .collect();
        let hit = storage::query_inventory(
            &hot,
            hot_plan,
            &reused,
            limits,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 8192);
        assert_eq!(hit.bytes(), (64 + 8 * num_state_groups) as u64 * 16);

        // A dense group must not cause repeated probes of the wrong State group.
        if num_state_groups > 1 {
            let dense_plan = context.inventory(&prompt, "v1", "test", &[]).unwrap();
            let dense = QueryOnly {
                keys: dense_plan
                    .objects
                    .iter()
                    .filter(|o| {
                        o.group_id == 0
                            || o.group_id > num_state_groups as u32
                            || o.group_id == 1
                            || o.key.contains(&prompt.prefix_hashes[63])
                    })
                    .map(|o| o.key.to_string())
                    .collect(),
                calls: AtomicUsize::new(0),
                queried_keys: AtomicUsize::new(0),
            };
            let hit = storage::query_inventory(
                &dense,
                dense_plan,
                &[],
                limits,
                Instant::now() + Duration::from_secs(10),
            )
            .unwrap()
            .unwrap();
            assert_eq!(hit.num_tokens(), 8192);
            assert!(dense.calls.load(Ordering::Relaxed) <= 4);
        }

        // Follow the missing physical owner, even if all other owners are dense.
        let owner_plan = context.inventory(&prompt, "v1", "test", &[]).unwrap();
        let owner = QueryOnly {
            keys: owner_plan
                .objects
                .iter()
                .filter(|o| {
                    o.group_id != num_state_groups as u32
                        || o.rank != 7
                        || o.key.contains(&prompt.prefix_hashes[63])
                })
                .map(|o| o.key.to_string())
                .collect(),
            calls: AtomicUsize::new(0),
            queried_keys: AtomicUsize::new(0),
        };
        let hit = storage::query_inventory(
            &owner,
            owner_plan,
            &[],
            limits,
            Instant::now() + Duration::from_secs(10),
        )
        .unwrap()
        .unwrap();
        assert_eq!(hit.num_tokens(), 8192);
        assert!(owner.calls.load(Ordering::Relaxed) <= 4);

        // Resource admission bounds expansion, with no fixed token cap. Peer
        // pages reduce source bytes and can extend the feasible boundary.
        let byte_budget = (128 + 8 * num_state_groups) as u64 * 16;
        let mut bounded = LookupContext {
            limits: Limits {
                max_prepare_bytes: byte_budget,
                ..limits
            },
            ..context
        };
        for (reused, expected) in [(&[][..], 8192), (reused.as_slice(), 16384)] {
            let plan = bounded.inventory(&prompt, "v1", "test", reused).unwrap();
            assert_eq!(plan.max_tokens, expected);
            let backend = QueryOnly {
                keys: plan.objects.iter().map(|o| o.key.to_string()).collect(),
                calls: AtomicUsize::new(0),
                queried_keys: AtomicUsize::new(0),
            };
            let hit = storage::query_inventory(
                &backend,
                plan,
                reused,
                bounded.limits,
                Instant::now() + Duration::from_secs(10),
            )
            .unwrap()
            .unwrap();
            assert_eq!(hit.num_tokens(), expected);
            assert_eq!(hit.bytes(), byte_budget);
        }
        let long = ts_control::peer::wire::Prompt {
            tokens: (0..1_024_000).collect(),
            prefix_hashes: (0..8000).map(|i| format!("{i:016x}").repeat(4)).collect(),
            max_tokens: 1_024_000,
        };
        bounded.max_restore = long.max_tokens;
        let plan = bounded.inventory(&long, "v1", "test", &[]).unwrap();
        assert_eq!(plan.max_tokens, 8192);
        assert!(plan.objects.len() <= (num_state_groups + 2) * 64 * 8);
    }
}

#[test]
fn prepared_storage_objects_land_through_ordinary_admission_without_host_destinations() {
    use ts_control::peer::{
        geometry::{HostGroup, HostPool},
        prepared::{read_spans, PreparedObject},
        read::PageReader,
        servicer::empty_event,
    };
    use ts_scheduler::{PeerEventKind, PeerEventView};

    let mut scheduler = scheduler(
        "reader",
        1,
        "Fused",
        Landing::Device,
        1_000_000,
        PAGES,
        1_000_000,
    );
    let tokens: Vec<i32> = (1..=6 * PAGE + 1).collect();
    let before = scheduler.admission_snapshot(PAGE);
    let dependency = scheduler.storage_prefix_plan(&tokens, 4 * PAGE, 4).unwrap();
    assert_eq!(dependency.max_tokens, 4 * PAGE);
    let arena = Arena::new(200_000);
    let objects: Vec<_> = dependency
        .objects
        .iter()
        .map(|object| {
            let address = 1024 + object.slot as u64 * PAGE_BYTES;
            arena.write(address, &vec![object.slot as u8 + 1; PAGE_BYTES as usize]);
            PreparedObject {
                group_id: object.key.group_id,
                slot: object.slot,
                session: "prepared-storage".into(),
                address,
                bytes: PAGE_BYTES,
                fragments: Vec::new(),
            }
        })
        .collect();
    assert_eq!(
        scheduler.admission_snapshot(PAGE).available_blocks,
        before.available_blocks
    );
    scheduler
        .submit_requests(&[spec("restore", tokens, "storage-owner")])
        .unwrap();
    scheduler.advance_peer(0, &[]).unwrap();
    let looking = scheduler.next_execution_plan(true, false);
    assert!(looking
        .forward_batches()
        .iter()
        .all(|batch| batch.request_ids.is_empty()));
    assert!(looking.peer_fetches().is_empty());
    assert_eq!(
        scheduler.admission_snapshot(PAGE).available_blocks,
        before.available_blocks
    );
    let lookup = scheduler.take_peer_lookups().pop().unwrap();
    scheduler
        .advance_peer(
            1,
            &[PeerEventView {
                kind: PeerEventKind::LookupAnswered,
                lease: lookup.lease,
                num_tokens: dependency.max_tokens,
                ..empty_event()
            }],
        )
        .unwrap();
    let admitted = scheduler.next_execution_plan(true, false);
    assert!(admitted
        .forward_batches()
        .iter()
        .all(|batch| batch.request_ids.is_empty()));
    let fetches = admitted.peer_fetches();
    assert_eq!(fetches.len(), 1);
    let fetch = &fetches[0];
    assert_eq!(fetch.end_tokens, dependency.max_tokens);
    assert!(fetch
        .destinations
        .iter()
        .all(|page| page.tier == ts_scheduler::PeerTier::Device));
    assert_eq!(
        scheduler.admission_snapshot(PAGE).host_free_blocks,
        before.host_free_blocks
    );
    let mut layout = geometry(READER_BASE);
    // The schema describes existing packed objects, not an allocated L2 pool.
    layout.host = Some(HostPool {
        address: 0,
        groups: vec![HostGroup {
            parent_bytes: PAGE_BYTES,
            packing: 1,
            block_bytes: PAGE_BYTES,
            field_offsets: vec![("layer.0.kv".into(), 0)],
        }],
    });
    let reads = read_spans(&objects, &layout, &fetch.destinations).unwrap();
    for (session, spans) in reads {
        arena.read(&session, &spans).unwrap();
    }
    for page in &fetch.destinations {
        assert_eq!(
            arena.read_bytes(
                READER_BASE + page.block_id as u64 * PAGE_BYTES,
                PAGE_BYTES as usize
            ),
            vec![page.slot as u8 + 1; PAGE_BYTES as usize]
        );
    }
    // Stand in for the I/O owner's successful retirement/release agreement.
    // The native lease test verifies that agreement against a real provider.
    scheduler
        .advance_peer(
            2,
            &[PeerEventView {
                kind: PeerEventKind::FetchDone,
                lease: fetch.lease.clone(),
                request_id: "restore".into(),
                num_tokens: dependency.max_tokens,
                ..empty_event()
            }],
        )
        .unwrap();
    let compute = scheduler.next_execution_plan(true, false).forward_batches();
    assert_eq!(compute.len(), 1);
    assert_eq!(compute[0].extend_prefix_lens, [dependency.max_tokens]);
}

mod storage_restore {
    use super::*;
    use std::collections::HashMap;
    use ts_control::peer::{storage::*, storage_servicer, wire::Stamp};
    use ts_l3::layout::{GroupLayout, HostLayout};
    use ts_mooncake::offload::{Ready, Replica as SsdReplica};

    #[derive(Clone)]
    struct Provider {
        objects: HashMap<String, (u64, u64)>,
        live: Arc<Mutex<usize>>,
        queries: Arc<Mutex<usize>>,
        prepared_keys: Arc<Mutex<Vec<String>>>,
    }
    struct Source {
        ready: Ready,
        live: Arc<Mutex<usize>>,
        release: bool,
    }
    impl Drop for Source {
        fn drop(&mut self) {
            if self.release {
                *self.live.lock() -= 1;
            }
        }
    }
    impl PreparedSource for Source {
        type Reading = Source;
        fn begin_read(mut self) -> Result<Self, Error> {
            self.release = false;
            Ok(self)
        }
    }
    impl ReadingSource for Source {
        fn source(&self) -> &Ready {
            &self.ready
        }
        fn release_retired(mut self) -> Result<bool, Error> {
            self.release = true;
            Ok(true)
        }
    }
    impl Backend for Provider {
        fn query_prefix(
            &self,
            request: &ts_mooncake::offload::PrefixQuery,
            _deadline: std::time::Instant,
        ) -> Result<ts_mooncake::offload::PrefixResult, Error> {
            prefix_master::query(request, |keys| self.query(keys)).map_err(Error)
        }
        type Prepared = Source;
        fn query(&self, keys: &[String]) -> Result<Vec<Vec<SsdReplica>>, Error> {
            *self.queries.lock() += 1;
            Ok(keys
                .iter()
                .map(|k| {
                    self.objects
                        .get(k)
                        .map(|(_, bytes)| {
                            vec![SsdReplica {
                                endpoint: "storage-provider".into(),
                                bytes: *bytes,
                                generation: [0, 0],
                            }]
                        })
                        .unwrap_or_default()
                })
                .collect())
        }
        fn prepare(
            &self,
            _: &str,
            keys: &[String],
            _: &[u64],
            generations: &[[u64; 2]],
        ) -> Result<Source, Error> {
            assert_eq!(generations, vec![[0, 0]; keys.len()]);
            self.prepared_keys.lock().extend_from_slice(keys);
            *self.live.lock() += 1;
            Ok(Source {
                ready: Ready {
                    batch_id: 1,
                    addresses: keys.iter().map(|k| self.objects[k].0).collect(),
                    session: "storage-provider".into(),
                    ttl_ms: 60_000,
                },
                live: self.live.clone(),
                release: true,
            })
        }
    }

    mod versioned {
        include!("peer/versioned_storage.rs");
    }
}
