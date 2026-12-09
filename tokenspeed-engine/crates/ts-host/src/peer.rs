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

//! Peer prefix sharing on the host (`docs/rfcs/0004-peer-prefix-sharing.md`):
//! the endpoint and reads of ts-control's `peer` module, started from the
//! bootstrap's `PeerSharingSettings` (`cache/peer.py`), and the outbox the
//! data plane reports each plan's landing fence through.

mod storage;

use std::{
    path::PathBuf,
    sync::{Arc, OnceLock},
    time::Duration,
};

use parking_lot::Mutex;
use pyo3::{exceptions::PyRuntimeError, prelude::*};
use ts_collective::{Group, Mesh};
use ts_control::{
    disk::DiskTier,
    peer::{
        geometry::{DeviceField, HostGroup, HostPool, RankGeometry},
        landing::Timeouts,
        push::{EngineWriter, PushEndpoint, PushSource},
        read::EngineReader,
        registered::{Member, Replica},
        Peer, PeerFence, PeerListener, PeerSettings, PeerTransfers,
    },
};
use ts_scheduler::Scheduler;

/// Where the data plane tells the host that a plan's landings may be read
/// (`DeviceHandle.execute`).
#[pyclass(frozen, name = "PeerOutbox")]
pub struct Outbox {
    fence: OnceLock<PeerFence>,
}

impl Outbox {
    /// An outbox whose peer starts later.
    pub fn new() -> Self {
        Self {
            fence: OnceLock::new(),
        }
    }
}

#[pymethods]
impl Outbox {
    /// The oldest plan with landings not yet reported ran its device
    /// prerequisites. The forward thread runs this, inside the plan's
    /// execution.
    fn reads_ready(&self) -> PyResult<()> {
        self.fence
            .get()
            .ok_or_else(|| PyRuntimeError::new_err("the host's peer has not started"))?
            .ready();
        Ok(())
    }
}

/// What the bootstrap resolved for this rank.
pub struct Settings {
    l3: Option<ts_l3::Settings>,
    storage: Option<storage::Settings>,
    peer: PeerSettings,
    node_leaders: Vec<(usize, u32)>,
    bind_host: String,
    port: u16,
    /// The host other replicas reach this rank's push endpoint at.
    push_host: String,
    library: PathBuf,
    local_ip: String,
    protocol: String,
    ib_device: String,
    regions: Vec<(usize, usize)>,
    device: Vec<DeviceField>,
    host: Option<HostPool>,
    contract: Vec<u8>,
    host_bounds: Vec<i64>,
    semantic_id: Vec<u8>,
    source_role: String,
}

fn micros(seconds: f64) -> i64 {
    (seconds.max(0.0) * 1e6) as i64
}

impl Settings {
    /// A Mooncake Store and peer must register the shared Host allocation with
    /// identical boundaries. 3FS registers its own I/O staging, so it preserves
    /// the platform planner's Peer registrations.
    pub fn use_storage_registrations(&mut self, l3: &ts_l3::Settings) -> Result<(), String> {
        self.l3 = Some(l3.clone());
        if matches!(l3.store, ts_l3::StoreSettings::Memory) {
            return Ok(());
        }
        if self
            .host
            .as_ref()
            .is_none_or(|host| host.address != l3.host.base as u64)
        {
            return Err("L3 and peer must share the same Host allocation".into());
        }
        if matches!(l3.store, ts_l3::StoreSettings::Hf3fs { .. }) {
            return Ok(());
        }
        let regions = l3.host_registrations().map_err(|e| e.to_string())?;
        self.regions = replace_host_regions(&self.regions, l3.host, &regions)?;
        Ok(())
    }

    /// The weight version the cache namespace starts at.
    pub fn weight_version(&self) -> &str {
        &self.peer.weight_version
    }

    /// The settings of `PeerSharingSettings`, or `None` for None.
    pub fn from_python(settings: &Bound<'_, PyAny>) -> PyResult<Option<Self>> {
        if settings.is_none() {
            return Ok(None);
        }
        let geometry = settings.getattr("geometry")?;
        let device = geometry
            .getattr("device")?
            .try_iter()?
            .map(|field| {
                let field = field?;
                Ok(DeviceField {
                    group_id: field.getattr("group")?.extract()?,
                    field_id: field.getattr("field_id")?.extract()?,
                    address: field.getattr("address")?.extract()?,
                    page_stride: field.getattr("page_stride")?.extract()?,
                    bytes: field.getattr("bytes")?.extract()?,
                })
            })
            .collect::<PyResult<Vec<_>>>()?;
        let host = geometry.getattr("host")?;
        let host = if host.is_none() {
            None
        } else {
            Some(HostPool {
                address: host.getattr("address")?.extract()?,
                groups: host
                    .getattr("groups")?
                    .try_iter()?
                    .map(|group| {
                        let group = group?;
                        Ok(HostGroup {
                            parent_bytes: group.getattr("parent_bytes")?.extract()?,
                            packing: group.getattr("packing")?.extract()?,
                            block_bytes: group.getattr("block_bytes")?.extract()?,
                            field_offsets: group.getattr("field_offsets")?.extract()?,
                        })
                    })
                    .collect::<PyResult<Vec<_>>>()?,
            })
        };
        Ok(Some(Self {
            l3: None,
            storage: storage::Settings::from_python(&settings.getattr("storage")?)?,
            peer: PeerSettings {
                name: settings.getattr("name")?.extract()?,
                incarnation: settings.getattr("incarnation")?.extract()?,
                deployment_id: settings.getattr("deployment_id")?.extract()?,
                weight_version: settings.getattr("weight_version")?.extract()?,
                timeouts: Timeouts {
                    answer_us: micros(settings.getattr("answer_timeout_s")?.extract()?),
                    quarantine_us: micros(settings.getattr("quarantine_s")?.extract()?),
                    push_us: micros(settings.getattr("push_timeout_s")?.extract()?),
                },
                record_lifetime: Duration::from_secs_f64(
                    settings
                        .getattr("record_lifetime_s")?
                        .extract::<f64>()?
                        .max(0.0),
                ),
            },
            node_leaders: settings.getattr("node_leaders")?.extract()?,
            bind_host: settings.getattr("bind_host")?.extract()?,
            port: settings.getattr("port")?.extract()?,
            push_host: settings.getattr("push_host")?.extract()?,
            library: PathBuf::from(settings.getattr("library")?.extract::<String>()?),
            local_ip: settings.getattr("local_ip")?.extract()?,
            protocol: settings.getattr("protocol")?.extract()?,
            ib_device: settings.getattr("ib_device")?.extract()?,
            regions: geometry.getattr("regions")?.extract()?,
            contract: geometry.getattr("transfer_contract")?.extract()?,
            host_bounds: geometry.getattr("host_virtual_bounds")?.extract()?,
            semantic_id: settings.getattr("semantic_id")?.extract()?,
            source_role: settings.getattr("source_role")?.extract()?,
            device,
            host,
        }))
    }
}

fn replace_host_regions(
    existing: &[(usize, usize)],
    host: ts_l3::HostBuffer,
    replacements: &[ts_l3::Range],
) -> Result<Vec<(usize, usize)>, String> {
    let end = host
        .base
        .checked_add(host.len)
        .ok_or("Host address overflow")?;
    let mut device = Vec::new();
    let mut old_host = Vec::new();
    for &(address, length) in existing {
        let limit = address.checked_add(length).ok_or("peer address overflow")?;
        if address < end && limit > host.base {
            if address < host.base || limit > end {
                return Err("peer registration partially overlaps the Host pool".into());
            }
            old_host.push((address - host.base, length));
        } else {
            device.push((address, length));
        }
    }
    old_host.sort_unstable();
    let covers_pool = |regions: &[(usize, usize)]| {
        let mut cursor = 0_usize;
        for &(offset, length) in regions {
            if offset != cursor || length == 0 {
                return false;
            }
            let Some(next) = cursor.checked_add(length) else {
                return false;
            };
            cursor = next;
        }
        cursor == host.len
    };
    let replacement_ranges = replacements
        .iter()
        .map(|r| (r.offset, r.size))
        .collect::<Vec<_>>();
    if !covers_pool(&old_host) || !covers_pool(&replacement_ranges) {
        return Err("peer and L3 registrations must cover the same complete Host pool".into());
    }
    device.extend(replacements.iter().map(|&r| (host.address(r), r.size)));
    Ok(device)
}

#[cfg(test)]
mod registration_tests {
    use super::*;
    use ts_l3::{ExecutorConfig, HostBuffer, Namespace, Range, StoreSettings};

    fn l3_settings() -> ts_l3::Settings {
        ts_l3::Settings {
            config: ExecutorConfig {
                max_operations: 8,
                max_keys_per_operation: 2048,
                max_get_keys: 8192,
                query_workers: 2,
                read_workers: 2,
                write_workers: 1,
                failure_threshold: 2,
                recovery_interval: Duration::from_secs(30),
                clear_cache_drain_timeout: Duration::from_secs(2),
            },
            namespace: Namespace {
                deployment_id: "registration-test".into(),
                has_draft: false,
            },
            weight_version: "v1".into(),
            host: HostBuffer {
                base: 4096,
                len: 48_000_000_000,
            },
            layout: ts_l3::layout::HostLayout {
                groups: vec![],
                lcm_block_bytes: 4096,
                num_lcm_blocks: 48_000_000_000 / 4096,
                owner_rank: 0,
                tp_rank: 0,
            },
            store: StoreSettings::Hf3fs {
                directory: "/3fs/registration-test".into(),
                config: ts_l3::hf3fs_usrbio::UsrBioConfig {
                    library: "/opt/libhf3fs_api_shared.so".into(),
                    entries: 16,
                    buffer_bytes: 64 << 20,
                    timeout_ms: 10000,
                    segment_bytes: 1 << 30,
                    read_rings: 2,
                    metadata_server_url: Some("http://127.0.0.1:29572".into()),
                    metadata_timeout_ms: 5000,
                    metadata_cluster_id: "hf3fs-test".into(),
                    metadata_discovery_library: None,
                    group_kinds: vec!["full_history".into()],
                    seal_idle_ms: 30000,
                    fd_idle_ms: 10000,
                },
            },
        }
    }

    fn peer_settings(host: HostBuffer) -> Settings {
        let mut regions = vec![(1usize << 50, 4096)];
        let stride = 2usize << 30;
        regions.extend(
            (0..host.len)
                .step_by(stride)
                .map(|offset| (host.base + offset, stride.min(host.len - offset))),
        );
        Settings {
            l3: None,
            storage: None,
            peer: PeerSettings {
                name: "127.0.0.1:29572".into(),
                incarnation: 1,
                deployment_id: "registration-test".into(),
                weight_version: "v1".into(),
                timeouts: Timeouts {
                    answer_us: 1000000,
                    quarantine_us: 1000000,
                    push_us: 1000000,
                },
                record_lifetime: Duration::from_secs(1),
            },
            node_leaders: vec![],
            bind_host: "127.0.0.1".into(),
            port: 0,
            push_host: "127.0.0.1".into(),
            library: "/opt/libtokenspeed_transfer_engine.so".into(),
            local_ip: "127.0.0.1".into(),
            protocol: "ascend_direct".into(),
            ib_device: String::new(),
            regions,
            device: vec![],
            host: Some(HostPool {
                address: host.base as u64,
                groups: vec![],
            }),
            contract: vec![],
            host_bounds: vec![],
            semantic_id: vec![],
            source_role: "prefill".into(),
        }
    }

    #[test]
    fn hf3fs_preserves_platform_registrations_for_a_48gb_host_pool() {
        let l3 = l3_settings();
        let mut peer = peer_settings(l3.host);
        let original = peer.regions.clone();
        peer.use_storage_registrations(&l3).unwrap();
        assert_eq!(peer.regions, original);
        assert_eq!(peer.l3, Some(l3));
        assert_eq!(
            peer.regions[1..]
                .iter()
                .map(|(_, size)| size)
                .sum::<usize>(),
            48_000_000_000
        );
    }

    #[test]
    fn hf3fs_still_refuses_a_different_peer_host_allocation() {
        let l3 = l3_settings();
        let mut peer = peer_settings(l3.host);
        peer.host.as_mut().unwrap().address += 4096;
        let original = peer.regions.clone();
        assert!(peer.use_storage_registrations(&l3).is_err());
        assert_eq!(peer.regions, original);
    }

    #[test]
    fn mooncake_still_coordinates_its_registration_boundaries_with_peer() {
        let mut l3 = l3_settings();
        let mut peer = peer_settings(l3.host);
        let device_region = peer.regions[0];
        l3.store = StoreSettings::Mooncake {
            library: "/opt/libmooncake_store.so".into(),
            registration_max_bytes: Some(4usize << 30),
            setup: ts_mooncake::store::StoreSetup {
                local_hostname: "127.0.0.1".into(),
                metadata_server: "P2PHANDSHAKE".into(),
                global_segment_size: 0,
                local_buffer_size: 0,
                protocol: "ascend_direct".into(),
                device_name: String::new(),
                master_server_address: "127.0.0.1:29572".into(),
                tenant_id: "default".into(),
            },
        };
        let expected: Vec<_> = l3
            .host_registrations()
            .unwrap()
            .into_iter()
            .map(|region| (l3.host.address(region), region.size))
            .collect();
        peer.use_storage_registrations(&l3).unwrap();
        assert_eq!(peer.regions[0], device_region);
        assert_eq!(peer.regions[1..], expected);
    }

    #[test]
    fn store_and_peer_share_exact_regions_without_changing_device_registration() {
        let host = HostBuffer {
            base: 4096,
            len: 512,
        };
        let old = [(16384, 1024), (4096, 256), (4352, 256)];
        let new = [
            Range {
                offset: 0,
                size: 128,
            },
            Range {
                offset: 128,
                size: 384,
            },
        ];
        assert_eq!(
            replace_host_regions(&old, host, &new).unwrap(),
            vec![(16384, 1024), (4096, 128), (4224, 384)]
        );
        assert!(replace_host_regions(&old, host, &new[..1]).is_err());
        assert!(replace_host_regions(&[(4095, 513)], host, &new).is_err());
        assert!(replace_host_regions(&[(4096, 256)], host, &new).is_err());
    }
}

/// Start this rank's peer sharing over `scheduler`: its transfer engine with
/// the cache registered, its push endpoint, serving `disk`'s pages when the
/// rank has a Disk tier, the replica's geometries gathered over `mesh` (every
/// member of `replica` calls this), and `outbox` connected to the reads.
pub fn start(
    settings: Settings,
    mesh: &mut Mesh,
    replica: &Group,
    scheduler: Arc<Mutex<Scheduler>>,
    outbox: &Outbox,
    disk: Option<&DiskTier>,
    l3_executor: Option<&ts_l3::Executor>,
) -> Result<Peer, String> {
    let library =
        ts_mooncake::Library::load(&settings.library).map_err(|error| error.to_string())?;
    if !library.reads() {
        return Err(format!(
            "{} has no READ entry points: peer prefix sharing needs a \
             tokenspeed-mooncake build with ts_mooncake_read",
            settings.library.display()
        ));
    }
    let engine = ts_mooncake::Engine::start(
        library,
        &settings.local_ip,
        &settings.protocol,
        &settings.ib_device,
    )
    .map_err(|error| error.to_string())?;
    for &(address, length) in &settings.regions {
        engine
            .register(address, length)
            .map_err(|error| error.to_string())?;
    }
    let engine = Arc::new(engine);
    // Every rank answers its own pushes here; one with a Disk tier also
    // pushes its Disk pages from the staging ring, registered for the writes.
    let push = PushEndpoint::bind(
        &settings.bind_host,
        0,
        &settings.push_host,
        settings.peer.incarnation,
    )
    .map_err(|error| error.to_string())?;
    let push_source = disk.and_then(DiskTier::push_source);
    if let Some((_, _, ref ring, _)) = push_source {
        engine
            .register(ring.address(), ring.size())
            .map_err(|error| error.to_string())?;
    }
    let local = RankGeometry {
        session: engine.session_id().to_owned(),
        device: settings.device,
        host: settings.host,
        push: Some(push.name().to_owned()),
    };
    // Agree capability and rank-independent contract before any conditional
    // collective. All ranks participate even when one lacks a pinned identity.
    let mut capability = Vec::new();
    if !settings.contract.is_empty()
        && settings.semantic_id.len() == 32
        && matches!(
            (settings.source_role.as_str(), replica.size()),
            ("prefill" | "null", 1..=256) | ("decode", 1..=256)
        )
    {
        capability.extend_from_slice(&settings.semantic_id);
        capability.extend_from_slice(&settings.contract);
    }
    let capabilities = mesh
        .all_gather(replica, &capability)
        .map_err(|e| e.to_string())?;
    let disk_bounds = match &push_source {
        Some((_, disk_layout, _, _)) => disk_layout
            .groups
            .iter()
            .map(|group| {
                let count = disk_layout
                    .num_lcm_blocks
                    .checked_mul(group.packing)?
                    .checked_mul(group.shard_count)?
                    .checked_add(1)?;
                i64::try_from(count).ok()
            })
            .collect::<Option<Vec<_>>>()
            .ok_or("Disk virtual block bound overflow")?,
        None => Vec::new(),
    };
    let registered =
        if !capability.is_empty() && capabilities.iter().all(|other| other == &capability) {
            let member = Member {
                geometry: local.clone(),
                bounds: settings.host_bounds,
                disk_bounds,
                regions: settings
                    .regions
                    .iter()
                    .map(|&(a, n)| (a as u64, n as u64))
                    .collect(),
            };
            let members = mesh
                .all_gather(replica, &member.encode(replica.index()))
                .map_err(|e| e.to_string())?;
            let digest = settings
                .semantic_id
                .as_slice()
                .try_into()
                .map_err(|_| "invalid peer semantic digest")?;
            Some(Arc::new(
                Replica::register(
                    digest,
                    &settings.contract,
                    &members,
                    settings.source_role != "decode",
                )
                .ok_or("invalid registered peer layout")?,
            ))
        } else {
            None
        };
    let layout = registered.clone().ok_or(
        "peer sharing requires a common identity and registered layout on every replica member",
    )?;
    let retirement_bound_ms =
        resolve_retirement_bound_ms(std::env::var("TOKENSPEED_PEER_READ_RETIREMENT_BOUND_MS"))?;
    let catalog = if replica.index() == 0 {
        match (registered.as_ref(), settings.l3.as_ref(), l3_executor) {
            (Some(layout), Some(l3), Some(executor)) => {
                let source = if settings.source_role == "decode" && layout.members.len() == 1 {
                    Some(
                        ts_control::peer::stored_layout::StoredLayout::from_decode(
                            layout,
                            &settings.contract,
                            &l3.namespace,
                            &l3.weight_version,
                        )
                        .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                };
                if source.is_some() || settings.storage.is_some() {
                    Some(
                        ts_control::peer::catalog::Catalog::start(
                            executor.metadata(),
                            layout.semantic,
                            l3.weight_version.clone(),
                            source,
                            layout.clone(),
                        )
                        .map_err(|e| e.to_string())?,
                    )
                } else {
                    None
                }
            }
            _ => None,
        }
    } else {
        None
    };
    if let Some((executor, disk_layout, ring, slot_bytes)) = push_source {
        push.serve_bounded(
            PushSource {
                executor,
                disk_layout,
                ring,
                slot_bytes,
                writer: Arc::new(EngineWriter(engine.clone())),
            },
            std::time::Duration::from_millis(retirement_bound_ms.into()),
        )
        .map_err(|error| error.to_string())?;
    }
    tracing::debug!(
        regions = ?settings
            .regions
            .iter()
            .map(|(address, length)| format!("{address:#x}+{length:#x}"))
            .collect::<Vec<_>>(),
        fields = ?local
            .device
            .iter()
            .map(|field| format!("{}@{:#x}/{:#x}", field.field_id, field.address, field.page_stride))
            .collect::<Vec<_>>(),
        "peer geometry"
    );
    // Replicas read only holders of the same namespace; a mismatch answers
    // as a miss, so the namespace is worth seeing in the log.
    tracing::info!(
        members = replica.size(),
        name = settings.peer.name,
        session = engine.session_id(),
        incarnation = settings.peer.incarnation,
        deployment_id = settings.peer.deployment_id,
        weight_version = settings.peer.weight_version,
        "peer prefix sharing up"
    );
    let mut listener = if replica.index() == 0 {
        Some(
            PeerListener::bind_node(
                mesh,
                super::PEER_NODE_GROUP,
                &settings.node_leaders,
                &settings.bind_host,
                settings.port,
            )
            .map_err(|error| error.to_string())?,
        )
    } else {
        None
    };
    // All members use the same landing deadline; only member zero owns I/O.
    let storage_prepare_timeout_us = settings
        .storage
        .as_ref()
        .map(storage::Settings::prepare_timeout_us)
        .transpose()?;
    let storage = if replica.index() == 0 {
        settings
            .storage
            .map(|storage| {
                storage.start(
                    &settings.peer,
                    layout.members.len(),
                    scheduler.clone(),
                    registered.clone(),
                    catalog.clone(),
                )
            })
            .transpose()?
    } else {
        None
    };
    if let (Some(listener), Some(layout)) = (listener.as_mut(), registered.as_ref()) {
        listener.set_registered_layout(layout.clone());
    }
    let mut peer = Peer::start(
        settings.peer,
        replica.index(),
        layout,
        listener,
        scheduler,
        PeerTransfers {
            reader: Arc::new(EngineReader(engine)),
            pusher: Arc::new(push),
        },
        retirement_bound_ms,
    )
    .map_err(|error| error.to_string())?;
    if storage_prepare_timeout_us.is_some() {
        peer.enable_storage_restore();
    }
    peer.set_storage_prepare_timeout_us(storage_prepare_timeout_us);
    if let Some(storage) = storage {
        peer.attach_storage_source(storage);
    }
    if let Some(catalog) = catalog {
        peer.attach_catalog(catalog);
    }
    let progress_mesh = if replica.size() > 1 {
        let listener =
            ts_collective::Listener::bind(&settings.bind_host).map_err(|e| e.to_string())?;
        let port = listener.port().map_err(|e| e.to_string())?;
        let address = format!("{}:{port}", settings.push_host);
        let addresses = mesh
            .all_gather(replica, address.as_bytes())
            .map_err(|e| e.to_string())?
            .into_iter()
            .map(String::from_utf8)
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| e.to_string())?;
        let rank = replica.index();
        let group =
            Group::new(0, (0..addresses.len()).collect(), rank).map_err(|e| e.to_string())?;
        let transport = Mesh::connect(rank, listener, &addresses, Duration::from_secs(60))
            .map_err(|e| e.to_string())?;
        Some((transport, group))
    } else {
        None
    };
    peer.start_versioned_progress(progress_mesh)
        .map_err(|e| e.to_string())?;
    // A second start would be a second peer; there is one per process.
    if outbox.fence.set(peer.fence()).is_err() {
        return Err("the host's peer started twice".to_owned());
    }
    Ok(peer)
}

fn resolve_retirement_bound_ms(env_var: Result<String, std::env::VarError>) -> Result<u32, String> {
    match env_var {
        Ok(s) => Ok(s
            .parse::<std::num::NonZeroU32>()
            .map_err(|_| "TOKENSPEED_PEER_READ_RETIREMENT_BOUND_MS must be a positive u32")?
            .get()),
        Err(std::env::VarError::NotPresent) => Ok(ts_control::peer::DEFAULT_RETIREMENT_BOUND_MS),
        Err(e) => Err(e.to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retirement_bound_is_shared_by_readers_and_holders() {
        assert_eq!(
            resolve_retirement_bound_ms(Err(std::env::VarError::NotPresent)),
            Ok(300_000)
        );
        assert_eq!(resolve_retirement_bound_ms(Ok("45000".into())), Ok(45_000));
        assert!(resolve_retirement_bound_ms(Ok("0".into())).is_err());
    }
}
