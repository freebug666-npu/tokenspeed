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

//! Isolated real 3FS writes and fresh-process ordered QUERY/complete GET.
use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    process::Command,
    time::{Duration, Instant},
};
use ts_l3::{
    hf3fs_usrbio::{UsrBioConfig, UsrBioStore},
    keys,
    layout::{GroupLayout, HostLayout},
    monotonic_clock,
    prefix::{CheckpointDependency, HistoryDependency, PrefixQuery},
    Executor, ExecutorConfig, HostBuffer, Namespace, Operation, Range, StorageKey, Store,
};

fn wait(executor: &Executor) -> ts_l3::StorageCompletion {
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        if let Some(done) = executor.poll().completions.into_iter().next() {
            return done;
        }
        assert!(
            Instant::now() < deadline,
            "native operation did not complete"
        );
        std::thread::sleep(Duration::from_millis(1));
    }
}
fn connect(directory: &std::path::Path) -> UsrBioStore {
    UsrBioStore::connect(
        directory,
        UsrBioConfig {
            library: PathBuf::from(std::env::var("TS_HF3FS_TEST_LIBRARY").unwrap()),
            entries: 16,
            buffer_bytes: 8 << 20,
            timeout_ms: 10000,
            segment_bytes: 64 << 20,
            read_rings: 2,
            metadata_server_url: Some(std::env::var("TS_HF3FS_TEST_METADATA_URL").unwrap()),
            metadata_timeout_ms: 5000,
            metadata_cluster_id: "".into(),
            metadata_discovery_library: None,
            group_kinds: vec!["full_history".into(), "state".into(), "state".into()],
            seal_idle_ms: 1000,
            fd_idle_ms: 1000,
        },
    )
    .expect("native store connection")
}
#[test]
#[ignore = "requires an isolated 3FS directory, new index Master and native USRBIO library"]
fn native_ordered_query_and_complete_get() {
    let root = PathBuf::from(std::env::var("TS_HF3FS_TEST_DIRECTORY").unwrap());
    let child = std::env::var("TS_ORDERED_READER_CASE").ok();
    let seed = std::env::var("TS_ORDERED_RUN_SEED").unwrap_or_else(|_| {
        std::fs::read_to_string("/proc/sys/kernel/random/uuid")
            .unwrap()
            .trim()
            .to_owned()
    });
    let cases = [
        (2051usize, 128usize, false),
        (16647, 256, false),
        (100099, 128, false),
        (500099, 128, false),
        (1000067, 128, false),
        (1000067, 128, true),
    ];
    for (case, &(prompt_tokens, grain, short_state)) in cases.iter().enumerate() {
        if child.as_ref().is_some_and(|i| i != &case.to_string()) {
            continue;
        }
        let pages = (prompt_tokens - 1) / grain;
        let boundary = if short_state {
            pages.min(8192 / grain)
        } else {
            pages
        };
        let namespace = Namespace {
            deployment_id: format!("isolated-native-{seed}-{case}"),
            has_draft: false,
        };
        let prefix = keys::key_prefix(&namespace.deployment_id, "v1", "");
        let make_key = |page: usize, group: u32| StorageKey {
            group,
            content_hash: format!(
                "{:x}",
                Sha256::digest(format!("{seed}:{case}:{page}").as_bytes())
            ),
            page_offset: 0,
        };
        let mut inventory: Vec<_> = (1..=pages).map(|p| make_key(p, 0)).collect();
        for p in (1..=pages).rev() {
            inventory.push(make_key(p, 1));
            inventory.push(make_key(p, 2));
        }
        let query = PrefixQuery {
            history: (0..pages)
                .map(|i| HistoryDependency {
                    before_tokens: (i * grain) as u32,
                    end_tokens: ((i + 1) * grain) as u32,
                    key_index: i,
                })
                .collect(),
            checkpoints: (1..=pages)
                .rev()
                .map(|p| CheckpointDependency {
                    tokens: (p * grain) as u32,
                    key_indices: vec![pages + (pages - p) * 2, pages + (pages - p) * 2 + 1],
                })
                .collect(),
        };
        let mut stored: Vec<_> = inventory[..pages].to_vec();
        stored.push(make_key(boundary, 1));
        stored.push(make_key(boundary, 2));
        let names: Vec<_> = stored
            .iter()
            .map(|key| keys::object_key(&prefix, &key.content_hash, key.group, key.page_offset, 0))
            .collect();
        let ranges: Vec<_> = (0..stored.len())
            .map(|i| Range {
                offset: i * 4096,
                size: 4096,
            })
            .collect();
        let bytes = stored.len() * 4096;
        let expected: Vec<_> = (0..bytes)
            .map(|i| ((i * 17 + (i / 4096) * 31) % 251) as u8)
            .collect();
        if child.is_none() {
            let store = connect(&root);
            let put = store
                .batch_put_from(
                    &names,
                    HostBuffer {
                        base: expected.as_ptr() as usize,
                        len: bytes,
                    },
                    &ranges,
                )
                .expect("real native PUT");
            assert!(put.retired && put.success.iter().all(|v| *v));
            store.close();
            drop(store);
            let status = Command::new(std::env::current_exe().unwrap())
                .args([
                    "--ignored",
                    "--exact",
                    "native_ordered_query_and_complete_get",
                    "--nocapture",
                ])
                .env("TS_ORDERED_READER_CASE", case.to_string())
                .env("TS_ORDERED_RUN_SEED", &seed)
                .status()
                .unwrap();
            assert!(status.success(), "fresh native reader failed for{case}");
            continue;
        }
        let mut restored = vec![0xCDu8; bytes];
        let config = ExecutorConfig {
            max_operations: 8,
            max_keys_per_operation: 2048,
            max_get_keys: stored.len(),
            query_workers: 2,
            read_workers: 2,
            write_workers: 1,
            failure_threshold: 2,
            recovery_interval: Duration::from_secs(30),
            clear_cache_drain_timeout: Duration::from_secs(2),
        };
        let layout = HostLayout {
            groups: vec![
                GroupLayout {
                    packing: 1,
                    block_bytes: 4096,
                    shard_count: 1
                };
                3
            ],
            lcm_block_bytes: 4096,
            num_lcm_blocks: stored.len(),
            owner_rank: 0,
            tp_rank: 0,
        };
        let mut executor = Executor::start(
            Box::new(connect(&root)),
            HostBuffer {
                base: restored.as_mut_ptr() as usize,
                len: bytes,
            },
            layout,
            namespace,
            "v1",
            config,
            monotonic_clock(),
        );
        let query_started = Instant::now();
        executor
            .submit(&[Operation::QueryPrefix {
                op_id: 1,
                keys: inventory.clone(),
                query: query.clone(),
            }])
            .unwrap();
        let found = wait(&executor);
        let query_ms = query_started.elapsed().as_secs_f64() * 1000.0;
        assert!(found.retired);
        let full_upper = found.success[..pages]
            .iter()
            .position(|v| !*v)
            .unwrap_or(pages)
            * grain;
        let selected = query
            .checkpoints
            .iter()
            .find(|p| {
                p.tokens as usize <= full_upper && p.key_indices.iter().all(|&i| found.success[i])
            })
            .expect("complete sparse State");
        assert_eq!(selected.tokens as usize, boundary * grain);
        let mut get_keys: Vec<_> = (1..=boundary).map(|p| make_key(p, 0)).collect();
        get_keys.push(make_key(boundary, 1));
        get_keys.push(make_key(boundary, 2));
        let mut blocks: Vec<_> = (1..=boundary).map(|i| i as i32).collect();
        blocks.push((pages + 1) as i32);
        blocks.push((pages + 2) as i32);
        let read_started = Instant::now();
        executor
            .submit(&[Operation::Get {
                op_id: 2,
                keys: get_keys,
                host_blocks: blocks,
            }])
            .unwrap();
        let read = wait(&executor);
        let read_ms = read_started.elapsed().as_secs_f64() * 1000.0;
        assert!(
            read.retired
                && read.success.iter().all(|v| *v)
                && !read.object_failures.contains(&true)
        );
        let mut expected_landing = vec![0xCDu8; bytes];
        expected_landing[..boundary * 4096].copy_from_slice(&expected[..boundary * 4096]);
        expected_landing[pages * 4096..].copy_from_slice(&expected[pages * 4096..]);
        assert_eq!(
            restored, expected_landing,
            "whole-pool payload and untouched ranges"
        );
        let query_counter = &executor
            .snapshot()
            .operations
            .into_iter()
            .find(|s| s.kind == "get")
            .unwrap();
        let query_stats = executor
            .snapshot()
            .operations
            .into_iter()
            .find(|s| s.kind == "query")
            .unwrap();
        let get_calls = query_counter
            .events
            .iter()
            .find(|(name, _)| name == "backend_calls")
            .unwrap()
            .1;
        assert_eq!(
            get_calls, 1.0,
            "one complete backend GET, not application batching"
        );
        println!(
            "QUERY_BREAKDOWN case={case} backend_ms={:.3} queue_ms={:.3} total_ms={query_ms:.3}",
            query_stats.backend_seconds * 1000.0,
            query_stats.queue_seconds * 1000.0
        );
        println!("NATIVE_ORDERED case={case} prompt_tokens={prompt_tokens} page_size={grain} restored_tokens={} inventory_keys={} get_keys={} bytes={} query_ms={query_ms:.3} read_ms={read_ms:.3} get_backend_calls={} verified_sha256={:x}",selected.tokens,inventory.len(),boundary+2,(boundary+2)*4096,query_counter.events.iter().find(|(name,_)|*name=="backend_calls").map(|(_,v)|*v).unwrap_or(-1.0),Sha256::digest(&restored));
        executor.close(Duration::from_secs(10)).unwrap();
    }
}
