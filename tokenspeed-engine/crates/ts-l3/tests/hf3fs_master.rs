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

//! Actual USRBIO payload writes and a fresh-process metadata/query/read path.

use sha2::{Digest, Sha256};
use std::{
    path::PathBuf,
    process::Command,
    time::{SystemTime, UNIX_EPOCH},
};
use ts_l3::{
    hf3fs_usrbio::{UsrBioConfig, UsrBioStore},
    HostBuffer, Range, Store,
};

fn digest(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

#[test]
#[ignore = "requires a real 3FS mount, USRBIO library and dedicated v3 metadata service"]
fn native_master_roundtrip() {
    let directory =
        PathBuf::from(std::env::var("TS_HF3FS_TEST_DIRECTORY").expect("dedicated 3FS directory"));
    let library = PathBuf::from(std::env::var("TS_HF3FS_TEST_LIBRARY").expect("USRBIO library"));
    let metadata = std::env::var("TS_HF3FS_TEST_METADATA_URL").expect("v3 metadata service");
    let cold_read = std::env::var("TS_HF3FS_READ_PREFIX").ok();
    let prefix = cold_read
        .clone()
        .or_else(|| std::env::var("TS_HF3FS_WRITE_PREFIX").ok())
        .unwrap_or_else(|| {
            format!(
                "tsl3-{}",
                digest(
                    format!(
                        "native-master-{}-{}",
                        std::process::id(),
                        SystemTime::now()
                            .duration_since(UNIX_EPOCH)
                            .unwrap()
                            .as_nanos()
                    )
                    .as_bytes()
                )
            )
        });
    let seed = std::env::var("TS_HF3FS_TEST_KEY_SEED")
        .unwrap_or_else(|_| "same prefix across groups and ranks".into());
    let content_hash = digest(seed.as_bytes());
    let keys: Vec<_> = (0..4)
        .map(|i| format!("{prefix}_{content_hash}|g{}|o0|r{}|c0", i / 2, i % 2))
        .collect();
    let sizes = [64 * 1024, 256 * 1024, 2 * 1024 * 1024, 3 * 1024 * 1024];
    let expected: Vec<u8> = sizes
        .iter()
        .enumerate()
        .flat_map(|(i, size)| {
            (0..*size).map(move |position| ((position * 17 + i * 31) % 251) as u8)
        })
        .collect();
    let mut offset = 0;
    let ranges: Vec<_> = sizes
        .into_iter()
        .map(|size| {
            let range = Range { offset, size };
            offset += size;
            range
        })
        .collect();
    let store = UsrBioStore::connect(
        &directory,
        UsrBioConfig {
            library,
            entries: std::env::var("TS_HF3FS_TEST_ENTRIES")
                .map(|value| value.parse().expect("native entry count"))
                .unwrap_or(16),
            buffer_bytes: 8 * 1024 * 1024,
            timeout_ms: 10000,
            segment_bytes: std::env::var("TS_HF3FS_TEST_SEGMENT_BYTES")
                .map(|value| value.parse().expect("segment byte count"))
                .unwrap_or(64 * 1024 * 1024),
            read_rings: 2,
            metadata_server_url: Some(metadata),
            metadata_timeout_ms: 5000,
            metadata_cluster_id: "hf3fs-test".into(),
            metadata_discovery_library: None,
            group_kinds: vec!["full_history".into(), "state".into()],
            seal_idle_ms: 5000,
            fd_idle_ms: 1000,
        },
    )
    .expect("connect actual USRBIO and metadata service");
    if cold_read.is_none() {
        assert_eq!(store.batch_exists(&keys).unwrap(), vec![false; 4]);
        let result = store
            .batch_put_from(
                &keys,
                HostBuffer {
                    base: expected.as_ptr() as usize,
                    len: expected.len(),
                },
                &ranges,
            )
            .unwrap();
        assert!(result.retired && result.success.iter().all(|ok| *ok));
        if let Ok(milliseconds) = std::env::var("TS_HF3FS_WRITE_HOLD_MS") {
            std::thread::sleep(std::time::Duration::from_millis(
                milliseconds.parse().expect("writer hold duration"),
            ));
        }
        if std::env::var_os("TS_HF3FS_ABANDON_WRITER").is_some() {
            // Deliberately bypass Drop after proven I/O completion. The separate
            // native lifecycle driver verifies lease/manifest cleanup.
            println!("actual payload published; abandoning active writer without sealing");
            std::process::exit(0);
        }
        drop(store);
        let status = Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "native_master_roundtrip",
                "--nocapture",
            ])
            .env("TS_HF3FS_READ_PREFIX", &prefix)
            .status()
            .unwrap();
        assert!(
            status.success(),
            "fresh process must read the real 3FS objects"
        );
        println!(
            "actual USRBIO PUT and cross-process QUERY/GET passed: keys=4 bytes={}",
            expected.len()
        );
    } else {
        assert_eq!(store.batch_exists(&keys).unwrap(), vec![true; 4]);
        // An intervening duplicate write must preserve the original payload
        // and the query's pending read locations.
        let duplicate = store
            .batch_put_from(
                &keys,
                HostBuffer {
                    base: expected.as_ptr() as usize,
                    len: expected.len(),
                },
                &ranges,
            )
            .unwrap();
        assert!(duplicate.retired && duplicate.success == vec![true; 4]);
        let mut restored = vec![0u8; expected.len()];
        let result = store
            .batch_get_into(
                &keys,
                HostBuffer {
                    base: restored.as_mut_ptr() as usize,
                    len: restored.len(),
                },
                &ranges,
            )
            .unwrap();
        assert!(result.retired && result.success.iter().all(|ok| *ok));
        assert_eq!(
            restored, expected,
            "all payload bytes and object offsets must agree"
        );
        println!(
            "cold process restored {} bytes through real USRBIO",
            restored.len()
        );
        if let Ok(milliseconds) = std::env::var("TS_HF3FS_READ_LOOP_MS") {
            use std::time::{Duration, Instant};
            let duration = Duration::from_millis(milliseconds.parse().expect("read loop duration"));
            println!("read-loop-ready");
            let until = Instant::now() + duration;
            let (mut hits, mut misses) = (0, 0);
            while Instant::now() < until {
                let result = store
                    .batch_get_into(
                        &keys,
                        HostBuffer {
                            base: restored.as_mut_ptr() as usize,
                            len: restored.len(),
                        },
                        &ranges,
                    )
                    .expect("native read during retirement");
                assert!(result.retired);
                for (range, present) in ranges.iter().zip(result.success) {
                    if present {
                        hits += 1;
                        assert_eq!(
                            &restored[range.offset..range.offset + range.size],
                            &expected[range.offset..range.offset + range.size]
                        );
                    } else {
                        misses += 1;
                    }
                }
                std::thread::sleep(Duration::from_millis(5));
            }
            println!("{{\"read_loop\":true,\"hit_objects\":{hits},\"miss_objects\":{misses}}}");
        }
        if let Ok(milliseconds) = std::env::var("TS_HF3FS_READ_HOLD_MS") {
            std::thread::sleep(std::time::Duration::from_millis(
                milliseconds.parse().expect("read hold duration"),
            ));
        }
    }
}
