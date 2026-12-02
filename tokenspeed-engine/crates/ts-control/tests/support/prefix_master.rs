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

//! In-memory transport for native planner tests; real lease/early-stop semantics
//! are covered by Mooncake Master tests and the native RPC component test.
use std::collections::{HashMap, HashSet};
use ts_mooncake::offload::{PrefixQuery, PrefixResult, Replica};

pub fn query<E: std::fmt::Display>(
    request: &PrefixQuery,
    mut network: impl FnMut(&[String]) -> Result<Vec<Vec<Replica>>, E>,
) -> Result<PrefixResult, String> {
    let mut known = HashMap::<usize, Vec<Replica>>::new();
    let mut returned = HashSet::<usize>::new();
    let mut full_tokens = Vec::new();
    let mut checkpoint_tokens = Vec::new();
    let mut fetch =
        |indices: &[u32], known: &mut HashMap<usize, Vec<Replica>>| -> Result<(), String> {
            let mut indices = indices
                .iter()
                .map(|&i| i as usize)
                .filter(|i| !known.contains_key(i))
                .collect::<Vec<_>>();
            indices.sort_unstable();
            indices.dedup();
            if indices.is_empty() {
                return Ok(());
            }
            let keys = indices
                .iter()
                .map(|&i| request.objects[i].key.to_string())
                .collect::<Vec<_>>();
            let rows = network(&keys).map_err(|e| e.to_string())?;
            if rows.len() != indices.len() {
                return Err("network result shape mismatch".into());
            }
            known.extend(indices.into_iter().zip(rows).map(|(index, rows)| {
                (
                    index,
                    rows.into_iter()
                        .filter(|r| r.bytes == request.objects[index].size)
                        .collect(),
                )
            }));
            Ok(())
        };
    for layout in &request.layouts {
        let mut upper = layout.max_tokens;
        let mut begin = 0;
        while begin < layout.full_kv.len() {
            let end = if begin == 0 { 1 } else { layout.full_kv.len() };
            let indices = layout.full_kv[begin..end]
                .iter()
                .flat_map(|p| p.objects.iter().copied())
                .collect::<Vec<_>>();
            fetch(&indices, &mut known)?;
            let mut gap = false;
            for page in &layout.full_kv[begin..end] {
                if page
                    .objects
                    .iter()
                    .any(|&i| known[&(i as usize)].is_empty())
                {
                    upper = page.position - layout.page_size;
                    gap = true;
                    break;
                }
                returned.extend(page.objects.iter().map(|&i| i as usize));
            }
            if gap {
                break;
            }
            begin = end;
        }
        full_tokens.push(upper);
        let points = layout
            .checkpoints
            .iter()
            .filter(|p| p.position <= upper)
            .collect::<Vec<_>>();
        let mut selected = 0;
        let mut begin = 0;
        while begin < points.len() {
            let end = if begin == 0 { 1 } else { points.len() };
            let indices = points[begin..end]
                .iter()
                .flat_map(|p| p.objects.iter().copied())
                .collect::<Vec<_>>();
            fetch(&indices, &mut known)?;
            for point in &points[begin..end] {
                returned.extend(
                    point
                        .objects
                        .iter()
                        .filter(|&&i| !known[&(i as usize)].is_empty())
                        .map(|&i| i as usize),
                );
                if point
                    .objects
                    .iter()
                    .all(|&i| !known[&(i as usize)].is_empty())
                {
                    selected = point.position;
                    break;
                }
            }
            if selected > 0 {
                break;
            }
            begin = end;
        }
        checkpoint_tokens.push(selected);
    }
    let queried_objects = known.len() as u64;
    let objects = returned
        .into_iter()
        .filter_map(|index| {
            known
                .remove(&index)
                .filter(|rows| !rows.is_empty())
                .map(|rows| (index, rows))
        })
        .collect::<Vec<_>>();
    Ok(PrefixResult {
        protected_objects: objects.len() as u64,
        objects,
        full_tokens,
        checkpoint_tokens,
        queried_objects,
    })
}
