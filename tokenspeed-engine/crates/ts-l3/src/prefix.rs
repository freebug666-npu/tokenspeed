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

//! Request-local ordered history and sparse checkpoint dependencies.
use crate::StoreError;

#[derive(Debug, Clone, PartialEq, Eq)]
/// One Full KV dependency, ordered by its exclusive token end.
pub struct HistoryDependency {
    /// Largest reusable boundary if this object is absent.
    pub before_tokens: u32,
    /// Exclusive token end of this dependency.
    pub end_tokens: u32,
    /// Position in the immutable key inventory.
    pub key_index: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
/// Sparse State and window dependencies at one recovery boundary.
pub struct CheckpointDependency {
    /// Exact recovery boundary in tokens.
    pub tokens: u32,
    /// Object positions required in addition to continuous history.
    pub key_indices: Vec<usize>,
}
#[derive(Debug, Clone, PartialEq, Eq)]
/// One request-local dependency graph, with no persistent model metadata.
pub struct PrefixQuery {
    /// Full KV dependencies in ascending order.
    pub history: Vec<HistoryDependency>,
    /// Sparse checkpoints in descending order.
    pub checkpoints: Vec<CheckpointDependency>,
}
impl PrefixQuery {
    /// Reject malformed order or references before backend work starts.
    pub fn validate(&self, keys: usize) -> Result<(), StoreError> {
        let mut previous = 0;
        for item in &self.history {
            if item.before_tokens >= item.end_tokens
                || item.end_tokens < previous
                || item.key_index >= keys
            {
                return Err(StoreError("invalid ordered history dependency".into()));
            }
            previous = item.end_tokens;
        }
        let mut previous = u64::MAX;
        for point in &self.checkpoints {
            if point.tokens == 0
                || u64::from(point.tokens) >= previous
                || point.key_indices.iter().any(|&i| i >= keys)
            {
                return Err(StoreError("invalid checkpoint dependency".into()));
            }
            previous = u64::from(point.tokens);
        }
        Ok(())
    }
    /// Generic stores already expose independent object availability. Apply the
    /// same dependency semantics without requiring a new native SDK interface.
    pub fn select(&self, found: &[bool]) -> Result<Vec<bool>, StoreError> {
        self.validate(found.len())?;
        let mut out = vec![false; found.len()];
        let mut upper = u32::MAX;
        for item in &self.history {
            out[item.key_index] = found[item.key_index];
            if !found[item.key_index] {
                upper = item.before_tokens;
                break;
            }
        }
        for point in &self.checkpoints {
            if point.tokens > upper {
                continue;
            }
            for &key in &point.key_indices {
                out[key] = found[key];
                if !found[key] {
                    break;
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn query(grain: u32) -> PrefixQuery {
        PrefixQuery {
            history: (0..3)
                .map(|i| HistoryDependency {
                    before_tokens: i * grain,
                    end_tokens: (i + 1) * grain,
                    key_index: i as usize,
                })
                .collect(),
            checkpoints: vec![
                CheckpointDependency {
                    tokens: grain * 3,
                    key_indices: vec![3, 4],
                },
                CheckpointDependency {
                    tokens: grain * 2,
                    key_indices: vec![5, 6],
                },
                CheckpointDependency {
                    tokens: grain,
                    key_indices: vec![7, 8],
                },
            ],
        }
    }
    #[test]
    fn sparse_checkpoints_and_all_gap_positions_preserve_complete_candidates() {
        for grain in [64, 128, 256] {
            for gap in 0..=3 {
                let q = query(grain);
                let mut found = vec![true; 9];
                if gap < 3 {
                    found[gap] = false;
                }
                // A hole in the longest State does not invalidate a shorter State.
                found[3] = false;
                let selected = q.select(&found).unwrap();
                for point in &q.checkpoints {
                    let expected = point.tokens <= gap as u32 * grain
                        && point.key_indices.iter().all(|&i| found[i]);
                    assert_eq!(point.key_indices.iter().all(|&i| selected[i]), expected);
                }
            }
        }
    }
    #[test]
    fn earlier_owner_intersection_is_not_hidden_by_a_longer_local_hit() {
        let q = query(128);
        let a = vec![true; 9];
        let mut b = a.clone();
        b[3] = false;
        let left = q.select(&a).unwrap();
        let right = q.select(&b).unwrap();
        assert!(q.checkpoints[1]
            .key_indices
            .iter()
            .all(|&i| left[i] && right[i]));
    }
    #[test]
    fn malformed_dependencies_fail_before_traversal() {
        let mut q = query(128);
        q.history[1].key_index = 99;
        assert!(q.validate(9).is_err());
        let mut q = query(128);
        q.checkpoints.reverse();
        assert!(q.validate(9).is_err());
        let mut q = query(128);
        q.history[0].before_tokens = 128;
        assert!(q.validate(9).is_err());
    }
}
