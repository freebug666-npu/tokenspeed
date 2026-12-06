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

//! Per-call Host L3 timings, separate from cumulative executor counters.

use std::sync::Arc;

use crate::{Exporter, L3Labels, Metric, L3_LABELS};

/// Physical local stages. Labels never contain request IDs, keys or filenames.
#[derive(Debug)]
pub struct L3StageMetrics {
    labels: [String; 5],
    duration: Metric,
}

impl L3StageMetrics {
    /// Use the rank's normal Prometheus and optional relay outputs.
    pub fn new(exporter: &Arc<Exporter>, labels: &L3Labels) -> Self {
        Self {
            labels: [
                labels.model_name.clone(),
                labels.app_key.clone(),
                labels.dp_rank.to_string(),
                labels.tp_rank.to_string(),
                labels.engine_role.clone(),
            ],
            duration: Metric::histogram(
                exporter,
                "tokenspeed:l3_host_stage_seconds",
                "Per-call Host L3 durations; copy_device is a device-event span, \
                 copy_ack includes delayed CPU polling. Parallel stages are not additive.",
                &L3_LABELS
                    .into_iter()
                    .chain(["kind", "stage", "outcome"])
                    .collect::<Vec<_>>(),
                &[
                    0.00001, 0.00005, 0.0001, 0.0005, 0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25,
                    0.5, 1., 2.5, 5., 15., 60.,
                ],
            ),
        }
    }

    /// Observe after ordinary completion; recording never synchronizes a device.
    pub fn observe(&self, kind: &str, stage: &str, outcome: &str, seconds: f64) {
        if seconds.is_finite() && seconds >= 0.0 {
            let labels: Vec<&str> = self
                .labels
                .iter()
                .map(String::as_str)
                .chain([kind, stage, outcome])
                .collect();
            self.duration.observe(&labels, seconds);
        }
    }
}
