//! Frame and GPU pass times over a run of frames.

use std::collections::BTreeMap;

use orr::gpu::GpuBusy;
use orr::scene::FrameStats;

/// The costliest passes a summary lists.
const PASSES: usize = 8;

#[derive(Default)]
pub(crate) struct Figures {
    frame_ms: Vec<f64>,
    stats_frame: u64,
    gpu_frames: u32,
    gpu_ms: f64,
    cpu_ms: f64,
    busy: GpuBusy,
    passes: BTreeMap<&'static str, f64>,
}

impl Figures {
    /// Figures of no frames, for frames after `self`'s.
    pub(crate) fn next(&mut self) -> Self {
        Self {
            stats_frame: self.stats_frame,
            busy: std::mem::take(&mut self.busy),
            ..Self::default()
        }
    }

    /// Counts a frame that came `seconds` after the last, with `stats` the last completed one's.
    pub(crate) fn add(&mut self, seconds: f64, stats: &FrameStats) {
        self.frame_ms.push(seconds * 1e3);
        if stats.frame == self.stats_frame {
            return;
        }
        self.stats_frame = stats.frame;
        self.gpu_frames += 1;
        self.gpu_ms += self.busy.add(&stats.gpu);
        self.cpu_ms += stats.cpu_work().as_secs_f64() * 1e3;
        for p in &stats.gpu {
            *self.passes.entry(p.name).or_default() += p.gpu_ms;
        }
    }

    pub(crate) fn frames(&self) -> usize {
        self.frame_ms.len()
    }

    pub(crate) fn seconds(&self) -> f64 {
        self.frame_ms.iter().sum::<f64>() * 1e-3
    }

    /// The mean GPU time of a frame.
    pub(crate) fn gpu_ms(&self) -> f64 {
        self.gpu_ms / f64::from(self.gpu_frames.max(1))
    }

    pub(crate) fn summary(&self) -> String {
        let mut sorted = self.frame_ms.clone();
        sorted.sort_by(f64::total_cmp);
        let at = |p: f64| {
            let last = sorted.len().saturating_sub(1) as f64;
            sorted
                .get((last * p).round() as usize)
                .copied()
                .unwrap_or(0.0)
        };
        let n = f64::from(self.gpu_frames.max(1));
        let mut text = format!(
            "frame {:.1} ms median, {:.1} ms p95\nGPU {:.1} ms  CPU {:.1} ms",
            at(0.5),
            at(0.95),
            self.gpu_ms(),
            self.cpu_ms / n,
        );
        let mut passes: Vec<_> = self.passes.iter().collect();
        passes.sort_by(|a, b| b.1.total_cmp(a.1));
        for (name, ms) in passes.into_iter().take(PASSES) {
            text += &format!("\n{:6.2} ms  {name}", ms / n);
        }
        text
    }
}
