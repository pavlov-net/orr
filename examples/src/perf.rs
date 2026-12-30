//! Frame and GPU pass times for an overlay.

use std::collections::BTreeMap;
use std::time::Instant;

use orr::gpu::GpuBusy;
use orr::output::{ExposureTelemetry, ResolvedDisplay};
use orr::scene::FrameStats;

/// Seconds each figure of the readout averages over.
const READOUT_PERIOD: f64 = 0.5;
/// The costliest GPU passes the overlay lists.
const READOUT_PASSES: usize = 8;

/// Frame and pass times, averaged over each `READOUT_PERIOD`.
#[derive(Default)]
pub struct Perf {
    frames: u32,
    seconds: f64,
    worst: f64,
    stats_frame: u64,
    stats_frames: u32,
    cpu_ms: f64,
    gpu_ms: f64,
    busy: GpuBusy,
    passes: BTreeMap<&'static str, f64>,
    figures: String,
    /// What `figures` leaves out: the passes past `READOUT_PASSES`.
    rest: String,
}

impl Perf {
    /// Counts a frame that took `delta` seconds, with `stats` the last completed frame's.
    pub fn add(&mut self, delta: f64, stats: &FrameStats) {
        self.frames += 1;
        self.seconds += delta;
        self.worst = self.worst.max(delta);
        if stats.frame != self.stats_frame {
            self.stats_frame = stats.frame;
            self.stats_frames += 1;
            self.cpu_ms += stats.cpu_work().as_secs_f64() * 1000.0;
            self.gpu_ms += self.busy.add(&stats.gpu);
            for p in &stats.gpu {
                *self.passes.entry(p.name).or_default() += p.gpu_ms;
            }
        }
        if self.seconds < READOUT_PERIOD {
            return;
        }
        let n = f64::from(self.stats_frames.max(1));
        let mut passes: Vec<(&str, f64)> = self.passes.iter().map(|(k, v)| (*k, v / n)).collect();
        passes.sort_by(|a, b| b.1.total_cmp(&a.1));
        let mut figures = format!(
            "{:.1} fps  {:.2} ms  worst {:.2} ms\nGPU {:.2} ms  CPU {:.2} ms",
            f64::from(self.frames) / self.seconds,
            self.seconds * 1000.0 / f64::from(self.frames),
            self.worst * 1000.0,
            self.gpu_ms / n,
            self.cpu_ms / n,
        );
        let mut rest = String::new();
        for (i, (name, ms)) in passes.iter().enumerate() {
            let list = if i < READOUT_PASSES {
                &mut figures
            } else {
                &mut rest
            };
            *list += &format!("\n{ms:6.2} ms  {name}");
        }
        *self = Self {
            stats_frame: self.stats_frame,
            busy: std::mem::take(&mut self.busy),
            figures,
            rest,
            ..Self::default()
        };
    }

    /// The last period's figures, with its costliest passes.
    pub fn figures(&self) -> &str {
        &self.figures
    }

    /// The last period's figures, with every pass.
    pub fn all_figures(&self) -> String {
        format!("{}{}", self.figures, self.rest)
    }

    /// The overlay's text, headed by `label`.
    pub fn readout(
        &self,
        label: &str,
        [w, h]: [u32; 2],
        resolved: &ResolvedDisplay,
        telemetry: Option<&ExposureTelemetry>,
        averaged: u32,
    ) -> String {
        let ev = telemetry.map_or_default(|t| format!("  EV100 {:.2}", t.adapted_ev100));
        format!(
            "{label}  {w} x {h}  {:?}\n{averaged} frames averaged{ev}\n{}",
            resolved.encoding, self.figures,
        )
    }
}

/// The value at fraction `p` of the way through `v` sorted; 0 for none.
pub fn percentile(v: &[f64], p: f64) -> f64 {
    if v.is_empty() {
        return 0.0;
    }
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// GPU ms from the end of each frame's last pass to the end of the next one's, on any queue: what a
/// frame takes, where its passes on different queues overlap each other and the next frame's.
/// `frames` may repeat one.
pub fn frame_to_frame_ms<'a>(frames: impl Iterator<Item = &'a FrameStats>) -> Vec<f64> {
    let mut ends: Vec<(u64, Instant)> = frames
        .filter_map(|f| {
            let last = f.gpu.iter().filter_map(|p| p.cpu).map(|(_, end)| end);
            Some((f.frame, last.max()?))
        })
        .collect();
    ends.dedup_by_key(|(frame, _)| *frame);
    ends.windows(2)
        .map(|w| (w[1].1 - w[0].1).as_secs_f64() * 1e3 / (w[1].0 - w[0].0) as f64)
        .collect()
}

/// Milliseconds the GPU was at work for each frame, passes that ran side by side counted once.
pub fn frame_gpu_ms<'a>(frames: impl Iterator<Item = &'a FrameStats>) -> Vec<f64> {
    let mut busy = GpuBusy::default();
    frames.map(|f| busy.add(&f.gpu)).collect()
}

/// Prints the medians of the time from one frame to the next and of each pass's GPU time over the second
/// half of `frames`: the first fill caches and bring the GPU up to speed.
#[expect(clippy::print_stdout, reason = "the timings are the run's output")]
pub fn print_timings(frames: &[FrameStats]) {
    let settled = &frames[frames.len() / 2..];
    let apart = frame_to_frame_ms(settled.iter());
    println!("{:32} {:.3} ms", "frame to frame", percentile(&apart, 0.5));
    for (name, ms) in pass_times(settled.iter()) {
        println!("{name:32} {:.3} ms", percentile(&ms, 0.5));
    }
}

/// GPU ms per pass, one value per frame (0 where a frame ran none).
pub fn pass_times<'a>(
    frames: impl Iterator<Item = &'a FrameStats>,
) -> BTreeMap<&'static str, Vec<f64>> {
    let mut out: BTreeMap<&'static str, Vec<f64>> = BTreeMap::new();
    let mut n = 0;
    for (i, f) in frames.enumerate() {
        n = i + 1;
        for p in &f.gpu {
            let v = out.entry(p.name).or_default();
            v.resize(n, 0.0);
            v[i] += p.gpu_ms;
        }
    }
    for v in out.values_mut() {
        v.resize(n, 0.0);
    }
    out
}
