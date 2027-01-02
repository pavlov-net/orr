//! Queue kinds and pass measurements, alike on every backend.

use std::time::{Duration, Instant};

use crate::{Error, Queue, TimelinePoint};

/// Which queue. Each has one owner thread that submits it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum QueueKind {
    /// Graphics and compute (Vulkan family 0); the render thread's. Always present.
    Render,
    /// A compute queue the render thread owns.
    Compute,
    /// A compute queue the loading thread owns.
    Loading,
    /// A transfer queue the loading thread owns.
    Copy,
    /// A second graphics queue the present thread owns.
    Present,
    /// A compute queue that takes sparse binds alone, any thread's, so that none waits for work it
    /// has nothing to do with. Not created where it would be one of the other kinds' queues.
    Bind,
}

impl QueueKind {
    pub(crate) const ALL: [QueueKind; 6] = [
        QueueKind::Render,
        QueueKind::Compute,
        QueueKind::Loading,
        QueueKind::Copy,
        QueueKind::Present,
        QueueKind::Bind,
    ];

    #[cfg_attr(target_vendor = "apple", expect(dead_code))]
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    /// The queue's name in the profiler.
    #[cfg(feature = "tracy")]
    pub(crate) fn profile_name(self) -> &'static str {
        match self {
            QueueKind::Render => "orr Render queue",
            QueueKind::Compute => "orr Compute queue",
            QueueKind::Loading => "orr Loading queue",
            QueueKind::Copy => "orr Copy queue",
            QueueKind::Present => "orr Present queue",
            QueueKind::Bind => "orr Bind queue",
        }
    }
}

impl Queue {
    /// Blocks until `point`, on this queue's timeline, has completed, for as long as the queue
    /// goes on completing work: [`Error::Timeout`] once it has completed nothing for `stall`.
    /// The submissions ahead of the point, any thread's, and other programs' work on the device
    /// take as long as they take, where [`Queue::wait`] with one length for all of it times
    /// out with the queue at work. Fails like it for a submit that did not run whole.
    pub fn wait_while_completing(
        &self,
        point: TimelinePoint,
        stall: Duration,
    ) -> Result<(), Error> {
        let mut completed = self.completed();
        loop {
            match self.wait(point, stall) {
                Err(Error::Timeout) => {
                    let now = self.completed();
                    if now == completed {
                        return Err(Error::Timeout);
                    }
                    completed = now;
                }
                done => return done,
            }
        }
    }
}

/// The device's command lists that may still use what is freed while they are open. Lists
/// name memory by address and hold nothing, so a free made while one is open waits for that
/// list as well as for the work submitted before it. Each list takes a sequence number when
/// it opens and stays unresolved until it is dropped unsubmitted or its submit completes.
#[derive(Default)]
pub(crate) struct OpenLists {
    next: u64,
    /// Each unresolved list's sequence number, with the point its submit signals once it has
    /// one.
    unresolved: Vec<(u64, Option<TimelinePoint>)>,
}

impl OpenLists {
    /// Opens a list for the queue of `timeline`, first forgetting that queue's submits up to
    /// `completed`, so a device that never collects garbage keeps few.
    pub(crate) fn open(&mut self, timeline: u32, completed: u64) -> u64 {
        self.unresolved
            .retain(|(_, p)| !p.is_some_and(|p| p.timeline == timeline && p.value <= completed));
        let seq = self.next;
        self.next += 1;
        self.unresolved.push((seq, None));
        seq
    }

    /// Lists `seqs` resolve once `point` has completed.
    pub(crate) fn submitted(&mut self, seqs: impl IntoIterator<Item = u64>, point: TimelinePoint) {
        for seq in seqs {
            let i = self.position(seq);
            self.unresolved[i].1 = Some(point);
        }
    }

    /// List `seq` ended without a submit that runs it.
    pub(crate) fn dropped(&mut self, seq: u64) {
        let i = self.position(seq);
        self.unresolved.swap_remove(i);
    }

    /// The sequence number the next list takes: a free made now waits for every list with a
    /// smaller one.
    pub(crate) fn next(&self) -> u64 {
        self.next
    }

    /// The smallest sequence number of a list still unresolved once each queue timeline has
    /// reached its value in `completed`; the next list's when none is.
    pub(crate) fn first_unresolved(&mut self, completed: &[u64]) -> u64 {
        self.unresolved
            .retain(|(_, p)| !p.is_some_and(|p| completed[p.timeline as usize] >= p.value));
        self.unresolved
            .iter()
            .map(|&(seq, _)| seq)
            .min()
            .unwrap_or(self.next)
    }

    fn position(&self, seq: u64) -> usize {
        self.unresolved
            .iter()
            .position(|&(s, p)| s == seq && p.is_none())
            .expect("an open list")
    }
}

/// The queues a device creates besides [`QueueKind::Render`].
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct QueueRequest {
    /// [`QueueKind::Compute`].
    pub render_compute: bool,
    /// [`QueueKind::Loading`] and [`QueueKind::Bind`].
    pub async_compute: bool,
    /// [`QueueKind::Copy`].
    pub copy: bool,
    /// [`QueueKind::Present`].
    pub present: bool,
}

/// Measurements of one pass between [`CommandList::begin_pass`] and
/// [`CommandList::end_pass`].
///
/// [`CommandList::begin_pass`]: crate::CommandList::begin_pass
/// [`CommandList::end_pass`]: crate::CommandList::end_pass
#[derive(Clone, Debug)]
pub struct PassResult {
    /// The name [`CommandList::begin_pass`](crate::CommandList::begin_pass) took.
    pub name: &'static str,
    /// From the pass's begin timestamp to its end timestamp on the GPU's clock, which goes on
    /// while the GPU runs other processes' work: on a shared GPU a pass reads that too.
    pub gpu_ms: f64,
    /// Begin and end on the CPU clock; `None` without
    /// [`Caps::calibrated_timestamps`](crate::Caps::calibrated_timestamps), on a queue without
    /// timestamps, and on Metal where later passes took the timestamps' place before they were
    /// read or where the GPU's clock doesn't match the CPU's.
    pub cpu: Option<(Instant, Instant)>,
    /// Shader invocations; `None` unless the pass asked for statistics and the device counts
    /// them ([`Caps::pass_statistics`](crate::Caps::pass_statistics)).
    pub stats: Option<PipelineStats>,
    /// The pass was timed exactly: its timestamps waited for the work before them on its
    /// queue, so [`Self::gpu_ms`] and [`Self::cpu`] span its own work and no other on its queue
    /// ([`CommandList::set_exact_timing`](crate::CommandList::set_exact_timing)). Otherwise
    /// its time can lose its last workgroups to later passes and take in the tail of earlier
    /// ones. Every pass a counter frame counts is exact, as is every pass on Metal, whose
    /// timestamps always wait.
    pub exact: bool,
    /// Hardware counters, on the passes of a counter frame that completed its collection
    /// ([`crate::CounterFrame::Complete`]) once
    /// [`CounterSession::end_frame`](crate::CounterSession::end_frame) has returned: a read
    /// before has `None`, as does every other pass.
    #[cfg(feature = "nsight-perf")]
    pub counters: Option<crate::PassCounters>,
}

/// The time the GPU was at work, where passes that overlap count once, whichever frames and queues
/// they belong to. A pass's own [`PassResult::gpu_ms`] includes what it shared with others, so a
/// sum of them counts shared time more than once.
#[derive(Clone, Debug, Default)]
pub struct GpuBusy {
    /// Times counted so far, apart and in order.
    counted: Vec<(Instant, Instant)>,
}

impl GpuBusy {
    /// How far back [`Self::add`] looks for work that `passes` ran beside.
    const KEPT: Duration = Duration::from_secs(1);

    /// Milliseconds that `passes`, of one frame, were at work and no pass of an earlier call was.
    /// Give it every frame in order. A pass without [`PassResult::cpu`] counts whole.
    pub fn add<'a>(&mut self, passes: impl IntoIterator<Item = &'a PassResult>) -> f64 {
        let mut unplaced = 0.0;
        let mut spans = Vec::new();
        for p in passes {
            match p.cpu {
                Some(span) => spans.push(span),
                None => unplaced += p.gpu_ms,
            }
        }
        unplaced + 1e3 * self.add_spans(spans).as_secs_f64()
    }

    fn add_spans(&mut self, spans: Vec<(Instant, Instant)>) -> Duration {
        let Some(&(first, _)) = spans.iter().min() else {
            return Duration::ZERO;
        };
        let length = |spans: &[(Instant, Instant)]| -> Duration {
            spans.iter().map(|(begin, end)| *end - *begin).sum()
        };
        // Only the times that end after the first of these begins can overlap them.
        let apart = self.counted.partition_point(|&(_, end)| end < first);
        let mut merged = self.counted.split_off(apart);
        let before = length(&merged);
        merged.extend(spans);
        merged.sort();
        merged.dedup_by(|next, last| {
            let joined = next.0 <= last.1;
            if joined {
                last.1 = last.1.max(next.1);
            }
            joined
        });
        let added = length(&merged) - before;
        self.counted.append(&mut merged);
        if let Some(&(_, newest)) = self.counted.last() {
            let old = |&(_, end): &(Instant, Instant)| newest.duration_since(end) >= Self::KEPT;
            self.counted.drain(..self.counted.partition_point(old));
        }
        added
    }
}

/// Shader invocation counts of a pass.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PipelineStats {
    /// Compute shader invocations.
    pub compute: u64,
    /// Task shader invocations; `None` where the queue or the device doesn't count them.
    pub task: Option<u64>,
    /// Mesh shader invocations; `None` where the queue or the device doesn't count them.
    pub mesh: Option<u64>,
    /// Pixel shader invocations.
    pub pixel: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn busy_time_counts_work_side_by_side_once() {
        let start = Instant::now();
        let at = |ms| start + Duration::from_millis(ms);
        let mut busy = GpuBusy::default();
        let mut add = |spans: &[(u64, u64)]| {
            let spans = spans.iter().map(|&(a, b)| (at(a), at(b))).collect();
            busy.add_spans(spans).as_millis()
        };
        // Paths, then output passes, then compose after an idle gap.
        assert_eq!(add(&[(0, 6), (6, 10), (14, 15)]), 11);
        // The next frame's paths run beside those output passes, through the gap and past compose.
        assert_eq!(add(&[(7, 16), (16, 20)]), 9);
        assert_eq!(add(&[(5, 18)]), 0);
        // Long after, nothing older is kept.
        assert_eq!(add(&[(5000, 5003)]), 3);
        assert_eq!(busy.counted.len(), 1);
    }
}
