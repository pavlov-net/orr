//! How many trees to plant next, from what the ones planted took, until the next ones might not
//! fit in the memory the app may have.

use std::time::{Duration, Instant};

/// Trees of the first planting, and the share of those planted that the next adds at most.
const FIRST: u32 = 12_500;
const GROWTH: f64 = 0.5;
/// The climb ends where less than this share more would fit.
const LEAST_GROWTH: f64 = 0.02;
/// MiB left free: what a frame takes between two looks at the memory must fit in it.
const SPARE: f64 = 256.0;
/// The memory is steady once it has stayed within this many MiB for this long.
const STEADY_MIB: u64 = 8;
const STEADY: Duration = Duration::from_secs(6);
/// How long the trees of a step may take to load.
const PATIENCE: Duration = Duration::from_secs(60);

/// A planting whose memory became steady.
#[derive(Clone, Copy, Debug)]
struct Step {
    trees: u32,
    /// MiB held before it, at most during it, and after it.
    before: u64,
    peak: u64,
    after: u64,
}

impl Step {
    /// MiB held only while it planted its trees.
    fn brief(&self) -> f64 {
        (self.peak - self.before.max(self.after)) as f64
    }
}

/// What the climb waits for, or found.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Progress {
    /// The memory still changes.
    Moving,
    /// It has not changed for a while.
    Waiting,
    /// The trees planted are in and the memory is steady.
    Settled,
    /// The trees planted don't load.
    Stuck,
}

pub(crate) struct Climb {
    steps: Vec<Step>,
    peak: u64,
    /// When the trees now planted were asked for.
    since: Instant,
    /// The MiB the memory has stayed near, and since when.
    near: u64,
    near_since: Instant,
    /// Why it ended.
    pub(crate) ended: Option<String>,
}

impl Climb {
    pub(crate) fn new(now: Instant) -> Self {
        Self {
            steps: Vec::new(),
            peak: 0,
            since: now,
            near: 0,
            near_since: now,
            ended: None,
        }
    }

    /// Takes the MiB the app holds at `now`, and whether the trees asked for are loaded.
    pub(crate) fn look(&mut self, now: Instant, used: u64, loaded: bool) -> Progress {
        self.peak = self.peak.max(used);
        if used.abs_diff(self.near) > STEADY_MIB {
            self.near = used;
            self.near_since = now;
            return Progress::Moving;
        }
        match loaded {
            true if now - self.near_since >= STEADY => Progress::Settled,
            false if now - self.since >= PATIENCE => Progress::Stuck,
            _ => Progress::Waiting,
        }
    }

    /// Ends the step of `trees` at `used` MiB and gives the trees to have next, of `most` at
    /// most with `left` MiB to go, or why there are none. `least` is the fewest it can have next.
    pub(crate) fn next(
        &mut self,
        now: Instant,
        trees: u32,
        used: u64,
        left: u64,
        [least, most]: [u32; 2],
    ) -> Result<u32, String> {
        self.steps.push(Step {
            trees,
            before: self.steps.last().map_or(0, |s| s.after),
            peak: self.peak,
            after: used,
        });
        let next = self.fits(trees, left, [least, most])?;
        self.peak = used;
        self.since = now;
        self.near_since = now;
        Ok(next)
    }

    fn fits(&self, trees: u32, left: u64, [least, most]: [u32; 2]) -> Result<u32, String> {
        if trees >= most {
            return Err("every tree of the pack stands".into());
        }
        let room = left as f64 - SPARE;
        let now = f64::from(trees);
        let least = f64::from(least - trees);
        let fit = match trees {
            0 => f64::INFINITY,
            _ => self.fit(room),
        };
        // Half of what fits, so that each step measures what the next one goes by.
        let adds = match trees {
            0 => f64::from(FIRST),
            _ => (now * GROWTH).min(0.5 * fit).max(least),
        };
        if room <= 0.0 || fit < least.max(2.0 * now * LEAST_GROWTH) {
            return Err(format!("{left} MiB left, {SPARE} MiB of it kept free"));
        }
        Ok(most.min((now + adds) as u32))
    }

    /// The trees more that `room` MiB hold, by what the ones planted took: each keeps some, and a
    /// planting holds more for a while, as much as any did, or more than the last by as much as it
    /// plants more.
    fn fit(&self, room: f64) -> f64 {
        // The first trees bring the tree's own meshes with them, so the ones after them tell more.
        let steps = &self.steps[usize::from(self.steps.len() > 2)..];
        let [first, .., last] = steps else {
            unreachable!("trees stand, so a step planted them");
        };
        let added = last.trees - self.steps[self.steps.len() - 2].trees;
        let kept = (last.after as f64 - first.after as f64).max(0.0);
        let kept = kept / f64::from(last.trees - first.trees);
        let most = steps[1..].iter().map(Step::brief).fold(0.0, f64::max);
        ((room - most) / kept).min(room / (kept + last.brief() / f64::from(added)))
    }

    /// The trees of the step before the one in hand.
    pub(crate) fn stood(&self) -> u32 {
        self.steps.last().map_or(0, |s| s.trees)
    }
}
