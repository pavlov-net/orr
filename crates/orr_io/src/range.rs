//! Allocation of index ranges.

use std::collections::{BTreeMap, BTreeSet};

/// Allocation of index ranges in `0..capacity`, first fit or best fit; freed ranges merge with
/// their neighbors.
#[derive(Debug)]
pub struct RangeAllocator {
    /// Free ranges by start: start -> end.
    free: BTreeMap<u32, u32>,
    /// With best fit, the same ranges by length, then start.
    by_len: Option<BTreeSet<(u32, u32)>>,
}

impl RangeAllocator {
    /// An allocator with all of `0..capacity` free, which takes the lowest free run that holds a
    /// request: it searches them from the lowest on.
    pub fn new(capacity: u32) -> Self {
        Self::with(capacity, None)
    }

    /// An allocator with all of `0..capacity` free, which takes the shortest free run that holds a
    /// request, the lowest of those: it finds that by length, however many runs are free.
    pub fn best_fit(capacity: u32) -> Self {
        Self::with(capacity, Some(BTreeSet::new()))
    }

    fn with(capacity: u32, by_len: Option<BTreeSet<(u32, u32)>>) -> Self {
        let mut a = Self {
            free: BTreeMap::new(),
            by_len,
        };
        a.free(0, capacity);
        a
    }

    fn insert(&mut self, start: u32, end: u32) {
        self.free.insert(start, end);
        if let Some(by_len) = &mut self.by_len {
            by_len.insert((end - start, start));
        }
    }

    fn remove(&mut self, start: u32, end: u32) {
        self.free.remove(&start);
        if let Some(by_len) = &mut self.by_len {
            by_len.remove(&(end - start, start));
        }
    }

    /// The start of `count` free indices, or `None` when no free run is that long. No indices
    /// take none, from 0, however full the runs are.
    pub fn alloc(&mut self, count: u32) -> Option<u32> {
        if count == 0 {
            return Some(0);
        }
        let start = match &self.by_len {
            Some(by_len) => by_len.range((count, 0)..).next()?.1,
            None => *self.free.iter().find(|&(&s, &e)| e - s >= count)?.0,
        };
        assert!(self.take(start, count), "a free run holds the range");
        Some(start)
    }

    /// The start, a multiple of `align`, of `count` free indices, or `None` when no free run
    /// holds them there. Past an `align` of 1 they lie in the lowest run that does, however the
    /// allocator fits.
    pub fn alloc_aligned(&mut self, count: u32, align: u32) -> Option<u32> {
        if align == 1 {
            return self.alloc(count);
        }
        let at = self.free.iter().find_map(|(&s, &e)| {
            let at = s.checked_next_multiple_of(align)?;
            (at <= e && e - at >= count).then_some(at)
        })?;
        assert!(self.take(at, count), "a free run holds the range");
        Some(at)
    }

    /// Whether `at..at + count` is all free.
    pub fn is_free(&self, at: u32, count: u32) -> bool {
        self.free
            .range(..=at)
            .next_back()
            .is_some_and(|(&start, &end)| start <= at && at + count <= end)
    }

    /// Takes `at..at + count`; false when it is not all free.
    pub fn take(&mut self, at: u32, count: u32) -> bool {
        let Some((&start, &end)) = self.free.range(..=at).next_back() else {
            return false;
        };
        if at + count > end {
            return false;
        }
        self.remove(start, end);
        if start < at {
            self.insert(start, at);
        }
        if at + count < end {
            self.insert(at + count, end);
        }
        true
    }

    /// Takes every free index of `at..at + count`; returns the runs it took, `(start, count)`
    /// each in order.
    pub fn take_within(&mut self, at: u32, count: u32) -> Vec<(u32, u32)> {
        let end = at + count;
        let first = self.free.range(..=at).next_back().map_or(at, |(&s, _)| s);
        let runs: Vec<(u32, u32)> = self
            .free
            .range(first..end)
            .filter_map(|(&s, &e)| {
                let (s, e) = (s.max(at), e.min(end));
                (s < e).then(|| (s, e - s))
            })
            .collect();
        for &(s, n) in &runs {
            assert!(self.take(s, n), "a free run holds the range");
        }
        runs
    }

    /// One past the highest index of `0..capacity` that is not free.
    pub fn end(&self, capacity: u32) -> u32 {
        match self.free.iter().next_back() {
            Some((&start, &end)) if end == capacity => start,
            _ => capacity,
        }
    }

    /// Adds `from..to` to the free list: the indices a capacity of `from` grown to `to` gains.
    pub fn grow(&mut self, from: u32, to: u32) {
        assert!(from <= to, "a capacity of {from} cannot grow to {to}");
        self.free(from, to - from);
    }

    /// Returns `start..start + count` to the free list.
    pub fn free(&mut self, start: u32, count: u32) {
        if count == 0 {
            return;
        }
        let mut s = start;
        let mut e = start + count;
        if let Some((&ps, &pe)) = self.free.range(..s).next_back() {
            debug_assert!(pe <= s, "range {start}+{count} freed twice");
            if pe == s {
                self.remove(ps, pe);
                s = ps;
            }
        }
        debug_assert!(
            (self.free.range(start..).next()).is_none_or(|(&ns, _)| ns >= e),
            "range {start}+{count} freed twice"
        );
        if let Some(&ne) = self.free.get(&e) {
            self.remove(e, ne);
            e = ne;
        }
        self.insert(s, e);
    }
}

#[cfg(test)]
mod tests {
    use super::RangeAllocator;

    #[test]
    fn the_end_is_one_past_the_highest_index_taken() {
        let mut a = RangeAllocator::new(100);
        assert_eq!(a.end(100), 0);
        assert_eq!((a.alloc(10), a.alloc(20)), (Some(0), Some(10)));
        assert_eq!(a.end(100), 30);
        // A hole below the highest index taken leaves the end where it is.
        a.free(0, 10);
        assert_eq!(a.end(100), 30);
        a.free(10, 20);
        assert_eq!(a.end(100), 0);
        assert!(a.take(99, 1));
        assert_eq!(a.end(100), 100);
    }

    #[test]
    fn freed_ranges_merge_and_are_reused_first_fit() {
        let mut a = RangeAllocator::new(100);
        let x = a.alloc(10).unwrap();
        let y = a.alloc(20).unwrap();
        let z = a.alloc(30).unwrap();
        assert_eq!((x, y, z), (0, 10, 30));
        assert_eq!(a.alloc(41), None);
        a.free(y, 20);
        assert_eq!(a.alloc(25), Some(60), "a 20-slot hole cannot hold 25");
        a.free(x, 10);
        a.free(z, 30);
        // 0..60 is one run again after three frees in any order.
        assert_eq!(a.alloc(60), Some(0));
        assert_eq!(a.alloc(15), Some(85));
        assert_eq!(a.alloc(1), None);
        a.free(40, 10);
        assert!(a.take(45, 1) && !a.take(45, 1) && !a.take(39, 1) && !a.take(43, 3));
        assert_eq!(
            (a.alloc(5), a.alloc(4), a.alloc(1)),
            (Some(40), Some(46), None)
        );

        a.free(3, 30);
        assert_eq!(a.alloc_aligned(8, 16), Some(16));
        assert_eq!(
            a.alloc_aligned(10, 8),
            None,
            "8..16 and 24..33 are too short"
        );
        assert_eq!((a.alloc_aligned(9, 8), a.alloc(13)), (Some(24), Some(3)));
    }

    /// Runs of random lengths, none among them, taken and freed at random against a map of the
    /// taken units: each is the start of the shortest free run that holds it, and none is refused
    /// that one would hold.
    #[test]
    fn best_fit_takes_the_shortest_run_that_holds_a_request_and_frees_merge() {
        const UNITS: u32 = 64;
        // Numbers below what each call asks.
        let mut seed = 0x9e37_79b9_7f4a_7c15_u64;
        let mut rng = |below: u32| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % u64::from(below)) as u32
        };
        let mut a = RangeAllocator::best_fit(UNITS);
        let mut taken = 0_u64;
        let mut live = Vec::new();
        let units = |start: u32, count: u32| (((1_u128 << count) - 1) << start) as u64;
        for step in 0..8_000 {
            if !live.is_empty() && rng(2) == 0 {
                let (start, count) = live.swap_remove(rng(live.len() as u32) as usize);
                a.free(start, count);
                taken &= !units(start, count);
                continue;
            }
            let count = rng(12);
            // The start and the length of each free run.
            let mut runs = Vec::new();
            let mut at = 0;
            while at < UNITS {
                let len = (taken >> at).trailing_zeros().min(UNITS - at);
                runs.push((len, at));
                at += len;
                at += (!(taken.checked_shr(at).unwrap_or(0))).trailing_zeros();
            }
            let best = runs.into_iter().filter(|r| r.0 >= count).min();
            let start = a.alloc(count);
            if count == 0 {
                assert!(start.is_some(), "step {step}: no room for nothing");
            } else {
                assert_eq!(start, best.map(|r| r.1), "step {step}: {count} units");
            }
            if let Some(start) = start {
                taken |= units(start, count);
                live.push((start, count));
            }
        }
    }
}
