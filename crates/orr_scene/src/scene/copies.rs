//! A scene's copies, counted by what they show.

use rustc_hash::{FxHashMap, FxHashSet};

use super::{CopyKey, Counts};
use crate::work::Work;

/// A scene's copies by what they show, and what they ask of the work lists.
#[derive(Default)]
pub(super) struct Copies {
    pub(super) held: Counts<CopyKey>,
    /// What a copy of each key asks that `work` counts the copies of.
    each: FxHashMap<CopyKey, Work>,
    /// What the copies of the keys of `each` ask.
    work: Work,
    /// The other keys with a copy.
    uncounted: FxHashSet<CopyKey>,
}

impl Copies {
    pub(super) fn hold(&mut self, key: CopyKey, n: u32) {
        if self.held.hold(key, n) {
            self.uncounted.insert(key);
        } else if let Some(each) = self.each.get(&key) {
            self.work.add(each, n);
        }
    }

    pub(super) fn leave(&mut self, key: CopyKey, n: u32) {
        let last = self.held.leave(key, n);
        if let Some(each) = self.each.get(&key) {
            self.work.remove(each, n);
        }
        if last {
            self.each.remove(&key);
            self.uncounted.remove(&key);
        }
    }

    /// What the copies ask, of which one of a key asks what `of_copy` says; it is asked once a
    /// key until [`Self::recount`].
    pub(super) fn work(&mut self, of_copy: impl Fn(CopyKey) -> Work) -> Work {
        #[expect(clippy::iter_over_hash_type, reason = "sums are the same in any order")]
        for key in self.uncounted.drain() {
            let each = of_copy(key);
            self.work.add(&each, self.held.count(key));
            self.each.insert(key, each);
        }
        self.work
    }

    /// Has the next [`Self::work`] ask anew what a copy of each key asks.
    pub(super) fn recount(&mut self) {
        self.work = Work::default();
        self.uncounted.extend(self.each.drain().map(|(key, _)| key));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::tests::random;
    use crate::scene::{ModelId, Shown};
    use crate::work::CopyWork;

    #[test]
    fn what_copies_ask_follows_them_and_their_models() {
        let mut next = random(7);
        let mut copies = Copies::default();
        let key = |i: usize| (Shown::Model(ModelId(i as u32)), false);
        let mut held = [0u32; 4];
        for turn in 0..400 {
            let i = next(4) as usize;
            if next(2) == 0 {
                let n = next(3);
                copies.hold(key(i), n);
                held[i] += n;
            } else {
                let n = next(held[i] + 1);
                copies.leave(key(i), n);
                held[i] -= n;
            }
            // What each model asks changes every 100 turns.
            let change = turn / 100;
            if turn % 100 == 0 {
                copies.recount();
            }
            let nodes = |i: u32| 1 << (8 * i + change);
            let asked = copies.work(|(shown, _)| {
                let Shown::Model(ModelId(i)) = shown else {
                    panic!("{shown:?} is no model");
                };
                Work::of_copy(CopyWork {
                    nodes: nodes(i),
                    ..CopyWork::default()
                })
            });
            let sum = (0..)
                .zip(held)
                .map(|(i, n)| u64::from(nodes(i)) * u64::from(n));
            assert_eq!(asked.nodes, sum.sum::<u64>(), "turn {turn}, {held:?}");
        }
    }
}
