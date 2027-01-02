//! What owners of GPU memory know of it ahead of the GPU, alike on every backend.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::CommandList;

/// What GPU memory holds once the last command list that changes it has run, as the next one finds
/// it. Where that list ends without a submit that runs it, this goes back to what it was before.
#[derive(Debug, Default)]
pub struct Recorded<T> {
    now: T,
    before: T,
    lost: Arc<AtomicBool>,
}

impl<T: Clone> Recorded<T> {
    /// What the memory holds before any list.
    pub fn new(value: T) -> Self {
        Self {
            before: value.clone(),
            now: value,
            lost: Arc::default(),
        }
    }

    /// What the next list finds.
    pub fn get(&self) -> &T {
        if self.lost.load(Ordering::Relaxed) {
            &self.before
        } else {
            &self.now
        }
    }

    /// Changes it outside a list, such as to ask the next one for work. The change stays where the
    /// last list is lost later.
    pub fn set(&mut self, change: impl Fn(&mut T)) {
        self.settle();
        change(&mut self.now);
        change(&mut self.before);
    }

    /// Changes it with `list`. Call it once a list.
    pub fn record(&mut self, list: &mut CommandList<'_>) -> &mut T {
        self.settle();
        self.before.clone_from(&self.now);
        list.when_lost(&self.lost);
        &mut self.now
    }

    fn settle(&mut self) {
        if self.lost.swap(false, Ordering::Relaxed) {
            self.now.clone_from(&self.before);
        }
    }
}
