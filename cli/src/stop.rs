//! Ctrl+C, and what else asks a program to end. The frames that the GPU has begun end before the program does: what ends a program sooner
//! can fault the GPU.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::Result;

/// What shells take for a program that Ctrl+C ended.
pub(crate) const EXIT_CODE: i32 = 130;

/// Whether the GPU may be at work.
static WORKING: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicBool = AtomicBool::new(false);

/// Listens for Ctrl+C. Before the GPU is at work, and the second time, it ends the program at once.
pub(crate) fn listen() -> Result<()> {
    let listening = ctrlc::try_set_handler(|| {
        if !WORKING.load(Ordering::Relaxed) || ASKED.swap(true, Ordering::Relaxed) {
            orr_examples::exit(EXIT_CODE);
        }
        log::warn!("stopping after the frames under way; press Ctrl+C again to end at once");
    });
    match listening {
        // Some of them are ignored, as nohup asks, and stay so. The others do what they always do.
        Err(ctrlc::Error::MultipleHandlers) => Ok(()),
        other => Ok(other?),
    }
}

pub(crate) fn asked() -> bool {
    ASKED.load(Ordering::Relaxed)
}

/// Fails once Ctrl+C has asked to stop. Call it before the GPU gets work.
pub(crate) fn check() -> Result<()> {
    WORKING.store(true, Ordering::Relaxed);
    if asked() {
        return Err("stopped".into());
    }
    Ok(())
}
