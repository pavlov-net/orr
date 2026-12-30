//! Ctrl+C. The frames that the GPU has begun end before the program does: what ends a program sooner
//! can fault the GPU.

use std::process;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::Result;

/// What shells take for a program that Ctrl+C ended.
pub(crate) const EXIT_CODE: u8 = 130;

static RENDERING: AtomicBool = AtomicBool::new(false);
static ASKED: AtomicBool = AtomicBool::new(false);

/// Listens for Ctrl+C. Before the first frame, and the second time, it ends the program at once.
pub(crate) fn listen() -> Result<()> {
    ctrlc::set_handler(|| {
        if !RENDERING.load(Ordering::Relaxed) || ASKED.swap(true, Ordering::Relaxed) {
            process::exit(EXIT_CODE.into());
        }
        log::warn!("stopping after the frames under way; press Ctrl+C again to end at once");
    })?;
    Ok(())
}

pub(crate) fn asked() -> bool {
    ASKED.load(Ordering::Relaxed)
}

/// Fails once Ctrl+C has asked to stop. Call it before each frame.
pub(crate) fn check() -> Result<()> {
    RENDERING.store(true, Ordering::Relaxed);
    if asked() {
        return Err("stopped".into());
    }
    Ok(())
}
