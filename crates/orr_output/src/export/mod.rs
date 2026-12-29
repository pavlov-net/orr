//! What leaves the renderer as files: a [`Screenshot`] of one frame, saved as PNG or EXR, and a
//! [`Recording`] of many, written as a video or as numbered PNGs from the images of an offscreen
//! [`Display`](crate::Display).

mod offscreen;
mod recording;
mod screenshot;
mod video;

pub use offscreen::DisplayImage;
pub(crate) use offscreen::Offscreen;
pub use recording::{FrameTimes, Recorded, Recording, RecordingDesc};
pub use screenshot::{Screenshot, ScreenshotRequest, Srgb8Image};
