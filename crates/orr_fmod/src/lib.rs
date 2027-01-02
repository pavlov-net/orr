//! Plays sounds through [FMOD](https://www.fmod.com/) as an orr scene carries them. orr traces what
//! stands between each sound and the listener and which echoes come back
//! ([`Frame::listen`](orr::Frame::listen)), and an effect of this crate plays the sound so, in
//! place of FMOD's own spatializer. Walls muffle by what they are made of, sound bends around
//! corners, and every room has its own echoes, with no zones to place.
//!
//! FMOD stays in reach: [`Audio::system`] is its own [`fmod::System`], [`Audio::with_system`] takes
//! one that you made, and everything else in [`fmod`], which is
//! [fmod-oxide](https://crates.io/crates/fmod-oxide) reexported, works beside it.
//!
//! # Building
//!
//! Turn on the feature `fmod`, without which the crate is empty. The build then needs the FMOD
//! Engine 2.03, from [fmod.com](https://www.fmod.com/download), at the absolute path in the
//! variable `FMOD_SYS_FMOD_DIRECTORY`. Programs that ship FMOD need a license from its makers.
//!
//! # Playing sounds
//!
//! ```ignore
//! use orr_fmod::fmod::Mode;
//! use orr_fmod::{Audio, Ears, PlayDesc};
//!
//! let mut audio = Audio::new(&mut renderer, 32)?;
//! let door = audio.load(&archive, AssetId::from_name("door_slam"), Mode::CREATE_COMPRESSED_SAMPLE)?;
//!
//! // When the door shuts:
//! audio.play(door, &PlayDesc { position: hinge, ..Default::default() })?;
//!
//! // Once a frame:
//! audio.update(&mut f, scene, &Ears { position, forward, up, ..Default::default() })?;
//! ```
//!
//! For events made in FMOD Studio, use [`Audio::with_studio`], and give Studio the effect with
//! [`studio_plugin`].

#![cfg(feature = "fmod")]

mod audio;
mod direct;
mod echo;
mod effect;
mod files;
mod turns;
mod voice;

pub use audio::{Audio, Ears, PlayDesc};
pub use fmod;

/// What a plug-in library for FMOD Studio returns from its function `FMODGetDSPDescription`, so that
/// Studio's own window has the effect to put on an event's track. A sound there plays as in the
/// open.
///
/// The crate's example `studio_plugin` is such a library. In a game,
/// [`Audio::with_studio`] brings the effect instead.
pub fn studio_plugin() -> *mut fmod::sys::FMOD_DSP_DESCRIPTION {
    effect::plugin()
}

/// Why sounds can't play.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// FMOD refused.
    #[error("FMOD: {0}")]
    Fmod(#[from] fmod::Error),
    /// The renderer refused.
    #[error(transparent)]
    Renderer(#[from] orr::Error),
    /// A sound file can't be read from its pack.
    #[error(transparent)]
    Pack(#[from] orr::pack::Error),
    /// FMOD mixes for speakers it has no positions for.
    #[error("FMOD's speaker mode doesn't say where the speakers are")]
    NoSpeakers,
}

/// The result of a call of this crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;
