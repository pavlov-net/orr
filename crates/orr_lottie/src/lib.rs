//! Plays Lottie vector animations on orr as solid geometry.
//!
//! [Lottie](https://lottie.github.io/) is a JSON format for vector animations. This crate reads a
//! document, evaluates its layers at any frame and builds what they show as beveled solids in a
//! scene, so an animation takes light, casts shadows and is seen in reflections like any mesh.
//!
//! - [`Animation`] is a document that has been read. Its times are frames of the document, and
//!   [`Animation::frame_at`] gives the one to show after so many seconds.
//! - [`Player`] shows an animation in a scene through two producers, with motion vectors. Each
//!   frame, call [`Player::write`] before [`orr::Frame::update_scenes`] and [`Player::record`]
//!   inside it.
//! - A [`Part`] gives layers a [`Look`], which can be glass.
//! - [`Solid`] says how thick the solids are and how round their edges.
//!
//! # What it draws
//!
//! The vector features of the Lottie specification: shape, solid, null and precomposition layers;
//! paths, ellipses, rectangles and stars; fills, strokes with dashes, and linear, radial and conic
//! gradients; trims, rounded corners, and pucker and bloat; masks, mattes, blend modes, parenting,
//! time stretch and remapping, and slots. Layers composite in one plane as they do in a flat
//! player, so what a frame shows from the front is what a 2D player shows: a layer covers what is
//! under it instead of standing in front of it.
//!
//! [`Animation::parse`] refuses a document that needs anything else, such as text, images,
//! effects, expressions or 3D layers, and says where.

mod arrange;
mod blend;
mod canvas;
mod document;
mod frame;
mod paint;
mod player;
mod property;
mod shape;
mod solid;
#[cfg(test)]
mod tests;

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

pub use document::Error;
pub use player::{Look, Part, Player, PlayerDesc, PlayerKernel};
pub use solid::Solid;

use document::Document;

/// A Lottie document.
#[derive(Debug)]
pub struct Animation {
    document: Document,
}

impl Animation {
    /// Reads a document from its JSON.
    pub fn parse(json: &str) -> Result<Self, Error> {
        Ok(Self {
            document: Document::parse(json)?,
        })
    }

    /// Its width and height, in the units its lengths are in.
    pub fn size(&self) -> [f64; 2] {
        let size = self.document.size;
        [size.x, size.y]
    }

    /// The names of its own layers, not of those inside a precomposition, topmost first. A
    /// layer without a name has an empty one.
    pub fn layers(&self) -> impl Iterator<Item = &str> {
        self.document.comp.layers.iter().map(|l| l.name.as_str())
    }

    /// Frames in a second.
    pub fn frame_rate(&self) -> f64 {
        self.document.frame_rate
    }

    /// Its first frame, and the one it ends before.
    pub fn frames(&self) -> [f64; 2] {
        [self.document.first, self.document.end]
    }

    /// Seconds from its start to its end.
    pub fn duration(&self) -> f64 {
        (self.document.end - self.document.first) / self.document.frame_rate
    }

    /// The frame to show `seconds` after its start: over and over where it `repeats`, and
    /// otherwise held at its last whole frame.
    pub fn frame_at(&self, seconds: f64, repeats: bool) -> f64 {
        let [first, end] = self.frames();
        let played = seconds * self.document.frame_rate;
        if repeats {
            first + played.rem_euclid(end - first)
        } else {
            (first + played).clamp(first, (end - 1.0).max(first))
        }
    }
}
