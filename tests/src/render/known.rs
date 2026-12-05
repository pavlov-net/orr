//! Known differences: gates where orr's reference mode is expected to differ from a scene's
//! reference renders, each with why, in `tests/render/known_differences.toml`. They are for the
//! rare case where the reference renderer is wrong and orr is right, shown by something other
//! than either renderer, such as a closed form or the OpenPBR spec's accurate model.
//!
//! An entry names the scene by its playlist path, the reference renders it was measured against by the sha256 of
//! their sidecar, and each gate's expected figure: a region's signed error in each color
//! channel, or HDR-FLIP's p99 ([`FLIP`]). One number for a region stands for all three channels.
//! Such a gate is judged on how far it strays from its expected figure, a region on its furthest
//! channel, with the mode's threshold and its own noise as any gate is, and reads "known" where
//! it would pass. A known difference that grows, shrinks or vanishes fails. An entry measured
//! against other renders than the scene's is stale: its gates are judged as any other, and a
//! failure names it.
//!
//! ```toml
//! [[difference]]
//! scene = "materials/specular"
//! reference = "<sha256 of the reference's sidecar>"
//! renderer = "Cycles, Blender 5.4.0"
//! reason = "Why orr is right and the reference is not."
//!
//! [difference.expected]
//! "tile 6,5" = [0.081, 0.079, 0.074]
//! "tile 6,6" = 0.02
//! "HDR-FLIP p99" = 0.07
//! ```

use std::collections::BTreeMap;
use std::path::Path;

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::gates::Measured;

/// The name an entry gives HDR-FLIP's p99.
pub const FLIP: &str = "HDR-FLIP p99";

/// The entries, as the tests are built with them.
const FILE: &str = include_str!("../../render/known_differences.toml");

/// One scene's known differences.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Difference {
    /// The scene's path in the playlists, such as `materials/specular`.
    pub scene: String,
    /// The sha256 of the sidecar of the reference renders the figures were measured against.
    pub reference: String,
    /// The renderer and version that made them, for people.
    pub renderer: String,
    pub reason: String,
    /// Each gate's expected figure, by the gate's name.
    pub expected: BTreeMap<String, Figure>,
}

/// A gate's expected figure.
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(untagged)]
pub enum Figure {
    /// HDR-FLIP's p99, or a region's signed error in every channel.
    One(f64),
    /// A region's signed error in each channel.
    Channels([f64; 3]),
}

impl Figure {
    /// The figure in each channel.
    pub fn channels(self) -> [f64; 3] {
        match self {
            Figure::One(x) => [x; 3],
            Figure::Channels(x) => x,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    #[serde(default)]
    difference: Vec<Difference>,
}

/// The entries, or why they can't be read.
pub fn differences() -> Result<Vec<Difference>, String> {
    let file: File = toml::from_str(FILE).map_err(|e| format!("known_differences.toml: {e}"))?;
    Ok(file.difference)
}

/// How an entry stands against a scene's reference renders.
#[derive(Clone, Copy)]
pub enum Applies<'a> {
    /// No entry names the scene.
    None,
    /// The entry was measured against these renders.
    Current(&'a Difference),
    /// The entry was measured against other renders.
    Stale(&'a Difference),
}

/// The entry for the scene at playlist path `path`, whose reference renders' sidecar is
/// `sidecar`.
pub fn lookup<'a>(
    differences: &'a [Difference],
    path: &str,
    sidecar: Option<&Path>,
) -> Applies<'a> {
    let Some(d) = differences.iter().find(|d| d.scene == path) else {
        return Applies::None;
    };
    let sha = sidecar
        .and_then(|p| std::fs::read(p).ok())
        .map(|bytes| sha256(&bytes));
    if sha.as_deref() == Some(d.reference.as_str()) {
        Applies::Current(d)
    } else {
        Applies::Stale(d)
    }
}

/// The lowercase hex sha256 of `bytes`.
pub fn sha256(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Sets each gate of `measured` that `d` names to expect its figure. Returns the names `d` has
/// that no gate has.
pub fn apply(measured: &mut Measured, d: &Difference) -> Vec<String> {
    let mut missing = Vec::new();
    for (name, &figure) in &d.expected {
        if let (true, Figure::One(x)) = (name == FLIP, figure) {
            measured.flip.expected = Some(x);
        } else if let Some(g) = measured.regions.iter_mut().find(|g| &g.name == name) {
            g.expected = Some(figure.channels());
        } else {
            missing.push(name.clone());
        }
    }
    missing
}

/// Why an entry can't be used as written, if it can't.
pub fn check(d: &Difference) -> Option<String> {
    let hex = d.reference.len() == 64
        && d.reference
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b));
    if !hex {
        return Some(format!("{}: reference is not a lowercase sha256", d.scene));
    }
    if d.reason.trim().is_empty() || d.renderer.trim().is_empty() {
        return Some(format!("{}: needs a reason and a renderer", d.scene));
    }
    if d.expected.is_empty() {
        return Some(format!("{}: expects no gate", d.scene));
    }
    if let Some(Figure::Channels(_)) = d.expected.get(FLIP) {
        return Some(format!("{}: {FLIP} takes one figure", d.scene));
    }
    None
}
