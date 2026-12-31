//! Known differences: gates where orr is expected to differ from a scene's
//! reference renders, each with why, in `tests/render/known_differences.toml`. They are for the
//! rare case where the reference renderer is wrong and orr is right, shown by something other
//! than either renderer, such as a closed form or the OpenPBR spec's accurate model.
//!
//! An entry names the scene by its playlist path, the renderer it was measured against, and each
//! gate's expected figure: a region's signed error in each color channel, or HDR-FLIP's p99
//! ([`FLIP`]). One number for a region stands for all three channels. Such a gate is judged on how
//! far it strays from its expected figure, a region on its furthest channel, with the mode's
//! threshold, or half its largest figure where that is less, and its own noise as any gate is, and
//! reads "known" where it would pass. A known difference that grows, shrinks or vanishes fails, so
//! new reference renders that change it fail the gate until the entry is measured again.
//!
//! The figures are reference mode's. Real time is judged by the same figures against the same
//! renders, but its own error adds to the difference, so it keeps its whole threshold.
//!
//! ```toml
//! [[difference]]
//! scene = "materials/specular"
//! renderer = "Cycles, Blender 5.4.0"
//! reason = "Why orr is right and the reference is not."
//!
//! [difference.expected]
//! "tile 6,5" = [0.081, 0.079, 0.074]
//! "tile 6,6" = 0.02
//! "HDR-FLIP p99" = 0.07
//! ```

use std::collections::BTreeMap;

use serde::Deserialize;

use super::gates::{Expected, Measured, Region};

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
    /// The renderer and version that made the reference renders the figures were measured
    /// against, for people.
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

impl Difference {
    /// Where the regions it names lie, whose figures are of each region whole.
    pub fn rects(&self, regions: &[Region]) -> Vec<[u32; 4]> {
        let named = regions
            .iter()
            .filter(|r| self.expected.contains_key(&r.name));
        named.map(|r| r.rect).collect()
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

/// The entry for the scene at playlist path `path`, if it has one.
pub fn lookup<'a>(differences: &'a [Difference], path: &str) -> Option<&'a Difference> {
    differences.iter().find(|d| d.scene == path)
}

/// Sets each gate of `measured` that `d` names to expect its figure, and in reference mode to stay
/// within half of it, past which it is nearer to no difference. Returns the names `d` has that no
/// gate has.
pub fn apply(measured: &mut Measured, d: &Difference, reference_mode: bool) -> Vec<String> {
    let within = |figure: f64| {
        if reference_mode {
            figure / 2.0
        } else {
            f64::INFINITY
        }
    };
    let mut missing = Vec::new();
    for (name, &figure) in &d.expected {
        if let (true, Figure::One(x)) = (name == FLIP, figure) {
            measured.flip.expected = Some(Expected {
                figure: x,
                within: within(x),
            });
        } else if let Some(g) = measured.regions.iter_mut().find(|g| &g.name == name) {
            let figure = figure.channels();
            let largest = figure.iter().fold(0.0, |a: f64, x| a.max(x.abs()));
            g.expected = Some(Expected {
                figure,
                within: within(largest),
            });
        } else {
            missing.push(name.clone());
        }
    }
    missing
}

/// Why an entry can't be used as written, if it can't.
pub fn check(d: &Difference) -> Option<String> {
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
