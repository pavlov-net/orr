//! The sizes patches come in, and the windows of their lattices about the eye.
//!
//! Patches of the next level are twice as large. The kernels choose which stand where
//! (`placement.slang`).

use orr_math::{DVec2, IVec2, UVec2};

use super::settings::{GrassSettings, ROW, SPACING};
pub(crate) use crate::shaders::grass::blades::LEVELS;

/// How far patches of size 1 may stand, in [`GrassSettings::near`]: past it their ground goes to
/// bigger ones however it bends (`visit` in `placement.slang`).
const FARTHEST: f32 = 4.0;

/// How many times larger the patches of `level` stand than they are cooked.
pub(crate) fn size(level: u32) -> f32 {
    2.0_f32.powi(level as i32) / 2.0
}

/// How far in m the patches of `level` stand from each other along a row, and their rows.
fn steps(level: u32) -> DVec2 {
    DVec2::new(f64::from(SPACING), f64::from(ROW)) * f64::from(size(level))
}

/// The biggest patches a field of `s` takes: the first that stand alone at the end of its range.
pub(crate) fn biggest(s: &GrassSettings) -> u32 {
    (1..LEVELS)
        .find(|&level| s.near * size(level) >= s.range)
        .unwrap_or(LEVELS - 1)
}

/// The sides of the window that holds every patch of `level` that a field of `s` may choose about
/// an eye, along a row and across the rows.
pub(crate) fn sides(s: &GrassSettings, level: u32) -> UVec2 {
    let reach = if level == biggest(s) {
        s.range
    } else {
        s.range.min(FARTHEST * s.near * size(level))
    };
    // A patch may lie halfway to a bigger one that stands as far off, and rows are staggered.
    let half = f64::from(reach) / steps(level) + 3.0;
    2 * half.ceil().as_uvec2()
}

/// The first patch of `level` in a window of `sides` about `eye`, world x and z.
pub(crate) fn first(level: u32, sides: UVec2, eye: DVec2) -> IVec2 {
    (eye / steps(level)).floor().as_ivec2() - (sides / 2).as_ivec2()
}
