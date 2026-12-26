//! The patches a field is made of: round stands of blades about the eye.
//!
//! A patch is one of a few stands, turned to any angle. Its blades thin out toward its rim so that
//! it and the ones about it cover the ground evenly however each is turned, with no border between
//! them. Which one stands at a place in the world, and how it is turned, is a hash the kernels take
//! (`placement.slang`), so nothing of it is stored.
//!
//! Far off patches are larger ([`levels`](super::levels)), and the largest are of fewer and wider
//! blades that hide as much as the ones they stand for: a blade there is narrower than a pixel
//! either way. All sizes are cooked at the size of the 2 m ones, and a copy's scale gives it its
//! own.

use super::levels::size;
use super::settings::{GrassSettings, TUFT_MAX};
use crate::shaders::grass::blades::ROOT_SPAN;

/// A patch is a disc of the first radius blurred by a disc of the second, m. The first cancels the
/// lowest frequency of the patches' lattice, so blades cover the ground within 5% of evenly.
pub(super) const MIDDLE: f32 = 1.05;
pub(super) const SOFT: f32 = 0.6;

/// How far from its patch's middle in m a blade may be rooted: a tuft's middle is no farther from
/// its blades than its cell's diagonal, and blades gather toward it.
pub(crate) fn reach(s: &GrassSettings, level: u32) -> f32 {
    size(level) * reach_of(s.tuftedness * s.tuft_size / size(level))
}

const fn reach_of(gathered: f32) -> f32 {
    MIDDLE + SOFT + gathered * std::f32::consts::SQRT_2
}

// The smallest patches are half the size, and their tufts twice as wide in it.
const _: () = assert!(2.0 * reach_of(2.0 * TUFT_MAX) < ROOT_SPAN as f32);

/// Whether the patches of `level` stand only far from the eye.
pub(crate) fn far(level: u32) -> bool {
    size(level) > 1.0
}

/// How many blades each one of the patches of `level` stands for, as many times as wide. The first
/// of the far ones hold them all: on broken ground a field may have larger patches stand nearer
/// than asked, where a wider blade would show.
pub(crate) fn stands_for(level: u32) -> f32 {
    (0.5 * size(level)).max(1.0)
}

/// The stands a field picks from for the patches of `level`.
pub(crate) fn variants(level: u32) -> u32 {
    if far(level) { 4 } else { 8 }
}

/// How many shares of its blades each of them is cooked with.
pub(crate) fn shares(level: u32) -> u32 {
    if far(level) { 4 } else { 8 }
}

/// What a model of a patch holds of it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Piece {
    /// So many [`shares`] of its blades, the ones with the lowest thresholds.
    Share(u32),
    /// All of them, which rays test one by one.
    Tested,
}

/// The pieces a patch of `level` is cooked in, in the order the kernels find their models in. The
/// cover breaks off near the eye under the smallest patches alone (`visit` in `placement.slang`).
pub(crate) fn pieces(level: u32) -> impl Iterator<Item = Piece> {
    let tested = (level == 0).then_some(Piece::Tested);
    (1..=shares(level)).map(Piece::Share).chain(tested)
}

/// The name of the model of the piece `piece` of variant `variant` of the patches of `level`.
pub(crate) fn name(level: u32, variant: u32, piece: Piece) -> String {
    let patch = format!("orr_terrain/grass/{level}/{variant}");
    match piece {
        Piece::Share(k) => format!("{patch}/{k}"),
        Piece::Tested => format!("{patch}/tested"),
    }
}
