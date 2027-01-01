//! UsdMediaSpatialAudio prims as the layout's sounds ([`PlacedSound`]), in scene space, and the files
//! they play ([`crate::recording`]).
//!
//! Every value converts as the `SpatialAudio` class of OpenUSD v26.05's `usdMedia/schema.usda`
//! defines it. `playbackMode` says which of `startTime`, `endTime` and the stage's own ends a sound
//! starts and stops at, and whether it repeats; a stage without an authored range has no end. Where
//! `endTime` is before `startTime`, "it is expected that the audio will instead be played from
//! `endTime` to `startTime`". Times become seconds on the clock of the stage's clips, or from the
//! stage's start where nothing moves. `mediaOffset` is the part of the file left out, the first
//! time through for one that repeats, and a `gain` below 0 is 0 ("Negative values will be clamped to
//! 0").
//!
//! A `spatial` prim sounds from its origin, a `nonSpatial` one from nowhere. The schema states no
//! size, direction or distance at which a sound fades. An instancer's copies each sound. Like
//! what is drawn, a prim that is not visible or whose purpose leaves it out is not cooked
//! (`UsdGeomImageable`: "what geometry should be included for processing by rendering and other
//! computations").
//!
//! These warn, naming the prim: one without a file, or with a file of a kind the cook does not take
//! (usdz allows M4A, which few decoders read), which is not cooked; one that something moves over
//! time, which stays as it stands at the time read; one whose `gain` changes over time, which keeps
//! that time's; and one with a negative `mediaOffset`, of which the schema says nothing, which plays
//! the file from its start. A file that is not there fails the import, as does one that can't be
//! read.

use orr_math::DVec3;
use orr_pack::AssetId;
use orr_pack::layout::PlacedSound;

use super::Timeline;
use super::read::PrimReader;

/// The warning of the sound at `path`, which something moves over time.
pub(super) fn at_rest(path: &str) -> String {
    format!("{path}: a sound that moves over time stays as it stands at the time read")
}

/// How `SpatialAudio` prim `r` plays `sound` in its own space, in a stage with the first and last
/// time codes of `range`, if it states them.
pub(super) fn sound(
    r: &PrimReader<'_>,
    sound: AssetId,
    timeline: &Timeline,
    range: Option<(f64, f64)>,
    warnings: &mut Vec<String>,
) -> Result<PlacedSound, String> {
    let path = r.path();
    // The schema's fallback stands in for a blocked value.
    let number = |name: &str, fallback: f64| match r.numbers(name)?.as_deref() {
        Some(&[v]) if v.is_finite() => Ok(v),
        Some(_) => Err(format!("{path} {name}: not a finite number")),
        None => Ok(fallback),
    };
    let token = |name: &str| r.token(name).map(Option::unwrap_or_default);
    let position = match token("auralMode")?.as_str() {
        "nonSpatial" => None,
        "spatial" => Some(DVec3::ZERO),
        mode => return Err(format!("{path} auralMode: {mode} is no value of it")),
    };
    let stage_end = range.map(|(_, end)| end);
    let (start, end) = (number("startTime", 0.0)?, number("endTime", 0.0)?);
    let (start, stop, looped) = match token("playbackMode")?.as_str() {
        "onceFromStart" => (start, None, false),
        "onceFromStartToEnd" => (start.min(end), Some(start.max(end)), false),
        "loopFromStart" => (start, stage_end, true),
        "loopFromStartToEnd" => (start.min(end), Some(start.max(end)), true),
        "loopFromStage" => (range.map_or(0.0, |(start, _)| start), stage_end, true),
        mode => return Err(format!("{path} playbackMode: {mode} is no value of it")),
    };
    if r.varies("gain")? {
        warnings.push(format!(
            "{path} gain: changes over time; the sound keeps that of the time read"
        ));
    }
    let skip = number("mediaOffset", 0.0)?;
    if skip < 0.0 {
        warnings.push(format!(
            "{path} mediaOffset: negative; the sound plays its file from the start"
        ));
    }
    Ok(PlacedSound {
        name: path.to_owned(),
        sound,
        position,
        gain: number("gain", 1.0)?.max(0.0) as f32,
        start: timeline.seconds(start),
        stop: stop.map(|t| timeline.seconds(t)),
        skip: skip.max(0.0),
        looped,
    })
}
