//! The render sizes of the named modes, for backends without sizes of their own.

use crate::{UpscaleMode, UpscaleQuality};

/// The render size of `quality` at `output`, and the mode it names.
pub(crate) fn quality_render(output: [u32; 2], quality: UpscaleQuality) -> ([u32; 2], UpscaleMode) {
    let mode = match quality {
        UpscaleQuality::Auto => auto_mode(output),
        UpscaleQuality::Fixed(m) => m,
    };
    let scale = mode_scale(mode);
    // Rounding down at the largest scale would exceed it, which backends refuse.
    let least = |e: u32| e.div_ceil(3).max(1);
    let render = output.map(|e| ((f64::from(e) / scale).round() as u32).max(least(e)));
    (render, mode)
}

/// Output over render size for `mode`: the scales DLSS's modes name.
fn mode_scale(mode: UpscaleMode) -> f64 {
    match mode {
        UpscaleMode::Quality => 1.5,
        UpscaleMode::Balanced => 1.0 / 0.58,
        UpscaleMode::Performance => 2.0,
        UpscaleMode::UltraPerformance => 3.0,
    }
}

/// The mode whose scale is nearest rendering at `render` for `output`, compared as render over
/// output, as DLSS reports it; only a DLAA request runs at the output size.
pub(crate) fn nearest_mode(render: [u32; 2], output: [u32; 2]) -> UpscaleMode {
    let scale = f64::from(render[0]) / f64::from(output[0]);
    [
        UpscaleMode::Quality,
        UpscaleMode::Balanced,
        UpscaleMode::Performance,
        UpscaleMode::UltraPerformance,
    ]
    .into_iter()
    .min_by(|a, b| {
        (1.0 / mode_scale(*a) - scale)
            .abs()
            .total_cmp(&(1.0 / mode_scale(*b) - scale).abs())
    })
    .expect("the list is not empty")
}

/// The mode that suits `output`: Quality up to 1440p, Performance up to 4K, Ultra Performance
/// above.
fn auto_mode(output: [u32; 2]) -> UpscaleMode {
    let pixels = u64::from(output[0]) * u64::from(output[1]);
    if pixels <= 2560 * 1440 {
        UpscaleMode::Quality
    } else if pixels <= 3840 * 2160 {
        UpscaleMode::Performance
    } else {
        UpscaleMode::UltraPerformance
    }
}
