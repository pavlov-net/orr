//! HDR-FLIP between linear Rec.2020 images, rows top to bottom. FLIP's color model assumes
//! sRGB primaries, so it sees them in Rec.709, clipped to that gamut.

use orr_color::RgbPrimaries;

use super::image::convert;

/// HDR-FLIP error of an image against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipError {
    pub mean: f32,
    pub p99: f32,
}

/// The exposures, in stops, that HDR-FLIP sweeps: it runs LDR-FLIP at evenly spaced exposures
/// from `start` to `stop`, as many as the range's length in stops rounded up and at least two,
/// each after an ACES tone map, and keeps each pixel's largest error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Exposures {
    pub start: f32,
    pub stop: f32,
}

impl Exposures {
    /// The range FLIP derives from `reference`'s luminance. Comparisons that are measured against
    /// each other, such as a noise floor and the error it scales, share one range.
    pub fn of(size: [u32; 2], reference: &[[f32; 3]]) -> Exposures {
        let (start, stop) = image(size, reference)
            .compute_exposures(nv_flip::Tonemapper::Aces)
            .expect(
                "FLIP can't derive exposures from an empty reference or one too dark for its range",
            );
        // FLIP floors the median luminance at f32::EPSILON but not the maximum.
        assert!(
            start <= stop,
            "HDR-FLIP needs a reference brighter than f32::EPSILON luminance, got exposures \
             {start} to {stop}"
        );
        Exposures { start, stop }
    }
}

fn image(size: [u32; 2], rgb: &[[f32; 3]]) -> nv_flip::FlipImageRgbF32 {
    assert_eq!(
        rgb.len(),
        size[0] as usize * size[1] as usize,
        "the pixels don't fill the size"
    );
    // Colors outside Rec.709 come out with negative channels, which FLIP's ACES curve maps
    // bright rather than dark, so they're clipped to the gamut.
    let mut rec709 = convert(rgb, RgbPrimaries::REC2020.matrix_to(RgbPrimaries::REC709));
    // FLIP scores NaN and infinite pixels as black, and its exposure range restarts its running
    // maximum at a NaN.
    assert!(
        rec709.as_flattened().iter().all(|v| v.is_finite()),
        "HDR-FLIP compares images without NaN or infinite pixels"
    );
    for v in rec709.as_flattened_mut() {
        *v = v.max(0.0);
    }
    nv_flip::FlipImageRgbF32::with_data(size[0], size[1], rec709.as_flattened())
}

/// HDR-FLIP of `test` against `reference`, both `size`, at the default viewing distance.
pub fn flip_hdr(
    size: [u32; 2],
    reference: &[[f32; 3]],
    test: &[[f32; 3]],
    exposures: Exposures,
) -> FlipError {
    let parameters = nv_flip::HdrFlipParameters {
        pixels_per_degree: nv_flip::DEFAULT_PIXELS_PER_DEGREE,
        tonemapper: nv_flip::Tonemapper::Aces,
        start_exposure: Some(exposures.start),
        stop_exposure: Some(exposures.stop),
        num_exposures: None,
    };
    let out = nv_flip::flip_hdr(&image(size, reference), &image(size, test), &parameters)
        .unwrap_or_else(|e| panic!("HDR-FLIP: {e}"));
    let mut pool = nv_flip::FlipPool::from_image(&out.error_map);
    FlipError {
        mean: pool.mean(),
        p99: pool.get_percentile(0.99, false),
    }
}
