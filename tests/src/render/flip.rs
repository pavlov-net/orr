//! HDR-FLIP between linear Rec.2020 images, rows top to bottom. FLIP's color model assumes
//! sRGB primaries, so it sees them in Rec.709, clipped to that gamut.

use orr_color::RgbPrimaries;

use super::image::{Image, convert};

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
    /// The range FLIP derives from `reference`'s luminance, or why it has none. Comparisons that
    /// are measured against each other, such as a noise floor and the error it scales, share one
    /// range.
    pub fn of(reference: &Image) -> Result<Exposures, String> {
        let range = image(reference).compute_exposures(nv_flip::Tonemapper::Aces);
        // FLIP floors the median luminance at f32::EPSILON but not the maximum.
        match range {
            Some((start, stop)) if start <= stop => Ok(Exposures { start, stop }),
            _ => Err("is too dark for HDR-FLIP to expose".into()),
        }
    }
}

fn image(image: &Image) -> nv_flip::FlipImageRgbF32 {
    let (size, rgb) = (image.size, &image.rgb);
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

/// HDR-FLIP of `test` against `reference`, of one size, at the default viewing distance, with
/// its Magma-mapped RGB8 heatmap (rows top to bottom).
pub fn flip_hdr_heatmap(
    reference: &Image,
    test: &Image,
    exposures: Exposures,
) -> (FlipError, Vec<u8>) {
    let (error, map) = flip_hdr_raw(reference, test, exposures);
    let heatmap = map.apply_color_lut(&nv_flip::magma_lut()).to_vec();
    (error, heatmap)
}

/// The `percentiles` of the per-pixel HDR-FLIP error of `test` against `reference`.
pub fn flip_hdr_percentiles<const N: usize>(
    reference: &Image,
    test: &Image,
    exposures: Exposures,
    percentiles: [f32; N],
) -> [f32; N] {
    let map = flip_hdr_raw(reference, test, exposures).1;
    let mut pool = nv_flip::FlipPool::from_image(&map);
    percentiles.map(|p| pool.get_percentile(p, false))
}

fn flip_hdr_raw(
    reference: &Image,
    test: &Image,
    exposures: Exposures,
) -> (FlipError, nv_flip::FlipImageFloat) {
    assert_eq!(
        reference.size, test.size,
        "HDR-FLIP compares images of one size"
    );
    let parameters = nv_flip::HdrFlipParameters {
        pixels_per_degree: nv_flip::DEFAULT_PIXELS_PER_DEGREE,
        tonemapper: nv_flip::Tonemapper::Aces,
        start_exposure: Some(exposures.start),
        stop_exposure: Some(exposures.stop),
        num_exposures: None,
    };
    let out = nv_flip::flip_hdr(&image(reference), &image(test), &parameters)
        .unwrap_or_else(|e| panic!("HDR-FLIP: {e}"));
    let mut pool = nv_flip::FlipPool::from_image(&out.error_map);
    let error = FlipError {
        mean: pool.mean(),
        p99: pool.get_percentile(0.99, false),
    };
    (error, out.error_map)
}
