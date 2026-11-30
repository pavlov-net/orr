//! HDR-FLIP between linear RGB images, rows top to bottom.

/// HDR-FLIP error of an image against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct FlipError {
    pub(crate) mean: f32,
    pub(crate) p99: f32,
}

/// The exposures, in stops, that HDR-FLIP sweeps: it runs LDR-FLIP at evenly spaced exposures
/// from `start` to `stop`, as many as the range's length in stops rounded up and at least two,
/// each after an ACES tone map, and keeps each pixel's largest error.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Exposures {
    pub(crate) start: f32,
    pub(crate) stop: f32,
}

impl Exposures {
    /// The range FLIP derives from `reference`'s luminance. Comparisons that are measured against
    /// each other, such as a noise floor and the error it scales, share one range.
    pub(crate) fn of(size: [u32; 2], reference: &[[f32; 3]]) -> Exposures {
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
    // FLIP scores NaN and infinite pixels as black, and its exposure range restarts its running
    // maximum at a NaN.
    assert!(
        rgb.as_flattened().iter().all(|v| v.is_finite()),
        "HDR-FLIP compares images without NaN or infinite pixels"
    );
    nv_flip::FlipImageRgbF32::with_data(size[0], size[1], rgb.as_flattened())
}

/// HDR-FLIP of `test` against `reference`, both `size`, at the default viewing distance.
pub(crate) fn flip_hdr(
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A pair from 0.001 to 200, uneven in rows and channels so a transposed or swizzled read
    /// changes the result. The expected values are what FLIP v1.7's own tool computes for the pair
    /// saved as EXRs (`flip -r reference.exr -t test.exr -ppd 67`): the exposures and mean it
    /// prints, and the p99 of its pool (`pooledValues.getPercentile(0.99f, false)`, printed by
    /// adding a line to `FLIPToolHelpers.h`).
    #[test]
    fn flip_hdr_matches_the_flip_tool() {
        let size = [48, 32];
        let mut reference = Vec::new();
        let mut test = Vec::new();
        for y in 0..size[1] {
            for x in 0..size[0] {
                let (fx, fy) = ((x + 1) as f32 / 8.0, (y + 1) as f32 / 4.0);
                let mut r = [fx * fy, 0.5 * fx, 0.25 * fy];
                if (36..40).contains(&x) && (4..8).contains(&y) {
                    r = [200.0, 150.0, 90.0];
                }
                if x < 8 && y >= 24 {
                    r = [0.004, 0.002, 0.001];
                }
                let mut t = r;
                t[1] *= 1.0 + ((x * 7 + y * 13) % 5) as f32 * 0.05;
                if (10..18).contains(&x) && (20..26).contains(&y) {
                    t[0] *= 3.0;
                }
                reference.push(r);
                test.push(t);
            }
        }

        let exposures = Exposures::of(size, &reference);
        assert!((exposures.start + 6.2049).abs() <= 1e-4, "{exposures:?}");
        assert!((exposures.stop + 0.6143).abs() <= 1e-4, "{exposures:?}");
        let e = flip_hdr(size, &reference, &test, exposures);
        assert!((e.mean - 0.182_819_17).abs() <= 1e-5, "{e:?}");
        assert!((e.p99 - 0.680_017_1).abs() <= 1e-5, "{e:?}");
    }
}
