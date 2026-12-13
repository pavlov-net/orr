//! Image comparison: LDR FLIP between 8-bit display-encoded (sRGB) images, and the largest
//! per-channel difference of 8-bit or float images.

/// An image's pixels.
#[derive(Clone, Debug, PartialEq)]
pub enum Pixels {
    /// Display-encoded RGBA, 4 bytes per pixel.
    Rgba8(Vec<u8>),
    /// Linear RGBA, 4 floats per pixel.
    Rgba32F(Vec<f32>),
}

/// An image to compare, rows top to bottom.
#[derive(Clone, Debug, PartialEq)]
pub struct Image {
    /// Pixels per row.
    pub width: u32,
    /// Rows.
    pub height: u32,
    /// The pixels, rows top to bottom.
    pub pixels: Pixels,
}

/// FLIP error of an image against its reference.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FlipError {
    /// The mean error over the pixels.
    pub mean: f32,
    /// The 99th percentile of the error over the pixels.
    pub p99: f32,
}

impl FlipError {
    /// The error FLIP's per-pixel error map `map` holds.
    pub fn of(map: &nv_flip::FlipImageFloat) -> FlipError {
        let mut pool = nv_flip::FlipPool::from_image(map);
        FlipError {
            mean: pool.mean(),
            p99: pool.get_percentile(0.99, false),
        }
    }
}

fn rgb8(i: &Image) -> nv_flip::FlipImageRgb8 {
    let Pixels::Rgba8(p) = &i.pixels else {
        panic!("FLIP compares 8-bit display-encoded images");
    };
    let rgb: Vec<u8> = p
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|c| [c[0], c[1], c[2]])
        .collect();
    nv_flip::FlipImageRgb8::with_data(i.width, i.height, &rgb)
}

fn flip_map(reference: &Image, test: &Image) -> nv_flip::FlipImageFloat {
    assert_eq!(
        (reference.width, reference.height),
        (test.width, test.height),
        "image sizes differ"
    );
    nv_flip::flip(
        &rgb8(reference),
        &rgb8(test),
        nv_flip::DEFAULT_PIXELS_PER_DEGREE,
    )
}

/// Mean LDR FLIP of `test` against `reference` over the pixels `mask` marks, in rows of the
/// images' width.
pub fn flip_mean_where(reference: &Image, test: &Image, mask: &[bool]) -> f32 {
    let map = flip_map(reference, test).to_vec();
    assert_eq!(map.len(), mask.len(), "the mask's size differs");
    let marked: Vec<f32> = map
        .iter()
        .zip(mask)
        .filter(|(_, m)| **m)
        .map(|(v, _)| *v)
        .collect();
    marked.iter().sum::<f32>() / marked.len() as f32
}

/// LDR FLIP of `test` against `reference` at the default viewing distance.
pub fn flip(reference: &Image, test: &Image) -> FlipError {
    FlipError::of(&flip_map(reference, test))
}

/// The largest per-channel difference: in [0, 1] for 8-bit images, in the images' units
/// for float images. A NaN on one side only counts as infinite.
pub fn max_difference(reference: &Image, test: &Image) -> f32 {
    assert_eq!(
        (reference.width, reference.height),
        (test.width, test.height),
        "image sizes differ"
    );
    match (&reference.pixels, &test.pixels) {
        (Pixels::Rgba8(a), Pixels::Rgba8(b)) => a
            .iter()
            .zip(b)
            .map(|(&x, &y)| f32::from(x.abs_diff(y)) / 255.0)
            .fold(0.0, f32::max),
        (Pixels::Rgba32F(a), Pixels::Rgba32F(b)) => a
            .iter()
            .zip(b)
            .map(|(&x, &y)| match (x.is_nan(), y.is_nan()) {
                (true, true) => 0.0,
                (false, false) if x == y => 0.0,
                (false, false) => (x - y).abs(),
                _ => f32::INFINITY,
            })
            .fold(0.0, f32::max),
        _ => panic!("images of different pixel types"),
    }
}
