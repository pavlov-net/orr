//! `orr compare`: how different two images look, by NVIDIA's FLIP.

use std::path::Path;

use exr::prelude::{ReadChannels, ReadLayers, Vec2};
use nv_flip::{DEFAULT_PIXELS_PER_DEGREE, FlipImageFloat, FlipImageRgb8, FlipImageRgbF32};
use orr::math::DVec3;
use orr_color::{Chromaticity, RgbPrimaries};
use serde_json::json;
use test_util::images::FlipError;

use crate::args::Compare;
use crate::{Result, print, print_json};

/// RGB, rows from the top.
enum Image {
    /// As a display takes it.
    Sdr(Vec<u8>),
    /// Linear Rec.709.
    Hdr(Vec<f32>),
}

pub(crate) fn compare(args: &Compare) -> Result<()> {
    let (size, reference) = read(&args.reference)?;
    let (other, image) = read(&args.image)?;
    if other != size {
        let [[a, b], [c, d]] = [size, other];
        return Err(format!("the images are {a} x {b} and {c} x {d}").into());
    }
    let map = difference(size, &reference, &image)?;
    let error = FlipError::of(&map);
    if let Some(out) = &args.out {
        let heat = map.apply_color_lut(&nv_flip::magma_lut()).to_vec();
        let failed = |e: image::ImageError| format!("{}: {e}", out.display());
        image::save_buffer(out, &heat, size[0], size[1], image::ColorType::Rgb8).map_err(failed)?;
    }
    if args.json {
        print_json(&json!({"flip_mean": error.mean, "flip_p99": error.p99}))?;
    } else {
        print(&format!(
            "FLIP {:.4} on average, {:.4} at the 99th percentile (0 looks the same, 1 is the most)",
            error.mean, error.p99
        ))?;
    }
    match args.max {
        Some(max) if error.mean > max => {
            Err(format!("the mean difference {:.4} is over {max}", error.mean).into())
        }
        _ => Ok(()),
    }
}

fn difference([w, h]: [u32; 2], reference: &Image, image: &Image) -> Result<FlipImageFloat> {
    match (reference, image) {
        (Image::Sdr(a), Image::Sdr(b)) => {
            let [a, b] = [a, b].map(|rgb| FlipImageRgb8::with_data(w, h, rgb));
            Ok(nv_flip::flip(&a, &b, DEFAULT_PIXELS_PER_DEGREE))
        }
        (Image::Hdr(a), Image::Hdr(b)) => {
            let [a, b] = [a, b].map(|rgb| FlipImageRgbF32::with_data(w, h, rgb));
            let out = nv_flip::flip_hdr(&a, &b, &nv_flip::HdrFlipParameters::default());
            Ok(out.map_err(|e| e.to_string())?.error_map)
        }
        _ => Err("a .png and an .exr don't compare; render both the same way".into()),
    }
}

fn read(path: &Path) -> Result<([u32; 2], Image)> {
    let failed = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    let extension = path.extension().unwrap_or_default();
    if extension.eq_ignore_ascii_case("exr") {
        return Ok(read_exr(path).map_err(|e| failed(&e))?);
    }
    let image = image::open(path).map_err(|e| failed(&e))?.into_rgb8();
    Ok((image.dimensions().into(), Image::Sdr(image.into_raw())))
}

fn read_exr(path: &Path) -> Result<([u32; 2], Image)> {
    let image = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .rgb_channels(
            |size, _| (size, vec![[0.0f32; 3]; size.0 * size.1]),
            |(size, rgb): &mut (Vec2<usize>, Vec<[f32; 3]>),
             Vec2(x, y),
             (r, g, b): (f32, f32, f32)| rgb[y * size.0 + x] = [r, g, b],
        )
        .first_valid_layer()
        .all_attributes()
        .from_file(path)?;
    let xy = |v: Vec2<f32>| Chromaticity {
        x: v.0.into(),
        y: v.1.into(),
    };
    // OpenEXR's own are Rec.709's.
    let primaries =
        (image.attributes.chromaticities).map_or(RgbPrimaries::REC709, |c| RgbPrimaries {
            red: xy(c.red),
            green: xy(c.green),
            blue: xy(c.blue),
            white: xy(c.white),
        });
    let to_rec709 = primaries.matrix_to(RgbPrimaries::REC709);
    let (size, rgb) = image.layer_data.channel_data.pixels;
    let rgb: Vec<f32> = (rgb.iter())
        .flat_map(|p| (to_rec709 * DVec3::from(p.map(f64::from))).to_array())
        // FLIP takes colors within Rec.709.
        .map(|v| v.max(0.0) as f32)
        .collect();
    if !rgb.iter().all(|v| v.is_finite()) {
        return Err("it has pixels that are no numbers".into());
    }
    Ok(([size.0 as u32, size.1 as u32], Image::Hdr(rgb)))
}
