//! Environment maps that examples compute.

use std::f32::consts::{PI, TAU};
use std::path::Path;

use orr::math::Vec3;

/// Writes `radiance`, in nits and linear Rec.709 along a unit direction, as a 1024 x 512
/// equirectangular Radiance HDR file.
pub fn write_environment(path: &Path, radiance: impl Fn(Vec3) -> Vec3) {
    let (w, h) = (1024u32, 512u32);
    let mut bytes = format!("#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n").into_bytes();
    for y in 0..h {
        for x in 0..w {
            let (theta, phi) = (
                (y as f32 + 0.5) / h as f32 * PI,
                (x as f32 + 0.5) / w as f32 * TAU - PI,
            );
            let d = Vec3::new(
                theta.sin() * phi.sin(),
                theta.cos(),
                -theta.sin() * phi.cos(),
            );
            bytes.extend(rgbe(radiance(d)));
        }
    }
    std::fs::write(path, bytes).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
}

/// Radiance's shared-exponent encoding of `c`.
fn rgbe(c: Vec3) -> [u8; 4] {
    let v = c.max_element();
    if v < 1e-30 {
        return [0; 4];
    }
    let e = v.log2().floor() as i32 + 1;
    let scale = 256.0 / 2f32.powi(e);
    let m = |x: f32| (x * scale).clamp(0.0, 255.0) as u8;
    [m(c.x), m(c.y), m(c.z), (e + 128) as u8]
}
