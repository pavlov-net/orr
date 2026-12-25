//! Environment maps: equirectangular or cube HDR input resampled to an equal-area octahedral
//! map, bright regions extracted into directional lights, box mips, BC6H.
//!
//! Map space is the input's: for equirectangular input, row 0 is +Y and column `u` looks
//! along $(\sin\theta \sin\phi, \cos\theta, -\sin\theta \cos\phi)$ with $\phi = 2\pi u - \pi$, so
//! the image center looks along -Z and `u = 0.75` along +X. Cube input uses the Vulkan
//! face orientation.

use std::collections::HashSet;
use std::f32::consts::PI;
use std::f64::consts::{self, FRAC_1_SQRT_2};

use crate::par::prelude::*;
use crate::simd::{self, Simd, dispatch, simd};
use ctt::Quality;
use fearless_simd::f32x4;
use fearless_simd::prelude::*;
use orr_pack::texture::{ExtractedLight, octahedral};

use super::load::Source;
use super::mips::{MipSpec, settled};
use super::{Encoding, Img, MipFilter, Plan, Primaries, TextureSettings, Wrap};

const SUB: u32 = 4;

/// Bytes a source texel takes while it decodes: the decoder's image (at most an f32 RGBA), that
/// image's f32 RGBA conversion and the source's f32 RGBA made from it.
const DECODE_BYTES_PER_TEXEL: u64 = 16 + 16 + 16;

/// Bytes a source takes decoded per byte of a file whose header `image` does not read (KTX2 or
/// DDS), as other textures estimate it.
const DECODE_BYTES_PER_FILE_BYTE: u64 = 64;

/// Bytes a texel of the map's mip chain takes while it encodes: the chain's f32 RGBA, the
/// encoder's f32 RGBA copy of it, and inside ctt an f32 RGBA load of that beside its f16 RGBA
/// conversion, which outweighs the f16 copy and BC6H byte that follow.
const CHAIN_BYTES_PER_TEXEL: u64 = 16 + 16 + 16 + 8;

/// Texels a side of the octahedral map of an environment under `max_size`.
fn map_side(max_size: Option<u32>) -> u32 {
    let n = max_size.unwrap_or(1024).max(4);
    n.isolate_highest_one()
}

/// Estimated peak bytes of cooking an environment source of `file` bytes and `texels` texels,
/// if its header gives them, under `max_size`: the file, and the larger of the source's decode
/// and the map's encode. The resample between them, the source beside the map, stays under the
/// larger.
pub(crate) fn working_set(file: u64, texels: Option<u64>, max_size: Option<u32>) -> u64 {
    let n = u64::from(map_side(max_size));
    // A full chain of an n by n square, n a power of two.
    let chain = (4 * n * n - 1) / 3;
    let decode = texels.map_or(file * DECODE_BYTES_PER_FILE_BYTE, |t| {
        t * DECODE_BYTES_PER_TEXEL
    });
    file + decode.max(chain * CHAIN_BYTES_PER_TEXEL)
}

pub(super) fn cook(
    mut src: Source,
    s: &TextureSettings,
    primaries: Primaries,
    light_threshold: Option<f32>,
    max_lights: u8,
    quality: Quality,
) -> Result<super::Built, String> {
    // Finite values past the format's range stay, for the lights to take. Others would spread
    // through the resampling and the lights' energy.
    let (lo, hi) = Encoding::Bc6h.range();
    for l in &mut src.layers {
        simd::update(&mut l.px, |p| {
            for v in p {
                if !v.is_finite() {
                    *v = settled(*v, lo, hi);
                }
            }
        });
    }
    let n = map_side(s.max_size);
    let input = if src.cube {
        Input::Cube {
            faces: &src.layers,
            side: n * SUB,
        }
    } else {
        let l = &src.layers[0];
        if l.w != 2 * l.h {
            return Err(format!(
                "environment input is {}x{}: not 2:1 equirectangular or a cube",
                l.w, l.h
            ));
        }
        Input::Equirect(Equirect::new(l, n * SUB))
    };
    let mut map = octahedral_map(&input, n);
    let lights = match light_threshold {
        Some(t) => {
            let weights = primaries.rgb().luminance_weights().as_vec3().to_array();
            extract_lights(&mut map, &input, t, max_lights, weights)
        }
        None => Vec::new(),
    };
    drop(src);
    let plan = Plan {
        encoding: Encoding::Bc6h,
        cube: false,
        primaries,
        mips: MipSpec {
            filter: MipFilter::Box,
            wrap: [Wrap::Clamp; 2],
            grid: None,
            normal: false,
            coverage: None,
            height: false,
        },
        full_chain: true,
        quality,
        max_size: None,
        toksvig: None,
        lights,
    };
    super::build(vec![map], &plan)
}

/// An environment, and the map it goes to, which averages `side` by `side` samples of it.
enum Input<'a> {
    Equirect(Equirect<'a>),
    /// Six faces, +X, -X, +Y, -Y, +Z, -Z.
    Cube {
        faces: &'a [Img],
        side: u32,
    },
}

/// An equirectangular image, and where the samples of a map that averages `side` by `side` of
/// them fall in it.
///
/// With $u$ and $v$ a sample's map point as -1..1 and $r$ its distance to the nearer pole's point,
/// $|u| + |v|$ or 2 less it, [`octahedral::to_dir`] gives it a polar angle that $r$ alone sets, so
/// it has a table, and an azimuth of $((|v| - |u|) / r + 1) \pi / 4$ in its quadrant.
struct Equirect<'a> {
    img: &'a Img,
    side: i32,
    /// Per half of $\mathit{side} \cdot (|u| + |v|)$, an integer.
    rows: Vec<Rows>,
}

/// The rows of texels a sample filters between.
#[derive(Copy, Clone)]
struct Rows {
    /// Their first texels.
    at: [usize; 2],
    /// How far it lies from the first to the second.
    part: f32,
}

impl<'a> Equirect<'a> {
    fn new(img: &'a Img, side: u32) -> Self {
        let rows = (0..side)
            .map(|k| {
                let sum = 2.0 * f64::from(k) / f64::from(side);
                let r = sum.min(2.0 - sum);
                // `acos(1 - r * r)` in half turns, exact near the pole.
                let polar = 2.0 * (r * FRAC_1_SQRT_2).asin() / consts::PI;
                let v = if sum > 1.0 { 1.0 - polar } else { polar };
                let y = v * f64::from(img.h) - 0.5;
                let row = |y: f64| y.clamp(0.0, f64::from(img.h - 1)) as usize * img.w as usize;
                Rows {
                    at: [row(y.floor()), row(y.floor() + 1.0)],
                    part: (y - y.floor()) as f32,
                }
            })
            .collect();
        Self {
            img,
            side: side as i32,
            rows,
        }
    }

    /// The column of sample `(i, j)`, in texels from half a texel left of the image, and its index
    /// into `rows`.
    #[inline(always)]
    fn place(&self, i: i32, j: i32) -> (f32, i32) {
        let (u, v) = (2 * i + 1 - self.side, 2 * j + 1 - self.side);
        let sum = u.abs() + v.abs();
        let r = sum.min(2 * self.side - sum);
        let quadrant = ((v.abs() - u.abs()) as f32 / r as f32 + 1.0) * 0.125;
        let turn = 0.25 + if v < 0 { -quadrant } else { quadrant };
        let turn = 0.5 + if u < 0 { -turn } else { turn };
        (turn * self.img.w as f32 + 0.5, sum / 2)
    }

    /// Bilinear radiance at a [`Self::place`], wrapping around the image and clamped at the poles.
    #[inline(always)]
    fn read<S: Simd>(&self, s: S, (x, row): (f32, i32)) -> f32x4<S> {
        let w = self.img.w as usize;
        let right = x as usize;
        let part = x - right as f32;
        let left = if right == 0 { w - 1 } else { right - 1 };
        let right = if right >= w { 0 } else { right };
        let rows = self.rows[row as usize];
        let texel = |at: usize| f32x4::from_slice(s, &self.img.px[at]);
        let [top, bottom] = rows.at.map(|at| {
            let (a, b) = (texel(at + left), texel(at + right));
            a + (b - a) * part
        });
        top + (bottom - top) * rows.part
    }
}

impl Input<'_> {
    /// Radiance at sample `(i, j)`.
    fn sample(&self, [i, j]: [u32; 2]) -> [f32; 4] {
        match self {
            Self::Equirect(e) => {
                dispatch!(simd::level(), s => e.read(s, e.place(i as i32, j as i32)).into())
            }
            Self::Cube { faces, side } => {
                let [x, y, z] = octahedral::to_dir(sample_point(*side, [i, j]).map(|c| c as f32));
                let (ax, ay, az) = (x.abs(), y.abs(), z.abs());
                let (face, sc, tc, ma) = if ax >= ay && ax >= az {
                    if x > 0.0 {
                        (0, -z, -y, ax)
                    } else {
                        (1, z, -y, ax)
                    }
                } else if ay >= az {
                    if y > 0.0 {
                        (2, x, z, ay)
                    } else {
                        (3, x, -z, ay)
                    }
                } else if z > 0.0 {
                    (4, x, -y, az)
                } else {
                    (5, -x, -y, az)
                };
                let f = &faces[face];
                let s = 0.5 * (sc / ma + 1.0);
                let t = 0.5 * (tc / ma + 1.0);
                f.bilinear(s * f.w as f32 - 0.5, t * f.h as f32 - 0.5)
            }
        }
    }
}

/// Map point of sample `(i, j)` of the `side` by `side` a map averages.
fn sample_point(side: u32, at: [u32; 2]) -> [f64; 2] {
    at.map(|c| (f64::from(c) + 0.5) / f64::from(side))
}

/// $n \times n$ equal-area octahedral map; each texel averages $4 \times 4$ stratified samples.
fn octahedral_map(input: &Input, n: u32) -> Img {
    let mut map = Img::new(n, n);
    map.px
        .par_chunks_mut(n as usize)
        .enumerate()
        .for_each(|(y, row)| match input {
            Input::Equirect(e) => dispatch!(simd::level(), s => average_row(s, e, y, row)),
            Input::Cube { .. } => {
                for (x, p) in row.iter_mut().enumerate() {
                    let mut sum = [0.0f32; 4];
                    for at in samples(x as u32, y as u32) {
                        let v = input.sample(at);
                        for c in 0..4 {
                            sum[c] += v[c];
                        }
                    }
                    let k = 1.0 / (SUB * SUB) as f32;
                    *p = [sum[0] * k, sum[1] * k, sum[2] * k, 1.0];
                }
            }
        });
    map
}

/// The samples texel `(x, y)` of a map averages.
fn samples(x: u32, y: u32) -> impl Iterator<Item = [u32; 2]> {
    (0..SUB).flat_map(move |j| (0..SUB).map(move |i| [x * SUB + i, y * SUB + j]))
}

/// Row `y` of the map of `e`.
#[simd]
fn average_row<S: Simd>(s: S, e: &Equirect, y: usize, row: &mut [[f32; 4]]) {
    const TEXELS: usize = 64;
    const SUBS: usize = SUB as usize;
    let mut places = [[(0.0, 0); TEXELS * SUBS]; SUBS];
    for (b, block) in row.chunks_mut(TEXELS).enumerate() {
        for (j, places) in places.iter_mut().enumerate() {
            for (i, p) in places.iter_mut().enumerate() {
                *p = e.place(((b * TEXELS * SUBS) + i) as i32, (y * SUBS + j) as i32);
            }
        }
        for (x, p) in block.iter_mut().enumerate() {
            let mut sum = f32x4::splat(s, 0.0);
            for places in &places {
                for &at in &places[x * SUBS..][..SUBS] {
                    sum += e.read(s, at);
                }
            }
            (sum * (1.0 / (SUB * SUB) as f32)).store_slice(p);
            p[3] = 1.0;
        }
    }
}

/// Texel neighbors on the sphere: edges of the octahedral square fold onto themselves.
fn neighbors(n: u32, x: u32, y: u32) -> [(u32, u32); 4] {
    let flip = |v: u32| n - 1 - v;
    [
        if x == 0 { (0, flip(y)) } else { (x - 1, y) },
        if x == n - 1 {
            (n - 1, flip(y))
        } else {
            (x + 1, y)
        },
        if y == 0 { (flip(x), 0) } else { (x, y - 1) },
        if y == n - 1 {
            (flip(x), n - 1)
        } else {
            (x, y + 1)
        },
    ]
}

/// Moves the brightest connected regions over `threshold` into lights. Each region's texels
/// keep the mean of the background around it (never more than they held), and the light
/// takes the rest of their energy.
fn extract_lights(
    map: &mut Img,
    input: &Input,
    threshold: f32,
    max_lights: u8,
    luma: [f32; 3],
) -> Vec<ExtractedLight> {
    let n = map.w;
    let texel_sr = 4.0 * PI / (n as f32 * n as f32);
    let y_of = |p: &[f32; 4]| luma[0] * p[0] + luma[1] * p[1] + luma[2] * p[2];
    let bright: Vec<bool> = map.px.iter().map(|p| y_of(p) > threshold).collect();
    let mut region = vec![u32::MAX; map.px.len()];
    let mut regions: Vec<(f64, Vec<u32>)> = Vec::new();
    for start in 0..map.px.len() {
        if !bright[start] || region[start] != u32::MAX {
            continue;
        }
        let id = regions.len() as u32;
        let mut texels = vec![start as u32];
        region[start] = id;
        let mut i = 0;
        while i < texels.len() {
            let t = texels[i];
            for (nx, ny) in neighbors(n, t % n, t / n) {
                let k = (ny * n + nx) as usize;
                if bright[k] && region[k] == u32::MAX {
                    region[k] = id;
                    texels.push(k as u32);
                }
            }
            i += 1;
        }
        let energy = texels
            .iter()
            .map(|&t| f64::from(y_of(&map.px[t as usize])))
            .sum();
        regions.push((energy, texels));
    }
    let mut order: Vec<usize> = (0..regions.len()).collect();
    order.sort_by(|&a, &b| regions[b].0.total_cmp(&regions[a].0));
    order.truncate(usize::from(max_lights));
    order
        .into_iter()
        .map(|r| {
            let texels = &regions[r].1;
            // The background under the region: texels two steps outside it, past the
            // partly covered edge.
            let mut seen: HashSet<u32> = texels.iter().copied().collect();
            let step = |from: &[u32], seen: &mut HashSet<u32>| -> Vec<u32> {
                let mut out = Vec::new();
                for &t in from {
                    for (nx, ny) in neighbors(n, t % n, t / n) {
                        let k = ny * n + nx;
                        if seen.insert(k) {
                            out.push(k);
                        }
                    }
                }
                out
            };
            let ring1 = step(texels, &mut seen);
            let ring2 = step(&ring1, &mut seen);
            let mut fill = [0.0f64; 3];
            let mut ring = 0u32;
            for &k in if ring2.is_empty() { &ring1 } else { &ring2 } {
                if !bright[k as usize] {
                    for (f, v) in fill.iter_mut().zip(map.px[k as usize]) {
                        *f += f64::from(v);
                    }
                    ring += 1;
                }
            }
            let fill = fill.map(|f| (f / f64::from(ring.max(1))) as f32);
            let mut e = [0.0f64; 3];
            // The removed luminance and its sum of directions, at the samples the map averaged:
            // a texel's center would widen the spread by the texel's own footprint.
            let mut weight = 0.0f64;
            let mut centroid = [0.0f64; 3];
            for &t in texels {
                let p = &mut map.px[t as usize];
                let excess: [f32; 3] = std::array::from_fn(|c| (p[c] - fill[c]).max(0.0));
                for c in 0..3 {
                    p[c] -= excess[c];
                    e[c] += f64::from(excess[c] * texel_sr);
                }
                for at in samples(t % n, t / n) {
                    let v = input.sample(at);
                    let above: [f32; 4] = std::array::from_fn(|c| {
                        if c < 3 {
                            (v[c] - fill[c]).max(0.0)
                        } else {
                            0.0
                        }
                    });
                    let w = f64::from(y_of(&above));
                    let d = octahedral::to_dir_f64(sample_point(n * SUB, at));
                    weight += w;
                    for c in 0..3 {
                        centroid[c] += w * d[c];
                    }
                }
            }
            let len = centroid
                .iter()
                .map(|c| c * c)
                .sum::<f64>()
                .sqrt()
                .max(1e-30);
            // Over a uniform cap of radius r about its axis the mean of `cos` is
            // `(1 + cos r) / 2`, so the mean direction's length gives r for a disc of any size,
            // and the disc of equal second moment for a blurred or darkened one. Rounding takes
            // a region whose energy lies along one sample's direction just past 1.
            let cos = (2.0 * len / weight - 1.0).min(1.0);
            ExtractedLight {
                direction_to_light: centroid.map(|c| (c / len) as f32),
                illuminance: e.map(|v| v as f32),
                angular_radius: cos.acos() as f32,
                _pad: 0.0,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_level_averages_the_same_bits() {
        let px = (0..64 * 32).map(|i| [0, 1, 2, 3].map(|c| (i * (c + 3) % 101) as f32 * 0.37));
        let img = Img::of(64, 32, px.collect());
        let e = Equirect::new(&img, 80 * SUB);
        let rows = simd::levels().into_iter().map(|level| {
            let mut row = vec![[0.0; 4]; 80];
            dispatch!(level, s => average_row(s, &e, 17, &mut row));
            row.as_flattened()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        });
        let rows: Vec<_> = rows.collect();
        assert!(rows.iter().all(|r| *r == rows[0]));
    }

    /// Every sample of a map lands where its direction does in the image.
    #[test]
    fn samples_fall_where_their_directions_do() {
        let img = Img::new(64, 32);
        let side = 16 * SUB;
        let e = Equirect::new(&img, side);
        for (i, j) in (0..side).flat_map(|j| (0..side).map(move |i| (i, j))) {
            let [x, y, z] = octahedral::to_dir_f64(sample_point(side, [i, j]));
            let column = (x.atan2(-z) / consts::TAU + 0.5) * 64.0 + 0.5;
            let row = y.acos() / consts::PI * 32.0 - 0.5;
            let (at, rows) = e.place(i as i32, j as i32);
            // An azimuth of a half turn is either end of the image.
            let off = (f64::from(at) - column).abs();
            assert!(off.min(64.0 - off) < 1e-4, "({i}, {j}): {at} not {column}");
            let rows = e.rows[rows as usize];
            let clamped = |v: f64| v.clamp(0.0, 31.0) as usize * 64;
            assert_eq!(rows.at, [clamped(row.floor()), clamped(row.floor() + 1.0)]);
            assert!((f64::from(rows.part) - (row - row.floor())).abs() < 1e-6);
        }
    }
}
