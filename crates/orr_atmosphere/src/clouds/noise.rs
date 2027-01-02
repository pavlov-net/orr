//! Tiling noise and its mips.

use crate::parallel::parallel;
use crate::shaders::clouds::{NOISE_CELLS, NOISE_MIPS, NOISE_SIZE, WARP_SIZE};

const SIZE: usize = NOISE_SIZE as usize;
const OCTAVES: u32 = 4;
/// Each octave's weight over the one before: that of a field whose spectrum falls as $k^{-5/3}$.
const GAIN: f32 = 0.794;

/// The mips of a tile, each texel billows and plain noise, both a standard normal variable in the
/// first mip, and the variance each mip keeps.
pub(crate) struct Noise {
    pub(crate) mips: Vec<Vec<[f32; 2]>>,
    pub(crate) kept: [f32; NOISE_MIPS as usize],
    /// Uniform offsets in RGB, one texel per lattice point.
    pub(crate) warp: Vec<u8>,
}

pub(crate) fn hash(x: u32, y: u32, z: u32, seed: u32) -> [u32; 3] {
    let mix = |mut v: u32| {
        v = (v ^ (v >> 16)).wrapping_mul(0x7feb_352d);
        v = (v ^ (v >> 15)).wrapping_mul(0x846c_a68b);
        v ^ (v >> 16)
    };
    let h = mix(x ^ mix(y ^ mix(z ^ mix(seed))));
    [h, mix(h ^ 0x9e37_79b9), mix(h ^ 0x85eb_ca6b)]
}

fn unit(h: u32) -> f32 {
    (h >> 8) as f32 / 16_777_216.0
}

/// Gradient noise at `p` in lattice cells, repeating every `period`.
fn gradient(p: [f32; 3], period: u32, seed: u32) -> f32 {
    let cell = p.map(|v| v.floor() as u32);
    let f = [0, 1, 2].map(|i| p[i] - cell[i] as f32);
    let w = f.map(|t| t * t * t * (t * (t * 6.0 - 15.0) + 10.0));
    let mut sum = 0.0;
    for corner in 0..8u32 {
        let o = [corner & 1, (corner >> 1) & 1, corner >> 2];
        let c = [0, 1, 2].map(|i| (cell[i] + o[i]) % period);
        let h = hash(c[0], c[1], c[2], seed);
        let z = 2.0 * unit(h[0]) - 1.0;
        let (sin, cos) = (std::f32::consts::TAU * unit(h[1])).sin_cos();
        let s = (1.0 - z * z).max(0.0).sqrt();
        let g = [s * cos, s * sin, z];
        let mut weight = 1.0;
        let mut dot = 0.0;
        for i in 0..3 {
            weight *= if o[i] == 1 { w[i] } else { 1.0 - w[i] };
            dot += g[i] * (f[i] - o[i] as f32);
        }
        sum += weight * dot;
    }
    sum
}

/// How near `p`, in cells, is to the nearest of one point per cell, repeating every `period`: 1 at
/// the point, falling to about 0 between them.
fn billow(p: [f32; 3], period: u32, seed: u32) -> f32 {
    let cell = p.map(|v| v.floor() as i32);
    let mut nearest = f32::MAX;
    for i in 0..27 {
        let o = [i % 3 - 1, i / 3 % 3 - 1, i / 9 - 1];
        let at = [0, 1, 2].map(|k| cell[k] + o[k]);
        let c = at.map(|v| v.rem_euclid(period as i32) as u32);
        let h = hash(c[0], c[1], c[2], seed);
        let d: f32 = (0..3)
            .map(|k| (at[k] as f32 + unit(h[k]) - p[k]).powi(2))
            .sum();
        nearest = nearest.min(d);
    }
    1.0 - nearest.sqrt()
}

/// Maps channel `k` of `texels`, keeping its order, to a standard normal distribution: the clouds
/// count noise too fine to see by that distribution.
fn make_normal(texels: &mut [[f32; 2]], k: usize) {
    const STEP: f64 = 1e-4;
    let mut order: Vec<u32> = (0..texels.len() as u32).collect();
    order.sort_unstable_by(|&a, &b| texels[a as usize][k].total_cmp(&texels[b as usize][k]));
    let (mut x, mut below) = (-7.0, 0.0);
    for (rank, &i) in order.iter().enumerate() {
        let share = (rank as f64 + 0.5) / texels.len() as f64;
        while below < share && x < 7.0 {
            let middle = x + 0.5 * STEP;
            below += STEP * (-0.5 * middle * middle).exp() / std::f64::consts::TAU.sqrt();
            x += STEP;
        }
        texels[i as usize][k] = x as f32;
    }
}

impl Noise {
    pub(crate) fn new() -> Self {
        let slices = parallel(SIZE, |z| {
            let mut slice = Vec::with_capacity(SIZE * SIZE);
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let mut v = [0.0; 2];
                    let mut weight = 1.0;
                    for o in 0..OCTAVES {
                        let period = NOISE_CELLS << o;
                        let p = [x, y, z].map(|c| (c as f32 + 0.5) * period as f32 / SIZE as f32);
                        v[0] += weight * billow(p, period, 17 + o);
                        v[1] += weight * gradient(p, period, 61 + o);
                        weight *= GAIN;
                    }
                    slice.push(v);
                }
            }
            slice
        });
        let mut first = slices.concat();
        for k in 0..2 {
            make_normal(&mut first, k);
        }
        let mut mips = vec![first];
        while mips.len() < NOISE_MIPS as usize {
            let above = &mips[mips.len() - 1];
            let from = SIZE >> (mips.len() - 1);
            let side = from / 2;
            let mut mip = Vec::with_capacity(side * side * side);
            for i in 0..side * side * side {
                let [x, y, z] = [i % side, i / side % side, i / side / side].map(|c| 2 * c);
                let mut v = [0.0; 2];
                for o in 0..8 {
                    let t =
                        above[((z + (o >> 2)) * from + y + ((o >> 1) & 1)) * from + x + (o & 1)];
                    v[0] += t[0] / 8.0;
                    v[1] += t[1] / 8.0;
                }
                mip.push(v);
            }
            mips.push(mip);
        }
        let kept = std::array::from_fn(|m| {
            let mip = &mips[m];
            mip.iter()
                .map(|v| 0.5 * (v[0] * v[0] + v[1] * v[1]))
                .sum::<f32>()
                / mip.len() as f32
        });
        let warp = (0..WARP_SIZE.pow(3))
            .flat_map(|i| hash(i, 0, 0, 97)[0].to_le_bytes())
            .collect();
        Self { mips, kept, warp }
    }
}
