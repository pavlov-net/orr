//! Sub-pixel jitter: temporal reconstruction's Halton(2, 3) sequence long enough for the upscale
//! factor and the texture LOD bias that goes with rendering below the output, and the endless
//! seeded sequence of a view no upscaler jitters.

/// Number of jitter phases before the sequence repeats: 32, or
/// $\lceil 8 \cdot \mathit{scale}^2 \rceil$ when that is larger, where `scale` is output width over
/// render width.
pub fn jitter_phases(render: [u32; 2], output: [u32; 2]) -> u32 {
    let scale = f64::from(output[0]) / f64::from(render[0]);
    32u32.max((8.0 * scale * scale).ceil() as u32)
}

/// The jitter offset for `frame`, in render pixels, each axis in [-0.5, 0.5): Halton(2, 3)
/// at index `frame % phases + 1`, minus 0.5, with `phases` from [`jitter_phases`].
///
/// The offset is the negative of the sample offset: the projection places each pixel's
/// sample at the pixel center minus this value on both axes, with y pointing down.
pub fn jitter(frame: u64, phases: u32) -> [f32; 2] {
    let i = (frame % u64::from(phases)) as u32 + 1;
    [halton(i, 2) - 0.5, halton(i, 3) - 0.5]
}

/// The jitter offset of sample `index` of sample set `seed`, in render pixels, each axis strictly
/// inside (-0.5, 0.5) on 128 steps, for a view no upscaler jitters: its samples average to a
/// 1-pixel box filter, to within 1/256 of a pixel's area at an edge. The R2 sequence (Roberts
/// 2018) covers the pixel evenly over consecutive samples, and a shift by a hash of the seed
/// (Cranley and Patterson 1976) gives each seed its own draw of the steps.
pub fn pixel_jitter(seed: u32, index: u32) -> [f32; 2] {
    // The plastic number, whose powers' inverses step R2.
    const PLASTIC: f64 = 1.324_717_957_244_746;
    let mix = |mut h: u32| {
        h ^= h >> 16;
        h = h.wrapping_mul(0x7FEB_352D);
        h ^= h >> 15;
        h = h.wrapping_mul(0x846C_A68B);
        h ^ (h >> 16)
    };
    let a = mix(seed ^ 0x6A09_E667);
    let shift = [a, mix(a)].map(|h| f64::from(h) / 4_294_967_296.0);
    let step = [1.0 / PLASTIC, 1.0 / (PLASTIC * PLASTIC)];
    // The middle of one of 128 steps across the pixel, an odd multiple of 1/256: a corner on a
    // pixel corner then lands on the raster's 1/256-pixel snap grid and stays 1/256 from every
    // sample, a margin traced rays keep far past 4K, so edges set on pixel edges never tie.
    let unit = |x: f64| ((x.fract() * 128.0).floor() + 0.5) / 128.0;
    std::array::from_fn(|k| (unit(f64::from(index) * step[k] + shift[k]) - 0.5) as f32)
}

/// Texture LOD bias for rendering at `render` into `output`: `log2(render / output) - 1`.
pub fn mip_bias(render: [u32; 2], output: [u32; 2]) -> f32 {
    (f64::from(render[0]) / f64::from(output[0])).log2() as f32 - 1.0
}

fn halton(mut i: u32, base: u32) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_cycle_covers_the_pixel_evenly() {
        let phases = super::jitter_phases([1920, 1080], [3840, 2160]);
        let cycle: Vec<[f32; 2]> = (0..u64::from(phases))
            .map(|f| super::jitter(f, phases))
            .collect();
        assert!(cycle.iter().flatten().all(|v| (-0.5..0.5).contains(v)));
        for axis in 0..2 {
            let mean = cycle.iter().map(|j| j[axis]).sum::<f32>() / phases as f32;
            assert!(mean.abs() < 0.05, "axis {axis} mean {mean}");
        }
        assert_eq!(super::jitter(u64::from(phases), phases), cycle[0]);
    }

    /// Each seed's jitter fills the pixel's $8 \times 8$ cells evenly within six samples over 4096
    /// samples, as a low-discrepancy sequence does and the same count of independent uniform
    /// points ($64 \pm 8$ per cell) would not; seeds draw different points.
    #[test]
    fn pixel_jitter_covers_the_pixel_evenly_for_each_seed() {
        const N: u32 = 4096;
        for seed in [0, 1, 2, 0xDEAD_BEEF] {
            let mut cells = [0u32; 64];
            for i in 0..N {
                let j = super::pixel_jitter(seed, i);
                // Each axis sits mid-step on a 128-step grid across the pixel.
                let mid_step =
                    |v: f32| (-0.5..0.5).contains(&v) && ((v + 0.5) * 256.0) % 2.0 == 1.0;
                assert!(j.iter().all(|&v| mid_step(v)), "{j:?}");
                let [x, y] = j.map(|v| ((v + 0.5) * 8.0) as usize);
                cells[y * 8 + x] += 1;
            }
            let (lo, hi) = (cells.iter().min().unwrap(), cells.iter().max().unwrap());
            assert!(
                *lo >= 58 && *hi <= 70,
                "seed {seed}: cells hold {lo} to {hi} samples"
            );
        }
        assert_ne!(super::pixel_jitter(1, 0), super::pixel_jitter(2, 0));
    }
}
