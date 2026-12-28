//! What a layer's heights amount to.

use orr_shaders::bytemuck::{Pod, Zeroable};

use crate::{Error, Result};

/// Squares along a texture that [`Relief::scale`] compares.
const SQUARES: usize = 128;
/// The least z of a normal: an 8-bit map can't tell a steeper one.
const LEAST_Z: f64 = 1.0 / 128.0;

/// What the heights in a layer's displacement texture amount to. The layer's own, whatever its
/// material makes of the texture on a mesh. Plain data, for an application to measure when it cooks
/// and keep beside the texture.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
#[bytemuck(crate = "orr_shaders::bytemuck")]
pub struct Relief {
    /// m: how far 1 in the texture stands over 0.
    pub scale: f32,
    /// The texture's mean, 0 to 1.
    pub mean: f32,
    /// m: how high the mean stands over the land: 0 for a layer that lies on it, as gravel does, more
    /// for one that lies over it, as snow does.
    pub rise: f32,
    /// m: the standard deviation of the heights.
    pub spread: f32,
    /// m: how wide what makes up the heights is, such as stones.
    pub grain: f32,
}

impl Relief {
    pub(super) fn check(&self) -> Result<()> {
        let sizes = [self.scale, self.spread, self.grain];
        if !(sizes.iter().all(|v| v.is_finite() && *v >= 0.0)
            && self.grain > 0.0
            && (0.0..=1.0).contains(&self.mean)
            && self.rise.is_finite())
        {
            return Err(Error::Input(
                "a relief's grain is above 0, its scale and spread 0 or more, its mean 0 to 1",
            ));
        }
        Ok(())
    }

    /// m: how high 0 in the texture stands over the land.
    pub(super) fn lowest(&self) -> f32 {
        self.rise - self.scale * self.mean
    }

    /// How high the heights of a texture stand, in m, by its normal map: the `scale` for
    /// [`measure`](Self::measure) with which their slopes are the map's. A height map says what is
    /// high and low but not how high, and relief that is too deep for its normal map folds over
    /// itself where triangles draw it.
    ///
    /// `heights` are rows of `across` texels from 0 to 1, where one repeat is `size` m wide, and
    /// `normals` the x and y of the map's normals there, -1 to 1, whichever way its y points.
    ///
    /// # Panics
    ///
    /// If there are not as many normals as heights.
    pub fn scale(heights: &[f32], normals: &[[f32; 2]], across: usize, size: f32) -> f32 {
        assert_eq!(heights.len(), normals.len(), "the texels of both maps");
        // Over squares, as single texels of either map are mostly rounding and compression.
        let wide = (across / SQUARES).max(1);
        let columns = across / wide;
        let rows = heights.len() / across / wide;
        let mean = |f: &dyn Fn(usize) -> f64, x: usize, y: usize| {
            let texels = (0..wide)
                .flat_map(|j| (0..wide).map(move |i| (y * wide + j) * across + x * wide + i));
            texels.map(f).sum::<f64>() / (wide * wide) as f64
        };
        let grid = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
            (0..rows * columns)
                .map(|i| mean(f, i % columns, i / columns))
                .collect()
        };
        let heights = grid(&|i| f64::from(heights[i]));
        let slopes = grid(&|i| {
            let [x, y] = normals[i].map(f64::from);
            -x / (1.0 - x * x - y * y).max(LEAST_Z * LEAST_Z).sqrt()
        });
        let level = slopes.iter().sum::<f64>() / slopes.len() as f64;
        let step = 2.0 * f64::from(size) * wide as f64 / across as f64;
        // The least squares of the map's slopes less the scaled heights'.
        let (mut both, mut own) = (0.0, 0.0);
        for (i, slope) in slopes.iter().enumerate() {
            let (x, row) = (i % columns, i / columns * columns);
            let rise = (heights[row + (x + 1) % columns]
                - heights[row + (x + columns - 1) % columns])
                / step;
            both += rise * (slope - level);
            own += rise * rise;
        }
        if own > 0.0 {
            (both / own).max(0.0) as f32
        } else {
            0.0
        }
    }

    /// Measures `heights`, rows of `across` texels of a texture that repeats, from 0 for its lowest
    /// to 1 for its highest point, where one repeat is `size` m wide and 1 stands `scale` m over 0.
    pub fn measure(heights: &[f32], across: usize, size: f32, scale: f32) -> Self {
        let texel = size / across as f32;
        let variance = |v: &[f64]| {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let off = v.iter().map(|h| (h - mean).powi(2)).sum::<f64>();
            (mean, off / v.len() as f64)
        };
        let mut level: Vec<f64> = heights.iter().map(|&h| f64::from(h)).collect();
        let (mean, whole) = variance(&level);
        // How wide squares are over which averaging takes half of the variance, between the two
        // powers of two of a texel where it does.
        let mut wide = across;
        let mut kept = 1.0;
        let mut step = 1.0;
        let grain = loop {
            if wide < 2 || level.len() / wide < 2 || whole == 0.0 {
                break step;
            }
            let half = wide / 2;
            level = (0..level.len() / wide / 2 * half)
                .map(|i| {
                    let (x, y) = (2 * (i % half), 2 * (i / half));
                    let at = |x: usize, y: usize| level[y * wide + x];
                    0.25 * (at(x, y) + at(x + 1, y) + at(x, y + 1) + at(x + 1, y + 1))
                })
                .collect();
            wide = half;
            let now = variance(&level).1 / whole;
            if now < 0.5 {
                break step * 2.0_f64.powf((kept - 0.5) / (kept - now));
            }
            kept = now;
            step *= 2.0;
        };
        Self {
            scale,
            mean: mean as f32,
            rise: 0.0,
            spread: scale * whole.sqrt() as f32,
            grain: texel * grain as f32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bumps whose normals are known have their own height, whichever way y points and however the
    /// texture is cut into texels.
    #[test]
    fn bumps_are_as_high_as_their_normals_say() {
        let (size, high) = (3.0_f32, 0.12_f32);
        for across in [256, 1024] {
            let (mut heights, mut normals) = (Vec::new(), Vec::new());
            for i in 0..across * across {
                let at = |k: usize| std::f32::consts::TAU * (k as f32 + 0.5) / across as f32;
                let (u, v) = (3.0 * at(i % across), 2.0 * at(i / across));
                heights.push(0.5 + 0.25 * (u.sin() + v.cos()));
                let per_m = std::f32::consts::TAU / size;
                let slope = [
                    0.25 * high * 3.0 * per_m * u.cos(),
                    -0.25 * high * 2.0 * per_m * v.sin(),
                ];
                let z = 1.0 / (1.0 + slope[0] * slope[0] + slope[1] * slope[1]).sqrt();
                normals.push([-slope[0] * z, -slope[1] * z]);
            }
            let scale = Relief::scale(&heights, &normals, across, size);
            assert!(
                (scale / high - 1.0).abs() < 0.01,
                "{scale} m at {across} texels"
            );
        }
    }

    /// A checkerboard of flat squares loses half its variance to averages about as wide as its
    /// squares, whatever its texels are.
    #[test]
    fn a_checkerboard_has_the_grain_of_its_squares() {
        for (across, square) in [(256, 8), (512, 16), (256, 32)] {
            let heights: Vec<f32> = (0..across * across)
                .map(|i| ((i % across / square + i / across / square) % 2) as f32)
                .collect();
            let size = 4.0;
            let r = Relief::measure(&heights, across, size, 0.2);
            assert!(
                (r.lowest() + 0.1).abs() < 1e-6 && (r.spread - 0.1).abs() < 1e-6,
                "{r:?}"
            );
            let wide = size * square as f32 / across as f32;
            assert!(
                r.grain > wide && r.grain < 2.0 * wide,
                "{} of {wide}",
                r.grain
            );
        }
    }
}
