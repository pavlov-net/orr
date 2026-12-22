//! A tile's relief: heights and slope moments, filtered from finer elevation.

use orr_math::{DVec2, DVec3, Vec3};
use rayon::prelude::*;

use crate::{Chart, Domain, GUTTER, MAP_TEXELS, TILE_TEXELS, Tile};

/// Elevation over part of a map, row by row from the north.
#[derive(Clone, Debug, PartialEq)]
pub struct Elevation {
    /// Texels across and down.
    pub size: [usize; 2],
    /// Heights above sea level, m; NaN where there is no ground.
    pub heights: Vec<f32>,
}

/// Relief over a square of texels, row by row from the north.
#[derive(Clone, Debug, PartialEq)]
pub struct Relief {
    /// Texels across and down.
    pub size: usize,
    /// The ground's mean height in each texel, m; NaN where most of the texel has none.
    pub heights: Vec<f32>,
    /// Each texel's mean slope toward the east and the north, and the mean of the squared
    /// slope's length, over the texel's ground.
    pub slopes: Vec<[f32; 3]>,
    /// The share of each texel with ground.
    pub cover: Vec<f32>,
}

/// Elevation texels a block of [`Relief::of_tile`] reads at a time, across.
const BLOCK: usize = 512;

// Sums over ground: height, slope east and north, squared slope, and how much ground.
type Sum = [f64; 5];

impl Relief {
    /// The relief of `tile` and its gutter, [`MAP_TEXELS`] across, from elevation `finer` levels
    /// below the tile's. `read` returns the elevation of a rectangle of the map, given as its
    /// west and north edges in domain units, its size in texels and the texel in units; it runs
    /// on several threads.
    ///
    /// Slopes are rises per meter of the world at sea level, from central differences at the
    /// elevation's texel, and are averaged to the tile's, so a normal is that of the mean slope
    /// and no height is filtered before its slope is taken.
    pub fn of_tile(
        domain: &Domain,
        chart: &impl Chart,
        tile: Tile,
        finer: u32,
        read: &(dyn Fn([i64; 2], [usize; 2], i64) -> Elevation + Sync),
    ) -> Self {
        let level = tile.level - finer;
        let step = 1i64 << level;
        let ratio = 1usize << finer;
        let size = MAP_TEXELS as usize;
        let [west, north, _] = tile.rect();
        let gutter = i64::from(GUTTER) << tile.level;
        let corner = [west - gutter, north - gutter];
        let block = (BLOCK / ratio).max(1);
        let blocks = size.div_ceil(block);
        let parts: Vec<Vec<Sum>> = (0..blocks * blocks)
            .into_par_iter()
            .map(|b| {
                let at = [b % blocks * block, b / blocks * block];
                let texels = at.map(|a| block.min(size - a));
                let fine = texels.map(|t| t * ratio);
                let from = [0, 1].map(|a| corner[a] + (at[a] * ratio) as i64 * step);
                // One texel more on every side, for the differences.
                let read = read(from.map(|f| f - step), fine.map(|f| f + 2), step);
                assert_eq!(read.size, fine.map(|f| f + 2), "the elevation asked for");
                let middle = [0, 1].map(|a| from[a] as f64 + 0.5 * (fine[a] as i64 * step) as f64);
                let metric = Metric::at(chart, domain.at(middle[0], middle[1]));
                let spacing = domain.texel(level);
                let mut sums = vec![[0.0; 5]; texels[0] * texels[1]];
                for y in 0..fine[1] {
                    for x in 0..fine[0] {
                        let Some((h, s)) = slope(&read, x + 1, y + 1, spacing) else {
                            continue;
                        };
                        let s = metric.slope(s);
                        let sum = &mut sums[y / ratio * texels[0] + x / ratio];
                        for (sum, v) in sum.iter_mut().zip([h, s.x, s.y, s.length_squared(), 1.0]) {
                            *sum += v;
                        }
                    }
                }
                sums
            })
            .collect();
        let whole = (ratio * ratio) as f64;
        Self::from_sums(
            size,
            |x, y| {
                let across = block.min(size - x / block * block);
                parts[y / block * blocks + x / block][y % block * across + x % block]
            },
            whole,
        )
    }

    fn from_sums(size: usize, sum: impl Fn(usize, usize) -> Sum, whole: f64) -> Self {
        let mut out = Self {
            size,
            heights: Vec::with_capacity(size * size),
            slopes: Vec::with_capacity(size * size),
            cover: Vec::with_capacity(size * size),
        };
        for y in 0..size {
            for x in 0..size {
                let [h, east, north, square, ground] = sum(x, y);
                let mean = |v: f64| {
                    if ground > 0.0 {
                        (v / ground) as f32
                    } else {
                        0.0
                    }
                };
                out.heights.push(if ground >= 0.5 * whole {
                    mean(h)
                } else {
                    f32::NAN
                });
                out.slopes.push([mean(east), mean(north), mean(square)]);
                out.cover.push((ground / whole) as f32);
            }
        }
        out
    }

    /// The height at texel `(x, y)`; NaN where most of it has no ground.
    pub fn height(&self, x: usize, y: usize) -> f32 {
        self.heights[y * self.size + x]
    }

    /// The relief and its mips down to one texel, each texel the mean over what it covers of the
    /// level above. A level's size is half the last one's, rounded down.
    pub fn mips(self) -> Vec<Self> {
        let mut out = vec![self];
        while let Some(last) = out.last()
            && last.size > 1
        {
            let next = last.half();
            out.push(next);
        }
        out
    }

    fn half(&self) -> Self {
        let size = self.size / 2;
        // Per texel, the texels above that it covers along an axis, with their shares: two, or
        // where the size above is odd, parts of three.
        let span = self.size as f64 / size as f64;
        let covered: Vec<Vec<(usize, f64)>> = (0..size)
            .map(|i| {
                let (from, to) = (i as f64 * span, (i + 1) as f64 * span);
                (from as usize..(to.ceil() as usize).min(self.size))
                    .map(|j| (j, (to.min((j + 1) as f64) - from.max(j as f64)) / span))
                    .collect()
            })
            .collect();
        Self::from_sums(
            size,
            |x, y| {
                let mut sum = [0.0; 5];
                for &(j, v) in &covered[y] {
                    for &(i, u) in &covered[x] {
                        let t = j * self.size + i;
                        let ground = u * v * f64::from(self.cover[t]);
                        let [east, north, square] = self.slopes[t].map(f64::from);
                        let h = f64::from(self.heights[t]);
                        let h = if h.is_nan() { 0.0 } else { h };
                        for (sum, v) in sum.iter_mut().zip([h, east, north, square, 1.0]) {
                            *sum += ground * v;
                        }
                    }
                }
                sum
            },
            1.0,
        )
    }

    /// The tangent-space normal of texel `t`'s mean slope: x east, y north.
    pub fn normal(&self, t: usize) -> Vec3 {
        let [east, north, _] = self.slopes[t];
        Vec3::new(-east, -north, 1.0).normalize()
    }

    /// The variance of the slopes in texel `t` about their mean, east's plus north's.
    pub fn variance(&self, t: usize) -> f32 {
        let [east, north, square] = self.slopes[t];
        (square - east * east - north * north).max(0.0)
    }

    /// The specular roughness of texel `t` for ground of roughness `r`: a GGX lobe of roughness
    /// $r$ has slope variance $r^4$ over both axes, and the slopes the texel averages add
    /// [theirs](Self::variance).
    pub fn roughness(&self, t: usize, r: f32) -> f32 {
        (r.powi(4) + self.variance(t)).sqrt().sqrt().min(1.0)
    }
}

/// The height of texel `(x, y)` of `e` and its rise per meter of the map toward the east and the
/// north; `None` without ground. Beside ground's edge the difference is one-sided.
fn slope(e: &Elevation, x: usize, y: usize, spacing: f64) -> Option<(f64, DVec2)> {
    let at = |x: usize, y: usize| f64::from(e.heights[y * e.size[0] + x]);
    let h = at(x, y);
    if h.is_nan() {
        return None;
    }
    let rise = |back: f64, ahead: f64| {
        let steps = f64::from(u8::from(!back.is_nan()) + u8::from(!ahead.is_nan()));
        if steps == 0.0 {
            return 0.0;
        }
        let or = |v: f64| if v.is_nan() { h } else { v };
        (or(ahead) - or(back)) / (steps * spacing)
    };
    Some((
        h,
        DVec2::new(
            rise(at(x - 1, y), at(x + 1, y)),
            rise(at(x, y + 1), at(x, y - 1)),
        ),
    ))
}

/// How the map stretches about a point: the world's steps per meter of the map toward the east
/// and the north, in the frame of a tangent along the first and the zenith.
struct Metric {
    east: f64,
    north: DVec2,
}

impl Metric {
    fn at(chart: &impl Chart, at: DVec2) -> Self {
        // Wide enough that rounding a position at the planet's size leaves no trace, and narrow
        // enough that the map doesn't bend.
        const STEP: f64 = 64.0;
        let [x, y] = [DVec2::X, DVec2::Y].map(|d| {
            let step = chart.position(at + d * STEP, 0.0) - chart.position(at - d * STEP, 0.0);
            step / (2.0 * STEP)
        });
        let up = chart.up(chart.position(at, 0.0));
        let tangent = x.normalize();
        let bitangent: DVec3 = up.cross(tangent);
        Self {
            east: x.length(),
            north: DVec2::new(y.dot(tangent), y.dot(bitangent)),
        }
    }

    /// The world's slope along the tangent and across it, of a rise per meter of the map.
    fn slope(&self, map: DVec2) -> DVec2 {
        let along = map.x / self.east;
        DVec2::new(along, (map.y - along * self.north.x) / self.north.y)
    }
}

/// Where texel corner `i` of a tile's maps lies in 0..1.
pub(crate) fn map_uv(i: f64) -> f32 {
    ((i + f64::from(GUTTER)) / f64::from(MAP_TEXELS)) as f32
}

const _: () = assert!(TILE_TEXELS.is_power_of_two());

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{Ball, domain, hill};

    // The hill's elevation, sampled at texel centers.
    fn read(from: [i64; 2], size: [usize; 2], texel: i64) -> Elevation {
        let d = domain();
        let center = |a: i64, i: usize| a as f64 + (i as f64 + 0.5) * texel as f64;
        let heights = (0..size[1])
            .flat_map(|j| (0..size[0]).map(move |i| [i, j]))
            .map(|[i, j]| hill(d.at(center(from[0], i), center(from[1], j))) as f32)
            .collect();
        Elevation { size, heights }
    }

    #[test]
    fn normals_and_variance_match_the_surface_itself() {
        // The normal of the terrain in the world, from positions a step apart, in the tangent
        // frame of a map stretched by 1/cos(latitude), as a mercator map is.
        let d = domain();
        let tile = Tile {
            level: 3,
            x: 1,
            y: 1,
        };
        let r = Relief::of_tile(&d, &Ball, tile, 2, &read);
        let [west, north, _] = tile.rect();
        let texel = 1 << tile.level;
        let mut steepest = 0.0f32;
        for (x, y) in [(20, 30), (200, 41), (333, 470), (512, 256), (90, 530)] {
            let sub = 32;
            let mut mean = DVec2::ZERO;
            let mut square = 0.0;
            for j in 0..sub {
                for i in 0..sub {
                    let p = |a: i64, t: usize, i: i32| {
                        (a + (t as i64 - i64::from(GUTTER)) * texel) as f64
                            + (f64::from(i) + 0.5) / f64::from(sub) * texel as f64
                    };
                    let at = d.at(p(west, x, i), p(north, y, j));
                    let point = |o: DVec2| Ball.position(at + o, hill(at + o));
                    let e = 0.5;
                    let n = (point(DVec2::X * e) - point(DVec2::X * -e))
                        .cross(point(DVec2::Y * e) - point(DVec2::Y * -e))
                        .normalize();
                    let up = Ball.up(Ball.position(at, 0.0));
                    let ahead = Ball.position(at + DVec2::X, 0.0) - Ball.position(at, 0.0);
                    let t = (ahead - up * ahead.dot(up)).normalize();
                    let s = DVec2::new(-n.dot(t), -n.dot(up.cross(t))) / n.dot(up);
                    mean += s / f64::from(sub * sub);
                    square += s.length_squared() / f64::from(sub * sub);
                }
            }
            let t = y * r.size + x;
            let want = DVec3::new(-mean.x, -mean.y, 1.0).normalize().as_vec3();
            let angle = r.normal(t).angle_between(want).to_degrees();
            assert!(
                angle < 0.1,
                "({x}, {y}): {} is {angle} deg from {want}",
                r.normal(t)
            );
            let variance = (square - mean.length_squared()) as f32;
            assert!(
                (r.variance(t) - variance).abs() < 0.1 * variance + 1e-5,
                "({x}, {y}): variance {} is not {variance}",
                r.variance(t)
            );
            steepest = steepest.max(mean.length() as f32);
        }
        assert!(steepest > 0.2, "the hill is steep somewhere: {steepest}");
    }

    #[test]
    fn mips_keep_the_moments_over_ground() {
        let shore = |from: [i64; 2], size: [usize; 2], texel: i64| {
            let mut e = read(from, size, texel);
            for (i, h) in e.heights.iter_mut().enumerate() {
                // Ground west of a slanted shore.
                let x = from[0] + (i % size[0]) as i64 * texel;
                let y = from[1] + (i / size[0]) as i64 * texel;
                if x + y / 3 > 9000 {
                    *h = f32::NAN;
                }
            }
            e
        };
        let tile = Tile {
            level: 3,
            x: 1,
            y: 1,
        };
        let mips = Relief::of_tile(&domain(), &Ball, tile, 1, &shore).mips();
        assert_eq!(mips.len(), 10);
        let total = |r: &Relief| {
            let mut sum = [0.0f64; 4];
            for (s, &c) in r.slopes.iter().zip(&r.cover) {
                let c = f64::from(c) / (r.size * r.size) as f64;
                sum[0] += c;
                for (sum, &s) in sum[1..].iter_mut().zip(s) {
                    *sum += c * f64::from(s);
                }
            }
            sum
        };
        let first = total(&mips[0]);
        assert!(first[0] > 0.1 && first[0] < 0.9);
        for m in &mips[1..] {
            for (a, b) in total(m).into_iter().zip(first) {
                assert!((a - b).abs() < 1e-5, "{}: {a} is not {b}", m.size);
            }
        }
    }
}
