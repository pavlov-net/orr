//! The quadtree of tiles over a map, and the tiles a view needs.

use std::ops::RangeInclusive;

use orr_math::{DQuat, DVec2, DVec3};

use super::{Map, TILE_TEXELS};

/// A square of a [`Domain`]. Its texels are $2^{\mathit{level}}$ of the domain's units wide.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Tile {
    /// Doublings of the texel from the domain's unit.
    pub level: u32,
    /// Tiles of this level to the west.
    pub x: u32,
    /// Tiles of this level to the north.
    pub y: u32,
}

impl Tile {
    /// The tile of the level above that holds this one.
    pub(crate) fn parent(self) -> Self {
        Self {
            level: self.level + 1,
            x: self.x / 2,
            y: self.y / 2,
        }
    }

    /// The four tiles of the level below that cover this one.
    fn children(self) -> [Tile; 4] {
        [[0, 0], [1, 0], [0, 1], [1, 1]].map(|[i, j]| Tile {
            level: self.level - 1,
            x: 2 * self.x + i,
            y: 2 * self.y + j,
        })
    }

    /// The tile's west and north edges and its width, in units.
    pub fn rect(self) -> [i64; 3] {
        let size = i64::from(TILE_TEXELS) << self.level;
        [i64::from(self.x) * size, i64::from(self.y) * size, size]
    }
}

/// A square of the map that the tree's root tile covers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Domain {
    /// Its northwest corner on the map.
    pub origin: DVec2,
    /// The texel of level 0, m.
    pub unit: f64,
    /// The root tile's level.
    pub root: u32,
}

/// A camera and the pixels it draws.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Where it is in the world.
    pub eye: DVec3,
    /// From view space, x right, y up and -z forward, to the world.
    pub rotation: DQuat,
    /// The vertical field of view, radians.
    pub fov_y: f64,
    /// Pixels across and down.
    pub extent: [u32; 2],
}

impl View {
    /// The tangents of half the field of view across and down.
    fn half(&self) -> DVec2 {
        let y = (0.5 * self.fov_y).tan();
        DVec2::new(y * self.aspect(), y)
    }

    fn aspect(&self) -> f64 {
        f64::from(self.extent[0]) / f64::from(self.extent[1])
    }

    /// The width of a pixel at world point `p`, in m across the ray to it, along the direction
    /// where the pixel is narrowest; `None` out of view.
    pub fn pixel(&self, p: DVec3) -> Option<f64> {
        let v = self.rotation.inverse() * (p - self.eye);
        let half = self.half();
        let depth = -v.z;
        (depth > 0.0 && v.x.abs() <= half.x * depth && v.y.abs() <= half.y * depth)
            .then(|| self.width(depth, v.length()))
    }

    // A pixel is a square of the image plane. Seen along a ray at angle a from the axis, it is
    // cos(a) as wide away from the axis as around it.
    fn width(&self, depth: f64, distance: f64) -> f64 {
        2.0 * self.half().y / f64::from(self.extent[1]) * depth * (depth / distance)
    }

    /// At most the narrowest pixel, as [`Self::pixel`] measures it, over the ball about `p`; and
    /// whether the ball may be in view.
    fn ball(&self, p: DVec3, radius: f64) -> (f64, bool) {
        let v = self.rotation.inverse() * (p - self.eye);
        let half = self.half();
        // Behind a side plane by more than the radius.
        let outside = |along: f64, half: f64| (along.abs() + half * v.z) / half.hypot(1.0) > radius;
        let seen = v.z < radius && !outside(v.x, half.x) && !outside(v.y, half.y);
        let near = v.length() - radius;
        if near <= 0.0 {
            return (0.0, true);
        }
        let axis = (-v.z / v.length()).clamp(-1.0, 1.0).acos();
        let corner = half.length().atan();
        let angle = (axis + (radius / v.length()).asin()).min(corner);
        let depth = near * angle.cos();
        (self.width(depth, near), seen)
    }
}

impl Domain {
    /// Map point `(x, y)` units east and south of the origin.
    pub fn at(&self, x: f64, y: f64) -> DVec2 {
        self.origin + DVec2::new(x, -y) * self.unit
    }

    /// The width of a texel of `level`, m.
    pub fn texel(&self, level: u32) -> f64 {
        self.unit * f64::from(1u32 << level)
    }

    /// Tiles that cover the domain where `land` says a tile may hold terrain, each at the finest
    /// level its land allows, for ground that holds all of its detail and is drawn from any view.
    pub fn finest(&self, land: &dyn Fn(Tile) -> Option<TileLand>) -> Vec<Tile> {
        let mut out = Vec::new();
        let mut stack = vec![Tile {
            level: self.root,
            x: 0,
            y: 0,
        }];
        while let Some(tile) = stack.pop() {
            match land(tile) {
                Some(land) if tile.level > *land.levels.start() => stack.extend(tile.children()),
                Some(_) => out.push(tile),
                None => {}
            }
        }
        out.sort_unstable();
        out
    }

    /// Tiles that cover the domain where `land` says a tile may hold terrain, each at the
    /// coarsest level that `options` and its land allow in every one of `views`. A tile with
    /// ground in part of it only, such as one around a hole, is cut down to the ground by land
    /// whose levels are finer than the tile.
    pub fn select(
        &self,
        map: &impl Map,
        views: &[View],
        options: &Selection,
        land: &dyn Fn(Tile) -> Option<TileLand>,
    ) -> Vec<Tile> {
        let mut out = Vec::new();
        let mut stack = vec![Tile {
            level: self.root,
            x: 0,
            y: 0,
        }];
        while let Some(tile) = stack.pop() {
            let Some(land) = land(tile) else {
                continue;
            };
            let (low, high) = land.heights.into_inner();
            let height = 0.5 * (low + high);
            let [x, y, size] = tile.rect().map(|v| v as f64);
            let middle = map.position(self.at(x + 0.5 * size, y + 0.5 * size), height);
            let radius = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]
                .map(|[i, j]| {
                    let corner = self.at(x + i * size, y + j * size);
                    map.position(corner, height).distance(middle)
                })
                .into_iter()
                .fold(0.0, f64::max)
                + 0.5 * (high - low);
            let widest = views
                .iter()
                .map(|view| {
                    let (pixel, seen) = view.ball(middle, radius);
                    let seen = seen && !below_horizon(map, view.eye, middle, radius, high);
                    pixel / options.texels_per_pixel * if seen { 1.0 } else { options.unseen }
                })
                .fold(f64::INFINITY, f64::min);
            let (finest, coarsest) = land.levels.into_inner();
            if tile.level > coarsest
                || tile.level > options.finest.max(finest) && self.texel(tile.level) > widest
            {
                stack.extend(tile.children());
            } else {
                out.push(tile);
            }
        }
        out.sort_unstable();
        out
    }
}

/// The terrain a tile may hold.
#[derive(Clone, Debug, PartialEq)]
pub struct TileLand {
    /// The levels its tiles may have, from the finest that its elevation is worth.
    pub levels: RangeInclusive<u32>,
    /// What its heights lie between, m above sea level.
    pub heights: RangeInclusive<f64>,
}

/// How [`Domain::select`] picks tiles.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Selection {
    /// Texels across a pixel, at least: 1 makes no texel wider than the pixel it lies in.
    pub texels_per_pixel: f64,
    /// The finest level.
    pub finest: u32,
    /// How much wider texels may be out of view, where ground can still cast shadows into it.
    pub unseen: f64,
}

/// Whether the planet hides all of the ball about `p`, which holds terrain up to `peak`.
fn below_horizon(map: &impl Map, eye: DVec3, p: DVec3, radius: f64, peak: f64) -> bool {
    let from = eye - map.center();
    let r = map.radius();
    // How far around the planet a point at a height sees sea level.
    let reach = |height: f64| (r / (r + height)).acos();
    let height = (from.length() - r).max(0.0);
    let around = from.angle_between(p - map.center());
    around - radius / r > reach(height) + reach(peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tiles::tests::Ball;
    use std::f64::consts::FRAC_PI_2;

    #[test]
    fn selected_texels_are_no_wider_than_pixels() {
        let domain = Domain {
            origin: DVec2::new(-1_000_000.0, 1_000_000.0),
            unit: 1.0,
            root: 12,
        };
        let options = Selection {
            texels_per_pixel: 1.0,
            finest: 0,
            unseen: 8.0,
        };
        let land = |_| {
            Some(TileLand {
                levels: 0..=domain.root,
                heights: 0.0..=4000.0,
            })
        };
        for (height, pitch) in [(400_000.0, -0.7), (400_000.0, -FRAC_PI_2), (9_000.0, -0.2)] {
            let view = View {
                eye: DVec3::new(0.0, height, 0.0),
                rotation: DQuat::from_rotation_y(0.4) * DQuat::from_rotation_x(pitch),
                fov_y: 0.6,
                extent: [1920, 1080],
            };
            let tiles = domain.select(&Ball, &[view], &options, &land);
            let area: f64 = tiles.iter().map(|t| (t.rect()[2] as f64).powi(2)).sum();
            assert_eq!(
                area,
                (512.0 * 4096.0f64).powi(2),
                "tiles overlap or leave gaps"
            );
            let mut seen = 0;
            let mut coarsest = 0.0f64;
            for t in &tiles {
                let [x, y, size] = t.rect().map(|v| v as f64);
                for i in 0..=16 {
                    for j in 0..=16 {
                        let at = domain.at(
                            x + size * f64::from(i) / 16.0,
                            y + size * f64::from(j) / 16.0,
                        );
                        for h in [0.0, 4000.0] {
                            let p = Ball.position(at, h);
                            let hidden = below_horizon(&Ball, view.eye, p, 0.0, h);
                            let Some(pixel) = view.pixel(p).filter(|_| !hidden) else {
                                continue;
                            };
                            seen += 1;
                            coarsest = coarsest.max(domain.texel(t.level) / pixel);
                        }
                    }
                }
            }
            assert!(seen > 1000, "the view sees the ground");
            assert!(coarsest <= 1.0, "a texel is {coarsest} pixels wide");
            assert!(
                coarsest > 0.5,
                "texels are finer than they need be: {coarsest}"
            );
        }
    }

    #[test]
    fn tiles_leave_a_hole_and_keep_to_the_levels_of_their_land() {
        let domain = crate::tiles::tests::domain();
        let view = View {
            eye: DVec3::new(0.0, 60_000.0, 0.0),
            rotation: DQuat::from_rotation_x(-FRAC_PI_2),
            fov_y: 0.6,
            extent: [1920, 1080],
        };
        let options = Selection {
            texels_per_pixel: 1.0,
            finest: 0,
            unseen: 8.0,
        };
        // Units from the west and north, and the width.
        let hole = [9 * 512, 14 * 512, 512];
        let land = |t: Tile| {
            let [x, y, size] = t.rect();
            let within = |a: i64, b: i64| a >= b && a + size <= b + hole[2];
            let apart = |a: i64, b: i64| a + size <= b || a >= b + hole[2];
            let coarsest = if apart(x, hole[0]) || apart(y, hole[1]) {
                3
            } else {
                t.level.saturating_sub(1)
            };
            (!within(x, hole[0]) || !within(y, hole[1])).then_some(TileLand {
                levels: 0..=coarsest,
                heights: 0.0..=0.0,
            })
        };
        let tiles = domain.select(&Ball, &[view], &options, &land);
        let area: i64 = tiles.iter().map(|t| t.rect()[2].pow(2)).sum();
        assert_eq!(area, (512i64 << domain.root).pow(2) - hole[2].pow(2));
        assert!(tiles.iter().all(|t| t.level <= 3));
        assert!(tiles.iter().any(|t| t.level == 3));
    }
}
