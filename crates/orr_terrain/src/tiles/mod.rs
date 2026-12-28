//! Terrain from elevation maps too large to hold whole: the square tiles of a quadtree over a map that
//! a view needs, and what each holds.
//!
//! 1. Lay a square [`Domain`] over the map, with a [`Map`] that places its points on the planet: the
//!    [`Chart`](crate::Chart) of a ground and an ocean is one, whose x runs east and z south.
//! 2. [`Domain::select`] picks the [`Tile`]s whose texels are no wider than a [`View`]'s pixels.
//! 3. [`Relief::of_tile`] reads each tile's elevation at a finer texel and filters it to the
//!    tile's: mean heights, mean slopes, and the slope variance the mean loses. Its
//!    [`mips`](Relief::mips) filter the same moments on, and [`Relief::normal`] and
//!    [`Relief::roughness`] turn them into what a material's maps hold.
//! 4. [`HeightTiles`](crate::ground::HeightTiles) keeps them on the GPU for the land of a
//!    [`ground`](crate::ground) to read.
//!
//! Map coordinates are meters, x east and y north. Rasters and maps have north at row 0, and a
//! texel's value is its cell's.

mod quadtree;
mod relief;

pub use quadtree::{Domain, Selection, Tile, TileLand, View};
pub use relief::{Elevation, Relief};

use orr_math::{DVec2, DVec3};

/// Texels across a tile, without its gutter.
pub const TILE_TEXELS: u32 = 512;
/// Texels a tile's maps repeat from its neighbors on every side, so that filtering reads across
/// its edge.
pub const GUTTER: u32 = 16;
/// Texels across a tile's maps.
pub const MAP_TEXELS: u32 = TILE_TEXELS + 2 * GUTTER;

/// Where map points lie on a planet, in meters of the world.
pub trait Map: Sync {
    /// The planet's center.
    fn center(&self) -> DVec3;

    /// The planet's radius to sea level.
    fn radius(&self) -> f64;

    /// The point `height` above sea level at map point `at`.
    fn position(&self, at: DVec2, height: f64) -> DVec3;

    /// The zenith at world point `p`.
    fn up(&self, p: DVec3) -> DVec3 {
        (p - self.center()).normalize()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mercator map of the planet the examples use, about latitude 40 degrees south.
    pub(crate) struct Ball;

    impl Map for Ball {
        fn center(&self) -> DVec3 {
            DVec3::new(0.0, -6_360_000.0, 0.0)
        }

        fn radius(&self) -> f64 {
            6_360_000.0
        }

        fn position(&self, at: DVec2, height: f64) -> DVec3 {
            // Map y 0 is 40 degrees south, whose zenith is world y.
            let r = self.radius();
            let y0 = -(40.0f64.to_radians().tan().asinh());
            let lat = (y0 + at.y / r).sinh().atan();
            let lon = at.x / r;
            let d = DVec3::new(lat.cos() * lon.sin(), lat.sin(), lat.cos() * lon.cos());
            let (s, c) = (-40.0f64).to_radians().sin_cos();
            let up = d.y * s + d.z * c;
            let north = d.y * c - d.z * s;
            self.center() + DVec3::new(d.x, up, -north) * (r + height)
        }
    }

    pub(crate) fn domain() -> Domain {
        Domain {
            origin: DVec2::new(-8000.0, 9000.0),
            unit: 1.0,
            root: 5,
        }
    }

    /// Ridges of several widths, partly below sea level, m.
    pub(crate) fn hill(at: DVec2) -> f64 {
        let wave = |x: f64, y: f64, width: f64, height: f64| {
            height * (at.dot(DVec2::new(x, y)) * std::f64::consts::TAU / width).sin()
        };
        150.0
            + wave(0.8, 0.6, 9000.0, 420.0)
            + wave(-0.6, 0.8, 2100.0, 90.0)
            + wave(0.28, 0.96, 330.0, 9.0)
            + wave(1.0, 0.0, 61.0, 0.8)
    }
}
