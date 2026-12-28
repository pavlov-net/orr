//! New Zealand as a [`Source`] of terrain, from [`linz`](crate::linz)'s elevation and imagery.

use orr::math::{DVec2, DVec3};
use orr_terrain::tiles::{Domain, Elevation, MAP_TEXELS, Map, Relief, TILE_TEXELS, Tile, TileLand};

use crate::linz::{Bounds, Linz, Projected, Request};
use crate::planet::{self, Geodetic};
use crate::terrain::{Source, Surface, corner, shares};

/// The square of NZTM2000 the tiles divide. Its corner lies on the grid of LINZ's sheets, so
/// every tile's texels are theirs.
const DOMAIN: Domain = Domain {
    origin: DVec2::new(516_000.0, 6_614_000.0),
    unit: 1.0,
    root: 12,
};

/// What LINZ's sheets cover: west, south, east and north, m.
const COVERED: [f64; 4] = [988_000.0, 4_722_000.0, 2_140_000.0, 6_234_000.0];

/// Above Aoraki, m.
const PEAK: f64 = 3800.0;

/// The level of the coarsest elevation read, 32 m: LINZ's overviews past it don't keep to the
/// grid.
const COARSEST_ELEVATION: u32 = 5;
/// How many levels finer than a tile's texels its elevation is, where there is one.
const FINER: u32 = 2;

/// How much of the imagery's brightness is the ground's reflectance. LINZ stretches its imagery
/// for the eye by an amount it doesn't state; this brings the mean over land to about the tenth of
/// visible light that vegetated land reflects. The sunlight and haze of the day it was taken stay
/// in it.
const REFLECTANCE: f64 = 0.6;

/// The sea floor's color, linear Rec.709: gray sand.
const FLOOR: [f64; 3] = [0.16, 0.15, 0.13];

/// New Zealand on NZTM2000.
pub struct NewZealand {
    linz: Linz,
}

impl NewZealand {
    pub fn open() -> Self {
        Self { linz: Linz::open() }
    }
}

impl Map for NewZealand {
    fn center(&self) -> DVec3 {
        planet::center()
    }

    fn radius(&self) -> f64 {
        planet::RADIUS
    }

    fn position(&self, at: DVec2, height: f64) -> DVec3 {
        let [latitude, longitude] = Projected {
            east: at.x,
            north: at.y,
        }
        .geodetic();
        Geodetic::new(latitude, longitude, height).position()
    }
}

impl Source for NewZealand {
    fn domain(&self) -> Domain {
        DOMAIN
    }

    fn land(&self, tile: Tile) -> Option<TileLand> {
        covered(tile).then_some(TileLand {
            levels: 0..=DOMAIN.root,
            heights: 0.0..=PEAK,
        })
    }

    fn elevation_level(&self, tile: Tile) -> u32 {
        tile.level.saturating_sub(FINER).min(COARSEST_ELEVATION)
    }

    fn prepare(&self, tiles: &[Tile]) {
        let requests: Vec<Request> = tiles
            .iter()
            .flat_map(|&t| {
                let (image, source) = imagery(t);
                let elevation = DOMAIN.texel(self.elevation_level(t));
                [
                    Request::Elevation(aligned(t, elevation), elevation),
                    Request::Imagery(image, source),
                ]
            })
            .collect();
        log::info!(
            "{} tiles, up to {:.0} MB of them to download",
            tiles.len(),
            self.linz.missing_bytes(&requests) as f64 / 1e6
        );
    }

    fn elevation(&self, from: [i64; 2], size: [usize; 2], level: u32) -> Elevation {
        let texel = 1i64 << level;
        let r = self.linz.elevation(bounds(from, size, texel), texel as f64);
        Elevation {
            size: r.size.map(|s| s as usize),
            heights: r.data,
        }
    }

    fn surface(&self, tile: Tile, relief: &Relief) -> Surface {
        Surface {
            color: color(&self.linz, tile, relief),
            water: None,
        }
    }

    fn map(&self, p: DVec3) -> DVec2 {
        let g = Geodetic::from_position(p);
        let map = Projected::from_geodetic(g.latitude, g.longitude);
        DVec2::new(map.east, map.north)
    }

    fn geodetic(&self, at: DVec2) -> [f64; 2] {
        Projected {
            east: at.x,
            north: at.y,
        }
        .geodetic()
    }
}

/// `tile`'s maps with a texel of `source` m around them, out to edges of LINZ's texels.
fn aligned(tile: Tile, source: f64) -> Bounds {
    let extent = f64::from(MAP_TEXELS) * DOMAIN.texel(tile.level);
    let [west, north] = corner(&DOMAIN, tile);
    let grid = Linz::GRID_CORNER;
    let down = |v: f64, grid: f64| ((v - grid) / source - 1.0).floor() * source + grid;
    let up = |v: f64, grid: f64| ((v - grid) / source + 1.0).ceil() * source + grid;
    Bounds {
        min: Projected {
            east: down(west, grid.east),
            north: down(north - extent, grid.north),
        },
        max: Projected {
            east: up(west + extent, grid.east),
            north: up(north, grid.north),
        },
    }
}

/// The imagery `tile`'s color is filtered from and its texel, m: fine enough that a map texel
/// spans two, where there is any.
fn imagery(tile: Tile) -> (Bounds, f64) {
    let source = [80.0, 40.0, 20.0]
        .into_iter()
        .find(|s| 2.0 * s <= DOMAIN.texel(tile.level))
        .unwrap_or(10.0);
    (aligned(tile, source), source)
}

/// The ground color of `tile`'s maps, 8-bit sRGB: the imagery's, and the sea floor's where the
/// relief has no ground.
fn color(linz: &Linz, tile: Tile, relief: &Relief) -> Vec<u8> {
    let texel = DOMAIN.texel(tile.level);
    let (bounds, source) = imagery(tile);
    let image = linz.imagery(bounds, source);
    let size = MAP_TEXELS as usize;
    let [west, north] = corner(&DOMAIN, tile);
    let columns = shares(
        image.size[0] as usize,
        size,
        (west - image.min.east) / source,
        texel / source,
    );
    let top = image.min.north + f64::from(image.size[1]) * source;
    let rows = shares(
        image.size[1] as usize,
        size,
        (top - north) / source,
        texel / source,
    );
    let across = image.size[0] as usize;
    let floor = FLOOR.map(|c| orr_color::srgb8_encode(c as f32));
    let decode: Vec<f64> = (0..=255u8)
        .map(|c| f64::from(orr_color::srgb8_decode(c)))
        .collect();
    let mut out = Vec::with_capacity(size * size * 3);
    for (y, rows) in rows.iter().enumerate() {
        for (x, columns) in columns.iter().enumerate() {
            let mut sum = [0.0f64; 4];
            if !relief.height(x, y).is_nan() {
                for &(j, v) in rows {
                    for &(i, u) in columns {
                        let [r, g, b, a] = image.data[j * across + i];
                        let share = u * v * f64::from(a) / 255.0;
                        for (sum, c) in sum.iter_mut().zip([r, g, b]) {
                            *sum += share * decode[usize::from(c)];
                        }
                        sum[3] += share;
                    }
                }
            }
            let [r, g, b, a] = sum;
            out.extend(if a > 0.0 {
                [r, g, b].map(|c| orr_color::srgb8_encode((REFLECTANCE * c / a) as f32))
            } else {
                floor
            });
        }
    }
    out
}

/// Whether LINZ's sheets reach `tile`.
fn covered(tile: Tile) -> bool {
    let size = f64::from(TILE_TEXELS) * DOMAIN.texel(tile.level);
    let corner = DOMAIN.origin + DVec2::new(f64::from(tile.x), -f64::from(tile.y)) * size;
    let [west, south, east, north] = COVERED;
    corner.x < east && corner.x + size > west && corner.y > south && corner.y - size < north
}

/// The rectangle of `size` texels of `texel` m from `from`, m east and south of the domain's
/// corner.
fn bounds(from: [i64; 2], size: [usize; 2], texel: i64) -> Bounds {
    let west = DOMAIN.origin.x + from[0] as f64;
    let north = DOMAIN.origin.y - from[1] as f64;
    let extent = size.map(|s| (s as i64 * texel) as f64);
    Bounds {
        min: Projected {
            east: west,
            north: north - extent[1],
        },
        max: Projected {
            east: west + extent[0],
            north,
        },
    }
}
