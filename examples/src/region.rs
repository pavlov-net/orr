//! A piece of the planet described by a directory: a pyramid of elevation and color tiles over a
//! map, scenes cooked into packs to stand in it, and views and a flight to see it from.
//!
//! `region.json` holds a [`Description`]. The map is a transverse Mercator projection, and the
//! [`planet`]'s frame lies about its `anchor` with x east and -z north on it: the
//! map's plane, less the anchor, is the chart of [`sea::chart`]. A scene to stand on the ground
//! is therefore bent through [`Chart::world`].
//!
//! Tiles are [`Tile`]s of the description's domain. `heights/LEVEL/X-Y.lerc` holds a tile's
//! heights above the sea, NaN on it, and `colors/LEVEL/X-Y.png` its sRGB color with alpha 0 on
//! still water. Every tile but the coarsest needs the one that covers it on the next level.

use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

use orr::math::{DVec2, DVec3, Quat, Vec3};
use orr::pack::AssetId;
use orr_terrain::Chart;
use orr_terrain::tiles::{
    Domain, Elevation, GUTTER, MAP_TEXELS, Map, Relief, TILE_TEXELS, Tile, TileLand,
};
use serde::Deserialize;

use crate::flight::{Flight, Key};
use crate::ground;
use crate::mercator::TransverseMercator;
use crate::movers;
use crate::planet::{self, Geodetic, Pose};
use crate::sea;
use crate::shots::{self, Shot};
use crate::terrain::{Source, Surface};
use crate::tile_mesh::MeshOptions;

/// How many levels finer than a tile's texels its elevation is, where there is one.
const FINER: u32 = 2;

/// The sea floor's color, linear Rec.709: gray sand.
const FLOOR: [f32; 3] = [0.16, 0.15, 0.13];

/// What `region.json` holds. Points of the map are meters east and north, and in space meters
/// above the sea after them.
#[derive(Deserialize)]
pub struct Description {
    pub projection: TransverseMercator,
    pub anchor: [f64; 2],
    /// The northwest corner of the square that tiles divide. A texel of level 0 is 1 m.
    pub corner: [f64; 2],
    /// The root tile's level.
    pub root: u32,
    /// The elevation tiles' levels, columns and rows, and their lowest and highest ground.
    heights: Vec<(u32, u32, u32, f64, f64)>,
    /// The color tiles' levels, columns and rows.
    colors: Vec<(u32, u32, u32)>,
    /// The columns and rows of tiles of level 0 whose ground the packs hold, meeting the tiles'
    /// at every meter of their edges.
    holes: Vec<[u32; 2]>,
    #[serde(default)]
    pub packs: Vec<Pack>,
    /// The pack its ground is cooked into from the tiles, once, in the region's directory or at a
    /// URL. With it a run needs no tiles.
    #[serde(default = "terrain_pack")]
    pub terrain: String,
    #[serde(default)]
    pub lakes: Vec<Lake>,
    /// The first is what runs show unless they name one.
    pub views: Vec<View>,
    #[serde(default)]
    pub flight: Option<Route>,
    pub clouds: Weather,
    /// Fine ground over a part of it.
    #[serde(default)]
    pub ground: Option<ground::Description>,
    /// Models that move along a recorded motion.
    #[serde(default)]
    pub movers: Vec<movers::Description>,
    #[serde(default)]
    pub smokes: Vec<movers::Smoke>,
}

fn terrain_pack() -> String {
    "terrain.orr".into()
}

impl Description {
    /// The file that describes the region in `dir`.
    pub fn path(dir: &Path) -> PathBuf {
        dir.join("region.json")
    }

    /// The region in `dir`, changed as `shot` asks.
    pub fn read(dir: &Path, shot: Option<&Shot>) -> Result<Self, String> {
        let path = Self::path(dir);
        let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let text = std::fs::read(&path).map_err(|e| at(&e))?;
        let Some(shot) = shot else {
            return serde_json::from_slice(&text).map_err(|e| at(&e));
        };
        let mut value = serde_json::from_slice(&text).map_err(|e| at(&e))?;
        shots::merge(&mut value, &shot.changes);
        serde_json::from_value(value)
            .map_err(|e| format!("{} as {}: {e}", path.display(), shot.name))
    }
}

/// A scene to stand in the region.
#[derive(Clone, Deserialize)]
pub struct Pack {
    /// Its file in the region's directory, or its URL.
    pub file: String,
    /// The scene's name in it.
    pub asset: String,
}

/// Water in one of the scenes, a lake and the rivers that meet it, which gets one field of waves.
#[derive(Clone, Deserialize)]
pub struct Lake {
    /// The scene's place among [`Description::packs`].
    pub pack: usize,
    /// Its materials' names in the pack.
    pub materials: Vec<String>,
    /// The color of the light that comes back out of the water, linear Rec.2020.
    pub color: [f32; 3],
    /// Its surface above the sea, m.
    pub height: f64,
    /// The wind over it, m/s, where that blows toward, degrees from north, and how young its waves
    /// are ([`Spectrum::youth`](orr_terrain::ocean::Spectrum)).
    pub wind: f32,
    pub toward: f32,
    pub youth: f32,
    /// How high its waves are over those the wind would raise.
    pub amplitude: f32,
}

/// A still view.
#[derive(Clone, Deserialize)]
pub struct View {
    pub name: String,
    pub eye: [f64; 3],
    pub target: [f64; 3],
    /// The vertical field of view, degrees.
    pub fov: f64,
    /// The sun's elevation and azimuth, degrees.
    pub sun: [f32; 2],
    pub ev100: f32,
    /// The clouds' clock, s.
    #[serde(default)]
    pub clock: f64,
}

/// The clouds' weather: its seed and how much more cloud, and high ice cloud, than usual it has, and
/// how much more heaped its clouds are.
#[derive(Clone, Copy, Deserialize)]
pub struct Weather {
    pub seed: u32,
    pub cover: f32,
    #[serde(default)]
    pub ice: f32,
    #[serde(default)]
    pub convection: f32,
    /// Altitudes the clouds lie between, m.
    pub bottom: f32,
    pub top: f32,
    /// The westerlies at `bottom` and at `top`, m/s along the equator, less toward the poles.
    pub wind: [f32; 2],
}

/// A camera flight, by keys of their time in seconds and their values.
#[derive(Clone, Deserialize)]
pub struct Route {
    pub fov: f64,
    /// The eye, then the target.
    path: Vec<Key<6>>,
    /// The sun's elevation and azimuth, and the exposure.
    sun: Vec<Key<3>>,
    /// The clouds' clock.
    clouds: Vec<Key<1>>,
    /// As [`Flight`]'s.
    grade: Vec<Key<4>>,
}

/// Tiles read from files, kept once read.
struct Tiles<T> {
    read: Mutex<HashMap<Tile, Arc<OnceLock<Vec<T>>>>>,
}

impl<T> Default for Tiles<T> {
    fn default() -> Self {
        Self {
            read: Mutex::default(),
        }
    }
}

impl<T> Tiles<T> {
    fn get(&self, tile: Tile, read: impl FnOnce() -> Vec<T>) -> Arc<OnceLock<Vec<T>>> {
        let cell = {
            let mut tiles = self.read.lock().expect("the tiles read");
            Arc::clone(tiles.entry(tile).or_default())
        };
        cell.get_or_init(read);
        cell
    }
}

/// A region as terrain.
pub struct Region {
    dir: PathBuf,
    pub description: Description,
    chart: Chart,
    /// The lowest and highest ground of each elevation tile.
    ranges: HashMap<Tile, [f64; 2]>,
    /// The finest elevation under each tile that has any of its own level or finer.
    finest: HashMap<Tile, u32>,
    coarsest: u32,
    range: [f64; 2],
    colored: HashMap<Tile, ()>,
    heights: Tiles<f32>,
    colors: Tiles<[f32; 4]>,
}

/// The tile a level above that covers `t`.
fn parent(t: Tile) -> Tile {
    Tile {
        level: t.level + 1,
        x: t.x / 2,
        y: t.y / 2,
    }
}

impl Region {
    pub fn open(dir: &Path, shot: Option<&Shot>) -> Self {
        let description = Description::read(dir, shot).unwrap_or_else(|e| panic!("{e}"));
        let ranges: HashMap<Tile, [f64; 2]> = description
            .heights
            .iter()
            .map(|&(level, x, y, low, high)| (Tile { level, x, y }, [low, high]))
            .collect();
        let colored: HashMap<Tile, ()> = description
            .colors
            .iter()
            .map(|&(level, x, y)| (Tile { level, x, y }, ()))
            .collect();
        let coarsest = nested(&ranges, "elevation");
        nested(&colored, "color");
        let mut finest = HashMap::new();
        for &(level, x, y, ..) in &description.heights {
            let mut t = Tile { level, x, y };
            while t.level <= description.root {
                let f = finest.entry(t).or_insert(level);
                *f = level.min(*f);
                t = parent(t);
            }
        }
        let range = ranges
            .values()
            .fold([f64::MAX, f64::MIN], |[a, b], &[low, high]| {
                [a.min(low), b.max(high)]
            });
        Self {
            dir: dir.to_owned(),
            chart: sea::chart(),
            ranges,
            finest,
            coarsest,
            range,
            colored,
            heights: Tiles::default(),
            colors: Tiles::default(),
            description,
        }
    }

    /// What the tiles are and where they lie, which tells whether a pack holds their ground.
    pub fn ground_key(&self) -> String {
        let d = &self.description;
        let mut tiles = (d.heights.clone(), d.colors.clone(), d.holes.clone());
        tiles.0.sort_by_key(|t| (t.0, t.1, t.2));
        tiles.1.sort_unstable();
        tiles.2.sort_unstable();
        let place = (d.projection, d.anchor, d.corner, d.root);
        AssetId::from_name(&format!("{place:?} {tiles:?}")).to_string()
    }

    /// The point of the frame at a map point's easting, northing and height.
    pub fn point(&self, [east, north, height]: [f64; 3]) -> DVec3 {
        self.position(DVec2::new(east, north), height)
    }

    pub fn pose(&self, eye: [f64; 3], target: [f64; 3], fov: f64) -> Pose {
        Pose::looking(self.point(eye), self.point(target), fov.to_radians() as f32)
    }

    /// The zenith, in the frame, of a latitude and longitude, degrees.
    pub fn zenith(&self, latitude: f64, longitude: f64) -> Vec3 {
        let projection = &self.description.projection;
        let [anchor_latitude, anchor_longitude] = projection.geodetic(self.description.anchor);
        let anchor = Geodetic::new(anchor_latitude, anchor_longitude, 0.0);
        // The map's north turns from the meridian's away from the central one.
        const NORTH: f64 = 1e-3;
        let north = projection.project([anchor_latitude + NORTH, anchor_longitude]);
        let [east, north] = [0, 1].map(|i| north[i] - self.description.anchor[i]);
        let turn = Quat::from_rotation_y(-east.atan2(north) as f32);
        let p = Geodetic::new(latitude, longitude, 0.0).position_about(anchor);
        turn * planet::up(p).as_vec3()
    }

    /// The flight along `path` over the region.
    pub fn flight(&self, path: Route) -> Flight {
        let (chart, anchor) = (self.chart, DVec2::from(self.description.anchor));
        let point = move |east: f64, north: f64, height: f64| {
            chart.world(on_chart(anchor, DVec2::new(east, north)), height)
        };
        Flight::new(
            path.path,
            path.sun,
            path.clouds,
            path.grade,
            Box::new(move |[east, north, height, to_east, to_north, to_height]| {
                Pose::looking(
                    point(east, north, height),
                    point(to_east, to_north, to_height),
                    path.fov.to_radians() as f32,
                )
            }),
        )
    }

    fn file(&self, kind: &str, t: Tile, extension: &str) -> PathBuf {
        self.dir
            .join(format!("{kind}/{}/{}-{}.{extension}", t.level, t.x, t.y))
    }

    /// Elevation texels of `level`, given by the first's column and row and how many: a level's
    /// own where it has tiles, else drawn between coarser ones.
    fn elevation_texels(&self, level: u32, from: [i64; 2], size: [usize; 2]) -> Vec<[f32; 1]> {
        texels(level, from, size, self.coarsest, &|t| {
            self.ranges.contains_key(&t).then(|| {
                self.heights
                    .get(t, || heights(&self.file("heights", t, "lerc")))
            })
        })
    }

    fn color_texels(&self, level: u32, from: [i64; 2], size: [usize; 2]) -> Vec<[f32; 4]> {
        texels(level, from, size, self.coarsest, &|t| {
            self.colored.contains_key(&t).then(|| {
                self.colors
                    .get(t, || colors(&self.file("colors", t, "png")))
            })
        })
    }
}

/// The coarsest level of `tiles`, which each but those of it have the one that covers it among.
fn nested<V>(tiles: &HashMap<Tile, V>, what: &str) -> u32 {
    let coarsest = tiles.keys().map(|t| t.level).max().expect("tiles");
    for &t in tiles.keys().filter(|t| t.level < coarsest) {
        assert!(tiles.contains_key(&parent(t)), "{what} covers {t:?}");
    }
    coarsest
}

/// Where a map point is on the chart about `anchor`.
fn on_chart(anchor: DVec2, at: DVec2) -> DVec2 {
    DVec2::new(at.x - anchor.x, anchor.y - at.y)
}

/// A texel's channels.
trait Texel<const N: usize> {
    fn channels(&self) -> [f32; N];
}

impl Texel<1> for f32 {
    fn channels(&self) -> [f32; 1] {
        [*self]
    }
}

impl Texel<4> for [f32; 4] {
    fn channels(&self) -> [f32; 4] {
        *self
    }
}

/// Texels of `level` from column and row `from`, `size` of them, out of the tiles `tile` returns:
/// NaN where no level up to `coarsest` has one.
fn texels<T: Texel<N>, const N: usize>(
    level: u32,
    from: [i64; 2],
    size: [usize; 2],
    coarsest: u32,
    tile: &dyn Fn(Tile) -> Option<Arc<OnceLock<Vec<T>>>>,
) -> Vec<[f32; N]> {
    let across = i64::from(TILE_TEXELS);
    let mut out = vec![[f32::NAN; N]; size[0] * size[1]];
    let mut missing = false;
    let [columns, rows] = [0, 1]
        .map(|a| from[a].div_euclid(across)..=(from[a] + size[a] as i64 - 1).div_euclid(across));
    for y in rows {
        for x in columns.clone() {
            let place = u32::try_from(x).ok().zip(u32::try_from(y).ok());
            let Some(data) = place.and_then(|(x, y)| tile(Tile { level, x, y })) else {
                missing = true;
                continue;
            };
            let data = data.get().expect("a tile read");
            let [i0, j0] = [(x, 0), (y, 1)].map(|(t, a)| (t * across).max(from[a]));
            let [i1, j1] =
                [(x, 0), (y, 1)].map(|(t, a)| ((t + 1) * across).min(from[a] + size[a] as i64));
            for j in j0..j1 {
                let to = (j - from[1]) as usize * size[0];
                let row = (j - y * across) * across - x * across;
                for i in i0..i1 {
                    out[to + (i - from[0]) as usize] = data[(row + i) as usize].channels();
                }
            }
        }
    }
    if !missing || level >= coarsest {
        return out;
    }
    // The coarser texels whose middles lie around each missing one's.
    let first = from.map(|f| (f - 1).div_euclid(2));
    let count = [0, 1].map(|a| ((from[a] + size[a] as i64).div_euclid(2) - first[a]) as usize + 1);
    let coarse = texels(level + 1, first, count, coarsest, tile);
    for (n, to) in out.iter_mut().enumerate() {
        let at = [
            from[0] + (n % size[0]) as i64,
            from[1] + (n / size[0]) as i64,
        ];
        let [x, y] = at.map(|c| c.div_euclid(across));
        let place = u32::try_from(x).ok().zip(u32::try_from(y).ok());
        if place.is_some_and(|(x, y)| tile(Tile { level, x, y }).is_some()) {
            continue;
        }
        let mut sum = [0.0; N];
        let mut whole = 0.0;
        // A texel's middle is a quarter of a coarse one from the nearest coarse middle.
        let near = at.map(|c| c.div_euclid(2));
        let far = [0, 1].map(|a| near[a] + if at[a].rem_euclid(2) == 0 { -1 } else { 1 });
        for (row, v) in [(near[1], 0.75), (far[1], 0.25)] {
            for (column, u) in [(near[0], 0.75), (far[0], 0.25)] {
                let c = coarse[(row - first[1]) as usize * count[0] + (column - first[0]) as usize];
                if c[0].is_nan() {
                    continue;
                }
                for (sum, c) in sum.iter_mut().zip(c) {
                    *sum += u * v * c;
                }
                whole += u * v;
            }
        }
        if whole >= 0.5 {
            *to = sum.map(|s| s / whole);
        }
    }
    out
}

/// A tile's heights, NaN on the sea.
fn heights(path: &Path) -> Vec<f32> {
    let file = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let tile = lerc::decode_slice::<f32>(&file).unwrap_or_else(|e| panic!("heights: {e}"));
    assert_eq!(tile.pixels.len(), (TILE_TEXELS as usize).pow(2));
    let ground = |(i, h)| if tile.mask.is_valid(i) { h } else { f32::NAN };
    tile.pixels.into_iter().enumerate().map(ground).collect()
}

/// A tile's linear colors, and how much of each texel is not still water.
fn colors(path: &Path) -> Vec<[f32; 4]> {
    let file = File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut reader = png::Decoder::new(BufReader::new(file))
        .read_info()
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut bytes = vec![0; reader.output_buffer_size().expect("a tile's size")];
    reader
        .next_frame(&mut bytes)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let texels = bytes.as_chunks::<4>().0;
    assert_eq!(texels.len(), (TILE_TEXELS as usize).pow(2), "an RGBA tile");
    texels
        .iter()
        .map(|&[r, g, b, a]| {
            let [r, g, b] = [r, g, b].map(orr_color::srgb8_decode);
            [r, g, b, f32::from(a) / 255.0]
        })
        .collect()
}

impl Map for Region {
    fn center(&self) -> DVec3 {
        planet::center()
    }

    fn radius(&self) -> f64 {
        planet::RADIUS
    }

    fn position(&self, at: DVec2, height: f64) -> DVec3 {
        let anchor = DVec2::from(self.description.anchor);
        self.chart.world(on_chart(anchor, at), height)
    }
}

impl Source for Region {
    fn domain(&self) -> Domain {
        Domain {
            origin: self.description.corner.into(),
            unit: 1.0,
            root: self.description.root,
        }
    }

    fn land(&self, tile: Tile) -> Option<TileLand> {
        let within = |[x, y]: &[u32; 2]| x >> tile.level == tile.x && y >> tile.level == tile.y;
        let holes = self.description.holes.iter().filter(|h| within(h)).count();
        if holes == 1 << (2 * tile.level) {
            return None;
        }
        let covering = |mut t: Tile| {
            while t.level < self.coarsest && !self.ranges.contains_key(&t) {
                t = parent(t);
            }
            self.ranges.get(&t).map(|&r| (t.level, r))
        };
        let (finest, [low, high]) = if tile.level > self.coarsest {
            (*self.finest.get(&tile)?, self.range)
        } else {
            let (level, range) = covering(tile)?;
            (self.finest.get(&tile).copied().unwrap_or(level), range)
        };
        let coarsest = if holes == 0 {
            self.coarsest
        } else {
            tile.level - 1
        };
        Some(TileLand {
            levels: finest..=coarsest,
            heights: low..=high,
        })
    }

    fn mesh(&self) -> MeshOptions {
        MeshOptions {
            closest: 1,
            rim: true,
            ..MeshOptions::default()
        }
    }

    fn diffuse_roughness(&self) -> f32 {
        // Lambertian, as glTF makes the ground of the scenes that these tiles meet.
        0.0
    }

    fn elevation_level(&self, tile: Tile) -> u32 {
        (tile.level.saturating_sub(FINER)..tile.level)
            .find(|&level| {
                let down = tile.level - level;
                let [x, y] = [tile.x, tile.y].map(|c| (c << down)..((c + 1) << down));
                y.flat_map(|y| x.clone().map(move |x| Tile { level, x, y }))
                    .all(|t| self.ranges.contains_key(&t))
            })
            .unwrap_or(tile.level)
    }

    fn elevation(&self, from: [i64; 2], size: [usize; 2], level: u32) -> Elevation {
        let texels = self.elevation_texels(level, from.map(|f| f >> level), size);
        Elevation {
            size,
            heights: texels.into_iter().map(|[h]| h).collect(),
        }
    }

    fn surface(&self, tile: Tile, relief: &Relief) -> Surface {
        let size = MAP_TEXELS as usize;
        let from = [tile.x, tile.y].map(|t| i64::from(t * TILE_TEXELS) - i64::from(GUTTER));
        let texels = self.color_texels(tile.level, from, [size; 2]);
        let color = texels
            .iter()
            .zip(&relief.heights)
            .flat_map(|(&[r, g, b, _], h)| {
                let color = if h.is_nan() || r.is_nan() {
                    FLOOR
                } else {
                    [r, g, b]
                };
                color.map(orr_color::srgb8_encode)
            })
            .collect();
        Surface {
            color,
            water: Some(texels.iter().map(|t| t[3] < 0.5).collect()),
        }
    }

    fn map(&self, p: DVec3) -> DVec2 {
        let (at, _) = self.chart.locate(p);
        let [east, north] = self.description.anchor;
        DVec2::new(east + at.x, north - at.y)
    }

    fn geodetic(&self, at: DVec2) -> [f64; 2] {
        self.description.projection.geodetic([at.x, at.y])
    }

    fn height(&self, at: DVec2) -> Option<f64> {
        let texel = f64::from(1u32 << self.coarsest);
        let [west, north] = self.description.corner;
        let [x, y] = [at.x - west, north - at.y].map(|c| c / texel - 0.5);
        let from = [x, y].map(|c| c.floor() as i64);
        let [u, v] = [x, y].map(|c| c - c.floor());
        let around = self.elevation_texels(self.coarsest, from, [2, 2]);
        let shares = [(1.0 - u) * (1.0 - v), u * (1.0 - v), (1.0 - u) * v, u * v];
        let ground = around.iter().zip(shares).filter(|([h], _)| !h.is_nan());
        let (sum, whole) = ground.fold((0.0, 0.0), |(sum, whole), ([h], share)| {
            (sum + f64::from(*h) * share, whole + share)
        });
        (whole >= 0.5).then_some(sum / whole)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Tiles of a plane, whose finest level covers only the first.
    #[test]
    fn missing_texels_lie_on_the_coarser_levels_plane() {
        let plane = |level: u32, x: i64, y: i64| {
            let texel = f64::from(1u32 << level);
            ((x as f64 + 0.5) * texel * 0.25 - (y as f64 + 0.5) * texel * 0.5) as f32
        };
        let filled = |level: u32, x: u32, y: u32| {
            let size = i64::from(TILE_TEXELS);
            let at = |i: i64| {
                let [x, y] = [(x, i % size), (y, i / size)].map(|(t, c)| i64::from(t) * size + c);
                plane(level, x, y)
            };
            let texels = (0..size * size).map(at).collect::<Vec<_>>();
            (Tile { level, x, y }, Arc::new(OnceLock::from(texels)))
        };
        let tiles = HashMap::from([
            filled(0, 0, 0),
            filled(1, 0, 0),
            filled(1, 1, 0),
            filled(1, 0, 1),
            filled(1, 1, 1),
        ]);
        let tile = |t: Tile| tiles.get(&t).cloned();
        let (from, size) = ([500, 503], [30, 21]);
        for (i, [h]) in texels(0, from, size, 1, &tile).into_iter().enumerate() {
            let [x, y] = [i % size[0], i / size[0]].map(|c| c as i64);
            assert_eq!(h, plane(0, from[0] + x, from[1] + y), "{x} {y}");
        }
    }
}
