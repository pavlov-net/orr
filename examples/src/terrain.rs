//! New Zealand as `orr_terrain` tiles, from [`linz`](crate::linz)'s elevation and imagery and
//! [`gebco`](crate::gebco)'s sea floor: the tiles a view needs, cooked into a pack, and where they go in the [`planet`](crate::planet)'s
//! frame.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use ctt::{AlphaMode, ColorSpace, ConvertSettings, FormatDesc, ImageRef, SurfaceRef, TextureKind};
use orr::math::{DVec2, DVec3, Vec3};
use orr::pack::material::{Material, slot, wrap};
use orr::pack::{AssetId, Span, Target};
use orr_cook::{
    ArchiveSpec, AssetSpec, Manifest, MeshInput, MeshSettings, Source, TextureSettings, Usage, Wrap,
};
use orr_terrain::{
    Chart, Domain, Elevation, GUTTER, MAP_TEXELS, MeshOptions, Relief, Selection, TILE_TEXELS,
    Tile, View,
};
use rayon::prelude::*;

use crate::fetch::TempDir;
use crate::gebco::Gebco;
use crate::linz::{Bounds, Linz, Projected, Request};
use crate::planet::{self, Geodetic};
use crate::sea;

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

/// The specular and diffuse roughness of ground without the slopes its texels average.
const ROUGHNESS: f32 = 0.9;

/// NZTM2000 on the planet.
struct Nztm;

impl Chart for Nztm {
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

/// How finely [`Terrain::load`] covers the view.
#[derive(Clone, Copy, Debug)]
pub struct Detail {
    /// Normal texels across a pixel, at least.
    pub texels_per_pixel: f64,
    /// The finest texel, m, a power of two.
    pub finest: u32,
}

/// Terrain cooked for a view.
pub struct Terrain {
    pub pack: Arc<[u8]>,
    /// Each tile's model and where its origin goes in the planet's frame.
    pub models: Vec<(AssetId, DVec3)>,
    /// The ground under the water around the anchor.
    pub ground: Heights,
    /// The ground under the clouds around the anchor.
    pub relief: Surroundings,
    /// The maps' texels across a pixel, over the pixels of the view that show land.
    pub density: Density,
}

/// Normal texels across the pixels that show land, at each pixel's middle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Density {
    /// Pixels measured.
    pub pixels: usize,
    /// The fewest, and the median.
    pub least: f64,
    pub median: f64,
    /// The widest and the narrowest texel, m.
    pub texels: [f64; 2],
}

/// Heights of the ground and the sea floor over a square of the sea's [`chart`](sea::chart) about
/// its middle, for [`orr_ocean::Ground`]. Its edge texels are deep, so the water is past them.
pub struct Heights {
    /// Rows along the chart's x, m above the sea.
    pub data: Vec<f32>,
}

impl Heights {
    /// Texels across.
    pub const SIZE: u32 = 2048;
    /// Width, m of the chart.
    pub const WIDTH: f64 = 204_800.0;
    /// The height of the edge texels, m.
    const DEEP: f32 = -2000.0;

    /// The middle of texel `i`, in the planet's frame.
    fn middle(i: usize) -> DVec3 {
        let size = Self::SIZE as usize;
        let [x, z] =
            [i % size, i / size].map(|c| ((c as f64 + 0.5) / size as f64 - 0.5) * Self::WIDTH);
        sea::chart().world(DVec2::new(x, z), 0.0)
    }

    /// The tiles' `grounds`, and past them the sea floor of `gebco`.
    fn new(tiles: &[Tile], grounds: &[Vec<f32>], gebco: &Gebco) -> Self {
        let index = index(tiles);
        let size = Self::SIZE as usize;
        let data = (0..size * size)
            .into_par_iter()
            .map(|i| {
                let texel = [i % size, i / size];
                if texel.iter().any(|&c| c == 0 || c == size - 1) {
                    return Self::DEEP;
                }
                let p = Self::middle(i);
                find(&index, tiles, p).map_or_else(
                    || {
                        let g = Geodetic::from_position(p);
                        gebco.height([g.latitude, g.longitude]) as f32
                    },
                    |(t, at)| grounds[t][at],
                )
            })
            .collect();
        Self { data }
    }
}

/// Heights of the ground over a wide square about the anchor, for [`orr_clouds::Ground`].
pub struct Surroundings {
    /// Rows to the east, one after another to the south, m above the sea.
    pub data: Vec<f32>,
}

impl Surroundings {
    /// Texels across.
    pub const SIZE: u32 = 2048;
    /// Width, m: the ranges and the sea that their waves of air reach.
    pub const WIDTH: f64 = 320_000.0;

    /// The middle of texel `i` in the planet's frame, on the plane that touches it at the anchor.
    fn middle(i: usize) -> Geodetic {
        let size = Self::SIZE as usize;
        let [x, z] =
            [i % size, i / size].map(|c| ((c as f64 + 0.5) / size as f64 - 0.5) * Self::WIDTH);
        let up = DVec3::new(x, planet::RADIUS, z).normalize();
        Geodetic::from_position(planet::center() + up * planet::RADIUS)
    }

    /// The tiles' `grounds`, and past them `gebco`.
    fn new(tiles: &[Tile], grounds: &[Vec<f32>], gebco: &Gebco) -> Self {
        let index = index(tiles);
        let data = (0..(Self::SIZE as usize).pow(2))
            .into_par_iter()
            .map(|i| {
                let g = Self::middle(i);
                find(&index, tiles, g.position()).map_or_else(
                    || gebco.height([g.latitude, g.longitude]) as f32,
                    |(t, at)| grounds[t][at],
                )
            })
            .collect();
        Self { data }
    }

    /// The map as the clouds take it.
    pub fn ground(&self) -> orr_clouds::Ground<'_> {
        orr_clouds::Ground {
            up: Vec3::Y,
            across: Vec3::X,
            width: Self::WIDTH as f32,
            roughness: 0.5,
            size: Self::SIZE,
            heights: &self.data,
        }
    }
}

/// Where each tile is in `tiles`.
fn index(tiles: &[Tile]) -> HashMap<Tile, usize> {
    tiles.iter().enumerate().map(|(i, &t)| (t, i)).collect()
}

/// The tile over or under world point `p`, as its place in `tiles`, and the texel of its maps
/// there.
fn find(index: &HashMap<Tile, usize>, tiles: &[Tile], p: DVec3) -> Option<(usize, usize)> {
    let g = Geodetic::from_position(p);
    let map = Projected::from_geodetic(g.latitude, g.longitude);
    let at = [map.east - DOMAIN.origin.x, DOMAIN.origin.y - map.north];
    let t = (0..=DOMAIN.root).find_map(|level| {
        let size = DOMAIN.texel(level) * f64::from(TILE_TEXELS);
        let [x, y] = at.map(|c| (c / size) as u32);
        index.get(&Tile { level, x, y }).copied()
    })?;
    let tile = tiles[t];
    let texel = DOMAIN.texel(tile.level);
    let [u, v] = [(at[0], tile.x), (at[1], tile.y)]
        .map(|(c, t)| (c / texel) as usize - (t * TILE_TEXELS) as usize + GUTTER as usize);
    Some((t, v * MAP_TEXELS as usize + u))
}

impl Terrain {
    /// Reads, filters, meshes and cooks what `views` see, and measures the first's density.
    pub fn load(views: &[View], detail: Detail) -> Self {
        let linz = Linz::open();
        let started = Instant::now();
        let selection = Selection {
            texels_per_pixel: detail.texels_per_pixel,
            finest: detail.finest.ilog2(),
            unseen: 8.0,
            peak: PEAK,
        };
        let tiles = DOMAIN.select(&Nztm, views, &selection, &covered);
        let requests: Vec<Request> = tiles
            .iter()
            .flat_map(|&t| {
                let (image, source) = imagery(t);
                let elevation = f64::from(1u32 << elevation(t));
                [
                    Request::Elevation(aligned(t, elevation), elevation),
                    Request::Imagery(image, source),
                ]
            })
            .collect();
        log::info!(
            "{} tiles, up to {:.0} MB of them to download",
            tiles.len(),
            linz.missing_bytes(&requests) as f64 / 1e6
        );
        let read = |from: [i64; 2], size: [usize; 2], texel: i64| {
            let r = linz.elevation(bounds(from, size, texel), texel as f64);
            Elevation {
                size: r.size.map(|s| s as usize),
                heights: r.data,
            }
        };
        let (tiles, reliefs): (Vec<Tile>, Vec<Relief>) = tiles
            .into_par_iter()
            .map(|t| {
                let relief = Relief::of_tile(&DOMAIN, &Nztm, t, t.level - elevation(t), &read);
                (t, relief)
            })
            .filter(|(_, r)| r.cover.iter().any(|&c| c > 0.0))
            .unzip();
        log::info!(
            "read the relief of {} tiles in {:.1} s",
            tiles.len(),
            started.elapsed().as_secs_f64()
        );
        let density = Density::measure(&views[0], &tiles, &reliefs);
        let options = MeshOptions::default();
        let sea = tiles.par_iter().zip(&reliefs).flat_map_iter(|(&t, r)| {
            let heights = r.heights.iter().enumerate();
            heights
                .filter(|(_, h)| h.is_nan())
                .map(move |(i, _)| geodetic(t, i))
        });
        let around = (0..(Heights::SIZE as usize).pow(2))
            .into_par_iter()
            .map(|i| Geodetic::from_position(Heights::middle(i)))
            .chain(
                (0..(Surroundings::SIZE as usize).pow(2))
                    .into_par_iter()
                    .map(Surroundings::middle),
            )
            .map(|g| [g.latitude, g.longitude]);
        let gebco = Gebco::around(sea.chain(around));
        let grounds: Vec<Vec<f32>> = tiles
            .par_iter()
            .zip(&reliefs)
            .map(|(&t, r)| {
                options.ground(r, DOMAIN.texel(t.level), |i| gebco.height(geodetic(t, i)))
            })
            .collect();
        let ground = Heights::new(&tiles, &grounds, &gebco);
        let relief = Surroundings::new(&tiles, &grounds, &gebco);
        let meshes = orr_terrain::mesh(&DOMAIN, &Nztm, &tiles, &grounds, &options);
        let triangles: usize = meshes.iter().map(|m| m.indices.len() / 3).sum();
        log::info!("{triangles} triangles in {} tiles", tiles.len());

        let models = meshes
            .iter()
            .filter(|m| !m.indices.is_empty())
            .map(|m| (AssetId::from_name(&name("tile", m.tile)), m.origin))
            .collect();
        let dir = TempDir::new("orr-terrain");
        let assets: Vec<Vec<AssetSpec>> = meshes
            .into_par_iter()
            .zip(reliefs)
            .filter(|(m, _)| !m.indices.is_empty())
            .map(|(mesh, relief)| {
                let tile = mesh.tile;
                let texture = |what: &str, file: PathBuf, usage: Usage| AssetSpec {
                    name: name(what, tile),
                    source: Source::Texture {
                        path: file,
                        settings: TextureSettings {
                            usage,
                            wrap: [Wrap::Clamp; 2],
                            ..TextureSettings::default()
                        },
                    },
                };
                let color = color(&linz, tile, &relief);
                let files = write_maps(&dir.0, tile, relief, &color);
                let mut ground = Material {
                    base_color: [1.0; 3],
                    specular_roughness: 1.0,
                    diffuse_roughness: ROUGHNESS,
                    ..Material::default()
                };
                for (s, what) in [
                    (slot::BASE_COLOR, "color"),
                    (slot::NORMAL, "normal"),
                    (slot::ROUGHNESS, "roughness"),
                ] {
                    ground.textures[s].texture = AssetId::from_name(&name(what, tile));
                    ground.textures[s].wrap = [wrap::CLAMP; 2];
                }
                let [color, normal, roughness] = files;
                let model = AssetSpec {
                    name: name("tile", tile),
                    source: Source::Mesh {
                        settings: MeshSettings {
                            position_step_log2: mesh.step.log2() as i8,
                            ..MeshSettings::default()
                        },
                        materials: vec![ground],
                        mesh: MeshInput {
                            sections: vec![Span {
                                first: 0,
                                count: mesh.indices.len() as u32,
                            }],
                            positions: mesh.positions,
                            normals: mesh.normals,
                            tangents: Some(mesh.tangents),
                            uvs: Some(mesh.uvs),
                            indices: mesh.indices,
                            ..MeshInput::default()
                        },
                    },
                };
                vec![
                    texture("color", color, Usage::Color),
                    texture("normal", normal, Usage::Normal),
                    texture("roughness", roughness, Usage::Linear1),
                    model,
                ]
            })
            .collect();
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                assets.into_iter().flatten().collect(),
            )],
        };
        let pack = orr_cook::cook(&manifest, &Default::default())
            .expect("cook")
            .memory
            .remove(0);
        log::info!(
            "{:.0} MB of terrain cooked in {:.1} s",
            pack.len() as f64 / 1e6,
            started.elapsed().as_secs_f64()
        );
        Self {
            pack,
            models,
            ground,
            relief,
            density,
        }
    }
}

impl Density {
    /// Pixels between those measured, across and down.
    const STRIDE: usize = 4;

    /// Follows the rays of `view`'s pixels to the sphere at sea level.
    fn measure(view: &View, tiles: &[Tile], reliefs: &[Relief]) -> Self {
        let index = index(tiles);
        let [width, height] = view.extent.map(|e| e as usize);
        let y = (0.5 * view.fov_y).tan();
        let x = y * width as f64 / height as f64;
        let mut found: Vec<[f64; 2]> = (0..height.div_ceil(Self::STRIDE))
            .into_par_iter()
            .flat_map_iter(|j| (0..width.div_ceil(Self::STRIDE)).map(move |i| [i, j]))
            .filter_map(|p| {
                let [i, j] = p.map(|c| (c * Self::STRIDE) as f64 + 0.5);
                let d = view.rotation
                    * DVec3::new(
                        x * (2.0 * i / width as f64 - 1.0),
                        y * (1.0 - 2.0 * j / height as f64),
                        -1.0,
                    )
                    .normalize();
                // Where the ray first meets the sphere.
                let from = view.eye - planet::center();
                let along = -from.dot(d);
                let miss = from.length_squared() - along * along;
                let deep = planet::RADIUS * planet::RADIUS - miss;
                if along <= 0.0 || deep <= 0.0 {
                    return None;
                }
                let at = view.eye + d * (along - deep.sqrt());
                let (t, map) = find(&index, tiles, at)?;
                let texel = DOMAIN.texel(tiles[t].level);
                let land = !reliefs[t].heights[map].is_nan();
                Some([view.pixel(at).filter(|_| land)? / texel, texel])
            })
            .collect();
        assert!(!found.is_empty(), "the view sees land");
        found.sort_by(|a, b| a[0].total_cmp(&b[0]));
        let texel = found.iter().map(|f| f[1]);
        Self {
            pixels: found.len(),
            least: found[0][0],
            median: found[found.len() / 2][0],
            texels: [
                texel.clone().fold(0.0, f64::max),
                texel.fold(f64::MAX, f64::min),
            ],
        }
    }
}

/// The level of the elevation `tile`'s relief is filtered from.
fn elevation(tile: Tile) -> u32 {
    tile.level.saturating_sub(FINER).min(COARSEST_ELEVATION)
}

/// The west and north edges of `tile`'s maps, gutter included, m.
fn corner(tile: Tile) -> [f64; 2] {
    let texel = DOMAIN.texel(tile.level);
    let edge = |t: u32| (f64::from(t) * f64::from(TILE_TEXELS) - f64::from(GUTTER)) * texel;
    [
        DOMAIN.origin.x + edge(tile.x),
        DOMAIN.origin.y - edge(tile.y),
    ]
}

/// The latitude and longitude of the middle of texel `i` of `tile`'s maps, degrees.
fn geodetic(tile: Tile, i: usize) -> [f64; 2] {
    let texel = DOMAIN.texel(tile.level);
    let [west, north] = corner(tile);
    let size = MAP_TEXELS as usize;
    let [x, y] = [i % size, i / size].map(|c| (c as f64 + 0.5) * texel);
    Projected {
        east: west + x,
        north: north - y,
    }
    .geodetic()
}

/// `tile`'s maps with a texel of `source` m around them, out to edges of LINZ's texels.
fn aligned(tile: Tile, source: f64) -> Bounds {
    let extent = f64::from(MAP_TEXELS) * DOMAIN.texel(tile.level);
    let [west, north] = corner(tile);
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
    let [west, north] = corner(tile);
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

/// For each of `count` texels `scale` source texels wide from `from`, the source texels under it
/// and their shares: those it covers, or where it is narrower than one, the two its middle lies
/// between.
fn shares(source: usize, count: usize, from: f64, scale: f64) -> Vec<Vec<(usize, f64)>> {
    let width = scale.max(1.0);
    (0..count)
        .map(|i| {
            let middle = from + (i as f64 + 0.5) * scale;
            let (a, b) = (middle - 0.5 * width, middle + 0.5 * width);
            (a.floor() as usize..(b.ceil() as usize).min(source))
                .map(|j| (j, (b.min((j + 1) as f64) - a.max(j as f64)) / width))
                .collect()
        })
        .collect()
}

/// Writes `tile`'s color, normal and roughness maps into `dir`. The last two hold their own mips,
/// filtered as slopes, in the blocks the cook would store, so it stores these.
fn write_maps(dir: &Path, tile: Tile, relief: Relief, color: &[u8]) -> [PathBuf; 3] {
    let path = |what: &str, extension: &str| {
        dir.join(format!(
            "{what}-{}-{}-{}.{extension}",
            tile.level, tile.x, tile.y
        ))
    };
    let files = [
        path("color", "png"),
        path("normal", "ktx2"),
        path("roughness", "ktx2"),
    ];
    let write = |path: &Path, bytes: &[u8]| {
        std::fs::write(path, bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    };
    let mut image = Vec::new();
    let mut encoder = png::Encoder::new(&mut image, MAP_TEXELS, MAP_TEXELS);
    encoder.set_color(png::ColorType::Rgb);
    encoder.set_depth(png::BitDepth::Eight);
    encoder.set_compression(png::Compression::Fast);
    encoder
        .write_header()
        .and_then(|mut w| w.write_image_data(color))
        .expect("a color map");
    write(&files[0], &image);

    let mips = relief.mips();
    let snorm = |v: f32| (v * 32767.0).round() as i16;
    let normals: Vec<(u32, Vec<u8>)> = mips
        .iter()
        .map(|m| {
            let texels = (0..m.slopes.len()).flat_map(|t| {
                let n = m.normal(t);
                [snorm(n.x), snorm(n.y)]
            });
            (m.size as u32, texels.flat_map(i16::to_le_bytes).collect())
        })
        .collect();
    let roughness: Vec<(u32, Vec<u8>)> = mips
        .iter()
        .map(|m| {
            let texels =
                (0..m.slopes.len()).map(|t| (m.roughness(t, ROUGHNESS) * 255.0).round() as u8);
            (m.size as u32, texels.collect())
        })
        .collect();
    use ctt::Format as F;
    write(
        &files[1],
        &blocks(&normals, 4, F::R16G16_SNORM, F::BC5_SNORM_BLOCK),
    );
    write(
        &files[2],
        &blocks(&roughness, 1, F::R8_UNORM, F::BC4_UNORM_BLOCK),
    );
    files
}

/// A KTX2 of `mips`, widths and texels of `stride` bytes, compressed to `target`.
fn blocks(mips: &[(u32, Vec<u8>)], stride: u32, from: ctt::Format, target: ctt::Format) -> Vec<u8> {
    let image = ImageRef {
        surfaces: vec![
            mips.iter()
                .map(|(size, data)| SurfaceRef {
                    data,
                    width: *size,
                    height: *size,
                    depth: 1,
                    stride: size * stride,
                    slice_stride: 0,
                })
                .collect(),
        ],
        kind: TextureKind::Texture2D,
        desc: FormatDesc {
            format: from,
            color_space: ColorSpace::Linear,
            alpha: AlphaMode::Opaque,
        },
    };
    let settings = ConvertSettings {
        format: Some(ctt::TargetFormat::Compressed {
            format: target,
            encoder: ctt::encoders::Encoder::Auto,
        }),
        ..ConvertSettings::default()
    };
    ctt::convert_and_encode(image, settings, ctt::Container::ktx2()).expect("a block encoder")
}

/// The name of `tile`'s asset `what`.
fn name(what: &str, tile: Tile) -> String {
    format!("{what}/{}/{}/{}", tile.level, tile.x, tile.y)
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
