//! The ground of a map as `orr_terrain` tiles in the [`planet`]'s frame: the tiles a
//! view needs of a [`Source`], such as [`new_zealand`](crate::new_zealand) or a
//! [`region`](crate::region), with [`gebco`](crate::gebco)'s sea floor beside them, cooked into a
//! pack, and where they go. A region's are all of its tiles at their finest, cooked once: the
//! renderer streams the detail that a view sees of them.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use ctt::{AlphaMode, ColorSpace, ConvertSettings, FormatDesc, ImageRef, SurfaceRef, TextureKind};
use orr::math::{DVec2, DVec3, IVec2, Vec3};
use orr::pack::material::{Material, slot, wrap};
use orr::pack::{AssetId, Class, Span, Target};
use orr::scene::PackSource;
use orr_cook::{
    ArchiveSpec, AssetSpec, LodMode, Manifest, MeshInput, MeshSettings, TextureSettings, Usage,
    Wrap,
};
use orr_terrain::ground::HeightGrid;
use orr_terrain::tiles::{
    Domain, Elevation, GUTTER, MAP_TEXELS, Map, Relief, Selection, TILE_TEXELS, Tile, TileLand,
    View,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::fetch::TempDir;
use crate::gebco::Gebco;
use crate::region::Region;
use crate::tile_mesh::{self, MeshOptions};
use crate::{planet, read_blob, remote, sea};

/// The specular and diffuse roughness of ground without the slopes its texels average.
const ROUGHNESS: f32 = 0.9;

/// Elevation and color of the ground over a map. As a [`Map`] it places the map in the
/// [`planet`]'s frame.
pub trait Source: Map {
    /// The square of the map that tiles divide.
    fn domain(&self) -> Domain;

    /// The ground `tile` may hold.
    fn land(&self, tile: Tile) -> Option<TileLand>;

    /// The level of the elevation `tile`'s relief is filtered from, at most its own.
    fn elevation_level(&self, tile: Tile) -> u32;

    /// How the ground is meshed.
    fn mesh(&self) -> MeshOptions {
        MeshOptions::default()
    }

    /// The roughness of the ground's diffuse reflection.
    fn diffuse_roughness(&self) -> f32 {
        ROUGHNESS
    }

    /// Gets ready to read `tiles`.
    fn prepare(&self, _tiles: &[Tile]) {}

    /// The elevation of a rectangle, given by its west and north edges in units from the domain's
    /// corner, its size in texels and their level.
    fn elevation(&self, from: [i64; 2], size: [usize; 2], level: u32) -> Elevation;

    /// What `tile`'s maps show, whose heights are in `relief`.
    fn surface(&self, tile: Tile, relief: &Relief) -> Surface;

    /// The map point under or over world point `p`.
    fn map(&self, p: DVec3) -> DVec2;

    /// The latitude and longitude of a map point, degrees.
    fn geodetic(&self, at: DVec2) -> [f64; 2];

    /// The ground's height at a map point where no tile lies, m; `None` on the sea.
    fn height(&self, _at: DVec2) -> Option<f64> {
        None
    }
}

/// The ground of a tile's maps, texel by texel.
pub struct Surface {
    /// 8-bit sRGB.
    pub color: Vec<u8>,
    /// Which texels are still water.
    pub water: Option<Vec<bool>>,
}

/// The roughness of still water under a light breeze.
const WATER_ROUGHNESS: f32 = 0.12;

/// How finely [`Terrain::load`] covers the view.
#[derive(Clone, Copy, Debug)]
pub struct Detail {
    /// Normal texels across a pixel, at least.
    pub texels_per_pixel: f64,
    /// The finest texel, m, a power of two.
    pub finest: u32,
}

/// Cooked terrain.
pub struct Terrain {
    pub pack: PackSource,
    /// Each tile's model and where its origin goes in the planet's frame.
    pub models: Vec<(AssetId, DVec3)>,
    /// The ground under the water around the anchor.
    pub ground: Heights,
    /// The ground under the clouds around the anchor.
    pub relief: Surroundings,
    /// The maps' texels across a pixel, over the pixels that show land of the view the terrain was
    /// cooked for, if it was for one.
    pub density: Option<Density>,
}

/// The entry of a kept pack that holds a [`Contents`], and those of its [`Heights`] and its
/// [`Surroundings`].
const CONTENTS: [&str; 3] = ["terrain/contents", "terrain/ground", "terrain/relief"];
/// Their class and schema.
const KEPT: (u16, u16) = (Class::USER_FIRST, 1);

/// What a kept pack holds.
#[derive(Deserialize, Serialize)]
struct Contents {
    /// Which ground it was cooked from.
    key: String,
    /// The models' tiles and where their origins go.
    tiles: Vec<(u32, u32, u32, [f64; 3])>,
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
/// its middle, for the land under the ocean. Its edge texels are deep, so the water is past them.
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

    /// Where they lie on the chart.
    pub const GRID: HeightGrid = HeightGrid {
        corner: IVec2::splat(-(Self::WIDTH as i32) / 2),
        size: Self::WIDTH,
        side: Self::SIZE,
    };

    /// The middle of texel `i`, in the planet's frame.
    fn middle(i: usize) -> DVec3 {
        let size = Self::SIZE as usize;
        let [x, z] =
            [i % size, i / size].map(|c| ((c as f64 + 0.5) / size as f64 - 0.5) * Self::WIDTH);
        sea::chart().world(DVec2::new(x, z), 0.0)
    }

    /// The height at a point of the chart, m; that of its edge past it.
    pub fn at(&self, p: DVec2) -> f64 {
        let last = f64::from(Self::SIZE - 1);
        let [x, z] = [p.x, p.y].map(|c| {
            let texel = (c / Self::WIDTH + 0.5) * f64::from(Self::SIZE);
            texel.floor().clamp(0.0, last) as usize
        });
        f64::from(self.data[z * Self::SIZE as usize + x])
    }

    /// The ground of `under`.
    fn new<S: Source>(under: &Under<'_, S>) -> Self {
        let size = Self::SIZE as usize;
        let data = (0..size * size)
            .into_par_iter()
            .map(|i| {
                let texel = [i % size, i / size];
                if texel.iter().any(|&c| c == 0 || c == size - 1) {
                    return Self::DEEP;
                }
                under.height(Self::middle(i))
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

    /// The planet's frame's point at sea level under the middle of texel `i`, which is on the plane
    /// that touches it at the anchor.
    fn middle(i: usize) -> DVec3 {
        let size = Self::SIZE as usize;
        let [x, z] =
            [i % size, i / size].map(|c| ((c as f64 + 0.5) / size as f64 - 0.5) * Self::WIDTH);
        let up = DVec3::new(x, planet::RADIUS, z).normalize();
        planet::center() + up * planet::RADIUS
    }

    /// The ground of `under`.
    fn new<S: Source>(under: &Under<'_, S>) -> Self {
        let data = (0..(Self::SIZE as usize).pow(2))
            .into_par_iter()
            .map(|i| under.height(Self::middle(i)))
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

/// Tiles of a source, to be found by place.
struct Index<'a, S> {
    source: &'a S,
    domain: Domain,
    tiles: &'a [Tile],
    places: HashMap<Tile, usize>,
}

impl<'a, S: Source> Index<'a, S> {
    fn new(source: &'a S, tiles: &'a [Tile]) -> Self {
        Self {
            source,
            domain: source.domain(),
            tiles,
            places: tiles.iter().enumerate().map(|(i, &t)| (t, i)).collect(),
        }
    }

    /// The tile at map point `map`, as its place in the tiles, and the texel of its maps there.
    fn find(&self, map: DVec2) -> Option<(usize, usize)> {
        let origin = self.domain.origin;
        let at = [map.x - origin.x, origin.y - map.y];
        if at.iter().any(|&c| c < 0.0) {
            return None;
        }
        let t = (0..=self.domain.root).find_map(|level| {
            let size = self.domain.texel(level) * f64::from(TILE_TEXELS);
            let [x, y] = at.map(|c| (c / size) as u32);
            self.places.get(&Tile { level, x, y }).copied()
        })?;
        let tile = self.tiles[t];
        let texel = self.domain.texel(tile.level);
        let [u, v] = [(at[0], tile.x), (at[1], tile.y)]
            .map(|(c, t)| (c / texel) as usize - (t * TILE_TEXELS) as usize + GUTTER as usize);
        Some((t, v * MAP_TEXELS as usize + u))
    }
}

/// The ground and the sea floor under any point.
struct Under<'a, S> {
    index: Index<'a, S>,
    grounds: &'a [Vec<f32>],
    gebco: &'a Gebco,
}

impl<S: Source> Under<'_, S> {
    fn height(&self, p: DVec3) -> f32 {
        let source = self.index.source;
        let map = source.map(p);
        if let Some((t, at)) = self.index.find(map) {
            return self.grounds[t][at];
        }
        let ground = source.height(map);
        ground.unwrap_or_else(|| self.gebco.height(source.geodetic(map))) as f32
    }
}

impl Terrain {
    /// Reads, filters, meshes and cooks what `views` see of `source`, and measures the first's
    /// density.
    pub fn load(source: &impl Source, views: &[View], detail: Detail) -> Self {
        let domain = source.domain();
        let selection = Selection {
            texels_per_pixel: detail.texels_per_pixel,
            finest: detail.finest.ilog2(),
            unseen: 8.0,
        };
        let tiles = domain.select(source, views, &selection, &|t| source.land(t));
        Self::cook(source, tiles, Some(&views[0]), Target::Memory, None)
    }

    /// All of the terrain of `region`, of directory `dir`, from the pack that its description names,
    /// which it cooks first where that is a file that is missing or holds another ground.
    pub fn of_region(dir: &Path, region: &Region) -> Self {
        let (name, key) = (&region.description.terrain, region.ground_key());
        if !remote::is_url(name) {
            let path = dir.join(name);
            let kept = path
                .exists()
                .then(|| Self::kept(remote::source(dir, name), &key));
            if let Some(Some(terrain)) = kept {
                return terrain;
            }
            log::info!("cooking the region's ground, once, into {}", path.display());
            let tiles = region.domain().finest(&|t| region.land(t));
            return Self::cook(region, tiles, None, Target::File(path), Some(key));
        }
        Self::kept(remote::source(dir, name), &key)
            .unwrap_or_else(|| panic!("{name} holds another ground than the region's tiles"))
    }

    /// The terrain of a pack that holds the ground of `key`.
    fn kept(pack: PackSource, key: &str) -> Option<Self> {
        let archive = remote::archive(&pack);
        let [contents, ground, relief] = CONTENTS.map(|name| {
            let entry = archive
                .expect(AssetId::from_name(name), KEPT.0, KEPT.1)
                .ok()?;
            Some(read_blob(&archive, entry, 0))
        });
        let contents: Contents = serde_json::from_slice(&contents?).ok()?;
        let heights = |bytes: Vec<u8>| -> Vec<f32> {
            let values = bytes.as_chunks::<4>().0;
            values.iter().map(|&b| f32::from_le_bytes(b)).collect()
        };
        let model = |&(level, x, y, origin): &(u32, u32, u32, [f64; 3])| {
            let name = name("tile", Tile { level, x, y });
            (AssetId::from_name(&name), DVec3::from(origin))
        };
        if contents.key != key {
            return None;
        }
        Some(Self {
            models: contents.tiles.iter().map(model).collect(),
            ground: Heights {
                data: heights(ground?),
            },
            relief: Surroundings {
                data: heights(relief?),
            },
            density: None,
            pack,
        })
    }

    /// Reads, filters, meshes and cooks `tiles` of `source` into `target`, with what
    /// [`Self::kept`] reads for `key`.
    fn cook(
        source: &impl Source,
        tiles: Vec<Tile>,
        view: Option<&View>,
        target: Target,
        key: Option<String>,
    ) -> Self {
        let domain = source.domain();
        let started = Instant::now();
        source.prepare(&tiles);
        let dir = TempDir::new("orr-terrain");
        let read = |from: [i64; 2], size: [usize; 2], texel: i64| {
            source.elevation(from, size, texel.ilog2())
        };
        // Of a tile's relief only the heights stay in memory once its maps are written.
        let mapped: Vec<(Tile, (Relief, [PathBuf; 3]))> = tiles
            .into_par_iter()
            .filter_map(|t| {
                let finer = t.level - source.elevation_level(t);
                let relief = Relief::of_tile(&domain, source, t, finer, &read);
                if relief.cover.iter().all(|&c| c <= 0.0) {
                    return None;
                }
                let surface = source.surface(t, &relief);
                let heights = Relief {
                    size: relief.size,
                    heights: relief.heights.clone(),
                    slopes: Vec::new(),
                    cover: Vec::new(),
                };
                Some((t, (heights, write_maps(&dir.0, t, relief, &surface))))
            })
            .collect();
        let (tiles, (reliefs, maps)): (Vec<_>, (Vec<_>, Vec<_>)) = mapped.into_iter().unzip();
        log::info!(
            "read the relief of {} tiles in {:.1} s",
            tiles.len(),
            started.elapsed().as_secs_f64()
        );
        let density = view.map(|v| Density::measure(v, source, &tiles, &reliefs));
        let options = source.mesh();
        let sea = tiles.par_iter().zip(&reliefs).flat_map_iter(|(&t, r)| {
            let heights = r.heights.iter().enumerate();
            heights
                .filter(|(_, h)| h.is_nan())
                .map(move |(i, _)| source.geodetic(middle(&domain, t, i)))
        });
        let around = (0..(Heights::SIZE as usize).pow(2))
            .into_par_iter()
            .map(Heights::middle)
            .chain(
                (0..(Surroundings::SIZE as usize).pow(2))
                    .into_par_iter()
                    .map(Surroundings::middle),
            )
            .map(|p| source.geodetic(source.map(p)));
        let gebco = Gebco::around(sea.chain(around));
        let grounds: Vec<Vec<f32>> = tiles
            .par_iter()
            .zip(&reliefs)
            .map(|(&t, r)| {
                options.ground(r, domain.texel(t.level), |i| {
                    gebco.height(source.geodetic(middle(&domain, t, i)))
                })
            })
            .collect();
        let under = Under {
            index: Index::new(source, &tiles),
            grounds: &grounds,
            gebco: &gebco,
        };
        let ground = Heights::new(&under);
        let relief = Surroundings::new(&under);
        let meshes = tile_mesh::mesh(&domain, source, &tiles, &grounds, &options);
        let triangles: usize = meshes.iter().map(|m| m.indices.len() / 3).sum();
        log::info!("{triangles} triangles in {} tiles", tiles.len());

        let shown = || meshes.iter().filter(|m| !m.indices.is_empty());
        let models = shown()
            .map(|m| (AssetId::from_name(&name("tile", m.tile)), m.origin))
            .collect();
        let kept = key.map(|key| {
            let contents = Contents {
                key,
                tiles: shown()
                    .map(|m| (m.tile.level, m.tile.x, m.tile.y, m.origin.to_array()))
                    .collect(),
            };
            let bytes = |data: &[f32]| data.iter().flat_map(|h| h.to_le_bytes()).collect();
            let blobs = [
                serde_json::to_vec(&contents).expect("the terrain's contents"),
                bytes(&ground.data),
                bytes(&relief.data),
            ];
            let entry = |(name, bytes): (&str, Vec<u8>)| AssetSpec {
                name: name.into(),
                source: orr_cook::Source::User {
                    class: KEPT.0,
                    schema: KEPT.1,
                    version: 1,
                    bytes,
                },
            };
            CONTENTS
                .into_iter()
                .zip(blobs)
                .map(entry)
                .collect::<Vec<_>>()
        });
        let assets: Vec<Vec<AssetSpec>> = meshes
            .into_par_iter()
            .zip(maps)
            .filter(|(m, _)| !m.indices.is_empty())
            .map(|(mesh, files)| {
                let tile = mesh.tile;
                let texture = |what: &str, file: PathBuf, usage: Usage| AssetSpec {
                    name: name(what, tile),
                    source: orr_cook::Source::Texture {
                        path: file,
                        settings: TextureSettings {
                            usage,
                            wrap: [Wrap::Clamp; 2],
                            ..TextureSettings::default()
                        },
                    },
                };
                let mut ground = Material {
                    base_color: [1.0; 3],
                    specular_roughness: 1.0,
                    diffuse_roughness: source.diffuse_roughness(),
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
                    source: orr_cook::Source::Mesh {
                        settings: MeshSettings {
                            lod: LodMode::Dag,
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
                target.clone(),
                assets.into_iter().chain(kept).flatten().collect(),
            )],
        };
        let mut cooked = orr_cook::cook(&manifest, &Default::default()).expect("cook");
        let pack = match target {
            Target::Memory => PackSource::Memory(cooked.memory.remove(0)),
            Target::File(path) => PackSource::File(path),
        };
        log::info!("terrain cooked in {:.1} s", started.elapsed().as_secs_f64());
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
    fn measure<S: Source>(view: &View, source: &S, tiles: &[Tile], reliefs: &[Relief]) -> Self {
        let index = Index::new(source, tiles);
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
                let (t, map) = index.find(source.map(at))?;
                let texel = index.domain.texel(tiles[t].level);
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

/// The west and north edges of `tile`'s maps, gutter included, m.
pub fn corner(domain: &Domain, tile: Tile) -> [f64; 2] {
    let texel = domain.texel(tile.level);
    let edge = |t: u32| (f64::from(t) * f64::from(TILE_TEXELS) - f64::from(GUTTER)) * texel;
    [
        domain.origin.x + edge(tile.x),
        domain.origin.y - edge(tile.y),
    ]
}

/// The map point in the middle of texel `i` of `tile`'s maps.
pub fn middle(domain: &Domain, tile: Tile, i: usize) -> DVec2 {
    let texel = domain.texel(tile.level);
    let [west, north] = corner(domain, tile);
    let size = MAP_TEXELS as usize;
    let [x, y] = [i % size, i / size].map(|c| (c as f64 + 0.5) * texel);
    DVec2::new(west + x, north - y)
}

/// For each of `count` texels `scale` source texels wide from `from`, the source texels under it
/// and their shares: those it covers, or where it is narrower than one, the two its middle lies
/// between.
pub fn shares(source: usize, count: usize, from: f64, scale: f64) -> Vec<Vec<(usize, f64)>> {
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
fn write_maps(dir: &Path, tile: Tile, relief: Relief, surface: &Surface) -> [PathBuf; 3] {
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
        .and_then(|mut w| w.write_image_data(&surface.color))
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
            let base = |t: usize| match &surface.water {
                Some(water) => {
                    let wet = share(water, m.size, t);
                    ROUGHNESS + (WATER_ROUGHNESS - ROUGHNESS) * wet
                }
                None => ROUGHNESS,
            };
            let texels =
                (0..m.slopes.len()).map(|t| (m.roughness(t, base(t)) * 255.0).round() as u8);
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

/// How much of texel `i` of a mip `size` texels across the texels of a map that are `set` cover.
fn share(set: &[bool], size: usize, i: usize) -> f32 {
    let whole = MAP_TEXELS as usize;
    let [columns, rows] =
        [i % size, i / size].map(|c| c * whole / size..((c + 1) * whole).div_ceil(size));
    let count = rows.len() * columns.len();
    let covered = rows
        .flat_map(|y| columns.clone().map(move |x| y * whole + x))
        .filter(|&t| set[t])
        .count();
    covered as f32 / count as f32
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
