//! The ground the forest stands on: `orr_terrain`'s, over the pack's height map, in the pack's own
//! ground materials where its masks put them, in the colors of its color map.
//! What stands on it knows the ground as [`Ground`].

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

use bytemuck::Zeroable;
use orr::gpu::{
    Allocation, CommandList, Device, GpuPtr, Hazards, MemoryKind, MeshPipeline, QueueKind,
    ShaderStage, SpecData, Stages,
};
use orr::math::{DVec3, IVec2, Mat4, Vec3};
use orr::pack::material::{Material, TextureBinding, slot};
use orr::pack::{Archive, AssetId};
use orr::scene::{MeshPipelineId, MountId, OpaquePass, ProducerId, SceneId};
use orr::{Frame, Renderer};
use orr_color::srgb8_decode;
use orr_cook::{AssetSpec, MeshSettings, Source, TextureSettings, Usage};
use orr_examples::linked_forest as linked;
use orr_examples::mesh::MeshBuilder;
use orr_examples::shaders::forest_land::{
    FOREST_LAYERS, LAYER_HIGH_VEGETATION, LAYER_LOW_VEGETATION, LAYER_MEDIUM_VEGETATION,
};
use orr_examples::shaders::forest_maps;
use orr_examples::shaders::types::ForestLand;
use orr_examples::{gray_png, image_texels, measure_relief, rec2020};
use orr_terrain::Chart;
use orr_terrain::grass::{self, Grass, GrassDesc, GrassSettings, Palette, Sun};
use orr_terrain::ground::{
    self, Beds, FrameInput, GroundDesc, GroundSettings, HeightGrid, HeightMap, Layer, Pipelines,
    Relief,
};
use rayon::prelude::*;

use crate::config::Config;
use crate::cover::{Cover, SIDE};

/// The scene's producer the ground is.
const GROUND: ProducerId = ProducerId(0);
/// The one the grass is.
const GRASS: ProducerId = ProducerId(1);
/// The sun's beam over the sky's light on level ground, about what a clear sky gives.
const SUN_OVER_SKY: f32 = 6.0;
const LAYERS: usize = FOREST_LAYERS as usize;

/// A material of the pack's ground.
struct Soil {
    /// In the pack's `terrain/materials`: its color, normals, roughness and heights.
    maps: [&'static str; 4],
    /// m: how wide one repeat of it is.
    size: f32,
    /// How far its textures turn on ground seen from above and from the side, in rad.
    turns: [f32; 2],
    /// How many times as rough it is as its map says.
    rougher: f32,
}

const TURN: f32 = std::f32::consts::PI;

const fn soil(maps: [&'static str; 4], size: f32) -> Soil {
    Soil {
        maps,
        size,
        turns: [TURN, 0.3],
        rougher: 1.0,
    }
}

/// By the `LAYER_` constants of `shaders/forest_land.slang`.
const SOILS: [Soil; LAYERS] = [
    soil(
        [
            "ground/T_coastal_pebbly_meadow_A1_Albedo.jpg",
            "ground/T_coastal_pebbly_meadow_A1_Normal.jpg",
            "ground/T_coastal_pebbly_meadow_A1_Roughness.jpg",
            "ground/T_coastal_pebbly_meadow_A1_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "ground/T_ground_dirty_A1_Albedo.jpg",
            "ground/T_ground_dirty_A1_Normal.jpg",
            "ground/T_ground_dirty_A1_Roughness.jpg",
            "ground/T_ground_dirty_A1_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "ground/fresh_mud_riverbed_Base_Color.jpg",
            "ground/fresh_mud_riverbed_Normal.jpg",
            "ground/fresh_mud_riverbed_Roughness.jpg",
            "ground/T_riverbed_mud_A1_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "lowVegetation/T_veg_low_A1_Albedo.jpg",
            "lowVegetation/T_veg_low_A1_Normal.jpg",
            "lowVegetation/T_veg_low_A1_Roughness.jpg",
            "lowVegetation/T_veg_low_A1_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "mediumVegetation/T_veg_medium_A1_Albedo.jpg",
            "mediumVegetation/T_veg_medium_A1_Normal.jpg",
            "mediumVegetation/T_veg_medium_A1_Roughness.jpg",
            "mediumVegetation/T_veg_medium_A1_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "highVegetation/T_veg_high_A1_Albedo.jpg",
            "highVegetation/T_veg_high_A1_Normal.jpg",
            "highVegetation/T_veg_high_A1_Roughness.jpg",
            "highVegetation/T_veg_high_A1_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "road/dry/forest_rocky_path_Base_Color.jpg",
            "road/dry/forest_rocky_path_Normal.jpg",
            "road/dry/forest_rocky_path_Roughness.jpg",
            "road/dry/forest_rocky_path_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "road/wet/waterlogged_mud_Base_Color.jpg",
            "road/wet/waterlogged_mud_Normal.jpg",
            "road/wet/waterlogged_mud_Roughness.jpg",
            "road/wet/waterlogged_mud_Height.png",
        ],
        3.0,
    ),
    soil(
        [
            "road/damaged/cracks_on_layered_stone_Base_Color.jpg",
            "road/damaged/cracks_on_layered_stone_Normal.jpg",
            "road/damaged/cracks_on_layered_stone_Roughness.jpg",
            "road/damaged/cracks_on_layered_stone_Height.png",
        ],
        3.0,
    ),
    Soil {
        maps: [
            "rock/natural_rock_dry_Base_Color.jpg",
            "rock/natural_rock_dry_Normal.jpg",
            "rock/natural_rock_dry_Roughness.jpg",
            "rock/natural_rock_Height.png",
        ],
        size: 4.0,
        turns: [TURN, 0.12],
        // Its map is of polished stone.
        rougher: 6.0,
    },
];
/// Which of them is bedrock.
const ROCK: usize = 9;

/// The files the ground's materials are made of.
pub(crate) fn files(config: &Config) -> impl Iterator<Item = std::path::PathBuf> {
    let dir = config.dir.join("terrain/materials");
    let maps = SOILS.iter().flat_map(|s| s.maps);
    maps.map(move |m| dir.join(m))
        .chain([config.albedo.clone()])
}

/// What of a layer the pack keeps beside its material.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Measured {
    relief: Relief,
    /// Linear Rec.2020.
    mean: [f32; 3],
}

/// The names of the entries that [`assets`] cooks and [`Shown::new`] reads.
pub(crate) const MEASURED: &str = "soils/measured";
pub(crate) const COLORS: &str = "soils/colors";

/// Raised whenever the same files are to cook to other materials.
pub(crate) const RECIPE: u64 = 3;

/// The ground's materials on a small mesh, with [`MEASURED`] and [`COLORS`] by
/// [`crate::pack::user`]. Maps made of the pack's are written to `made`, where the cook reads them.
pub(crate) fn assets(
    config: &Config,
    made: &Path,
    user: impl Fn(&str, Vec<u8>) -> AssetSpec,
) -> Vec<AssetSpec> {
    let dir = config.dir.join("terrain/materials");
    let kinds = [
        (Usage::Color, slot::BASE_COLOR),
        (Usage::Normal, slot::NORMAL),
        (Usage::Linear1, slot::ROUGHNESS),
        (Usage::Displacement, slot::DISPLACEMENT),
    ];
    let measured = std::thread::scope(|s| {
        let soils = SOILS.each_ref().map(|soil| {
            let dir = &dir;
            s.spawn(move || measure(&soil.maps.map(|m| dir.join(m)), soil.size))
        });
        soils.map(|s| s.join().expect("a ground material"))
    });
    let mut assets = Vec::new();
    let mut materials = Vec::new();
    let mut mesh = MeshBuilder::default();
    for (i, soil) in SOILS.iter().enumerate() {
        let mut material = Material {
            base_color: [1.0; 3],
            specular_roughness: 1.0,
            // The ground takes its heights by the layer's relief.
            displacement_scale: 0.0,
            ..Material::default()
        };
        for (map, (usage, slot)) in soil.maps.iter().zip(kinds) {
            let name = format!("soils/{i}/{slot}");
            let mut path = dir.join(map);
            if slot == slot::ROUGHNESS && soil.rougher != 1.0 {
                let (texels, across) = image_texels(&path);
                path = made.join(format!("{i}.png"));
                gray_png(&path, across as u32, |u, v| {
                    let at = |t: f32| (t * across as f32).round() as usize;
                    (255.0 * soil.rougher * texels[at(v) * across + at(u)][0]) as u8
                });
            }
            material.textures[slot] = TextureBinding {
                texture: AssetId::from_name(&name),
                ..TextureBinding::zeroed()
            };
            assets.push(AssetSpec {
                name,
                source: Source::Texture {
                    path,
                    settings: TextureSettings {
                        usage,
                        green_down: usage == Usage::Normal,
                        ..TextureSettings::default()
                    },
                },
            });
        }
        materials.push(material);
        let at = |x: usize, z: f32| Vec3::new((i + x) as f32, 0.0, z);
        mesh.quad(i, [at(0, 1.0), at(1, 1.0), at(1, 0.0), at(0, 0.0)], 1);
    }
    assets.push(AssetSpec {
        name: "soils".into(),
        source: Source::Mesh {
            mesh: mesh.finish(),
            materials,
            settings: MeshSettings::default(),
        },
    });
    assets.push(user(MEASURED, bytemuck::cast_slice(&measured).to_vec()));
    let colors = colors(&config.albedo);
    assets.push(user(COLORS, colors.as_flattened().to_vec()));
    assets
}

/// The material of `maps`, one repeat of which is `size` m wide.
fn measure(maps: &[std::path::PathBuf; 4], size: f32) -> Measured {
    let [color, normal, _, height] = maps;
    let color = image::open(color)
        .unwrap_or_else(|e| panic!("{}: {e}", color.display()))
        .into_rgb8();
    let mut sum = [0.0_f64; 3];
    for p in color.pixels() {
        for (sum, c) in sum.iter_mut().zip(p.0) {
            *sum += f64::from(srgb8_decode(c));
        }
    }
    let mean = sum.map(|s| (s / f64::from(color.width() * color.height())) as f32);
    Measured {
        relief: measure_relief(height, normal, size),
        mean: rec2020(mean).to_array(),
    }
}

/// The colors of image `path` over the ground's heights, in sRGB.
fn colors(path: &Path) -> Vec<[u8; 4]> {
    let image = image::open(path)
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
        .into_rgb8();
    let (width, step) = (image.width() as usize, image.width() as usize / SIDE);
    assert_eq!(width, step * SIDE, "{}", path.display());
    let texels = image.as_raw().as_chunks::<3>().0;
    let mut out = vec![[0; 4]; SIDE * SIDE];
    out.par_chunks_mut(SIDE).enumerate().for_each(|(z, row)| {
        for (x, out) in row.iter_mut().enumerate() {
            for c in 0..3 {
                let near = (0..step * step)
                    .map(|i| texels[(z * step + i / step) * width + x * step + i % step][c]);
                let mean = near.map(srgb8_decode).sum::<f32>() / (step * step) as f32;
                out[c] = orr_color::srgb8_encode(mean);
            }
        }
    });
    out
}

/// The low plants between the pack's own, which its maps only give the density of.
fn blades() -> GrassSettings {
    GrassSettings {
        height: [0.1, 0.28],
        width: [0.004, 0.009],
        tuftedness: [0.4, 0.95],
        cover_height_max: 1.1,
        ..GrassSettings::default()
    }
}

/// The blades' colors. The live ones reflect what the pack's wild grass does on the whole: the mean
/// of its color map, less the share that its leaves let through.
const PALETTE: Palette = Palette {
    live: [0.051, 0.0624, 0.0234],
    dry: [0.084, 0.072, 0.03],
    dead_share: 0.2,
    color_jitter: 0.2,
    height_variance: 0.45,
    dead_patch_size: 5.0,
    root: [0.06, 0.069, 0.03],
    tip_dryness: 0.6,
    roughness: [1.0, 1.0],
};
/// The light a blade lets through over what it reflects, as in the leaves of the pack's wild grass.
const THROUGH: f32 = 1.05;

/// The color of the layers on most of the land, those of its vegetation, linear Rec.2020.
fn floor(layers: &[Measured]) -> Vec3 {
    let green = [
        LAYER_LOW_VEGETATION,
        LAYER_MEDIUM_VEGETATION,
        LAYER_HIGH_VEGETATION,
    ]
    .map(|l| Vec3::from(layers[l as usize].mean));
    green.iter().sum::<Vec3>() / green.len() as f32
}

/// How many times as bright as its [`floor`] the sRGB texels `colors` of the land are on the whole.
fn brightness(colors: &[u8], layers: &[Measured]) -> f32 {
    let mut counts = [[0_u32; 256]; 3];
    for texel in colors.as_chunks::<4>().0 {
        for (counts, &c) in counts.iter_mut().zip(texel) {
            counts[usize::from(c)] += 1;
        }
    }
    let texels = (colors.len() / 4) as f64;
    let mean = counts.map(|counts| {
        let sum: f64 = (counts.iter().zip(0..=255))
            .map(|(&n, c)| f64::from(n) * f64::from(srgb8_decode(c)))
            .sum();
        (sum / texels) as f32
    });
    let own = floor(layers);
    (orr_color::luminance(rec2020(mean).as_dvec3()) / orr_color::luminance(own.as_dvec3())) as f32
}

/// The heights of the ground.
pub(crate) struct Ground {
    grid: HeightGrid,
    heights: Vec<f32>,
    /// The lowest and the highest ground of every square, rows along x and centered on the origin,
    /// for squares of [`LEAST_SQUARE`] and each of the [`DOUBLINGS`] of it.
    bounds: Vec<Vec<[f32; 2]>>,
}

/// m
const LEAST_SQUARE: f64 = 8.0;
const DOUBLINGS: usize = 4;

impl Ground {
    fn grid(size: f64) -> HeightGrid {
        let half = (0.5 * size) as i32;
        assert_eq!(f64::from(2 * half), size, "a terrain of whole meters");
        HeightGrid {
            corner: IVec2::splat(-half),
            size,
            side: SIDE as u32,
        }
    }

    /// The ground of the height map `map`, a square of rows along z, `size` m wide and centered on
    /// the origin.
    pub(crate) fn new(size: f64, map: &[f32]) -> Self {
        let side = map.len().isqrt();
        let step = side / SIDE;
        let mut heights = vec![0.0; SIDE * SIDE];
        heights
            .par_chunks_mut(SIDE)
            .enumerate()
            .for_each(|(z, row)| {
                for (x, h) in row.iter_mut().enumerate() {
                    let texels = (0..step * step)
                        .map(|i| map[(z * step + i / step) * side + x * step + i % step]);
                    *h = texels.sum::<f32>() / (step * step) as f32;
                }
            });
        Self::of(size, heights)
    }

    pub(crate) fn from_bytes(size: f64, bytes: &[u8]) -> Self {
        Self::of(size, bytemuck::pod_collect_to_vec(bytes))
    }

    fn of(size: f64, heights: Vec<f32>) -> Self {
        let half = (0.5 * size / LEAST_SQUARE).ceil() as i32;
        // The texels whose heights the ground of a square blends (`HeightGrid::surface`).
        let texels = |i: usize| {
            let from = f64::from(i as i32 - half) * LEAST_SQUARE;
            let [first, last] = [from, from + LEAST_SQUARE]
                .map(|v| ((v / size + 0.5) * SIDE as f64 - 0.5).floor() as i32);
            let texel = |i: i32| i.clamp(0, SIDE as i32 - 1) as usize;
            texel(first - 1)..=texel(last + 2)
        };
        let side = 2 * half as usize;
        let least = (0..side * side).into_par_iter().map(|i| {
            let own = texels(i / side).flat_map(|z| heights[z * SIDE..][texels(i % side)].iter());
            around(own.map(|&h| [h; 2]))
        });
        let mut bounds = vec![least.collect::<Vec<_>>()];
        for _ in 0..DOUBLINGS {
            let parts = bounds.last().expect("the least squares");
            let half = (parts.len().isqrt() / 2).div_ceil(2) as i32;
            let squares = (-half..half).flat_map(|z| (-half..half).map(move |x| [x, z]));
            let squares = squares.map(|[x, z]| {
                around((0..4).map(|i| square(parts, [2 * x + i % 2, 2 * z + i / 2])))
            });
            let squares = squares.collect();
            bounds.push(squares);
        }
        Self {
            grid: Self::grid(size),
            heights,
            bounds,
        }
    }

    /// m from `eye` to the box around the ground of the square of index `at` among those of `edge`
    /// m, [`LEAST_SQUARE`] or up to [`DOUBLINGS`] doublings of it.
    pub(crate) fn distance(&self, eye: DVec3, edge: f64, at: [i32; 2]) -> f64 {
        let bounds = &self.bounds[(edge / LEAST_SQUARE).log2() as usize];
        let [low, high] = square(bounds, at).map(f64::from);
        let [x, z] = at.map(|i| f64::from(i) * edge);
        let from = DVec3::new(x, low, z);
        let to = DVec3::new(x + edge, high, z + edge);
        (from - eye).max(eye - to).max(DVec3::ZERO).length()
    }

    /// The squares of `edge` m nearer to `eye` than `reach` m, by their index, each with its
    /// [`Self::distance`].
    pub(crate) fn near(&self, eye: DVec3, edge: f64, reach: f64) -> BTreeMap<[i32; 2], f64> {
        let [xs, zs] = [eye.x, eye.z]
            .map(|c| [c - reach, c + reach].map(|v| (v / edge).floor() as i32))
            .map(|[first, last]| first..=last);
        xs.flat_map(|x| zs.clone().map(move |z| [x, z]))
            .map(|at| (at, self.distance(eye, edge, at)))
            .filter(|&(_, d)| d < reach)
            .collect()
    }

    /// The point that what stands on the square of `edge` m and index `at` is placed from.
    pub(crate) fn anchor(&self, edge: f64, at: [i32; 2]) -> DVec3 {
        let [x, z] = at.map(|i| (f64::from(i) + 0.5) * edge);
        DVec3::new(x, self.height(x, z), z)
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.heights)
    }

    /// m
    pub(crate) fn height(&self, x: f64, z: f64) -> f64 {
        self.grid.surface(&self.heights, x, z).0
    }

    pub(crate) fn normal(&self, x: f64, z: f64) -> DVec3 {
        let (_, slope) = self.grid.surface(&self.heights, x, z);
        DVec3::new(-slope.x, 1.0, -slope.y).normalize()
    }
}

/// The lowest and the highest of `all`, each the lowest and the highest of a part.
fn around(all: impl Iterator<Item = [f32; 2]>) -> [f32; 2] {
    all.fold([f32::MAX, f32::MIN], |[low, high], [l, h]| {
        [low.min(l), high.max(h)]
    })
}

/// The entry of `squares` at the index `at`, or at the nearest to it.
fn square(squares: &[[f32; 2]], at: [i32; 2]) -> [f32; 2] {
    let side = squares.len().isqrt();
    let half = (side / 2) as i32;
    let [x, z] = at.map(|i| (i.clamp(-half, half - 1) + half) as usize);
    squares[z * side + x]
}

/// The view a frame of the ground is written for.
#[derive(Clone, Copy)]
pub(crate) struct Seen {
    pub(crate) eye: DVec3,
    pub(crate) forward: Vec3,
    pub(crate) clip_from_eye: Mat4,
    pub(crate) toward_sun: Vec3,
}

/// The ground as the scene shows it.
pub(crate) struct Shown {
    ground: ground::Ground,
    grass: Option<Grass>,
    heights: HeightMap,
    colors: Allocation<u32>,
    cells: Allocation<u32>,
    means: [[f32; 4]; LAYERS],
    /// [`brightness`] of `colors`.
    bright: f32,
    /// Two for each frame, the ground's and the grass's, in turn.
    lands: Allocation<ForestLand>,
}

impl Shown {
    /// The ground of `ground` in `cover`, whose [`assets`] are the archive `soils`, mounted as
    /// `mount`, and grass on it if it is `grown`.
    pub(crate) fn new(
        renderer: &mut Renderer,
        gpu: &Device,
        scene: SceneId,
        (soils, mount): (&Archive, MountId),
        grown: bool,
        (ground, cover): (&Ground, &Cover),
        frames_in_flight: u32,
    ) -> Self {
        let read = |name: &str| {
            let entry = soils.find(AssetId::from_name(name)).expect("a soil entry");
            orr_examples::read_blob(soils, entry, 0)
        };
        let measured: Vec<Measured> = bytemuck::pod_collect_to_vec(&read(MEASURED));
        let layers: Vec<Layer> = (SOILS.iter().zip(&measured).enumerate())
            .map(|(i, (soil, m))| {
                let id = AssetId::from_name(&format!("soils/material/{i}"));
                let material = renderer.material(mount, id).expect("a ground material");
                Layer {
                    relief: Some(m.relief),
                    turn: soil.turns[0],
                    side_turn: soil.turns[1],
                    beds: (i == ROCK).then(Beds::default),
                    ..Layer::new(material, soil.size)
                }
            })
            .collect();
        let pipelines = Pipelines::new(renderer).expect("ground pipelines");
        let desc = GroundDesc {
            scene,
            producer: GROUND,
            pipelines,
            surface: linked::surface::GROUND,
            displacement: linked::displacement::GROUND,
            chart: Chart::default(),
            settings: GroundSettings {
                range: 4000.0,
                clusters: 1 << 15,
                ..GroundSettings::default()
            },
            frames_in_flight,
        };
        let blocks = u64::from(frames_in_flight) + 1;
        let local = |count: u64, name| {
            gpu.gpu_malloc::<u32>(MemoryKind::DeviceLocal, count, name)
                .expect(name)
        };
        let heights = HeightMap::new(gpu, ground.grid).expect("height map");
        let grass = grown.then(|| {
            let pipelines = grass::Pipelines::new(renderer).expect("grass pipelines");
            let desc = GrassDesc {
                scene,
                producer: GRASS,
                surface: linked::surface::GRASS,
                traced_surface: Some(linked::surface::TRACED_GRASS),
                drawn: linked::drawn::GRASS,
                pipelines,
                settings: blades(),
                frames_in_flight,
                profile_capacity: 0,
            };
            let mut field = Grass::new(gpu, &desc).expect("grass");
            field.set_palettes(&[PALETTE]).expect("one palette");
            field.look.soil = floor(&measured).to_array();
            field.look.translucency = THROUGH;
            field
        });
        let colors = read(COLORS);
        let mut shown = Self {
            grass,
            ground: ground::Ground::new(renderer, &desc, &layers).expect("ground"),
            colors: local(heights.bytes() / 4, "forest colors"),
            cells: local(heights.bytes() / 4, "forest cover"),
            heights,
            means: std::array::from_fn(|i| {
                let [r, g, b] = measured[i].mean;
                [r, g, b, 0.0]
            }),
            bright: brightness(&colors, &measured),
            lands: gpu
                .gpu_malloc(MemoryKind::Upload, 2 * blocks, "forest land")
                .expect("forest land"),
        };
        shown.fill(gpu, ground, cover.bytes(), &colors);
        shown
    }

    /// Fills the maps in and waits for them.
    fn fill(&mut self, gpu: &Device, ground: &Ground, cells: &[u8], colors: &[u8]) {
        let staged = |bytes: &[u8]| {
            let mut a = gpu
                .gpu_malloc::<u32>(MemoryKind::Upload, (SIDE * SIDE) as u64, "forest maps")
                .expect("forest maps");
            bytemuck::cast_slice_mut(a.as_mut_slice().expect("mapped")).copy_from_slice(bytes);
            a
        };
        let maps = [ground.bytes(), cells, colors].map(staged);
        let land = self.land(0, DVec3::ZERO, 0);
        let render = gpu.queue(QueueKind::Render).expect("render queue");
        let mut list = render.command_list().expect("command list");
        let heights = self
            .heights
            .fill(gpu, &mut list, maps[0].gpu().cast())
            .expect("height map");
        let rows = [maps[1].gpu(), maps[2].gpu()];
        let levels = level_maps(gpu, &mut list, land, rows, &self.heights);
        let point = render.submit(vec![list], &[]).expect("submit");
        render.wait(point, Duration::from_secs(10)).expect("wait");
        drop((heights, levels, maps));
    }

    /// Fills in the land's block `block` for an origin at `origin`, `ground` being the ground on it for
    /// what asks of it.
    fn land(&mut self, block: u64, origin: DVec3, ground: u64) -> GpuPtr<ForestLand> {
        let at = block % self.lands.len();
        let origin = origin.as_ivec3();
        self.lands.as_mut_slice().expect("mapped")[at as usize] = ForestLand {
            heights: self.heights.gpu(),
            cells: self.cells.gpu(),
            colors: self.colors.gpu(),
            ground,
            origin_x: origin.x,
            origin_y: origin.y,
            origin_z: origin.z,
            bright: self.bright,
            means: self.means,
        };
        self.lands.gpu().offset(at)
    }

    /// In the frame's write phase, for the view `seen`.
    pub(crate) fn write(&mut self, f: &mut Frame<'_>, scene: SceneId, seen: Seen) {
        let frame = f.id();
        let eye = seen.eye;
        let materials = &mut f.materials();
        let scene = &mut f.scene(scene).expect("scene writer");
        let site = (self.grass.as_ref().map(|g| g.origin(eye))).map(|origin| {
            let ground = self.ground.address(frame).0;
            self.land(2 * frame + 1, origin, ground)
        });
        let field = self.grass.as_mut().zip(site).map(|(grass, site)| {
            let input = grass::FrameInput {
                frame,
                eye,
                forward: seen.forward,
                clip_from_eye: seen.clip_from_eye,
                sun: Sun {
                    direction: seen.toward_sun,
                    over_sky: SUN_OVER_SKY,
                },
                site,
            };
            grass
                .write(materials, scene, &input)
                .expect("write the grass")
        });
        let origin = self.ground.origin(eye);
        let input = FrameInput {
            frame,
            eye,
            land: self.land(2 * frame, origin, 0),
            grass: field,
        };
        self.ground
            .write(materials, scene, &input)
            .expect("write the ground");
    }

    /// The pipeline [`draw`](Self::draw) takes, where grass grows.
    pub(crate) fn pipeline(&self) -> Option<MeshPipelineId> {
        self.grass.as_ref().map(Grass::pipeline)
    }

    /// In the view's opaque hook.
    pub(crate) fn draw(&self, pass: &mut OpaquePass<'_, '_>, pipeline: &MeshPipeline) {
        if let Some(grass) = &self.grass {
            grass.draw(pass, pipeline).expect("grass draw");
        }
    }

    /// At the scene's turn in `update_scenes`.
    pub(crate) fn record(&mut self, cx: &mut orr::scene::SceneCompute<'_, '_>) {
        self.ground.record(cx).expect("ground kernels");
        if let Some(grass) = &mut self.grass {
            grass.record(cx).expect("grass kernels");
        }
    }
}

/// Records the kernels that lay the cover's cells and the sRGB colors out in `land`'s levels. What
/// they take has to live until they ran.
fn level_maps(
    gpu: &Device,
    list: &mut CommandList,
    land: GpuPtr<ForestLand>,
    [cells, colors]: [GpuPtr<u32>; 2],
    heights: &HeightMap,
) -> Allocation<forest_maps::Root> {
    let levels = heights.gpu().levels;
    let mut roots = gpu
        .gpu_malloc::<forest_maps::Root>(MemoryKind::Upload, u64::from(levels), "map levels")
        .expect("map levels");
    let mapped = roots.as_mut_slice().expect("mapped");
    for (root, level) in mapped.iter_mut().zip(0..) {
        *root = forest_maps::Root {
            land,
            cells,
            colors,
            level,
            _pad0: 0,
        };
    }
    let [arrange, halve] = ["arrange", "halve"].map(|entry| {
        let stage = ShaderStage::new(gpu, &forest_maps::MODULE, entry, SpecData::default());
        gpu.create_compute_pipeline(&stage.expect("a map kernel"), entry)
            .expect("a map pipeline")
    });
    for level in 0..levels {
        let groups = (SIDE as u32 >> level).div_ceil(8);
        let pipeline = if level == 0 { &arrange } else { &halve };
        list.dispatch(
            pipeline,
            roots.gpu().offset(u64::from(level)),
            [groups, groups, 1],
        );
        list.barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
    }
    roots
}
