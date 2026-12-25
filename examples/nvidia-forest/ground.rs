//! The ground the forest stands on: `orr_terrain`'s, over the pack's height map, in the pack's own
//! ground materials where its masks put them, in the colors of its color map.
//! Everything else knows the ground by [`Ground::height`] and [`Ground::normal`] alone.

use std::path::Path;
use std::time::Duration;

use bytemuck::Zeroable;
use orr::gpu::{
    Allocation, CommandList, Device, GpuAddress, GpuPtr, Hazards, MemoryKind, QueueKind,
    ShaderStage, SpecData, Stages,
};
use orr::math::{DVec3, IVec2, Vec3};
use orr::pack::material::{Material, TextureBinding, slot};
use orr::pack::{Archive, AssetId};
use orr::scene::{MountId, ProducerId, SceneId};
use orr::{Frame, Renderer};
use orr_color::srgb8_decode;
use orr_cook::{AssetSpec, MeshSettings, Source, TextureSettings, Usage};
use orr_examples::forest_ground::{grass as kernels_of_grass, kernels, linked};
use orr_examples::mesh::MeshBuilder;
use orr_examples::shaders::forest_colors;
use orr_examples::shaders::forest_land::FOREST_LAYERS;
use orr_examples::shaders::types::ForestLand;
use orr_examples::{gray_png, image_texels, rec2020};
use orr_terrain::grass::{self, Grass, GrassDesc, GrassSettings, Palette, Wind, patches};
use orr_terrain::ground::{
    self, Beds, FrameInput, GroundDesc, GroundSettings, HeightGrid, HeightMap, Kernels, Layer,
    Pipelines, Relief,
};

use crate::config::Config;
use crate::cover::{Cover, rows};

/// Heights along an edge of the ground.
const SIDE: usize = 4096;
/// The scene's producer the ground is.
const GROUND: ProducerId = ProducerId(0);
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
    spread: f32,
    grain: f32,
    /// Linear Rec.2020.
    mean: [f32; 3],
}

/// The names of the entries that [`assets`] cooks and [`Shown::new`] reads.
pub(crate) const MEASURED: &str = "soils/measured";
pub(crate) const COLORS: &str = "soils/colors";

/// Raised whenever the same files are to cook to other materials.
pub(crate) const RECIPE: u64 = 1;

/// The ground's materials on a small mesh, with [`MEASURED`] and [`COLORS`] by [`crate::pack::user`].
/// Maps made of the pack's are written to `made`, where the cook reads them.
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
    for (i, (soil, (deep, offset, _))) in SOILS.iter().zip(&measured).enumerate() {
        let mut material = Material {
            base_color: [1.0; 3],
            specular_roughness: 1.0,
            displacement_scale: *deep,
            displacement_offset: *offset,
            displacement_min: *offset,
            displacement_max: offset + deep,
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
    let measured = measured.map(|(_, _, m)| m);
    assets.push(user(MEASURED, bytemuck::cast_slice(&measured).to_vec()));
    let colors = colors(&config.albedo);
    assets.push(user(COLORS, colors.as_flattened().to_vec()));
    assets
}

/// How deep the heights of `maps` are, in m, where they start, and the rest that is measured.
fn measure(maps: &[std::path::PathBuf; 4], size: f32) -> (f32, f32, Measured) {
    let [color, normal, _, height] = maps;
    let (heights, across) = image_texels(height);
    let heights: Vec<f32> = heights.iter().map(|t| t[0]).collect();
    let (normals, wide) = image_texels(normal);
    assert_eq!(wide, across, "{}", normal.display());
    let normals: Vec<[f32; 2]> = (normals.iter())
        .map(|t| [t[0], t[1]].map(|v| 2.0 * v - 1.0))
        .collect();
    let deep = Relief::scale(&heights, &normals, across, size);
    let relief = Relief::measure(&heights, across, size, deep);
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
    log::info!("{}: {deep:.3} m deep, {relief:?}", height.display());
    let measured = Measured {
        spread: relief.spread,
        grain: relief.grain,
        mean: rec2020(mean).to_array(),
    };
    (deep, relief.offset, measured)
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
    rows(&mut out, SIDE, |z, row| {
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
const GRASS: GrassSettings = GrassSettings {
    density: [300.0, 600.0],
    range: 600.0,
    near: 64.0,
    patches: 40_000,
    height: [0.12, 0.3],
    width: [0.006, 0.013],
    tuft_size: 0.25,
    tuftedness: 0.75,
};
/// Of a forest's floor, with many blades dry.
const PALETTE: Palette = Palette {
    live: [0.12, 0.27, 0.06],
    dry: [0.38, 0.36, 0.14],
    dead_share: 0.35,
    color_jitter: 0.2,
    height_variance: 0.45,
    dead_patch_size: 5.0,
};

/// The grass's patches.
pub(crate) fn grass_assets() -> Vec<AssetSpec> {
    patches(&GRASS, linked::surface::GRASS).expect("grass patches")
}

/// The mean luminance of the sRGB texels `colors`.
fn brightness(colors: &[u8]) -> f32 {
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
    orr_color::luminance(rec2020(mean).as_dvec3()) as f32
}

/// The heights of the ground.
pub(crate) struct Ground {
    grid: HeightGrid,
    heights: Vec<f32>,
}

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
        rows(&mut heights, SIDE, |z, row| {
            for (x, h) in row.iter_mut().enumerate() {
                let texels = (0..step * step)
                    .map(|i| map[(z * step + i / step) * side + x * step + i % step]);
                *h = texels.sum::<f32>() / (step * step) as f32;
            }
        });
        Self {
            grid: Self::grid(size),
            heights,
        }
    }

    pub(crate) fn from_bytes(size: f64, bytes: &[u8]) -> Self {
        Self {
            grid: Self::grid(size),
            heights: bytemuck::pod_collect_to_vec(bytes),
        }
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

/// The ground as the scene shows it.
pub(crate) struct Shown {
    ground: ground::Ground,
    grass: Option<Grass>,
    heights: HeightMap,
    colors: Allocation<u32>,
    cells: Allocation<u32>,
    means: [[f32; 4]; LAYERS],
    /// The mean luminance of `colors`.
    bright: f32,
    /// Two for each frame, the ground's and the grass's, in turn.
    lands: Allocation<ForestLand>,
}

impl Shown {
    /// The ground of `ground` in `cover`, whose [`assets`] are the archive `soils`, mounted as
    /// `mount`, with grass if the mount of [`grass_assets`] is given.
    pub(crate) fn new(
        renderer: &mut Renderer,
        gpu: &Device,
        scene: SceneId,
        (soils, mount): (&Archive, MountId),
        grass: Option<MountId>,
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
                    spread: m.spread,
                    grain: m.grain,
                    turn: soil.turns[0],
                    side_turn: soil.turns[1],
                    beds: (i == ROCK).then(Beds::default),
                    ..Layer::new(material, soil.size)
                }
            })
            .collect();
        let compiled = Kernels {
            patches: &kernels::patches::MODULE,
            measure: &kernels::measure::MODULE,
        };
        let pipelines = Pipelines::new(renderer, compiled).expect("ground pipelines");
        let desc = GroundDesc {
            scene,
            producer: GROUND,
            pipelines,
            surface: linked::surface::GROUND,
            displacement: linked::displacement::GROUND,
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
        let grass = grass.map(|mount| {
            let kernels = grass::Kernels {
                placement: &kernels_of_grass::placement::MODULE,
            };
            let pipelines = grass::Pipelines::new(renderer, kernels).expect("grass pipelines");
            let desc = GrassDesc {
                scene,
                mount,
                pipelines,
                settings: GRASS,
                frames_in_flight,
                profile_capacity: 0,
            };
            let mut field = Grass::new(renderer, &desc).expect("grass");
            field.set_palettes(&[PALETTE]).expect("one palette");
            field
        });
        let mut shown = Self {
            grass,
            ground: ground::Ground::new(renderer, &desc, &layers).expect("ground"),
            colors: local(heights.bytes() / 4, "forest colors"),
            cells: local((SIDE * SIDE) as u64, "forest cover"),
            heights,
            means: std::array::from_fn(|i| {
                let [r, g, b] = measured[i].mean;
                [r, g, b, 0.0]
            }),
            bright: brightness(&read(COLORS)),
            lands: gpu
                .gpu_malloc(MemoryKind::Upload, 2 * blocks, "forest land")
                .expect("forest land"),
        };
        shown.fill(gpu, ground, cover.bytes(), &read(COLORS));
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
        let land = self.land(0, DVec3::ZERO);
        let render = gpu.queue(QueueKind::Render).expect("render queue");
        let mut list = render.command_list().expect("command list");
        let heights = self
            .heights
            .fill(gpu, &mut list, maps[0].gpu().cast())
            .expect("height map");
        let colors = level_colors(gpu, &mut list, land, maps[2].gpu(), &self.heights);
        list.copy(
            self.cells.gpu().cast(),
            maps[1].gpu().cast(),
            size_of_val(cells) as u64,
        );
        list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
        let point = render.submit(vec![list], &[]).expect("submit");
        render.wait(point, Duration::from_secs(10)).expect("wait");
        drop((heights, colors, maps));
    }

    /// Fills in the land's block `block` for an origin at `origin`.
    fn land(&mut self, block: u64, origin: DVec3) -> GpuPtr<ForestLand> {
        let at = block % self.lands.len();
        let origin = origin.as_ivec3();
        self.lands.as_mut_slice().expect("mapped")[at as usize] = ForestLand {
            heights: self.heights.gpu(),
            cells: self.cells.gpu(),
            colors: self.colors.gpu(),
            origin_x: origin.x,
            origin_y: origin.y,
            origin_z: origin.z,
            bright: self.bright,
            means: self.means,
        };
        self.lands.gpu().offset(at)
    }

    /// In the frame's write phase.
    pub(crate) fn write(&mut self, f: &mut Frame<'_>, scene: SceneId, eye: DVec3, time: f64) {
        let frame = f.id();
        let origin = self.ground.origin(eye);
        let land: GpuAddress = self.land(2 * frame, origin).address();
        let input = FrameInput { frame, eye, land };
        let materials = &mut f.materials();
        let scene = &mut f.scene(scene).expect("scene writer");
        self.ground
            .write(materials, scene, &input)
            .expect("write the ground");
        let Some(origin) = self.grass.as_ref().map(|g| g.origin(eye)) else {
            return;
        };
        let site = self.land(2 * frame + 1, origin).address();
        let input = grass::FrameInput {
            frame,
            eye,
            time,
            wind: Wind::default(),
            site,
        };
        let grass = self.grass.as_mut().expect("it is there");
        let field = grass.write(scene, &input).expect("write the grass");
        scene.set_surface_data(field.address());
    }

    /// At the scene's turn in `update_scenes`.
    pub(crate) fn record(&mut self, cx: &mut orr::scene::SceneCompute<'_, '_>) {
        self.ground.record(cx).expect("ground kernels");
        if let Some(grass) = &mut self.grass {
            grass.record(cx).expect("grass kernels");
        }
    }
}

/// Records the kernels that lay the sRGB colors at `rows` out in `land`'s levels. What they take has
/// to live until they ran.
fn level_colors(
    gpu: &Device,
    list: &mut CommandList,
    land: GpuPtr<ForestLand>,
    rows: GpuPtr<u32>,
    heights: &HeightMap,
) -> Allocation<forest_colors::Root> {
    let levels = heights.gpu().levels;
    let mut roots = gpu
        .gpu_malloc::<forest_colors::Root>(MemoryKind::Upload, u64::from(levels), "color levels")
        .expect("color levels");
    let mapped = roots.as_mut_slice().expect("mapped");
    for (root, level) in mapped.iter_mut().zip(0..) {
        *root = forest_colors::Root {
            land,
            rows,
            level,
            _pad0: 0,
            _pad1: 0,
        };
    }
    let [arrange, halve] = ["arrange", "halve"].map(|entry| {
        let stage = ShaderStage::new(gpu, &forest_colors::MODULE, entry, SpecData::default());
        gpu.create_compute_pipeline(&stage.expect("a color kernel"), entry)
            .expect("a color pipeline")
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
