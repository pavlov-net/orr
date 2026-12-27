//! The dense vegetation test scene: a 1 km heightfield tile of grid-patch producer clusters,
//! a forest of trees with rigid parts and discrete levels swaying inside their animation
//! range, grass in a meadow, a wave-displaced dielectric pond, emissive particles
//! drawn at the transparency point, a low limb-darkened sun and a textured moon it lights, in
//! `orr_atmosphere`'s sky and medium, all path traced through `render_view`. Trees come from
//! cooked archives in `$ORR_CONTENT/cooked`, or with `--synthetic` from stand-in trees of four
//! species and three variants cooked in process. Past 150, 400 and 1000 m from the focus each
//! tree switches to a coarser stand-in of its species (`tree S far 1` to `3` in the same pack),
//! cross-fading between them. Camera scripts walk, turn, look from above, fly through it and fly
//! out from it on a fixed clock, so runs repeat; each frame's figures go into a [`Run`].
//!
//! Switches (all optional): `--synthetic`, `--trees N`, `--species N`, `--grass-density D` (blades
//! per m^2), `--no-grass`, `--grass-range M`, `--grass-full M`, `--grass-tufts M`, `--exact-blades N`,
//! `--chords N`, `--cast-fade M`, `--cast-range M` (see [`GrassSettings`]), `--dlss` (ray reconstruction
//! at the render size that suits the extent), `--upscale quality|balanced|performance` (that render
//! size as a named mode), `--parts all|trunk`, `--poses-per-variant N`,
//! `--pose-stride`, `--no-part-animation`, `--rt-range M`, `--animation-range M`,
//! `--directional-lights L,T`, `--sw-raster-px P`, `--lod0-only`, `--world-km K`, `--world-density
//! N` (trees per km^2 outside the tile), `--particles N`, `--pond-lamps N` (shadowed sphere lights
//! 1 m over the pond in front of the shore, which light the water's bed and its in-scatter through
//! its surface), `--no-pond` (no water: the scene holds no solid glass), `--stream-load`,
//! `--no-chain`, `--extent WxH`, `--partition-sah`, `--merge-resident` (share nearby static DAG
//! builds), `--script NAME` (walk, turn, overview, flythrough, flyout, shore, lakeside),
//! `--script-frames N`, `--pond-dispersion` (split wavelengths at the pond), `--grove FILE` (repeat
//! for each GLB or USD tree, Y up in meters: its foliage switches to cards and a proxy with
//! distance, and what a skin moves rigidly sways in the wind). `--grove-node NAME` selects matching
//! GLB subtrees, each a tree of its own, or a prim path relative to the USD default prim, wherever
//! they stand in the file. Otherwise the GLB scene or USD stage is one tree, so a file of several
//! variants or levels of detail needs it, or they all stand in one place. With no `ORR_CONTENT`,
//! Lakeside uses generated trees for the surrounding forest. `--exact-frame N` and `--exact-frames
//! K` (the first of the first script's frames whose passes are timed exactly, with
//! `Renderer::set_exact_timing`, and how many, 3 unless given; they are not samples),
//! `--stage-passes`
//! (`ViewLighting::stage_passes`: each stage of the path loop and each froxel kernel in a pass of
//! its own), `--sparse-paths` (`ViewLighting::sparse_paths`), `--raster` (raster the view in place
//! of tracing its camera rays), `--update-block N`
//! (`WorldCacheSettings::update_block`), `--ev100 V` (a fixed exposure, so images of two runs
//! compare like with like; the last frame logs the adapted one to pick it from),
//! `--froxel-shadowed-lights N` (`MediaSettings::froxel_shadowed_lights`), `--counter-frame N`
//! (with the `nsight-perf` feature: the frame of the first script whose per-pass Nsight Perf SDK
//! counters the run collects, when the device has `Caps::perf_counters`) and `--counter-metrics
//! A,B,...` (the metrics it collects, by the SDK's names, `DEFAULT_COUNTER_METRICS` unless given).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytemuck::Zeroable;
use orr::gpu::{
    Allocation, Blend, ColorMask, ColorTarget, CompareOp, DepthAttachment, DepthLoad, DepthTarget,
    Device, Format, GpuPtr, Hazards, MemoryKind, MeshPipeline, MeshPipelineDesc, QueueKind,
    RasterState, ShaderStage, SpecData, Stages, StoreOp, Texture, TextureDesc, TextureMemory,
    TextureUsage, TimelinePoint,
};
use orr::lighting::{
    LightingStats, MediaSettings, MediaStats, SceneLightingSettings, ViewLighting,
    WorldCacheSettings,
};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec3, Mat3, Mat4, Quat, UVec2, Vec3};
use orr::output::{
    Display, DisplayRequest, Exposure, Reconstruction, ScreenshotRequest, UpscaleMode,
    UpscaleQuality, ViewOutput,
};
use orr::pack::material::{Material, slot};
use orr::pack::mesh::MeshInfo;
use orr::pack::model::ModelInfo;
use orr::pack::{Aabb, AffineRows, Archive, AssetId, Target};
use orr::scene::{
    BoundTexture, ClusterTopology, CopyVariant, DirectionalLight, DiscProfile, FrameStats,
    FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, Light, LightId,
    LoadState, MaterialGpu, MaterialWriter, ModelId, MountId, Opacity, OpaquePass, PackSource,
    PipelineId, Pose, ProducerDesc, ProducerId, ProducerUpdate, Projection, RendererDesc,
    SceneCompute, SceneDesc, SceneId, TextureFilter, TransformGroupDesc, TransformGroupId,
    TransparencyPass, ViewHistoryId,
};
use orr::{FrameDesc, LitView, Renderer, SceneWriter, ViewHooks, ViewTarget};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState, MAX_SKY_LIGHTS};
use orr_cook::{ArchiveSpec, AssetSpec, LodMode, Manifest, MeshSettings, Source};
use orr_cook::{TextureSettings, Usage};
use orr_terrain::grass::{
    self, FrameInput, Grass, GrassDesc, GrassSettings, Palette, Pipelines, Sun, Wind,
};

use crate::field::{Heights, Slab, Terrain, patch_triangles};
use crate::linked_grass::{KERNELS, drawn, surface};
use crate::mesh::MeshBuilder;
use crate::shaders::types::Meadow;
use crate::shaders::{fireflies, glow, slab, sway, terrain};
use crate::window::Window;
use crate::{Capture, Options, Workers, device, entry_head, fixed_time, gray_png};

mod lakeside;

/// The tile's side, m; it spans -TILE / 2 to TILE / 2 on x and z.
const TILE: f32 = 1024.0;
/// Height samples per m on the tile.
const TILE_SPACING: f32 = 1.0;
/// Patches of 8 m on the tile.
const TILE_PATCH: f32 = 8.0;
/// Far terrain, past the tile under `--world-km`: samples and patches.
const FAR_SPACING: f32 = 8.0;
const FAR_PATCH: f32 = 64.0;
/// The meadow: a 100 m square free of trees from its first corner, across the trail.
const MEADOW: [f32; 2] = [-150.0, -70.0];
const MEADOW_SIDE: f32 = 100.0;
/// The pond: a 200 m square of water around its center, in a basin.
const POND: [f32; 2] = [160.0, -150.0];
const POND_SIDE: f32 = 200.0;
/// Height of the pond's waves over its level, m.
const WAVES: f32 = 0.04;
/// A trail along x at this z, kept free of trees, for the walk.
const TRAIL_Z: f32 = -20.0;
const EYE_HEIGHT: f32 = 1.7;
const WALK_SPEED: f32 = 1.4;
const FOV_Y: f32 = 0.9;
/// World cells, 2^8 = 256 m.
const CELL_LOG2: u32 = 8;
const CELL: f32 = 256.0;
const PARTICLES_PER_CLUSTER: u32 = 16;
/// The swarm of particles: its center and radius over the meadow.
const SWARM_RADIUS: f32 = 40.0;

const TERRAIN: ProducerId = ProducerId(0);
const FAR_TERRAIN: ProducerId = ProducerId(1);
const GRASS: ProducerId = ProducerId(2);
const WATER: ProducerId = ProducerId(3);
const PARTICLES: ProducerId = ProducerId(4);

const MOON: &str = "dense vegetation moon";
const LEAF: &str = "tex/leaf";

/// The sun: low in the south-west, ahead and left of the walk.
const SUN_ELEVATION: f32 = 0.2;
const SUN_AZIMUTH: f32 = 2.6;
/// The sun's beam over the sky's light on level ground, about what a clear sky gives with the sun
/// this low.
const SUN_OVER_SKY: f32 = 5.0;
const MOON_ILLUMINANCE: Vec3 = Vec3::new(0.3, 0.3, 0.3);
const MOON_RADIUS: f32 = 0.004_5;
/// The terrain's color, which the atmosphere's ground carries on to the horizon.
const SOIL: [f32; 3] = [0.3, 0.26, 0.18];

/// A camera script, on a fixed 60 Hz clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Script {
    /// Along the trail at eye height, looking ahead, from the forest into the meadow.
    Walk,
    /// Standing on the trail, then a 180-degree turn in half a second.
    Turn,
    /// From 300 m up, circling the tile's center.
    Overview,
    /// Across the tile at 25 m, twice walking speed.
    Flythrough,
    /// From the forest's edge out to 8 km in a minute, climbing, looking back at it.
    Flyout,
    /// Standing on the pond's north-west shore at eye height, looking south-east across the
    /// water at the trees beyond, panning slowly. Not among [`Script::ALL`].
    Shore,
    /// Along a rocky bank, looking through a grove and across the shallows.
    Lakeside,
}

impl Script {
    pub const ALL: [Script; 5] = [
        Script::Walk,
        Script::Turn,
        Script::Overview,
        Script::Flythrough,
        Script::Flyout,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Script::Walk => "walk",
            Script::Turn => "turn",
            Script::Overview => "overview",
            Script::Flythrough => "flythrough",
            Script::Flyout => "flyout",
            Script::Shore => "shore",
            Script::Lakeside => "lakeside",
        }
    }

    fn parse(s: &str) -> Self {
        Self::ALL
            .into_iter()
            .chain([Script::Shore, Script::Lakeside])
            .find(|c| c.name() == s)
            .unwrap_or_else(|| panic!("unknown script {s}"))
    }

    /// The eye and the point it looks at, `t` s into the script.
    fn camera(self, h: &Heights, t: f32) -> (Vec3, Vec3) {
        let ground = |x: f32, z: f32| h.at(x, z);
        match self {
            Script::Walk => {
                let x = -175.0 + WALK_SPEED * t;
                let eye = Vec3::new(x, ground(x, TRAIL_Z) + EYE_HEIGHT, TRAIL_Z);
                let yaw = 0.25 * (0.4 * t).sin();
                let ahead = Vec3::new(yaw.cos(), 0.0, yaw.sin()) * 12.0;
                let target = eye + ahead + Vec3::Y * (ground(x + 12.0, TRAIL_Z) - eye.y + 2.5);
                (eye, target)
            }
            Script::Turn => {
                let x = -100.0;
                let eye = Vec3::new(x, ground(x, TRAIL_Z) + EYE_HEIGHT, TRAIL_Z);
                let turn = ((t - 0.5) / 0.5).clamp(0.0, 1.0);
                let yaw = std::f32::consts::PI * turn;
                (eye, eye + Vec3::new(yaw.cos(), 0.1, yaw.sin()) * 10.0)
            }
            Script::Overview => {
                let a = 0.8 + 0.05 * t;
                let eye = Vec3::new(a.cos() * 400.0, 300.0 + ground(0.0, 0.0), a.sin() * 400.0);
                (eye, Vec3::new(0.0, ground(0.0, 0.0), 0.0))
            }
            Script::Flyout => {
                let out = Vec3::new(1.0, 0.0, 0.6).normalize();
                let d = 8000.0 * (t / 60.0).min(1.0);
                let eye = out * d + Vec3::Y * (ground(0.0, 0.0) + 20.0 + 0.05 * d);
                (eye, Vec3::new(0.0, ground(0.0, 0.0), 0.0))
            }
            Script::Flythrough => {
                let s = -420.0 + 2.0 * WALK_SPEED * t * std::f32::consts::FRAC_1_SQRT_2;
                let eye = Vec3::new(s, ground(s, s) + 25.0, s);
                (eye, eye + Vec3::new(30.0, -8.0, 30.0))
            }
            Script::Lakeside => lakeside::camera(h, t),
            Script::Shore => {
                let (x, z) = (100.0, -85.0);
                let eye = Vec3::new(x, ground(x, z) + EYE_HEIGHT, z);
                let yaw = -0.96 + 0.15 * (0.3 * t).sin();
                (
                    eye,
                    eye + Vec3::new(yaw.cos() * 12.0, -1.2, yaw.sin() * 12.0),
                )
            }
        }
    }
}

/// Which parts the animation kernel moves; deeper parts always ride on their parents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Parts {
    /// Every part flutters about its own base.
    All,
    /// Only the parts on the trunk (the body) flutter.
    Trunk,
}

/// What the scene holds and how it runs, from the command line.
#[derive(Clone, Debug)]
pub struct Settings {
    pub synthetic: bool,
    pub trees: u32,
    pub species: u32,
    /// Whether the meadow has grass.
    pub grass: bool,
    pub blades: GrassSettings,
    /// Lit views go through DLSS ray reconstruction.
    pub dlss: bool,
    /// How far below its output a view that goes through it renders.
    pub upscale: UpscaleQuality,
    pub parts: Parts,
    pub poses_per_variant: u32,
    pub pose_stride: bool,
    pub part_animation: bool,
    pub rt_range: f32,
    pub animation_range: f32,
    /// Limb-darkened and textured directional lights.
    pub directional_lights: (u32, u32),
    pub sw_raster_px: f32,
    pub lod0_only: bool,
    pub world_km: f32,
    pub world_density: f32,
    pub particles: u32,
    /// Shadowed sphere lights 1 m over the pond, in a row along the shore script's view.
    pub pond_lamps: u32,
    /// The pond's water, the scene's only solid glass.
    pub pond: bool,
    pub pond_dispersion: bool,
    pub grove: Vec<PathBuf>,
    pub grove_node: Option<String>,
    pub partition_sah: bool,
    pub merge_resident: bool,
    pub stream_load: bool,
    /// Trees switch to coarser stand-ins with distance, where the packs hold them.
    pub chain: bool,
    pub extent: [u32; 2],
    pub scripts: Vec<Script>,
    /// Frames per script; `None` runs the window's script until it closes.
    pub script_frames: Option<u64>,
    /// The first of the first script's frames whose passes are timed exactly.
    pub exact_frame: Option<u64>,
    /// How many frames from `exact_frame` on are timed exactly.
    pub exact_frames: u64,
    /// `ViewLighting::stage_passes`.
    pub stage_passes: bool,
    /// `ViewLighting::sparse_paths`.
    pub sparse_paths: bool,
    /// `ViewLighting::traced_primary` off.
    pub raster: bool,
    /// `WorldCacheSettings::update_block`.
    pub update_block: u32,
    /// A fixed exposure in place of the automatic one.
    pub ev100: Option<f32>,
    /// `MediaSettings::froxel_shadowed_lights`.
    pub froxel_shadowed_lights: u32,
    /// The frame of the first script that is replayed as a counter frame.
    #[cfg(feature = "nsight-perf")]
    pub counter_frame: Option<u64>,
    /// The counter frame's metrics, by the SDK's names.
    #[cfg(feature = "nsight-perf")]
    pub counter_metrics: Vec<String>,
}

impl Settings {
    /// The defaults, then `rest` over them.
    pub fn parse(rest: &[String]) -> Self {
        let mut s = Self {
            synthetic: false,
            trees: 10_000,
            species: 4,
            grass: true,
            blades: GrassSettings::default(),
            dlss: false,
            upscale: UpscaleQuality::Auto,
            parts: Parts::All,
            poses_per_variant: 8,
            pose_stride: false,
            part_animation: true,
            rt_range: 400.0,
            animation_range: 50.0,
            directional_lights: (1, 1),
            sw_raster_px: RendererDesc::default().software_raster_pixels,
            lod0_only: false,
            world_km: 1.0,
            world_density: 400.0,
            particles: 320,
            pond_lamps: 0,
            pond: true,
            pond_dispersion: false,
            grove: Vec::new(),
            grove_node: None,
            partition_sah: false,
            merge_resident: false,
            stream_load: false,
            chain: true,
            extent: [1920, 1080],
            scripts: vec![Script::Walk],
            script_frames: None,
            exact_frame: None,
            exact_frames: 3,
            stage_passes: false,
            sparse_paths: false,
            raster: false,
            update_block: WorldCacheSettings::default().update_block,
            ev100: None,
            froxel_shadowed_lights: MediaSettings::default().froxel_shadowed_lights,
            #[cfg(feature = "nsight-perf")]
            counter_frame: None,
            #[cfg(feature = "nsight-perf")]
            counter_metrics: orr::gpu::DEFAULT_COUNTER_METRICS
                .iter()
                .map(|&m| m.to_owned())
                .collect(),
        };
        let mut args = rest.iter();
        while let Some(a) = args.next() {
            let mut value = || {
                args.next()
                    .unwrap_or_else(|| panic!("{a} takes a value"))
                    .as_str()
            };
            let number = |v: &str| -> f32 { v.parse().unwrap_or_else(|_| panic!("{a} {v}")) };
            match a.as_str() {
                "--synthetic" => s.synthetic = true,
                "--trees" => s.trees = number(value()) as u32,
                "--species" => s.species = number(value()) as u32,
                "--grass-density" => s.blades.density = number(value()),
                "--grass-range" => s.blades.range = number(value()),
                "--grass-full" => s.blades.full = number(value()),
                "--grass-tufts" => s.blades.tuft_start = number(value()),
                "--tuftedness" => s.blades.tuftedness = [0.0, 1.0].map(|_| number(value())),
                "--exact-blades" => s.blades.exact_blades = number(value()) as u32,
                "--chords" => s.blades.chords = number(value()) as u32,
                "--cast-fade" => s.blades.cast_fade = number(value()),
                "--cast-range" => s.blades.cast_range = number(value()),
                "--no-grass" => s.grass = false,
                "--dlss" => s.dlss = true,
                "--upscale" => {
                    s.upscale = UpscaleQuality::Fixed(match value() {
                        "quality" => UpscaleMode::Quality,
                        "balanced" => UpscaleMode::Balanced,
                        "performance" => UpscaleMode::Performance,
                        v => panic!("--upscale quality|balanced|performance, not {v}"),
                    });
                }
                "--parts" => {
                    s.parts = match value() {
                        "all" => Parts::All,
                        "trunk" => Parts::Trunk,
                        v => panic!("--parts all|trunk, not {v}"),
                    }
                }
                "--poses-per-variant" => s.poses_per_variant = (number(value()) as u32).max(1),
                "--pose-stride" => s.pose_stride = true,
                "--no-part-animation" => s.part_animation = false,
                "--rt-range" => s.rt_range = number(value()),
                "--animation-range" => s.animation_range = number(value()),
                "--directional-lights" => {
                    let v = value();
                    let (l, t) = v.split_once(',').expect("--directional-lights L,T");
                    s.directional_lights = (number(l) as u32, number(t) as u32);
                }
                "--sw-raster-px" => s.sw_raster_px = number(value()),
                "--lod0-only" => s.lod0_only = true,
                "--world-km" => s.world_km = number(value()).max(1.0),
                "--world-density" => s.world_density = number(value()),
                "--particles" => s.particles = number(value()) as u32,
                "--pond-lamps" => s.pond_lamps = number(value()) as u32,
                "--no-pond" => s.pond = false,
                "--pond-dispersion" => s.pond_dispersion = true,
                "--grove" => s.grove.push(value().into()),
                "--grove-node" => s.grove_node = Some(value().to_owned()),
                "--partition-sah" => s.partition_sah = true,
                "--merge-resident" => s.merge_resident = true,
                "--stream-load" => s.stream_load = true,
                "--no-chain" => s.chain = false,
                "--extent" => s.extent = crate::parse_extent(value()),
                "--script" => s.scripts = vec![Script::parse(value())],
                "--script-frames" => s.script_frames = Some(number(value()) as u64),
                "--exact-frame" => s.exact_frame = Some(number(value()) as u64),
                "--exact-frames" => s.exact_frames = number(value()) as u64,
                "--stage-passes" => s.stage_passes = true,
                "--sparse-paths" => s.sparse_paths = true,
                "--raster" => s.raster = true,
                "--update-block" => s.update_block = number(value()) as u32,
                "--ev100" => s.ev100 = Some(number(value())),
                "--froxel-shadowed-lights" => {
                    s.froxel_shadowed_lights = number(value()) as u32;
                }
                #[cfg(feature = "nsight-perf")]
                "--counter-frame" => s.counter_frame = Some(number(value()) as u64),
                #[cfg(feature = "nsight-perf")]
                "--counter-metrics" => {
                    s.counter_metrics = value()
                        .split(',')
                        .map(|m| match m.trim() {
                            "" => panic!("--counter-metrics A,B,..., with no empty name"),
                            m => m.to_owned(),
                        })
                        .collect();
                }
                _ => panic!("unknown argument {a}"),
            }
        }
        assert!(
            s.species > 0 && s.poses_per_variant <= 256,
            "at least one species and at most 256 poses per variant"
        );
        let lakeside = s.scripts.contains(&Script::Lakeside);
        s.synthetic |= lakeside && std::env::var_os("ORR_CONTENT").is_none();
        assert!(
            s.grove.is_empty() || lakeside,
            "--grove requires --script lakeside"
        );
        assert!(
            s.grove_node.is_none() || !s.grove.is_empty(),
            "--grove-node requires --grove"
        );
        s
    }
}

// --- Content ----------------------------------------------------------------------------

/// Variants of each species.
const VARIANTS: u32 = 3;

/// One stand-in species' shape: height, crown radius, branches and leaves.
struct Species {
    height: f32,
    crown: f32,
    branches: u32,
    leaves: u32,
    leaf_size: f32,
}

const SPECIES: [Species; 4] = [
    Species {
        height: 22.0,
        crown: 3.0,
        branches: 32,
        leaves: 1600,
        leaf_size: 0.45,
    },
    Species {
        height: 16.0,
        crown: 6.0,
        branches: 24,
        leaves: 1400,
        leaf_size: 0.6,
    },
    Species {
        height: 12.0,
        crown: 4.5,
        branches: 20,
        leaves: 1000,
        leaf_size: 0.55,
    },
    Species {
        height: 7.0,
        crown: 3.5,
        branches: 12,
        leaves: 700,
        leaf_size: 0.5,
    },
];

/// A tree model's asset name.
fn tree_name(species: u32, variant: u32) -> String {
    format!("tree {species} {variant}")
}

/// Where each coarser stand-in of a tree takes over, in m from the focus.
const CHAIN_DISTANCES: [f32; 3] = [150.0, 400.0, 1000.0];

/// The asset name of a species' stand-in for chain step `step`, 1 to 3.
fn far_tree_name(species: u32, step: u32) -> String {
    format!("tree {species} far {step}")
}

/// A species' stand-in for chain step `step`: a trunk and a crown of solid balls stacked up
/// it, narrowing to the top, coarser each step. Section 0 bark, section 1 crown.
fn far_tree(species: u32, step: u32) -> orr_cook::MeshInput {
    let s = &SPECIES[species as usize];
    let mut m = MeshBuilder::default();
    let trunk = s.height * 0.02;
    let rings = [8, 5, 3][step as usize - 1];
    m.tube(
        0,
        Vec3::ZERO,
        Vec3::Y * s.height * 0.6,
        trunk,
        trunk * 0.5,
        rings,
        1,
    );
    let crown_base = s.height * 0.35;
    let radius = s.crown * 0.55;
    let balls = ((s.height - crown_base) / (1.6 * radius)).ceil().max(1.0) as u32;
    for b in 0..balls {
        let t = (b as f32 + 0.5) / balls as f32;
        let y = crown_base + (s.height - crown_base) * t;
        m.sphere(1, Vec3::Y * y, radius * (1.0 - 0.5 * t), rings);
    }
    m.finish()
}

/// A small xorshift generator, so content and placement repeat.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    /// A uniform number in [0, 1).
    pub fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 40) as f32 / (1u64 << 24) as f32
    }

    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (hi - lo) * self.unit()
    }
}

/// A stand-in tree: section 0 bark, section 1 leaves under the leaf mask. The trunk is the
/// body; part `b + 1` is branch `b`, pivoted where it leaves the trunk, and part
/// `branches + b + 1` its twig, pivoted partway along it. Leaves sit on branches and twigs.
fn tree(species: u32, variant: u32) -> orr_cook::MeshInput {
    let s = &SPECIES[species as usize];
    let mut rng = Rng::new(u64::from(species * 16 + variant + 1));
    let mut m = MeshBuilder::default();
    let trunk = s.height * 0.02;
    m.tube(
        0,
        Vec3::ZERO,
        Vec3::Y * s.height,
        trunk,
        trunk * 0.3,
        16,
        12,
    );
    let crown_base = s.height * 0.35;
    // Per branch: its part's pivot and tip, then its twig's.
    let mut limbs = Vec::new();
    for b in 0..s.branches {
        let t = b as f32 / s.branches as f32;
        let y = crown_base + (s.height - crown_base) * t * 0.95;
        let yaw = b as f32 * 2.399 + rng.range(-0.3, 0.3);
        let reach = s.crown * (1.0 - 0.7 * t) * rng.range(0.8, 1.1);
        let base = Vec3::new(0.0, y, 0.0);
        let dir = Vec3::new(yaw.cos(), rng.range(0.2, 0.6), yaw.sin()).normalize();
        let tip = base + dir * reach;
        m.part(b as u16 + 1, base);
        m.tube(0, base, tip, trunk * 0.35, trunk * 0.08, 8, 4);
        let fork = base.lerp(tip, 0.6);
        let side = Vec3::new(-dir.z, 0.3, dir.x).normalize()
            * if b.is_multiple_of(2) { 1.0 } else { -1.0 };
        let twig = fork + (dir + side).normalize() * reach * 0.45;
        m.part((s.branches + b) as u16 + 1, fork);
        m.tube(0, fork, twig, trunk * 0.12, trunk * 0.04, 6, 2);
        limbs.push([(base, tip), (fork, twig)]);
    }
    for l in 0..s.leaves {
        let b = l % s.branches;
        let on_twig = (l / s.branches) % 2 == 1;
        let (base, tip) = limbs[b as usize][usize::from(on_twig)];
        let along = base.lerp(tip, rng.range(0.4, 1.0));
        let offset = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-0.6, 0.8),
            rng.range(-1.0, 1.0),
        ) * s.crown
            * 0.2;
        let normal = Vec3::new(
            rng.range(-1.0, 1.0),
            rng.range(-0.2, 1.0),
            rng.range(-1.0, 1.0),
        )
        .normalize_or(Vec3::Y);
        let part = if on_twig { s.branches + b } else { b };
        m.part(part as u16 + 1, base);
        m.leaf(1, along + offset, normal, s.leaf_size);
    }
    m.finish()
}

/// The pack every run cooks in process: the moon's albedo and, with `--synthetic`,
/// the stand-in trees under their leaf mask.
fn cook(settings: &Settings) -> Arc<[u8]> {
    let started = Instant::now();
    let dir = std::env::temp_dir().join(format!("orr-dense-vegetation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let texture = |name: &str, path: PathBuf, usage: Usage| AssetSpec {
        name: name.into(),
        source: Source::Texture {
            path,
            settings: TextureSettings {
                usage,
                ..TextureSettings::default()
            },
        },
    };
    // Maria on a bright disc.
    let moon = dir.join("moon.png");
    gray_png(&moon, 64, |u, v| {
        let mare = |cu: f32, cv: f32, r: f32| ((u - cu).powi(2) + (v - cv).powi(2)) < r * r;
        if mare(0.35, 0.4, 0.15) || mare(0.62, 0.55, 0.12) || mare(0.5, 0.75, 0.08) {
            90
        } else {
            190
        }
    });
    // Four leaves around the patch's center.
    let leaf = dir.join("leaf.png");
    gray_png(&leaf, 128, |u, v| {
        let (u, v) = (u - 0.5, v - 0.5);
        let a = v.atan2(u) * 2.0;
        let r = (u * u + v * v).sqrt();
        if r < 0.45 * a.cos().abs().sqrt() && r > 0.04 {
            255
        } else {
            0
        }
    });
    let mut assets = vec![
        texture(MOON, moon, Usage::Color),
        texture(LEAF, leaf, Usage::Linear1),
    ];
    if settings.synthetic {
        let bark = Material {
            base_color: crate::rec2020([0.35, 0.27, 0.2]).to_array(),
            specular_roughness: 0.8,
            ..Material::default()
        };
        let mut leaves = Material {
            base_color: crate::rec2020([0.18, 0.4, 0.12]).to_array(),
            alpha_mode: Material::MASK,
            alpha_cutoff: 0.5,
            double_sided: 1,
            ..Material::default()
        };
        leaves.textures[slot::OPACITY].texture = AssetId::from_name(LEAF);
        let crown = Material {
            base_color: crate::rec2020([0.16, 0.36, 0.11]).to_array(),
            specular_roughness: 0.9,
            ..Material::default()
        };
        for s in 0..settings.species.min(SPECIES.len() as u32) {
            for step in 1..=CHAIN_DISTANCES.len() as u32 {
                assets.push(AssetSpec {
                    name: far_tree_name(s, step),
                    source: Source::Mesh {
                        mesh: far_tree(s, step),
                        materials: vec![bark, crown],
                        settings: MeshSettings::default(),
                    },
                });
            }
            for v in 0..VARIANTS {
                assets.push(AssetSpec {
                    name: tree_name(s, v),
                    source: Source::Mesh {
                        mesh: tree(s, v),
                        materials: vec![bark, leaves],
                        settings: MeshSettings {
                            lod: LodMode::Discrete {
                                errors: vec![0.01, 0.05, 0.2, 0.8],
                            },
                            merge_level: Some(4),
                            ..MeshSettings::default()
                        },
                    },
                });
            }
        }
    }
    if settings.scripts.contains(&Script::Lakeside) {
        lakeside::rocks(&dir, &mut assets);
    }
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0);
    let _ = std::fs::remove_dir_all(&dir);
    log::info!(
        "cooked {:.1} MB in {:.1} s",
        pack.len() as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    pack
}

/// The cooked archives: every `.orr` file in `$ORR_CONTENT/cooked`.
fn cooked_archives() -> Vec<PathBuf> {
    let root = std::env::var_os("ORR_CONTENT")
        .map(PathBuf::from)
        .expect("ORR_CONTENT names the content directory; run with --synthetic without it");
    let dir = root.join("cooked");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "orr"))
        .collect();
    files.sort();
    assert!(!files.is_empty(), "no .orr archives in {}", dir.display());
    files
}

/// A tree model and what its pose kernel needs: its part count and, per part, the joint it
/// tilts about.
struct TreeModel {
    model: ModelId,
    /// How far it reaches from its trunk, m.
    crown: f32,
    parts: u32,
    joints: Vec<sway::Joint>,
}

/// The mesh header of model `name` in `archive`.
fn mesh_info(archive: &Archive, name: &str) -> Option<MeshInfo> {
    let model = ModelInfo::parse(&entry_head(archive, AssetId::from_name(name))?).ok()?;
    MeshInfo::parse(&entry_head(archive, model.header.mesh)?).ok()
}

/// How far a tree of `parts`, each its bounds and its transform in the tree's space, reaches from
/// its trunk, m.
fn crown(parts: impl IntoIterator<Item = (Aabb, Affine3)>) -> f32 {
    let ends = parts.into_iter().flat_map(|(b, at)| {
        let (lo, hi) = (Vec3::from(b.min), Vec3::from(b.max));
        let center = at.transform_point3((lo + hi) / 2.0);
        let half = at.matrix3.abs() * ((hi - lo) / 2.0);
        [center - half, center + half]
    });
    ends.fold(0.0, |r, p| r.max(p.x.abs()).max(p.z.abs()))
}

/// The parts of a tree, from its mesh header. Each part flutters about
/// its pivot, tilting about the horizontal axis across its limb: the line from its pivot to
/// its bounds' center. A part pivoted inside the body's bounds hangs on the body; any other
/// on the body-hung part whose bounds hold its pivot and whose limb passes nearest it.
fn tree_parts(mesh: &MeshInfo) -> (u32, Vec<sway::Joint>) {
    struct Limb {
        pivot: Vec3,
        center: Vec3,
        lo: Vec3,
        hi: Vec3,
    }
    let limbs: Vec<Limb> = mesh
        .parts
        .iter()
        .map(|p| {
            let (lo, hi) = (Vec3::from(p.bounds.min), Vec3::from(p.bounds.max));
            Limb {
                pivot: Vec3::from(p.pivot),
                center: (lo + hi) * 0.5,
                lo,
                hi,
            }
        })
        .collect();
    let holds = |l: &Limb, at: Vec3| at.cmpge(l.lo).all() && at.cmple(l.hi).all();
    let on_body: Vec<bool> = limbs
        .iter()
        .enumerate()
        .map(|(i, l)| i > 0 && holds(&limbs[0], l.pivot))
        .collect();
    let distance = |l: &Limb, at: Vec3| {
        let d = l.center - l.pivot;
        let t = ((at - l.pivot).dot(d) / d.length_squared().max(1e-12)).clamp(0.0, 1.0);
        (l.pivot + d * t).distance(at)
    };
    let mut joints = vec![sway::Joint {
        pivot: [0.0; 3],
        parent: 0,
        axis: [0.0; 3],
        _pad0: 0.0,
    }];
    for (i, l) in limbs.iter().enumerate().skip(1) {
        let out = (l.center - l.pivot) * Vec3::new(1.0, 0.0, 1.0);
        let axis = if out.length() < 1e-3 {
            Vec3::ZERO
        } else {
            Vec3::Y.cross(out).normalize()
        };
        let parent = if on_body[i] {
            0
        } else {
            (1..limbs.len())
                .filter(|&k| on_body[k] && holds(&limbs[k], l.pivot))
                .min_by(|&a, &b| {
                    distance(&limbs[a], l.pivot).total_cmp(&distance(&limbs[b], l.pivot))
                })
                .unwrap_or(0) as u32
        };
        joints.push(sway::Joint {
            pivot: l.pivot.to_array(),
            parent,
            axis: axis.to_array(),
            _pad0: 0.0,
        });
    }
    (mesh.parts.len() as u32, joints)
}

// --- Terrain ------------------------------------------------------------------------------

/// The hills at (x, z) without their smallest bumps, with a basin under the pond.
fn hills(x: f32, z: f32) -> f32 {
    let (dx, dz) = (x - POND[0], z - POND[1]);
    4.0 * (0.011 * x).sin() * (0.009 * z).cos() + 1.5 * (0.031 * x + 0.02 * z).sin()
        - 3.0 * (-(dx * dx + dz * dz) / (2.0 * 70.0 * 70.0)).exp()
}

/// Ground height at (x, z): rolling hills, raised to a bank wherever they fall below the pond's
/// water around it.
fn ground(x: f32, z: f32) -> f32 {
    let (dx, dz) = (x - POND[0], z - POND[1]);
    let turn = dz.atan2(dx);
    // From the middle, along a shore that is no circle.
    let out = dx.hypot(dz) + 4.0 * (3.0 * turn + 1.0).sin() + 2.0 * (7.0 * turn).sin();
    let bank = smoothstep(60.0, 95.0, out) * (1.0 - smoothstep(150.0, 280.0, out));
    let h = hills(x, z);
    h + bank * (water_level() + BANK - h).max(0.0) + 0.4 * (0.13 * x).sin() * (0.11 * z).cos()
}

/// Height of the pond's lowest bank over its water, m, before the ground's bumps.
const BANK: f32 = 0.9;

fn smoothstep(lo: f32, hi: f32, v: f32) -> f32 {
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Height of the atmosphere's ground plane, m: below the lowest [`ground`] can reach, 4 + 1.5 +
/// 0.4 + 3 m under 0, so no eye or surface lies under it.
const AIR_FLOOR: f64 = -9.0;

/// The water's level: over the basin's floor.
fn water_level() -> f32 {
    hills(POND[0], POND[1]) + 1.5
}

fn inside(p: [f32; 2], corner: [f32; 2], side: f32, margin: f32) -> bool {
    (0..2).all(|i| p[i] > corner[i] - margin && p[i] < corner[i] + side + margin)
}

/// Whether a tree may stand at (x, z): not on the trail, in the meadow, on the pond's near shores
/// or in its water.
fn plantable(x: f32, z: f32) -> bool {
    let pond = [POND[0] - POND_SIDE / 2.0, POND[1] - POND_SIDE / 2.0];
    (z - TRAIL_Z).abs() > 2.5
        && !inside([x, z], MEADOW, MEADOW_SIDE, 3.0)
        && !inside([x, z], pond, POND_SIDE, -20.0)
        && !(inside([x, z], pond, POND_SIDE, 0.0) && ground(x, z) < water_level() + 0.3)
}

// --- Directional lights --------------------------------------------------------------------

/// The grass over the tile, 0 to 1 at each sample of its height raster: full in the open, thin
/// under the crowns of `trees`, each a stand with its models' crowns, and none on the trail or
/// under the pond.
fn grass_cover(heights: &Heights, pond: bool, trees: &[(&Stand, f32)]) -> Vec<f32> {
    let side = heights.side as usize;
    let at = |i: usize, k: usize| heights.origin[k] + i as f32 * heights.spacing;
    let mut light = vec![1.0_f32; side * side];
    for (stand, crown) in trees {
        for t in &stand.at {
            let t = Affine3::from(*t);
            let (p, r) = (
                anchor(stand.cell) + t.translation,
                crown * t.matrix3.y_axis.length(),
            );
            let texels = |k: usize, v: f32| {
                let to =
                    |v: f32| ((v - heights.origin[k]) / heights.spacing).clamp(0.0, side as f32);
                to(v - r).ceil() as usize..to(v + r).ceil() as usize
            };
            for z in texels(1, p.z) {
                for x in texels(0, p.x) {
                    let d = (at(x, 0) - p.x).hypot(at(z, 1) - p.z);
                    light[z * side + x] *= 0.3 + 0.7 * smoothstep(0.3 * r, r, d);
                }
            }
        }
    }
    let corner = POND.map(|c| c - POND_SIDE / 2.0);
    for (i, v) in light.iter_mut().enumerate() {
        let (x, z) = (at(i % side, 0), at(i / side, 1));
        let shore = if pond && inside([x, z], corner, POND_SIDE, 0.0) {
            smoothstep(0.0, 0.4, heights.at(x, z) - water_level())
        } else {
            1.0
        };
        *v = smoothstep(0.1, 0.9, *v) * smoothstep(0.5, 1.8, (z - TRAIL_Z).abs()) * shore;
    }
    light
}

/// Unit direction to limb-darkened light `i`: the sun, then others spread around the sky.
fn sun_direction(i: u32) -> Vec3 {
    let az = SUN_AZIMUTH + i as f32 * 2.1;
    let el = SUN_ELEVATION + i as f32 * 0.15;
    Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin())
}

/// Unit direction to textured light `i`, high in the sky across from the sun.
fn moon_direction(i: u32) -> Vec3 {
    let az = SUN_AZIMUTH + std::f32::consts::PI + i as f32 * 0.7;
    let el = 0.6 + i as f32 * 0.12;
    Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin())
}

// --- The scene ---------------------------------------------------------------------------

/// The trees of one model in one cell, as transforms from the cell's anchor.
struct Stand {
    model: usize,
    cell: (i32, i32),
    at: Vec<AffineRows>,
}

/// A tree model's GPU-written pose group and what its pose kernel reads.
struct Poses {
    group: TransformGroupId,
    blocks: u32,
    parts: u32,
    joints: Allocation<sway::Joint>,
}

/// The dense vegetation test scene loaded into a renderer.
struct DenseVegetation {
    scene: SceneId,
    history: ViewHistoryId,
    /// The first sun, if any.
    sun: Option<LightId>,
    /// The frame id the scene was created in.
    frame: u64,
    tree_count: u32,
    settings: Settings,
    heights: Heights,
    far: Option<(Heights, Terrain)>,
    land: Terrain,
    /// The middle of the meadow.
    swarm: [f32; 2],
    /// The ground as the grass and the swarm read it, one for each frame in flight and one more.
    meadows: Allocation<Meadow>,
    /// This frame's.
    meadow: GpuPtr<Meadow>,
    /// How much grass grows over the tile (`grass_cover`).
    _cover: Option<Heights>,
    grass: Option<Grass>,
    water: Option<Slab>,
    poses: Vec<Poses>,
    grove_sway: Option<lakeside::Sway>,
    kernels: Kernels,
    glow: MeshPipeline,
    stream_pack: Option<PackSource>,
    streaming: Option<MountId>,
    sky: AtmosphereState,
}

const GRASS_KERNELS: grass::Kernels = grass::Kernels {
    items: &crate::grass::blade_items::MODULE,
    draw: &crate::grass::blade_draw::MODULE,
    casters: &crate::grass::blade_casters::MODULE,
};

/// The meadow's grass: green, with some blades dry.
fn palette() -> Palette {
    Palette {
        live: [0.222, 0.343, 0.106],
        dry: [0.414, 0.435, 0.171],
        dead_share: 0.25,
        color_jitter: 0.15,
        height_variance: 0.3,
        dead_patch_size: 6.0,
        root: [0.333, 0.409, 0.185],
        tip_dryness: 0.8,
        roughness: [0.55, 0.85],
    }
}

struct Kernels {
    terrain: PipelineId,
    water: PipelineId,
    fireflies: PipelineId,
    sway: PipelineId,
}

fn cell_of(x: f32, z: f32) -> (i32, i32) {
    ((x / CELL).floor() as i32, (z / CELL).floor() as i32)
}

fn anchor(cell: (i32, i32)) -> Vec3 {
    Vec3::new(
        (cell.0 as f32 + 0.5) * CELL,
        0.0,
        (cell.1 as f32 + 0.5) * CELL,
    )
}

/// The forest: trees on a jittered grid over the tile at `trees` per km^2, then past it to
/// the world's edge at `world_density`, grouped by cell and model.
fn plant(settings: &Settings, models: usize, heights: &dyn Fn(f32, f32) -> f32) -> Vec<Stand> {
    let mut rng = Rng::new(5);
    let mut stands: Vec<Stand> = Vec::new();
    let mut place = |x: f32, z: f32, rng: &mut Rng| {
        if !plantable(x, z) {
            return;
        }
        let model = ((rng.unit() * models as f32) as usize).min(models - 1);
        let cell = cell_of(x, z);
        let turn = Mat3::from_rotation_y(rng.range(0.0, std::f32::consts::TAU));
        let at = Vec3::new(x, heights(x, z) - 0.1, z) - anchor(cell);
        let t = Affine3::from_mat3_translation(turn * rng.range(0.8, 1.2), at).into();
        match stands
            .iter_mut()
            .find(|s| s.cell == cell && s.model == model)
        {
            Some(s) => s.at.push(t),
            None => stands.push(Stand {
                model,
                cell,
                at: vec![t],
            }),
        }
    };
    let grid = |count: f32, side: f32| (side / count.sqrt().max(1.0)).max(1.0);
    let spacing = grid(settings.trees as f32, TILE);
    let n = (TILE / spacing) as u32;
    for j in 0..n {
        for i in 0..n {
            let x = -TILE / 2.0 + (i as f32 + rng.range(0.1, 0.9)) * spacing;
            let z = -TILE / 2.0 + (j as f32 + rng.range(0.1, 0.9)) * spacing;
            place(x, z, &mut rng);
        }
    }
    if settings.world_km > 1.0 && settings.world_density > 0.0 {
        let side = settings.world_km * 1000.0;
        let spacing = 1000.0 / settings.world_density.sqrt();
        let n = (side / spacing) as u32;
        for j in 0..n {
            for i in 0..n {
                let x = -side / 2.0 + (i as f32 + rng.range(0.1, 0.9)) * spacing;
                let z = -side / 2.0 + (j as f32 + rng.range(0.1, 0.9)) * spacing;
                if x.abs() > TILE / 2.0 || z.abs() > TILE / 2.0 {
                    place(x, z, &mut rng);
                }
            }
        }
    }
    stands.sort_by_key(|s| (s.cell, s.model));
    stands
}

/// Mounts `source`, rendering empty frames from `frame` until it has mounted; returns the
/// mount and the last frame id used.
fn mount(renderer: &mut Renderer, source: PackSource, mut frame: u64) -> (MountId, u64) {
    let m = renderer.mount(source);
    let start = Instant::now();
    while matches!(renderer.mount_state(m), LoadState::Pending) {
        frame += 1;
        let f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &[],
                display: None,
            })
            .expect("begin frame");
        f.end().expect("end frame");
        assert!(start.elapsed() < Duration::from_secs(600), "mount pending");
        std::thread::sleep(Duration::from_millis(1));
    }
    if let LoadState::Failed(e) = renderer.mount_state(m) {
        panic!("mount failed: {e}");
    }
    (m, frame)
}

/// The frame id the scene is created in, after its packs have mounted, so light sampling's
/// sequence repeats across runs.
const FIRST_FRAME: u64 = 1000;

/// The renderer's settings for `settings`.
fn renderer_desc(settings: &Settings) -> RendererDesc {
    RendererDesc {
        rt_merge_resident: settings.merge_resident,
        kernels: &KERNELS,
        cell_log2: CELL_LOG2,
        software_raster_pixels: settings.sw_raster_px,
        raster_error_pixels: if settings.lod0_only {
            0.0
        } else {
            RendererDesc::default().raster_error_pixels
        },
        ..RendererDesc::default()
    }
}

impl DenseVegetation {
    /// Cooks and mounts the content, then creates the scene and sets its entries in one
    /// frame.
    fn load(renderer: &mut Renderer, gpu: &Device, settings: &Settings) -> Self {
        let extras = cook(settings);
        let (extras_mount, mut frame) = mount(renderer, PackSource::Memory(Arc::clone(&extras)), 0);
        let archive = Archive::from_memory(Arc::clone(&extras)).expect("extras pack");
        let grove = lakeside::cook_grove(settings).map_or_else(Vec::new, |path| {
            let pack = Archive::open(&path).expect("grove pack");
            let (m, f) = mount(renderer, PackSource::File(path), frame);
            frame = f;
            if settings.chain {
                lakeside::set_chains(renderer, m, &pack);
            }
            lakeside::trees(renderer, m, &pack)
        });
        // Tree archives: the extras pack itself, or every cooked archive.
        let mut archives: Vec<(MountId, Archive, PackSource)> = Vec::new();
        if settings.synthetic {
            archives.push((extras_mount, archive, PackSource::Memory(extras)));
        } else {
            for path in cooked_archives() {
                let (m, f) = mount(renderer, PackSource::File(path.clone()), frame);
                frame = f;
                let archive = Archive::open(&path).expect("archive");
                archives.push((m, archive, PackSource::File(path)));
            }
        }
        let mut trees: Vec<TreeModel> = Vec::new();
        for s in 0..settings.species {
            for v in 0..VARIANTS {
                let name = tree_name(s, v);
                let found = archives.iter().find_map(|(m, a, _)| {
                    let mesh = mesh_info(a, &name)?;
                    let (parts, joints) = tree_parts(&mesh);
                    let model = renderer.model(*m, AssetId::from_name(&name)).ok()?;
                    // The species' stand-ins in the same pack, when it holds them all.
                    let chain: Option<Vec<(ModelId, f32)>> = (1..=CHAIN_DISTANCES.len() as u32)
                        .zip(CHAIN_DISTANCES)
                        .map(|(step, d)| {
                            let id = AssetId::from_name(&far_tree_name(s, step));
                            Some((renderer.model(*m, id).ok()?, d))
                        })
                        .collect();
                    if let Some(chain) = chain.filter(|_| settings.chain) {
                        renderer.set_chain(model, &chain).expect("tree chain");
                    }
                    Some(TreeModel {
                        model,
                        crown: crown(mesh.parts.iter().map(|p| (p.bounds, Affine3::IDENTITY))),
                        parts,
                        joints,
                    })
                });
                match found {
                    Some(t) => trees.push(t),
                    None => log::warn!("no model {name}"),
                }
            }
        }
        assert!(!trees.is_empty(), "no tree models");
        let stream_pack = archives.first().map(|(_, _, s)| s.clone());
        let lakeside = settings.scripts.contains(&Script::Lakeside);
        while frame < FIRST_FRAME {
            frame += 1;
            let f = renderer
                .begin_frame(FrameDesc {
                    time: fixed_time(frame),
                    scenes: &[],
                    display: None,
                })
                .expect("begin frame");
            f.end().expect("end frame");
        }
        if frame > FIRST_FRAME {
            log::warn!("mounting took {frame} frames; this run will not repeat others exactly");
        }

        let heights = Heights::new(
            gpu,
            (TILE / TILE_SPACING) as u32 + 1,
            TILE_SPACING,
            [-TILE / 2.0; 2],
            ground,
        )
        .expect("heights");
        let land = Terrain {
            patches: (TILE / TILE_PATCH) as u32,
            patch_size: TILE_PATCH,
            corner: [-TILE / 2.0; 2],
            hole: None,
        };
        let far = (settings.world_km > 1.0).then(|| {
            // A side of whole patch pairs keeps the patch grid on the tile's edges.
            let side = (settings.world_km * 1000.0 / (2.0 * FAR_PATCH)).ceil() * 2.0 * FAR_PATCH;
            let h = Heights::new(
                gpu,
                (side / FAR_SPACING) as u32 + 1,
                FAR_SPACING,
                [-side / 2.0; 2],
                ground,
            )
            .expect("far heights");
            let t = Terrain {
                patches: (side / FAR_PATCH) as u32,
                patch_size: FAR_PATCH,
                corner: [-side / 2.0; 2],
                hole: Some(([-TILE / 2.0; 2], TILE)),
            };
            (h, t)
        });
        let meadow = if lakeside { lakeside::MEADOW } else { MEADOW };
        let water = settings.pond.then(|| Slab {
            patches: (POND_SIDE / TILE_PATCH) as u32,
            patch_size: TILE_PATCH,
            corner: [POND[0] - POND_SIDE / 2.0, POND[1] - POND_SIDE / 2.0],
            level: water_level(),
            amplitude: WAVES,
        });

        let mut stands = plant(settings, trees.len(), &|x, z| {
            if x.abs() <= TILE / 2.0 && z.abs() <= TILE / 2.0 {
                heights.at(x, z)
            } else {
                far.as_ref()
                    .map_or_else(|| ground(x, z), |(h, _)| h.at(x, z))
            }
        });
        let mut imported = Vec::new();
        if lakeside {
            if grove.is_empty() {
                stands.extend(lakeside::grove(&heights, trees.len()));
            } else {
                imported = lakeside::grove(&heights, grove.len());
            }
        }
        let tree_count: u32 = stands
            .iter()
            .chain(&imported)
            .map(|s| s.at.len() as u32)
            .sum();
        let cover = settings.grass.then(|| {
            let shading: Vec<(&Stand, f32)> = stands
                .iter()
                .map(|s| (s, trees[s.model].crown))
                .chain(imported.iter().map(|s| (s, grove[s.model].crown)))
                .collect();
            let (side, spacing, origin) = (heights.side, heights.spacing, heights.origin);
            let cover = grass_cover(&heights, settings.pond, &shading);
            Heights::of(gpu, side, spacing, origin, cover).expect("grass cover")
        });
        let mut per_model = vec![0u32; trees.len()];
        for s in &stands {
            per_model[s.model] += s.at.len() as u32;
        }
        let (lights, textured) = settings.directional_lights;
        let scene = renderer
            .create_scene(
                &SceneDesc {
                    partition_sah: settings.partition_sah,
                    ..Default::default()
                },
                &SceneLightingSettings {
                    world_cache: WorldCacheSettings {
                        update_block: settings.update_block,
                        ..WorldCacheSettings::default()
                    },
                    ..SceneLightingSettings::default()
                },
            )
            .expect("scene");
        let history = renderer.create_view_history().expect("view history");
        let kernels = Kernels {
            terrain: compute(renderer, &terrain::MODULE),
            water: compute(renderer, &slab::MODULE),
            fireflies: compute(renderer, &fireflies::MODULE),
            sway: compute(renderer, &sway::MODULE),
        };
        let slots = u64::from(RendererDesc::default().frames_in_flight) + 1;
        let mut meadows = gpu
            .gpu_malloc::<Meadow>(MemoryKind::Upload, slots, "meadows")
            .expect("meadows");
        let raster = |h: Option<&Heights>| h.map_or_else(Zeroable::zeroed, Heights::raster);
        meadows
            .as_mut_slice()
            .expect("upload memory is mapped")
            .fill(Meadow {
                ground: heights.raster(),
                cover: raster(cover.as_ref()),
                far: raster(far.as_ref().map(|(heights, _)| heights)),
                origin: [0.0; 3],
                _pad0: 0,
            });
        let grass_pipelines = settings
            .grass
            .then(|| Pipelines::new(renderer, &GRASS_KERNELS).expect("grass pipelines"));
        let glow = gpu
            .create_mesh_pipeline(
                &MeshPipelineDesc {
                    task: None,
                    mesh: ShaderStage::new(gpu, &glow::MODULE, "mesh", SpecData::default())
                        .expect("glow mesh"),
                    pixel: Some(
                        ShaderStage::new(gpu, &glow::MODULE, "pixel", SpecData::default())
                            .expect("glow pixel"),
                    ),
                    colors: &[ColorTarget {
                        format: Format::Rgba16Float,
                        blend: Some(Blend::PREMULTIPLIED),
                        write: ColorMask::ALL,
                    }],
                    depth: Some(DepthTarget {
                        format: Format::D32Float,
                        compare: CompareOp::GreaterOrEqual,
                        write: false,
                    }),
                    raster: RasterState::default(),
                    samples: 1,
                },
                "dense vegetation particles",
            )
            .expect("particle pipeline");
        let atmosphere = Atmosphere {
            ground_albedo: crate::rec2020(SOIL),
            ..Atmosphere::earth(DVec3::new(0.0, AIR_FLOOR, 0.0), Vec3::Y)
        };
        let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
        sky.skip_fades();
        let moon = renderer
            .texture(extras_mount, AssetId::from_name(MOON))
            .expect("moon texture");
        let stones = if lakeside {
            lakeside::stone_models(renderer, extras_mount)
        } else {
            Vec::new()
        };

        frame += 1;
        let listed = [scene];
        let mut f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let material = |m: Material| MaterialGpu::new(&m, &[BoundTexture::NONE; slot::COUNT]);
        let (soil, pond, glowing) = {
            let mut mats = f.materials();
            let mut create = |m: Material| mats.create(&material(m)).expect("material");
            (
                create(Material {
                    base_color: crate::rec2020(SOIL).to_array(),
                    specular_roughness: 0.9,
                    surface: if settings.grass { surface::GROUND } else { 0 },
                    ..Material::default()
                }),
                create(Material {
                    base_color: [1.0; 3],
                    specular_roughness: 0.05,
                    specular_ior: 1.333,
                    transmission_weight: 1.0,
                    transmission_dispersion_scale: if settings.pond_dispersion { 1.0 } else { 0.0 },
                    ..Material::default()
                }),
                create(Material {
                    base_color: [0.1; 3],
                    emission_color: crate::rec2020([1.0, 0.8, 0.35]).to_array(),
                    emission_luminance: 4000.0,
                    ..Material::default()
                }),
            )
        };
        let mut poses = Vec::new();
        let mut grove_sway = None;
        let sun;
        {
            let mut w = f.scene(scene).expect("scene writer");
            if lakeside {
                if !grove.is_empty() {
                    grove_sway = Some(lakeside::plant_grove(&mut w, &grove, &imported, settings));
                }
                lakeside::scatter(&mut w, &heights, &stones, settings);
            }
            let world = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .expect("transform group");
            w.transforms(world, 0, 1).expect("transforms")[0] = Affine3::IDENTITY.into();

            let animated = settings.part_animation;
            for (i, t) in trees.iter().enumerate() {
                let blocks = if settings.pose_stride {
                    per_model[i]
                } else {
                    settings.poses_per_variant
                };
                let group = if animated && t.parts > 1 {
                    w.create_transform_group(&TransformGroupDesc {
                        count: (blocks * t.parts).max(1),
                        writer: GroupWriter::Gpu,
                        kind: GroupKind::Poses,
                        anchor: DVec3::ZERO,
                    })
                    .expect("pose group")
                } else {
                    TransformGroupId(0)
                };
                let mut joints = gpu
                    .gpu_malloc::<sway::Joint>(MemoryKind::Upload, t.joints.len() as u64, "joints")
                    .expect("joints");
                joints
                    .as_mut_slice()
                    .expect("joints")
                    .copy_from_slice(&t.joints);
                poses.push(Poses {
                    group,
                    blocks,
                    parts: t.parts,
                    joints,
                });
            }
            let mut first_copy = vec![0u32; trees.len()];
            let mut rng = Rng::new(11);
            for s in &stands {
                let n = s.at.len() as u32;
                let group = w
                    .create_transform_group(&TransformGroupDesc {
                        count: n,
                        writer: GroupWriter::Cpu,
                        kind: GroupKind::Placements,
                        anchor: anchor(s.cell).as_dvec3(),
                    })
                    .expect("transform group");
                w.transforms(group, 0, n)
                    .expect("transforms")
                    .copy_from_slice(&s.at);
                let p = &poses[s.model];
                let pose = (p.group != TransformGroupId(0)).then(|| {
                    if settings.pose_stride {
                        Pose {
                            group: p.group,
                            index: first_copy[s.model],
                            variants: 1,
                            stride: 1,
                        }
                    } else {
                        Pose {
                            group: p.group,
                            index: 0,
                            variants: settings.poses_per_variant,
                            stride: 0,
                        }
                    }
                });
                let range = w
                    .add_instances(&InstancesDesc {
                        model: trees[s.model].model,
                        copies: n,
                        transforms: group,
                        first: 0,
                        pose,
                        material_set: None,
                        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                        rt_range: settings.rt_range,
                        animation_range: if pose.is_some() {
                            settings.animation_range
                        } else {
                            0.0
                        },
                        user_tag: 0,
                    })
                    .expect("trees");
                if pose.is_some() && !settings.pose_stride && settings.poses_per_variant > 1 {
                    let variants: Vec<CopyVariant> = (0..n)
                        .map(|_| CopyVariant {
                            pose: (rng.unit() * settings.poses_per_variant as f32) as u8,
                            ..CopyVariant::default()
                        })
                        .collect();
                    w.copy_variants(range, 0, &variants).expect("variants");
                }
                first_copy[s.model] += n;
            }

            let patch = patch_triangles();
            let patch_topology = [ClusterTopology {
                vertex_count: 81,
                triangles: &patch,
            }];
            let octahedra = octahedra_triangles();
            let particle_topology = [ClusterTopology {
                vertex_count: 6 * PARTICLES_PER_CLUSTER,
                triangles: &octahedra,
            }];
            let (soil, pond, glowing) = ([soil], [pond], [glowing]);
            w.set_producer(
                TERRAIN,
                Some(&land.desc(&patch_topology, &soil, (world, 0))),
            )
            .expect("terrain");
            if let Some((_, t)) = far.as_ref() {
                w.set_producer(
                    FAR_TERRAIN,
                    Some(&t.desc(&patch_topology, &soil, (world, 0))),
                )
                .expect("far terrain");
            }
            let slab = water
                .as_ref()
                .map(|s| s.desc(&patch_topology, &pond, (world, 0)));
            w.set_producer(WATER, slab.as_ref()).expect("pond");
            let clusters = settings.particles.div_ceil(PARTICLES_PER_CLUSTER);
            if clusters > 0 {
                w.set_producer(
                    PARTICLES,
                    Some(&ProducerDesc {
                        max_clusters: clusters,
                        max_vertices: clusters * 6 * PARTICLES_PER_CLUSTER,
                        update: ProducerUpdate::EveryFrame,
                        topologies: &particle_topology,
                        materials: &glowing,
                        transform: (world, 0),
                        opacity: Opacity::Particle,
                        previous_positions: true,
                        ..ProducerDesc::default()
                    }),
                )
                .expect("particles");
            }

            // The lamps stand 4 m apart along the shore script's first view, closer where that
            // would take them past the far shore, over a bed at least 0.3 m under the water: the
            // shores rise over 1 m above it.
            let (eye, ahead) = Script::Shore.camera(&heights, 0.0);
            let along = (ahead - eye).with_y(0.0).normalize();
            let at = |d: f32| eye + along * d;
            let wet = |d: &f32| heights.at(at(*d).x, at(*d).z) < water_level() - 0.3;
            let mut steps = (0..1000).map(|i| i as f32 * 0.5).skip_while(|d| !wet(d));
            let near = steps.next().expect("the shore's view reaches the pond");
            let far = steps.take_while(wet).last().unwrap_or(near);
            let apart = ((far - near) / settings.pond_lamps as f32).min(4.0);
            for i in 0..settings.pond_lamps {
                let p = at(near + apart * i as f32);
                w.add_light(&Light::Sphere {
                    position: DVec3::new(
                        f64::from(p.x),
                        f64::from(water_level()) + 1.0,
                        f64::from(p.z),
                    ),
                    radius: 0.1,
                    intensity: Vec3::splat(4000.0),
                    shaping: None,
                    shadows: true,
                })
                .expect("pond lamp");
            }
            let suns: Vec<LightId> = (0..lights)
                .map(|i| {
                    let mut light = solar_disc(sun_direction(i));
                    light.illuminance /= (1 + i) as f32;
                    w.add_light(&Light::Directional(light)).expect("sun")
                })
                .collect();
            let moons: Vec<LightId> = (0..textured)
                .map(|i| {
                    w.add_light(&Light::Directional(DirectionalLight {
                        direction_to_light: moon_direction(i),
                        illuminance: MOON_ILLUMINANCE,
                        angular_radius: MOON_RADIUS,
                        disc: DiscProfile::Textured {
                            albedo: moon,
                            up: Vec3::Y,
                            lit_by: [
                                suns.first().copied().unwrap_or(LightId::NONE),
                                LightId::NONE,
                                LightId::NONE,
                                LightId::NONE,
                            ],
                        },
                    }))
                    .expect("moon")
                })
                .collect();
            // The suns come first, brightest first, so stopping at the limit keeps the lights
            // the sky folds in.
            let candidates: Vec<LightId> = suns
                .iter()
                .chain(&moons)
                .take(MAX_SKY_LIGHTS)
                .copied()
                .collect();
            sky.set_lights(&candidates);
            sun = suns.first().copied();
            w.set_environment(sky.data());
            w.set_medium(sky.data());
        }
        let land_kernel = kernels.terrain;
        f.update_scenes(&mut |c| {
            land.record(c, TERRAIN, land_kernel, &heights);
            if let Some((h, t)) = far.as_ref() {
                t.record(c, FAR_TERRAIN, land_kernel, h);
            }
        })
        .expect("update scenes");
        f.end().expect("end frame");
        log::info!(
            "{tree_count} trees of {} models in {} stands",
            trees.len() + grove.len(),
            stands.len() + imported.len()
        );
        let grass = grass_pipelines.map(|pipelines| {
            let mut field = Grass::new(
                renderer.device(),
                &GrassDesc {
                    scene,
                    producer: GRASS,
                    surface: surface::GRASS,
                    traced_surface: Some(surface::TRACED_GRASS),
                    drawn: drawn::GRASS,
                    pipelines,
                    settings: settings.blades,
                    frames_in_flight: RendererDesc::default().frames_in_flight,
                    profile_capacity: 0,
                },
            )
            .expect("grass");
            field.set_palettes(&[palette()]).expect("one palette");
            field.look.soil = crate::rec2020(SOIL).to_array();
            log::info!("grass: {:?}", field.capacity());
            field
        });

        Self {
            scene,
            history,
            sun,
            frame,
            tree_count,
            settings: settings.clone(),
            heights,
            _cover: cover,
            far,
            land,
            swarm: meadow.map(|v| v + MEADOW_SIDE / 2.0),
            meadow: meadows.gpu(),
            meadows,
            grass,
            water,
            poses,
            grove_sway,
            kernels,
            glow,
            stream_pack: settings.stream_load.then_some(stream_pack).flatten(),
            streaming: None,
            sky,
        }
    }

    /// The write phase of frame `id`, for a view from `eye` along `forward`.
    fn write(
        &mut self,
        materials: &mut MaterialWriter<'_>,
        w: &mut SceneWriter<'_>,
        id: u64,
        (eye, forward, clip_from_eye): (Vec3, Vec3, Mat4),
        time: f64,
    ) {
        let slot = id % self.meadows.len();
        self.meadow = self.meadows.gpu().offset(slot);
        let Some(grass) = &mut self.grass else {
            return;
        };
        let eye = eye.as_dvec3();
        // The rasters' space is the world's.
        self.meadows
            .as_mut_slice()
            .expect("upload memory is mapped")[slot as usize]
            .origin = grass.origin(eye).as_vec3().to_array();
        let input = FrameInput {
            frame: id,
            eye,
            forward,
            clip_from_eye,
            time,
            wind: Wind::default(),
            sun: Sun {
                direction: sun_direction(0),
                over_sky: SUN_OVER_SKY,
            },
            site: self.meadow.address(),
        };
        let field = grass.write(materials, w, &input).expect("grass");
        w.set_surface_data(field.address());
    }

    /// Records the scene's kernels at times `t` and `previous`.
    fn record(&mut self, c: &mut SceneCompute<'_, '_>, t: f32, previous: f32) {
        self.sky.record(c, &[]).expect("sky passes");
        if let Some(grass) = &mut self.grass {
            grass.record(c).expect("grass kernels");
        }
        if let Some(s) = &self.water {
            s.record(c, WATER, self.kernels.water, t);
        }
        let clusters = self.settings.particles.div_ceil(PARTICLES_PER_CLUSTER);
        if clusters > 0 {
            let root = c
                .put_root(&fireflies::Root {
                    scene: c.root,
                    meadow: self.meadow,
                    producer: c.producer_entry(PARTICLES).expect("the particles are set"),
                    clusters,
                    center_x: self.swarm[0],
                    center_z: self.swarm[1],
                    radius: SWARM_RADIUS,
                    size: 0.05,
                    time: t,
                    previous_time: previous,
                })
                .expect("particle root");
            c.cmd.dispatch(
                c.pipeline(self.kernels.fireflies),
                root,
                [clusters.div_ceil(64), 1, 1],
            );
        }
        if let Some(g) = &self.grove_sway {
            g.record(c);
        }
        for p in self.poses.iter().filter(|p| p.group != TransformGroupId(0)) {
            let root = c
                .put_root(&sway::Root {
                    scene: c.root,
                    joints: p.joints.gpu(),
                    group: p.group.0,
                    blocks: p.blocks,
                    parts: p.parts,
                    all_parts: u32::from(self.settings.parts == Parts::All),
                    time: t,
                    phase_step: if self.settings.pose_stride {
                        2.399
                    } else {
                        std::f32::consts::TAU / p.blocks as f32
                    },
                    flutter: 0.15,
                    _pad0: 0,
                })
                .expect("sway root");
            c.cmd.dispatch(
                c.pipeline(self.kernels.sway),
                root,
                [(p.blocks * p.parts).div_ceil(64), 1, 1],
            );
        }
    }

    /// The terrain entries' clusters: the tile's patches and the far terrain's outside it.
    fn terrain_patches(&self) -> u32 {
        let hole = (TILE / FAR_PATCH) as u32;
        self.land.patches * self.land.patches
            + self
                .far
                .as_ref()
                .map_or_default(|(_, t)| t.patches * t.patches - hole * hole)
    }
}

fn compute(renderer: &mut Renderer, module: &'static orr::gpu::ShaderModule) -> PipelineId {
    renderer
        .compute_pipeline(module, "main", SpecData::default())
        .expect("pipeline")
}

/// The triangles of a particle cluster: 16 octahedra of six vertices, eight faces each.
fn octahedra_triangles() -> Vec<[u8; 3]> {
    // Vertices +x, -x, +y, -y, +z, -z.
    let faces = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    (0..PARTICLES_PER_CLUSTER)
        .flat_map(|p| faces.iter().map(move |f| f.map(|k: u32| (p * 6 + k) as u8)))
        .collect()
}

// --- Running --------------------------------------------------------------------------------

/// What a run collected: per script, the figures of each frame it rendered.
pub struct Run {
    pub capture: Option<Capture>,
    pub scripts: Vec<(Script, Vec<Sample>)>,
    pub tree_count: u32,
    pub peak_resident_texture_bytes: u64,
    pub peak_loading_texture_bytes: u64,
    pub terrain_patches: u32,
    /// Cook, mounts and scene setup, ms.
    pub load_ms: f64,
    pub memory: orr::gpu::MemoryReport,
    /// The metrics of the counter frame and its passes, with their counters, when one was
    /// asked for and the device collects counters.
    #[cfg(feature = "nsight-perf")]
    pub counters: Option<(Vec<orr::gpu::CounterMetric>, Vec<orr::gpu::PassResult>)>,
    /// The figures of the first script's exactly timed frames, in order.
    pub exact: Vec<FrameStats>,
    /// What ray reconstruction ran as in the last frame; `None` without it.
    pub reconstruction: Option<String>,
    /// The extent the last frame rendered at.
    pub render_extent: [u32; 2],
}

/// One completed frame's figures.
#[derive(Clone)]
pub struct Sample {
    pub stats: FrameStats,
    /// When the frame began, past its wait for the frames in flight.
    pub began: Instant,
    pub lighting: Option<LightingStats>,
    pub media: Option<MediaStats>,
    /// `RasterView::counts`.
    pub counts: [u32; COUNTS],
}

/// Words of `RasterView::counts` read back.
pub const COUNTS: usize = 18;
/// Frames of each script whose figures are left out, while histories and exposure settle.
const WARM_UP: u64 = 20;

/// Renders `settings.scripts` one after another, into a window unless `options.headless`;
/// headless runs capture the last frame of the last script.
pub fn run(options: &Options, settings: &Settings) -> Run {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr dense vegetation", 1920, 1080));
    let desc = renderer_desc(settings);
    let mut display = window.as_ref().map(|w| {
        Display::new(
            gpu,
            w.window_handle(),
            w.display_handle(),
            &DisplayRequest::default(),
            desc.frames_in_flight,
        )
        .expect("display")
    });
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    if settings.dlss {
        assert!(
            crate::enable_reconstruction(&mut renderer),
            "--dlss needs DLSS ray reconstruction"
        );
    }
    let workers = Workers::machine(renderer.loading());
    let started = Instant::now();
    let mut scene = DenseVegetation::load(&mut renderer, gpu, settings);
    let load_ms = started.elapsed().as_secs_f64() * 1e3;
    if settings.script_frames.is_some() {
        renderer.wait_paths().expect("path kernels");
    }
    options.wait_for_paths(&mut renderer);
    let listed = [scene.scene];

    let headless_target: Option<Texture> = options.headless.then(|| {
        let [w, h] = settings.extent;
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "dense vegetation target",
        )
        .expect("headless target")
    });
    let slots = u64::from(desc.frames_in_flight) + 1;
    let readback = gpu
        .gpu_malloc::<[u32; COUNTS]>(MemoryKind::Readback, slots, "raster counts")
        .expect("counts readback");

    let frames_per_script = options.frames.or(settings.script_frames);
    let mut collected: Vec<(Script, Vec<Sample>)> = Vec::new();
    let mut frame_ids: Vec<(u64, usize, Instant)> = Vec::new();
    let exact_frames = settings
        .exact_frame
        .map_or(0..0, |f| f..f + settings.exact_frames);
    // The exactly timed frames' ids, until their figures are in.
    let mut exact_ids: Vec<u64> = Vec::new();
    let mut exact = Vec::new();
    let mut last: Option<(u64, TimelinePoint)> = None;
    let mut peak_resident_texture_bytes = 0;
    let mut peak_loading_texture_bytes = 0;
    let mut closed = false;
    let base = fixed_time(scene.frame + 1).absolute;
    let mut clock = 0u64;
    let wall = Instant::now();
    let mut previous_t = 0.0f64;
    #[cfg(feature = "nsight-perf")]
    let render_queue = gpu.queue(QueueKind::Render).expect("render queue");
    #[cfg(feature = "nsight-perf")]
    let mut counter_frame = settings.counter_frame.filter(|_| gpu.caps().perf_counters);
    #[cfg(feature = "nsight-perf")]
    let mut session = None;
    // The frame whose counters completed with its metrics, and its passes once its figures
    // are in.
    #[cfg(feature = "nsight-perf")]
    let (mut counted, mut counters) = (None, None);
    let mut reconstruction = None;
    let mut render_extent = [0; 2];
    for (si, &script) in settings.scripts.iter().enumerate() {
        collected.push((script, Vec::new()));
        let final_script = si + 1 == settings.scripts.len();
        let mut i = 0;
        loop {
            // The counter frame repeats frame `i` of the first script until its counters are
            // complete; its replays are not samples.
            let counting = cfg_select! {
                feature = "nsight-perf" => si == 0 && counter_frame == Some(i),
                _ => false,
            };
            #[cfg(feature = "nsight-perf")]
            let (replay_previous_t, replay_clock) = (previous_t, clock);
            if frames_per_script.is_some_and(|n| i >= n) || closed {
                break;
            }
            if let Some(w) = window.as_mut()
                && !w.pump_showing_paths(&renderer)
            {
                closed = true;
                break;
            }
            let final_frame =
                !counting && final_script && frames_per_script.is_some_and(|n| i + 1 == n);
            take_sample(
                &renderer,
                &scene,
                &readback,
                slots,
                &mut frame_ids,
                &mut collected,
            );
            take_exact(&renderer, &mut exact_ids, &mut exact);
            #[cfg(feature = "nsight-perf")]
            take_counters(&renderer, &mut counted, &mut counters);
            let t = if options.headless || frames_per_script.is_some() {
                i as f64 / 60.0
            } else {
                wall.elapsed().as_secs_f64()
            };
            // Experiment: the script held at one moment.
            let t = std::env::var("ORR_REC_TIME").map_or(t, |v| v.parse().expect("seconds"));
            // A script's `walk` goes on from there, with the wind.
            let t = t + crate::changes::seconds("walk").unwrap_or(0.0);
            clock += 1;
            let time = FrameTime {
                absolute: base + clock as f64 / 60.0,
                delta: if i == 0 {
                    1.0 / 60.0
                } else {
                    (t - previous_t) as f32
                },
            };
            let previous = if i == 0 { t } else { previous_t };
            previous_t = t;
            let (eye, target) = script.camera(&scene.heights, t as f32);
            #[cfg(feature = "nsight-perf")]
            let counting = counting && {
                if session.is_none() {
                    let metrics: Vec<&str> = settings
                        .counter_metrics
                        .iter()
                        .map(String::as_str)
                        .collect();
                    session = render_queue
                        .start_counters(&metrics)
                        .inspect_err(|e| log::warn!("no counter session: {e}"))
                        .ok();
                }
                let begun = session.as_mut().is_some_and(|s| {
                    s.begin_frame()
                        .inspect_err(|e| log::warn!("no counter frame: {e}"))
                        .is_ok()
                });
                if !begun {
                    session = None;
                    counter_frame = None;
                }
                begun
            };

            // A counter frame's replays record the same passes, so none of them mounts or
            // unmounts.
            if !counting
                && let Some(source) = scene.stream_pack.as_ref()
                && clock.is_multiple_of(20)
            {
                match scene.streaming.take() {
                    Some(m) => renderer.unmount(m),
                    None => scene.streaming = Some(renderer.mount(source.clone())),
                }
            }

            let timed = si == 0 && exact_frames.contains(&i);
            renderer.set_exact_timing(timed);
            let mut f = renderer
                .begin_frame(FrameDesc {
                    time,
                    scenes: &listed,
                    display: display.as_mut(),
                })
                .expect("begin frame");
            let began = Instant::now();
            let id = f.id();
            let point = 'frame: {
                let (view_target, extent) = match (&headless_target, f.display()) {
                    (Some(t), _) => (ViewTarget::Texture(t), settings.extent),
                    (None, Some((_, extent))) => (ViewTarget::Display, extent),
                    (None, None) => break 'frame f.end().expect("end frame"),
                };
                let projection = Projection {
                    fov_y: FOV_Y,
                    near: 0.1,
                };
                let view_from_world = view::look_at_quat(eye, target, Vec3::Y);
                let mut w = f.scene(scene.scene).expect("scene writer");
                let clip_from_eye = projection.clip_from_view(UVec2::from(extent))
                    * Mat4::from_quat(view_from_world);
                let forward = view_from_world.inverse() * Vec3::NEG_Z;
                scene.write(
                    &mut f.materials(),
                    &mut w,
                    id,
                    (eye, forward, clip_from_eye),
                    t,
                );
                if let (Some(id), Some(moved)) = (scene.sun, crate::changes::seconds("sun-moves")) {
                    // Three degrees a second.
                    let turn = Quat::from_rotation_y((moved as f32 * 3.0).to_radians());
                    let light = Light::Directional(solar_disc(turn * sun_direction(0)));
                    w.set_light(
                        id,
                        &crate::changes::scaled(&light, crate::changes::level("sun")),
                    )
                    .expect("sun");
                }
                drop(w);
                if final_frame && let Some(e) = f.exposure_telemetry(scene.history) {
                    log::info!("exposure adapted_ev100 {:.3}", e.adapted_ev100);
                }
                let output = ViewOutput {
                    exposure: settings
                        .ev100
                        .map_or_else(Exposure::default, |ev100| Exposure::Manual { ev100 }),
                    reconstruction: Reconstruction::Upscale(settings.upscale),
                    ..ViewOutput::default()
                };
                let lit = LitView {
                    scene: scene.scene,
                    history: scene.history,
                    position: eye.as_dvec3(),
                    rotation: view_from_world.inverse(),
                    projection,
                    lens: Lens::default(),
                    camera_cut: i == 0,
                    not_rendering_scene: false,
                    screenshot: (options.headless && final_frame)
                        .then_some(ScreenshotRequest::Display { include_ui: false }),
                    texture_filter: TextureFilter::Hardware,
                    target: view_target,
                };
                let lighting = ViewLighting {
                    media: MediaSettings {
                        froxel_shadowed_lights: settings.froxel_shadowed_lights,
                        ..MediaSettings::default()
                    },
                    stage_passes: settings.stage_passes,
                    sparse_paths: settings.sparse_paths,
                    traced_primary: !settings.raster,
                    ..ViewLighting::default()
                };
                f.prepare_view(&lit, &lighting, &output)
                    .expect("prepare view");
                f.update_scenes(&mut |c| scene.record(c, t as f32, previous as f32))
                    .expect("update scenes");
                let slot = id % slots;
                let glow = &scene.glow;
                let mut particles = |pass: &mut TransparencyPass<'_, '_>, _| {
                    let (scene, view) = (pass.scene, pass.view);
                    pass.overlay.begin_rendering(
                        pass.cmd,
                        Some(DepthAttachment {
                            texture: pass.depth,
                            load: DepthLoad::Keep,
                            store: StoreOp::None,
                        }),
                    );
                    pass.draw_particles(glow, |raster| glow::Root {
                        scene,
                        view,
                        raster,
                        _pad0: 0,
                        radiance: [4000.0, 3200.0, 1400.0, 0.0],
                    })
                    .expect("particle draws");
                    pass.cmd.end_rendering();
                };
                let grass = scene.grass.as_ref();
                let blade_draw = grass.map(|g| f.mesh_pipeline(g.pipeline()));
                let mut blades = |pass: &mut OpaquePass<'_, '_>| {
                    if let (Some(g), Some(pipeline)) = (grass, blade_draw) {
                        g.draw(pass, pipeline).expect("grass draw");
                    }
                };
                let mut hooks = ViewHooks {
                    opaque: match grass {
                        Some(_) => Some(&mut blades),
                        None => None,
                    },
                    transparency: Some(&mut particles),
                    ..ViewHooks::default()
                };
                let rendered = f
                    .render_view(&lit, &lighting, &output, &mut hooks)
                    .expect("render view");
                reconstruction = rendered.reconstruction.map(|r| format!("{r:?}"));
                render_extent = rendered.render_extent;
                let list = f.list().expect("frame list");
                list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
                list.copy(
                    readback.gpu().offset(slot).cast(),
                    rendered.raster.counts.cast(),
                    (COUNTS * 4) as u64,
                );
                list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
                match (counting, timed) {
                    (true, _) => {}
                    (false, true) => exact_ids.push(id),
                    (false, false) => frame_ids.push((id, si, began)),
                }
                f.end().expect("end frame")
            };
            last = Some((id, point));
            let pool = renderer
                .residency()
                .class(orr::scene::ResidencyClass::Textures);
            peak_resident_texture_bytes = peak_resident_texture_bytes.max(pool.resident_bytes);
            peak_loading_texture_bytes = peak_loading_texture_bytes.max(pool.loading_bytes);
            if !counting {
                i += 1;
                continue;
            }
            #[cfg(feature = "nsight-perf")]
            {
                let s = session.as_mut().expect("a counting frame's session");
                match s.end_frame() {
                    Ok(orr::gpu::CounterFrame::Replay) => {
                        previous_t = replay_previous_t;
                        clock = replay_clock;
                    }
                    done => {
                        match done {
                            Ok(_) => counted = Some((id, s.metrics().to_vec())),
                            Err(e) => log::warn!("no counter frame: {e}"),
                        }
                        session = None;
                        counter_frame = None;
                        i += 1;
                    }
                }
            }
        }
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(30))
            .expect("wait");
    }
    renderer.set_exact_timing(false);
    // Empty frames take in the figures of the frames still in flight.
    for _ in 0..slots {
        take_sample(
            &renderer,
            &scene,
            &readback,
            slots,
            &mut frame_ids,
            &mut collected,
        );
        take_exact(&renderer, &mut exact_ids, &mut exact);
        #[cfg(feature = "nsight-perf")]
        take_counters(&renderer, &mut counted, &mut counters);
        clock += 1;
        let f = renderer
            .begin_frame(FrameDesc {
                time: FrameTime {
                    absolute: base + clock as f64 / 60.0,
                    delta: 1.0 / 60.0,
                },
                scenes: &[],
                display: None,
            })
            .expect("begin frame");
        let point = f.end().expect("end frame");
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(30))
            .expect("wait");
    }
    take_sample(
        &renderer,
        &scene,
        &readback,
        slots,
        &mut frame_ids,
        &mut collected,
    );
    take_exact(&renderer, &mut exact_ids, &mut exact);
    #[cfg(feature = "nsight-perf")]
    take_counters(&renderer, &mut counted, &mut counters);
    let capture = last
        .filter(|_| options.headless)
        .and_then(|(id, _)| renderer.screenshots(scene.history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    if let Some(arena) = renderer.view_arena_report(scene.history) {
        log::info!(
            "view targets take {:.1} MiB, {:.1} MiB unaliased",
            arena.bytes as f64 / f64::from(1 << 20),
            arena.unaliased_bytes as f64 / f64::from(1 << 20),
        );
    }
    let memory = gpu.memory_report();
    let run = Run {
        capture,
        scripts: collected,
        tree_count: scene.tree_count,
        peak_resident_texture_bytes,
        peak_loading_texture_bytes,
        terrain_patches: scene.terrain_patches(),
        load_ms,
        memory,
        #[cfg(feature = "nsight-perf")]
        counters,
        exact,
        reconstruction,
        render_extent,
    };
    if let Some(m) = scene.streaming.take() {
        renderer.unmount(m);
    }
    drop(readback);
    drop(headless_target);
    drop(scene);
    drop(display);
    drop(workers);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    run
}

/// Files the figures of the frame that last completed under its script, past the script's
/// warm-up frames.
fn take_sample(
    renderer: &Renderer,
    scene: &DenseVegetation,
    readback: &Allocation<[u32; COUNTS]>,
    slots: u64,
    ids: &mut Vec<(u64, usize, Instant)>,
    collected: &mut [(Script, Vec<Sample>)],
) {
    let stats = renderer.stats();
    let Some(k) = ids.iter().position(|&(id, ..)| id == stats.frame) else {
        return;
    };
    let (id, script, began) = ids.remove(k);
    let counts = readback.as_slice().expect("counts readback")[(id % slots) as usize];
    collected[script].1.push(Sample {
        stats: stats.clone(),
        began,
        lighting: renderer.lighting_stats(scene.scene, id),
        media: renderer.media_stats(scene.history, id),
        counts,
    });
}

/// Files the figures of the frame that last completed when it is one of the exactly timed
/// frames `ids`.
fn take_exact(renderer: &Renderer, ids: &mut Vec<u64>, exact: &mut Vec<FrameStats>) {
    let stats = renderer.stats();
    if let Some(k) = ids.iter().position(|&id| id == stats.frame) {
        ids.remove(k);
        exact.push(stats.clone());
    }
}

/// The counter frame's metrics and passes, once `counted` is the frame whose figures the
/// renderer reports.
#[cfg(feature = "nsight-perf")]
fn take_counters(
    renderer: &Renderer,
    counted: &mut Option<(u64, Vec<orr::gpu::CounterMetric>)>,
    counters: &mut Option<(Vec<orr::gpu::CounterMetric>, Vec<orr::gpu::PassResult>)>,
) {
    let stats = renderer.stats();
    if counted.as_ref().is_some_and(|(id, _)| *id == stats.frame) {
        let (_, metrics) = counted.take().unwrap();
        *counters = Some((metrics, stats.gpu.clone()));
    }
}

/// The samples of a script past its warm-up.
pub fn settled(samples: &[Sample]) -> &[Sample] {
    &samples[(WARM_UP as usize).min(samples.len().saturating_sub(1))..]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn land_holds_the_pond_along_the_whole_edge_of_its_water() {
        let half = POND_SIDE / 2.0;
        for i in 0..=POND_SIDE as u32 {
            let t = i as f32 - half;
            for (x, z) in [(t, -half), (t, half), (-half, t), (half, t)] {
                let over = ground(POND[0] + x, POND[1] + z) - water_level();
                assert!(
                    over > WAVES,
                    "{over} m over the water at {x}, {z} from its middle"
                );
            }
        }
    }
}
