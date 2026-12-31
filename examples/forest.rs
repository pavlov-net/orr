//! The forest bench: one wind-rigged foliage tree, cooked in process with its cards and proxy,
//! planted as about 100,000 copies on cooked instance pages over a flat ground, swayed by orr's
//! wind writer and switched along its pixel chain, rendered headless along camera scripts that
//! walk among the trees, fly over the canopy and look at the forest from far off. For each script
//! it prints the GPU frame time and its passes, the PTLAS figures (cell partitions, part
//! instances) and memory by kind, and writes them to
//! `target/orr-reports/forest-<git rev>.json`.
//!
//! The tree is a rigged glTF file or USD stage named on the command line or by
//! `ORR_FOREST_TREE`, or without one the examples' made-up tree. Its rigid parts come from its
//! skin (in USD, its `SkelRoot`'s skin and the instances bound to its joints), and `--node` picks
//! the node or prim to cook when the file holds more than the tree. `--model` names the cooked
//! model to plant instead: in USD a `SkelRoot`'s, which takes the root's name, or its path where
//! roots share a name, so `--model /oak/v0_lod0/wood` plants one tree of a file of several. The
//! cooked archive goes under the OS temp directory, and later runs reuse it.
//!
//! `--compare N` renders three stills instead (among the trees, over the canopy, far off), each
//! for N accumulated reference frames, first with every copy drawn as the tree itself and then
//! along its pixel chain, and prints the FLIP between each pair: what the cards, the proxy and the
//! page aggregates change against the tree. It writes both images of each pair beside the report.
//!
//! `forest [tree.glb | tree.usd] [--node NAME] [--model NAME] [--copies N] [--density D]
//! [--sway-radius M] [--wind X,Z] [--lod0] [--raster] [--script walk|canopy|far]...
//! [--script-frames N] [--extent WxH] [--sparse-paths] [--compare N] [--window] [--out stem]`: `--density` is
//! copies per square meter, `--sway-radius` how far from the forest's middle pages take poses
//! (every posed copy holds a pose block), `--lod0` draws every copy as the tree, `--raster` draws
//! the camera's view instead of tracing its rays, `--sparse-paths` turns on
//! `ViewLighting::sparse_paths`.
//!
//! `--window` opens the forest in a window instead, with the wind blowing on a real clock and
//! ray reconstruction where the device has it: WASD flies, Q and E sink and rise, shift flies
//! faster, dragging with the right mouse button looks around (on macOS a left click also locks the pointer to
//! look around until Escape), 1, 2 and 3 jump to the walk, canopy
//! and far scripts' middles, T switches between tracing and raster, C between the pixel chain and
//! every copy as the tree, and L logs the view. The title shows the GPU frame time and the part
//! instances.
#![allow(clippy::print_stdout)]

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{
    Format, GpuBusy, MemoryKind, QueueKind, Texture, TextureDesc, TextureMemory, TextureUsage,
};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view;
use orr::math::{Affine3, DVec3, Quat, Vec2, Vec3};
use orr::output::{Display, DisplayRequest, Screenshot, ScreenshotRequest, Srgb8Image, ViewOutput};
use orr::pack::instance::InstancePageInfo;
use orr::pack::material::Material;
use orr::pack::mesh::MeshInfo;
use orr::pack::model::ModelInfo;
use orr::pack::names::{self, Derived, ModelName};
use orr::pack::{Archive, AssetId, Class, Target};
use orr::scene::{
    FrameStats, FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancePageRef, InstancesDesc,
    Lens, Light, ModelId, PackSource, PixelSwitch, Pose, Projection, RendererDesc, SceneDesc,
    SceneId, Swaying, TextureFilter, TransformGroupDesc, ViewHistoryId, Wind,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, FoliageSettings, FoliageSize, GltfSettings, Instances,
    Linear, Manifest, MeshSettings, NodeSelect, Placement, PrototypeSpec, Source, UsdSettings,
};
use orr_examples::fly::{Camera, note_view};
use orr_examples::linked::KERNELS;
use orr_examples::mesh::MeshBuilder;
use orr_examples::perf::{frame_gpu_ms, pass_times, percentile};
use orr_examples::scene::{FOV_Y, sun};
use orr_examples::vegetation::Rng;
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Options, StartingReconstruction, Workers, assert_clean, device, entry_head, fixed_time,
    git_rev, mount_all_at, read_blob, report_dir, spawn_cook,
};
use serde_json::{Map, Value, json};
use test_util::images::{Image, Pixels, flip};

const TREE: &str = "tree";
const FOREST: &str = "forest";
const GROUND: &str = "ground";
/// The ground's color, which the atmosphere's ground carries on to the horizon.
const PROPS: [&str; 4] = ["prop rock", "prop chip", "prop stick", "prop can"];
/// m along a tile of props.
const PROP_TILE: f64 = 16.0;

const SOIL: [f32; 3] = [0.32, 0.28, 0.22];
/// The frame id the scene is created in, after the packs have mounted.
const FIRST_FRAME: u64 = 500;
/// m of a world cell's edge: [`ArchiveSpec::DEFAULT_CELL_LOG2`].
const CELL: f64 = 256.0;

const COPIES: u32 = 100_000;
/// Copies per square meter: 100,000 copies cover about 3.2 km square.
const DENSITY: f32 = 0.01;
const SWAY_RADIUS: f64 = 400.0;
/// m/s along x and z: a fresh breeze.
const WIND: Vec2 = Vec2::new(9.0, 4.5);
const EXTENT: [u32; 2] = [1920, 1080];
const SCRIPT_FRAMES: u64 = 300;
/// Frames at the start of each script left out of its figures, while streaming and the PTLAS
/// settle after the cut.
const SETTLE_FRAMES: usize = 60;
/// Passes each script's table lists, costliest first.
const LISTED_PASSES: usize = 16;
/// Where along its script each still of `--compare` stands.
const STILL_AT: f64 = 0.5;
/// The scene-referred level a still's mean luminance maps to before encoding: middle gray.
const STILL_GRAY: f64 = 0.18;
/// m/s the window's camera flies at, eight times faster with shift.
const FLY_SPEED: f32 = 6.0;
/// How often the window's title shows the last frame's figures.
const TITLE_EVERY: Duration = Duration::from_millis(500);
const USAGE: &str = "usage: forest [tree.glb | tree.usd] [--node NAME] [--model NAME] \
    [--copies N] [--density D] [--sway-radius M] [--wind X,Z] [--lod0] [--raster] \
    [--script walk|canopy|far]... [--script-frames N] [--extent WxH] [--compare N] [--window] \
    [--out stem]";

fn main() {
    orr_examples::run(example);
}

fn example() {
    let options = Options::from_args();
    let args = Args::parse(&options);
    let mut bench = Bench::new(&args);
    if args.window {
        bench.fly();
        drop(bench);
        assert_clean();
        return;
    }
    let stem = options
        .out
        .clone()
        .unwrap_or_else(|| report_dir().join(format!("forest-{}", git_rev())));
    let mut report = Map::new();
    report.insert("settings".into(), args.report(&bench));
    if !args.cutoffs.is_empty() {
        bench.trial(&args, &stem);
        drop(bench);
        assert_clean();
        return;
    }
    match args.compare {
        Some(frames) => {
            let stills = bench.compare(frames, &stem);
            report.insert("stills".into(), Value::Array(stills));
        }
        None => {
            let mut scripts = Vec::new();
            for &script in &args.scripts {
                let samples = bench.script(script, args.script_frames);
                let settled = samples.get(SETTLE_FRAMES..).unwrap_or_default();
                print_script(script, settled);
                scripts.push(script_report(script, settled));
            }
            report.insert("scripts".into(), Value::Array(scripts));
            if options.out.is_some()
                && let Some(shot) = bench.last_display.take()
            {
                orr_examples::save(&stem.with_extension("png"), |path| shot.save(path));
            }
        }
    }
    report.insert("memory".into(), bench.memory());
    let path = stem.with_extension("json");
    std::fs::write(
        &path,
        serde_json::to_string_pretty(&Value::Object(report)).expect("report"),
    )
    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    println!("\nwrote {}", path.display());
    drop(bench);
    assert_clean();
}

/// A camera path over the forest, which is `half` m to each side of the origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Script {
    /// Among the trees at eye height, near the forest's middle.
    Walk,
    /// Across the canopy, looking down ahead.
    Canopy,
    /// From beyond the forest's edge, panning across it.
    Far,
}

impl Script {
    const ALL: [Script; 3] = [Script::Walk, Script::Canopy, Script::Far];

    fn name(self) -> &'static str {
        match self {
            Script::Walk => "walk",
            Script::Canopy => "canopy",
            Script::Far => "far",
        }
    }

    fn parse(name: &str) -> Self {
        Self::ALL
            .into_iter()
            .find(|s| s.name() == name)
            .unwrap_or_else(|| panic!("no script {name}; {USAGE}"))
    }

    /// The eye and the point it looks at, `s` of the way along.
    fn camera(self, s: f64, half: f64) -> (DVec3, DVec3) {
        match self {
            Script::Walk => {
                let eye = DVec3::new(-30.0 + 60.0 * s, 1.7, 3.0);
                (eye, eye + DVec3::new(10.0, 0.3, 2.0))
            }
            Script::Canopy => {
                let eye = DVec3::new(-300.0 + 600.0 * s, 45.0, -40.0);
                (eye, eye + DVec3::new(40.0, -20.0, 25.0))
            }
            Script::Far => {
                let eye = DVec3::new(-(half + 500.0), 120.0, (-0.4 + 0.8 * s) * half);
                (eye, DVec3::ZERO)
            }
        }
    }
}

/// The bench's own arguments.
struct Args {
    tree: PathBuf,
    node: Option<String>,
    model: Option<String>,
    copies: u32,
    density: f32,
    sway_radius: f64,
    wind: Vec2,
    lod0: bool,
    traced: bool,
    sparse_paths: bool,
    scripts: Vec<Script>,
    script_frames: u64,
    extent: [u32; 2],
    compare: Option<u32>,
    window: bool,
    /// Props per square meter, and how far from the middle they lie, m.
    props: f64,
    props_half: f64,
    /// `RT_MIN_PIXELS` to compare; the first is the baseline.
    cutoffs: Vec<f32>,
    rounds: usize,
    refs: u32,
    /// Pictures in reference mode, not real time.
    exact_refs: bool,
}

impl Args {
    fn parse(options: &Options) -> Self {
        let mut tree = std::env::var_os("ORR_FOREST_TREE").map(PathBuf::from);
        let mut a = Args {
            tree: PathBuf::new(),
            node: None,
            model: None,
            copies: COPIES,
            density: DENSITY,
            sway_radius: SWAY_RADIUS,
            wind: WIND,
            lod0: false,
            traced: true,
            sparse_paths: false,
            scripts: Vec::new(),
            script_frames: options.frames.unwrap_or(SCRIPT_FRAMES),
            extent: options.extent(EXTENT),
            compare: None,
            window: false,
            props: 0.0,
            props_half: 160.0,
            cutoffs: Vec::new(),
            rounds: 3,
            refs: 0,
            exact_refs: false,
        };
        let mut it = options.rest.iter();
        while let Some(flag) = it.next() {
            let mut value = || -> &str {
                it.next()
                    .unwrap_or_else(|| panic!("{flag} takes a value; {USAGE}"))
            };
            let number = |v: &str| -> f64 {
                v.parse()
                    .unwrap_or_else(|_| panic!("{flag} takes a number"))
            };
            match flag.as_str() {
                "--node" => a.node = Some(value().to_owned()),
                "--model" => a.model = Some(value().to_owned()),
                "--copies" => a.copies = number(value()) as u32,
                "--density" => a.density = number(value()) as f32,
                "--sway-radius" => a.sway_radius = number(value()),
                "--wind" => {
                    let (x, z) = value().split_once(',').expect("--wind takes X,Z");
                    a.wind = Vec2::new(number(x) as f32, number(z) as f32);
                }
                "--lod0" => a.lod0 = true,
                "--raster" => a.traced = false,
                "--sparse-paths" => a.sparse_paths = true,
                "--script" => a.scripts.push(Script::parse(value())),
                "--script-frames" => a.script_frames = number(value()) as u64,
                "--compare" => a.compare = Some(number(value()) as u32),
                "--window" => a.window = true,
                "--props" => a.props = number(value()),
                "--props-half" => a.props_half = number(value()),
                "--cutoffs" => a.cutoffs = value().split(',').map(|v| number(v) as f32).collect(),
                "--rounds" => a.rounds = number(value()) as usize,
                "--exact-refs" => a.exact_refs = true,
                "--refs" => a.refs = number(value()) as u32,
                "--extent" => {
                    value();
                }
                f if !f.starts_with("--") => tree = Some(PathBuf::from(f)),
                _ => panic!("unknown argument {flag}; {USAGE}"),
            }
        }
        if a.scripts.is_empty() {
            a.scripts = Script::ALL.to_vec();
        }
        a.tree = tree.unwrap_or_else(made_up_tree);
        assert!(a.copies > 0 && a.density > 0.0, "{USAGE}");
        assert!(
            !(a.window && a.compare.is_some()),
            "--window does not take --compare"
        );
        a
    }

    /// The tree's model as the cook names it in [`TREE`], and a model derived from it.
    fn model(&self, derived: Option<Derived>) -> String {
        let base = match self.model.as_ref().or(self.node.as_ref()) {
            Some(n) => ModelName::source(n.clone()),
            None => ModelName::WHOLE,
        };
        match derived {
            Some(d) => base.with(d),
            None => base,
        }
        .entry(TREE)
    }

    /// m from the forest's middle to each side.
    fn half(&self) -> f64 {
        f64::from(self.copies).sqrt().ceil() / f64::from(self.density).sqrt() * 0.5
    }

    fn report(&self, bench: &Bench) -> Value {
        json!({
            "rev": git_rev(),
            "tree": self.tree.file_name().map(|n| n.to_string_lossy().into_owned()),
            "copies": self.copies,
            "density": self.density,
            "half_m": self.half(),
            "pages": bench.pages,
            "posed_copies": bench.posed.iter().map(|s| s.copies.count).sum::<u32>(),
            "pose_block": bench.block,
            "sway_radius_m": self.sway_radius,
            "wind": [self.wind.x, self.wind.y],
            "lod0": self.lod0,
            "traced": self.traced,
            "sparse_paths": self.sparse_paths,
            "extent": self.extent,
        })
    }
}

/// Writes the examples' made-up tree beside the cooked archives and names it.
fn made_up_tree() -> PathBuf {
    let dir = std::env::temp_dir().join("orr-forest");
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let path = dir.join("made-up-tree.glb");
    orr_examples::made_up_tree::write_glb(&path, 1);
    path
}

/// The copies on a jittered grid over the forest's square, each turned about the vertical and
/// scaled by up to a fifth either way.
fn placements(args: &Args) -> Vec<Placement> {
    let n = f64::from(args.copies).sqrt().ceil() as u32;
    let spacing = 1.0 / f64::from(args.density).sqrt();
    let half = args.half();
    let mut rng = Rng::new(7);
    (0..args.copies)
        .map(|i| {
            let mut r = || f64::from(rng.unit());
            let x = -half + (f64::from(i % n) + 0.1 + 0.8 * r()) * spacing;
            let z = -half + (f64::from(i / n) + 0.1 + 0.8 * r()) * spacing;
            let yaw = (r() * std::f64::consts::PI) as f32;
            let scale = (0.8 + 0.4 * r()) as f32;
            Placement {
                position: [x, 0.0, z],
                linear: Linear::Scaled {
                    rotation: [0.0, yaw.sin(), 0.0, yaw.cos()],
                    scale: [scale; 3],
                },
                prototype: 0,
            }
        })
        .collect()
}

/// Cooks the tree and the forest's pages into an archive under the OS temp directory, named
/// after the tree and the settings; the cook leaves an archive whose inputs did not change as it
/// is.
fn cook(args: &Args) -> PathBuf {
    let source = std::fs::canonicalize(&args.tree)
        .unwrap_or_else(|e| panic!("{}: {e}", args.tree.display()));
    let mut h = DefaultHasher::new();
    let planted = (&args.node, &args.model);
    (&source, planted, args.copies, args.density.to_bits()).hash(&mut h);
    let dir = std::env::temp_dir().join("orr-forest");
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let stem = source
        .file_stem()
        .map_or_else(|| TREE.into(), |s| s.to_string_lossy());
    let out = dir.join(format!("{stem}-{:016x}.orr", h.finish()));
    let models = args
        .node
        .iter()
        .map(|n| NodeSelect { node: n.clone() })
        .collect();
    let mesh = MeshSettings {
        foliage: Some(FoliageSettings {
            density: Some(args.density),
            size: FoliageSize::Large,
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let usd = source.extension().is_some_and(|e| {
        ["usd", "usda", "usdc", "usdz"]
            .iter()
            .any(|u| e.eq_ignore_ascii_case(u))
    });
    let tree = if usd {
        Source::Usd {
            path: source,
            settings: UsdSettings {
                models,
                mesh,
                parts_from_skin: true,
                ..UsdSettings::default()
            },
        }
    } else {
        Source::Gltf {
            path: source,
            settings: GltfSettings {
                models,
                mesh,
                parts_from_skin: true,
                ..GltfSettings::default()
            },
        }
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::File(out.clone()),
            vec![
                AssetSpec {
                    name: TREE.into(),
                    source: tree,
                },
                AssetSpec {
                    name: FOREST.into(),
                    source: Source::Instances(Instances {
                        records: placements(args),
                        prototypes: vec![PrototypeSpec {
                            model: args.model(None),
                            ..PrototypeSpec::default()
                        }],
                        ..Instances::default()
                    }),
                },
            ],
        )],
    };
    let started = Instant::now();
    orr_cook::cook(&manifest, &CookOptions::default()).expect("cook");
    println!(
        "cooked {} in {:.1} s",
        out.display(),
        started.elapsed().as_secs_f64()
    );
    out
}

/// The ground, `half` m to each side, cooked into an in-memory pack.
fn cook_ground(half: f32) -> Arc<[u8]> {
    let soil = Material {
        base_color: orr_examples::rec2020(SOIL).to_array(),
        specular_roughness: 0.9,
        ..Material::default()
    };
    let mut floor = MeshBuilder::default();
    floor.quad(
        0,
        [
            Vec3::new(-half, 0.0, half),
            Vec3::new(half, 0.0, half),
            Vec3::new(half, 0.0, -half),
            Vec3::new(-half, 0.0, -half),
        ],
        64,
    );
    let mesh = |name: &str, mesh: MeshBuilder, material: Material| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh: mesh.finish(),
            materials: vec![material],
            settings: MeshSettings::default(),
        },
    };
    let made = |color: [f32; 3], roughness: f32, metal: f32| Material {
        base_color: orr_examples::rec2020(color).to_array(),
        specular_roughness: roughness,
        metalness: metal,
        ..Material::default()
    };
    // Each about 1 m in radius around its origin.
    let mut rock = MeshBuilder::default();
    rock.sphere(0, Vec3::ZERO, 1.0, 12);
    let mut chip = MeshBuilder::default();
    chip.cuboid(
        0,
        Vec3::new(-0.8, -0.25, -0.5),
        Vec3::new(0.8, 0.25, 0.5),
        2,
    );
    let mut stick = MeshBuilder::default();
    stick.tube(0, Vec3::NEG_X, Vec3::X, 0.09, 0.06, 8, 6);
    let mut can = MeshBuilder::default();
    can.sphere(0, Vec3::ZERO, 1.0, 16);
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                mesh(GROUND, floor, soil),
                mesh(PROPS[0], rock, made([0.42, 0.4, 0.37], 0.8, 0.0)),
                mesh(PROPS[1], chip, made([0.6, 0.56, 0.5], 0.7, 0.0)),
                mesh(PROPS[2], stick, made([0.2, 0.13, 0.08], 0.8, 0.0)),
                mesh(PROPS[3], can, made([0.75, 0.6, 0.35], 0.25, 1.0)),
            ],
        )],
    };
    orr_cook::cook(&manifest, &CookOptions::default())
        .expect("cook")
        .memory
        .remove(0)
}

/// Parts of the mesh of model `name` in `archive`.
fn parts(archive: &Archive, name: &str) -> u32 {
    let head = |id| entry_head(archive, id).unwrap_or_else(|| panic!("no entry {name}"));
    let model = ModelInfo::parse(&head(AssetId::from_name(name))).expect("model");
    MeshInfo::parse(&head(model.header.mesh))
        .expect("mesh")
        .parts
        .len() as u32
}

/// Scatters props of 1 to 15 cm in radius, smaller ones more often, on tiles.
fn scatter(w: &mut orr::SceneWriter<'_>, args: &Args, models: [ModelId; 4]) {
    let n = (args.props_half / PROP_TILE).ceil() as i32;
    let per_tile = (args.props * PROP_TILE * PROP_TILE).round() as u32;
    let mut rng = Rng::new(11);
    let (small, large) = (0.01f32, 0.15f32);
    let mut total = 0u64;
    for tz in -n..n {
        for tx in -n..n {
            let anchor = DVec3::new(f64::from(tx), 0.0, f64::from(tz)) * PROP_TILE;
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: per_tile,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor,
                })
                .expect("prop group");
            let rows = w.transforms(group, 0, per_tile).expect("prop transforms");
            for row in rows.iter_mut() {
                let u = rng.unit();
                let r = 1.0 / ((1.0 - u) / small + u / large);
                let at = Vec3::new(
                    rng.unit() * PROP_TILE as f32,
                    0.25 * r,
                    rng.unit() * PROP_TILE as f32,
                );
                let turn = Quat::from_rotation_y(rng.unit() * std::f32::consts::TAU);
                let squash = Vec3::new(1.0, 0.6 + 0.4 * rng.unit(), 0.7 + 0.3 * rng.unit());
                *row = Affine3::from_scale_rotation_translation(squash * r, turn, at).into();
            }
            let mut first = 0;
            // Nine in ten are rocks, chips and sticks, one in ten shiny.
            for (k, model) in models.into_iter().enumerate() {
                let copies = if k == 3 {
                    per_tile - first
                } else {
                    per_tile * 3 / 10
                };
                w.add_instances(&InstancesDesc {
                    model,
                    copies,
                    transforms: group,
                    first,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: f32::INFINITY,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .expect("props");
                first += copies;
                total += u64::from(copies);
            }
        }
    }
    println!("{total} props");
}

/// The middle, and the most any one is from it.
fn middle(v: &[f64]) -> (f64, f64) {
    let m = percentile(v, 0.5);
    (m, v.iter().map(|x| (x - m).abs()).fold(0.0, f64::max))
}

/// The renderer, the forest's scene and what each frame needs.
struct Bench {
    renderer: Renderer,
    _workers: Workers,
    sky: AtmosphereState,
    scene: SceneId,
    history: ViewHistoryId,
    target: Texture,
    extent: [u32; 2],
    tree: ModelId,
    steps: [ModelId; 2],
    /// The copies the wind writer sways, page by page.
    posed: Vec<Swaying>,
    /// Transforms in each copy's pose block.
    block: u32,
    pages: usize,
    wind: Vec2,
    traced: bool,
    sparse_paths: bool,
    half: f64,
    frame: u64,
    last_display: Option<Screenshot>,
    /// Stills are means of real-time frames.
    live: bool,
    /// Whether copies switch along the pixel chain rather than all drawing the tree.
    chain: bool,
    /// With `--window`, what it presents to, then the window, which outlives it.
    display: Option<Display>,
    window: Option<Window>,
}

impl Bench {
    fn new(args: &Args) -> Self {
        let gpu = device();
        let starting = args.window.then(StartingReconstruction::new);
        let path = cook(args);
        let archive = Archive::open(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let model = args.model(None);
        let cards = args.model(Some(Derived::Cards));
        let proxy = args.model(Some(Derived::Proxy));
        let block = parts(&archive, &model).max(parts(&archive, &cards));
        let pages: Vec<(AssetId, [i32; 3], u32)> = archive
            .entries()
            .iter()
            .filter(|e| e.class == Class::InstancePage as u16)
            // The tree's file may place copies of its own.
            .filter(|e| names::parse_page(archive.name(e)).is_some_and(|p| p.0 == FOREST))
            .map(|e| {
                let info = InstancePageInfo::parse(&read_blob(&archive, e, 0)).expect("page");
                (e.id, info.header.cell, u32::from(info.header.record_count))
            })
            .collect();
        assert!(!pages.is_empty(), "{}: no {FOREST} pages", path.display());
        let half = args.half();
        let ground_half = (half + 3000.0) as f32;
        let ground = spawn_cook(move || cook_ground(ground_half));
        let desc = RendererDesc {
            kernels: &KERNELS,
            ..RendererDesc::default()
        };
        let window = args
            .window
            .then(|| Window::new("orr forest", args.extent[0], args.extent[1]).lock_on_click());
        let display = window
            .as_ref()
            .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
        let mut renderer = Renderer::new(gpu, desc).expect("renderer");
        let workers = Workers::machine(renderer.loading());
        let history = renderer.create_view_history().expect("view history");
        let (mounts, frame) = mount_all_at(
            &mut renderer,
            vec![
                PackSource::File(path),
                PackSource::Memory(ground.join().expect("cook")),
            ],
            FIRST_FRAME,
        );
        if let Some(r) = starting {
            r.enable(&mut renderer);
        }
        let model_id = |r: &Renderer, name: &str| {
            r.model(mounts[0], AssetId::from_name(name))
                .unwrap_or_else(|e| panic!("model {name}: {e}"))
        };
        let tree = model_id(&renderer, &model);
        let steps = [model_id(&renderer, &cards), model_id(&renderer, &proxy)];
        let ground = renderer
            .model(mounts[1], AssetId::from_name(GROUND))
            .expect("ground model");
        if !args.lod0 {
            renderer
                .set_pixel_chain(tree, &steps, PixelSwitch::default())
                .expect("pixel chain");
        }
        let atmosphere = Atmosphere {
            ground_albedo: orr_examples::rec2020(SOIL),
            ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
        };
        let mut sky =
            AtmosphereState::new(&renderer.pipeline_jobs(), &atmosphere, 0).expect("atmosphere");
        sky.skip_fades();
        let scene = renderer
            .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
            .expect("scene");
        renderer.wait_paths().expect("path kernels");

        // A page whose cell comes within the sway radius of the middle takes poses.
        let reach = args.sway_radius + CELL * std::f64::consts::FRAC_1_SQRT_2;
        let near = |cell: [i32; 3]| {
            let middle = |c: i32| (f64::from(c) + 0.5) * CELL;
            middle(cell[0]).hypot(middle(cell[2])) <= reach
        };
        let posed_records: u32 = pages.iter().filter(|p| near(p.1)).map(|p| p.2).sum();
        let page_ids: Vec<_> = pages
            .iter()
            .map(|p| {
                renderer
                    .instance_page(mounts[0], p.0)
                    .expect("instance page")
            })
            .collect();
        let renderer_models: std::collections::HashMap<AssetId, ModelId> = PROPS
            .iter()
            .map(|n| AssetId::from_name(n))
            .map(|id| (id, renderer.model(mounts[1], id).expect("prop model")))
            .collect();
        let frame = frame + 1;
        let listed = [scene];
        let f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        let placements = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("transform group");
        w.transforms(placements, 0, 1).expect("transforms")[0] = Affine3::IDENTITY.into();
        w.add_instances(&InstancesDesc {
            model: ground,
            copies: 1,
            transforms: placements,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1.0e5,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("ground");
        if args.props > 0.0 {
            let models = PROPS.map(|n| {
                let id = AssetId::from_name(n);
                renderer_models[&id]
            });
            scatter(&mut w, args, models);
        }
        let poses = (posed_records > 0).then(|| {
            w.create_transform_group(&TransformGroupDesc {
                count: posed_records * block,
                writer: GroupWriter::Gpu,
                kind: GroupKind::Poses,
                anchor: DVec3::ZERO,
            })
            .expect("pose group")
        });
        let mut posed = Vec::new();
        let mut index = 0;
        for (&(_, cell, records), &page) in pages.iter().zip(&page_ids) {
            let pose = poses.filter(|_| near(cell)).map(|group| Pose {
                group,
                index,
                variants: 1,
                stride: 1,
            });
            let listed: Vec<(ModelId, Pose)> = pose.map(|p| (tree, p)).into_iter().collect();
            let range = w
                .add_instance_page(&InstancePageRef {
                    page,
                    frame: None,
                    poses: &listed,
                    material_sets: &[],
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: 1.0e5,
                    animation_range: if pose.is_some() { 1.0e5 } else { 0.0 },
                    user_tag: 0,
                })
                .expect("instance page");
            if pose.is_some() {
                index += records;
                posed.push(Swaying {
                    copies: range,
                    parts: block,
                });
            }
        }
        sky.set_lights(&[w.add_light(&Light::Directional(sun())).expect("sun")]);
        w.set_environment(sky.data());
        w.set_medium(sky.data());
        // Trees start out as they stand in it.
        w.set_wind(&Wind {
            velocity: if args.compare.is_some() {
                Vec2::ZERO
            } else {
                args.wind
            },
            ..Wind::default()
        });
        drop(w);
        f.end().expect("end frame");

        let extent = args.extent;
        let target = gpu
            .create_texture(
                &TextureDesc::d2(
                    Format::Rgba8Unorm,
                    extent[0],
                    extent[1],
                    TextureUsage::STORAGE | TextureUsage::SAMPLED,
                ),
                TextureMemory::Dedicated,
                "forest target",
            )
            .expect("target");
        println!(
            "{} copies on {} pages, {} posed with {block} transforms each",
            args.copies,
            pages.len(),
            posed.iter().map(|s| s.copies.count).sum::<u32>()
        );
        Bench {
            renderer,
            _workers: workers,
            sky,
            scene,
            history,
            target,
            extent,
            tree,
            steps,
            posed,
            block,
            pages: pages.len(),
            wind: args.wind,
            traced: args.traced,
            sparse_paths: args.sparse_paths,
            half,
            frame,
            last_display: None,
            live: false,
            chain: !args.lod0,
            display,
            window,
        }
    }

    /// Renders one frame from `eye` turned by `rotation`, at `time` or else on the fixed clock;
    /// with `reference`, an accumulated reference frame into a radiance target, held still. With
    /// a window, it presents to its display. With `capture`, returns its screenshot: the
    /// scene-referred radiance for a reference frame, the display image otherwise.
    fn frame(
        &mut self,
        eye: DVec3,
        rotation: Quat,
        time: Option<FrameTime>,
        cut: bool,
        reference: bool,
        capture: bool,
    ) -> Option<Screenshot> {
        self.frame += 1;
        let listed = [self.scene];
        let windowed = self.display.is_some();
        let mut f = self
            .renderer
            .begin_frame(FrameDesc {
                time: time.unwrap_or_else(|| fixed_time(self.frame)),
                scenes: &listed,
                display: self.display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        if windowed && f.display().is_none() {
            f.end().expect("end frame");
            return None;
        }
        let view = LitView {
            scene: self.scene,
            history: self.history,
            position: eye,
            rotation,
            projection: Projection::Centered {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens: if reference {
                Lens {
                    shutter: 0.0,
                    ..Lens::default()
                }
            } else {
                Lens::default()
            },
            camera_cut: cut,
            not_rendering_scene: false,
            screenshot: capture.then_some(if reference {
                ScreenshotRequest::SceneReferred { rec709: true }
            } else if self.live {
                ScreenshotRequest::SceneReferred { rec709: true }
            } else {
                ScreenshotRequest::Display { include_ui: false }
            }),
            texture_filter: TextureFilter::Hardware,
            target: if reference || self.live {
                ViewTarget::Radiance {
                    extent: self.extent,
                }
            } else if windowed {
                ViewTarget::Display
            } else {
                ViewTarget::Texture(&self.target)
            },
        };
        let lighting = ViewLighting {
            reference: reference.then(ReferenceSettings::default),
            traced_primary: self.traced,
            sparse_paths: self.sparse_paths,
            ..ViewLighting::default()
        };
        let output = ViewOutput::default();
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        // A still holds the trees at rest.
        let velocity = if reference { Vec2::ZERO } else { self.wind };
        f.scene(self.scene).expect("scene writer").set_wind(&Wind {
            velocity,
            ..Wind::default()
        });
        let (sky, copies) = (&mut self.sky, &self.posed);
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            c.sway(copies, None).expect("sway");
        })
        .expect("update scenes");
        f.render_view(&view, &lighting, &output, &mut ViewHooks::default())
            .expect("render view");
        let point = f.end().expect("end frame");
        if !capture {
            return None;
        }
        device()
            .queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(60))
            .expect("wait");
        self.renderer.screenshots(self.history, id).pop()
    }

    /// Renders `frames` frames of `script` and returns the figures of the frames that completed.
    fn script(&mut self, script: Script, frames: u64) -> Vec<FrameStats> {
        let mut samples: Vec<FrameStats> = Vec::new();
        for i in 0..frames {
            let s = i as f64 / frames.saturating_sub(1).max(1) as f64;
            let (eye, at) = script.camera(s, self.half);
            let last = i + 1 == frames;
            if let Some(shot) = self.frame(eye, look(eye, at), None, i == 0, false, last) {
                self.last_display = Some(shot);
            }
            let stats = self.renderer.stats();
            if stats.frame != 0 && samples.last().is_none_or(|p| p.frame != stats.frame) {
                samples.push(stats.clone());
            }
        }
        samples
    }

    /// The scene-referred still of `script`: the mean of `frames` reference frames.
    fn still(&mut self, script: Script, frames: u32) -> Screenshot {
        let (eye, at) = script.camera(STILL_AT, self.half);
        let mut mean: Option<Screenshot> = None;
        for i in 0..frames {
            let shot = self
                .frame(
                    eye,
                    look(eye, at),
                    None,
                    i == 0 && !self.live,
                    !self.live,
                    true,
                )
                .expect("still screenshot");
            match &mut mean {
                Some(m) => m
                    .rgba
                    .iter_mut()
                    .zip(&shot.rgba)
                    .for_each(|(sum, v)| *sum += v),
                None => mean = Some(shot),
            }
        }
        let mut mean = mean.expect("a still takes a frame");
        mean.rgba.iter_mut().for_each(|v| *v /= frames as f32);
        mean
    }

    /// Each script's still with every copy as the tree and along its pixel chain, and the FLIP
    /// between them; writes the images as `<stem>-<script>-tree.png` and `-chain.png`.
    fn compare(&mut self, frames: u32, stem: &std::path::Path) -> Vec<Value> {
        let mut out = Vec::new();
        for script in Script::ALL {
            self.renderer.set_chain(self.tree, &[]).expect("chain");
            let tree = self.still(script, frames);
            self.renderer
                .set_pixel_chain(self.tree, &self.steps, PixelSwitch::default())
                .expect("pixel chain");
            let chain = self.still(script, frames);
            let gain = STILL_GRAY / mean_luminance(&tree).max(1e-9);
            let [a, b] = [&tree, &chain].map(|s| encode(s, gain));
            let error = flip(&a, &b);
            for (image, side) in [(&a, "tree"), (&b, "chain")] {
                let path =
                    PathBuf::from(format!("{}-{}-{side}.png", stem.display(), script.name()));
                let Pixels::Rgba8(rgba8) = &image.pixels else {
                    unreachable!()
                };
                let image = Srgb8Image {
                    size: [image.width, image.height],
                    rgba: rgba8.clone(),
                };
                orr_examples::save_png(&image, &path);
            }
            println!(
                "{:>8}: FLIP of the chain against the tree {:.4} mean, {:.4} p99",
                script.name(),
                error.mean,
                error.p99
            );
            out.push(json!({
                "script": script.name(),
                "frames": frames,
                "flip_mean": error.mean,
                "flip_p99": error.p99,
            }));
        }
        out
    }

    /// Frames from `script`'s still until the PTLAS has written what the new cutoff changes.
    fn settle(&mut self, script: Script, reference: bool) -> FrameStats {
        let (eye, at) = script.camera(STILL_AT, self.half);
        let mut quiet = 0;
        for i in 0..600 {
            self.frame(eye, look(eye, at), None, false, reference, false);
            let s = self.renderer.stats();
            quiet = if s.rt.deferred == 0 { quiet + 1 } else { 0 };
            if i >= 24 && quiet >= 16 {
                break;
            }
        }
        self.renderer.stats().clone()
    }

    /// Times and pictures of each cutoff against the first.
    fn trial(&mut self, args: &Args, stem: &std::path::Path) {
        use std::collections::BTreeMap;
        use std::sync::atomic::Ordering;
        let set = |px: f32| orr::scene::RT_MIN_PIXELS.store(px.to_bits(), Ordering::Relaxed);
        for &script in &args.scripts {
            let name = script.name();
            set(args.cutoffs[0]);
            for _ in 0..3 {
                self.settle(script, false);
            }
            let n = args.cutoffs.len();
            // Per cutoff, per round: ms of a whole frame still and moving, and of each pass alone.
            let mut still = vec![Vec::new(); n];
            let mut moving = vec![Vec::new(); n];
            let mut passes: Vec<BTreeMap<&'static str, Vec<f64>>> = vec![BTreeMap::new(); n];
            let mut counts = vec![(0, 0, 0, 0); n];
            for round in 0..args.rounds {
                for j in 0..n {
                    let k = if round % 2 == 0 { j } else { n - 1 - j };
                    set(args.cutoffs[k]);
                    let s = self.settle(script, false);
                    counts[k] = (s.rt.small, s.rt.writes, s.rt.rebuilt, s.rt.deferred);
                    let run = |b: &mut Self, frames: u64, span: f64, exact: bool| {
                        b.renderer.set_exact_timing(exact);
                        let mut out: Vec<FrameStats> = Vec::new();
                        // The first figures read are of frames before these.
                        for i in 0..frames + 6 {
                            let at = STILL_AT + span * i as f64 / frames as f64;
                            let (eye, to) = script.camera(at, b.half);
                            b.frame(eye, look(eye, to), None, false, false, false);
                            let s = b.renderer.stats();
                            if i >= 6 && out.last().is_none_or(|p| p.frame != s.frame) {
                                out.push(s.clone());
                            }
                        }
                        b.renderer.set_exact_timing(false);
                        out
                    };
                    let live = run(self, 40, 0.0, false);
                    still[k].push(percentile(&frame_gpu_ms(live.iter()), 0.5));
                    let exact = run(self, 12, 0.0, true);
                    for (p, ms) in pass_times(exact.iter()) {
                        passes[k].entry(p).or_default().push(percentile(&ms, 0.5));
                    }
                    let live = run(self, 48, 0.05, false);
                    moving[k].push(percentile(&frame_gpu_ms(live.iter()), 0.5));
                }
            }
            for (k, &px) in args.cutoffs.iter().enumerate() {
                let less = |v: &[Vec<f64>]| {
                    let d: Vec<f64> = v[0].iter().zip(&v[k]).map(|(a, b)| a - b).collect();
                    middle(&d)
                };
                let (s, m) = (less(&still), less(&moving));
                println!(
                    "TIME {name} cutoff {px}: still {:.3} saves {:.3} +-{:.3}, moving {:.3} saves {:.3} +-{:.3} ms; small {} writes {} rebuilt {} deferred {}",
                    middle(&still[k]).0,
                    s.0,
                    s.1,
                    middle(&moving[k]).0,
                    m.0,
                    m.1,
                    counts[k].0,
                    counts[k].1,
                    counts[k].2,
                    counts[k].3,
                );
            }
            let mut names: Vec<_> = passes[0].iter().map(|(p, v)| (*p, middle(v).0)).collect();
            names.sort_by(|a, b| b.1.total_cmp(&a.1));
            for (p, _) in names.into_iter().take(12) {
                let row: Vec<String> = passes
                    .iter()
                    .map(|m| {
                        m.get(p)
                            .map_or("-".into(), |v| format!("{:.3}", middle(v).0))
                    })
                    .collect();
                println!("PASS {name} {p}: {}", row.join(" "));
            }
            if args.refs == 0 {
                continue;
            }
            // The first cutoff again at the end is the noise of the pictures.
            let mut arms = args.cutoffs.clone();
            arms.push(args.cutoffs[0]);
            let mut base: Option<(Screenshot, f64, Image)> = None;
            for (k, &px) in arms.iter().enumerate() {
                set(px);
                self.live = !args.exact_refs;
                self.settle(script, args.exact_refs);
                let shot = self.still(script, args.refs);
                self.live = false;
                let gain = base
                    .as_ref()
                    .map_or_else(|| STILL_GRAY / mean_luminance(&shot).max(1e-9), |b| b.1);
                let image = encode(&shot, gain);
                let tag = if k + 1 == arms.len() {
                    "again".into()
                } else {
                    format!("{px}")
                };
                let path = PathBuf::from(format!("{}-{name}-{tag}.png", stem.display()));
                let Pixels::Rgba8(rgba) = &image.pixels else {
                    unreachable!()
                };
                orr_examples::save_png(
                    &Srgb8Image {
                        size: [image.width, image.height],
                        rgba: rgba.clone(),
                    },
                    &path,
                );
                if let Some((b, _, bi)) = &base {
                    let error = flip(bi, &image);
                    let tiles = tile_changes(b, &shot, 40);
                    let abs: Vec<f64> = tiles.iter().map(|t| t.abs()).collect();
                    println!(
                        "PICTURE {name} {tag}: light {:+.3}%, FLIP {:.4} mean {:.4} p99, tiles of 40 px {:+.2}% to {:+.2}%, half over {:.2}%, 1 in 20 over {:.2}%",
                        100.0 * (mean_luminance(&shot) / mean_luminance(b) - 1.0),
                        error.mean,
                        error.p99,
                        percentile(&tiles, 0.0),
                        percentile(&tiles, 1.0),
                        percentile(&abs, 0.5),
                        percentile(&abs, 0.95),
                    );
                } else {
                    base = Some((shot, gain, image));
                }
            }
        }
    }

    /// Flies through the forest in the window until it closes.
    fn fly(&mut self) {
        let start = |script: Script, half: f64| {
            let (eye, at) = script.camera(STILL_AT, half);
            Camera::placed(script.name(), eye, look(eye, at), FOV_Y)
        };
        let mut camera = start(Script::Walk, self.half);
        let started = Instant::now();
        let mut previous = 0.0;
        let mut cut = true;
        let mut titled = Instant::now();
        loop {
            let Some(w) = self.window.as_mut() else {
                return;
            };
            if !w.pump_showing_paths(&self.renderer) {
                return;
            }
            let t = started.elapsed().as_secs_f64();
            let dt = (t - previous) as f32;
            previous = t;
            let keys = w.take_keys();
            camera.fly(w, FLY_SPEED, dt);
            for key in keys {
                let script = match key {
                    KeyCode::Digit1 => Some(Script::Walk),
                    KeyCode::Digit2 => Some(Script::Canopy),
                    KeyCode::Digit3 => Some(Script::Far),
                    _ => None,
                };
                if let Some(script) = script {
                    camera = start(script, self.half);
                    cut = true;
                }
                match key {
                    KeyCode::KeyT => self.traced = !self.traced,
                    KeyCode::KeyC => {
                        self.chain = !self.chain;
                        if self.chain {
                            self.renderer
                                .set_pixel_chain(self.tree, &self.steps, PixelSwitch::default())
                                .expect("pixel chain");
                        } else {
                            self.renderer.set_chain(self.tree, &[]).expect("chain");
                        }
                    }
                    KeyCode::KeyL => note_view("forest", &camera),
                    _ => {}
                }
            }
            let time = FrameTime {
                absolute: fixed_time(FIRST_FRAME).absolute + t,
                delta: dt,
            };
            self.frame(
                camera.position,
                camera.rotation(),
                Some(time),
                cut,
                false,
                false,
            );
            cut = false;
            if titled.elapsed() >= TITLE_EVERY {
                titled = Instant::now();
                let stats = self.renderer.stats();
                let title = format!(
                    "orr forest: {}, {}, {:.2} ms GPU, {} part instances",
                    if self.traced { "traced" } else { "raster" },
                    if self.chain {
                        "pixel chain"
                    } else {
                        "tree only"
                    },
                    GpuBusy::default().add(&stats.gpu),
                    stats.rt.parts
                );
                if let Some(w) = self.window.as_mut() {
                    w.set_title(&title);
                }
            }
        }
    }

    /// Device memory by kind and the streamed pools' fill.
    fn memory(&self) -> Value {
        let report = device().memory_report();
        println!("\n{:>24} {:>12}", "memory", "MiB");
        let mut kinds = Map::new();
        for (name, kind) in [
            ("upload", MemoryKind::Upload),
            ("device_local", MemoryKind::DeviceLocal),
            ("readback", MemoryKind::Readback),
            ("staging", MemoryKind::Staging),
        ] {
            let bytes = report.kind(kind).bytes;
            println!("{name:>24} {:>12.1}", mib(bytes));
            kinds.insert(format!("{name}_bytes"), bytes.into());
        }
        let mut pools = Map::new();
        for p in self.renderer.scene_memory().pools {
            println!(
                "{:>24} {:>12.1} ({:.1} used)",
                p.name,
                mib(p.bytes),
                mib(p.used)
            );
            pools.insert(p.name.into(), json!({ "bytes": p.bytes, "used": p.used }));
        }
        json!({ "kinds": kinds, "pools": pools })
    }
}

/// The rotation of a camera at `eye` looking at `at`, up the vertical.
fn look(eye: DVec3, at: DVec3) -> Quat {
    view::look_at_quat(Vec3::ZERO, (at - eye).as_vec3(), Vec3::Y).inverse()
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

/// Mean Rec.709 luminance of a scene-referred screenshot.
fn mean_luminance(shot: &Screenshot) -> f64 {
    let y = orr_examples::quality::luminance(&shot.rgba);
    y.iter().map(|&v| f64::from(v)).sum::<f64>() / y.len().max(1) as f64
}

/// A scene-referred screenshot scaled by `gain` and encoded as sRGB, clipped at white.
fn encode(shot: &Screenshot, gain: f64) -> Image {
    let rgba8 = shot
        .rgba
        .as_chunks::<4>()
        .0
        .iter()
        .flat_map(|p| {
            let [r, g, b] =
                [p[0], p[1], p[2]].map(|c| orr_color::srgb8_encode((f64::from(c) * gain) as f32));
            [r, g, b, 255]
        })
        .collect();
    Image {
        width: shot.size[0],
        height: shot.size[1],
        pixels: Pixels::Rgba8(rgba8),
    }
}

/// Each sample's figure `f`.
fn series(samples: &[FrameStats], f: impl Fn(&FrameStats) -> f64) -> Vec<f64> {
    samples.iter().map(f).collect()
}

/// The PTLAS figures, by name, each a function of a frame's figures.
type Figure = (&'static str, fn(&FrameStats) -> f64);
const RT_FIGURES: [Figure; 10] = [
    ("cell partitions", |s| f64::from(s.rt.partitions)),
    ("global instances", |s| f64::from(s.rt.global)),
    ("part instances", |s| f64::from(s.rt.parts)),
    ("part runs refused", |s| f64::from(s.rt.parts_refused)),
    ("run states", |s| f64::from(s.rt.run_states)),
    ("run states refused", |s| f64::from(s.rt.run_states_refused)),
    ("instance writes", |s| f64::from(s.rt.writes)),
    ("rebuilt", |s| f64::from(s.rt.rebuilt)),
    ("deferred", |s| f64::from(s.rt.deferred)),
    ("PTLAS MiB", |s| mib(s.rt.bytes)),
];

fn print_script(script: Script, samples: &[FrameStats]) {
    let frames = frame_gpu_ms(samples.iter());
    println!(
        "\n{}: {} frames, GPU frame {:.3} ms median, {:.3} ms p90",
        script.name(),
        samples.len(),
        percentile(&frames, 0.5),
        percentile(&frames, 0.9)
    );
    let mut passes: Vec<(&str, f64, f64)> = pass_times(samples.iter())
        .into_iter()
        .map(|(n, v)| (n, percentile(&v, 0.5), percentile(&v, 0.9)))
        .collect();
    passes.sort_by(|a, b| b.1.total_cmp(&a.1));
    println!("{:>36} {:>10} {:>10}", "pass", "median", "p90");
    for (name, m, p) in passes.iter().take(LISTED_PASSES) {
        println!("{name:>36} {m:>10.3} {p:>10.3}");
    }
    println!("{:>36} {:>10} {:>10}", "PTLAS", "median", "max");
    for (name, f) in RT_FIGURES {
        let v = series(samples, f);
        println!(
            "{name:>36} {:>10.1} {:>10.1}",
            percentile(&v, 0.5),
            percentile(&v, 1.0)
        );
    }
}

fn script_report(script: Script, samples: &[FrameStats]) -> Value {
    let frames = frame_gpu_ms(samples.iter());
    let passes: Map<String, Value> = pass_times(samples.iter())
        .into_iter()
        .map(|(n, v)| (n.to_owned(), percentile(&v, 0.5).into()))
        .collect();
    let rt: Map<String, Value> = RT_FIGURES
        .iter()
        .map(|&(name, f)| {
            let v = series(samples, f);
            (
                name.to_owned(),
                json!({ "median": percentile(&v, 0.5), "max": percentile(&v, 1.0) }),
            )
        })
        .collect();
    json!({
        "script": script.name(),
        "frames": samples.len(),
        "gpu_frame_ms_median": percentile(&frames, 0.5),
        "gpu_frame_ms_p90": percentile(&frames, 0.9),
        "passes_ms_median": passes,
        "ptlas": rt,
    })
}

/// How much brighter `b` is than `a`, %, by square tiles of `n` pixels.
fn tile_changes(a: &Screenshot, b: &Screenshot, n: usize) -> Vec<f64> {
    let [w, h] = a.size.map(|v| v as usize);
    let [ya, yb] = [a, b].map(|s| orr_examples::quality::luminance(&s.rgba));
    let mut out = Vec::new();
    for ty in 0..h / n {
        for tx in 0..w / n {
            let mut sums = [0.0f64; 2];
            for y in ty * n..(ty + 1) * n {
                for x in tx * n..(tx + 1) * n {
                    sums[0] += f64::from(ya[y * w + x]);
                    sums[1] += f64::from(yb[y * w + x]);
                }
            }
            out.push(100.0 * (sums[1] / sums[0].max(1e-12) - 1.0));
        }
    }
    out
}
