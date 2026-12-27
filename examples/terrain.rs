//! `orr_terrain`'s ground on mountains out of a formula (`terrain/land.slang`), 16 km from side to
//! side: soil, meadow, gravel and rock whose photographed textures repeat every few meters without
//! the repeat showing, and `orr_terrain`'s grass on the meadows, under a sun, a sky and the air
//! between.
//!
//! `terrain [--materials DIR] [--cache DIR] [--view x,y,z,yaw,pitch,fov] [--sun ELEVATION,AZIMUTH]
//! [--no-grass] [--reference] [--extent WxH] [--reconstruction off|native|upscale|quality|performance] [--ev100 V]
//! [--frames N] [--headless] [--timings] [--out frame.png]`. The textures are photographs published by Poly Haven
//! under CC0, downloaded for the run, or `--materials` reads them from
//! `DIR/{soil,meadow,gravel,rock}`, each holding `albedo`, `normal`, `roughness` and `height` images;
//! `--cache` keeps what it cooks of them in a directory for the next run. Windowed runs fly the
//! camera with WASD, Q and E and the right mouse button; `P` prints the camera as a `--view` value,
//! whose y is its height over the ground. Headless runs hold it still and write the last frame.
//! `--timings` prints the time from one frame to the next and the GPU time of each pass, the median
//! over the second half of the run.
#![allow(clippy::print_stdout, reason = "the example's own output")]

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{
    Allocation, Device, Format, Hazards, MemoryKind, QueueKind, ShaderStage, SpecData, Stages,
    TextureDesc, TextureMemory, TextureUsage, TimelinePoint,
};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, Mat4, UVec2, Vec3};
use orr::output::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, Exposure, HookPass, Reconstruction,
    ScreenshotRequest, UpscaleMode, UpscaleQuality, ViewOutput,
};
use orr::pack::material::{Material, TextureBinding, slot};
use orr::pack::{AssetId, Target};
use orr::scene::{
    FrameTime, Lens, Light, OpaquePass, PackSource, ProducerId, Projection, RendererDesc,
    SceneDesc, TextureFilter,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, Manifest, MeshSettings, Source, TextureSettings, Usage,
};
use orr_examples::fetch::{TempDir, download_all};
use orr_examples::fly::{Camera, note_view};
use orr_examples::mesh::MeshBuilder;
use orr_examples::perf::{pass_times, percentile};
use orr_examples::scene::direction;
use orr_examples::shaders::altitude;
use orr_examples::shaders::types::Mountains;
use orr_examples::terrain::{grass as grass_kernels, ground as ground_kernels, linked};
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at,
};
use orr_terrain::grass::{self, Grass, GrassDesc, GrassSettings, Palette, Sun, Wind};
use orr_terrain::ground::{
    Beds, FrameInput, Ground, GroundDesc, GroundSettings, Kernels, Layer, Pipelines, Relief, Stones,
};

const HEADLESS_EXTENT: [u32; 2] = [1920, 1080];
const HEADLESS_FRAMES: u64 = 64;
/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
/// Frames before averaging starts.
const ACCUMULATE_AFTER: u32 = 8;
/// Bounces of the reference.
const REFERENCE_DEPTH: u32 = 16;
/// m/s the camera flies at.
const SPEED: f32 = 6.0;
const GROUND: ProducerId = ProducerId(0);
const GRASS: ProducerId = ProducerId(1);
/// The sun's beam over the sky's light on level ground, about what a clear sky gives.
const SUN_OVER_SKY: f32 = 6.0;

/// Where Poly Haven keeps a texture set's images.
const FILES_URL: &str = "https://dl.polyhaven.org/file/ph-assets/Textures/";

/// A layer of the ground, in the order `terrain/land.slang` names them.
struct Kind {
    name: &'static str,
    /// The Poly Haven texture set.
    set: &'static str,
    /// m: how wide one repeat of it is.
    size: f32,
    /// How far its textures turn on ground seen from above and from the side, in rad.
    turns: [f32; 2],
    /// A factor on its color, which brings the gravel and the rock that it fell from together.
    tint: [f32; 3],
    /// Whether it is bedrock, which breaks into blocks.
    bedrock: bool,
    /// How wide the largest stones in it are, in m, and how much of it they cover.
    stones: Option<[f32; 2]>,
}

/// The layer that is bedrock, whose pieces lie in the others.
const ROCK: u32 = 3;

const TURN: f32 = std::f32::consts::PI;
const KINDS: [Kind; 4] = [
    Kind {
        name: "soil",
        set: "forest_ground_04",
        size: 3.0,
        turns: [TURN, 0.3],
        tint: [1.0; 3],
        bedrock: false,
        stones: Some([0.7, 0.12]),
    },
    Kind {
        name: "meadow",
        set: "forrest_ground_01",
        size: 2.0,
        turns: [TURN, 0.3],
        tint: [0.5, 0.6, 0.5],
        bedrock: false,
        stones: Some([1.1, 0.06]),
    },
    Kind {
        name: "gravel",
        set: "rock_ground_02",
        size: 3.0,
        turns: [TURN, 0.3],
        tint: [1.15, 1.15, 1.25],
        bedrock: false,
        stones: Some([0.9, 0.45]),
    },
    Kind {
        name: "rock",
        set: "marble_cliff_06",
        size: 8.0,
        turns: [TURN, 0.12],
        tint: [0.85, 1.0, 1.2],
        bedrock: true,
        stones: None,
    },
];

/// The images of a layer: its name in a directory of materials, and its ending in a Poly Haven set.
const MAPS: [(&str, &str); 4] = [
    ("albedo", "diff"),
    ("normal", "nor_gl"),
    ("roughness", "rough"),
    ("height", "disp"),
];

/// m: the land's height at (`x`, `z`).
fn land_height(gpu: &Device, x: f64, z: f64) -> f64 {
    let stage = ShaderStage::new(gpu, &altitude::MODULE, "main", SpecData::default())
        .expect("altitude kernel");
    let pipeline = gpu
        .create_compute_pipeline(&stage, "altitude")
        .expect("altitude pipeline");
    let mut land = gpu
        .gpu_malloc::<Mountains>(MemoryKind::Upload, 1, "land")
        .expect("land");
    land.as_mut_slice().expect("mapped")[0] = bytemuck::Zeroable::zeroed();
    let height = gpu
        .gpu_malloc::<f32>(MemoryKind::Readback, 1, "height")
        .expect("height");
    let mut root = gpu
        .gpu_malloc::<altitude::Root>(MemoryKind::Upload, 1, "root")
        .expect("root");
    root.as_mut_slice().expect("mapped")[0] = altitude::Root {
        land: land.gpu(),
        height: height.gpu(),
        at_x: x as f32,
        at_z: z as f32,
        _pad: 0,
    };
    let render = gpu.queue(QueueKind::Render).expect("render queue");
    let mut list = render.command_list().expect("command list");
    list.dispatch(&pipeline, root.gpu(), [1, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    let point = render.submit(vec![list], &[]).expect("submit");
    render.wait(point, Duration::from_secs(10)).expect("wait");
    height.as_slice().expect("mapped")[0].into()
}

/// The color of the soil and the meadow under the grass, linear Rec.2020.
const SOIL: [f32; 3] = [0.13, 0.13, 0.07];
/// The meadows' grass: lush in the hollows, and hay on the heights and where the ground is thin.
const PALETTES: [Palette; 2] = [
    Palette {
        live: [0.134, 0.201, 0.06],
        dry: [0.32, 0.296, 0.196],
        dead_share: 0.12,
        color_jitter: 0.14,
        height_variance: 0.35,
        dead_patch_size: 5.0,
        root: [0.255, 0.294, 0.138],
        tip_dryness: 0.7,
        roughness: [0.5, 0.85],
    },
    Palette {
        live: [0.205, 0.244, 0.097],
        dry: [0.368, 0.336, 0.234],
        dead_share: 0.5,
        color_jitter: 0.14,
        height_variance: 0.4,
        dead_patch_size: 9.0,
        root: [0.297, 0.307, 0.167],
        tip_dryness: 0.9,
        roughness: [0.6, 0.85],
    },
];

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("terrain");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// The images of each layer, by [`MAPS`], and the directory they were downloaded to, if they were.
fn images(options: &Options) -> (Vec<[PathBuf; 4]>, Option<TempDir>) {
    if let Some(dir) = options.value("--materials") {
        let find = |kind: &Kind, map: &str| {
            let dir = Path::new(dir).join(kind.name);
            let files =
                std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
            files
                .map(|f| f.expect("a directory entry").path())
                .find(|p| p.file_stem().is_some_and(|s| s == map))
                .unwrap_or_else(|| panic!("no {map} image in {}", dir.display()))
        };
        return (
            KINDS
                .iter()
                .map(|kind| MAPS.map(|(map, _)| find(kind, map)))
                .collect(),
            None,
        );
    }
    let names: Vec<String> = KINDS
        .iter()
        .flat_map(|k| {
            MAPS.map(|(_, map)| {
                let ending = if map == "disp" { "png" } else { "jpg" };
                format!("{ending}/2k/{0}/{0}_{map}_2k.{ending}", k.set)
            })
        })
        .collect();
    let dir = TempDir::new("orr-terrain");
    let paths = download_all(FILES_URL, &names, &dir.0);
    let sets = paths.as_chunks::<4>().0.to_vec();
    (sets, Some(dir))
}

/// The layers' materials, on a small mesh, with what the heights of each come to.
fn cook(images: &[[PathBuf; 4]], cache: Option<PathBuf>) -> (Arc<[u8]>, Vec<Relief>) {
    let usages = [
        Usage::Color,
        Usage::Normal,
        Usage::Linear1,
        Usage::Displacement,
    ];
    let slots = [
        slot::BASE_COLOR,
        slot::NORMAL,
        slot::ROUGHNESS,
        slot::DISPLACEMENT,
    ];
    let mut assets = Vec::new();
    let mut materials = Vec::new();
    let mut reliefs = Vec::new();
    let mut mesh = MeshBuilder::default();
    for (section, (kind, images)) in KINDS.iter().zip(images).enumerate() {
        let [_, normal, _, height] = images;
        reliefs.push(orr_examples::measure_relief(height, normal, kind.size));
        let mut material = Material {
            base_color: kind.tint,
            specular_roughness: 1.0,
            // The ground takes its heights by the layer's relief.
            displacement_scale: 0.0,
            ..Material::default()
        };
        for ((path, usage), slot) in images.iter().zip(usages).zip(slots) {
            let name = format!("{}/{slot}", kind.name);
            material.textures[slot] = TextureBinding {
                texture: AssetId::from_name(&name),
                ..bytemuck::Zeroable::zeroed()
            };
            assets.push(AssetSpec {
                name,
                source: Source::Texture {
                    path: path.clone(),
                    settings: TextureSettings {
                        usage,
                        ..TextureSettings::default()
                    },
                },
            });
        }
        materials.push(material);
        let x = section as f32;
        let corner = |x: f32, z: f32| Vec3::new(x, 0.0, z);
        mesh.quad(
            section,
            [
                corner(x, 1.0),
                corner(x + 1.0, 1.0),
                corner(x + 1.0, 0.0),
                corner(x, 0.0),
            ],
            1,
        );
    }
    assets.push(AssetSpec {
        name: "layers".into(),
        source: Source::Mesh {
            mesh: mesh.finish(),
            materials,
            settings: MeshSettings::default(),
        },
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let options = CookOptions {
        cache,
        ..CookOptions::default()
    };
    let pack = orr_cook::cook(&manifest, &options)
        .expect("cook")
        .memory
        .remove(0);
    (pack, reliefs)
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
fn run(options: &Options) -> Option<Capture> {
    let reference = options.has("--reference");
    let extent = options.extent(if options.headless {
        HEADLESS_EXTENT
    } else {
        [2560, 1440]
    });
    let reconstruction = match options.value("--reconstruction") {
        Some("off") => Reconstruction::Off,
        Some("native") => Reconstruction::Dlaa,
        Some("upscale") => Reconstruction::default(),
        Some("quality") => Reconstruction::Upscale(UpscaleQuality::Fixed(UpscaleMode::Quality)),
        Some("performance") => {
            Reconstruction::Upscale(UpscaleQuality::Fixed(UpscaleMode::Performance))
        }
        Some(other) => panic!(
            "--reconstruction {other}: expected off, native, upscale, quality or performance"
        ),
        None if options.headless || reference => Reconstruction::Off,
        None => Reconstruction::default(),
    };
    let ev100 = options
        .value("--ev100")
        .map(|v| v.parse().expect("an EV100"));
    let sun = options.value("--sun").map_or([32.0, 40.0], |v| {
        let (elevation, azimuth) = v.split_once(',').expect("ELEVATION,AZIMUTH");
        [elevation, azimuth].map(|a| a.parse().expect("degrees"))
    });
    let mut camera = options
        .value("--view")
        .map_or_else(|| Camera::parse("0,1.7,0,0,-6,55"), Camera::parse);
    let (images, downloaded) = images(options);
    let (pack, reliefs) = cook(&images, options.value("--cache").map(PathBuf::from));
    drop(downloaded);

    let gpu = device();
    camera.position.y += land_height(gpu, camera.position.x, camera.position.z);
    let mut window = (!options.headless).then(|| Window::new("orr terrain", extent[0], extent[1]));
    let desc = RendererDesc {
        kernels: &linked::KERNELS,
        ..RendererDesc::default()
    };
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
    if reconstruction != Reconstruction::Off {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(pack), FIRST_FRAME);
    let mut sky =
        AtmosphereState::new(gpu, &Atmosphere::earth(DVec3::ZERO, Vec3::Y), 0).expect("atmosphere");

    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let layers: Vec<Layer> = (KINDS.iter().zip(&reliefs).enumerate())
        .map(|(i, (kind, relief))| {
            let id = AssetId::from_name(&format!("layers/material/{i}"));
            let material = renderer.material(mount, id).expect("a layer's material");
            let [turn, side_turn] = kind.turns;
            Layer {
                relief: Some(*relief),
                turn,
                side_turn,
                beds: kind.bedrock.then(Beds::default),
                stones: kind.stones.map(|[size, share]| Stones {
                    of: ROCK,
                    size,
                    share,
                }),
                ..Layer::new(material, kind.size)
            }
        })
        .collect();
    let compiled = Kernels {
        patches: &ground_kernels::patches::MODULE,
        measure: &ground_kernels::measure::MODULE,
    };
    let pipelines = Pipelines::new(&mut renderer, compiled).expect("ground pipelines");
    let mut ground = Ground::new(
        &renderer,
        &GroundDesc {
            scene,
            producer: GROUND,
            pipelines,
            surface: linked::surface::GROUND,
            displacement: linked::displacement::GROUND,
            settings: GroundSettings::default(),
            frames_in_flight: desc.frames_in_flight,
        },
        &layers,
    )
    .expect("ground");
    let grass_pipelines = (!options.has("--no-grass")).then(|| {
        let kernels = grass::Kernels {
            items: &grass_kernels::blade_items::MODULE,
            draw: &grass_kernels::blade_draw::MODULE,
            casters: &grass_kernels::blade_casters::MODULE,
        };
        grass::Pipelines::new(&mut renderer, &kernels).expect("grass pipelines")
    });
    let blocks = u64::from(desc.frames_in_flight) + 1;
    // Two for each frame, the ground's and the grass's, in turn: each has an origin of its own.
    let mut lands: Allocation<Mountains> = gpu
        .gpu_malloc(MemoryKind::Upload, 2 * blocks, "land")
        .expect("land");

    frame += 1;
    let listed = [scene];
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let mut w = f.scene(scene).expect("scene writer");
    let light = Light::Directional(solar_disc(direction(sun)));
    sky.set_lights(&[w.add_light(&light).expect("sun")]);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.end().expect("end frame");
    let mut grass = grass_pipelines.map(|pipelines| {
        let desc = GrassDesc {
            scene,
            producer: GRASS,
            surface: linked::surface::GRASS,
            traced_surface: (!reference).then_some(linked::surface::TRACED_GRASS),
            drawn: linked::drawn::GRASS,
            pipelines,
            settings: GrassSettings {
                cover_height_max: 1.25,
                ..GrassSettings::default()
            },
            frames_in_flight: desc.frames_in_flight,
            profile_capacity: 0,
        };
        let mut field = Grass::new(gpu, &desc).expect("grass");
        field.set_palettes(&PALETTES).expect("a palette table");
        field.look.soil = SOIL;
        field
    });

    let headless_target = options.headless.then(|| {
        let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
        gpu.create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, extent[0], extent[1], usage),
            TextureMemory::Dedicated,
            "terrain target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        ACCUMULATE_AFTER,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let lighting = if reference {
        ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings::default()),
            ..ViewLighting::default()
        }
    } else {
        ViewLighting::default()
    };
    let output = ViewOutput {
        exposure: ev100.map_or_default(|ev100| Exposure::Manual { ev100 }),
        reconstruction,
        ..ViewOutput::default()
    };
    // Reconstruction averages by itself.
    let averages = options.headless && reconstruction == Reconstruction::Off;
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut last: Option<(u64, TimelinePoint)> = None;
    let mut timed = Vec::new();
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        if let Some(w) = window.as_mut() {
            camera.fly(w, SPEED, time.delta);
            if w.take_keys().contains(&KeyCode::KeyP) {
                let mut over = camera;
                over.position.y -= land_height(gpu, over.position.x, over.position.z);
                note_view("terrain", &over);
            }
        }

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let eye = camera.position;
        let projection = Projection {
            fov_y: camera.fov_y,
            near: 0.05,
        };
        let block = id % blocks;
        let mut land = |of: u64, origin: DVec3, ground: u64| {
            let at = 2 * block + of;
            let origin = origin.as_ivec3();
            lands.as_mut_slice().expect("mapped")[at as usize] = Mountains {
                origin_x: origin.x,
                origin_y: origin.y,
                origin_z: origin.z,
                _pad: 0,
                ground,
            };
            lands.gpu().offset(at).address()
        };
        let field = grass.as_mut().map(|grass| {
            let to_view = camera.rotation().inverse();
            let input = grass::FrameInput {
                frame: id,
                eye,
                forward: camera.rotation() * Vec3::NEG_Z,
                clip_from_eye: projection.clip_from_view(UVec2::from(extent))
                    * Mat4::from_quat(to_view),
                time: t,
                wind: Wind::default(),
                sun: Sun {
                    direction: direction(sun),
                    over_sky: SUN_OVER_SKY,
                },
                site: land(1, grass.origin(eye), ground.address(id).0),
            };
            let scene = &mut f.scene(scene).expect("scene writer");
            grass
                .write(&mut f.materials(), scene, &input)
                .expect("write the grass")
        });
        let input = FrameInput {
            frame: id,
            eye,
            land: land(0, ground.origin(eye), 0),
            grass: field,
        };
        ground
            .write(
                &mut f.materials(),
                &mut f.scene(scene).expect("scene writer"),
                &input,
            )
            .expect("write the ground");
        if i == 0 {
            sky.skip_fades();
        }
        let view = LitView {
            scene,
            history,
            position: eye,
            rotation: camera.rotation(),
            projection,
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            sky.record(c, &[]).expect("sky passes");
            ground.record(c).expect("ground kernel");
            if let Some(grass) = &mut grass {
                grass.record(c).expect("grass kernels");
            }
        })
        .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let grass = grass.as_ref();
        let pipeline = grass.map(|g| f.mesh_pipeline(g.pipeline()));
        let mut draw = |pass: &mut OpaquePass<'_, '_>| {
            if let (Some(grass), Some(pipeline)) = (grass, pipeline) {
                grass.draw(pass, pipeline).expect("grass draw");
            }
        };
        let mut hooks = ViewHooks {
            opaque: (grass.is_some() && !reference)
                .then_some(&mut draw as &mut dyn FnMut(&mut OpaquePass<'_, '_>)),
            scene_referred: averages
                .then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        last = Some((id, f.end().expect("end frame")));
        if options.has("--timings") {
            timed.push(renderer.stats().clone());
        }
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(10))
            .expect("wait");
    }
    let stats = renderer.stats();
    log::info!("{:?}", stats.producers);
    log::info!("{:?}", stats.tessellation);
    if options.has("--timings") {
        // The first frames fill caches and bring the GPU up to speed.
        let settled = &timed[timed.len() / 2..];
        // Passes on different queues overlap, so what a frame takes is from one's end to the next's.
        let mut ends: Vec<(u64, Instant)> = settled
            .iter()
            .filter_map(|f| {
                let last = f
                    .gpu
                    .iter()
                    .filter_map(|p| p.cpu)
                    .map(|(_, end)| end)
                    .max()?;
                Some((f.frame, last))
            })
            .collect();
        ends.dedup_by_key(|(frame, _)| *frame);
        let apart: Vec<f64> = ends
            .windows(2)
            .map(|w| (w[1].1 - w[0].1).as_secs_f64() * 1e3 / (w[1].0 - w[0].0) as f64)
            .collect();
        println!("{:32} {:.3} ms", "frame to frame", percentile(&apart, 0.5));
        for (name, ms) in pass_times(settled.iter()) {
            println!("{name:32} {:.3} ms", percentile(&ms, 0.5));
        }
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    drop(average);
    drop(headless_target);
    drop(display);
    drop(sky);
    drop(ground);
    drop(grass);
    drop(lands);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
