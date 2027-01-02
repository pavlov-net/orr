//! Water pours from a spout into a tumbler, which then swirls it around on the table. Every frame
//! simulates the water on the GPU (`orr_liquid`) and emits its surface through a producer.
//! The glass's material has a higher priority than the water's, so the water fills the glass without
//! a gap and ends at it.
//!
//! `pour [--cell MM] [--photons N] [--extent WxH] [--frames N] [--headless] [--out file.png]`:
//! `--cell` is the width of the simulation's cells, 1.5 mm without it. Headless runs render
//! 480 x 270 for 60 frames unless told otherwise and write the last frame as a PNG. `--record FILE`
//! writes a film (`orr_examples::film` describes its flags), `--extent WxH` in size.
//!
//! In a windowed run R starts over, WASD moves, Q and E sink and rise and dragging with the right
//! mouse button looks around.

use std::f32::consts::{FRAC_PI_2, PI};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec3, Vec2, Vec3};
use orr::output::{DisplayRequest, Screenshot, ScreenshotRequest, ViewOutput};
use orr::pack::material::{Material, slot};
use orr::pack::{AssetId, Target};
use orr::scene::{
    BoundTexture, DirectionalLight, DiscProfile, FrameTime, GroupKind, GroupWriter, InstanceFlags,
    InstancesDesc, Lens, Light, MaterialGpu, PackSource, ProducerId, Projection, RendererDesc,
    SceneDesc, TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{
    ArchiveSpec, AssetSpec, Manifest, MeshInput, MeshSettings, Source, TextureSettings, Usage,
};
use orr_examples::environment::write_environment;
use orr_examples::fetch::TempDir;
use orr_examples::fly::Camera;
use orr_examples::mesh::MeshBuilder;
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Options, StartingReconstruction, Workers, assert_clean, device, fixed_time, mount_at, rec2020,
    spawn_cook,
};
use orr_liquid::{Cavity, Fluid, Forces, Liquid, LiquidDesc, Stream};

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 60;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
const SKY: &str = "studio";
/// The cooked models. The first two stand still.
const MODELS: [&str; 3] = ["table", "spout", "glass"];
const WATER: ProducerId = ProducerId(0);
const BUBBLES: ProducerId = ProducerId(1);

/// The inside of the tumbler, m.
const CAVITY: Cavity = Cavity {
    radius: 0.035,
    floor_radius: 0.006,
    rim: 0.1,
    wall: WALL,
};
/// The tumbler's wall and base, m.
const WALL: f32 = 0.003;
const BASE: f32 = 0.009;
/// Where the spout is, and its mouth over the tumbler's floor.
const SPOUT: Vec3 = Vec3::new(-0.015, 0.128, 0.0);
/// m over the tumbler's floor that the water is simulated to, and the most of it in m³.
const HEIGHT: f32 = 0.16;
const VOLUME: f32 = 0.25e-3;
/// The most bubbles in the water.
const FIZZ: u32 = 8000;
/// The stream's radius in m, and its speed in m/s.
const STREAM: f32 = 0.0052;
const SPEED: f32 = 0.95;
/// Seconds at which the water stops and the glass starts and stops to move.
const POURED: f64 = 3.0;
const SWIRL: [f64; 2] = [4.0, 8.0];
/// The circle the glass moves in, m, and its turns per second.
const CIRCLE: f64 = 0.01;
const TURNS: f64 = 2.2;
const GRAVITY: Vec3 = Vec3::new(0.0, -9.81, 0.0);

fn main() {
    orr_examples::run(example);
}

fn example() {
    let options = Options::from_args_or_record();
    if let Some(c) = run(&options) {
        options.save("pour", |path| c.save(path));
    }
    assert_clean();
}

fn smoothstep(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    x * x * (3.0 - 2.0 * x)
}

/// Where the glass stands `t` s after the start.
fn glass_at(t: f64) -> DVec3 {
    let share = smoothstep(t - SWIRL[0]) * smoothstep((SWIRL[1] + 0.6 - t) / 0.6);
    let (sin, cos) = (std::f64::consts::TAU * TURNS * (t - SWIRL[0])).sin_cos();
    DVec3::new(cos, 0.0, sin) * CIRCLE * share
}

/// The glass's acceleration, m/s².
fn glass_acceleration(t: f64) -> DVec3 {
    let e = 1e-3;
    (glass_at(t + e) - 2.0 * glass_at(t) + glass_at(t - e)) / (e * e)
}

/// What falls through the spout `t` s after the start.
fn stream(t: f64) -> Option<Stream> {
    let share = (t / 0.25).min((POURED - t) / 0.35).clamp(0.0, 1.0) as f32;
    (share > 0.0).then(|| Stream {
        from: Vec3::new(SPOUT.x, HEIGHT, SPOUT.z),
        radius: STREAM * (0.35 + 0.65 * share),
        velocity: Vec3::new(0.0, -SPEED, 0.0),
    })
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Screenshot> {
    let pack = spawn_cook(cook);
    let gpu = device();
    let starting = (!options.headless).then(StartingReconstruction::new);
    let mut window = (!options.headless)
        .then(|| Window::for_run(options, "orr pour", options.extent([1920, 1080])));
    let desc = RendererDesc::default();
    let mut display = window
        .as_ref()
        .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let _workers = Workers::machine(renderer.loading());
    let history = renderer.create_view_history().expect("view history");
    let source = PackSource::Memory(pack.join().expect("cook"));
    let (mount, mut frame) = mount_at(&mut renderer, source, FIRST_FRAME);
    if let Some(r) = starting {
        r.enable(&mut renderer);
    }
    let scene = renderer
        .create_scene(&SceneDesc::default(), &lighting_settings(options))
        .expect("scene");
    options.wait_for_paths(&mut renderer);

    let cell = 1e-3
        * options.value("--cell").map_or(1.5, |mm| {
            mm.parse::<f32>().expect("--cell takes a width in mm")
        });
    let new_liquid = |renderer: &mut Renderer| {
        let desc = LiquidDesc {
            fluid: Fluid::WATER,
            cavity: CAVITY,
            height: HEIGHT,
            volume: VOLUME,
            cell,
            bubbles: FIZZ,
        };
        Liquid::new(renderer, &desc).expect("the water")
    };
    let mut liquid = new_liquid(&mut renderer);
    let models = MODELS.map(|name| {
        renderer
            .model(mount, AssetId::from_name(name))
            .unwrap_or_else(|e| panic!("model {name}: {e}"))
    });
    let sky = renderer
        .dome(mount, AssetId::from_name(SKY))
        .expect("the studio's light");

    frame += 1;
    let listed = [scene];
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let water = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.333,
        transmission_weight: 1.0,
        ..Material::default()
    };
    let water = f
        .materials()
        .create(&MaterialGpu::new(
            &water,
            &[BoundTexture::NONE; slot::COUNT],
        ))
        .expect("water");
    // Gas, which holds where the water around it would.
    let gas = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.0,
        transmission_weight: 1.0,
        priority: 1,
        ..Material::default()
    };
    let gas = f
        .materials()
        .create(&MaterialGpu::new(&gas, &[BoundTexture::NONE; slot::COUNT]))
        .expect("gas");
    let mut w = f.scene(scene).expect("scene writer");
    // What stands still, then the glass with its water.
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 2,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group");
    w.transforms(group, 0, 2)
        .expect("transforms")
        .fill(Affine3::IDENTITY.into());
    for (model, first) in models.into_iter().zip([0, 0, 1]) {
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    w.set_producer(WATER, Some(&liquid.desc(&[water], (group, 1))))
        .expect("water");
    w.set_producer(BUBBLES, Some(&liquid.bubble_desc(&[gas], (group, 1))))
        .expect("bubbles");
    w.add_light(&Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(-0.55, 0.62, -0.56).normalize(),
        illuminance: rec2020([5000.0, 4700.0, 4300.0]),
        angular_radius: 0.01,
        disc: DiscProfile::LimbDarkened,
    }))
    .expect("lamp");
    w.add_dome(&sky);
    drop(w);
    f.end().expect("end frame");

    let headless_extent = options.extent(HEADLESS_EXTENT);
    let headless_target = options.headless.then(|| {
        let [w, h] = headless_extent;
        let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
        gpu.create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, w, h, usage),
            TextureMemory::Dedicated,
            "pour target",
        )
        .expect("headless target")
    });
    let mut eye = Camera::looking(
        "table",
        Vec3::new(0.0, 0.135, 0.47),
        Vec3::new(0.0, 0.054, 0.0),
        21.0,
    );
    let capture = options.headless || options.out.is_some();
    let frames = options
        .frames
        .filter(|_| options.record.is_none())
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    // When the water starts, and how far it is simulated, in s.
    let mut start = options.record.is_none().then_some(0.0);
    let mut simulated = 0.0f64;
    let mut last: Option<(u64, TimelinePoint)> = None;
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
        let t = options.clock(i + 1, started);
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        if let Some(w) = window.as_mut() {
            eye.fly(w, 0.3, time.delta);
            if w.starts_film() || w.take_keys().contains(&KeyCode::KeyR) {
                start = Some(t - f64::from(time.delta));
                simulated = 0.0;
                liquid.empty();
            }
        }
        let now = start.map_or(0.0, |start| t - start);

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        w.transforms(group, 1, 1).expect("the glass")[0] =
            Affine3::from_translation(glass_at(now).as_vec3()).into();
        drop(w);
        let id = f.id();
        let target = match (&headless_target, f.display()) {
            (Some(t), _) => ViewTarget::Texture(t),
            (None, Some(_)) => ViewTarget::Display,
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let view = LitView {
            scene,
            history,
            position: eye.position,
            rotation: eye.rotation(),
            projection: Projection::Centered {
                fov_y: eye.fov_y,
                near: 0.01,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let lighting = ViewLighting::default();
        let output = ViewOutput::default();
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| {
            // Shown live, the water falls behind where frames take longer than this.
            if options.record.is_none() {
                simulated = simulated.max(now - 1.0 / 30.0);
            }
            let mut forces = |t: f32| {
                let t = simulated + f64::from(t);
                Forces {
                    gravity: GRAVITY - glass_acceleration(t).as_vec3(),
                    stream: stream(t),
                }
            };
            liquid
                .advance(c, (now - simulated) as f32, &mut forces)
                .and_then(|()| liquid.emit(c, WATER))
                .and_then(|()| liquid.emit_bubbles(c, BUBBLES))
                .expect("simulate the water");
            simulated = now;
        })
        .expect("update scenes");
        f.render_view(&view, &lighting, &output, &mut ViewHooks::default())
            .expect("render view");
        last = Some((id, f.end().expect("end frame")));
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
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop());
    drop(liquid);
    drop(headless_target);
    drop(display);
    drop(renderer);
    drop(window);
    captured
}

/// The scene's lighting settings, with caustics fine enough for a glass on a table. `--photons N`
/// sets their photons each frame.
fn lighting_settings(options: &Options) -> SceneLightingSettings {
    let mut settings = SceneLightingSettings::default();
    settings.caustics.photons = options
        .value("--photons")
        .map_or(1 << 18, |n| n.parse().expect("--photons takes a count"));
    settings.caustics.base_cell_log2 = -10;
    settings.caustics.lod_scale = 0.4;
    settings
}

/// An arc of `radius` about `center` from angle `from` to `to`, whose normals point away from
/// `center`, or toward it where `radius` is below 0.
fn arc(profile: &mut Vec<(Vec2, Vec2)>, center: Vec2, radius: f32, from: f32, to: f32) {
    const STEPS: u32 = 12;
    for i in 0..=STEPS {
        let normal = Vec2::from_angle(from + (to - from) * i as f32 / STEPS as f32);
        profile.push((center + normal * radius, normal));
    }
}

/// The tumbler, from the middle of its base over its wall to the middle of its floor.
fn tumbler() -> MeshInput {
    let c = CAVITY;
    let outer = c.radius + WALL;
    let round = 0.002;
    let mut profile = vec![(Vec2::new(0.0, -BASE), Vec2::NEG_Y)];
    let corner = Vec2::new(outer - round, round - BASE);
    arc(&mut profile, corner, round, -FRAC_PI_2, 0.0);
    let rim = Vec2::new(c.radius + 0.5 * WALL, c.rim - 0.5 * WALL);
    arc(&mut profile, rim, 0.5 * WALL, 0.0, PI);
    let floor = Vec2::new(c.radius - c.floor_radius, c.floor_radius);
    arc(&mut profile, floor, -c.floor_radius, PI, FRAC_PI_2);
    profile.push((Vec2::ZERO, Vec2::Y));
    let mut mesh = MeshBuilder::default();
    mesh.lathe(0, Vec3::ZERO, &profile, 192);
    mesh.finish()
}

/// The spout: a tube open at its mouth, down to which the water comes.
fn spout() -> MeshInput {
    let (inner, outer, top) = (STREAM + 0.0006, STREAM + 0.002, 0.4);
    let lip = 0.5 * (outer - inner);
    let mut profile = vec![(Vec2::new(inner, top), Vec2::NEG_X)];
    arc(&mut profile, Vec2::new(inner + lip, lip), lip, -PI, 0.0);
    profile.push((Vec2::new(outer, top), Vec2::X));
    let mut mesh = MeshBuilder::default();
    mesh.lathe(0, SPOUT, &profile, 96);
    mesh.finish()
}

/// The table, the spout and the tumbler, cooked with the studio's light into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let table = Material {
        base_color: rec2020([0.33, 0.31, 0.3]).to_array(),
        specular_roughness: 0.45,
        ..Material::default()
    };
    let steel = Material {
        base_color: rec2020([0.62, 0.6, 0.58]).to_array(),
        metalness: 1.0,
        specular_roughness: 0.22,
        ..Material::default()
    };
    let glass = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        // The water ends at the glass, which it reaches a little into.
        priority: 2,
        ..Material::default()
    };
    let mut top = MeshBuilder::default();
    let (half, y) = (1.5, -BASE - 1e-4);
    let corners = [[-half, half], [half, half], [half, -half], [-half, -half]];
    top.quad(0, corners.map(|[x, z]| Vec3::new(x, y, z)), 8);

    let mesh = |name: &str, mesh: MeshInput, material: Material| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh,
            materials: vec![material],
            settings: MeshSettings {
                // What glass shows through it bends with every vertex that isn't in its place.
                position_step_log2: -18,
                ..MeshSettings::default()
            },
        },
    };
    let dir = TempDir::new("orr-pour");
    let sky = dir.0.join("studio.hdr");
    write_environment(&sky, studio_radiance);
    let usage = Usage::Environment {
        light_threshold: None,
        max_lights: 0,
    };
    let settings = TextureSettings {
        usage,
        ..TextureSettings::default()
    };
    let sky = AssetSpec {
        name: SKY.into(),
        source: Source::Texture {
            path: sky,
            settings,
        },
    };
    let [table_name, spout_name, glass_name] = MODELS;
    let assets = vec![
        sky,
        mesh(table_name, top.finish(), table),
        mesh(spout_name, spout(), steel),
        mesh(glass_name, tumbler(), glass),
    ];
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}

/// The radiance of a studio with two softboxes in nits, linear Rec.709, along unit direction `d`.
fn studio_radiance(d: Vec3) -> Vec3 {
    // How far `d` is inside a softbox around `to`, whose half sides are `half`, 0 to 1.
    let softbox = |to: Vec3, half: Vec2| {
        let to = to.normalize();
        let right = Vec3::Y.cross(to).normalize();
        let along = d.dot(to);
        let p = Vec2::new(d.dot(right), d.dot(to.cross(right))) / along.max(1e-3);
        let inside = (half - p.abs()).min_element();
        f32::from(along > 0.0) * (inside / 0.03).clamp(0.0, 1.0)
    };
    let walls = Vec3::new(0.36, 0.42, 0.5) * 300.0;
    let low = Vec3::new(0.9, 0.95, 1.0) * 420.0;
    let back = low.lerp(walls, (d.y.max(0.0) * 1.6).min(1.0).sqrt());
    back + Vec3::new(1.0, 0.97, 0.92)
        * 7000.0
        * softbox(Vec3::new(-1.0, 0.5, 0.35), Vec2::new(0.35, 0.6))
        + Vec3::new(0.85, 0.93, 1.0)
            * 4000.0
            * softbox(Vec3::new(1.0, 0.35, -0.1), Vec2::new(0.16, 0.7))
}
