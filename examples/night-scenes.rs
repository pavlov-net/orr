//! Four places at night that are hard to pick lights for: a market with some 260 lamps, a dim room
//! whose door opens onto a bright hall, a workshop with large lights and small spots over metal, and
//! a torch carried through a dark hall. Something moves in each, and in all but the dim room some
//! lights move or flicker too.
//!
//! `night-scenes [--place market|door|workshop|torch] [--bare] [--extent WxH] [--frames N]
//! [--headless] [--out file.png]`. The models and textures are Poly Haven's, under CC0. The first run
//! of a place downloads its own, up to 60 MB, and `--bare` leaves them out. Headless runs render 480 x 270 for 90 frames unless told otherwise and write
//! the last frame as a PNG.
//!
//! In a windowed run WASD moves, Q and E sink and rise, shift moves faster and dragging with the
//! right mouse button looks around.

use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::{Affine3, DVec3, Vec3};
use orr::output::{DisplayRequest, ScreenshotRequest, ViewOutput};
use orr::pack::AssetId;
use orr::scene::{
    DirectionalLight, DiscProfile, FrameTime, GroupKind, GroupWriter, InstanceFlags, InstancesDesc,
    Lens, Light, LightId, PackSource, Projection, RendererDesc, SceneDesc, SceneWriter,
    TextureFilter, TransformGroupDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::presets::LUNAR_ANGULAR_RADIUS;
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at,
    rec2020,
};

#[path = "night-scenes/people.rs"]
mod people;
#[path = "night-scenes/places.rs"]
mod places;
#[path = "night-scenes/props.rs"]
mod props;

use people::{Cast, Crowd};
use places::Place;
use props::Shape;

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 90;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
/// m/s the keys move at.
const WALK_SPEED: f32 = 2.0;
/// Without it a copy is in no reflection, casts no shadow and lights nothing.
const SEEN: InstanceFlags = InstanceFlags::RASTER;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("night-scenes");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let Place {
        mesh,
        textures,
        glow,
        mut props,
        lights,
        mut movers,
        people,
        moving,
        mut eye,
    } = match options.value("--place").unwrap_or("market") {
        "market" => places::market(),
        "door" => places::door(),
        "workshop" => places::workshop(),
        "torch" => places::torch(),
        name => panic!("--place {name}: expected market, door, workshop or torch"),
    };
    let mut window = (!options.headless).then(|| Window::new("orr night-scenes", 1920, 1080));
    let desc = RendererDesc::default();
    let mut display = window
        .as_ref()
        .map(|w| w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight));
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    if !options.headless {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let bare = options.has("--bare");
    if bare {
        props.clear();
        movers.retain(|m| !matches!(m.shape, Shape::Prop(_)));
    }
    // What stands still has one copy or more of each shape, and what moves has one.
    let (moving_shapes, paths): (Vec<_>, Vec<_>) =
        movers.into_iter().map(|m| (m.shape, m.at)).unzip();
    let mut shapes = vec![Shape::Built(mesh), Shape::Glow(glow)];
    let mut stand = vec![vec![Affine3::IDENTITY]; 2];
    for (model, copies) in props {
        shapes.push(Shape::Prop(model));
        stand.push(copies);
    }
    shapes.extend(moving_shapes);
    let models: Vec<_> = (shapes.iter().enumerate())
        .map(|(index, shape)| {
            let flags = match shape {
                Shape::Glow(_) => SEEN,
                _ => SEEN | InstanceFlags::RAY,
            };
            (AssetId::from_name(&shape.name(index)), flags)
        })
        .collect();
    let textures = (!bare).then_some(&textures);
    let pack = props::cook(shapes, textures, people::assets(&people));
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(pack), FIRST_FRAME);
    let cast = Cast::load(&mut renderer, mount, &people);
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);

    let models: Vec<_> = (models.into_iter())
        .map(|(id, flags)| (renderer.model(mount, id).expect("a model"), flags))
        .collect();
    frame += 1;
    let listed = [scene];
    let mut f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let mut w = f.scene(scene).expect("scene writer");
    let mut group = |count| {
        w.create_transform_group(&TransformGroupDesc {
            count,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("transform group")
    };
    let counts: Vec<u32> = stand.iter().map(|copies| copies.len() as u32).collect();
    let still = group(counts.iter().sum());
    let moved = paths.len() as u32;
    let moves = (moved > 0).then(|| group(moved));
    let out = w.transforms(still, 0, counts.iter().sum());
    let out = out.expect("transforms").iter_mut();
    for (to, at) in out.zip(stand.into_iter().flatten()) {
        *to = at.into();
    }
    let starts = counts.iter().scan(0, |next, &copies| {
        *next += copies;
        Some((still, *next - copies, copies))
    });
    let moving_copies = (0..moved).filter_map(|k| Some((moves?, k, 1)));
    for ((model, flags), (transforms, first, copies)) in
        models.into_iter().zip(starts.chain(moving_copies))
    {
        w.add_instances(&InstancesDesc {
            model,
            copies,
            transforms,
            first,
            pose: None,
            material_set: None,
            flags,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
    }
    let mut crowd = Crowd::new(gpu, &mut w, scene, cast, people);
    let animate = |w: &mut SceneWriter<'_>, t: f32| {
        if let Some(moves) = moves {
            let out = w.transforms(moves, 0, moved).expect("transforms");
            for (to, at) in out.iter_mut().zip(&paths) {
                *to = at(t).into();
            }
        }
    };
    animate(&mut w, 0.0);
    crowd.write(&mut w, 0.0);
    // The moon, which reaches only the market.
    w.add_light(&Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(0.3, 0.6, 0.5).normalize(),
        illuminance: rec2020([0.2, 0.22, 0.28]),
        angular_radius: LUNAR_ANGULAR_RADIUS,
        disc: DiscProfile::Uniform,
    }))
    .expect("the moon");
    for light in &lights {
        w.add_light(light).expect("a light");
    }
    let moving_ids: Vec<LightId> = (moving.iter())
        .map(|light| w.add_light(&light(0.0)).expect("a light"))
        .collect();
    drop(w);
    f.update_scenes(&mut |c| crowd.record(c))
        .expect("update scenes");
    f.end().expect("end frame");
    log::info!("{} lights", lights.len() + moving.len());

    let headless_target = options.headless.then(|| {
        let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
        let [w, h] = options.extent(HEADLESS_EXTENT);
        gpu.create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, w, h, usage),
            TextureMemory::Dedicated,
            "night-scenes target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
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
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i + 1).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        if let Some(w) = window.as_mut() {
            eye.fly(w, WALK_SPEED, time.delta);
        }

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        animate(&mut w, t as f32);
        crowd.write(&mut w, t as f32);
        for (&id, light) in moving_ids.iter().zip(&moving) {
            w.set_light(id, &light(t as f32)).expect("a light");
        }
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
            projection: Projection {
                fov_y: eye.fov_y,
                near: 0.05,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let (lighting, output) = (ViewLighting::default(), ViewOutput::default());
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| crowd.record(c))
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
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    drop(headless_target);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}
