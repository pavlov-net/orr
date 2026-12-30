//! Renders a scene while it plays, into a film, an image or a window.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage};
use orr::lighting::{SceneLightingSettings, ViewLighting};
use orr::math::camera::rh::view as looking;
use orr::math::{DVec3, Vec3};
use orr::output::{
    DisplayRequest, Exposure, Reconstruction, Recording, RecordingDesc, ScreenshotRequest,
    ViewOutput,
};
use orr::pack::instance::InstancePageInfo;
use orr::pack::layout::CameraFrame;
use orr::pack::{Aabb, Class};
use orr::scene::{FrameTime, Lens, Light, Projection, RendererDesc, SceneDesc, TextureFilter};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::{Aerosol, Atmosphere, AtmosphereState, MAX_SKY_LIGHTS};
use orr_examples::fly::Camera;
use orr_examples::linked::KERNELS;
use orr_examples::path::CameraPath;
use orr_examples::scene::{FOV_Y, sun};
use orr_examples::window::{KeyCode, Window};
use orr_examples::{
    Workers, device, enable_reconstruction, entries, fixed_time, mount_at, read_blob,
};

use crate::play::{Cast, Clock};
use crate::scene::Scene;
use crate::{Look, Render, Result, View};

const WIDTH: u32 = 1920;
const ASPECT: f32 = 16.0 / 9.0;
/// Seconds of film of a scene that no animation says the length of.
const SECONDS: f64 = 10.0;
/// The direction from a scene without a camera to the one that frames it.
const FRAMING_VIEW: Vec3 = Vec3::new(0.5, 0.35, 1.0);
/// m/s the keys move at.
const WALK_SPEED: f32 = 2.0;
/// The frame id the scene is created after, so that renders repeat.
const FIRST_FRAME: u64 = 8;

/// Where the frames go.
enum Output {
    Film(Recording),
    Image {
        path: PathBuf,
        seconds: f64,
        frames: u64,
    },
    Window(Box<Window>),
}

/// Renders a film or an image.
pub(crate) fn render(args: &Render) -> Result<()> {
    let extension = args
        .out
        .extension()
        .unwrap_or_default()
        .to_ascii_lowercase();
    let name = args.out.file_name().unwrap_or_default().to_string_lossy();
    let still = (extension == "png" || extension == "exr") && !name.contains('#');
    if name.contains('#') && extension != "png" {
        return Err("numbered images are .png files".into());
    }
    // Before the cook, which can take long.
    let film = |frames| {
        Recording::new(RecordingDesc {
            path: unnumbered(&args.out),
            rate: args.fps,
            frames,
            settle: args.settle.into(),
            hdr: false,
            times_file: false,
            ffmpeg: args.ffmpeg.clone(),
        })
    };
    if !still {
        film(1)?;
    }
    let scene = Scene::open(&args.source)?;
    let output = if still {
        Output::Image {
            path: args.out.clone(),
            seconds: args.time,
            frames: u64::from(args.settle) + 1,
        }
    } else {
        let length = scene.seconds()?;
        let seconds = args
            .duration
            .unwrap_or(if length > 0.0 { length } else { SECONDS });
        let frames = (seconds * f64::from(args.fps)).round().max(1.0) as u64;
        Output::Film(film(frames)?)
    };
    run(&scene, &args.look, args.orbit, output)?;
    log::info!("wrote {}", args.out.display());
    Ok(())
}

/// Plays a scene in a window.
pub(crate) fn view(args: &View) -> Result<()> {
    let scene = Scene::open(&args.source)?;
    let [w, h] = args
        .look
        .size
        .unwrap_or([WIDTH, (WIDTH as f32 / ASPECT) as u32]);
    let window = Window::new("orr", w, h).lock_on_click();
    run(&scene, &args.look, false, Output::Window(Box::new(window)))
}

/// `shot.####.png` as the recording numbers it, which adds the number to `shot.png`.
fn unnumbered(path: &Path) -> PathBuf {
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    let Some((before, after)) = name.split_once('#') else {
        return path.to_owned();
    };
    let before = before.trim_end_matches(['.', '-', '_']);
    path.with_file_name(format!("{before}{}", after.trim_start_matches('#')))
}

fn run(scene: &Scene, look: &Look, orbit: bool, mut output: Output) -> Result<()> {
    let clock = Clock {
        length: scene.seconds()?,
        looping: look.looping || matches!(output, Output::Window(_)),
    };
    let (mut eye, near, aspect, center) = camera(scene, look, orbit)?;
    let path = orbit.then(|| CameraPath::orbit(center, eye.position, eye.fov_y));
    let height = (WIDTH as f32 / aspect.unwrap_or(ASPECT)).round() as u32;
    // A video's sides are even.
    let height = height.next_multiple_of(2);
    let size = look.size.unwrap_or([WIDTH, height]);

    let gpu = device();
    let mut desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    if let Some(page) = entries(&scene.archive, Class::InstancePage).next() {
        let page = InstancePageInfo::parse(&read_blob(&scene.archive, page, 0))?;
        desc.cell_log2 = page.header.cell_log2;
    }
    let mut renderer = Renderer::new(gpu, desc)?;
    let denoised = enable_reconstruction(&mut renderer);
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, scene.source.clone(), FIRST_FRAME);
    let cast = Cast::new(&renderer, mount, scene, !look.no_physics)?;

    let mut display = match &mut output {
        Output::Film(film) => Some(film.open_display(gpu, size, desc.frames_in_flight)?),
        Output::Window(w) => {
            Some(w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight))
        }
        Output::Image { .. } => None,
    };
    let target = match output {
        Output::Image { .. } => {
            let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
            let desc = TextureDesc::d2(Format::Rgba8Unorm, size[0], size[1], usage);
            Some(gpu.create_texture(&desc, TextureMemory::Dedicated, "orr image")?)
        }
        _ => None,
    };
    let stage = renderer.create_scene(&SceneDesc::default(), &SceneLightingSettings::default())?;
    let history = renderer.create_view_history()?;
    if !matches!(output, Output::Window(_)) {
        log::info!("compiling the path tracing kernels, which takes minutes the first time");
        renderer.wait_paths()?;
    }
    let atmosphere = Atmosphere {
        aerosol: Aerosol::clean_continental(),
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    };
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0)?;
    sky.skip_fades();

    frame += 1;
    let listed = [stage];
    let f = renderer.begin_frame(FrameDesc {
        time: fixed_time(frame),
        scenes: &listed,
        display: None,
    })?;
    let mut w = f.scene(stage)?;
    let mut player = cast.place(&mut w)?;
    if player.dark {
        log::info!("the scene has no lights, so the sky has a sun");
        player.suns.push(w.add_light(&Light::Directional(sun()))?);
    }
    player.suns.truncate(MAX_SKY_LIGHTS);
    sky.set_lights(&player.suns);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.end()?;

    let opening = fixed_time(frame + 1).absolute;
    let lighting = ViewLighting::default();
    let view_output = ViewOutput {
        exposure: look
            .ev100
            .map_or_else(Exposure::default, |ev100| Exposure::Manual { ev100 }),
        reconstruction: match denoised {
            true => Reconstruction::default(),
            false => Reconstruction::Off,
        },
        ..ViewOutput::default()
    };
    // Of a window: when the last frame began, and s that the scene has played.
    let (mut before, mut played, mut paused) = (Instant::now(), 0.0, false);
    let mut last = None;
    for i in 0.. {
        // Seconds after the start of the scene, and since the last frame.
        let (seconds, delta) = match &mut output {
            Output::Film(film) => {
                film.update(renderer.completed_stats())?;
                if film.done() {
                    break;
                }
                (film.film_seconds(i), film.time(i).delta)
            }
            Output::Image {
                seconds, frames, ..
            } => {
                if i == *frames {
                    break;
                }
                (*seconds, 1.0 / 60.0)
            }
            Output::Window(w) => {
                if !w.pump_showing_paths(&renderer) {
                    break;
                }
                let delta = before.elapsed().as_secs_f32();
                before = Instant::now();
                paused ^= w.take_keys().contains(&KeyCode::Space);
                eye.fly(w, WALK_SPEED, delta);
                played += if paused { 0.0 } else { f64::from(delta) };
                (played, delta)
            }
        };
        if let Some(path) = &path {
            eye = path.at(seconds);
        }
        let time = FrameTime {
            absolute: opening + i as f64 * f64::from(delta),
            delta,
        };
        let mut f = renderer.begin_frame(FrameDesc {
            time,
            scenes: &listed,
            display: display.as_mut(),
        })?;
        let id = f.id();
        let mut w = f.scene(stage)?;
        player.play(&mut w, seconds, clock)?;
        drop(w);
        let shot = match (&target, f.display()) {
            (Some(t), _) => ViewTarget::Texture(t),
            (None, Some(_)) => ViewTarget::Display,
            // A window that shows nothing now.
            (None, None) => {
                last = Some((id, f.end()?));
                continue;
            }
        };
        let screenshot = match &output {
            Output::Image { frames, path, .. } if i + 1 == *frames => Some(
                match path
                    .extension()
                    .is_some_and(|e| e.eq_ignore_ascii_case("exr"))
                {
                    true => ScreenshotRequest::SceneReferred { rec709: false },
                    false => ScreenshotRequest::Display { include_ui: false },
                },
            ),
            _ => None,
        };
        let view = LitView {
            scene: stage,
            history,
            position: eye.position,
            rotation: eye.rotation(),
            projection: Projection {
                fov_y: eye.fov_y,
                near,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot,
            texture_filter: TextureFilter::Hardware,
            target: shot,
        };
        f.prepare_view(&view, &lighting, &view_output)?;
        let mut recorded = Ok(());
        f.update_scenes(&mut |c| recorded = sky.record(c, &[]))?;
        recorded?;
        f.render_view(&view, &lighting, &view_output, &mut ViewHooks::default())?;
        last = Some((id, f.end()?));
    }

    if let Some(display) = &display {
        display.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .ok_or("the device has no render queue")?
            .wait(point, Duration::from_secs(60))?;
    }
    match output {
        Output::Film(film) => {
            film.finish()?;
        }
        Output::Image { path, .. } => {
            let id = last.map_or(0, |(id, _)| id);
            let image = renderer.screenshots(history, id).pop();
            image.ok_or("the image never arrived")?.save(&path)?;
        }
        Output::Window(_) => {}
    }
    drop(player);
    drop(target);
    drop(sky);
    drop(display);
    drop(renderer);
    gpu.collect_garbage();
    Ok(())
}

/// The camera to start from, its near plane, the shape of its image, and the middle of the scene.
fn camera(scene: &Scene, look: &Look, orbit: bool) -> Result<(Camera, f32, Option<f32>, Vec3)> {
    let bounds = scene.bounds()?;
    let (lo, hi) = match bounds == Aabb::EMPTY {
        true => (Vec3::NEG_ONE, Vec3::ONE),
        false => (Vec3::from(bounds.min), Vec3::from(bounds.max)),
    };
    let center = (lo + hi) * 0.5;
    if let Some(at) = look.view {
        let mut eye = Camera::placed("view", at.position, orr::math::Quat::IDENTITY, at.fov_y);
        (eye.yaw, eye.pitch) = (at.yaw, at.pitch);
        return Ok((eye, 0.05, None, center));
    }
    let mut cameras = scene.layout.partitions.iter().flat_map(|p| &p.cameras);
    let picked = match &look.camera {
        Some(name) => {
            let end = format!("/{name}");
            let named = cameras
                .clone()
                .find(|c| c.name == *name || c.name.ends_with(&end));
            let names = || cameras.map(|c| c.name.as_str()).collect::<Vec<_>>();
            Some(named.ok_or_else(|| format!("no camera {name} among {:?}", names()))?)
        }
        None if orbit => None,
        None => cameras.next(),
    };
    if let Some(c) = picked {
        log::info!("camera {}", c.name);
        if matches!(c.frame, CameraFrame::Film { f_stop, .. } if f_stop > 0.0) {
            log::warn!("the camera's depth of field is left out");
        }
        let eye = Camera::placed("scene", c.position, c.rotation, c.frame.fov_y());
        return Ok((eye, c.near, c.frame.aspect(), center));
    }
    let radius = ((hi - lo).length() * 0.5).max(0.01);
    let distance = radius / (FOV_Y * 0.5).sin();
    let from = center + FRAMING_VIEW.normalize() * distance;
    let rotation = looking::look_at_quat(from, center, Vec3::Y).inverse();
    let eye = Camera::placed("framing", from.as_dvec3(), rotation, FOV_Y);
    Ok((eye, (distance * 1e-3).min(0.05), None, center))
}
