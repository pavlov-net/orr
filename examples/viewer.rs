//! A cooked scene path traced by orr: a gold knot, a glossy and a mirror sphere, a block and
//! a glowing panel on a ground, under `orr_atmosphere`'s sky and medium and a sun. Each frame
//! traces one path per pixel, auto exposure meters and adapts to the result, and an egui
//! overlay shows the exposure. The camera orbits the scene; a still camera averages its
//! frames in a scene-referred hook. Windowed runs denoise with ray reconstruction.
//!
//! `viewer [--still] [--reference] [--frames N] [--headless] [--out file.png]`. `--reference`
//! renders the accumulation reference at 64 bounces and 64 dielectric vertices, without a denoiser.
//! Headless runs keep the camera still, render 480 x 270 for 120 frames unless told otherwise
//! and write the last frame as a PNG; windowed runs with `--out` write their last frame as the
//! window shows it, overlay included. `--record FILE` writes a film of the orbit instead
//! (`orr_examples::film` describes its flags).

use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{ReferenceSettings, ViewLighting};
use orr::math::Vec3;
use orr::math::camera::rh::view;
use orr::output::{
    AccumulatedImage, Accumulator, DisplayRequest, ExposureTelemetry, HookPass, ResolvedDisplay,
    ScreenshotRequest, Srgb8Image, ViewOutput,
};
use orr::scene::{FrameTime, Lens, Projection, RendererDesc, TextureFilter};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_examples::film::Film;
use orr_examples::linked::KERNELS;
use orr_examples::overlay::Overlay;
use orr_examples::scene::{FOV_Y, Showcase, TARGET, orbit_eye};
use orr_examples::window::Window;
use orr_examples::{Options, Workers, assert_clean, device, enable_reconstruction, fixed_time};

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// Radians per second.
const ORBIT_RATE: f64 = 0.2;
/// How long a film is without `--frames`: once around.
const FILM_SECONDS: f64 = std::f64::consts::TAU / ORBIT_RATE;
/// Where a still camera stands on the orbit, radians.
pub(crate) const STILL_ANGLE: f64 = 1.3;
/// Frames a still camera renders before it starts averaging, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;

fn main() {
    let options = Options::from_args_or_record();
    if let Some(c) = run(&options) {
        options.save(&c, "viewer");
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Srgb8Image> {
    let mut film = Film::new(options, FILM_SECONDS);
    let gpu = device();
    let mut window = options
        .windowed()
        .then(|| Window::new("orr viewer", 1920, 1080));
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut display = match (&window, &mut film) {
        (Some(w), _) => {
            Some(w.open_display(gpu, &DisplayRequest::default(), desc.frames_in_flight))
        }
        (None, Some(film)) => {
            Some(film.open_display(gpu, options.extent([1920, 1080]), desc.frames_in_flight))
        }
        (None, None) => None,
    };
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let reference = options.has("--reference");
    if !options.headless && !reference {
        enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());
    let mut showcase = Showcase::load(&mut renderer, gpu);
    let scene = showcase.scene;
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let frame = showcase.frame;
    let listed = [scene];

    let headless_target = options.headless.then(|| {
        let [w, h] = HEADLESS_EXTENT;
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "viewer target",
        )
        .expect("headless target")
    });
    let mut overlay = Overlay::new(desc.frames_in_flight);
    let capture = options.headless || options.out.is_some();
    let still = options.headless || options.has("--still");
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
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings::default()),
            ..ViewLighting::default()
        }
    } else {
        ViewLighting::default()
    };
    let frames = options.frame_count(film.as_ref(), HEADLESS_FRAMES);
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
        let t = options.clock(film.as_ref(), i, started);
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        let angle = if still {
            STILL_ANGLE
        } else {
            0.9 + film.as_ref().map_or(t, |film| film.film_seconds(i)) * ORBIT_RATE
        };
        let eye = orbit_eye(angle);

        if let Some(film) = &mut film {
            film.update(&renderer);
        }
        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        if let Some(film) = &mut film {
            film.begin(&mut f);
        }
        let id = f.id();
        let telemetry = f.exposure_telemetry(history);
        let (extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (HEADLESS_EXTENT, ViewTarget::Texture(t)),
            (None, Some((resolved, extent))) => {
                let text = readout(extent, time, &resolved, telemetry.as_ref());
                overlay.layout(extent, time, &text);
                (extent, ViewTarget::Display)
            }
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        let view = LitView {
            scene,
            history,
            position: eye.as_dvec3(),
            rotation: view::look_at_quat(eye, TARGET, Vec3::Y).inverse(),
            projection: Projection {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens: Lens::default(),
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame).then_some(ScreenshotRequest::Display {
                include_ui: !options.headless,
            }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        let output = ViewOutput::default();
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| showcase.sky.record(c, &[]).expect("sky passes"))
            .expect("update scenes");
        let mut average = average
            .hook(f.id(), extent, false)
            .expect("accumulate hook");
        let mut ui = |pass: &mut orr::output::UiPass<'_, '_>| match &mut film {
            Some(film) => film.paint(pass, id),
            None => overlay.paint(pass, id),
        };
        let mut hooks = ViewHooks {
            scene_referred: still.then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ui: Some(&mut ui),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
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
    if let Some(film) = film {
        film.finish(&mut renderer, display.take().expect("the film's display"));
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| shot.srgb8());
    drop(average);
    drop(overlay);
    drop(headless_target);
    drop(showcase);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The exposure readout.
fn readout(
    [w, h]: [u32; 2],
    time: FrameTime,
    resolved: &ResolvedDisplay,
    telemetry: Option<&ExposureTelemetry>,
) -> String {
    match telemetry {
        Some(t) => format!(
            "{w} x {h}  {:?}  paper white {:.0} nits\n\
             EV100 {:.2} (target {:.2})  pre-exposure {:.3e}\n\
             frame time {:.1} ms",
            resolved.encoding,
            resolved.paper_white_nits,
            t.adapted_ev100,
            t.target_ev100,
            t.pre_exposure,
            time.delta * 1000.0,
        ),
        None => format!("{w} x {h}  {:?}", resolved.encoding),
    }
}
