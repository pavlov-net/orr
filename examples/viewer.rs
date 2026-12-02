//! A cooked scene path traced by orr: a gold knot, a glossy and a mirror sphere, a block and
//! a glowing panel on a ground, under `orr_atmosphere`'s sky and medium and a sun. Each frame
//! traces one path per pixel, auto exposure meters and adapts to the result, and on Windows an
//! egui overlay shows the exposure. The camera orbits the scene; a still camera averages its
//! frames in a scene-referred hook. Windowed runs denoise with DLSS ray reconstruction where
//! NGX is available.
//!
//! `viewer [--still] [--reference] [--frames N] [--headless] [--out file.png]`. `--reference`
//! renders the accumulation reference at 64 bounces and 64 dielectric vertices, without DLSS.
//! Headless runs keep the camera still, render 480 x 270 for 120 frames unless told otherwise
//! and write the last frame as a PNG; windowed runs with `--out` write their last frame as the
//! window shows it, overlay included.

use std::time::{Duration, Instant};

use orr::orr_gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::{
    AccumulatedImage, Accumulator, Display, DisplayRequest, ExposureTelemetry, FrameDesc,
    FrameTime, HookPass, Lens, LitView, Projection, ReferenceSettings, Renderer, RendererDesc,
    ResolvedDisplay, ScreenshotRequest, TextureFilter, ViewHooks, ViewLighting, ViewOutput,
    ViewTarget,
};
use orr_examples::linked::KERNELS;
use orr_examples::overlay::Overlay;
use orr_examples::scene::{FOV_Y, Showcase, TARGET, orbit_eye};
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time,
};
use orr_math::Vec3;
use orr_math::camera::rh::view;

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// Radians per second.
const ORBIT_RATE: f64 = 0.2;
/// Where a still camera stands on the orbit, radians.
pub(crate) const STILL_ANGLE: f64 = 1.3;
/// Frames a still camera renders before it starts averaging, while exposure settles.
const ACCUMULATE_AFTER: u32 = 30;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("viewer");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr viewer", 1920, 1080));
    let desc = RendererDesc {
        kernels: &KERNELS,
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
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        let angle = if still {
            STILL_ANGLE
        } else {
            0.9 + t * ORBIT_RATE
        };
        let eye = orbit_eye(angle);

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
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
        f.scene(scene)
            .expect("scene writer")
            .set_focus(eye.as_dvec3());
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
            reconstruction_reset: false,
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
        let mut ui = |pass: &mut orr::UiPass<'_, '_>| overlay.paint(pass, id);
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
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| Capture::from_screenshot(&shot));
    drop(average);
    // Off Windows the overlay is a stub that holds nothing.
    #[allow(clippy::drop_non_drop)]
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
