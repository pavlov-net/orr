//! A square at night lit by 304 local lights (160 lamps along its streets, 32 spotlights on
//! its buildings and 112 lit windows) and 16 glowing signs, under a moon and two faint
//! colored skies. Each frame traces one path per pixel. Next-event estimation draws its
//! candidates from where the frames before found their light: the scene's light selection
//! follows the lights that reached the view's pixels, and each screen tile also draws from
//! the lights its own pixels found. The camera orbits the square.
//!
//! `many-lights [--still] [--power] [--bulbs N] [--light-reuse] [--reuse-neighbors N]
//! [--candidates N] [--stage-passes] [--raster] [--extent WxH] [--frames N] [--headless]
//! [--out file.png]`.
//! `--power` selects lights by emitted power alone, without the feedback. `--bulbs N` hangs `N`
//! small colored lights over the streets and dims the lamps. `--light-reuse` has the
//! first vertices reuse light samples across pixels and frames (`ViewLighting::light_reuse`),
//! with `N` spatial neighbors, and `--candidates N` sets how many light candidates the first
//! vertices draw, afresh or into their reservoirs. `--stage-passes` times each light reuse kernel
//! in a pass of its own; the last frame's GPU pass times are logged. `--raster` rasters the view in
//! place of tracing its camera rays. Headless runs keep the camera still, render 480 x 270 unless
//! `--extent` says, for 120 frames unless told otherwise, and write the last frame as a PNG.

use std::time::{Duration, Instant};

use orr::gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::lighting::{LightReuse, SceneLightingSettings, ViewLighting};
use orr::math::Vec3;
use orr::math::camera::rh::view;
use orr::output::{Display, DisplayRequest, ScreenshotRequest, ViewOutput};
use orr::record::moment;
use orr::scene::{FrameTime, Lens, Light, Projection, RendererDesc, TextureFilter};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_examples::changes::{Movers, Path, named, scaled};
use orr_examples::perf::Perf;
use orr_examples::town::{FOV_Y, STILL_ANGLE, TARGET, Town, bulbs, orbit_eye};
use orr_examples::window::Window;
use orr_examples::{Capture, Options, Workers, assert_clean, device, fixed_time, init_logging};

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// Radians per second.
const ORBIT_RATE: f64 = 0.1;
fn main() {
    init_logging();
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("many-lights");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// Runs the example; headless runs and runs with `--out` return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr many-lights", 1920, 1080));
    let desc = RendererDesc::default();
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
    if std::env::var_os("ORR_REC").is_some() {
        orr_examples::enable_reconstruction(&mut renderer);
    }
    let _workers = Workers::machine(renderer.loading());

    let power = options.has("--power");
    let defaults = ViewLighting::default();
    let reuse = LightReuse::default();
    let candidates = options
        .value("--candidates")
        .map(|n| n.parse().expect("--candidates N"));
    let lighting = ViewLighting {
        local_light_share: if power {
            0.0
        } else {
            defaults.local_light_share
        },
        light_reuse: options.has("--light-reuse").then(|| LightReuse {
            candidates: candidates.unwrap_or(reuse.candidates),
            neighbors: options
                .value("--reuse-neighbors")
                .map_or(reuse.neighbors, |n| n.parse().expect("--reuse-neighbors N")),
            ..reuse
        }),
        stage_passes: options.has("--stage-passes"),
        traced_primary: !options.has("--raster"),
        primary_di_candidates: candidates.unwrap_or(defaults.primary_di_candidates),
        ..defaults
    };
    // Along the street in front of the camera's side of the square, as fast as a car in a town.
    let street = |at: f32, y: f32| Vec3::new(-14.0, y, at);
    let mut movers = Movers::load(
        &mut renderer,
        [
            Some(Path {
                from: street(20.5, 1.0),
                velocity: Vec3::X * 5.0,
                size: 1.0,
            }),
            None,
            None,
            Some(Path {
                from: Vec3::new(9.0, 0.0, 24.0),
                velocity: Vec3::NEG_Z * 9.0,
                size: 2.0,
            }),
        ],
        20_000.0,
    );
    let town = Town::load(
        &mut renderer,
        &SceneLightingSettings {
            feedback_share: if power { 0.0 } else { 0.5 },
            ..SceneLightingSettings::default()
        },
        bulbs(options),
    );
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let listed = [town.scene];

    let headless_target = options.headless.then(|| {
        let [w, h] = options.extent(HEADLESS_EXTENT);
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                w,
                h,
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "many-lights target",
        )
        .expect("headless target")
    });
    let capture = options.headless || options.out.is_some();
    let still = options.headless || options.has("--still");
    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut previous = 0.0;
    let mut perf = Perf::default();
    let mut last: Option<(u64, TimelinePoint)> = None;
    let mut was = [None; 4];
    let mut city = 1.0;
    let mut said = std::collections::BTreeSet::new();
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
        // The pass times of the run's frames, of which only the GPU's measure anything headless.
        if final_frame {
            log::info!("last readout:\n{}", perf.all_figures());
        }
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(town.frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        perf.add(f64::from(time.delta), renderer.stats());
        previous = t;
        let angle = if still {
            STILL_ANGLE
        } else {
            STILL_ANGLE + t * ORBIT_RATE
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
        let target = match (&headless_target, f.display()) {
            (Some(t), _) => ViewTarget::Texture(t),
            (None, Some(_)) => ViewTarget::Display,
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        {
            let mut w = f.scene(town.scene).expect("scene writer");
            let at = |light: &Light| match light {
                Light::Sphere { position, .. } => Some(position.with_y(0.0).length()),
                Light::Rect { center, .. } => Some(center.with_y(0.0).length()),
                _ => None,
            };
            let ends = town.lights.iter().filter_map(|(id, l)| Some((*id, at(l)?)));
            let near = ends.clone().min_by(|a, b| a.1.total_cmp(&b.1)).map(|e| e.0);
            let far = ends.max_by(|a, b| a.1.total_cmp(&b.1)).map(|e| e.0);
            // Each light follows the first of these that it is and that the script changes.
            let kinds = ["flame", "far", "some", "lamps"];
            let levels = kinds.map(named);
            if levels != was {
                was = levels;
                for (id, light) in &town.lights {
                    let Some(distance) = at(light) else { continue };
                    let is = [Some(*id) == near, Some(*id) == far, distance < 12.0, true];
                    let level = (0..4).find_map(|k| levels[k].filter(|_| is[k]));
                    if let Some(level) = level {
                        w.set_light(*id, &scaled(light, level)).expect("a lamp");
                    }
                }
            }
            // The farthest lamps, each on or off for four seconds or so.
            if let Some(m) = moment().filter(|m| m.what == "city")
                && (m.seconds > 0.0 || m.light != city)
            {
                city = if m.seconds > 0.0 { -1.0 } else { m.light };
                let mut far: Vec<_> = (town.lights.iter())
                    .filter_map(|(id, l)| Some((id, l, at(l)?)))
                    .collect();
                far.sort_by(|a, b| b.2.total_cmp(&a.2));
                for (i, (id, light, distance)) in far.into_iter().take(60).enumerate() {
                    let turn = m.seconds / 4.0 + (i as f64 * 0.618).fract();
                    let on = (turn as u64 + i as u64).is_multiple_of(2);
                    let level = if m.seconds > 0.0 {
                        f32::from(on)
                    } else {
                        m.light
                    };
                    if said.insert(i) {
                        log::info!("city lamp {i} at {distance:.0} m");
                    }
                    w.set_light(*id, &scaled(light, level)).expect("a lamp");
                }
            }
            movers.update(&mut w);
        }
        f.render_view(
            &LitView {
                scene: town.scene,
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
                screenshot: (capture && final_frame)
                    .then_some(ScreenshotRequest::Display { include_ui: false }),
                texture_filter: TextureFilter::Hardware,
                target,
            },
            &lighting,
            &ViewOutput::default(),
            &mut ViewHooks::default(),
        )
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
