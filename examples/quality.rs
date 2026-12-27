//! A scene's image quality, measured the same way for every change: noise, flicker, error and
//! bias against the converged reference, how correlated the noise is, and how long a change of
//! lighting takes to reach the image, with and without the platform's ray reconstruction.
//! Headless. Prints a table, writes every figure to
//! `target/orr-reports/quality-<git rev>-<scene>.json` and images of where the noise and bias are
//! beside it, in `quality-<git rev>-<scene>/`.
//!
//! `quality [--town [--bulbs N]] [--lights LIST] [--extent WxH] [--frames N]
//! [--reference-frames N] [--sparse-paths]`. The defaults are 1280 x 720, 64 frames per measure
//! and 512 reference frames. The scene is the showcase, or with `--town` the many-lights example's
//! square, with its `--bulbs`. `LIST` names the ways to sample lights at the paths' first
//! vertices, separated by commas, each measured in turn against one reference: `fresh-N` draws `N`
//! candidates afresh, with `-bM` also `M` at later vertices, `-sP` percent of local share and `-fP` percent of paths, and `reuse` reuses light samples (`ViewLighting::light_reuse`), with settings
//! after dashes where they differ from the defaults: `mN` candidates, `nN` neighbors, `radN`
//! pixels to them, `capN` confidence, `decN` percent decorrelation, `still` for none of last
//! frame's reservoirs and `keep` to keep blocked samples. `--sparse-paths` measures the real-time
//! frames with `ViewLighting::sparse_paths`.
#![allow(clippy::print_stdout)]

use std::path::Path;
use std::time::Duration;

use orr::gpu::QueueKind;
use orr::lighting::{
    LightPlaces, LightReuse, ReferenceSettings, SceneLightingSettings, ViewLighting,
};
use orr::math::camera::rh::view;
use orr::math::{DVec3, Vec3};
use orr::output::{Reconstruction, ScreenshotRequest, ViewOutput};
use orr::scene::{
    Lens, Light, LightId, Projection, RendererDesc, SceneId, TextureFilter, ViewHistoryId,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_atmosphere::AtmosphereState;
use orr_examples::quality::{Bias, Series, TILE, error_map, luminance, welch};
use orr_examples::scene::Showcase;
use orr_examples::town::Town;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, git_rev,
    linked, report_dir, scene, town,
};
use serde_json::{Value, json};

/// Frames the moving camera orbits before each measured frame arrives at the still camera.
const ORBIT_FRAMES: u32 = 48;
/// Moving runs averaged.
const ORBIT_RUNS: u32 = 8;
/// Frames dropped before a measure, for the histories to fill.
const WARM_FRAMES: u32 = 32;
/// Frames of the step response before and after a light comes on.
const STEP_BEFORE: u32 = 16;
const STEP_AFTER: u32 = 96;
/// Frames averaged for the error left after a denoiser's worth of accumulation.
const AVERAGED_FRAMES: usize = 16;
/// Two-sided significance of a tile's bias.
const BIAS_SIGNIFICANCE: f64 = 1e-3;

/// How the measures look at a scene.
struct Stage {
    /// The camera at an angle of its orbit, radians.
    eye: fn(f64) -> Vec3,
    target: Vec3,
    fov_y: f32,
    /// The camera's place on its orbit for still measures.
    still_angle: f64,
    /// Radians per frame of the moving camera.
    orbit_step: f64,
    /// The step response's light: where it lies, and its intensity in candela.
    step_position: DVec3,
    step_intensity: f32,
}

/// The showcase from the dlss example's orbit at 60 frames a second, and a light between its
/// objects that gives the ground below it about a third of the sun's illuminance.
const SHOWCASE: Stage = Stage {
    eye: scene::orbit_eye,
    target: scene::TARGET,
    fov_y: scene::FOV_Y,
    still_angle: 0.9,
    orbit_step: 0.4 / 60.0,
    step_position: DVec3::new(-0.3, 1.8, 2.2),
    step_intensity: 1.2e5,
};

/// The town from its orbit at the many-lights example's rate, and a light above a crossing on
/// the camera's side that outshines the lamps around it.
const TOWN: Stage = Stage {
    eye: town::orbit_eye,
    target: town::TARGET,
    fov_y: town::FOV_Y,
    still_angle: town::STILL_ANGLE,
    orbit_step: 0.1 / 60.0,
    step_position: DVec3::new(9.0, 7.0, 9.0),
    step_intensity: 4000.0,
};

struct Bench {
    stage: Stage,
    scene: SceneId,
    sky: Option<AtmosphereState>,
    /// How the real-time frames light the scene.
    lighting: ViewLighting,
    history: ViewHistoryId,
    frame: u64,
    extent: [u32; 2],
    /// The step response's light while it is on.
    step_light: Option<LightId>,
    /// `ViewLighting::sparse_paths` of the real-time frames.
    sparse_paths: bool,
    _workers: Workers,
    renderer: Renderer,
}

/// One frame's settings.
#[derive(Clone, Copy)]
struct Shot {
    angle: f64,
    camera_cut: bool,
    reconstruction: Reconstruction,
    reference: bool,
    capture: bool,
    /// Turns the step response's light on or off.
    step_light: Option<bool>,
}

/// The scene a run measures.
#[derive(Clone, Copy)]
enum Place {
    Showcase,
    Town { bulbs: u32 },
}

impl Place {
    /// Its name in the reports.
    fn name(self) -> String {
        match self {
            Self::Showcase => String::from("showcase"),
            Self::Town { bulbs: 0 } => String::from("town"),
            Self::Town { bulbs } => format!("town-{bulbs}"),
        }
    }
}

impl Bench {
    fn new(extent: [u32; 2], place: Place) -> Self {
        let gpu = device();
        let desc = match place {
            Place::Town { .. } => RendererDesc::default(),
            Place::Showcase => RendererDesc {
                kernels: &linked::KERNELS,
                ..RendererDesc::default()
            },
        };
        let mut renderer = Renderer::new(gpu, desc).expect("renderer");
        let workers = Workers::new(renderer.loading(), 2);
        let (stage, scene, frame, sky) = if let Place::Town { bulbs } = place {
            let town = Town::load(&mut renderer, &SceneLightingSettings::default(), bulbs);
            (TOWN, town.scene, town.frame, None)
        } else {
            let showcase = Showcase::load(&mut renderer, gpu);
            let sky = Some(showcase.sky);
            (SHOWCASE, showcase.scene, showcase.frame, sky)
        };
        let history = renderer.create_view_history().expect("view history");
        renderer.wait_paths().expect("path kernels");
        Self {
            stage,
            scene,
            sky,
            lighting: ViewLighting::default(),
            history,
            frame,
            extent,
            step_light: None,
            sparse_paths: false,
            _workers: workers,
            renderer,
        }
    }

    /// Renders a frame and returns its scene-referred luminance if `shot` captures it.
    fn frame(&mut self, shot: Shot) -> Option<Vec<f32>> {
        self.frame += 1;
        let eye = (self.stage.eye)(shot.angle);
        let listed = [self.scene];
        let mut f = self
            .renderer
            .begin_frame(FrameDesc {
                time: fixed_time(self.frame),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let id = f.id();
        let mut writer = f.scene(self.scene).expect("scene writer");
        match shot.step_light {
            Some(true) => {
                let light = Light::Sphere {
                    position: self.stage.step_position,
                    radius: 0.1,
                    intensity: Vec3::splat(self.stage.step_intensity),
                    shaping: None,
                    shadows: true,
                };
                self.step_light = Some(writer.add_light(&light).expect("step light"));
            }
            Some(false) => {
                let id = self.step_light.take().expect("the step light is on");
                writer.remove_light(id).expect("step light");
            }
            None => {}
        }
        drop(writer);
        let output = ViewOutput {
            reconstruction: shot.reconstruction,
            ..ViewOutput::default()
        };
        let lighting = ViewLighting {
            reference: shot.reference.then(ReferenceSettings::default),
            sparse_paths: self.sparse_paths,
            ..self.lighting
        };
        let view = LitView {
            scene: self.scene,
            history: self.history,
            position: eye.as_dvec3(),
            rotation: view::look_at_quat(eye, self.stage.target, Vec3::Y).inverse(),
            projection: Projection {
                fov_y: self.stage.fov_y,
                near: 0.05,
            },
            // Measured images hold no motion blur.
            lens: Lens {
                shutter: 0.0,
                ..Lens::default()
            },
            camera_cut: shot.camera_cut,
            not_rendering_scene: false,
            screenshot: shot
                .capture
                .then_some(ScreenshotRequest::SceneReferred { rec709: true }),
            texture_filter: TextureFilter::Hardware,
            target: ViewTarget::Radiance {
                extent: self.extent,
            },
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        let sky = &mut self.sky;
        f.update_scenes(&mut |c| {
            if let Some(sky) = sky {
                sky.record(c, &[]).expect("sky passes");
            }
        })
        .expect("update scenes");
        f.render_view(&view, &lighting, &output, &mut ViewHooks::default())
            .expect("render view");
        let point = f.end().expect("end frame");
        if !shot.capture {
            return None;
        }
        device()
            .queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(30))
            .expect("wait");
        let screenshots = self.renderer.screenshots(self.history, id);
        let capture = screenshots.last().expect("screenshot");
        Some(luminance(&capture.rgba))
    }

    fn series(&self, keep: usize) -> Series {
        Series::new(self.extent[0], self.extent[1], keep)
    }

    /// `frames` frames of the still camera after the warm frames.
    fn still(&mut self, frames: u32, keep: usize, reconstruction: Reconstruction) -> Series {
        let reference = false;
        self.run_still(frames, keep, reconstruction, reference, WARM_FRAMES)
    }

    /// The reference, whose frames share nothing, so it needs no warm frames.
    fn reference(&mut self, frames: u32) -> Series {
        self.run_still(frames, 0, Reconstruction::Off, true, 0)
    }

    fn run_still(
        &mut self,
        frames: u32,
        keep: usize,
        reconstruction: Reconstruction,
        reference: bool,
        warm: u32,
    ) -> Series {
        let mut series = self.series(keep);
        for i in 0..warm + frames {
            let shot = Shot {
                angle: self.stage.still_angle,
                camera_cut: i == 0,
                reconstruction,
                reference,
                capture: i >= warm,
                step_light: None,
            };
            if let Some(frame) = self.frame(shot) {
                series.add(frame);
            }
        }
        series
    }

    /// Frames that arrive at the still camera after orbiting to it, each from its own orbit.
    fn moving(&mut self, reconstruction: Reconstruction) -> Series {
        let mut series = self.series(ORBIT_RUNS as usize);
        for _ in 0..ORBIT_RUNS {
            for i in 0..ORBIT_FRAMES {
                let left = ORBIT_FRAMES - 1 - i;
                let shot = Shot {
                    angle: self.stage.still_angle + f64::from(left) * self.stage.orbit_step,
                    camera_cut: i == 0,
                    reconstruction,
                    reference: false,
                    capture: left == 0,
                    step_light: None,
                };
                if let Some(frame) = self.frame(shot) {
                    series.add(frame);
                }
            }
        }
        series
    }

    /// The still camera as a light comes on in frame `STEP_BEFORE`; it goes off again after.
    fn step(&mut self, reconstruction: Reconstruction) -> Series {
        let mut series = self.series(0);
        let shot = Shot {
            angle: self.stage.still_angle,
            camera_cut: false,
            reconstruction,
            reference: false,
            capture: false,
            step_light: None,
        };
        for i in 0..WARM_FRAMES + STEP_BEFORE + STEP_AFTER {
            let on = i == WARM_FRAMES + STEP_BEFORE;
            let frame = self.frame(Shot {
                camera_cut: i == 0,
                capture: i >= WARM_FRAMES,
                step_light: on.then_some(true),
                ..shot
            });
            if let Some(frame) = frame {
                series.add(frame);
            }
        }
        self.frame(Shot {
            step_light: Some(false),
            ..shot
        });
        series
    }
}

/// `values`, each mapped to gray by its share of `scale`.
fn gray(values: &[f32], extent: [u32; 2], scale: f32) -> Capture {
    let rgba8 = values
        .iter()
        .flat_map(|&v| {
            let g = ((v / scale).clamp(0.0, 1.0).sqrt() * 255.0).round() as u8;
            [g, g, g, 255]
        })
        .collect();
    Capture {
        width: extent[0],
        height: extent[1],
        rgba8,
    }
}

/// `values` tone mapped for looking at.
fn tone_mapped(values: &[f32], extent: [u32; 2]) -> Capture {
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let white = sorted[sorted.len() * 95 / 100].max(1e-6);
    let mapped: Vec<f32> = values.iter().map(|&v| v / (v + white)).collect();
    gray(&mapped, extent, 1.0)
}

/// A tile map as an image at the full extent: red where a tile runs bright, blue where dark.
fn bias_image(bias: &Bias, extent: [u32; 2]) -> Capture {
    let columns = extent[0].div_ceil(TILE);
    let mut rgba8 = Vec::with_capacity((extent[0] * extent[1] * 4) as usize);
    for y in 0..extent[1] {
        for x in 0..extent[0] {
            let v = bias.map[((y / TILE) * columns + x / TILE) as usize];
            let level = ((v.abs() * 4.0).clamp(0.0, 1.0) * 255.0) as u8;
            rgba8.extend_from_slice(&if v > 0.0 {
                [level, 0, 0, 255]
            } else {
                [0, 0, level, 255]
            });
        }
    }
    Capture {
        width: extent[0],
        height: extent[1],
        rgba8,
    }
}

fn percentile(sorted: &[u32], p: f64) -> Option<u32> {
    (!sorted.is_empty()).then(|| sorted[((sorted.len() - 1) as f64 * p).round() as usize])
}

/// Every measure of one reconstruction setting.
fn measure(
    bench: &mut Bench,
    name: &str,
    reconstruction: Reconstruction,
    frames: u32,
    reference: &Series,
    images: &Path,
) -> Value {
    let extent = bench.extent;
    let truth = reference.mean();
    let still = bench.still(frames, frames as usize, reconstruction);
    let moving = bench.moving(reconstruction);
    let step = bench.step(reconstruction);
    let bias = welch(&still, reference, BIAS_SIGNIFICANCE);
    let lag = step.step_response(STEP_BEFORE as usize);

    let noise = still.noise_map();
    gray(&noise, extent, 0.5).save_png(&images.join(format!("{name}-noise.png")));
    tone_mapped(&still.mean(), extent).save_png(&images.join(format!("{name}-mean.png")));
    bias_image(&bias, extent).save_png(&images.join(format!("{name}-bias.png")));
    tone_mapped(moving.last(), extent).save_png(&images.join(format!("{name}-moving.png")));
    gray(&error_map(moving.last(), &truth), extent, 0.5)
        .save_png(&images.join(format!("{name}-moving-error.png")));
    json!({
        "name": name,
        "noise": still.noise(),
        "flicker": still.flicker(),
        "flip_still": still.flip(&truth),
        "flip_moving": moving.flip(&truth),
        "error_still": still.mean_relative_error(&truth),
        "error_averaged": still.averaged_error(AVERAGED_FRAMES, &truth),
        "error_moving": moving.mean_relative_error(&truth),
        "bias_tiles": bias.flagged,
        "tiles": bias.tiles,
        "bias_mean": bias.mean_difference,
        "correlation_right_1": still.spatial_correlation(1),
        "correlation_right_8": still.spatial_correlation(8),
        "correlation_frame_1": still.temporal_correlation(1),
        "lag_median": percentile(&lag, 0.5),
        "lag_p90": percentile(&lag, 0.9),
        "lag_tiles": lag.len(),
    })
}

fn print_row(r: &Value) {
    let number = |k: &str| r[k].as_f64().unwrap_or(f64::NAN);
    println!(
        "{:<34} {:>6.4} {:>6.4} {:>7.3} {:>8.3} {:>8.4} {:>8.4} {:>8.4} {:>6}/{:<6} {:>7.3} {:>7.3} {:>7.3} {:>7.3} {:>4}/{}",
        r["name"].as_str().unwrap_or(""),
        number("flip_still"),
        number("flip_moving"),
        number("noise"),
        number("flicker"),
        number("error_still"),
        number("error_averaged"),
        number("error_moving"),
        r["bias_tiles"],
        r["tiles"],
        number("bias_mean"),
        number("correlation_right_1"),
        number("correlation_right_8"),
        number("correlation_frame_1"),
        r["lag_median"],
        r["lag_p90"],
    );
}

/// The lighting `name` stands for in `--lights`.
fn lighting(name: &str) -> ViewLighting {
    let mut parts = name.split('-');
    let kind = parts.next();
    let defaults = ViewLighting::default();
    if kind == Some("fresh") {
        let mut lighting = defaults;
        for part in parts {
            let digits = part.find(|c: char| c.is_ascii_digit()).expect("a number");
            let (key, value) = part.split_at(digits);
            let value: u32 = value.parse().expect("a number");
            match key {
                "" => lighting.primary_di_candidates = value,
                "b" => lighting.bounce_di_candidates = value,
                "s" => lighting.local_light_share = value as f32 / 100.0,
                "f" => lighting.pixel_fraction = value as f32 / 100.0,
                "r" => lighting.local_resample = value,
                "g" => lighting.bounce_percent = value,
                "p" => {
                    lighting.light_places = Some(LightPlaces {
                        share: value,
                        ..lighting.light_places.unwrap_or_default()
                    });
                }
                "pr" => {
                    lighting.light_places = Some(LightPlaces {
                        resample: value,
                        ..lighting.light_places.unwrap_or_default()
                    });
                }
                "up" => {
                    lighting.light_places = Some(LightPlaces {
                        up: value,
                        ..lighting.light_places.unwrap_or_default()
                    });
                }
                _ => panic!("unknown setting {part}"),
            }
        }
        return lighting;
    }
    assert_eq!(kind, Some("reuse"), "--lights takes fresh-N and reuse");
    let mut reuse = LightReuse::default();
    for part in parts {
        let digits = part
            .find(|c: char| c.is_ascii_digit())
            .unwrap_or(part.len());
        let (key, value) = part.split_at(digits);
        let value = value.parse::<u32>();
        let number = || {
            value
                .clone()
                .unwrap_or_else(|_| panic!("{part} takes a number"))
        };
        match key {
            "m" => reuse.candidates = number(),
            "n" => reuse.neighbors = number(),
            "rad" => reuse.radius = number() as f32,
            "cap" => reuse.confidence_cap = number() as f32,
            "dec" => reuse.decorrelation = number() as f32 / 100.0,
            "vis" => reuse.learned = number(),
            "cell" => {
                reuse.learned = 2;
                reuse.learned_cell = number() as f32 / 100.0;
            }
            "still" => reuse.temporal = false,
            "keep" => reuse.drop_blocked = false,
            _ => panic!("unknown light reuse setting {part}"),
        }
    }
    ViewLighting {
        light_reuse: Some(reuse),
        ..defaults
    }
}

fn main() {
    let options = Options::from_args();
    let extent = options.extent([1280, 720]);
    let frames = options.frames.map_or(64, |n| n as u32);
    let reference_frames = options
        .value("--reference-frames")
        .map_or(512, |v| v.parse().expect("count"));

    let place = if options.has("--town") {
        Place::Town {
            bulbs: town::bulbs(&options),
        }
    } else {
        Place::Showcase
    };

    let rev = git_rev();
    let report = format!("quality-{rev}-{}", place.name());
    let images = report_dir().join(&report);
    std::fs::create_dir_all(&images).expect("image directory");

    let lights = options.value("--lights").unwrap_or("fresh");
    let lights: Vec<_> = lights
        .split(',')
        .map(|name| (name, lighting(name)))
        .collect();

    let mut bench = Bench::new(extent, place);
    bench.sparse_paths = options.has("--sparse-paths");
    let reconstructs = enable_reconstruction(&mut bench.renderer);
    let reference = bench.reference(reference_frames);
    tone_mapped(&reference.mean(), extent).save_png(&images.join("reference.png"));

    let mut rows = Vec::new();
    for (name, lighting) in &lights {
        bench.lighting = *lighting;
        let mut row = |suffix, reconstruction| {
            let name = if lights.len() > 1 {
                format!("{name}-{suffix}")
            } else {
                String::from(suffix)
            };
            let row = measure(
                &mut bench,
                &name,
                reconstruction,
                frames,
                &reference,
                &images,
            );
            log::info!("{row}");
            rows.push(row);
        };
        row("raw", Reconstruction::Off);
        if reconstructs {
            row("rr", Reconstruction::default());
        }
    }

    println!(
        "{:<34} {:>6} {:>6} {:>7} {:>8} {:>8} {:>8} {:>8} {:>13} {:>7} {:>7} {:>7} {:>7} {:>6}",
        "",
        "flip",
        "flip mv",
        "noise",
        "flicker",
        "err",
        "err avg",
        "err mov",
        "bias tiles",
        "bias",
        "corr1",
        "corr8",
        "corr t1",
        "lag",
    );
    for row in &rows {
        print_row(row);
    }
    let path = report_dir().join(format!("{report}.json"));
    let figures = json!({
        "rev": rev,
        "scene": place.name(),
        "extent": extent,
        "frames": frames,
        "reference_frames": reference_frames,
        "rows": rows,
    });
    let text = serde_json::to_string_pretty(&figures).expect("report") + "\n";
    std::fs::write(&path, text).unwrap_or_else(|e| panic!("writing {}: {e}", path.display()));
    println!(
        "wrote {} and images in {}",
        path.display(),
        images.display()
    );
    drop(bench);
    device().collect_garbage();
    assert_clean();
}
