//! A temporal shot on the GPU ([`tests::render::shot`]): cooked and mounted as a scene is, then
//! the shipping stack and the control arm over the whole shot, and a cold start after each event
//! that cuts or resets, judged against the renders of the shot's states.
//!
//! Every run renders frame `f` with the stage at time code `f` and the lights its events have
//! scaled by then, and starts after a reset of the scene's lighting history on a fresh view
//! history, so no run inherits another's. The real-time runs render their warm-up frames at
//! frame 0's state first, as a scene's real-time runs do.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use orr::orr_pack::layout::{CameraFrame, CameraSource};
use orr::{
    Light, LightId, PackSource, PartitionId, Reconstruction, Renderer, ResidencyStats, SceneWriter,
    UpscaleMode, UpscaleQuality, ViewHistoryId,
};
use orr_color::luminance;
use tests::render::image::Image;
use tests::render::scene::Scene;
use tests::render::shot::{Frozen, Shot, State, Trace, WINDOW};

use crate::scene::{
    Budget, Mode, Placed, Stage, View, busy, check_aspect, cook, exposure, fail, lighting, output,
    residency_failed,
};

/// What ray reconstruction runs as in the shipping stack and the control arm.
pub(crate) const QUALITY: UpscaleQuality = UpscaleQuality::Fixed(UpscaleMode::Quality);
/// Frames between takes of a run's screenshots, which wait for the GPU.
const DRAIN: usize = 16;

/// What rendering a shot gave.
pub(crate) struct ShotRuns {
    pub(crate) cook_seconds: f64,
    pub(crate) shipping: [Trace; 2],
    pub(crate) control: [Trace; 2],
    /// By event, two cold starts' runs over its first [`WINDOW`] frames.
    pub(crate) cold: BTreeMap<usize, [Trace; 2]>,
    /// Per frame, the mean luminance of its reference.
    pub(crate) reference_means: Vec<f64>,
}

/// A light an event scales, as placed and as authored.
struct Scaled {
    name: String,
    id: LightId,
    light: Light,
}

/// The scene a shot renders, and what it has set.
struct Placement<'a> {
    shot: &'a Shot,
    extent: [u32; 2],
    budget: Budget,
    baseline: ResidencyStats,
    scene: orr::SceneId,
    partitions: Vec<PartitionId>,
    /// The first camera, under `None`, and the ones events cut to.
    cameras: BTreeMap<Option<String>, CameraSource>,
    lights: Vec<Scaled>,
    /// The scales the scene's lights stand at, and the time code its pages are at.
    scales: BTreeMap<String, f32>,
    time: Option<u32>,
}

impl Placement<'_> {
    /// Sets the scene to `state`, writing only what differs from what it holds.
    fn apply(&mut self, w: &mut SceneWriter<'_>, state: &State) -> Result<(), String> {
        for l in &self.lights {
            let scale = state.lights.get(&l.name).copied().unwrap_or(1.0);
            if self.scales.get(&l.name).copied().unwrap_or(1.0) != scale {
                w.set_light(l.id, &scaled(&l.light, scale))
                    .map_err(fail("scaling a light"))?;
            }
        }
        // The copies of one light share its name and scale; set it once they all have.
        for l in &self.lights {
            let scale = state.lights.get(&l.name).copied().unwrap_or(1.0);
            self.scales.insert(l.name.clone(), scale);
        }
        if self.time != Some(state.time) {
            for &p in &self.partitions {
                w.set_partition_time(p, f64::from(state.time) / 60.0)
                    .map_err(fail("setting the time"))?;
            }
            self.time = Some(state.time);
        }
        Ok(())
    }

    fn camera(&self, state: &State) -> &CameraSource {
        &self.cameras[&state.camera]
    }
}

/// `light` with its emission `k` times as strong.
fn scaled(light: &Light, k: f32) -> Light {
    let mut l = *light;
    match &mut l {
        Light::Directional(d) => d.illuminance *= k,
        Light::Point { intensity, .. } | Light::Sphere { intensity, .. } => *intensity *= k,
        Light::Rect { luminance, .. } => *luminance *= k,
    }
    l
}

/// Which real-time run.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arm {
    /// Ray reconstruction with its history.
    Shipping,
    /// Ray reconstruction that drops its history every frame.
    Control,
}

impl Stage {
    /// Renders `shot`, the header of `scene`, with `budget`, judged against `states`, the halves
    /// of the render of each frame the shot lists.
    pub(crate) fn render_shot(
        &mut self,
        scene: &Scene,
        shot: &Shot,
        states: &[[Image; 2]],
        budget: Budget,
        cache: &std::path::Path,
    ) -> Result<ShotRuns, String> {
        let started = std::time::Instant::now();
        let (pack, _) = cook(scene, cache)?;
        let cook_seconds = started.elapsed().as_secs_f64();
        let baseline = *self.renderer.residency();
        let mount = self.renderer.mount(PackSource::Memory(pack));
        let mut placed = Placed {
            mount,
            scene: None,
            partitions: Vec::new(),
        };
        let result = self.render_shot_mounted(scene, shot, states, budget, baseline, &mut placed);
        let freed = self.free(placed);
        let runs = result?;
        freed?;
        Ok(ShotRuns {
            cook_seconds,
            ..runs
        })
    }

    fn render_shot_mounted(
        &mut self,
        scene: &Scene,
        shot: &Shot,
        states: &[[Image; 2]],
        budget: Budget,
        baseline: ResidencyStats,
        placed: &mut Placed,
    ) -> Result<ShotRuns, String> {
        let layout = self.layout(placed)?;
        let extent = scene.header.extent;
        let all: Vec<&CameraSource> = layout.partitions.iter().flat_map(|p| &p.cameras).collect();
        let find = |name: &str| {
            all.iter()
                .find(|c| c.name == name)
                .map(|c| (*c).clone())
                .ok_or_else(|| format!("the stage has no camera {name}"))
        };
        let mut cameras = BTreeMap::new();
        cameras.insert(
            None,
            match &shot.camera {
                Some(name) => find(name)?,
                None => match all.as_slice() {
                    [c] => (*c).clone(),
                    _ => return Err("a stage of several cameras needs the shot's camera".into()),
                },
            },
        );
        for name in shot.events.iter().filter_map(|e| e.camera.as_ref()) {
            cameras.insert(Some(name.clone()), find(name)?);
        }
        for c in cameras.values() {
            check_aspect(c, extent)?;
            if let CameraFrame::Film { f_stop, .. } = c.frame
                && f_stop > 0.0
            {
                return Err(format!(
                    "camera {} has depth of field, which real time doesn't render",
                    c.name
                ));
            }
        }
        let named: Vec<&str> = shot
            .events
            .iter()
            .filter_map(|e| e.light.as_ref().map(|(l, _)| l.as_str()))
            .collect();
        let mut lights = Vec::new();
        self.place(&layout, placed, |w, partitions| {
            for (p, &id) in layout.partitions.iter().zip(partitions) {
                let ids = w.partition_lights(id).map_err(fail("partition lights"))?;
                for (l, id) in p.lights.iter().zip(ids) {
                    if named.contains(&l.name.as_str()) {
                        lights.push(Scaled {
                            name: l.name.clone(),
                            id,
                            light: l.light,
                        });
                    }
                }
            }
            Ok(())
        })?;
        if let Some(missing) = named.iter().find(|n| !lights.iter().any(|l| l.name == **n)) {
            return Err(format!("the stage has no light {missing}"));
        }
        let mut at = Placement {
            shot,
            extent,
            budget,
            baseline,
            scene: placed.scene.expect("placed"),
            partitions: placed.partitions.clone(),
            cameras,
            lights,
            scales: BTreeMap::new(),
            time: None,
        };

        let of = shot.reference_of()?;
        let refs: Vec<Frozen> = states.iter().map(|[a, b]| Frozen::new([a, b])).collect();
        let reference_means = of.iter().map(|&r| refs[r].mean).collect();
        // Real time is exposed by frame 0's reference through every event, as an application
        // with a fixed exposure would be.
        let [a, b] = &states[of[0]];
        let ev100 = exposure(&Image::mean(&[a, b]), extent);
        let lookup = |f: u32| &refs[of[f as usize]];

        // The real-time path pipelines compile, and what frame 0 streams lands, before any run.
        let state = shot.state(0);
        let first = at.camera(&state).clone();
        let view = shot_view(&at, &first, rr(ev100), false);
        let baseline = at.baseline;
        self.settle(&view, Mode::RealTime, budget, None, &baseline, &mut |w| {
            at.apply(w, &state)
        })?;

        let both = |stage: &mut Self, arm, at: &mut Placement<'_>| -> Result<[Trace; 2], String> {
            let [a, b] = Mode::RealTime.seeds();
            Ok([
                stage.real_time(at, arm, a, ev100, (0, shot.frames), true, &lookup)?,
                stage.real_time(at, arm, b, ev100, (0, shot.frames), true, &lookup)?,
            ])
        };
        let shipping = both(self, Arm::Shipping, &mut at)?;
        let control = both(self, Arm::Control, &mut at)?;
        let mut cold = BTreeMap::new();
        for (i, e) in shot.events.iter().enumerate().filter(|(_, e)| e.cold()) {
            let span = (e.frame, e.frame + WINDOW);
            let mut runs = Vec::new();
            for seed in Mode::RealTime.seeds() {
                runs.push(self.real_time(
                    &mut at,
                    Arm::Shipping,
                    seed,
                    ev100,
                    span,
                    false,
                    &lookup,
                )?);
            }
            let [a, b] = runs.try_into().map_err(|_| "two cold starts")?;
            cold.insert(i, [a, b]);
        }
        Ok(ShotRuns {
            cook_seconds: 0.0,
            shipping,
            control,
            cold,
            reference_means,
        })
    }

    /// A real-time run of `arm` on seed `seed` over frames `span`, after the budget's warm-up
    /// at the first frame's state where `warm`.
    #[allow(clippy::too_many_arguments)]
    fn real_time<'r>(
        &mut self,
        at: &mut Placement<'_>,
        arm: Arm,
        seed: u32,
        ev100: f32,
        span: (u32, u32),
        warm: bool,
        reference: &dyn Fn(u32) -> &'r Frozen,
    ) -> Result<Trace, String> {
        let history = self
            .renderer
            .create_view_history()
            .map_err(fail("view history"))?;
        let result = self.real_time_on(at, history, arm, seed, ev100, span, warm, reference);
        self.renderer.destroy_view_history(history);
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn real_time_on<'r>(
        &mut self,
        at: &mut Placement<'_>,
        history: ViewHistoryId,
        arm: Arm,
        seed: u32,
        ev100: f32,
        (from, to): (u32, u32),
        warm: bool,
        reference: &dyn Fn(u32) -> &'r Frozen,
    ) -> Result<Trace, String> {
        let lighting = lighting(Mode::RealTime, seed, at.budget, None);
        let out = rr(ev100);
        let warmup = if warm { at.budget.warmup } else { 0 };
        let mut trace = Trace::new(from, at.extent[0]);
        let mut pending: Vec<(u32, u64)> = Vec::new();
        for n in 0..warmup + (to - from) {
            let f = from + n.saturating_sub(warmup);
            let measured = n >= warmup;
            let state = at.shot.state(f);
            let event = at.shot.events.iter().find(|e| e.frame == f && measured);
            let first = n == 0;
            let camera = at.camera(&state).clone();
            let mut view = shot_view(at, &camera, out.clone(), measured);
            view.cut = first || event.is_some_and(|e| e.camera.is_some());
            view.reconstruction_reset = arm == Arm::Control;
            let reset = first || event.is_some_and(|e| e.reset);
            let rendered = self.frame(
                &view,
                history,
                &lighting,
                None,
                None,
                reset,
                false,
                &mut |w| at.apply(w, &state),
            )?;
            if !rendered.exact_paths {
                return Err("a frame ran path pipelines that hold more than it asked for".into());
            }
            if !rendered.reconstruction {
                return Err("ray reconstruction didn't run".into());
            }
            let r = self.renderer.residency();
            residency_failed(r, &at.baseline)?;
            if measured && busy(r) {
                return Err(format!("frame {f} was still loading"));
            }
            if measured {
                pending.push((f, rendered.id));
            }
            if pending.len() == DRAIN || (n + 1 == warmup + (to - from) && !pending.is_empty()) {
                self.wait(Duration::from_secs(30))?;
                let last = pending.last().expect("pending").1;
                let shots = self.renderer.screenshots(history, last);
                if shots.len() != pending.len() {
                    return Err(format!(
                        "{} screenshots for {} frames",
                        shots.len(),
                        pending.len()
                    ));
                }
                for (s, &(f, id)) in shots.into_iter().zip(&pending) {
                    if s.frame != id || s.size != at.extent {
                        return Err(format!(
                            "frame {f}'s screenshot is of another frame or size"
                        ));
                    }
                    let y = s
                        .rgba
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|p| luminance([p[0], p[1], p[2]].map(f64::from)) as f32)
                        .collect();
                    trace.add(y, reference(f))?;
                }
                pending.clear();
            }
        }
        Ok(trace)
    }
}

/// The output of the real-time runs: exposed at `ev100`, through ray reconstruction.
fn rr(ev100: f32) -> orr::ViewOutput {
    orr::ViewOutput {
        reconstruction: Reconstruction::Upscale(QUALITY),
        ..output(ev100)
    }
}

/// The view of a shot's frame from `camera`, taking a screenshot where `capture`. Moving
/// objects render without motion blur, which no frozen reference has.
fn shot_view<'c>(
    at: &Placement<'_>,
    camera: &'c CameraSource,
    output: orr::ViewOutput,
    capture: bool,
) -> View<'c> {
    View {
        scene: at.scene,
        camera,
        extent: at.extent,
        output,
        cut: false,
        reconstruction_reset: false,
        capture,
        shutter: 0.0,
    }
}

/// The DLSS preset NGX applied to the shots' latest ray reconstruction feature; `None` on a
/// backend without presets.
pub(crate) type Preset = Arc<Mutex<Option<char>>>;

/// NGX's id of the render tests.
#[cfg(dlss)]
pub(crate) const PROJECT_ID: orr_output::orr_dlss::Uuid =
    orr_output::orr_dlss::Uuid::from_u128(0xa7d5_5611_a5e0_435a_ad62_11f4_3976_3c56);

/// Gives `renderer` the platform's ray reconstruction, DLSS recording the preset of each feature
/// it makes, or MetalFX on Apple; or says why it has none.
pub(crate) fn reconstruct(renderer: &mut Renderer) -> Result<Preset, String> {
    let none = || "this device runs no ray reconstruction".to_owned();
    cfg_select! {
        dlss => {{
            let preset = Preset::default();
            let sdk = orr::DlssSdk::new(renderer.device(), PROJECT_ID)
                .map_err(|e| format!("no DLSS: {e}"))?;
            let on = renderer.set_reconstruction(dlss::Recording {
                sdk,
                preset: Arc::clone(&preset),
            });
            on.then_some(preset).ok_or_else(none)
        }}
        metalfx => {{
            let on = renderer.set_reconstruction(orr::MetalFx::new(renderer.device()));
            on.then_some(Preset::default()).ok_or_else(none)
        }}
        _ => {{
            let _ = (renderer, none);
            Err("orr is built without ray reconstruction".into())
        }}
    }
}

#[cfg(dlss)]
mod dlss {
    use orr::orr_output::orr_dlss::raw::Ngx;
    use orr::orr_output::orr_dlss::{Mode, Quality, RayReconstruction};
    use orr::{
        DlssSdk, GuideReads, OutputError, ReconstructionBackend, ReconstructionFeature,
        ReconstructionSupport, UpscaleMode, UpscaleQuality,
    };

    use super::Preset;

    /// DLSS as the backend, recording the preset NGX applies to each feature it makes.
    pub(super) struct Recording {
        pub(super) sdk: DlssSdk,
        pub(super) preset: Preset,
    }

    impl ReconstructionBackend for Recording {
        fn support(&self) -> ReconstructionSupport {
            ReconstructionBackend::support(&self.sdk)
        }

        fn reads(&self) -> GuideReads {
            self.sdk.reads()
        }

        fn feature(
            &self,
            output: [u32; 2],
            quality: UpscaleQuality,
        ) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            let quality = match quality {
                UpscaleQuality::Auto => Quality::Auto,
                UpscaleQuality::Fixed(m) => Quality::Fixed(match m {
                    UpscaleMode::Quality => Mode::Quality,
                    UpscaleMode::Balanced => Mode::Balanced,
                    UpscaleMode::Performance => Mode::Performance,
                    UpscaleMode::UltraPerformance => Mode::UltraPerformance,
                }),
            };
            Ngx::take_log();
            let made = RayReconstruction::new(&self.sdk, output, quality, None)?;
            *self.preset.lock().unwrap() = made.applied_preset(&Ngx::take_log());
            Ok(Box::new(made))
        }

        fn feature_at(
            &self,
            render: [u32; 2],
            output: [u32; 2],
        ) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            self.sdk.feature_at(render, output)
        }

        fn dlaa(&self, output: [u32; 2]) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            self.sdk.dlaa(output)
        }
    }
}
