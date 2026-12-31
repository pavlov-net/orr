//! A temporal shot on the GPU ([`tests::render::shot`]): cooked and mounted as a scene is, then
//! the shipping stack and the control arm over the whole shot, and after each event that cuts or
//! resets, cold starts and as many shipping runs through it, judged against the renders of the
//! shot's states.
//!
//! Every run renders frame `f` with the stage at time code `f` and the lights its events have
//! scaled by then, and starts after a reset of the scene's lighting history on a fresh view
//! history, so no run inherits another's. The real-time runs over the whole shot render their
//! warm-up frames at frame 0's state first, as a scene's real-time runs do.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use orr::output::{Reconstruction, UpscaleMode, UpscaleQuality};
use orr::pack::layout::{CameraFrame, CameraSource};
use orr::scene::{Light, LightId, PartitionId, ResidencyStats, ViewHistoryId};
use orr::{Renderer, SceneWriter};
use test_util::denoiser::{self, Denoiser};
use tests::render::scene::Scene;
use tests::render::shot::{
    COLD_RUNS, ColdRuns, Event, Frozen, RATE, Shot, State, Trace, WINDOW, luminances,
};

use crate::scene::{
    Budget, Mode, Placed, Stage, View, check_aspect, ev100_of, fail, lighting, only_camera, output,
    residency_failed,
};

/// What ray reconstruction runs as in the shipping stack and the control arm.
pub(crate) const QUALITY: UpscaleQuality = UpscaleQuality::Fixed(UpscaleMode::Quality);
/// Frames between takes of a run's screenshots, which wait for the GPU.
const DRAIN: usize = 16;

/// What rendering a shot gave.
pub(crate) struct ShotRuns {
    pub(crate) shipping: [Trace; 2],
    pub(crate) control: [Trace; 2],
    /// The shipping stack's and the cold starts' runs over the recoveries of the events that
    /// cut or reset, [`COLD_RUNS`] each.
    pub(crate) cold: ColdRuns,
    /// Per frame, the mean luminance of its reference.
    pub(crate) reference_means: Vec<f64>,
}

/// A light an event scales, as placed and as authored, and the scale it stands at.
struct Scaled {
    name: String,
    id: LightId,
    light: Light,
    scale: f32,
}

/// The scene a shot renders, what it has set, and what its frames are judged against.
struct Placement<'a> {
    shot: &'a Shot,
    extent: [u32; 2],
    budget: Budget,
    baseline: ResidencyStats,
    scene: orr::scene::SceneId,
    partitions: &'a [PartitionId],
    /// The first camera, under `None`, and the ones events cut or travel to.
    cameras: BTreeMap<Option<String>, CameraSource>,
    lights: Vec<Scaled>,
    /// The time code the scene's pages are at.
    time: Option<u32>,
    /// The references of the shot's states, and per frame the one it is judged against.
    refs: Vec<Frozen>,
    of: Vec<usize>,
    /// Real time is exposed by frame 0's reference through every event, as an application
    /// with a fixed exposure would be.
    ev100: f32,
    rr: &'a Rr,
}

impl Placement<'_> {
    /// Sets the scene to `state`, writing only what differs from what it holds.
    fn apply(&mut self, w: &mut SceneWriter<'_>, state: &State) -> Result<(), String> {
        for l in &mut self.lights {
            let scale = state.lights.get(&l.name).copied().unwrap_or(1.0);
            if l.scale != scale {
                w.set_light(l.id, &scaled(&l.light, scale))
                    .map_err(fail("scaling a light"))?;
                l.scale = scale;
            }
        }
        if self.time != Some(state.time) {
            for &p in self.partitions {
                w.set_partition_time(p, f64::from(state.time) / RATE)
                    .map_err(fail("setting the time"))?;
            }
            self.time = Some(state.time);
        }
        Ok(())
    }

    fn camera(&self, state: &State) -> CameraSource {
        let mut camera = self.cameras[&state.camera].clone();
        if let Some((to, share)) = &state.travel {
            let to = &self.cameras[to];
            camera.position = camera.position.lerp(to.position, *share);
            camera.rotation = camera.rotation.slerp(to.rotation, *share as f32);
        }
        camera
    }

    fn reference(&self, f: u32) -> &Frozen {
        &self.refs[self.of[f as usize]]
    }

    /// The reference of the frame before `f`, where a motion has moved the scene or the view since.
    fn reference_before(&self, f: u32) -> Option<&Frozen> {
        self.shot.moved(f).then(|| self.reference(f - 1))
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
    /// Renders `shot`, the header of `scene`, with `budget` and `rr`, judged against `refs`, the
    /// references of the frames the shot lists; with the cook's seconds.
    pub(crate) fn render_shot(
        &mut self,
        (scene, shot): (&Scene, &Shot),
        refs: Vec<Frozen>,
        budget: Budget,
        rr: &Rr,
    ) -> Result<(f64, ShotRuns), String> {
        let (cook_seconds, _, runs) = self.mounted(scene, |stage, baseline, placed| {
            stage.render_shot_mounted(scene, shot, refs, budget, rr, *baseline, placed)
        })?;
        Ok((cook_seconds, runs))
    }

    #[allow(clippy::too_many_arguments)]
    fn render_shot_mounted(
        &mut self,
        scene: &Scene,
        shot: &Shot,
        refs: Vec<Frozen>,
        budget: Budget,
        rr: &Rr,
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
        let first = match &shot.camera {
            Some(name) => find(name)?,
            None => only_camera(&layout)?,
        };
        cameras.insert(None, first);
        for name in shot.events.iter().filter_map(|e| e.camera.as_ref()) {
            cameras.insert(Some(name.clone()), find(name)?);
        }
        for c in cameras.values() {
            check_aspect(c, extent)?;
            if let CameraFrame::Film { f_stop, .. } = c.frame
                && f_stop > 0.0
            {
                return Err(format!(
                    "camera {} has depth of field, which the temporal gates don't render",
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
                            scale: 1.0,
                        });
                    }
                }
            }
            Ok(())
        })?;
        if let Some(missing) = named.iter().find(|n| !lights.iter().any(|l| l.name == **n)) {
            return Err(format!("the stage has no light {missing}"));
        }
        let of = shot.reference_of()?;
        let ev100 = ev100_of(refs[of[0]].mean);
        let mut at = Placement {
            shot,
            extent,
            budget,
            baseline,
            scene: placed.scene.expect("placed"),
            partitions: &placed.partitions,
            cameras,
            lights,
            time: None,
            refs,
            of,
            ev100,
            rr,
        };

        // The real-time path pipelines compile, and what frame 0 streams lands, before any run.
        let state = shot.state(0);
        let first = at.camera(&state);
        let view = shot_view(&at, &first, false);
        self.settle(&view, Mode::RealTime, budget, None, &baseline, &mut |w| {
            at.apply(w, &state)
        })?;

        let both = |stage: &mut Self, at: &mut Placement<'_>, arm, span| {
            let [a, b] = Mode::RealTime.seeds();
            Ok::<_, String>([
                stage.real_time(at, arm, a, span)?,
                stage.real_time(at, arm, b, span)?,
            ])
        };
        let whole = (0, shot.frames);
        let shipping = both(self, &mut at, Arm::Shipping, whole)?;
        let control = both(self, &mut at, Arm::Control, whole)?;
        let mut cold = ColdRuns::default();
        if let Some(last) = shot.events.iter().rev().find(|e| e.cold()) {
            // The two whole runs first, on the mode's two seeds.
            let seeds = Mode::RealTime.many_seeds(COLD_RUNS);
            cold.shipping = shipping.to_vec();
            for &s in &seeds[2..] {
                let span = (0, last.frame + WINDOW);
                cold.shipping
                    .push(self.real_time(&mut at, Arm::Shipping, s, span)?);
            }
            for (i, e) in shot.events.iter().enumerate().filter(|(_, e)| e.cold()) {
                let span = (e.frame, e.frame + WINDOW);
                let starts = seeds
                    .iter()
                    .map(|&s| self.real_time(&mut at, Arm::Shipping, s, span))
                    .collect::<Result<_, _>>()?;
                cold.starts.insert(i, starts);
            }
        }
        Ok(ShotRuns {
            shipping,
            control,
            cold,
            reference_means: (0..shot.frames).map(|f| at.reference(f).mean).collect(),
        })
    }

    /// A real-time run of `arm` on seed `seed` over frames `span`; a run from frame 0 renders
    /// the budget's warm-up at its state first, and a later one starts cold.
    fn real_time(
        &mut self,
        at: &mut Placement<'_>,
        arm: Arm,
        seed: u32,
        span: (u32, u32),
    ) -> Result<Trace, String> {
        let history = self
            .renderer
            .create_view_history()
            .map_err(fail("view history"))?;
        at.rr.reset.store(arm == Arm::Control, Ordering::Relaxed);
        let result = self.real_time_on(at, history, seed, span);
        at.rr.reset.store(false, Ordering::Relaxed);
        self.renderer.destroy_view_history(history);
        result
    }

    fn real_time_on(
        &mut self,
        at: &mut Placement<'_>,
        history: ViewHistoryId,
        seed: u32,
        (from, to): (u32, u32),
    ) -> Result<Trace, String> {
        let lighting = lighting(Mode::RealTime, seed, at.budget, None);
        let warmup = if from == 0 { at.budget.warmup } else { 0 };
        let mut trace = Trace::new(from, at.extent[0]);
        let mut pending: Vec<(u32, u64)> = Vec::new();
        for n in 0..warmup + (to - from) {
            let f = from + n.saturating_sub(warmup);
            let measured = n >= warmup;
            let state = at.shot.state(f);
            let event = at.shot.events.iter().find(|e| e.frame == f && measured);
            let first = n == 0;
            let camera = at.camera(&state);
            let mut view = shot_view(at, &camera, measured);
            view.cut = first || event.is_some_and(Event::cut);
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
            if measured && r.busy() {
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
                    let rgb = s.rgba.as_chunks::<4>().0.iter().map(|p| [p[0], p[1], p[2]]);
                    trace.add(luminances(rgb), at.reference(f), at.reference_before(f))?;
                }
                pending.clear();
            }
        }
        Ok(trace)
    }
}

/// The view of a shot's frame from `camera`, exposed at the shot's exposure through ray
/// reconstruction, taking a screenshot where `capture`. Moving objects render without motion
/// blur, which no frozen reference has.
fn shot_view<'c>(at: &Placement<'_>, camera: &'c CameraSource, capture: bool) -> View<'c> {
    View {
        scene: at.scene,
        camera,
        extent: at.extent,
        output: orr::output::ViewOutput {
            reconstruction: Reconstruction::Upscale(QUALITY),
            ..output(at.ev100)
        },
        cut: false,
        capture,
        shutter: 0.0,
    }
}

/// The ray reconstruction the shots run: the platform's backend, wrapped so that the control arm
/// can drop its history every frame.
#[derive(Default)]
pub(crate) struct Rr {
    /// The DLSS preset NGX applied to the latest feature; `None` on a backend without presets.
    pub(crate) preset: Mutex<Option<char>>,
    /// Ray reconstruction drops its history on every frame while this is set, and nothing else
    /// does: the control arm.
    reset: AtomicBool,
}

/// NGX's id of the render tests.
#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
pub(crate) const PROJECT_ID: orr_output::dlss::Uuid =
    orr_output::dlss::Uuid::from_u128(0xa7d5_5611_a5e0_435a_ad62_11f4_3976_3c56);

/// Gives `renderer` the platform's ray reconstruction, DLSS recording the preset of each feature
/// it makes, or MetalFX on Apple; or Open Image Denoise's or ANR's where `ORR_DENOISER` asks for it;
/// or says why it has none.
pub(crate) fn reconstruct(renderer: &mut Renderer) -> Result<Arc<Rr>, String> {
    let rr = Arc::new(Rr::default());
    #[cfg(all(feature = "oidn", not(target_vendor = "apple")))]
    if denoiser::asked() == Denoiser::Oidn {
        let weights = denoiser::oidn_weights().ok_or("the weights' variable is not set")?;
        let inner = orr::output::Oidn::new(renderer.device(), &weights)
            .map_err(|e| format!("Open Image Denoise: {e}"))?;
        return controlled::give(renderer, inner, rr);
    }
    if denoiser::asked() == Denoiser::Anr {
        return cfg_select! {
            all(feature = "anr", not(target_vendor = "apple")) => {{
                let inner = orr::output::Anr::new(renderer.device())
                    .map_err(|e| format!("ANR: {e}"))?;
                controlled::give(renderer, inner, rr)
            }}
            _ => Err("orr is built without ANR".into()),
        };
    }
    cfg_select! {
        all(feature = "dlss", not(target_vendor = "apple")) => {{
            let sdk = orr::output::dlss::DlssSdk::new(renderer.device(), PROJECT_ID)
                .map_err(|e| format!("no DLSS: {e}"))?;
            let inner = dlss::Recording { sdk, rr: Arc::clone(&rr) };
            controlled::give(renderer, inner, rr)
        }}
        all(feature = "metalfx", target_vendor = "apple") => {{
            let inner = orr::output::MetalFx::new(renderer.device());
            controlled::give(renderer, inner, rr)
        }}
        _ => {{
            let _ = (renderer, rr);
            Err("orr is built without ray reconstruction".into())
        }}
    }
}

/// A backend whose features drop their history on every frame while [`Rr`]'s `reset` is set.
#[cfg(any(
    all(
        any(feature = "anr", feature = "dlss", feature = "oidn"),
        not(target_vendor = "apple")
    ),
    all(feature = "metalfx", target_vendor = "apple")
))]
mod controlled {
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use orr::Renderer;
    use orr::output::{
        Error as OutputError, GuideReads, ReconstructionBackend, ReconstructionFeature,
        ReconstructionInputs, ReconstructionMode, ReconstructionSupport, UpscaleQuality,
    };
    use orr_gpu::CommandList;

    use super::Rr;

    struct Controlled<B> {
        inner: B,
        rr: Arc<Rr>,
    }

    /// Gives `renderer` ray reconstruction by `inner`, under the control of the state it returns.
    pub(super) fn give(
        renderer: &mut Renderer,
        inner: impl ReconstructionBackend + 'static,
        rr: Arc<Rr>,
    ) -> Result<Arc<Rr>, String> {
        let on = renderer.set_reconstruction(Controlled {
            inner,
            rr: Arc::clone(&rr),
        });
        on.then_some(rr)
            .ok_or_else(|| "this device runs no ray reconstruction".to_owned())
    }

    impl<B: ReconstructionBackend> Controlled<B> {
        fn wrap(
            &self,
            inner: Result<Box<dyn ReconstructionFeature>, OutputError>,
        ) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            Ok(Box::new(ControlledFeature {
                inner: inner?,
                rr: Arc::clone(&self.rr),
            }))
        }
    }

    impl<B: ReconstructionBackend> ReconstructionBackend for Controlled<B> {
        fn support(&self) -> ReconstructionSupport {
            self.inner.support()
        }

        fn reads(&self) -> GuideReads {
            self.inner.reads()
        }

        fn feature(
            &self,
            output: [u32; 2],
            quality: UpscaleQuality,
        ) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            self.wrap(self.inner.feature(output, quality))
        }

        fn feature_at(
            &self,
            render: [u32; 2],
            output: [u32; 2],
        ) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            self.wrap(self.inner.feature_at(render, output))
        }

        fn dlaa(&self, output: [u32; 2]) -> Result<Box<dyn ReconstructionFeature>, OutputError> {
            self.wrap(self.inner.dlaa(output))
        }
    }

    struct ControlledFeature {
        inner: Box<dyn ReconstructionFeature>,
        rr: Arc<Rr>,
    }

    impl ReconstructionFeature for ControlledFeature {
        fn mode(&self) -> ReconstructionMode {
            self.inner.mode()
        }

        fn render_size(&self) -> [u32; 2] {
            self.inner.render_size()
        }

        fn output_size(&self) -> [u32; 2] {
            self.inner.output_size()
        }

        fn jitter(&self, frame: u64) -> [f32; 2] {
            self.inner.jitter(frame)
        }

        fn mip_bias(&self) -> f32 {
            self.inner.mip_bias()
        }

        fn record(
            &mut self,
            list: &mut CommandList<'_>,
            inputs: &ReconstructionInputs<'_>,
        ) -> Result<(), OutputError> {
            let reset = inputs.reset || self.rr.reset.load(Ordering::Relaxed);
            self.inner
                .record(list, &ReconstructionInputs { reset, ..*inputs })
        }
    }
}

#[cfg(all(feature = "dlss", not(target_vendor = "apple")))]
mod dlss {
    use std::sync::Arc;

    use orr::output::dlss::raw::Ngx;
    use orr::output::dlss::{DlssSdk, Mode, Quality, RayReconstruction};
    use orr::output::{
        Error as OutputError, GuideReads, ReconstructionBackend, ReconstructionFeature,
        ReconstructionSupport, UpscaleMode, UpscaleQuality,
    };

    use super::Rr;

    /// DLSS as the backend, recording the preset NGX applies to each feature it makes.
    pub(super) struct Recording {
        pub(super) sdk: DlssSdk,
        pub(super) rr: Arc<Rr>,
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
            *self.rr.preset.lock().unwrap() = made.applied_preset(&Ngx::take_log());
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
