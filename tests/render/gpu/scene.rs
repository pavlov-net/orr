//! One scene on the GPU: cooked to memory, mounted, settled, rendered twice in each mode, and
//! its scene and mount freed again.

use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::orr_gpu::{Device, QueueKind, TimelinePoint};
use orr::orr_pack::layout::{CameraFrame, CameraSource};
use orr::orr_pack::{AssetId, Target, names};
use orr::{
    AccumulatedImage, Accumulator, Exposure, FrameDesc, FrameTime, HookPass, InstanceFlags, Lens,
    LitView, LoadState, MountId, PackSource, PartitionRef, Projection, Reconstruction,
    ReferenceSettings, Renderer, ResidencyStats, SceneDesc, SceneId, SceneLightingSettings,
    TextureFilter, ThinLens, ViewHistoryId, ViewHooks, ViewLighting, ViewOutput, ViewTarget,
};
use orr_cook::{ArchiveSpec, AssetSpec, CookOptions, Manifest, Source, UsdSettings};
use tests::render::gates::luminance;
use tests::render::image::Image;
use tests::render::scene::Scene;

/// How long a run renders.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Budget {
    /// Frames in each run's mean.
    pub(crate) frames: u32,
    /// Frames a real-time run renders before its mean starts, while its caches and histories
    /// fill.
    pub(crate) warmup: u32,
    /// Whether views ask for path pipelines made for their scene, as an application's do.
    pub(crate) specialize: bool,
    /// How long one scene may take before the watchdog stops the run.
    pub(crate) deadline: Duration,
}

pub(crate) const QUICK: Budget = Budget {
    frames: 64,
    warmup: 64,
    specialize: false,
    deadline: Duration::from_secs(600),
};

pub(crate) const COMPLETE: Budget = Budget {
    frames: 1024,
    warmup: 64,
    specialize: true,
    deadline: Duration::from_secs(1800),
};

/// The ray depth of reference mode, as the Karma oracle's.
const REFERENCE_DEPTH: u32 = 64;
/// Consecutive frames with nothing loading before a mode counts as settled.
const SETTLED_FRAMES: u32 = 8;
/// Frames a scene may take to settle.
const SETTLE_LIMIT: u32 = 4000;
/// The name of the one asset each scene cooks to.
const ASSET: &str = "scene";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Reference,
    RealTime,
}

impl Mode {
    pub(crate) const ALL: [Mode; 2] = [Mode::Reference, Mode::RealTime];

    /// The two runs' seeds, disjoint across modes so no run repeats another's samples.
    fn seeds(self) -> [u32; 2] {
        match self {
            Mode::Reference => [0, 1],
            Mode::RealTime => [2, 3],
        }
    }
}

/// What a mode rendered: each run's mean, the path pipeline mask it asked for, and its time.
pub(crate) struct ModeRuns {
    pub(crate) runs: [Image; 2],
    pub(crate) mask: u64,
    /// Wall time per frame over both runs.
    pub(crate) ms_per_frame: f64,
}

/// What rendering a scene gave.
pub(crate) struct Rendered {
    pub(crate) cook_seconds: f64,
    /// Frames each mode took to settle, by [`Mode::ALL`] order.
    pub(crate) settle_frames: [u32; 2],
    /// By [`Mode::ALL`] order; `None` for a mode the scene can't render.
    pub(crate) modes: [Option<ModeRuns>; 2],
    /// Why a mode was left out.
    pub(crate) skipped: Vec<String>,
}

/// The renderer and what it renders scenes with, for the whole run.
pub(crate) struct Stage {
    pub(crate) gpu: &'static Device,
    pub(crate) renderer: Renderer,
    pub(crate) frames_in_flight: u32,
    /// Frames begun so far, which set each frame's time.
    clock: u64,
    last: Option<TimelinePoint>,
}

impl Stage {
    pub(crate) fn new(gpu: &'static Device, renderer: Renderer, frames_in_flight: u32) -> Self {
        Self {
            gpu,
            renderer,
            frames_in_flight,
            clock: 0,
            last: None,
        }
    }

    fn tick(&mut self) -> FrameTime {
        self.clock += 1;
        FrameTime {
            absolute: self.clock as f64 / 60.0,
            delta: 1.0 / 60.0,
        }
    }

    /// Runs a frame that renders no view.
    fn empty_frame(&mut self, scenes: &[SceneId]) -> Result<(), String> {
        let time = self.tick();
        let f = self
            .renderer
            .begin_frame(FrameDesc {
                time,
                scenes,
                display: None,
            })
            .map_err(fail("begin frame"))?;
        self.last = Some(f.end().map_err(fail("end frame"))?);
        Ok(())
    }

    /// Waits for every frame submitted so far.
    pub(crate) fn wait(&self, timeout: Duration) -> Result<(), String> {
        let Some(point) = self.last else {
            return Ok(());
        };
        self.gpu
            .queue(QueueKind::Render)
            .ok_or("no render queue")?
            .wait(point, timeout)
            .map_err(fail("waiting for the GPU"))
    }

    /// Renders `scene` in both modes with `budget`.
    pub(crate) fn render(
        &mut self,
        scene: &Scene,
        budget: Budget,
        cache: &Path,
    ) -> Result<Rendered, String> {
        let started = Instant::now();
        let pack = cook(scene, cache)?;
        let cook_seconds = started.elapsed().as_secs_f64();
        let baseline = *self.renderer.residency();
        let mount = self.renderer.mount(PackSource::Memory(pack));
        let mut placed = Placed { mount, scene: None };
        let result = self.render_mounted(scene, budget, &baseline, &mut placed);
        let freed = self.free(placed);
        let (settle_frames, modes, skipped) = result?;
        freed?;
        Ok(Rendered {
            cook_seconds,
            settle_frames,
            modes,
            skipped,
        })
    }

    #[allow(clippy::type_complexity)]
    fn render_mounted(
        &mut self,
        scene: &Scene,
        budget: Budget,
        baseline: &ResidencyStats,
        placed: &mut Placed,
    ) -> Result<([u32; 2], [Option<ModeRuns>; 2], Vec<String>), String> {
        // Mounting lands within the frames it runs.
        let started = Instant::now();
        loop {
            match self.renderer.mount_state(placed.mount) {
                LoadState::Ready => break,
                LoadState::Failed(e) => return Err(format!("mounting failed: {e}")),
                LoadState::Pending => {}
            }
            if started.elapsed() > Duration::from_secs(60) {
                return Err("the mount stayed pending for a minute".into());
            }
            self.empty_frame(&[])?;
        }
        let layout = self
            .renderer
            .layout(placed.mount, AssetId::from_name(&names::layout(ASSET)))
            .map_err(fail("the scene's layout"))?;
        // Posed models and pages need poses the harness has none of; Karma renders them.
        if layout
            .partitions
            .iter()
            .any(|p| !p.posed.is_empty() || !p.posed_pages.is_empty())
        {
            return Err(
                "the stage has skinned or skeletal content, which the harness can't pose".into(),
            );
        }
        let camera = only_camera(&layout)?;
        let extent = scene.header.extent;
        if let Some(aspect) = camera.frame.aspect() {
            let wanted = extent[0] as f32 / extent[1] as f32;
            if (aspect / wanted - 1.0).abs() > 1e-3 {
                return Err(format!(
                    "camera {} has aspect {aspect}, the extent {extent:?} {wanted}",
                    camera.name
                ));
            }
        }
        let thin_lens = match camera.frame {
            CameraFrame::Film {
                focal_length,
                f_stop,
                focus_distance,
                ..
            } if f_stop > 0.0 => Some(ThinLens {
                aperture_radius: focal_length / (2.0 * f_stop),
                focus_distance,
            }),
            _ => None,
        };

        let id = self
            .renderer
            .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
            .map_err(fail("creating the scene"))?;
        placed.scene = Some(id);
        let time = self.tick();
        let listed = [id];
        let f = self
            .renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: None,
            })
            .map_err(fail("begin frame"))?;
        {
            let mut w = f.scene(id).map_err(fail("scene writer"))?;
            for partition in 0..layout.partitions.len() {
                w.add_partition(&PartitionRef {
                    layout: &layout,
                    partition,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: 1.0e6,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .map_err(fail("placing a partition"))?;
            }
        }
        self.last = Some(f.end().map_err(fail("end frame"))?);

        // Reference mode writes f32 radiance, so its exposure changes nothing. Real time writes
        // half floats, exposed by the reference mean so that they keep their precision.
        let mut view = View {
            scene: id,
            camera: &camera,
            extent,
            output: output(0.0),
        };
        let mut settle_frames = [0; 2];
        let mut modes: [Option<ModeRuns>; 2] = [None, None];
        let mut skipped = Vec::new();
        for (i, mode) in Mode::ALL.into_iter().enumerate() {
            if mode == Mode::RealTime {
                if thin_lens.is_some() {
                    skipped.push("depth of field has no real-time gate yet".into());
                    continue;
                }
                let reference = modes[0].as_ref().expect("reference mode renders first");
                let [a, b] = &reference.runs;
                let y = luminance(tests::render::gates::mean_over(
                    &Image::mean(&[a, b]),
                    [0, 0, extent[0], extent[1]],
                ));
                // EV100 that maps the mean to mid gray: L S / K, S = 100, K = 12.5.
                view.output = output(if y > 0.0 {
                    (y * 8.0).log2() as f32
                } else {
                    0.0
                });
            }
            settle_frames[i] = self.settle(&view, mode, budget, thin_lens, baseline)?;
            modes[i] = Some(self.run_mode(&view, mode, budget, thin_lens, baseline)?);
        }
        Ok((settle_frames, modes, skipped))
    }

    /// Renders `mode`'s frames until nothing loads for [`SETTLED_FRAMES`] in a row, so its path
    /// pipelines have compiled and what it streams is in; returns the frames it took.
    fn settle(
        &mut self,
        view: &View<'_>,
        mode: Mode,
        budget: Budget,
        lens: Option<ThinLens>,
        baseline: &ResidencyStats,
    ) -> Result<u32, String> {
        let history = self
            .renderer
            .create_view_history()
            .map_err(fail("view history"))?;
        let lighting = lighting(mode, mode.seeds()[0], budget, lens);
        let mut quiet = 0;
        let mut frames = 0;
        let result = loop {
            if frames == SETTLE_LIMIT {
                break Err(format!("still loading after {SETTLE_LIMIT} frames"));
            }
            frames += 1;
            if let Err(e) = self.frame(view, history, &lighting, None, false, false) {
                break Err(e);
            }
            let r = self.renderer.residency();
            if let Err(e) = residency_failed(r, baseline) {
                break Err(e);
            }
            if !busy(r) {
                quiet += 1;
                if quiet == SETTLED_FRAMES {
                    break Ok(frames);
                }
            } else {
                quiet = 0;
            }
        };
        self.renderer.destroy_view_history(history);
        result
    }

    /// Two runs of `mode`, each on a fresh view history after a reset of the scene's lighting
    /// history. A run's time is that of the frames in its mean.
    fn run_mode(
        &mut self,
        view: &View<'_>,
        mode: Mode,
        budget: Budget,
        lens: Option<ThinLens>,
        baseline: &ResidencyStats,
    ) -> Result<ModeRuns, String> {
        let skip = match mode {
            Mode::Reference => 0,
            Mode::RealTime => budget.warmup,
        };
        let total = skip + budget.frames;
        let mut timed = Duration::ZERO;
        let mut mask = None;
        let mut runs = Vec::new();
        for seed in mode.seeds() {
            let lighting = lighting(mode, seed, budget, lens);
            let history = self
                .renderer
                .create_view_history()
                .map_err(fail("view history"))?;
            let run = self.run(view, history, &lighting, skip, total, &mut mask, baseline);
            self.renderer.destroy_view_history(history);
            let (image, took) = run?;
            runs.push(image);
            timed += took;
        }
        let ms_per_frame = timed.as_secs_f64() * 1000.0 / f64::from(2 * budget.frames);
        let [a, b] = runs.try_into().map_err(|_| "two runs")?;
        Ok(ModeRuns {
            runs: [a, b],
            mask: mask.unwrap_or_default(),
            ms_per_frame,
        })
    }

    /// One run: `total` frames, the mean of those after the first `skip`, and how long those
    /// took. Nothing may load while the mean sums.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        view: &View<'_>,
        history: ViewHistoryId,
        lighting: &ViewLighting,
        skip: u32,
        total: u32,
        mask: &mut Option<u64>,
        baseline: &ResidencyStats,
    ) -> Result<(Image, Duration), String> {
        let mut accumulator = Accumulator::new(
            self.gpu,
            self.frames_in_flight,
            skip,
            AccumulatedImage::Frame,
        )
        .map_err(fail("accumulator"))?;
        let mut last = 0;
        let mut summing = None;
        for n in 0..total {
            if n == skip {
                summing = Some((Instant::now(), self.renderer.residency().landed));
            }
            let capture = n + 1 == total;
            let want_mask = mask.is_none();
            let rendered = self.frame(
                view,
                history,
                lighting,
                Some((&mut accumulator, capture)),
                n == 0,
                want_mask,
            )?;
            if !rendered.exact_paths {
                return Err("a frame ran path pipelines that hold more than it asked for".into());
            }
            if rendered.reconstruction {
                return Err("ray reconstruction ran with reconstruction off".into());
            }
            if let Some(m) = rendered.mask {
                *mask = Some(m);
            }
            let r = self.renderer.residency();
            residency_failed(r, baseline)?;
            if n >= skip && busy(r) {
                return Err(format!("frame {n} of a run was still loading"));
            }
            last = rendered.id;
        }
        self.wait(Duration::from_secs(30))?;
        let (since, landed) = summing.expect("a run sums frames");
        let took = since.elapsed();
        if self.renderer.residency().landed != landed {
            return Err("a load landed while the mean summed".into());
        }
        let shot = accumulator
            .take(last)
            .pop()
            .ok_or("the last frame captured nothing")?;
        if shot.frames != total - skip {
            return Err(format!(
                "the mean holds {} frames, not {}",
                shot.frames,
                total - skip
            ));
        }
        Ok((
            Image {
                size: shot.size,
                rgb: shot.mean,
            },
            took,
        ))
    }

    /// One frame rendering `view`.
    fn frame(
        &mut self,
        view: &View<'_>,
        history: ViewHistoryId,
        lighting: &ViewLighting,
        accumulate: Option<(&mut Accumulator, bool)>,
        reset: bool,
        want_mask: bool,
    ) -> Result<FrameOut, String> {
        let time = self.tick();
        let scenes = [view.scene];
        let mut f = self
            .renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &scenes,
                display: None,
            })
            .map_err(fail("begin frame"))?;
        let id = f.id();
        {
            let mut w = f.scene(view.scene).map_err(fail("scene writer"))?;
            w.set_focus(view.camera.position);
            if reset {
                w.reset_lighting_history();
            }
        }
        let lit = view.lit(history);
        f.prepare_view(&lit, lighting, &view.output)
            .map_err(fail("prepare view"))?;
        f.update_scenes(&mut |_| {})
            .map_err(fail("update scenes"))?;
        let mask = if want_mask {
            Some(
                f.path_mask(&lit, lighting, &view.output, false)
                    .map_err(fail("path mask"))?,
            )
        } else {
            None
        };
        let mut hook = match accumulate {
            Some((a, capture)) => Some(
                a.hook(id, view.extent, capture)
                    .map_err(fail("accumulate hook"))?,
            ),
            None => None,
        };
        let mut hooks = ViewHooks {
            scene_referred: hook
                .as_mut()
                .map(|h| h as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        let rendered = f
            .render_view(&lit, lighting, &view.output, &mut hooks)
            .map_err(fail("render view"))?;
        self.last = Some(f.end().map_err(fail("end frame"))?);
        Ok(FrameOut {
            id,
            exact_paths: rendered.exact_paths,
            reconstruction: rendered.reconstruction.is_some(),
            mask,
        })
    }

    /// Destroys the scene and unmounts its pack, then runs frames until their memory is freed.
    fn free(&mut self, placed: Placed) -> Result<(), String> {
        if let Some(s) = placed.scene {
            self.renderer.destroy_scene(s);
        }
        self.renderer.unmount(placed.mount);
        for _ in 0..=self.frames_in_flight {
            self.empty_frame(&[])?;
        }
        self.wait(Duration::from_secs(30))?;
        self.gpu.collect_garbage();
        Ok(())
    }
}

/// What a scene has placed, to free whatever happens.
struct Placed {
    mount: MountId,
    scene: Option<SceneId>,
}

struct FrameOut {
    id: u64,
    exact_paths: bool,
    reconstruction: bool,
    mask: Option<u64>,
}

/// The scene's view: its camera at the header's extent.
struct View<'a> {
    scene: SceneId,
    camera: &'a CameraSource,
    extent: [u32; 2],
    output: ViewOutput,
}

impl View<'_> {
    fn lit(&self, history: ViewHistoryId) -> LitView<'static> {
        LitView {
            scene: self.scene,
            history,
            position: self.camera.position,
            rotation: self.camera.rotation,
            projection: Projection {
                fov_y: self.camera.frame.fov_y(),
                near: self.camera.near,
            },
            // Glare runs after the hook that takes the mean; nothing else in the lens is on.
            lens: Lens {
                glare: None,
                ..Lens::default()
            },
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: None,
            texture_filter: TextureFilter::Hardware,
            target: ViewTarget::Radiance {
                extent: self.extent,
            },
        }
    }
}

fn lighting(mode: Mode, seed: u32, budget: Budget, lens: Option<ThinLens>) -> ViewLighting {
    let base = ViewLighting {
        seed,
        specialize: budget.specialize,
        ..ViewLighting::default()
    };
    match mode {
        Mode::Reference => ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings {
                lens,
                ..ReferenceSettings::default()
            }),
            ..base
        },
        Mode::RealTime => base,
    }
}

/// Whether anything is loading or waits to: loads sent, units in flight, requests dropped or
/// held back, texture feedback lost.
fn busy(r: &ResidencyStats) -> bool {
    r.loads + r.unserved() + r.texture_feedback_lost > 0
        || r.classes.iter().any(|c| c.loading_bytes > 0)
}

/// Whether anything failed to load since the scene's mount, whose counts `baseline` held.
fn residency_failed(r: &ResidencyStats, baseline: &ResidencyStats) -> Result<(), String> {
    let grew = |now: u32, then: u32| now.saturating_sub(then);
    let failed = grew(r.failed, baseline.failed);
    let cuts = grew(r.failed_cuts, baseline.failed_cuts);
    let memory = grew(r.out_of_memory, baseline.out_of_memory);
    if failed + cuts + memory + r.pages_over_budget > 0 {
        return Err(format!(
            "loading failed: {failed} units, {cuts} cuts, {memory} for memory, {} pages over \
             budget",
            r.pages_over_budget
        ));
    }
    Ok(())
}

/// The stage's camera, which must be its only one.
fn only_camera(layout: &orr::Layout) -> Result<CameraSource, String> {
    let cameras: Vec<&CameraSource> = layout.partitions.iter().flat_map(|p| &p.cameras).collect();
    match cameras.as_slice() {
        [c] => Ok((*c).clone()),
        _ => Err(format!(
            "the stage needs one camera, and has {:?}",
            cameras.iter().map(|c| c.name.as_str()).collect::<Vec<_>>()
        )),
    }
}

/// The output of a view exposed at `ev100`, without reconstruction.
fn output(ev100: f32) -> ViewOutput {
    ViewOutput {
        exposure: Exposure::Manual { ev100 },
        reconstruction: Reconstruction::Off,
        ..ViewOutput::default()
    }
}

/// Cooks the scene's stage to a pack in memory. A cook warning fails the scene, since the
/// scene then renders something other than what its oracle did.
fn cook(scene: &Scene, cache: &Path) -> Result<Arc<[u8]>, String> {
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: ASSET.into(),
                source: Source::Usd {
                    path: scene.file.clone(),
                    settings: UsdSettings::default(),
                },
            }],
        )],
    };
    let options = CookOptions {
        cache: Some(cache.to_owned()),
        ..CookOptions::default()
    };
    let mut cooked = orr_cook::cook(&manifest, &options).map_err(fail("cooking"))?;
    let warnings: Vec<&String> = cooked
        .report
        .assets
        .iter()
        .flat_map(|a| &a.warnings)
        .collect();
    if !warnings.is_empty() {
        return Err(format!("the cook warned: {warnings:?}"));
    }
    cooked
        .memory
        .pop()
        .ok_or_else(|| "the cook wrote no pack".into())
}

fn fail<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{what}: {e}")
}
