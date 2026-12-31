//! One scene on the GPU: cooked to memory, mounted, settled, rendered twice in each mode, and
//! its scene and mount freed again.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::gpu::{Device, QueueKind, TimelinePoint};
use orr::lighting::{ReferenceSettings, SceneLightingSettings, ThinLens, ViewLighting};
use orr::math::{Affine3, DVec3};
use orr::output::{
    Accumulator, Exposure, Reconstruction, ScreenshotRequest, ViewOutput, ev100_from_luminance,
};
use orr::pack::layout::{CameraFrame, CameraSource};
use orr::pack::mesh::{MeshHeader, MeshInfo};
use orr::pack::model::ModelInfo;
use orr::pack::{Archive, AssetId, Class, Entry, Target, names};
use orr::scene::{
    DepthOfField, Focus, FrameTime, GroomDesc, GroupKind, GroupWriter, InstanceFlags, Lens,
    LoadState, ModelId, MountId, PackSource, PartitionId, PartitionRef, ProducerId, Projection,
    ResidencyStats, SceneDesc, SceneId, SkinnedDesc, TextureFilter, TransformGroupDesc,
    TransformGroupId, ViewHistoryId,
};
use orr::{FrameDesc, LitView, Renderer, SceneWriter, ViewHooks, ViewTarget};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, Manifest, MeshSettings, Source, StaticDisplacement,
    Subdivision, UsdSettings,
};
use tests::render::gates::mean_luminance;
use tests::render::image::Image;
use tests::render::report::sha256_hex;
use tests::render::scene::Scene;
use tests::render::shot::RATE;
use tests::render::single_frame;

use crate::cooks;
use crate::shot::QUALITY;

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
    /// Whether scenes render in reference mode too, not in real time alone.
    pub(crate) reference: bool,
    /// Whether real time renders with ray reconstruction, at [`DENOISED_SCALE`] times the scene's
    /// size.
    pub(crate) denoised: bool,
    /// How long one scene may take before the watchdog stops the run.
    pub(crate) deadline: Duration,
}

pub(crate) const QUICK: Budget = Budget {
    frames: 256,
    warmup: 64,
    specialize: false,
    reference: false,
    denoised: false,
    deadline: Duration::from_secs(600),
};

pub(crate) const COMPLETE: Budget = Budget {
    frames: 1024,
    warmup: 64,
    specialize: true,
    reference: true,
    denoised: false,
    deadline: Duration::from_secs(1800),
};

/// Few frames, since a denoised frame has little noise left to average out.
pub(crate) const DENOISED: Budget = Budget {
    frames: 64,
    warmup: 64,
    specialize: true,
    reference: false,
    denoised: true,
    deadline: Duration::from_secs(600),
};

/// How many times its size a scene renders at when it is denoised, before its picture shrinks back
/// to be compared: a denoiser blurs over pixels, which at the scenes' own size, about 256 across,
/// are far larger in the picture than an application's are.
const DENOISED_SCALE: u32 = 4;

impl Budget {
    /// The budget `scene` renders with in reference mode: with the frames it asks for if they are
    /// more. Real time takes no scene's: a scene too noisy at the budget is real time's to fix.
    fn of_reference(self, scene: &Scene) -> Self {
        Self {
            frames: self.frames.max(scene.header.min_frames),
            ..self
        }
    }
}

/// The ray depth of reference mode.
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
    /// The two runs' seeds, disjoint across modes so no run repeats another's samples.
    pub(crate) fn seeds(self) -> [u32; 2] {
        match self {
            Mode::Reference => [0, 1],
            Mode::RealTime => [2, 3],
        }
    }

    /// `n` seeds of the mode, its two runs' first and the rest past both modes' pairs.
    pub(crate) fn many_seeds(self, n: usize) -> Vec<u32> {
        let [a, b] = self.seeds();
        let past = [Mode::Reference, Mode::RealTime]
            .into_iter()
            .flat_map(Mode::seeds)
            .fold(b, u32::max);
        [a, b].into_iter().chain(past + 1..).take(n).collect()
    }
}

/// What a mode rendered: each run's mean and, in real time that isn't denoised, the
/// [`single_frame::FRAMES`] single frames read back after it; the path pipeline mask it asked for,
/// and its times.
pub(crate) struct ModeRuns {
    pub(crate) runs: [Image; 2],
    /// Or why they couldn't be read back, which leaves the means as they are.
    pub(crate) singles: Result<[Vec<Image>; 2], String>,
    pub(crate) mask: u128,
    /// In each run's mean.
    pub(crate) frames: u32,
    /// Frames it took to settle.
    pub(crate) settle_frames: u32,
    /// Wall time per frame over both runs.
    pub(crate) ms_per_frame: f64,
    /// Depth of field blurred the frames; reference mode traces the lens instead.
    pub(crate) blurred: bool,
}

impl ModeRuns {
    pub(crate) fn mean(&self) -> Image {
        let [a, b] = &self.runs;
        Image::mean(&[a, b])
    }
}

/// What rendering a scene gave.
pub(crate) struct Rendered {
    pub(crate) cook_seconds: f64,
    /// A sha256 of the files the cook read, by their paths from the stage's directory: what was
    /// rendered, wherever its files are.
    pub(crate) content: Result<String, String>,
    /// None in a run of real time alone.
    pub(crate) reference: Option<ModeRuns>,
    /// Or why the scene has no real-time run.
    pub(crate) real_time: Result<ModeRuns, String>,
}

/// The renderer and what it renders scenes with, for the whole run.
pub(crate) struct Stage {
    pub(crate) gpu: &'static Device,
    pub(crate) renderer: Renderer,
    pub(crate) frames_in_flight: u32,
    /// [`cooks::directory`].
    cooks: PathBuf,
    /// Frames begun so far, which set each frame's time.
    clock: u64,
    last: Option<TimelinePoint>,
}

impl Stage {
    pub(crate) fn new(
        gpu: &'static Device,
        renderer: Renderer,
        frames_in_flight: u32,
        cooks: PathBuf,
    ) -> Self {
        Self {
            gpu,
            renderer,
            frames_in_flight,
            cooks,
            clock: 0,
            last: None,
        }
    }

    fn tick(&mut self) -> FrameTime {
        self.clock += 1;
        FrameTime {
            absolute: self.clock as f64 / RATE,
            delta: (1.0 / RATE) as f32,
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

    /// Renders `scene` in the modes `budget` has, reference mode with the frames it asks
    /// for if they are more. `luminance` is the mean of its oracle's image, if that can be used.
    pub(crate) fn render(
        &mut self,
        scene: &Scene,
        budget: Budget,
        luminance: Option<f64>,
    ) -> Result<Rendered, String> {
        let (cook_seconds, inputs, (reference, real_time)) =
            self.mounted(scene, |stage, baseline, placed| {
                stage.render_mounted(scene, budget, luminance, baseline, placed)
            })?;
        Ok(Rendered {
            cook_seconds,
            content: content(scene, &inputs),
            reference,
            real_time,
        })
    }

    /// Cooks `scene` and mounts it, then runs `body` on it with the residency from before the
    /// mount, and frees it whatever `body` gives; with the cook's seconds and the files it read.
    pub(crate) fn mounted<T>(
        &mut self,
        scene: &Scene,
        body: impl FnOnce(&mut Self, &ResidencyStats, &mut Placed) -> Result<T, String>,
    ) -> Result<(f64, Vec<PathBuf>, T), String> {
        let started = Instant::now();
        let (pack, inputs) = cook(scene, &self.cooks)?;
        let cook_seconds = started.elapsed().as_secs_f64();
        let baseline = *self.renderer.residency();
        let mount = self.renderer.mount(PackSource::Memory(pack));
        let mut placed = Placed {
            mount,
            scene: None,
            partitions: Vec::new(),
        };
        let result = body(self, &baseline, &mut placed);
        let freed = self.free(placed);
        let out = result?;
        freed?;
        Ok((cook_seconds, inputs, out))
    }

    /// Reference mode's runs, if `budget` has it, and real time's, or why it has none.
    fn render_mounted(
        &mut self,
        scene: &Scene,
        budget: Budget,
        luminance: Option<f64>,
        baseline: &ResidencyStats,
        placed: &mut Placed,
    ) -> Result<(Option<ModeRuns>, Result<ModeRuns, String>), String> {
        let layout = self.layout(placed)?;
        let camera = only_camera(&layout)?;
        let extent = scene.header.extent;
        check_aspect(&camera, extent)?;
        self.place(&layout, placed, |_, _| Ok(()))?;
        let id = placed.scene.expect("placed");

        // Reference mode writes f32 radiance, so its exposure changes nothing. Real time writes
        // half floats, exposed by the scene's mean so that they keep their precision.
        let mut view = View {
            scene: id,
            camera: &camera,
            extent,
            output: output(0.0),
            cut: false,
            capture: false,
            shutter: Lens::default().shutter,
        };
        let reference = if budget.reference {
            let budget = budget.of_reference(scene);
            Some(self.run_mode(&view, Mode::Reference, budget, baseline)?)
        } else {
            None
        };
        let own = || Some(mean_luminance(&reference.as_ref()?.mean()));
        let Some(luminance) = luminance.or_else(own) else {
            return Ok((
                reference,
                Err("nothing to expose or judge it by".to_owned()),
            ));
        };
        view.output = output(ev100_of(luminance));
        if budget.denoised {
            view.output.reconstruction = Reconstruction::Upscale(QUALITY);
            view.extent = extent.map(|e| e * DENOISED_SCALE);
        }
        let mut real_time = self.run_mode(&view, Mode::RealTime, budget, baseline)?;
        if budget.denoised {
            real_time.runs = real_time.runs.map(|r| r.shrunk(DENOISED_SCALE));
        }
        Ok((reference, Ok(real_time)))
    }

    /// The mounted pack's layout, once mounting has landed, which it does within the frames it
    /// runs.
    pub(crate) fn layout(&mut self, placed: &Placed) -> Result<orr::scene::Layout, String> {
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
        // Posed pages need poses the harness has none of; the oracle renders them.
        if layout.partitions.iter().any(|p| !p.posed_pages.is_empty()) {
            return Err("the stage instances posed content, which the harness can't pose".into());
        }
        Ok(layout)
    }

    /// The models `layout` leaves to its consumer to pose, each with where its skeleton stands and
    /// its skinning palette in the skeleton's rest pose.
    fn posed(
        &self,
        layout: &orr::scene::Layout,
    ) -> Result<Vec<(ModelId, Affine3, Vec<Affine3>)>, String> {
        let models = layout.partitions.iter().flat_map(|p| &p.posed);
        models
            .map(|&model| {
                let skeleton = self
                    .renderer
                    .model_skeleton(model)
                    .map_err(fail("a posed model"))?
                    .ok_or("a posed model has no skeleton")?;
                let skeleton = self
                    .renderer
                    .skeleton_info(layout.mount, skeleton)
                    .map_err(fail("a posed model's skeleton"))?;
                let mut pose = vec![Affine3::IDENTITY; skeleton.joint_count()];
                skeleton.model_pose(&skeleton.rest, &mut pose);
                let mut palette = pose.clone();
                skeleton.palette(&pose, &mut palette);
                let stands = Affine3::from_translation(skeleton.origin.as_vec3());
                Ok((model, stands, palette))
            })
            .collect()
    }

    /// The model the stage's partitions cook into and how many sections its groom has, if it has
    /// one: no partition places a groom.
    fn strands(&self, mount: MountId) -> Option<(ModelId, u32)> {
        let own = AssetId::from_name(&names::ModelName::WHOLE.entry(ASSET));
        let model = self.renderer.model(mount, own).ok()?;
        let sections = self.renderer.groom_sections(model).ok()?;
        Some((model, sections.len() as u32))
    }

    /// Creates a scene holding every partition of `layout`, the models it leaves to be posed, in
    /// their rest pose, and the stage's strands, in a frame in which `write` then writes it too.
    pub(crate) fn place(
        &mut self,
        layout: &orr::scene::Layout,
        placed: &mut Placed,
        write: impl FnOnce(&mut SceneWriter<'_>, &[PartitionId]) -> Result<(), String>,
    ) -> Result<(), String> {
        let id = self
            .renderer
            .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
            .map_err(fail("creating the scene"))?;
        placed.scene = Some(id);
        let strands = self.strands(placed.mount);
        let posed = self.posed(layout)?;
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
        let written = (|| {
            let mut w = f.scene(id).map_err(fail("scene writer"))?;
            for partition in 0..layout.partitions.len() {
                let placed_id = w
                    .add_partition(&PartitionRef {
                        layout,
                        partition,
                        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                        rt_range: 1.0e6,
                        animation_range: 0.0,
                        user_tag: 0,
                        splat_nits: 200.0,
                    })
                    .map_err(fail("placing a partition"))?;
                placed.partitions.push(placed_id);
            }
            for (model, stands, palette) in posed {
                let transforms = group(&mut w, GroupKind::Placements, &[stands])
                    .map_err(fail("a posed model's transform"))?;
                let palette = group(&mut w, GroupKind::Poses, &palette)
                    .map_err(fail("a posed model's pose"))?;
                w.add_skinned(&SkinnedDesc {
                    model,
                    copies: 1,
                    transforms,
                    first: 0,
                    palette,
                    palette_first: 0,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: 1.0e6,
                    user_tag: 0,
                })
                .map_err(fail("placing a posed model"))?;
            }
            if let Some((model, sections)) = strands {
                let group = group(&mut w, GroupKind::Placements, &[Affine3::IDENTITY])
                    .map_err(fail("the strands' transform"))?;
                for section in 0..sections {
                    let desc = GroomDesc {
                        model,
                        section,
                        transform: (group, 0),
                        ..GroomDesc::default()
                    };
                    w.set_groom(ProducerId(section), Some(&desc))
                        .map_err(fail("placing strands"))?;
                }
            }
            write(&mut w, &placed.partitions)
        })();
        self.last = Some(f.end().map_err(fail("end frame"))?);
        written
    }

    /// Renders `mode`'s frames until nothing loads for [`SETTLED_FRAMES`] in a row, so its path
    /// pipelines have compiled and what it streams is in; returns the frames it took and the path
    /// pipeline mask its views ask for. `write` writes the scene in each frame first.
    pub(crate) fn settle(
        &mut self,
        view: &View<'_>,
        mode: Mode,
        budget: Budget,
        lens: Option<ThinLens>,
        baseline: &ResidencyStats,
        write: &mut dyn FnMut(&mut SceneWriter<'_>) -> Result<(), String>,
    ) -> Result<(u32, u128), String> {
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
            // The mask of the settled frames, which the runs then render.
            let mask = match self.frame(view, history, &lighting, None, None, false, true, write) {
                Ok(f) => f.mask,
                Err(e) => break Err(e),
            };
            let r = self.renderer.residency();
            if let Err(e) = residency_failed(r, baseline) {
                break Err(e);
            }
            if !r.busy() {
                quiet += 1;
                if quiet == SETTLED_FRAMES {
                    break Ok((frames, mask.expect("each frame here asks for its mask")));
                }
            } else {
                quiet = 0;
            }
        };
        self.renderer.destroy_view_history(history);
        result
    }

    /// `mode` settled, then two runs of it, each on a fresh view history after a reset of the
    /// scene's lighting history. A run's time is that of the frames in its mean.
    fn run_mode(
        &mut self,
        view: &View<'_>,
        mode: Mode,
        budget: Budget,
        baseline: &ResidencyStats,
    ) -> Result<ModeRuns, String> {
        let thin = thin_lens(view.camera);
        let lens = thin.filter(|_| mode == Mode::Reference);
        let (settle_frames, mask) =
            self.settle(view, mode, budget, lens, baseline, &mut |_| Ok(()))?;
        let (skip, singles_wanted) = match mode {
            Mode::Reference => (0, 0),
            // The temporal shots judge a denoised picture frame by frame.
            Mode::RealTime if budget.denoised => (budget.warmup, 0),
            Mode::RealTime => (budget.warmup, single_frame::FRAMES),
        };
        let mut timed = Duration::ZERO;
        let mut runs = Vec::new();
        let mut singles = Vec::new();
        for seed in mode.seeds() {
            let lighting = lighting(mode, seed, budget, lens);
            let history = self
                .renderer
                .create_view_history()
                .map_err(fail("view history"))?;
            let run = self.run(
                view,
                history,
                &lighting,
                skip,
                budget.frames,
                singles_wanted,
                baseline,
            );
            self.renderer.destroy_view_history(history);
            let run = run?;
            runs.push(run.mean);
            singles.push(run.singles);
            timed += run.took;
        }
        let ms_per_frame = timed.as_secs_f64() * 1000.0 / f64::from(2 * budget.frames);
        let [a, b] = runs.try_into().map_err(|_| "two runs")?;
        let singles = singles
            .into_iter()
            .collect::<Result<Vec<_>, String>>()
            .map(|s| <[Vec<Image>; 2]>::try_from(s).expect("two runs"));
        Ok(ModeRuns {
            runs: [a, b],
            singles,
            mask,
            frames: budget.frames,
            settle_frames,
            ms_per_frame,
            blurred: mode == Mode::RealTime && thin.is_some(),
        })
    }

    /// One run: `skip` frames, then the mean of `frames` more, then `singles` frames read back
    /// one at a time, [`single_frame::GAP`] apart; and how long the mean's frames took. Nothing
    /// may load from the mean's first frame on; a load after the mean, or a problem reading the
    /// single frames back, fails them alone, since they aren't gated. The renderer's own checks
    /// fail the run on every frame.
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        view: &View<'_>,
        history: ViewHistoryId,
        lighting: &ViewLighting,
        skip: u32,
        frames: u32,
        singles: u32,
        baseline: &ResidencyStats,
    ) -> Result<RunOut, String> {
        let mean_end = skip + frames;
        // Each with its memory for the frames it reads back, so that they allocate none.
        let (gpu, frames_in_flight) = (self.gpu, self.frames_in_flight);
        let new_accumulator = |captures: u32| {
            let mut a =
                Accumulator::new(gpu, frames_in_flight, skip).map_err(fail("accumulator"))?;
            a.reserve(view.extent, captures)
                .map_err(fail("accumulator memory"))?;
            Ok::<_, String>(a)
        };
        let mut accumulator = Some(new_accumulator(1)?);
        // Made once the mean has its frames, so that its memory isn't held through them, and
        // restarted on each frame it reads back, so that its sum is that frame alone.
        let mut single: Result<Option<Accumulator>, String> = Ok(None);
        let total = mean_end + singles * single_frame::GAP;
        let mut last = 0;
        let mut summing = None;
        let mut mean = None;
        for n in 0..total {
            if n == skip {
                summing = Some((Instant::now(), self.renderer.residency().landed));
            }
            let after = n >= mean_end;
            let picked = after && (n - mean_end) % single_frame::GAP == single_frame::GAP - 1;
            let rendered = self.frame(
                view,
                history,
                lighting,
                accumulator.as_mut().map(|a| (a, n + 1 == mean_end)),
                single
                    .as_mut()
                    .ok()
                    .and_then(Option::as_mut)
                    .filter(|_| picked),
                n == 0,
                false,
                &mut |_| Ok(()),
            )?;
            if !rendered.exact_paths {
                return Err("a frame ran path pipelines that hold more than it asked for".into());
            }
            let asked = view.output.reconstruction != Reconstruction::Off;
            if rendered.reconstruction != asked {
                return Err(format!(
                    "ray reconstruction {}",
                    if asked {
                        "didn't run"
                    } else {
                        "ran with reconstruction off"
                    }
                ));
            }
            let r = self.renderer.residency();
            residency_failed(r, baseline)?;
            if n >= skip && r.busy() {
                let why = format!("frame {n} of a run was still loading");
                if !after {
                    return Err(why);
                }
                single = Err(why);
                break;
            }
            last = rendered.id;
            if n + 1 == mean_end {
                // The mean's frames end once the GPU has finished them; the single frames'
                // read-backs come after.
                self.wait(Duration::from_secs(30))?;
                let (since, landed) = summing.expect("a run sums frames");
                let took = since.elapsed();
                if self.renderer.residency().landed != landed {
                    return Err("a load landed while the mean summed".into());
                }
                let shot = accumulator
                    .take()
                    .and_then(|mut a| a.take(last).pop())
                    .ok_or("the mean's last frame captured nothing")?;
                if shot.frames != frames {
                    return Err(format!(
                        "the mean holds {} frames, not {frames}",
                        shot.frames
                    ));
                }
                mean = Some((shot, took, self.renderer.residency().landed));
                if singles > 0 {
                    single = new_accumulator(singles).map(Some);
                    if single.is_err() {
                        break;
                    }
                }
            }
        }
        self.wait(Duration::from_secs(30))?;
        let (shot, took, landed) = mean.expect("a run's mean ends");
        let singles_read = single.and_then(|s| {
            let Some(mut s) = s else {
                return Ok(Vec::new());
            };
            if self.renderer.residency().landed != landed {
                return Err("a load landed while the single frames rendered".into());
            }
            let read: Vec<Image> = s
                .take(last)
                .into_iter()
                .map(|s| Image {
                    size: s.size,
                    rgb: s.mean,
                })
                .collect();
            if read.len() != singles as usize {
                return Err(format!(
                    "{} single frames read back, not {singles}",
                    read.len()
                ));
            }
            if read.iter().any(|i| !i.finite()) {
                return Err("a single frame has a pixel that isn't finite".into());
            }
            Ok(read)
        });
        Ok(RunOut {
            mean: Image {
                size: shot.size,
                rgb: shot.mean,
            },
            singles: singles_read,
            took,
        })
    }

    /// One frame rendering `view`, which `single` reads back alone, and in which `write` writes
    /// its scene first.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn frame(
        &mut self,
        view: &View<'_>,
        history: ViewHistoryId,
        lighting: &ViewLighting,
        accumulate: Option<(&mut Accumulator, bool)>,
        single: Option<&mut Accumulator>,
        reset: bool,
        want_mask: bool,
        write: &mut dyn FnMut(&mut SceneWriter<'_>) -> Result<(), String>,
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
            if reset {
                w.reset_lighting_history();
            }
            write(&mut w)?;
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
        let rendered = f
            .render_view(&lit, lighting, &view.output, &mut ViewHooks::default())
            .map_err(fail("render view"))?;
        // What the view ends with, so that depth of field is in it.
        let mut add = |a: &mut Accumulator, capture| {
            let list = f.output_list().map_err(fail("output list"))?;
            let (radiance, constants) = (rendered.radiance, rendered.raster.view);
            a.add(list, id, radiance, constants, view.extent, capture)
                .map_err(fail("accumulating"))
        };
        if let Some((a, capture)) = accumulate {
            add(a, capture)?;
        }
        if let Some(a) = single {
            a.restart(0);
            add(a, true)?;
        }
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

/// A group of `rows` that the CPU writes, once.
fn group(
    w: &mut SceneWriter<'_>,
    kind: GroupKind,
    rows: &[Affine3],
) -> Result<TransformGroupId, orr::scene::Error> {
    let count = rows.len() as u32;
    let group = w.create_transform_group(&TransformGroupDesc {
        count,
        writer: GroupWriter::Cpu,
        kind,
        anchor: DVec3::ZERO,
    })?;
    for (out, &row) in w.transforms(group, 0, count)?.iter_mut().zip(rows) {
        *out = row.into();
    }
    Ok(group)
}

/// What a scene has placed, to free whatever happens.
pub(crate) struct Placed {
    pub(crate) mount: MountId,
    pub(crate) scene: Option<SceneId>,
    /// Its layout's partitions as placed, in layout order.
    pub(crate) partitions: Vec<PartitionId>,
}

/// A run's mean, its single frames or why there are none, and how long the mean's frames took.
struct RunOut {
    mean: Image,
    singles: Result<Vec<Image>, String>,
    took: Duration,
}

pub(crate) struct FrameOut {
    pub(crate) id: u64,
    pub(crate) exact_paths: bool,
    pub(crate) reconstruction: bool,
    mask: Option<u128>,
}

/// The scene's view: its camera at the header's extent, and what a temporal shot sets per
/// frame.
pub(crate) struct View<'a> {
    pub(crate) scene: SceneId,
    pub(crate) camera: &'a CameraSource,
    pub(crate) extent: [u32; 2],
    pub(crate) output: ViewOutput,
    /// The frame starts the view anew: [`LitView::camera_cut`].
    pub(crate) cut: bool,
    /// The frame takes a scene-referred Rec.2020 screenshot.
    pub(crate) capture: bool,
    /// [`Lens::shutter`].
    pub(crate) shutter: f32,
}

impl View<'_> {
    fn lit(&self, history: ViewHistoryId) -> LitView<'static> {
        LitView {
            scene: self.scene,
            history,
            position: self.camera.position,
            rotation: self.camera.rotation,
            projection: projection(self.camera),
            lens: Lens {
                shutter: self.shutter,
                ..lens(self.camera)
            },
            camera_cut: self.cut,
            not_rendering_scene: false,
            screenshot: self
                .capture
                .then_some(ScreenshotRequest::SceneReferred { rec709: false }),
            texture_filter: TextureFilter::Hardware,
            target: ViewTarget::Radiance {
                extent: self.extent,
            },
        }
    }
}

/// `camera`'s lens, without glare: its film back's height, and its depth of field where it has an
/// aperture.
fn lens(camera: &CameraSource) -> Lens {
    let plain = Lens {
        glare: None,
        ..Lens::default()
    };
    match camera.frame {
        CameraFrame::Film {
            aperture: [_, height],
            f_stop,
            focus_distance,
            ..
        } => Lens {
            sensor_height_mm: height * 1e3,
            depth_of_field: (f_stop > 0.0).then_some(DepthOfField {
                f_number: f_stop,
                focus: Focus::Manual {
                    distance_m: focus_distance,
                },
                blades: 0,
                round_at_f_number: 0.0,
                // Limits no blur, as the reference's lens limits none.
                max_coc: 1.0,
            }),
            ..plain
        },
        CameraFrame::Fov { .. } => plain,
    }
}

/// The lens reference mode traces `camera`'s depth of field through, if it has any.
fn thin_lens(camera: &CameraSource) -> Option<ThinLens> {
    let lens = lens(camera);
    let Focus::Manual { distance_m } = lens.depth_of_field?.focus else {
        return None;
    };
    Some(ThinLens {
        aperture_radius: lens.aperture_radius(projection(camera))?,
        focus_distance: distance_m,
    })
}

fn projection(camera: &CameraSource) -> Projection {
    Projection::Centered {
        fov_y: camera.frame.fov_y(),
        near: camera.near,
    }
}

pub(crate) fn lighting(
    mode: Mode,
    seed: u32,
    budget: Budget,
    lens: Option<ThinLens>,
) -> ViewLighting {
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

/// Whether anything failed to load since the scene's mount, whose counts `baseline` held.
pub(crate) fn residency_failed(
    r: &ResidencyStats,
    baseline: &ResidencyStats,
) -> Result<(), String> {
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
pub(crate) fn only_camera(layout: &orr::scene::Layout) -> Result<CameraSource, String> {
    let cameras: Vec<&CameraSource> = layout.partitions.iter().flat_map(|p| &p.cameras).collect();
    match cameras.as_slice() {
        [c] => Ok((*c).clone()),
        _ => Err(format!(
            "the stage needs one camera, and has {:?}",
            cameras.iter().map(|c| c.name.as_str()).collect::<Vec<_>>()
        )),
    }
}

/// Whether `camera`'s film back, where it has one, has `extent`'s aspect.
pub(crate) fn check_aspect(camera: &CameraSource, extent: [u32; 2]) -> Result<(), String> {
    if let Some(aspect) = camera.frame.aspect() {
        let wanted = extent[0] as f32 / extent[1] as f32;
        if (aspect / wanted - 1.0).abs() > 1e-3 {
            return Err(format!(
                "camera {} has aspect {aspect}, the extent {extent:?} {wanted}",
                camera.name
            ));
        }
    }
    Ok(())
}

/// The EV100 that exposes mean luminance `y` as the meter's middle gray; 0 for a black image.
pub(crate) fn ev100_of(y: f64) -> f32 {
    let y = y as f32;
    if y > 0.0 {
        ev100_from_luminance(y)
    } else {
        0.0
    }
}

/// The output of a view exposed at `ev100`, without reconstruction.
pub(crate) fn output(ev100: f32) -> ViewOutput {
    ViewOutput {
        exposure: Exposure::Manual { ev100 },
        reconstruction: Reconstruction::Off,
        ..ViewOutput::default()
    }
}

/// The mesh grid step scenes cook with, log2 of meters. The default step, about half a
/// millimeter, moves vertices by up to a quarter of one, which at the scenes' close views is a
/// few hundredths of a pixel at every edge: more than the oracles' noise. 2^-16 m moves them by
/// under 8 micrometers, while every mesh within 128 m of its own origin keeps that one step, and
/// clusters under a meter across keep 16-bit offsets.
const POSITION_STEP_LOG2: i8 = -16;

/// How scenes bake displacement into their meshes: split to edges of 4 mm, half a pixel where a
/// displaced scene comes nearest its camera (about 2 m away, where a pixel is 8 mm), then
/// simplified to 0.5 mm, under a tenth of one. The oracles dice to a quarter of a pixel.
const DISPLACE_STATIC: StaticDisplacement = StaticDisplacement {
    max_edge: 0.004,
    target_error: 0.0005,
};

/// How far the triangles of a subdivision surface may lie from it, m: as far as those of a
/// displaced one.
const SUBDIVISION_ERROR: f64 = 0.0005;

/// Cooks the scene's stage to a pack in memory, with the files the cook read or looked for. A
/// cook warning fails the scene, since the scene then renders something other than what its
/// oracle did.
fn cook(scene: &Scene, cache: &Path) -> Result<(Arc<[u8]>, Vec<PathBuf>), String> {
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: ASSET.into(),
                source: Source::Usd {
                    path: scene.file.clone(),
                    settings: UsdSettings {
                        mesh: MeshSettings {
                            position_step_log2: POSITION_STEP_LOG2,
                            displace_static: Some(DISPLACE_STATIC),
                            ..MeshSettings::default()
                        },
                        subdivision: Subdivision::Refined,
                        subdivision_error: SUBDIVISION_ERROR,
                        uv1: scene.header.uv1.clone(),
                        ..UsdSettings::default()
                    },
                },
            }],
        )],
    };
    let options = CookOptions {
        cache: Some(cache.to_owned()),
        ..CookOptions::default()
    };
    let _alone = cooks::lock(cache).map_err(fail("the cooked scenes"))?;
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
    let inputs = cooked
        .report
        .assets
        .iter()
        .flat_map(|a| a.inputs.iter().cloned())
        .collect();
    let pack = cooked.memory.pop().ok_or("the cook wrote no pack")?;
    check_poses(Arc::clone(&pack))?;
    Ok((pack, inputs))
}

/// Fails on posed content [`Stage::place`] would leave out or hold still, where the oracle draws
/// it as it is posed: a skeleton that a clip animates, and a posed model that has strands or that
/// moves whole parts instead of skinning its mesh.
fn check_poses(pack: Arc<[u8]>) -> Result<(), String> {
    let archive = Archive::from_memory(pack).map_err(fail("the cooked pack"))?;
    let head = |e: &Entry| {
        let blob = &archive.blobs(e)[0];
        let mut out = vec![0; blob.raw_len as usize];
        archive
            .read(blob, &mut out)
            .map_err(fail(archive.name(e)))?;
        Ok::<_, String>(out)
    };
    for e in archive.entries() {
        if e.class == Class::Clip as u16 {
            return Err(format!(
                "{} animates, which the harness can't",
                archive.name(e)
            ));
        }
        if e.class != Class::Model as u16 {
            continue;
        }
        let model = ModelInfo::parse(&head(e)?)
            .map_err(fail(archive.name(e)))?
            .header;
        if model.skeleton == AssetId::NONE {
            continue;
        }
        let mesh = archive.find(model.mesh).ok_or("a model without its mesh")?;
        let mesh = MeshInfo::parse(&head(mesh)?).map_err(fail(archive.name(mesh)))?;
        if model.groom != AssetId::NONE || mesh.header.attributes & MeshHeader::SKIN == 0 {
            return Err(format!(
                "{} is posed, and has strands or no skin, which the harness can't place",
                archive.name(e)
            ));
        }
    }
    Ok(())
}

/// The sha256 of a file, in hex.
pub(crate) fn hash(file: &Path) -> std::io::Result<String> {
    Ok(sha256_hex(&std::fs::read(file)?))
}

/// The [`Rendered::content`] of the scene's stage and the cook's `inputs`: each file, or
/// "absent" where the cook looked for one and found none, by its path from the canonical stage's
/// directory, which holds wherever the playlist is: the USD resolver reports canonical paths.
fn content(scene: &Scene, inputs: &[PathBuf]) -> Result<String, String> {
    let stage = canonical(&scene.file);
    let dir = stage.parent().expect("a stage in a directory");
    let mut files: Vec<(String, String)> = inputs
        .iter()
        .chain([&scene.file])
        .map(|f| {
            let hash = match hash(f) {
                Ok(hash) => hash,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => "absent".into(),
                Err(e) => return Err(format!("{}: {e}", f.display())),
            };
            Ok((relative(dir, &canonical(f)), hash))
        })
        .collect::<Result<_, String>>()?;
    files.sort();
    files.dedup();
    let listed: String = files.iter().map(|(p, h)| format!("{p}\0{h}\n")).collect();
    Ok(sha256_hex(listed.as_bytes()))
}

/// `path` canonical, or for an absent file, its nearest ancestor that exists canonical and the
/// rest of it after.
fn canonical(path: &Path) -> PathBuf {
    let mut rest = Vec::new();
    let mut at = path;
    loop {
        if let Ok(c) = at.canonicalize() {
            return rest.iter().rev().fold(c, |p, part| p.join(part));
        }
        match (at.parent(), at.file_name()) {
            (Some(parent), Some(name)) => {
                rest.push(name.to_owned());
                at = parent;
            }
            _ => return path.to_owned(),
        }
    }
}

/// `path` from `dir`, through `..` where it leaves it, with `/` between its parts.
fn relative(dir: &Path, path: &Path) -> String {
    let (from, to): (Vec<_>, Vec<_>) = (dir.components().collect(), path.components().collect());
    let common = from.iter().zip(&to).take_while(|(a, b)| a == b).count();
    std::iter::repeat_n("..".to_owned(), from.len() - common)
        .chain(
            to[common..]
                .iter()
                .map(|c| c.as_os_str().to_string_lossy().into_owned()),
        )
        .collect::<Vec<_>>()
        .join("/")
}

pub(crate) fn fail<E: std::fmt::Display>(what: &str) -> impl Fn(E) -> String + '_ {
    move |e| format!("{what}: {e}")
}
