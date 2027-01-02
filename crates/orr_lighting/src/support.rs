//! The support kernels share the path pipelines' feature gates. Each compiles for a mask
//! (`specialize.slang`) when a view first needs it. A view renders lit once the kernels
//! its frame runs are ready.

use std::array::from_fn;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use orr_gpu::{ComputePipeline, Device, ShaderModule, ShaderStage, SpecData};
use orr_scene::{Loading, SceneFeatures, Urgency};
use orr_shaders::abi::SpecEntry;

use crate::mask_sets::{Late, driver_cost};
use crate::media::links_medium;
use crate::nn::MATRIX_UNIT;
use crate::shaders::dielectric::layer_guides;
use crate::shaders::guides::resolve;
use crate::shaders::learned_light::train;
use crate::shaders::media::{apply, apply_reference, far_shadow, froxel_light, smoke};
use crate::shaders::nn::step;
use crate::shaders::path::{first_surfaces, resolve_companions, restir_initial, restir_spatial};
use crate::shaders::rays::shadow;
use crate::specialize::{MAY_ALL, PATH_MAY_ID};
use crate::{Error, KernelSet};

/// A support kernel made per mask.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Masked {
    Guides,
    LayerGuides,
    FroxelSmoke,
    FroxelWalk,
    FroxelSample,
    FroxelView,
    ShadowTrace,
    FroxelRetrace,
    FroxelAccumulate,
    FarShadow,
    MediaApply,
    MediaReference,
    Companions,
    ReuseInitial,
    ReuseSpatial,
    LearnedAnswer,
    LearnedReset,
    LearnedClear,
    LearnedMeasure,
    LearnedBegin,
    LearnedFold,
    LearnedGradients,
    LearnedStepFeatures,
    LearnedNextStep,
    LearnStep,
    LearnRowGradient,
    LearnPublish,
}

const MASKED: [Masked; 27] = [
    Masked::Guides,
    Masked::LayerGuides,
    Masked::FroxelSmoke,
    Masked::FroxelWalk,
    Masked::FroxelSample,
    Masked::FroxelView,
    Masked::ShadowTrace,
    Masked::FroxelRetrace,
    Masked::FroxelAccumulate,
    Masked::FarShadow,
    Masked::MediaApply,
    Masked::MediaReference,
    Masked::Companions,
    Masked::ReuseInitial,
    Masked::ReuseSpatial,
    Masked::LearnedAnswer,
    Masked::LearnedReset,
    Masked::LearnedClear,
    Masked::LearnedMeasure,
    Masked::LearnedBegin,
    Masked::LearnedFold,
    Masked::LearnedGradients,
    Masked::LearnedStepFeatures,
    Masked::LearnedNextStep,
    Masked::LearnStep,
    Masked::LearnRowGradient,
    Masked::LearnPublish,
];

/// How many of [`MASKED`] test the mask. The rest do not, and all sets share their pipelines.
const TESTS_MASK: usize = Masked::LearnedAnswer as usize;

type Maskless = [Late<ComputePipeline>; MASKED.len() - TESTS_MASK];

/// The kernels of a view's learned light, of which the last two are for Metal's matrix unit.
pub(crate) const LEARNED_LIGHT: &[Masked] = {
    let (_, kernels) = MASKED.split_at(TESTS_MASK);
    if MATRIX_UNIT {
        kernels
    } else {
        kernels.split_at(kernels.len() - 2).0
    }
};

/// The froxels' light pass, which runs from one set.
pub(crate) const FROXEL_LIGHT: [Masked; 6] = [
    Masked::FroxelWalk,
    Masked::FroxelSample,
    Masked::FroxelView,
    Masked::ShadowTrace,
    Masked::FroxelRetrace,
    Masked::FroxelAccumulate,
];

/// A masked kernel's module, the layout of the module's specialization constants and their
/// default bytes, its entry point and its name.
type Source = (
    &'static ShaderModule,
    &'static [SpecEntry],
    Vec<u8>,
    &'static str,
    &'static str,
);

impl Masked {
    fn source(self) -> Source {
        let froxel = |entry, name| {
            (
                &froxel_light::MODULE,
                froxel_light::Spec::ENTRIES,
                froxel_light::Spec::default().bytes().to_vec(),
                entry,
                name,
            )
        };
        let learned = |entry, name| (&train::MODULE, &[][..], Vec::new(), entry, name);
        let learn = |entry, name| (&step::MODULE, &[][..], Vec::new(), entry, name);
        match self {
            Self::LearnedAnswer => (
                &first_surfaces::MODULE,
                &[],
                Vec::new(),
                "main",
                "learned light answer",
            ),
            Self::LearnedReset => learned("reset", "learned light reset"),
            Self::LearnedClear => learned("clear", "learned light clear"),
            Self::LearnedMeasure => learned("measure", "learned light measure"),
            Self::LearnedBegin => learned("begin", "learned light begin"),
            Self::LearnedFold => learned("fold", "learned light fold"),
            Self::LearnedGradients => learned("gradients", "learned light gradients"),
            Self::LearnedStepFeatures => learned("step_features", "learned light features"),
            Self::LearnedNextStep => learned("next_step", "learned light next step"),
            Self::LearnStep => learn("learn_step", "network step"),
            Self::LearnRowGradient => learn("row_gradient", "network row gradient"),
            Self::LearnPublish => learn("publish", "network publish"),
            Self::Guides => (
                &resolve::MODULE,
                resolve::Spec::ENTRIES,
                resolve::Spec::default().bytes().to_vec(),
                "main",
                "guide resolve",
            ),
            Self::LayerGuides => (
                &layer_guides::MODULE,
                layer_guides::Spec::ENTRIES,
                layer_guides::Spec::default().bytes().to_vec(),
                "main",
                "layer guides",
            ),
            Self::FroxelSmoke => (
                &smoke::MODULE,
                smoke::Spec::ENTRIES,
                smoke::Spec::default().bytes().to_vec(),
                "main",
                "froxel smoke",
            ),
            Self::FroxelWalk => froxel("walk_main", "froxel walk"),
            Self::FroxelSample => froxel("sample_main", "froxel sample"),
            Self::FroxelView => froxel("view_main", "froxel view"),
            Self::ShadowTrace => (
                &shadow::MODULE,
                shadow::Spec::ENTRIES,
                shadow::Spec::default().bytes().to_vec(),
                "main",
                "shadow trace",
            ),
            Self::FroxelRetrace => froxel("retrace_main", "froxel retrace"),
            Self::FroxelAccumulate => froxel("accumulate_main", "froxel accumulate"),
            Self::FarShadow => (
                &far_shadow::MODULE,
                far_shadow::Spec::ENTRIES,
                far_shadow::Spec::default().bytes().to_vec(),
                "main",
                "far shadows",
            ),
            Self::Companions => (
                &resolve_companions::MODULE,
                resolve_companions::Spec::ENTRIES,
                resolve_companions::Spec::default().bytes().to_vec(),
                "main",
                "resolve companion wavelengths",
            ),
            Self::ReuseInitial => (
                &restir_initial::MODULE,
                restir_initial::Spec::ENTRIES,
                restir_initial::Spec::default().bytes().to_vec(),
                "main",
                "light reuse initial",
            ),
            Self::ReuseSpatial => (
                &restir_spatial::MODULE,
                restir_spatial::Spec::ENTRIES,
                restir_spatial::Spec::default().bytes().to_vec(),
                "main",
                "light reuse spatial",
            ),
            Self::MediaApply => (
                &apply::MODULE,
                apply::Spec::ENTRIES,
                apply::Spec::default().bytes().to_vec(),
                "main",
                "media apply",
            ),
            Self::MediaReference => (
                &apply_reference::MODULE,
                apply_reference::Spec::ENTRIES,
                apply_reference::Spec::default().bytes().to_vec(),
                "main",
                "reference media apply",
            ),
        }
    }
}

/// Compiles `kernel` for a scene that may hold `may`.
fn compile(
    device: &Device,
    kernels: &KernelSet,
    kernel: Masked,
    may: u128,
) -> Result<ComputePipeline, Error> {
    let (own, entries, mut bytes, entry, name) = kernel.source();
    // The mask's low word is `path_may`, which every kernel that tests the mask takes, and the next
    // two `path_may2` and `path_may3`, which a kernel takes where it evaluates surfaces or resolves
    // hits.
    let word = |id| entries.iter().find(|e| e.constant_id == id);
    let [may2, may3] = SceneFeatures::SURFACE_MAY_IDS;
    for (id, shift) in [(PATH_MAY_ID, 0), (may2, 32), (may3, 64)] {
        if let Some(at) = word(id) {
            bytes[at.offset as usize..][..4]
                .copy_from_slice(&((may >> shift) as u32).to_le_bytes());
        }
    }
    let spec = SpecData {
        entries,
        bytes: &bytes,
    };
    let started = Instant::now();
    let stage = ShaderStage::new(device, kernels.module(own)?, entry, spec)?;
    let pipeline = device.create_compute_pipeline(&stage, &format!("{name} {may:#x}"))?;
    log::debug!(
        "{name} for {may:#x} made in {:.1} s{}",
        started.elapsed().as_secs_f64(),
        driver_cost(pipeline.compile_cost())
    );
    Ok(pipeline)
}

/// Which of the masked kernels a view's frame runs beside the guide resolve, which every
/// frame runs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Runs {
    pub(crate) layer_guides: bool,
    pub(crate) froxel_smoke: bool,
    pub(crate) froxel_light: bool,
    pub(crate) far_shadow: bool,
    pub(crate) media_apply: bool,
    /// Media apply of a reference view, in place of `media_apply`.
    pub(crate) media_reference: bool,
    pub(crate) companions: bool,
    pub(crate) light_reuse: bool,
    pub(crate) learned_light: bool,
}

impl Runs {
    /// What a real-time view may come to run, but learned light, which few take.
    const REAL_TIME: Self = Self {
        layer_guides: true,
        froxel_smoke: true,
        froxel_light: true,
        far_shadow: true,
        media_apply: true,
        media_reference: false,
        companions: true,
        light_reuse: true,
        learned_light: false,
    };

    fn kernels(self) -> impl Iterator<Item = Masked> {
        MASKED.into_iter().filter(move |k| match k {
            Masked::Guides => true,
            Masked::LayerGuides => self.layer_guides,
            Masked::FroxelSmoke => self.froxel_smoke,
            Masked::FroxelWalk
            | Masked::FroxelSample
            | Masked::FroxelView
            | Masked::ShadowTrace
            | Masked::FroxelRetrace
            | Masked::FroxelAccumulate => self.froxel_light,
            Masked::FarShadow => self.far_shadow,
            Masked::MediaApply => self.media_apply,
            Masked::MediaReference => self.media_reference,
            Masked::Companions => self.companions,
            Masked::ReuseInitial | Masked::ReuseSpatial => self.light_reuse,
            k => self.learned_light && LEARNED_LIGHT.contains(k),
        })
    }
}

/// The masked kernels, the mask a frame runs them with and which of them it runs.
#[derive(Clone, Copy)]
pub(crate) struct MaskedFrame<'a> {
    pub(crate) kernels: &'a MaskedSupport,
    pub(crate) may: u128,
    pub(crate) runs: Runs,
}

impl MaskedFrame<'_> {
    /// [`MaskedSupport::take`] for the frame's mask.
    pub(crate) fn take(self, kernel: Masked) -> Result<Arc<SupportSet>, Error> {
        self.kernels.take(self.may, &[kernel])
    }

    /// [`MaskedSupport::take`] of `kernels` together, for the frame's mask.
    pub(crate) fn take_all(self, kernels: &[Masked]) -> Result<Arc<SupportSet>, Error> {
        self.kernels.take(self.may, kernels)
    }
}

/// The support kernels' pipelines for one mask, each made when a view first runs it.
pub(crate) struct SupportSet {
    may: u128,
    pipelines: [Late<ComputePipeline>; TESTS_MASK],
    maskless: Arc<Maskless>,
}

impl SupportSet {
    fn new(may: u128, maskless: Arc<Maskless>) -> Self {
        Self {
            may,
            pipelines: from_fn(|i| Late::new(MASKED[i].source().4)),
            maskless,
        }
    }

    fn late(&self, kernel: Masked) -> &Late<ComputePipeline> {
        let i = kernel as usize;
        self.pipelines
            .get(i)
            .unwrap_or_else(|| &self.maskless[i - TESTS_MASK])
    }

    /// `kernel`'s pipeline once it has compiled.
    pub(crate) fn get(&self, kernel: Masked) -> Option<&ComputePipeline> {
        self.late(kernel).get()
    }

    fn holds(&self, runs: Runs) -> bool {
        runs.kernels().all(|k| self.get(k).is_some())
    }
}

/// The masked support kernels of one device: a set of pipelines per mask a view has asked
/// for, kept while the kernels live. The masks of a scene are few, and a set a view moved on
/// from is the one it comes back to when the scene loses what it gained.
pub(crate) struct MaskedSupport {
    device: Device,
    kernels: KernelSet,
    linked_medium: bool,
    /// The device and loading side pipelines compile on once [`Self::attach`] names them; on
    /// `device` and the calling thread before that.
    compiler: OnceLock<(Device, Arc<Loading>)>,
    sets: Mutex<Vec<Arc<SupportSet>>>,
    maskless: Arc<Maskless>,
    /// A view's pass has declared [`crate::ViewPass::particle_lighting`], which a view's
    /// request ahead of its pass cannot know.
    particle_lighting: AtomicBool,
}

impl MaskedSupport {
    pub(crate) fn new(device: &Device, kernels: &KernelSet) -> Self {
        Self {
            device: device.clone(),
            kernels: *kernels,
            linked_medium: links_medium(kernels),
            compiler: OnceLock::new(),
            sets: Mutex::new(Vec::new()),
            maskless: Arc::new(from_fn(|i| Late::new(MASKED[TESTS_MASK + i].source().4))),
            particle_lighting: AtomicBool::new(false),
        }
    }

    /// Whether the kernels link a medium.
    pub(crate) fn linked_medium(&self) -> bool {
        self.linked_medium
    }

    /// Makes later pipelines on `device` as jobs on `loading`.
    pub(crate) fn attach(&self, device: &Device, loading: &Arc<Loading>) {
        let _ = self.compiler.set((device.clone(), Arc::clone(loading)));
    }

    /// Notes that a pass declared particle lighting, and says whether one had before.
    pub(crate) fn declare_particle_lighting(&self) -> bool {
        self.particle_lighting.swap(true, Ordering::Relaxed)
    }

    /// Whether a pass has declared particle lighting.
    pub(crate) fn particle_lighting(&self) -> bool {
        self.particle_lighting.load(Ordering::Relaxed)
    }

    fn set(&self, may: u128) -> Arc<SupportSet> {
        let mut sets = self.sets.lock().unwrap();
        if let Some(set) = sets.iter().find(|s| s.may == may) {
            return Arc::clone(set);
        }
        let set = Arc::new(SupportSet::new(may, Arc::clone(&self.maskless)));
        sets.push(Arc::clone(&set));
        set
    }

    fn start(&self, set: &SupportSet, runs: Runs, urgency: Urgency) {
        let (device, loading) = match self.compiler.get() {
            Some((device, loading)) => (device, Some((&**loading, urgency))),
            None => (&self.device, None),
        };
        for kernel in runs.kernels() {
            let (kernels, may) = (self.kernels, set.may);
            set.late(kernel).start(device, loading, move |d, _| {
                compile(d, &kernels, kernel, may)
            });
        }
    }

    /// The first compile failure among `runs`' kernels of `set`.
    fn failure(set: &SupportSet, runs: Runs) -> Result<(), Error> {
        match runs.kernels().find_map(|k| set.late(k).failure()) {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Asks for the pipelines of `runs` that hold `may`, ahead of everything else the loading
    /// side has, and behind those the ones that may meet everything where `general`: they run a
    /// scene that comes to hold more than its own were made for. Says whether pipelines that
    /// hold `may` are ready for all of `runs`.
    pub(crate) fn ask(&self, may: u128, runs: Runs, general: bool) -> Result<bool, Error> {
        let exact = self.set(may);
        self.start(&exact, runs, Urgency::Needed);
        Self::failure(&exact, runs)?;
        if exact.holds(runs) {
            return Ok(true);
        }
        // With no loading side a pipeline compiles where it is first run.
        if !general || may == MAY_ALL || self.compiler.get().is_none() {
            return Ok(false);
        }
        let all = self.set(MAY_ALL);
        let useful = Runs {
            media_apply: !runs.media_reference,
            media_reference: runs.media_reference,
            ..Runs::REAL_TIME
        };
        self.start(&all, useful, Urgency::Useful);
        Ok(all.holds(runs))
    }

    /// Queues the pipelines that may meet everything of what a real-time view may run, behind what
    /// views cannot render without. A reference view asks for its own ([`Self::ask`]).
    pub(crate) fn start_general(&self) {
        if self.compiler.get().is_some() {
            self.start(&self.set(MAY_ALL), Runs::REAL_TIME, Urgency::Useful);
        }
    }

    /// The set whose `kernels` a frame that may meet `may` runs, all from one set: the one made
    /// for `may` once their pipelines are ready, else the one that may meet everything where
    /// they are, else the one made for `may` after waiting for them, running queued loading jobs
    /// on this thread meanwhile.
    pub(crate) fn take(&self, may: u128, kernels: &[Masked]) -> Result<Arc<SupportSet>, Error> {
        let holds = |set: &SupportSet| kernels.iter().all(|&k| set.get(k).is_some());
        let exact = self.set(may);
        if holds(&exact) {
            return Ok(exact);
        }
        let all = self
            .sets
            .lock()
            .unwrap()
            .iter()
            .find(|s| s.may == MAY_ALL)
            .cloned();
        if let Some(all) = all.filter(|all| holds(all)) {
            return Ok(all);
        }
        for &kernel in kernels {
            self.wait(&exact, kernel)?;
        }
        Ok(exact)
    }

    fn wait(&self, set: &SupportSet, kernel: Masked) -> Result<(), Error> {
        let (device, loading) = match self.compiler.get() {
            Some((device, loading)) => (device, Some(&**loading)),
            None => (&self.device, None),
        };
        let (kernels, may) = (self.kernels, set.may);
        set.late(kernel).start(
            device,
            loading.map(|l| (l, Urgency::Needed)),
            move |d, _| compile(d, &kernels, kernel, may),
        );
        set.late(kernel).wait(loading).map(|_| ())
    }

    /// Waits for the pipelines of `runs` made for exactly `may`.
    pub(crate) fn wait_exact(&self, may: u128, runs: Runs) -> Result<(), Error> {
        let exact = self.set(may);
        for kernel in runs.kernels() {
            self.wait(&exact, kernel)?;
        }
        Ok(())
    }

    /// How many pipelines a frame or a caller waits for are still compiling: those asked for as
    /// needed that no pipeline that may meet everything stands in for ([`Self::take`]), but
    /// where `exact` (a caller that waits takes those made for its mask, [`Self::wait_exact`]).
    pub(crate) fn outstanding(&self, exact: bool) -> u32 {
        let sets = self.sets.lock().unwrap();
        let general = sets.iter().find(|s| s.may == MAY_ALL).filter(|_| !exact);
        let awaited = |s: &SupportSet, k: Masked| {
            s.late(k).needed() && !general.is_some_and(|g| g.get(k).is_some())
        };
        sets.iter()
            .map(|s| MASKED.into_iter().filter(|&k| awaited(s, k)).count())
            .sum::<usize>() as u32
    }
}
