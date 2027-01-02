//! Compute and mesh pipelines created through `Scenes`, which hot reload replaces when their
//! kernels change.

use std::ptr;
use std::sync::Arc;

use orr_gpu::{
    Code, ColorTarget, ComputePipeline, DepthTarget, Device, ExecutionSet, JobStage, KernelSet,
    MeshPipeline, MeshPipelineDesc, PipelineJobs, RasterState, ShaderModule, ShaderStage, SpecData,
    SpecEntry, Stage,
};

use crate::features::SURFACE_MAY;
use crate::shaders::{
    animation, emissive, group_shift, group_turn, gusts, instance_page, page_motion, sbt,
    transparency, upload, wind, world,
};
use crate::{Loading, Result, SceneFeatures, Urgency};

/// A compute pipeline of [`crate::Scenes::compute_pipeline`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PipelineId(u32);

/// A mesh pipeline of [`crate::Scenes::mesh_pipeline`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MeshPipelineId(u32);

/// A mesh pipeline of one module: its entry points and what it draws into.
#[derive(Clone, Copy, Debug)]
pub struct MeshStages<'a> {
    /// The task stage's entry point; `None` for none.
    pub task: Option<&'a str>,
    /// The mesh stage's entry point.
    pub mesh: &'a str,
    /// `None`: no pixel stage; only depth is written.
    pub pixel: Option<&'a str>,
    /// Color targets in attachment order.
    pub colors: &'a [ColorTarget],
    /// The depth target; `None` for none.
    pub depth: Option<DepthTarget>,
    /// Rasterizer state.
    pub raster: RasterState,
    /// Rasterization samples per pixel: 1, or more for pipelines with no targets.
    pub samples: u32,
}

impl<'a> MeshStages<'a> {
    /// A mesh stage alone: no targets, default raster state, one sample.
    pub fn new(mesh: &'a str) -> Self {
        Self {
            task: None,
            mesh,
            pixel: None,
            colors: &[],
            depth: None,
            raster: RasterState::default(),
            samples: 1,
        }
    }
}

/// What hot reload did to a kernel, reported at the step 1 that applied it.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ReloadReport {
    /// The kernel's pipelines run its new SPIR-V from this frame on.
    Swapped {
        /// The kernel's name.
        kernel: &'static str,
        /// The pipelines that swapped to it.
        pipelines: u32,
    },
    /// The kernel failed to compile, with the file and line, or needs a rebuild ("rebuild
    /// required"); its pipelines keep running the SPIR-V they had.
    Rejected {
        /// The kernel's name.
        kernel: &'static str,
        /// Why: the compiler's message, or "rebuild required".
        reason: String,
    },
}

/// What a recipe makes: a compute pipeline, an execution set holding the pipeline alone, which
/// device-generated sequences run, or a mesh pipeline.
pub(crate) enum Made {
    Pipeline(ComputePipeline),
    Set(ExecutionSet),
    Mesh(MeshPipeline),
}

/// What a recipe makes of its module.
enum Kind {
    Compute {
        entry: String,
        spec_entries: Vec<SpecEntry>,
        spec_bytes: Vec<u8>,
        set: bool,
    },
    Mesh {
        task: Option<String>,
        mesh: String,
        pixel: Option<String>,
        colors: Vec<ColorTarget>,
        depth: Option<DepthTarget>,
        raster: RasterState,
        samples: u32,
    },
}

/// How a pipeline was made, so a reload can make it again from new SPIR-V.
pub(crate) struct Recipe {
    pub(crate) module: &'static ShaderModule,
    kind: Kind,
}

impl Recipe {
    /// `module`'s compute `entry` specialized by `spec`, or with `set` an execution set holding
    /// it alone.
    pub(crate) fn compute(
        module: &'static ShaderModule,
        entry: &str,
        spec: SpecData<'_>,
        set: bool,
    ) -> Self {
        Self {
            module,
            kind: Kind::Compute {
                entry: entry.to_owned(),
                spec_entries: spec.entries.to_vec(),
                spec_bytes: spec.bytes.to_vec(),
                set,
            },
        }
    }

    /// The pipeline or set, from a reload's `code` in place of the module's when given.
    pub(crate) fn create(
        &self,
        device: &Device,
        code: Option<&Code>,
    ) -> std::result::Result<Made, orr_gpu::Error> {
        let stage = |entry: &str, spec| match code {
            Some(code) => ShaderStage::with_code(self.module, code, entry, spec),
            None => ShaderStage::new(device, self.module, entry, spec),
        };
        let name = self.module.name;
        Ok(match &self.kind {
            Kind::Compute {
                entry,
                spec_entries,
                spec_bytes,
                set,
            } => {
                let spec = SpecData {
                    entries: spec_entries,
                    bytes: spec_bytes,
                };
                let stage = stage(entry, spec)?;
                if *set {
                    Made::Set(device.create_compute_set(&[stage], name)?)
                } else {
                    Made::Pipeline(device.create_compute_pipeline(&stage, name)?)
                }
            }
            Kind::Mesh {
                task,
                mesh,
                pixel,
                colors,
                depth,
                raster,
                samples,
            } => {
                let optional = |entry: &Option<String>| {
                    entry
                        .as_deref()
                        .map(|e| stage(e, SpecData::default()))
                        .transpose()
                };
                let desc = MeshPipelineDesc {
                    task: optional(task)?,
                    mesh: stage(mesh, SpecData::default())?,
                    pixel: optional(pixel)?,
                    colors,
                    depth: *depth,
                    raster: *raster,
                    samples: *samples,
                };
                Made::Mesh(device.create_mesh_pipeline(&desc, name)?)
            }
        })
    }

    /// What [`Self::create`] makes of the module's own code, made by one of `jobs`.
    fn queue(self: &Arc<Self>, jobs: &PipelineJobs) -> Result<Made> {
        let recipe = Arc::clone(self);
        Ok(match &self.kind {
            Kind::Compute {
                entry,
                spec_entries,
                spec_bytes,
                set: false,
            } => {
                let spec = SpecData {
                    entries: spec_entries,
                    bytes: spec_bytes,
                };
                Made::Pipeline(jobs.compute(self.module, entry, spec, self.module.name)?)
            }
            Kind::Compute {
                entry, set: true, ..
            } => {
                let stages = [(self.module, entry.as_str(), Stage::Compute)];
                Made::Set(
                    jobs.set(&stages, move |device| {
                        match recipe.create(device, None)? {
                            Made::Set(set) => Ok(set),
                            _ => unreachable!("the recipe of a set"),
                        }
                    })?,
                )
            }
            Kind::Mesh {
                task, mesh, pixel, ..
            } => {
                let stages: Vec<JobStage<'_>> = [
                    (task.as_ref(), Stage::Task),
                    (Some(mesh), Stage::Mesh),
                    (pixel.as_ref(), Stage::Pixel),
                ]
                .into_iter()
                .filter_map(|(entry, stage)| Some((self.module, entry?.as_str(), stage)))
                .collect();
                Made::Mesh(jobs.mesh(
                    &stages,
                    move |device| match recipe.create(device, None)? {
                        Made::Mesh(pipeline) => Ok(pipeline),
                        _ => unreachable!("the recipe of a mesh pipeline"),
                    },
                )?)
            }
        })
    }
}

/// orr_scene's own pipelines.
pub(crate) struct Own {
    pub(crate) scatter: PipelineId,
    pub(crate) rebase: PipelineId,
    /// Moves a moved group's previous transforms to its new anchor.
    pub(crate) shift_group: PipelineId,
    /// Turns the buffers of the groups of [`Tables::turned`](crate::scene::Tables::turned).
    pub(crate) turn_groups: PipelineId,
    /// Carries the gusts over a wind field.
    pub(crate) carry_gusts: PipelineId,
    pub(crate) sway: PipelineId,
    /// Picks the copies whose joints may turn past their bounds, before `exceed_joints`.
    pub(crate) exceed: PipelineId,
    /// How far they do, before `sway`.
    pub(crate) exceed_joints: PipelineId,
    pub(crate) emissive_instances: PipelineId,
    pub(crate) emissive_layout: PipelineId,
    pub(crate) emissive_blocks: PipelineId,
    pub(crate) emissive_producers: PipelineId,
    pub(crate) emissive_entries: PipelineId,
    pub(crate) animate: PipelineId,
    /// `animate` for scenes with no zone tree ([`SceneFeatures::ZONES`] clear).
    pub(crate) animate_zoneless: PipelineId,
    pub(crate) recycle_run_states: PipelineId,
    pub(crate) aggregates: PipelineId,
    /// List the blocks of slots a frame walks, before and after `aggregates`, and size the grid.
    pub(crate) awake_blocks: PipelineId,
    pub(crate) wake_blocks: PipelineId,
    pub(crate) size_blocks: PipelineId,
    pub(crate) composite: PipelineId,
    pub(crate) expand_page: PipelineId,
    pub(crate) page_motion: PipelineId,
    /// `sbt.slang`'s writers of a hit table's runs and of its producer rows.
    pub(crate) hit_runs: PipelineId,
}

/// Each is made by a job on the loading side, or by the first use where no worker has come to
/// it; one created after its module reloaded is made at once.
pub(crate) struct Pipelines {
    loading: Arc<Loading>,
    pub(crate) recipes: Vec<Arc<Recipe>>,
    list: Vec<Made>,
    /// The latest reloaded SPIR-V of each module that has reloaded.
    code: Vec<(&'static ShaderModule, Arc<Code>)>,
    pub(crate) own: Own,
}

impl Pipelines {
    pub(crate) fn new(
        device: &Device,
        kernels: &KernelSet,
        loading: &Arc<Loading>,
    ) -> Result<Self> {
        let mut p = Self {
            loading: Arc::clone(loading),
            recipes: Vec::new(),
            list: Vec::new(),
            code: Vec::new(),
            own: Own {
                scatter: PipelineId(0),
                rebase: PipelineId(0),
                shift_group: PipelineId(0),
                turn_groups: PipelineId(0),
                carry_gusts: PipelineId(0),
                sway: PipelineId(0),
                exceed: PipelineId(0),
                exceed_joints: PipelineId(0),
                expand_page: PipelineId(0),
                page_motion: PipelineId(0),
                emissive_instances: PipelineId(0),
                emissive_layout: PipelineId(0),
                emissive_blocks: PipelineId(0),
                emissive_producers: PipelineId(0),
                emissive_entries: PipelineId(0),
                animate: PipelineId(0),
                animate_zoneless: PipelineId(0),
                recycle_run_states: PipelineId(0),
                aggregates: PipelineId(0),
                awake_blocks: PipelineId(0),
                wake_blocks: PipelineId(0),
                size_blocks: PipelineId(0),
                composite: PipelineId(0),
                hit_runs: PipelineId(0),
            },
        };
        let none = SpecData::default();
        p.own = Own {
            scatter: p.create(device, kernels, &upload::MODULE, "scatter", none)?,
            rebase: p.create(device, kernels, &world::MODULE, "rebase_lights", none)?,
            shift_group: p.create(device, kernels, &group_shift::MODULE, "shift", none)?,
            turn_groups: p.create(device, kernels, &group_turn::MODULE, "turn", none)?,
            carry_gusts: p.create(device, kernels, &gusts::MODULE, "carry", none)?,
            sway: p.create(device, kernels, &wind::MODULE, "sway", none)?,
            exceed: p.create(device, kernels, &wind::MODULE, "exceed", none)?,
            exceed_joints: p.create(device, kernels, &wind::MODULE, "exceed_joints", none)?,
            expand_page: p.create(device, kernels, &instance_page::MODULE, "expand", none)?,
            page_motion: p.create(device, kernels, &page_motion::MODULE, "motion", none)?,
            emissive_instances: p.create(device, kernels, &emissive::MODULE, "instances", none)?,
            emissive_layout: p.create(device, kernels, &emissive::MODULE, "layout_blocks", none)?,
            emissive_blocks: p.create(device, kernels, &emissive::MODULE, "sum_blocks", none)?,
            emissive_producers: p.create(device, kernels, &emissive::MODULE, "producers", none)?,
            emissive_entries: p.create(device, kernels, &emissive::MODULE, "entries", none)?,
            animate: p.create(device, kernels, &animation::MODULE, "animate", none)?,
            animate_zoneless: p.create(
                device,
                kernels,
                &animation::MODULE,
                "animate",
                SpecData {
                    entries: &SURFACE_MAY,
                    bytes: &SceneFeatures::ZONES.ruled_out(),
                },
            )?,
            recycle_run_states: p.create(
                device,
                kernels,
                &animation::MODULE,
                "recycle_run_states",
                none,
            )?,
            aggregates: p.create(device, kernels, &animation::MODULE, "aggregates", none)?,
            awake_blocks: p.create(device, kernels, &animation::MODULE, "awake_blocks", none)?,
            wake_blocks: p.create(device, kernels, &animation::MODULE, "wake_blocks", none)?,
            size_blocks: p.create(device, kernels, &animation::MODULE, "size_blocks", none)?,
            composite: p.create(device, kernels, &transparency::MODULE, "composite", none)?,
            hit_runs: p.create(device, kernels, &sbt::MODULE, "runs", none)?,
        };
        Ok(p)
    }

    /// The pipeline of `own`'s `entry`, from `kernels`' module of the same kernel when
    /// it holds one, and from the module's latest reload when it has reloaded.
    pub(crate) fn create(
        &mut self,
        device: &Device,
        kernels: &KernelSet,
        own: &'static ShaderModule,
        entry: &str,
        spec: SpecData<'_>,
    ) -> Result<PipelineId> {
        let recipe = Recipe::compute(kernels.module(own)?, entry, spec, false);
        Ok(PipelineId(self.make(device, recipe, Urgency::Useful)?))
    }

    /// As [`Pipelines::create`], the kernel that may meet everything and that views run only
    /// while the one made for what they meet isn't ready: made behind everything else, and with
    /// `set` an execution set holding the pipeline alone, which needs `Caps::generated_commands`.
    pub(crate) fn create_general(
        &mut self,
        device: &Device,
        kernels: &KernelSet,
        own: &'static ShaderModule,
        entry: &str,
        spec: SpecData<'_>,
        set: bool,
    ) -> Result<PipelineId> {
        let recipe = Recipe::compute(kernels.module(own)?, entry, spec, set);
        Ok(PipelineId(self.make(device, recipe, Urgency::Idle)?))
    }

    /// The mesh pipeline of `own`'s `stages`, from `kernels`' module of the same kernel
    /// when it holds one, and from the module's latest reload when it has reloaded.
    pub(crate) fn create_mesh(
        &mut self,
        device: &Device,
        kernels: &KernelSet,
        own: &'static ShaderModule,
        stages: &MeshStages<'_>,
    ) -> Result<MeshPipelineId> {
        let kind = Kind::Mesh {
            task: stages.task.map(str::to_owned),
            mesh: stages.mesh.to_owned(),
            pixel: stages.pixel.map(str::to_owned),
            colors: stages.colors.to_vec(),
            depth: stages.depth,
            raster: stages.raster,
            samples: stages.samples,
        };
        let recipe = Recipe {
            module: kernels.module(own)?,
            kind,
        };
        Ok(MeshPipelineId(self.make(
            device,
            recipe,
            Urgency::Useful,
        )?))
    }

    /// Makes `recipe`, in a job of `urgency` unless its module has reloaded, and returns its
    /// place in the list.
    fn make(&mut self, device: &Device, recipe: Recipe, urgency: Urgency) -> Result<u32> {
        let recipe = Arc::new(recipe);
        let made = match self.code_of(recipe.module) {
            Some(code) => recipe.create(device, Some(&code))?,
            None => recipe.queue(&self.loading.pipeline_jobs(device, urgency))?,
        };
        self.recipes.push(recipe);
        self.list.push(made);
        Ok(self.list.len() as u32 - 1)
    }

    pub(crate) fn get(&self, id: PipelineId) -> &ComputePipeline {
        match &self.list[id.0 as usize] {
            Made::Pipeline(p) => p,
            _ => panic!("{id:?} is not a compute pipeline"),
        }
    }

    pub(crate) fn set(&self, id: PipelineId) -> &ExecutionSet {
        match &self.list[id.0 as usize] {
            Made::Set(s) => s,
            _ => panic!("{id:?} is not an execution set"),
        }
    }

    pub(crate) fn mesh(&self, id: MeshPipelineId) -> &MeshPipeline {
        match &self.list[id.0 as usize] {
            Made::Mesh(p) => p,
            _ => panic!("{id:?} is not a mesh pipeline"),
        }
    }

    /// Puts `made` in recipe `index`'s place. The old pipeline or set is destroyed once the
    /// work submitted before it was replaced has completed.
    #[cfg_attr(not(feature = "hot-reload"), allow(dead_code))]
    pub(crate) fn replace(&mut self, index: usize, made: Made) {
        self.list[index] = made;
    }

    /// Records the SPIR-V `module` reloaded to, for pipelines created after the reload.
    #[cfg_attr(not(feature = "hot-reload"), allow(dead_code))]
    pub(crate) fn reloaded(&mut self, module: &'static ShaderModule, code: Arc<Code>) {
        match self.code.iter_mut().find(|(m, _)| ptr::eq(*m, module)) {
            Some((_, c)) => *c = code,
            None => self.code.push((module, code)),
        }
    }

    /// The SPIR-V `module` last reloaded to; none while it runs the build's.
    pub(crate) fn code_of(&self, module: &'static ShaderModule) -> Option<Arc<Code>> {
        self.code
            .iter()
            .find(|(m, _)| ptr::eq(*m, module))
            .map(|(_, c)| Arc::clone(c))
    }
}
