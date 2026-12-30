//! Pipelines handed out before they are made.

use std::sync::{Arc, LazyLock};

use crate::{
    ComputePipeline, Device, EntryPoint, Error, ExecutionSet, MeshPipeline, ShaderModule,
    ShaderStage, SpecData, Stage,
};

/// A pipeline a [`PipelineJobs`] job makes.
pub type PipelineJob = Box<dyn FnOnce() + Send>;

/// What a pipeline holds: the driver's object, or that a job or the first use makes it. Whichever
/// thread first needs it makes it, and the others wait.
pub(crate) enum Later<T> {
    Made(T),
    Job(Arc<Lazy<T>>),
}

/// A driver's object that is made once, or why it could not be.
type Lazy<T> = LazyLock<Result<Later<T>, Error>, Make<T>>;
type Make<T> = Box<dyn FnOnce() -> Result<Later<T>, Error> + Send>;

impl<T> Later<T> {
    /// The driver's object, made here where nothing has made it yet, or why it could not be.
    pub(crate) fn get(&self) -> Result<&T, Error> {
        match self {
            Self::Made(made) => Ok(made),
            Self::Job(lazy) => match &***lazy {
                Ok(made) => made.get(),
                Err(e) => Err(e.clone()),
            },
        }
    }

    /// Whether the driver's object is there: false too where it could not be made.
    pub(crate) fn is_made(&self) -> bool {
        match self {
            Self::Made(_) => true,
            Self::Job(lazy) => matches!(LazyLock::get(lazy), Some(Ok(made)) if made.is_made()),
        }
    }
}

/// An entry point of a module, for the stage it is asked to be.
pub type JobStage<'a> = (&'static ShaderModule, &'a str, Stage);

/// The entry point, or an error that names what the module lacks.
fn find((module, entry, stage): JobStage<'_>) -> Result<&'static EntryPoint, Error> {
    module
        .entry_point(entry)
        .filter(|e| e.stage == stage)
        .ok_or_else(|| {
            Error::Shader(format!(
                "{} has no {stage:?} entry point {entry}",
                module.name
            ))
        })
}

/// Makes pipelines on other threads. Each is handed back at once and made by a job, or by the
/// first use where no job has come to it: a command list that runs one not made yet makes it, or
/// waits for the thread that is. A pipeline that cannot be made fails the submit of each list that
/// runs it, for as long as it is kept: nothing tries again. Dropping a pipeline cancels its job
/// unless that has started.
#[derive(Clone)]
pub struct PipelineJobs {
    device: Device,
    spawn: Arc<dyn Fn(PipelineJob) + Send + Sync>,
}

impl PipelineJobs {
    /// Makes pipelines on `device` in jobs handed to `spawn`, which returns without running them.
    /// It may drop one, whose pipeline its first use then makes: with [`drop`] for `spawn`, every
    /// one's does.
    pub fn new(device: &Device, spawn: impl Fn(PipelineJob) + Send + Sync + 'static) -> Self {
        Self {
            device: device.clone(),
            spawn: Arc::new(spawn),
        }
    }

    /// The device the pipelines are made on.
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// The compute pipeline of `module`'s `entry` specialized by `spec`, labeled `name`.
    pub fn compute(
        &self,
        module: &'static ShaderModule,
        entry: &str,
        spec: SpecData<'_>,
        name: &str,
    ) -> Result<ComputePipeline, Error> {
        let found = find((module, entry, Stage::Compute))?;
        let device = self.device.clone();
        let (entry, name) = (entry.to_owned(), name.to_owned());
        let (entries, bytes) = (spec.entries.to_vec(), spec.bytes.to_vec());
        let made = self.later(move || {
            let spec = SpecData {
                entries: &entries,
                bytes: &bytes,
            };
            let stage = ShaderStage::new(&device, module, &entry, spec)?;
            Ok(device.create_compute_pipeline(&stage, &name)?.made)
        });
        Ok(ComputePipeline::later(
            made,
            module.inline_root_bytes,
            found.workgroup,
        ))
    }

    /// The mesh pipeline that `make` creates of `stages` on the device it is given.
    pub fn mesh(
        &self,
        stages: &[JobStage<'_>],
        make: impl FnOnce(&Device) -> Result<MeshPipeline, Error> + Send + 'static,
    ) -> Result<MeshPipeline, Error> {
        stages.iter().try_for_each(|&s| find(s).map(drop))?;
        let device = self.device.clone();
        let made = self.later(move || Ok(make(&device)?.made));
        Ok(MeshPipeline { made })
    }

    /// The execution set that `make` creates of `stages` on the device it is given. Needs
    /// [`Caps::generated_commands`](crate::Caps::generated_commands).
    pub fn set(
        &self,
        stages: &[JobStage<'_>],
        make: impl FnOnce(&Device) -> Result<ExecutionSet, Error> + Send + 'static,
    ) -> Result<ExecutionSet, Error> {
        stages.iter().try_for_each(|&s| find(s).map(drop))?;
        let device = self.device.clone();
        let made = self.later(move || Ok(make(&device)?.made));
        Ok(ExecutionSet { made })
    }

    fn later<T: Send + Sync + 'static>(
        &self,
        make: impl FnOnce() -> Result<Later<T>, Error> + Send + 'static,
    ) -> Later<T> {
        let make: Make<T> = Box::new(make);
        let lazy = Arc::new(LazyLock::new(make));
        let queued = Arc::downgrade(&lazy);
        (self.spawn)(Box::new(move || {
            if let Some(lazy) = queued.upgrade()
                && let Err(e) = &**lazy
            {
                log::warn!("a pipeline was not made ahead of its use: {e}");
            }
        }));
        Later::Job(lazy)
    }
}
