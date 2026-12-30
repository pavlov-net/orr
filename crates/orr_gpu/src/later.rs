//! Pipelines handed out before they are made.

use std::sync::{Arc, Mutex, OnceLock};

use crate::{
    ComputePipeline, Device, EntryPoint, Error, ExecutionSet, MeshPipeline, ShaderModule,
    ShaderStage, SpecData, Stage,
};

/// A pipeline a [`PipelineJobs`] job makes.
pub type PipelineJob = Box<dyn FnOnce() + Send>;

/// What a pipeline holds: the driver's object, or that a job or the first use makes it.
pub(crate) enum Later<T> {
    Made(T),
    Job(Arc<Slot<T>>),
}

impl<T> Later<T> {
    /// The driver's object, made here where nothing has made it yet, or why it could not be. Only
    /// one that ran out of memory is tried again.
    pub(crate) fn get(&self) -> Result<&T, Error> {
        match self {
            Self::Made(made) => Ok(made),
            Self::Job(slot) => slot.get(),
        }
    }

    pub(crate) fn is_made(&self) -> bool {
        match self {
            Self::Made(_) => true,
            Self::Job(slot) => slot.made.get().is_some(),
        }
    }
}

type Make<T> = Box<dyn Fn() -> Result<Later<T>, Error> + Send>;

/// A driver's object and how it is made. Whichever thread first needs it makes it, and the others
/// wait.
pub(crate) struct Slot<T> {
    made: OnceLock<Result<Later<T>, Error>>,
    /// `None` once `made` is set.
    make: Mutex<Option<Make<T>>>,
}

impl<T> Slot<T> {
    fn get(&self) -> Result<&T, Error> {
        let made = match self.made.get() {
            Some(made) => made,
            None => self.make()?,
        };
        match made {
            Ok(made) => made.get(),
            Err(e) => Err(e.clone()),
        }
    }

    fn make(&self) -> Result<&Result<Later<T>, Error>, Error> {
        let mut make = self.make.lock().expect("an earlier try panicked");
        if let Some(f) = &*make {
            let made = f();
            if let Err(e @ Error::OutOfMemory { .. }) = made {
                return Err(e);
            }
            let _ = self.made.set(made);
            *make = None;
        }
        Ok(self.made.get().expect("made above or by another thread"))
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
/// runs it; one that ran out of memory is tried again at its next use. Dropping a pipeline cancels
/// its job unless that has started.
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
        make: impl Fn(&Device) -> Result<MeshPipeline, Error> + Send + 'static,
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
        make: impl Fn(&Device) -> Result<ExecutionSet, Error> + Send + 'static,
    ) -> Result<ExecutionSet, Error> {
        stages.iter().try_for_each(|&s| find(s).map(drop))?;
        let device = self.device.clone();
        let made = self.later(move || Ok(make(&device)?.made));
        Ok(ExecutionSet { made })
    }

    fn later<T: Send + Sync + 'static>(
        &self,
        make: impl Fn() -> Result<Later<T>, Error> + Send + 'static,
    ) -> Later<T> {
        let slot = Arc::new(Slot {
            made: OnceLock::new(),
            make: Mutex::new(Some(Box::new(make))),
        });
        let queued = Arc::downgrade(&slot);
        (self.spawn)(Box::new(move || {
            if let Some(slot) = queued.upgrade()
                && let Err(e) = slot.get()
            {
                log::warn!("a pipeline was not made ahead of its use: {e}");
            }
        }));
        Later::Job(slot)
    }
}
