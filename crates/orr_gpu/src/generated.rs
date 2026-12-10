//! Device-generated command sequences, alike on every backend.

use bytemuck::{Pod, Zeroable};

use crate::{ExecutionSet, GpuPtr};

/// One sequence of [`CommandList::execute_generated`](crate::CommandList::execute_generated):
/// a pipeline of the execution set, the root pointer pushed for it and the workgroup counts of
/// its dispatch. Kernels write sequences with `store` of the `sequence` Slang module.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Sequence {
    /// The pipeline's index in the execution set.
    pub pipeline: u32,
    /// The root's address, low word first.
    pub root: [u32; 2],
    /// Workgroups along x, y and z: task workgroups for mesh sets, or mesh workgroups for
    /// pipelines without a task stage.
    pub groups: [u32; 3],
}

impl Sequence {
    /// A sequence that runs the set's pipeline `pipeline` with `root` over `groups` workgroups.
    pub fn new<R>(pipeline: u32, root: GpuPtr<R>, groups: [u32; 3]) -> Self {
        let a = root.address().0;
        Self {
            pipeline,
            root: [a as u32, (a >> 32) as u32],
            groups,
        }
    }
}

/// The kind of pipelines an execution set holds.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SetKind {
    /// Compute pipelines, dispatched outside rendering.
    Compute,
    /// Mesh pipelines, drawn inside rendering.
    Mesh,
}

/// One run of an execution set: `min(*count, max)` sequences read from [`Self::sequences`].
/// Each execute takes preprocess memory no earlier execute used.
#[derive(Clone, Copy)]
pub struct Generated<'a> {
    /// The pipelines the sequences pick from.
    pub set: &'a ExecutionSet,
    /// The sequences, with room for [`Self::max`].
    pub sequences: GpuPtr<Sequence>,
    /// How many sequences run, as the GPU wrote it; a count over [`Self::max`] runs
    /// [`Self::max`].
    pub count: GpuPtr<u32>,
    /// The most sequences the run takes.
    pub max: u32,
    /// Preprocess memory laid out as [`ExecutionSet::preprocess_layout`] gives for [`Self::max`].
    pub preprocess: GpuPtr<u8>,
}
