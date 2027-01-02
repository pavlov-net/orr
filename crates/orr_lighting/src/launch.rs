//! The path tracer (`path/plain.slang`): ray tracing pipelines made per mask, whose
//! raygen runs a source's paths from their start to their end, a launch per slice of them,
//! through the scene's hit records; and the memory a view's paths keep in them.

mod memory;
mod record;
mod stages;

pub(crate) use memory::{
    LaunchMemory, ListedLaunches, SlotLayout, SlotParts, SourceMemory, full_paths, full_slot_bytes,
    path_block, range_bytes, view_slot_bytes,
};
pub(crate) use stages::ready_common_code;
pub(crate) use stages::{PathPipeline, PathPipelines};
pub use stages::{PathStageSizes, Role, StageSize, first_launch_calls, path_stage_sizes};
