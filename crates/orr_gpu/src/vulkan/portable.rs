//! Ray tracing pipelines of code without [`Variant::cluster_structures`], which has no hit objects:
//! the shaders and records `orr_shaders.pipeline`'s portable form (`pipeline.portable.slang`) expects
//! beside those a [`RayPipelineDesc`] names.
//!
//! [`Variant::cluster_structures`]: crate::Variant::cluster_structures

use bytemuck::{Pod, Zeroable};
use orr_shaders::abi::PORTABLE_ENTRIES;

use super::ray::Shape;
use crate::{EntryPoint, GpuAddress, HitGroup, RayPipelineDesc, Stage, Tlas};

/// Bytes of a hit record's handle after the group's: the miss record of its closest-hit shader in
/// the first word, 0 for none.
pub(super) const HIT_HANDLE_BYTES: usize = 16;

/// Where a launch's records are, at the start of its raygen's record data (`PipelineTables` in
/// Slang).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct PipelineTables {
    pub(super) hits: GpuAddress,
    pub(super) misses: GpuAddress,
    pub(super) hit_stride: u32,
    pub(super) miss_stride: u32,
    pub(super) nothing: Tlas,
    /// The pipeline's own misses.
    pub(super) miss_count: u32,
    pub(super) reserved0: u32,
    /// Its own, in the record.
    pub(super) address: GpuAddress,
}

static ENTRIES: [EntryPoint; 3] = {
    const fn entry(i: usize, stage: Stage) -> EntryPoint {
        EntryPoint {
            name: PORTABLE_ENTRIES[i],
            spirv_name: PORTABLE_ENTRIES[i],
            stage,
            workgroup: [1; 3],
            record_bytes: 0,
            interface: 0,
        }
    }
    [
        entry(0, Stage::Miss),
        entry(1, Stage::ClosestHit),
        entry(2, Stage::AnyHit),
    ]
};

/// `shape`, what `desc` asks for, as the portable form's code takes it, with one more hit group for
/// [`RayPipeline::empty_hit_handle`](super::ray::RayPipeline::empty_hit_handle); and what each hit
/// group's handle ends with.
pub(super) fn reshape<'a>(
    desc: &RayPipelineDesc<'a>,
    mut shape: Shape<'a>,
) -> (Shape<'a>, Vec<[u8; HIT_HANDLE_BYTES]>) {
    // Every module with a raygen has the shaders, whatever its constants.
    let raygen = desc.stages[desc.raygens[0].record.stage as usize];
    let first = shape.stages.len() as u32;
    let [miss, hit, decide] = [first, first + 1, first + 2];
    for entry in &ENTRIES {
        shape.stages.push(crate::ShaderStage {
            spirv: &raygen.code.spirv,
            entry,
            label: c"",
            folded: false,
            ..raygen
        });
        shape.kinds.push(entry.stage);
    }
    shape.misses.insert(0, (miss, &[]));
    // Each closest-hit runs as a miss shader, with a record after the pipeline's own.
    let own = shape.misses.len();
    shape.hit_groups.push(HitGroup::default());
    let mut tails = Vec::with_capacity(shape.hit_groups.len());
    for group in &mut shape.hit_groups {
        let record = group.closest_hit.map_or(0, |stage| {
            let at = shape.misses[own..].iter().position(|m| m.0 == stage);
            own + at.unwrap_or_else(|| {
                shape.kinds[stage as usize] = Stage::Miss;
                shape.misses.push((stage, &[]));
                shape.misses.len() - 1 - own
            })
        });
        let mut tail = [0; HIT_HANDLE_BYTES];
        tail[..4].copy_from_slice(&(record as u32).to_le_bytes());
        tails.push(tail);
        *group = HitGroup {
            closest_hit: Some(hit),
            any_hit: group.any_hit.or(Some(decide)),
            intersection: group.intersection,
        };
    }
    (shape, tails)
}
