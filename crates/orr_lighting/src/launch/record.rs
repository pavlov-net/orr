//! A source's paths recorded through the pipeline, in slices of its memory's slots.

use orr_gpu::{CommandList, GpuPtr, Hazards, HitTable, Stages};

use super::memory::SourceMemory;
use super::stages::PathPipeline;
use crate::shaders::path::common::PATH_SOURCE_VIEW;
use crate::shaders::types::{LaunchHeader, PathRoot, RayList};

impl PathPipeline {
    /// Records `items` paths of `root`'s source, over `hits`, in slices of `memory`'s slots, each
    /// after the one before it. Orders nothing after them.
    pub(crate) fn record(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTable,
        root: &PathRoot,
        memory: &SourceMemory,
        items: u32,
    ) {
        let mut root = PathRoot {
            launch: memory.header.gpu(),
            ..*root
        };
        let raygen =
            self.raygens[root.source as usize].expect("the pipeline runs the root's source");
        let first = self.firsts[root.source as usize];
        // Only a view's paths keep their first bounces, whose slots its background layer's take.
        let bounce = self
            .bounce
            .filter(|_| root.source == PATH_SOURCE_VIEW)
            .zip(memory.bounce_launch());
        let mut base = 0;
        while base < items {
            if base > 0 {
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            root.slice_base = base;
            root.slice_count = (items - base).min(memory.slots);
            let extent = [root.slice_count, 1, 1];
            if let Some(first) = first {
                list.trace_rays(&self.pipeline, first, hits, &root, extent);
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            if let Some((bounce, listed)) = bounce {
                list.trace_rays(&self.pipeline, bounce.rays, hits, &root, extent);
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
                list.trace_rays(&self.pipeline, bounce.ends, hits, &root, extent);
                list.barrier(Stages::RAY, Stages::RAY, Hazards::DRAW_ARGUMENTS);
                list.trace_rays_indirect(&self.pipeline, bounce.vertices, hits, &root, listed);
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            list.trace_rays(&self.pipeline, raygen, hits, &root, extent);
            base += root.slice_count;
        }
    }
}

impl PathPipeline {
    /// Records `launches` launches of `root`'s source over `hits`, ordered where they reuse slots,
    /// launch $k$ over the slots of `header`, `slots` of them, from item $k \times \mathit{slots}$
    /// on, as wide as the first word of `extents[k]` on the GPU says, which a barrier with
    /// [`Hazards::DRAW_ARGUMENTS`] orders before them. Orders nothing after them.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_indirect(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTable,
        root: &PathRoot,
        header: GpuPtr<LaunchHeader>,
        slots: u32,
        extents: GpuPtr<RayList>,
        launches: u32,
    ) {
        let raygen =
            self.raygens[root.source as usize].expect("the pipeline runs the root's source");
        for k in 0..launches {
            if k > 0 {
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            let root = PathRoot {
                launch: header,
                slice_base: k * slots,
                slice_count: slots,
                ..*root
            };
            list.trace_rays_indirect(
                &self.pipeline,
                raygen,
                hits,
                &root,
                extents.offset(u64::from(k)).cast(),
            );
        }
    }
}
