//! A source's paths recorded through the pipeline, in slices of its memory's slots.

use orr_gpu::{CommandList, Hazards, HitTable, Stages};

use super::memory::{ListedLaunches, SourceMemory};
use super::stages::PathPipeline;
use crate::shaders::path::PATH_BOUNCE_LAUNCHES;
use crate::shaders::path::common::{COMPANIONS_NONE, PATH_SOURCE_VIEW, PATHS_LEFT, PATHS_RESUMED};
use crate::shaders::types::PathRoot;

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
        // Only a view's paths are listed for later launches: its background layer's take their slots.
        let lists = memory
            .bounce_launches()
            .filter(|_| root.source == PATH_SOURCE_VIEW);
        let bounce = self.bounce.zip(lists);
        let packed = lists.filter(|_| self.bounce.is_none());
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
            if let Some((bounce, lists)) = bounce {
                let mut from = None;
                let bounces = root.bounces >> 16;
                // Past its last bounce a path's ray still finds what ends it.
                for k in 0..PATH_BOUNCE_LAUNCHES.min(bounces + 1) {
                    let listed = lists.offset(u64::from(k)).cast();
                    root.launched = k;
                    for raygen in [bounce.rays, bounce.ends] {
                        match from {
                            None => list.trace_rays(&self.pipeline, raygen, hits, &root, extent),
                            Some(from) => {
                                list.trace_rays_indirect(&self.pipeline, raygen, hits, &root, from);
                            }
                        }
                        list.barrier(Stages::RAY, Stages::RAY, Hazards::DRAW_ARGUMENTS);
                    }
                    if k < bounces {
                        let vertices = bounce.vertices;
                        list.trace_rays_indirect(&self.pipeline, vertices, hits, &root, listed);
                        list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
                    }
                    from = Some(listed);
                }
                root.launched = COMPANIONS_NONE;
            }
            if packed.is_some() {
                root.launched = PATHS_LEFT;
            }
            list.trace_rays(&self.pipeline, raygen, hits, &root, extent);
            if let Some(lists) = packed {
                root.launched = PATHS_RESUMED;
                list.barrier(Stages::RAY, Stages::RAY, Hazards::DRAW_ARGUMENTS);
                list.trace_rays_indirect(&self.pipeline, raygen, hits, &root, lists.cast());
                root.launched = COMPANIONS_NONE;
            }
            base += root.slice_count;
        }
    }
}

impl PathPipeline {
    /// Records the launches of `root`'s source over `hits` that `listed` says, ordered where they
    /// reuse slots, launch $k$ from item $k \times \mathit{slots}$ on. A barrier with
    /// [`Hazards::DRAW_ARGUMENTS`] orders their extents before them. Orders nothing after them.
    pub(crate) fn record_indirect(
        &self,
        list: &mut CommandList<'_>,
        hits: &HitTable,
        root: &PathRoot,
        listed: &ListedLaunches,
    ) {
        let raygen =
            self.raygens[root.source as usize].expect("the pipeline runs the root's source");
        for k in 0..listed.launches {
            if k > 0 {
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            let root = PathRoot {
                launch: listed.header,
                slice_base: k * listed.slots,
                slice_count: listed.slots,
                ..*root
            };
            list.trace_rays_indirect(
                &self.pipeline,
                raygen,
                hits,
                &root,
                listed.extents.offset(u64::from(k)).cast(),
            );
        }
    }
}
