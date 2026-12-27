//! A source's paths recorded through the pipeline, in slices of its memory's slots.

use std::sync::atomic::{AtomicBool, Ordering};

use orr_gpu::{CommandList, Hazards, HitTable, Stages};

use super::memory::{ListedLaunches, SourceMemory};
use super::stages::PathPipeline;
use crate::shaders::path::common::{COMPANIONS_NONE, PATH_SOURCE_VIEW};
use crate::shaders::path::{LIGHT_FULL_PATHS, PATH_BOUNCE_LAUNCHES};
use crate::shaders::types::PathRoot;

/// Experiment: a pass for each kind of launch of a view's paths.
pub static LAUNCH_PASSES: AtomicBool = AtomicBool::new(false);

/// Ends the open pass for one of `kind` where [`LAUNCH_PASSES`] says so.
fn split(list: &mut CommandList<'_>, root: &PathRoot, kind: usize) {
    const VIEW: [&str; 5] = [
        "view paths",
        "view bounce rays",
        "view bounce ends",
        "view bounce vertices",
        "view rest",
    ];
    const FULL: [&str; 5] = [
        "full paths",
        "full bounce rays",
        "full bounce ends",
        "full bounce vertices",
        "full rest",
    ];
    if root.source == PATH_SOURCE_VIEW && LAUNCH_PASSES.load(Ordering::Relaxed) {
        let full = root.light_flags & LIGHT_FULL_PATHS != 0;
        list.end_pass();
        list.begin_pass(if full { FULL } else { VIEW }[kind], false);
    }
}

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
        // Only a view's paths keep their bounces, whose slots its background layer's take.
        let bounce = self
            .bounce
            .filter(|_| root.source == PATH_SOURCE_VIEW)
            .zip(memory.bounce_launches());
        let mut base = 0;
        while base < items {
            if base > 0 {
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            root.slice_base = base;
            root.slice_count = (items - base).min(memory.slots);
            let extent = [root.slice_count, 1, 1];
            if let Some(first) = first {
                split(list, &root, 0);
                list.trace_rays(&self.pipeline, first, hits, &root, extent);
                list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
            }
            if let Some((bounce, lists)) = bounce {
                let mut from = None;
                // Past its last bounce a path's ray still finds what ends it.
                for k in 0..PATH_BOUNCE_LAUNCHES.min(root.max_bounces + 1) {
                    let listed = lists.offset(u64::from(k)).cast();
                    root.launched = k;
                    for (kind, raygen) in [bounce.rays, bounce.ends].into_iter().enumerate() {
                        split(list, &root, 1 + kind);
                        match from {
                            None => list.trace_rays(&self.pipeline, raygen, hits, &root, extent),
                            Some(from) => {
                                list.trace_rays_indirect(&self.pipeline, raygen, hits, &root, from);
                            }
                        }
                        list.barrier(Stages::RAY, Stages::RAY, Hazards::DRAW_ARGUMENTS);
                    }
                    if k < root.max_bounces {
                        let vertices = bounce.vertices;
                        split(list, &root, 3);
                        list.trace_rays_indirect(&self.pipeline, vertices, hits, &root, listed);
                        list.barrier(Stages::RAY, Stages::RAY, Hazards::empty());
                    }
                    from = Some(listed);
                }
                root.launched = COMPANIONS_NONE;
            }
            split(list, &root, 4);
            list.trace_rays(&self.pipeline, raygen, hits, &root, extent);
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
