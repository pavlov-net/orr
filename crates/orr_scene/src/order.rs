//! Sorts lists that kernels wrote, so that a BLAS is built from its clusters in one order,
//! whatever order threads listed them in.

use orr_gpu::{CommandList, Device, DispatchArgs, GpuPtr, Hazards, KernelSet, Stages};

use crate::Result;
use crate::memory::UploadWindow;
use crate::pipelines::{PipelineId, Pipelines};
use crate::shaders::order::{SORT_BLOCK, SORT_WAYS_LOG2};
use crate::shaders::sort::{self, SortRoot};

/// The merges that sort up to `entries` entries, as `sort_merges` counts them.
pub(crate) fn merges(entries: u32) -> u32 {
    let blocks = entries.div_ceil(SORT_BLOCK).next_power_of_two();
    blocks.trailing_zeros().div_ceil(SORT_WAYS_LOG2)
}

/// A list on the GPU and what it takes to sort it.
#[derive(Clone, Copy)]
pub(crate) struct Sort {
    /// The list, and with any merges room for as many entries. The merges go between the two, and
    /// `sorted_list` is the one they end in.
    pub(crate) lists: [GpuPtr<[u32; 3]>; 2],
    /// Its entries.
    pub(crate) count: GpuPtr<u32>,
    /// What `write_sort_grids` wrote for them.
    pub(crate) grids: GpuPtr<DispatchArgs>,
    /// [`merges`] of as many entries as it can have.
    pub(crate) merges: u32,
}

/// The `sort` pipelines.
#[derive(Clone, Copy)]
pub(crate) struct SortKernels {
    sort_blocks: PipelineId,
    merge: PipelineId,
}

impl SortKernels {
    pub(crate) fn new(device: &Device, kernels: &KernelSet, p: &mut Pipelines) -> Result<Self> {
        let mut c = |entry| p.create(device, kernels, &sort::MODULE, entry, Default::default());
        Ok(Self {
            sort_blocks: c("sort_blocks")?,
            merge: c("merge")?,
        })
    }

    /// Sorts `lists` side by side. A barrier for what wrote them comes before, and the sorted
    /// lists can be read after.
    pub(crate) fn record(
        self,
        device: &Device,
        window: &UploadWindow,
        list: &mut CommandList<'_>,
        p: &Pipelines,
        lists: &[Sort],
    ) -> Result<()> {
        let root = |s: &Sort, merge: u32| {
            let [a, b] = s.lists;
            let (from, to) = if merge.is_multiple_of(2) {
                (a, b)
            } else {
                (b, a)
            };
            window.put_root(
                device,
                &SortRoot {
                    from,
                    to,
                    count: s.count,
                    run: SORT_BLOCK << (SORT_WAYS_LOG2 * merge),
                    _pad: 0,
                },
            )
        };
        let step = |list: &mut CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        for s in lists {
            list.dispatch_indirect(p.get(self.sort_blocks), root(s, 0)?, s.grids);
        }
        step(list);
        for m in 0..lists.iter().map(|s| s.merges).max().unwrap_or(0) {
            for s in lists.iter().filter(|s| m < s.merges) {
                list.dispatch_indirect(
                    p.get(self.merge),
                    root(s, m)?,
                    s.grids.offset(1 + u64::from(m)),
                );
            }
            step(list);
        }
        Ok(())
    }
}
