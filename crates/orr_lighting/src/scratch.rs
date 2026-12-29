//! Memory that parts of a view's frame take in turn: the froxel light pass's records, which end with
//! it, and after it the layer guides and the slots of the view's paths. Each writes what it reads in
//! the frame, and the froxel passes order what they write after the frame before and the paths after
//! them.

use std::sync::Arc;

use orr_gpu::{Allocation, Device, GpuPtr, MemoryKind};

use crate::Error;

/// What takes ranges of a view's [`Scratch`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum Tenant {
    FroxelLight,
    LayerGuides,
    ViewPaths,
}

/// The tenants whose ranges hold at the same time, in the order they lie in; the sets overlap.
const PHASES: [&[Tenant]; 2] = [
    &[Tenant::FroxelLight],
    &[Tenant::LayerGuides, Tenant::ViewPaths],
];

/// The bytes a block holds unless one range needs more, which every device allocates at once.
const BLOCK_BYTES: u64 = 1 << 30;

/// What every range starts at a multiple of, in bytes.
const RANGE_ALIGN: u64 = 256;

/// A view's shared memory: blocks as large as the most a phase asks of each, made again when that
/// changes. Who holds a range keeps its block, so a frame's commands run on where they were
/// recorded.
pub(crate) struct Scratch {
    /// The phases overlap.
    aliasing: bool,
    blocks: Vec<Arc<Allocation<u8>>>,
    /// The bytes of each tenant's ranges, those the blocks are laid out for, and the ranges.
    asked: Sizes,
    laid_out: Sizes,
    placed: [Arc<[Range]>; 3],
}

/// Per tenant, the bytes of its ranges.
type Sizes = [Vec<u64>; 3];

/// Per tenant, the block and the offset in it of each of its ranges, `None` for one of no bytes.
type Offsets = [Vec<Option<(usize, u64)>>; 3];

/// A range of a [`Scratch`] or memory of its own, or nothing where no bytes were asked for.
pub(crate) struct Range {
    at: Option<(Arc<Allocation<u8>>, u64)>,
}

impl Range {
    /// `bytes` of memory of their own.
    pub(crate) fn of(device: &Device, bytes: u64, name: &str) -> Result<Self, Error> {
        let at = (bytes > 0)
            .then(|| device.gpu_malloc(MemoryKind::DeviceLocal, bytes, name))
            .transpose()?
            .map(|block| (Arc::new(block), 0));
        Ok(Self { at })
    }

    /// Its start, null for nothing.
    pub(crate) fn gpu<T>(&self) -> GpuPtr<T> {
        self.at.as_ref().map_or(GpuPtr::NULL, |(block, offset)| {
            block.gpu().offset(*offset).cast()
        })
    }
}

impl Scratch {
    /// Nothing yet. Without `aliasing` no two tenants share memory.
    pub(crate) fn new(aliasing: bool) -> Self {
        Self {
            aliasing,
            blocks: Vec::new(),
            asked: Sizes::default(),
            laid_out: Sizes::default(),
            placed: Default::default(),
        }
    }

    /// Has the next [`Self::place`], whichever tenant's it is, make room for `tenant`'s ranges of
    /// `bytes`, so that a frame lays out once what its passes place one after the other.
    pub(crate) fn ask(&mut self, tenant: Tenant, bytes: &[u64]) {
        let asked = &mut self.asked[tenant as usize];
        if asked != bytes {
            *asked = bytes.to_vec();
        }
    }

    /// `tenant`'s ranges of `bytes`: the ones it holds while neither they nor their blocks change,
    /// which the same [`Arc`] tells. The contents of new ones are undefined.
    pub(crate) fn place(
        &mut self,
        device: &Device,
        tenant: Tenant,
        bytes: &[u64],
    ) -> Result<Arc<[Range]>, Error> {
        self.ask(tenant, bytes);
        if self.laid_out != self.asked {
            self.lay_out(device)?;
        }
        Ok(Arc::clone(&self.placed[tenant as usize]))
    }

    /// Lays the ranges out again, over blocks made again where their size changes.
    fn lay_out(&mut self, device: &Device) -> Result<(), Error> {
        let (sizes, offsets) = lay_out(&self.asked, self.aliasing);
        let mut blocks = Vec::with_capacity(sizes.len());
        for (i, &bytes) in sizes.iter().enumerate() {
            blocks.push(match self.blocks.get(i).filter(|b| b.len() == bytes) {
                Some(block) => Arc::clone(block),
                None => Arc::new(device.gpu_malloc(
                    MemoryKind::DeviceLocal,
                    bytes,
                    "lighting scratch",
                )?),
            });
        }
        self.blocks = blocks;
        self.laid_out.clone_from(&self.asked);
        for (placed, offsets) in self.placed.iter_mut().zip(offsets) {
            let ranges: Arc<[Range]> = offsets
                .into_iter()
                .map(|at| Range {
                    at: at.map(|(block, offset)| (Arc::clone(&self.blocks[block]), offset)),
                })
                .collect();
            // The ranges before still hold their blocks, so no new one lies at an address of theirs.
            let at = |ranges: &[Range]| ranges.iter().map(Range::gpu::<u8>).collect::<Vec<_>>();
            if at(placed) != at(&ranges) {
                *placed = ranges;
            }
        }
        Ok(())
    }
}

/// The bytes of each block that hold the ranges `asked` for per tenant, and where they lie: each
/// phase's from the start on with `aliasing`, else after the ones of the phase before.
fn lay_out(asked: &Sizes, aliasing: bool) -> (Vec<u64>, Offsets) {
    let mut sizes: Vec<u64> = Vec::new();
    let mut offsets = Offsets::default();
    let (mut block, mut end) = (0, 0);
    for phase in PHASES {
        if aliasing {
            (block, end) = (0, 0);
        }
        for &tenant in phase {
            for &bytes in &asked[tenant as usize] {
                let at = (bytes > 0).then(|| {
                    if end > 0 && end + bytes > BLOCK_BYTES {
                        (block, end) = (block + 1, 0);
                    }
                    let start = end;
                    end = (start + bytes).next_multiple_of(RANGE_ALIGN);
                    sizes.resize(sizes.len().max(block + 1), 0);
                    sizes[block] = sizes[block].max(end);
                    (block, start)
                });
                offsets[tenant as usize].push(at);
            }
        }
    }
    (sizes, offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The light pass's ranges lie over the paths', each phase's own lie apart, and a phase past
    /// what a block holds goes on in the next. Without aliasing the light pass's lie apart too.
    #[test]
    fn phases_overlap_and_their_ranges_do_not() {
        let half = BLOCK_BYTES / 2;
        let asked = [
            vec![100, 0, 300],
            vec![1000],
            vec![half, half, 2 * BLOCK_BYTES],
        ];
        let (sizes, [light, layers, paths]) = lay_out(&asked, true);
        assert_eq!(light, [Some((0, 0)), None, Some((0, 256))]);
        assert_eq!(layers, [Some((0, 0))]);
        assert_eq!(paths, [Some((0, 1024)), Some((1, 0)), Some((2, 0))]);
        assert_eq!(sizes, [1024 + half, half, 2 * BLOCK_BYTES]);
        let (_, [light, layers, _]) = lay_out(&asked, false);
        assert_eq!(light, [Some((0, 0)), None, Some((0, 256))]);
        assert_eq!(layers, [Some((0, 768))]);
    }
}
