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
#[derive(Default)]
pub(crate) struct Scratch {
    blocks: Vec<Arc<Allocation<u8>>>,
    /// The bytes of each tenant's ranges, and the ranges.
    asked: [Vec<u64>; 3],
    placed: [Arc<[Range]>; 3],
}

/// Per tenant, the block and the offset in it of each of its ranges, `None` for one of no bytes.
type Offsets = [Vec<Option<(usize, u64)>>; 3];

/// A range of a [`Scratch`] or memory of its own, or nothing where no bytes were asked for.
pub(crate) struct Range {
    at: Option<(Arc<Allocation<u8>>, u64)>,
}

impl PartialEq for Range {
    fn eq(&self, other: &Self) -> bool {
        match (&self.at, &other.at) {
            (Some((a, i)), Some((b, j))) => Arc::ptr_eq(a, b) && i == j,
            (None, None) => true,
            _ => false,
        }
    }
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
    /// `tenant`'s ranges of `bytes`: the ones it holds while neither they nor their blocks change,
    /// which the same [`Arc`] tells. The contents of new ones are undefined.
    pub(crate) fn place(
        &mut self,
        device: &Device,
        tenant: Tenant,
        bytes: &[u64],
    ) -> Result<Arc<[Range]>, Error> {
        let t = tenant as usize;
        if self.asked[t] != bytes {
            let before = std::mem::replace(&mut self.asked[t], bytes.to_vec());
            if let Err(e) = self.lay_out(device) {
                self.asked[t] = before;
                return Err(e);
            }
        }
        Ok(Arc::clone(&self.placed[t]))
    }

    /// Lays the ranges out again, over blocks made again where their size changes.
    fn lay_out(&mut self, device: &Device) -> Result<(), Error> {
        let (sizes, offsets) = lay_out(&self.asked);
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
        for (placed, offsets) in self.placed.iter_mut().zip(offsets) {
            let ranges: Arc<[Range]> = offsets
                .into_iter()
                .map(|at| Range {
                    at: at.map(|(block, offset)| (Arc::clone(&self.blocks[block]), offset)),
                })
                .collect();
            if *placed != ranges {
                *placed = ranges;
            }
        }
        Ok(())
    }
}

/// The bytes of each block that hold the ranges `asked` for per tenant, and where they lie.
fn lay_out(asked: &[Vec<u64>; 3]) -> (Vec<u64>, Offsets) {
    let mut sizes: Vec<u64> = Vec::new();
    let mut offsets = Offsets::default();
    for phase in PHASES {
        let (mut block, mut end) = (0, 0);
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
    /// what a block holds goes on in the next.
    #[test]
    fn phases_overlap_and_their_ranges_do_not() {
        let half = BLOCK_BYTES / 2;
        let asked = [
            vec![100, 0, 300],
            vec![1000],
            vec![half, half, 2 * BLOCK_BYTES],
        ];
        let (sizes, [light, layers, paths]) = lay_out(&asked);
        assert_eq!(light, [Some((0, 0)), None, Some((0, 256))]);
        assert_eq!(layers, [Some((0, 0))]);
        assert_eq!(paths, [Some((0, 1024)), Some((1, 0)), Some((2, 0))]);
        assert_eq!(sizes, [1024 + half, half, 2 * BLOCK_BYTES]);
    }
}
