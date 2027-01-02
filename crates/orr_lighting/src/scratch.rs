//! Memory that parts of a frame take in turn: in each view the froxel light pass's records, which
//! end with it, the slots of the caustic photons, and after them the layer guides and the slots of
//! the view's paths and update paths; and then the same parts of the next view. Each writes what it
//! reads in the frame, and the froxel passes order what they write after all before them and the
//! photons and paths after them.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use orr_gpu::{Allocation, Device, GpuPtr, MemoryKind};

use crate::Error;

/// What takes ranges of a view's [`Scratch`].
#[derive(Clone, Copy, Debug)]
pub(crate) enum Tenant {
    FullPaths,
    FroxelLight,
    Photons,
    LayerGuides,
    ViewPaths,
    UpdatePaths,
}

const TENANTS: usize = Tenant::UpdatePaths as usize + 1;

/// The tenants whose ranges hold at the same time, in the order they lie in; the sets overlap. The
/// full paths' lie before them all: the froxel light pass walks its jobs in them, and the paths run
/// in them after it.
const PHASES: [&[Tenant]; 3] = [
    &[Tenant::FroxelLight],
    &[Tenant::Photons],
    &[Tenant::LayerGuides, Tenant::ViewPaths, Tenant::UpdatePaths],
];

/// The bytes a block holds unless one range needs more, which every device allocates at once.
const BLOCK_BYTES: u64 = 1 << 30;

/// What every range starts at a multiple of, in bytes.
const RANGE_ALIGN: u64 = 256;

/// Device memory that the lighting of views takes in turn, as much as the view that needs the most.
/// The views made over one ([`LightingView::new`](crate::LightingView::new)) are recorded one after
/// another: all that reads a view's lighting, the guide resolve and the frosted-glass term included,
/// comes before the next view's [`record_media`](crate::LightingKernels::record_media) in submission
/// order.
#[derive(Clone)]
pub struct LightingScratch {
    aliasing: bool,
    blocks: Arc<Mutex<Blocks>>,
}

impl LightingScratch {
    /// Holds no memory until a view's lighting records. Without `aliasing` no two passes share any,
    /// neither one view's nor two views'.
    pub fn new(aliasing: bool) -> Self {
        Self {
            aliasing,
            blocks: Arc::default(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Blocks> {
        self.blocks.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The blocks of a [`LightingScratch`], each as large as the most any view asks of it, made again
/// when that changes. A block let go of stays for the commands recorded until then, and no view
/// keeps one: each looks up where its ranges lie as it records.
#[derive(Default)]
struct Blocks {
    held: Vec<Allocation<u8>>,
    /// The bytes of each block that the views take, by the number each got.
    views: BTreeMap<u64, Vec<u64>>,
    next_view: u64,
    /// How often a block was made again or a view let go of them.
    changes: u64,
}

impl Blocks {
    /// Makes room for `view` to take `sizes` of the blocks, or leaves them as they were.
    fn take(&mut self, device: &Device, view: u64, sizes: Vec<u64>) -> Result<(), Error> {
        let others = self.views.iter().filter(|(v, _)| **v != view);
        let most = most(others.map(|(_, sizes)| sizes).chain([&sizes]));
        self.fit(device, &most)?;
        self.views.insert(view, sizes);
        Ok(())
    }

    /// Makes the blocks that are not of `sizes` again. One that only has to shrink stays as it is
    /// where the device has no room for a smaller one beside it.
    fn fit(&mut self, device: &Device, sizes: &[u64]) -> Result<(), Error> {
        let mut made = Vec::new();
        for (i, &bytes) in sizes.iter().enumerate() {
            let held = self.held.get(i).map_or(0, Allocation::len);
            if held == bytes {
                continue;
            }
            match device.gpu_malloc(MemoryKind::DeviceLocal, bytes, "lighting scratch") {
                Ok(block) => made.push((i, block)),
                Err(e) if held < bytes => return Err(e.into()),
                Err(_) => {}
            }
        }
        if !made.is_empty() {
            self.changes += 1;
        }
        self.held.truncate(sizes.len());
        for (i, block) in made {
            if i < self.held.len() {
                self.held[i] = block;
            } else {
                self.held.push(block);
            }
        }
        Ok(())
    }
}

/// The most that any of `views` takes of each block.
fn most<'a>(views: impl Iterator<Item = &'a Vec<u64>>) -> Vec<u64> {
    let mut most = Vec::new();
    for sizes in views {
        most.resize(most.len().max(sizes.len()), 0);
        for (most, &bytes) in most.iter_mut().zip(sizes) {
            *most = bytes.max(*most);
        }
    }
    most
}

/// A view's ranges of a [`LightingScratch`].
pub(crate) struct Scratch {
    device: Device,
    shared: LightingScratch,
    view: u64,
    /// The bytes of each tenant's ranges, and the ranges laid out for them.
    asked: Sizes,
    /// [`Blocks::changes`] as the ranges were laid out; none once another size was asked for.
    laid_out: Option<u64>,
    placed: [Arc<[Range]>; TENANTS],
}

/// Per tenant, the bytes of its ranges.
type Sizes = [Vec<u64>; TENANTS];

/// Per tenant, the block and the offset in it of each of its ranges, `None` for one of no bytes.
type Offsets = [Vec<Option<(usize, u64)>>; TENANTS];

/// Where a range of a [`Scratch`] starts, null where no bytes were asked for, and its bytes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct Range {
    start: GpuPtr<u8>,
    pub(crate) bytes: u64,
}

impl Range {
    pub(crate) fn gpu<T>(self) -> GpuPtr<T> {
        self.start.cast()
    }
}

impl Scratch {
    /// Nothing yet, for a view beside those that `shared` holds.
    pub(crate) fn new(device: &Device, shared: &LightingScratch) -> Self {
        let shared = if shared.aliasing {
            shared.clone()
        } else {
            LightingScratch::new(false)
        };
        let mut blocks = shared.lock();
        let view = blocks.next_view;
        blocks.next_view += 1;
        drop(blocks);
        Self {
            device: device.clone(),
            shared,
            view,
            asked: Sizes::default(),
            laid_out: None,
            placed: Default::default(),
        }
    }

    /// Has the next [`Self::place`], whichever tenant's it is, make room for `tenant`'s ranges of
    /// `bytes`, so that a frame lays out once what its passes place one after the other.
    pub(crate) fn ask(&mut self, tenant: Tenant, bytes: &[u64]) {
        let asked = &mut self.asked[tenant as usize];
        if asked != bytes {
            *asked = bytes.to_vec();
            self.laid_out = None;
        }
    }

    /// `tenant`'s ranges of `bytes`, for what the view records until the next call. The contents of
    /// ones that lie elsewhere than in the last frame are undefined.
    pub(crate) fn place(&mut self, tenant: Tenant, bytes: &[u64]) -> Result<Arc<[Range]>, Error> {
        self.ask(tenant, bytes);
        self.placed(tenant)
    }

    /// As [`Self::place`], of the bytes `tenant` last asked for.
    pub(crate) fn placed(&mut self, tenant: Tenant) -> Result<Arc<[Range]>, Error> {
        self.follow()?;
        Ok(Arc::clone(&self.placed[tenant as usize]))
    }

    /// As [`Self::place`], of several tenants, which hold together.
    pub(crate) fn place_all<const N: usize>(
        &mut self,
        ranges: [(Tenant, Vec<u64>); N],
    ) -> Result<[Arc<[Range]>; N], Error> {
        for (tenant, bytes) in &ranges {
            self.ask(*tenant, bytes);
        }
        self.follow()?;
        Ok(ranges.map(|(tenant, _)| Arc::clone(&self.placed[tenant as usize])))
    }

    /// Lays the ranges out again where what was asked for or the blocks have changed.
    fn follow(&mut self) -> Result<(), Error> {
        let mut blocks = self.shared.lock();
        if self.laid_out == Some(blocks.changes) {
            return Ok(());
        }
        let (sizes, offsets) = lay_out(&self.asked, self.shared.aliasing);
        blocks.take(&self.device, self.view, sizes)?;
        self.laid_out = Some(blocks.changes);
        for ((placed, offsets), bytes) in self.placed.iter_mut().zip(offsets).zip(&self.asked) {
            let range = |(at, &bytes): (Option<(usize, u64)>, &u64)| Range {
                start: at.map_or(GpuPtr::NULL, |(block, offset)| {
                    blocks.held[block].gpu().offset(offset)
                }),
                bytes,
            };
            *placed = offsets.into_iter().zip(bytes).map(range).collect();
        }
        Ok(())
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let mut blocks = self.shared.lock();
        blocks.views.remove(&self.view);
        if blocks.views.is_empty() {
            blocks.held.clear();
        }
        // The next view to record has the blocks fit those that stay, and one made in this one's
        // place before then.
        blocks.changes += 1;
    }
}

/// The bytes of each block that hold the ranges `asked` for per tenant, and where they lie: the
/// full paths' from the start on and each phase's after them with `aliasing`, else after the ones
/// of the phase before.
fn lay_out(asked: &Sizes, aliasing: bool) -> (Vec<u64>, Offsets) {
    let mut sizes: Vec<u64> = Vec::new();
    let mut offsets = Offsets::default();
    let mut place = |tenant: Tenant, (mut block, mut end): (usize, u64)| {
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
        (block, end)
    };
    let phases = place(Tenant::FullPaths, (0, 0));
    let mut end = phases;
    for phase in PHASES {
        if aliasing {
            end = phases;
        }
        for &tenant in phase {
            end = place(tenant, end);
        }
    }
    (sizes, offsets)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The light pass's ranges and the photons' lie over the paths', each phase's own lie apart
    /// and past the full paths', and a phase past what a block holds goes on in the next. Without
    /// aliasing all lie apart.
    #[test]
    fn phases_overlap_and_their_ranges_do_not() {
        let half = BLOCK_BYTES / 2;
        let asked = [
            vec![200],
            vec![100, 0, 300],
            vec![50],
            vec![1000],
            vec![half, half, 2 * BLOCK_BYTES],
            vec![10],
        ];
        let (sizes, [full, light, photons, layers, paths, update]) = lay_out(&asked, true);
        assert_eq!(full, [Some((0, 0))]);
        assert_eq!(light, [Some((0, 256)), None, Some((0, 512))]);
        assert_eq!(photons, [Some((0, 256))]);
        assert_eq!(layers, [Some((0, 256))]);
        assert_eq!(paths, [Some((0, 1280)), Some((1, 0)), Some((2, 0))]);
        assert_eq!(update, [Some((3, 0))]);
        assert_eq!(sizes, [1280 + half, half, 2 * BLOCK_BYTES, 256]);
        let (_, [full, light, photons, layers, ..]) = lay_out(&asked, false);
        assert_eq!(full, [Some((0, 0))]);
        assert_eq!(light, [Some((0, 256)), None, Some((0, 512))]);
        assert_eq!(photons, [Some((0, 1024))]);
        assert_eq!(layers, [Some((0, 1280))]);
    }

    /// Views that take blocks in turn need the largest of each.
    #[test]
    fn views_share_blocks_as_large_as_the_most_any_asks() {
        let views = [vec![10, 300], vec![20], vec![5, 5, 5]];
        assert_eq!(most(views.iter()), [20, 300, 5]);
    }
}
