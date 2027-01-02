//! The resident cluster table: by cluster id, what a hit reads of a cluster and, apart from it, the
//! cluster's CLAS, which only the builds over it read. Both are in an address range reserved once, so
//! the addresses mounts, stream units, edits and their records hold never move. It names as many
//! ids as the mesh page pool holds cluster records, each 156 bytes of its resident page: the
//! most clusters resident pages within the pool's budget hold, as the CLAS pool's range is the
//! pool's bytes. Taking ids takes memory for the range's pages they lie in, and a page none of whose
//! ids is taken gives its memory back once it has stayed so for as many render steps as the CLAS
//! pool keeps its reservations. The loading thread binds and unbinds the pages, and what it loads
//! for the ids lands after their bind, so that no frame waits for one: a driver may run the binds
//! of every queue in one order, behind the decompression that an earlier one waits for.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use orr_gpu::{Device, GpuPtr, MemoryKind, SparseAllocation, SparseBinds, TimelinePoint};
use rustc_hash::FxHashMap;

use crate::accel::AccelShared;
use crate::clas_pool::RESERVE_STEPS;
use crate::memory::{BestFit, Pool, PoolFill, PoolSlot};
use crate::mount::Apply;
use crate::{ClusterRef, Error, Result};

pub(crate) struct ClusterTable {
    /// Every id's entry, then every id's CLAS.
    range: SparseAllocation<u8>,
    ids: u32,
    state: Mutex<State>,
}

/// The entries of consecutive cluster ids: what a hit reads of each, and its CLAS.
#[derive(Clone, Copy)]
pub(crate) struct ClusterEntries {
    pub(crate) refs: GpuPtr<ClusterRef>,
    pub(crate) clas: GpuPtr<u64>,
}

impl ClusterEntries {
    /// The entries from the `n`th on.
    pub(crate) fn offset(self, n: u32) -> Self {
        Self {
            refs: self.refs.offset(u64::from(n)),
            clas: self.clas.offset(u64::from(n)),
        }
    }

    /// Writes the first entries: `refs`, and in `clas` the CLAS of each.
    pub(crate) fn put(self, w: &mut Apply<'_>, refs: &[ClusterRef], clas: &[u64]) -> Result<()> {
        assert_eq!(refs.len(), clas.len());
        w.put(self.refs, refs)?;
        w.put(self.clas, clas)
    }

    /// Zeroes the first `n` entries.
    pub(crate) fn clear(self, w: &mut Apply<'_>, n: u32) {
        const WORD: usize = size_of::<u32>();
        w.fill(
            self.refs.cast(),
            n * (size_of::<ClusterRef>() / WORD) as u32,
            0,
        );
        w.fill(self.clas.cast(), n * (size_of::<u64>() / WORD) as u32, 0);
    }
}

/// The ids an edit's clusters take, which return when it drops: once no frame reads their entries.
pub(crate) struct ClusterIds {
    accel: Arc<AccelShared>,
    pub(crate) first: u32,
    pub(crate) count: u32,
}

impl ClusterIds {
    /// Takes `count` ids, as [`ClusterTable::take`].
    pub(crate) fn take(accel: &Arc<AccelShared>, device: &Device, count: u32) -> Result<Self> {
        Ok(Self {
            accel: Arc::clone(accel),
            first: accel.clusters.take(device, count)?,
            count,
        })
    }
}

impl Drop for ClusterIds {
    fn drop(&mut self) {
        self.accel.clusters.free(self.first, self.count);
    }
}

struct State {
    ids: BestFit,
    /// By page of the range, the entries and the CLAS of ids taken that lie at least partly in it.
    live: FxHashMap<u32, u32>,
    /// By page, the memory taken for it while it holds an id, or held one a few steps ago.
    pages: FxHashMap<u32, Page>,
    /// Pages whose memory is taken and not yet bound.
    unbound: Vec<u32>,
    /// Pages by the step from which they held no id, in step order; some may have taken ids
    /// again since.
    idle: VecDeque<(u64, u32)>,
    /// Pages that gave up their memory, which returns once their unbind is queued.
    unbinds: Vec<(u32, PoolSlot)>,
    /// What the last bind signals.
    bound: Option<TimelinePoint>,
    backing: Pool,
    step: u64,
}

struct Page {
    slot: PoolSlot,
    /// The render step from which it has held no id.
    idle: Option<u64>,
}

impl ClusterTable {
    /// The table for a mesh page pool of `pool` bytes, bound in DeviceLocal blocks of `block`
    /// bytes. Its ids stop short of `u32::MAX`.
    pub(crate) fn new(device: &Device, pool: u64, block: u64) -> Result<Self> {
        let ids = Self::ids_for(pool);
        let range = device.gpu_malloc_sparse::<u8>(Self::max_bytes(pool), "resident clusters")?;
        let page = range.page_size;
        let backing =
            Pool::new(MemoryKind::DeviceLocal, page, block, "resident clusters").high_priority();
        Ok(Self {
            range,
            ids,
            state: Mutex::new(State {
                ids: BestFit::new(ids),
                live: FxHashMap::default(),
                pages: FxHashMap::default(),
                unbound: Vec::new(),
                idle: VecDeque::new(),
                unbinds: Vec::new(),
                bound: None,
                backing,
                step: 0,
            }),
        })
    }

    fn ids_for(pool: u64) -> u32 {
        let record = size_of::<orr_pack::mesh::Cluster>() as u64;
        (pool / record).clamp(1, u64::from(u32::MAX - 1)) as u32
    }

    /// Bytes of memory the table for a mesh page pool of `pool` bytes holds at most.
    pub(crate) fn max_bytes(pool: u64) -> u64 {
        u64::from(Self::ids_for(pool)) * (size_of::<ClusterRef>() + size_of::<u64>()) as u64
    }

    /// The entries from id 0 on.
    pub(crate) fn gpu(&self) -> ClusterEntries {
        ClusterEntries {
            refs: self.range.gpu.cast(),
            clas: self.range.gpu.offset(self.clas()).cast(),
        }
    }

    /// Byte offset of the CLAS in the range.
    fn clas(&self) -> u64 {
        u64::from(self.ids) * size_of::<ClusterRef>() as u64
    }

    /// The pages of the range the entries and the CLAS of ids `first..first + count` lie in,
    /// ascending, each with how many of both lie in it.
    fn pages(&self, first: u32, count: u32) -> Vec<(u32, u32)> {
        let page = self.range.page_size;
        let (start, end) = (u64::from(first), u64::from(first) + u64::from(count));
        let within = |base: u64, size: usize| {
            let size = size as u64;
            let (p0, p1) = ((base + start * size) / page, (base + end * size - 1) / page);
            (p0..=p1).map(move |p| {
                // Ids whose value lies at least partly in page `p`.
                let lo = ((p * page).saturating_sub(base) / size).max(start);
                let hi = ((p + 1) * page - base).div_ceil(size).min(end);
                (p as u32, (hi - lo) as u32)
            })
        };
        let refs = within(0, size_of::<ClusterRef>());
        let mut pages: Vec<(u32, u32)> =
            refs.chain(within(self.clas(), size_of::<u64>())).collect();
        pages.dedup_by(|b, a| {
            let same = a.0 == b.0;
            if same {
                a.1 += b.1;
            }
            same
        });
        pages
    }

    /// The first of `count` consecutive free ids, with memory taken for the pages their
    /// entries lie in, or `None` when no free run is that long. Fails without that memory,
    /// taking nothing.
    pub(crate) fn alloc(&self, device: &Device, count: u32) -> Result<Option<u32>> {
        let s = &mut *self.state.lock().unwrap();
        let Some(first) = s.ids.alloc(count) else {
            return Ok(None);
        };
        if count == 0 {
            return Ok(Some(first));
        }
        let page = self.range.page_size;
        let mut taken: Vec<(u32, PoolSlot)> = Vec::new();
        for (p, _) in self.pages(first, count) {
            if s.pages.contains_key(&p) {
                continue;
            }
            let previous = taken.last().map(|&(_, slot)| slot);
            match s.backing.alloc(device, page, previous) {
                Ok((slot, _)) => taken.push((p, slot)),
                Err(e) => {
                    for (_, slot) in taken {
                        s.backing.free(slot);
                    }
                    s.ids.free(first, count);
                    return Err(e);
                }
            }
        }
        for (p, slot) in taken {
            let page = Page { slot, idle: None };
            s.pages.insert(p, page);
            s.unbound.push(p);
        }
        for (p, n) in self.pages(first, count) {
            *s.live.entry(p).or_insert(0) += n;
            s.pages.get_mut(&p).expect("memory for a taken page").idle = None;
        }
        Ok(Some(first))
    }

    /// As [`Self::alloc`], failing when no free run is that long.
    pub(crate) fn take(&self, device: &Device, count: u32) -> Result<u32> {
        self.alloc(device, count)?.ok_or(Error::Capacity {
            what: "resident cluster ids",
            capacity: self.ids,
        })
    }

    /// [`Self::free`] of each `(first, count)` of `ranges`.
    pub(crate) fn free_all(&self, ranges: &[(u32, u32)]) {
        for &(first, count) in ranges {
            self.free(first, count);
        }
    }

    /// Returns ids `first..first + count`; call only once no frame reads their entries.
    pub(crate) fn free(&self, first: u32, count: u32) {
        let s = &mut *self.state.lock().unwrap();
        s.ids.free(first, count);
        if count == 0 {
            return;
        }
        let step = s.step;
        for (p, n) in self.pages(first, count) {
            let live = s.live.get_mut(&p).expect("a page of taken ids");
            *live -= n;
            if *live > 0 {
                continue;
            }
            s.live.remove(&p);
            let page = s.pages.get_mut(&p).expect("memory for a taken page");
            page.idle = Some(step);
            s.idle.push_back((step, p));
        }
    }

    /// Begins a render step: pages that have held no id for [`RESERVE_STEPS`] steps give up their
    /// memory. No frame in flight reads them: their ids were freed once no frame read them, that
    /// many steps ago. Returns whether any page is to unbind.
    pub(crate) fn step(&self) -> bool {
        let s = &mut *self.state.lock().unwrap();
        s.step += 1;
        while let Some(&(from, p)) = s.idle.front() {
            if s.step - from < RESERVE_STEPS as u64 {
                break;
            }
            s.idle.pop_front();
            if s.pages.get(&p).is_none_or(|q| q.idle != Some(from)) {
                continue;
            }
            let slot = s.pages.remove(&p).expect("an idle page").slot;
            match s.unbound.iter().position(|&q| q == p) {
                Some(i) => {
                    s.unbound.swap_remove(i);
                    s.backing.free(slot);
                }
                None => s.unbinds.push((p, slot)),
            }
        }
        !s.unbinds.is_empty()
    }

    /// Binds the pages whose memory ids took and unbinds those that gave theirs up, on the loading
    /// thread. What loads for ids taken before it lands after the returned point, that of the last
    /// bind, as another load's may have bound a page they share.
    pub(crate) fn bind(&self, device: &Device) -> Result<Option<TimelinePoint>> {
        let mut state = self.state.lock().unwrap();
        let s = &mut *state;
        if s.unbound.is_empty() && s.unbinds.is_empty() {
            return Ok(s.bound);
        }
        let mut wanted = std::mem::take(&mut s.unbound);
        wanted.sort_unstable();
        let gone = std::mem::take(&mut s.unbinds);
        let mut unbinds: Vec<u32> = gone.iter().map(|&(p, _)| p).collect();
        unbinds.sort_unstable();
        // A page that took ids again binds over the memory it gave up.
        unbinds.retain(|p| wanted.binary_search(p).is_err());
        let slots: Vec<(u32, PoolSlot)> = wanted.iter().map(|&p| (p, s.pages[&p].slot)).collect();
        let runs = s.backing.page_runs(self.range.page_size, &unbinds, &slots);
        let mut binds = SparseBinds::new();
        let listed = binds.pages(&self.range, &runs).map(|_| ());
        drop(runs);
        // The bind can take the driver long, and the render thread takes ids meanwhile.
        drop(state);
        let bound = listed.and_then(|()| device.bind_sparse(&binds));
        let s = &mut *self.state.lock().unwrap();
        match bound {
            Ok(point) => {
                for (_, slot) in gone {
                    s.backing.free(slot);
                }
                s.bound = Some(point);
                Ok(s.bound)
            }
            Err(e) => {
                wanted.retain(|p| s.pages.contains_key(p) && !s.unbound.contains(p));
                s.unbound.append(&mut wanted);
                s.unbinds.extend(gone);
                Err(e.into())
            }
        }
    }

    /// Its step, the pages it holds memory for and those that wait for their bind or hold no
    /// id, for [`crate::Scenes::loading_report`].
    pub(crate) fn report(&self) -> String {
        let s = self.state.lock().unwrap();
        format!(
            "step {}, {} pages with memory, {} to bind, {} idle",
            s.step,
            s.pages.len(),
            s.unbound.len(),
            s.idle.len()
        )
    }

    /// What the table's memory holds.
    pub(crate) fn fill(&self) -> PoolFill {
        self.state.lock().unwrap().backing.fill()
    }
}
