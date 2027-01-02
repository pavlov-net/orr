//! What the residency managers on one device hold on its heaps, so each gives back its share
//! of a heap's excess and no more, and what grows with a scene takes no more than they can make
//! room for ([`scene_malloc`]).
//!
//! Every [`Scenes`](crate::Scenes) on a device sees the same heap use. Each posts, per heap,
//! the bytes its classes use and the bytes its pools are giving back, and reads the sums over
//! all of them. What a manager holds stays in the sums until it drops. What it is giving back
//! comes only as it steps, so another manager counts those bytes only while it has posted
//! within the reader's last response period of posts, the horizon over which the reader's
//! budget cuts wait for returning memory.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, Weak};

use orr_gpu::{Allocation, Device, HeapReport, MemoryKind, MemoryPriority};

/// The posts of one device's managers.
struct DeviceHeaps {
    device: Device,
    posts: Mutex<Posts>,
}

#[derive(Default)]
struct Posts {
    /// Posts so far.
    count: u64,
    next_id: u64,
    managers: Vec<Posted>,
}

/// What one manager last posted.
struct Posted {
    id: u64,
    /// `Posts::count` at its last post.
    at: u64,
    /// `Posts::count` at its posts before the last, at most its response period of them, the
    /// latest last.
    before: VecDeque<u64>,
    /// Its response period, in its posts.
    period: usize,
    /// Per heap index: bytes held and bytes coming back.
    heaps: Vec<[u64; 2]>,
    /// Per heap index: bytes it can give back beside those.
    spare: Vec<u64>,
}

/// The posts of the devices with a live [`HeapShare`].
static DEVICES: Mutex<Vec<Weak<DeviceHeaps>>> = Mutex::new(Vec::new());

/// One residency manager's part of its device's posts, taken out when it drops.
pub(crate) struct HeapShare {
    all: Arc<DeviceHeaps>,
    id: u64,
}

impl HeapShare {
    /// A part of the posts of `device`, holding nothing, for a manager that posts once a step
    /// and waits `period` steps for what its budget cuts return ([`crate::residency`]).
    pub(crate) fn new(device: &Device, period: u64) -> Self {
        let mut devices = DEVICES.lock().unwrap();
        devices.retain(|d| d.strong_count() > 0);
        let all = find(&devices, device).unwrap_or_else(|| {
            let d = Arc::new(DeviceHeaps {
                device: device.clone(),
                posts: Mutex::default(),
            });
            devices.push(Arc::downgrade(&d));
            d
        });
        let id = {
            let mut posts = all.posts.lock().unwrap();
            posts.next_id += 1;
            let id = posts.next_id;
            posts.managers.push(Posted::new(id, period));
            id
        };
        Self { all, id }
    }

    /// Sets what this manager holds and is giving back per heap index, `[held, coming]`, and
    /// what it can give back; returns the sums over the device's managers.
    pub(crate) fn post(&self, mine: &[[u64; 2]], spare: Vec<u64>) -> Vec<[u64; 2]> {
        self.all.posts.lock().unwrap().post(self.id, mine, spare)
    }
}

/// `count` values of `T` in DeviceLocal memory, for a table or structure that grows with a
/// scene. Refused where the heap would pass its budget even once every residency manager gave
/// back what it can: the system would page memory out, or lose the device.
pub(crate) fn scene_malloc<T>(
    device: &Device,
    priority: MemoryPriority,
    count: u64,
    name: &str,
) -> Result<Allocation<T>, orr_gpu::Error> {
    let kind = MemoryKind::DeviceLocal;
    let bytes = count.saturating_mul(size_of::<T>() as u64);
    let fits = || {
        let report = device.memory_report();
        let heap = report.kind_heaps[kind as usize];
        let live = (MemoryKind::ALL.into_iter())
            .filter(|&k| report.kind_heaps[k as usize] == heap)
            .map(|k| report.kind(k).bytes)
            .sum();
        let fits = |spare| bytes <= room(&report.heaps[heap], live, spare);
        fits(0) || fits(spare(device, heap))
    };
    if !fits() {
        device.reclaim_workspaces();
        if !fits() {
            return Err(orr_gpu::Error::no_memory(
                "memory budget",
                name,
                bytes,
                kind,
            ));
        }
    }
    device.gpu_malloc_with_priority(kind, priority, count, name)
}

fn find(devices: &[Weak<DeviceHeaps>], device: &Device) -> Option<Arc<DeviceHeaps>> {
    (devices.iter().filter_map(Weak::upgrade)).find(|d| d.device == *device)
}

/// The bytes that fit the budget of `heap`, `live` of whose bytes are allocated, once the
/// managers have given back `spare` bytes. What the blocks have free fits past the budget too,
/// as it takes no more of the heap.
fn room(heap: &HeapReport, live: u64, spare: u64) -> u64 {
    let free = heap.block_bytes.saturating_sub(live);
    free + (heap.budget + heap.freeing + spare).saturating_sub(heap.usage)
}

/// The bytes the managers on `device` that still step can give back on heap `heap`, as they last
/// posted.
fn spare(device: &Device, heap: usize) -> u64 {
    let found = find(&DEVICES.lock().unwrap(), device);
    found.map_or(0, |d| {
        let posts = d.posts.lock().unwrap();
        (posts.managers.iter())
            .filter(|m| posts.steps(m))
            .filter_map(|m| Some(m.heaps.get(heap)?[1] + m.spare.get(heap)?))
            .sum()
    })
}

impl Posted {
    fn new(id: u64, period: u64) -> Self {
        let period = usize::try_from(period).expect("a period of frames");
        Self {
            id,
            at: 0,
            before: VecDeque::with_capacity(period),
            period,
            heaps: Vec::new(),
            spare: Vec::new(),
        }
    }
}

impl Posts {
    /// Whether `m` has stepped within a period of the last manager that did: it gives nothing
    /// back otherwise.
    fn steps(&self, m: &Posted) -> bool {
        let last = self.managers.iter().max_by_key(|m| m.at);
        last.is_some_and(|l| m.id == l.id || l.before.front().is_none_or(|&s| m.at > s))
    }

    fn post(&mut self, id: u64, mine: &[[u64; 2]], spare: Vec<u64>) -> Vec<[u64; 2]> {
        self.count += 1;
        let count = self.count;
        let me = self
            .managers
            .iter_mut()
            .find(|m| m.id == id)
            .expect("a live share");
        if me.before.len() == me.period {
            me.before.pop_front();
        }
        me.before.push_back(me.at);
        me.at = count;
        me.heaps = mine.to_vec();
        me.spare = spare;
        let mut sums = vec![[0; 2]; mine.len()];
        for m in &self.managers {
            let stepping = self.steps(m);
            for (sum, heap) in sums.iter_mut().zip(&m.heaps) {
                sum[0] += heap[0];
                if stepping {
                    sum[1] += heap[1];
                }
            }
        }
        sums
    }
}

impl Drop for HeapShare {
    fn drop(&mut self) {
        let mut posts = self.all.posts.lock().unwrap();
        posts.managers.retain(|m| m.id != self.id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a heap over what the system lets the process use, only memory it already holds, or
    /// gets back from frees and from what the managers stream, has room.
    #[test]
    fn a_heap_past_its_budget_has_room_only_in_what_it_holds_and_gets_back() {
        let mut heap = HeapReport {
            size: 1000,
            device_local: true,
            block_bytes: 600,
            budget: 800,
            usage: 700,
            freeing: 0,
        };
        assert_eq!(room(&heap, 600, 0), 100);
        assert_eq!(room(&heap, 550, 30), 180);
        heap.usage = 900;
        assert_eq!(room(&heap, 600, 40), 0);
        assert_eq!(room(&heap, 550, 40), 50);
        assert_eq!(room(&heap, 600, 140), 40);
        heap.freeing = 200;
        assert_eq!(room(&heap, 600, 0), 100);
    }

    /// Two managers on a device read each other's bytes while both post, one less often than
    /// the other; one that stops keeps what it holds in the other's sums and loses what it was
    /// giving back once the other has posted a period without it.
    #[test]
    fn a_manager_that_stops_posting_keeps_its_held_bytes_and_loses_its_coming() {
        let mut posts = Posts::default();
        posts
            .managers
            .extend([Posted::new(1, 3), Posted::new(2, 3)]);
        assert_eq!(posts.post(1, &[[100, 10]], Vec::new()), [[100, 10]]);
        // 2 posts once for every two posts of 1.
        for _ in 0..3 {
            assert_eq!(posts.post(2, &[[300, 30]], Vec::new()), [[400, 40]]);
            assert_eq!(posts.post(1, &[[100, 10]], Vec::new()), [[400, 40]]);
            assert_eq!(posts.post(1, &[[100, 10]], Vec::new()), [[400, 40]]);
        }
        // 2 stops: 1 counts what 2 gives back for its period.
        assert_eq!(posts.post(1, &[[100, 10]], Vec::new()), [[400, 40]]);
        assert_eq!(posts.post(1, &[[100, 10]], Vec::new()), [[400, 10]]);
        assert_eq!(posts.post(2, &[[300, 30]], Vec::new()), [[400, 40]]);
        posts.managers.retain(|m| m.id != 1);
        assert_eq!(posts.post(2, &[[300, 30]], Vec::new()), [[300, 30]]);
    }
}
