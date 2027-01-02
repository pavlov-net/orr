//! Device memory in pieces of any size that lie in shared buffers, for what a scene holds by the
//! thousand: a buffer for each would cost the thread that makes it a driver call or more.

use std::sync::{Arc, Mutex};

use orr_gpu::{Allocation, Device, GpuPtr, MemoryPriority, interop};

use crate::Result;
use crate::memory::{Placement, PoolSlot};
use crate::shares::scene_malloc;

/// Every piece starts at a multiple of this many bytes, so none shares a cache line with another.
const UNIT: u64 = 64;
/// Bytes of a buffer that pieces share: an eighth of what the others hold, within these.
const LEAST_BYTES: u64 = 256 << 10;
const MOST_BYTES: u64 = 16 << 20;

/// Hands out the pieces of buffers that it makes as it needs them.
pub(crate) struct Pieces(Arc<Shared>);

struct Shared {
    device: Device,
    name: &'static str,
    buffers: Mutex<Buffers>,
}

struct Buffers {
    places: Placement,
    memory: Vec<Option<Allocation<u8>>>,
}

/// Memory for one owner. Its range can go to another once the GPU is done with the work submitted
/// before it drops and with the command lists open then, and its buffer goes with the last piece.
pub(crate) struct Piece {
    at: GpuPtr<u8>,
    bytes: u64,
    slot: PoolSlot,
    shared: Arc<Shared>,
}

impl Pieces {
    /// Pieces of buffers that are counted under `name`.
    pub(crate) fn new(device: &Device, name: &'static str) -> Self {
        Self(Arc::new(Shared {
            device: device.clone(),
            name,
            buffers: Mutex::new(Buffers {
                places: Placement::best_fit(UNIT, LEAST_BYTES),
                memory: Vec::new(),
            }),
        }))
    }

    /// A piece of `bytes` bytes of any content.
    pub(crate) fn take(&self, bytes: u64) -> Result<Piece> {
        let shared = &self.0;
        let units = bytes.max(1).div_ceil(UNIT) as u32;
        let held = {
            let mut buffers = shared.buffers.lock().unwrap();
            if let Some(slot) = buffers.places.find(units, 1, None) {
                return Ok(self.piece(&buffers, slot, bytes));
            }
            buffers.places.fill().1 * UNIT
        };
        // Past the lock, which a device short of memory needs to give back pieces.
        let least = (u64::from(units) * UNIT).max(LEAST_BYTES);
        let usual = (held / 8).min(MOST_BYTES).next_multiple_of(UNIT).max(least);
        let allocate = |bytes| -> Result<Allocation<u8>> {
            let normal = MemoryPriority::Normal;
            Ok(scene_malloc(&shared.device, normal, bytes, shared.name)?)
        };
        let memory = match allocate(usual) {
            Err(e) if e.is_out_of_memory() && least < usual => allocate(least),
            memory => memory,
        };
        let mut buffers = shared.buffers.lock().unwrap();
        // A range that came back meanwhile may be long enough, and a new buffer would stay empty.
        if let Some(slot) = buffers.places.find(units, 1, None) {
            return Ok(self.piece(&buffers, slot, bytes));
        }
        let memory = memory?;
        let slot = buffers.places.add((memory.size() / UNIT) as u32, units, 1);
        let at = slot.block as usize;
        if at >= buffers.memory.len() {
            buffers.memory.resize_with(at + 1, || None);
        }
        buffers.memory[at] = Some(memory);
        Ok(self.piece(&buffers, slot, bytes))
    }

    fn piece(&self, buffers: &Buffers, slot: PoolSlot, bytes: u64) -> Piece {
        let memory = buffers.memory[slot.block as usize].as_ref();
        let memory = memory.expect("a live buffer");
        Piece {
            at: memory.gpu().offset(u64::from(slot.first) * UNIT),
            bytes,
            slot,
            shared: Arc::clone(&self.0),
        }
    }
}

impl Piece {
    pub(crate) fn gpu(&self) -> GpuPtr<u8> {
        self.at
    }

    /// Bytes of it.
    pub(crate) fn size(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Piece {
    fn drop(&mut self) {
        // The device holds this until then, so it must not hold the device.
        let (shared, slot) = (Arc::downgrade(&self.shared), self.slot);
        interop::defer_after_submitted(&self.shared.device, move || {
            let Some(shared) = shared.upgrade() else {
                return;
            };
            let mut buffers = shared.buffers.lock().unwrap();
            if buffers.places.free(slot, false) {
                let empty = buffers.memory[slot.block as usize].take();
                // Every piece of it has waited for the GPU, so it need not.
                shared.device.gpu_free_unused(empty.expect("a live buffer"));
            }
        });
    }
}
