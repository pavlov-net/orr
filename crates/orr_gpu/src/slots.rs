//! The free image slots of a device's heap.

use crate::{Error, FIRST_FREE_IMAGE_SLOT};

/// Free slots below a capacity: never-used slots count up; freed ones are reused first. Slot 0,
/// [`TextureIndex::NONE`](crate::TextureIndex::NONE), and the slots reserved for the OpenPBR
/// tables, which `orr_lighting` writes itself, are never among them.
pub(crate) struct SlotList {
    capacity: u32,
    next: u32,
    free: Vec<u32>,
}

impl SlotList {
    pub(crate) fn new(capacity: u32) -> Self {
        Self {
            capacity,
            next: FIRST_FREE_IMAGE_SLOT,
            free: Vec::new(),
        }
    }

    pub(crate) fn take(&mut self) -> Result<u32, Error> {
        if let Some(slot) = self.free.pop() {
            return Ok(slot);
        }
        if self.next >= self.capacity {
            return Err(Error::HeapFull("image"));
        }
        self.next += 1;
        Ok(self.next - 1)
    }

    pub(crate) fn release(&mut self, slot: u32) {
        self.free.push(slot);
    }
}

#[cfg(test)]
mod tests {
    use bytemuck::Zeroable;

    use super::*;
    use crate::{StorageImageIndex, TextureIndex};

    #[test]
    fn zeroed_image_indices_name_a_slot_the_heap_never_hands_out() {
        assert_eq!(TextureIndex::zeroed(), TextureIndex::NONE);
        assert_eq!(StorageImageIndex::zeroed(), StorageImageIndex::NONE);
        let mut a = SlotList::new(16);
        let all: Vec<u32> = std::iter::from_fn(|| a.take().ok()).collect();
        assert_eq!(all, (FIRST_FREE_IMAGE_SLOT..16).collect::<Vec<_>>());
    }
}
