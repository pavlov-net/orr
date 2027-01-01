//! The impulses that Jolt's solver found for the contacts of a step.

use std::ffi::c_void;
use std::{array, ptr, slice};

use jolt::World;
use jolt::sys::{self, EStateRecorderState};
use rustc_hash::FxHashMap;

/// What Jolt calls a contact: the first body and its sub-shape, then the second.
pub(crate) type Key = [[u32; 2]; 2];

/// Saves the contacts of the last step of `world` to `bytes`. Jolt keeps the impulses to start the
/// next step from, and has no other way to read them.
pub(crate) fn save(world: &World, bytes: &mut Vec<u8>) {
    unsafe extern "C" fn write(data: *mut c_void, from: *const c_void, count: u64) {
        // SAFETY: Jolt passes the vector that the recorder was made with, and this many bytes, which
        // can be none.
        unsafe {
            if count > 0 {
                let from = slice::from_raw_parts(from.cast(), count as usize);
                (*data.cast::<Vec<u8>>()).extend_from_slice(from);
            }
        }
    }
    unsafe extern "C" fn read(_: *mut c_void, _: *mut c_void, _: u64) {}
    unsafe extern "C" fn no(_: *mut c_void) -> bool {
        false
    }
    bytes.clear();
    // SAFETY: The recorder is gone before `bytes` can be used again, and only writes. The world is
    // borrowed, so it isn't in a step. No filter means every contact.
    unsafe {
        let recorder = sys::StateRecorder_from_callbacks(
            ptr::from_mut(bytes).cast(),
            &sys::StateRecorderCallbacks {
                ReadBytes: read,
                IsEOF: no,
                IsFailed: no,
                WriteBytes: write,
            },
        );
        sys::PhysicsSystem_SaveState(
            world.as_raw(),
            recorder.as_ptr(),
            EStateRecorderState::Contacts,
            ptr::null(),
        );
    }
}

/// The impulse of each contact that [`save`] saved, in kg m/s along its normal. Leaves out those
/// of bodies that Jolt sweeps along their way, which it doesn't keep.
pub(crate) fn read(saved: &[u8], out: &mut FxHashMap<Key, f32>) {
    let mut saved = Reader(saved);
    out.clear();
    let [_parts] = saved.take();
    for _pair in 0..saved.u32() {
        let _bodies = saved.take::<8>();
        let _moved_and_turned = saved.take::<24>();
        for _contact in 0..saved.u32() {
            let key = saved.key();
            let points = u16::from_ne_bytes(saved.take());
            let _normal = saved.take::<12>();
            let _friction = saved.take::<12>();
            let impulses = (0..points).map(|_| {
                let _on_both = saved.take::<24>();
                f32::from_ne_bytes(saved.take())
            });
            out.insert(key, impulses.sum());
        }
    }
    for _swept in 0..saved.u32() {
        saved.key();
    }
    assert!(saved.0.is_empty(), "Jolt saves contacts in another way");
}

struct Reader<'a>(&'a [u8]);

impl Reader<'_> {
    fn take<const N: usize>(&mut self) -> [u8; N] {
        let (taken, rest) = self.0.split_first_chunk().expect("all that Jolt saved");
        self.0 = rest;
        *taken
    }

    fn u32(&mut self) -> u32 {
        u32::from_ne_bytes(self.take())
    }

    fn key(&mut self) -> Key {
        array::from_fn(|_| array::from_fn(|_| self.u32()))
    }
}
