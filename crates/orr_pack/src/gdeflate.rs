//! The CPU decoder of GDeflate 1.0 pages that [`crate::Archive`] reads use: NVIDIA's
//! libdeflate fork (`gdeflate` branch), from `libdeflate-gdeflate-sys`.

use std::cell::RefCell;
use std::ptr::NonNull;

use libdeflate_gdeflate_sys as sys;

use crate::{Error, Result};

/// A decompressor, freed on drop. It is not safe to share between threads, so each thread
/// keeps its own.
struct Decompressor(NonNull<sys::libdeflate_gdeflate_decompressor>);

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: the pointer came from the fork's allocator and is freed once.
        unsafe { sys::libdeflate_free_gdeflate_decompressor(self.0.as_ptr()) }
    }
}

thread_local! {
    static DECOMPRESSOR: RefCell<Option<Decompressor>> = const { RefCell::new(None) };
}

/// Decompresses one GDeflate page into `dst`, which holds exactly its decoded length.
pub(crate) fn decompress(page: &[u8], dst: &mut [u8]) -> Result<()> {
    DECOMPRESSOR.with_borrow_mut(|slot| {
        let d = match slot {
            Some(d) => d,
            None => {
                // SAFETY: takes no arguments.
                let ptr = unsafe { sys::libdeflate_alloc_gdeflate_decompressor() };
                let ptr = NonNull::new(ptr)
                    .ok_or_else(|| Error::Decode("cannot allocate a GDeflate decoder".into()))?;
                slot.insert(Decompressor(ptr))
            }
        };
        let mut input = sys::libdeflate_gdeflate_in_page {
            data: page.as_ptr().cast(),
            nbytes: page.len(),
        };
        let mut written = 0;
        // SAFETY: one page in, `dst` as the output with its length; the decompressor is this
        // thread's.
        let r = unsafe {
            sys::libdeflate_gdeflate_decompress(
                d.0.as_ptr(),
                &raw mut input,
                1,
                dst.as_mut_ptr().cast(),
                dst.len(),
                &raw mut written,
            )
        };
        if r != sys::LIBDEFLATE_SUCCESS || written != dst.len() {
            return Err(Error::Decode(format!(
                "GDeflate page gave {written} of {} bytes (result {r})",
                dst.len()
            )));
        }
        Ok(())
    })
}
