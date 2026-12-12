//! The CPU decoder of GDeflate 1.0 pages that [`crate::Archive`] reads use: NVIDIA's
//! libdeflate fork (`gdeflate` branch), compiled from the checkout found at build time.
//! orr_cook's encoder links against the same build.

use std::cell::RefCell;
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

use crate::{Error, Result};

#[repr(C)]
struct InPage {
    data: *const c_void,
    nbytes: usize,
}

unsafe extern "system" {
    fn libdeflate_alloc_gdeflate_decompressor() -> *mut c_void;
    fn libdeflate_free_gdeflate_decompressor(d: *mut c_void);
    fn libdeflate_gdeflate_decompress(
        d: *mut c_void,
        in_pages: *mut InPage,
        in_npages: usize,
        out: *mut c_void,
        out_nbytes_avail: usize,
        actual_out_nbytes_ret: *mut usize,
    ) -> c_int;
}

/// A decompressor, freed on drop. It is not safe to share between threads, so each thread
/// keeps its own.
struct Decompressor(NonNull<c_void>);

impl Drop for Decompressor {
    fn drop(&mut self) {
        // SAFETY: the pointer came from the fork's allocator and is freed once.
        unsafe { libdeflate_free_gdeflate_decompressor(self.0.as_ptr()) }
    }
}

thread_local! {
    static DECOMPRESSOR: RefCell<Option<Decompressor>> = const { RefCell::new(None) };
}

/// Decompresses one GDeflate page into `dst`, which holds exactly its decoded length.
pub fn decompress_gdeflate(page: &[u8], dst: &mut [u8]) -> Result<()> {
    DECOMPRESSOR.with_borrow_mut(|slot| {
        let d = match slot {
            Some(d) => d,
            None => {
                // SAFETY: takes no arguments.
                let ptr = unsafe { libdeflate_alloc_gdeflate_decompressor() };
                let ptr = NonNull::new(ptr)
                    .ok_or_else(|| Error::Decode("cannot allocate a GDeflate decoder".into()))?;
                slot.insert(Decompressor(ptr))
            }
        };
        let mut input = InPage {
            data: page.as_ptr().cast(),
            nbytes: page.len(),
        };
        let mut written = 0;
        // SAFETY: one page in, `dst` as the output with its length; the decompressor is this
        // thread's.
        let r = unsafe {
            libdeflate_gdeflate_decompress(
                d.0.as_ptr(),
                &raw mut input,
                1,
                dst.as_mut_ptr().cast(),
                dst.len(),
                &raw mut written,
            )
        };
        if r != 0 || written != dst.len() {
            return Err(Error::Decode(format!(
                "GDeflate page gave {written} of {} bytes (result {r})",
                dst.len()
            )));
        }
        Ok(())
    })
}
