//! The GDeflate 1.0 encoder: NVIDIA's libdeflate fork (`gdeflate` branch), compiled from the
//! checkout found at build time. orr_pack builds the fork's decoder, CPU feature detection and
//! allocator hooks, which this links against.
//!
//! Each page is one raw `libdeflate_gdeflate_compress_ex` page with no stream framing,
//! written into a buffer of `page_bound` bytes: the fork's Huffman path does not clamp its
//! writes to a shorter buffer.

use std::cell::RefCell;
use std::ffi::{c_int, c_void};
use std::ptr::NonNull;

use orr_pack::{Error, GDEFLATE_PAGE, GDeflate, Result};

/// The libdeflate commit the codec is built from.
pub(crate) const COMMIT: &str = env!("ORR_COOK_GDEFLATE");

#[repr(C)]
struct InPage {
    data: *const c_void,
    nbytes: usize,
}

#[repr(C)]
struct OutPage {
    data: *mut c_void,
    nbytes: usize,
}

unsafe extern "system" {
    fn libdeflate_alloc_gdeflate_compressor(level: c_int) -> *mut c_void;
    fn libdeflate_free_gdeflate_compressor(c: *mut c_void);
    fn libdeflate_gdeflate_compress_bound(
        c: *mut c_void,
        in_nbytes: usize,
        out_npages: *mut usize,
    ) -> usize;
    fn libdeflate_gdeflate_compress_ex(
        c: *mut c_void,
        in_pages: *const InPage,
        out_pages: *mut OutPage,
        npages: usize,
    ) -> usize;
}

/// Largest compressed page of at most 64 KiB, at any level: 65,964 bytes.
///
/// The fork's page bound adds its sub-stream packets to the DEFLATE bound, which the fork
/// raises by two more packets per sub-stream only where `deflate_compress.c` is built as
/// part of the GDeflate compressor. That copy is hidden, so the library links the plain
/// DEFLATE bound and reports 256 bytes less; the output buffer takes the larger figure.
fn page_bound() -> usize {
    // SAFETY: a null compressor asks for the bound across every level.
    let linked = unsafe {
        libdeflate_gdeflate_compress_bound(
            std::ptr::null_mut(),
            GDEFLATE_PAGE as usize,
            std::ptr::null_mut(),
        )
    };
    linked + 2 * SUB_STREAMS * PACKET_BYTES
}

/// GDeflate sub-streams and the bytes of one packet of each.
const SUB_STREAMS: usize = 32;
const PACKET_BYTES: usize = 4;

/// The fork's codec at one compression level (1 fastest to 12 smallest).
#[derive(Copy, Clone, Debug)]
pub struct Libdeflate {
    level: i32,
}

impl Libdeflate {
    /// The codec at `level`; [`Error::Encode`] when it is outside 1 to 12.
    pub fn new(level: i32) -> Result<Self> {
        if !(1..=12).contains(&level) {
            return Err(Error::Encode(format!(
                "GDeflate level {level} is outside 1 to 12"
            )));
        }
        Ok(Self { level })
    }
}

/// A compressor, freed on drop. It is not safe to share between threads, so each thread
/// keeps its own.
struct Compressor(NonNull<c_void>);

impl Drop for Compressor {
    fn drop(&mut self) {
        // SAFETY: the pointer came from the fork's allocator and is freed once.
        unsafe { libdeflate_free_gdeflate_compressor(self.0.as_ptr()) }
    }
}

thread_local! {
    /// Compressors by level (index 0 unused).
    static COMPRESSORS: RefCell<Vec<Option<Compressor>>> = const { RefCell::new(Vec::new()) };
}

impl GDeflate for Libdeflate {
    fn compress(&self, page: &[u8], out: &mut Vec<u8>) -> Result<()> {
        if page.len() > GDEFLATE_PAGE as usize {
            return Err(Error::Encode(format!(
                "GDeflate page of {} bytes",
                page.len()
            )));
        }
        COMPRESSORS.with_borrow_mut(|compressors| {
            let level = self.level as usize;
            if compressors.len() <= level {
                compressors.resize_with(level + 1, || None);
            }
            let c = match &mut compressors[level] {
                Some(c) => c,
                slot => {
                    // SAFETY: the level was checked to be in range.
                    let ptr = unsafe { libdeflate_alloc_gdeflate_compressor(self.level) };
                    let ptr = NonNull::new(ptr).ok_or_else(|| {
                        Error::Encode("cannot allocate a GDeflate encoder".into())
                    })?;
                    slot.insert(Compressor(ptr))
                }
            };
            let bound = page_bound();
            let at = out.len();
            out.resize(at + bound, 0);
            let input = InPage {
                data: page.as_ptr().cast(),
                nbytes: page.len(),
            };
            let mut output = OutPage {
                data: out[at..].as_mut_ptr().cast(),
                nbytes: bound,
            };
            // SAFETY: one page of at most 64 KiB in, into a buffer of the bound's length; the
            // compressor is this thread's.
            let done = unsafe {
                libdeflate_gdeflate_compress_ex(c.0.as_ptr(), &raw const input, &raw mut output, 1)
            };
            if done != 1 || output.nbytes == 0 || output.nbytes > bound {
                out.truncate(at);
                return Err(Error::Encode(format!(
                    "GDeflate level {} failed on a {} byte page",
                    self.level,
                    page.len()
                )));
            }
            out.truncate(at + output.nbytes);
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: u64, n: usize) -> Vec<u8> {
        let mut x = seed | 1;
        Vec::from_fn(n, |_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
    }

    /// Stores `page` as the second GDeflate chunk of an archive blob, after a page of zeros
    /// that keeps the blob GDeflate however little `page` compresses, and decodes it back
    /// through the archive; returns its stored bytes.
    fn round_trip(g: Libdeflate, page: &[u8]) -> usize {
        use orr_pack::{Archive, ArchiveWriter, BlobIn, Class, Codec, Hash32, Target};

        let mut bytes = vec![0; GDEFLATE_PAGE as usize];
        bytes.extend_from_slice(page);
        let mut w = ArchiveWriter::create(Target::Memory).unwrap();
        w.set_gdeflate(Some(std::sync::Arc::new(g)));
        let head = BlobIn {
            mount: true,
            ..BlobIn::new(&[0])
        };
        let blobs = [head, BlobIn::new(&bytes)];
        w.add("p", Class::USER_FIRST, 1, Hash32([0; 32]), &blobs)
            .unwrap();
        let a = Archive::from_memory(w.finish().unwrap().unwrap()).unwrap();
        let b = a.blobs(&a.entries()[0])[1];
        assert_eq!((b.codec(), b.chunk_count), (Codec::GDeflate, 2));
        let stored = a.stored(&b, Some(1)).unwrap();
        assert!(
            stored.len().is_multiple_of(4) && stored.len() <= page_bound(),
            "level {}: {} byte page stored in {} bytes (bound {})",
            g.level,
            page.len(),
            stored.len(),
            page_bound()
        );
        let mut back = vec![0; page.len()];
        a.decode(&b, Some(1), stored, &mut back).unwrap();
        assert!(back == page, "level {} page differs", g.level);
        stored.len()
    }

    #[test]
    fn pages_fit_the_bound_in_whole_packets_at_every_level() {
        let full = GDEFLATE_PAGE as usize;
        let text: Vec<u8> = b"the loading queue decompresses pages of 64 KiB. "
            .iter()
            .copied()
            .cycle()
            .take(full)
            .collect();
        for level in 1..=12 {
            let g = Libdeflate::new(level).unwrap();
            for seed in 0..4 {
                let stored = round_trip(g, &random(seed + 1, full));
                assert!(stored > full, "random page compressed to {stored} bytes");
            }
            assert!(round_trip(g, &vec![0; full]) < 1024);
            assert!(round_trip(g, &text) < full / 8);
            round_trip(g, &random(99, 4099));
            round_trip(g, &text[..1]);
        }
    }

    #[test]
    fn bad_levels_and_oversized_pages_fail() {
        let g = Libdeflate::new(6).unwrap();
        assert!(Libdeflate::new(0).is_err() && Libdeflate::new(13).is_err());
        assert!(g.compress(&vec![0; 65537], &mut Vec::new()).is_err());
    }

    /// A writer with an encoder stores payload blobs the GPU reads as GDeflate, and keeps
    /// mount blobs and blobs the CPU parses as asked.
    #[test]
    fn blobs_the_cpu_parses_stay_zstd() {
        use orr_pack::{Archive, ArchiveWriter, BlobIn, Class, Codec, Hash32, Target};

        let bytes = vec![0; 100_000];
        let mut w = ArchiveWriter::create(Target::Memory).unwrap();
        w.set_gdeflate(Some(std::sync::Arc::new(Libdeflate::new(6).unwrap())));
        let blobs = [
            BlobIn {
                mount: true,
                ..BlobIn::new(&bytes)
            },
            BlobIn::new(&bytes),
            BlobIn {
                cpu: true,
                ..BlobIn::new(&bytes)
            },
        ];
        w.add("a", Class::USER_FIRST, 1, Hash32([0; 32]), &blobs)
            .unwrap();
        let a = Archive::from_memory(w.finish().unwrap().unwrap()).unwrap();
        let e = &a.entries()[0];
        let codecs: Vec<Codec> = a.blobs(e).iter().map(orr_pack::Blob::codec).collect();
        assert_eq!(codecs, [Codec::Zstd, Codec::GDeflate, Codec::Zstd]);
        a.verify(e).unwrap();
    }
}
