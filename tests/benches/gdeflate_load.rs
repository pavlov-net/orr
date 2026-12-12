#![allow(clippy::print_stdout)] // the bench reports measured figures

//! CPU zstd against GPU GDeflate on the payload blobs of the `.orr` archives under
//! `ORR_COOKED_SET` (cooked with `codec = "zstd"`). Each zstd blob is decoded once on
//! the CPU, then re-encoded as GDeflate 64 KiB pages at the cook's level. Prints sizes per
//! class, CPU decode rates (one thread and every thread) for zstd with its filters and for
//! libdeflate's GDeflate, and the GPU's GDeflate rate on the loading queue from staging
//! (system) memory, from imported host memory as the read arena is, and from device-local
//! memory, beside the copy of the decoded bytes that the CPU path needs instead. Rates are decoded GB/s, medians of `RUNS` after a warm-up.

use std::alloc::Layout;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use orr_cook::gdeflate::Libdeflate;
use orr_gpu::{DecompressRegion, Hazards, ImportedMemory, MemoryKind, QueueKind, Stages};
use orr_pack::{
    Archive, ArchiveWriter, AssetId, BlobIn, Class, Codec, GDEFLATE_PAGE, Hash32, Target,
};
use tests::gpu::{device, readback};

const RUNS: usize = 7;
const LEVEL: i32 = 12;
const WAIT: Duration = Duration::from_secs(120);

/// One zstd payload blob: its archive, index and decoded bytes.
struct Blob {
    archive: usize,
    blob: orr_pack::Blob,
    class: u16,
    stored: Vec<u8>,
    raw: Vec<u8>,
}

fn class_name(c: u16) -> String {
    let names = [
        "mesh",
        "texture",
        "material",
        "model",
        "instances",
        "raster",
        "skeleton",
        "clip",
        "neural",
        "subd",
        "volume",
        "tiles",
        "layout",
    ];
    names
        .get(usize::from(c).wrapping_sub(1))
        .map_or_else(|| format!("class {c:#x}"), |s| (*s).to_owned())
}

/// Runs `f` over `0..n` on `threads` threads and returns the wall time in seconds.
fn parallel(threads: usize, n: usize, f: &(dyn Fn(usize) + Sync)) -> f64 {
    let next = AtomicUsize::new(0);
    let start = Instant::now();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    f(i);
                }
            });
        }
    });
    start.elapsed().as_secs_f64()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Median wall time of `RUNS` runs after one warm-up.
fn timed(mut f: impl FnMut() -> f64) -> f64 {
    f();
    median(Vec::from_fn(RUNS, |_| f()))
}

fn main() {
    let Ok(dir) = std::env::var("ORR_COOKED_SET") else {
        println!("set ORR_COOKED_SET to a directory of cooked archives");
        return;
    };
    let mut paths = Vec::new();
    let mut stack = vec![std::path::PathBuf::from(dir)];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x.eq_ignore_ascii_case("orr")) {
                paths.push(p);
            }
        }
    }
    let archives: Vec<Archive> = paths.iter().map(|p| Archive::open(p).unwrap()).collect();

    // Every zstd payload blob, stored and decoded.
    let mut blobs = Vec::new();
    let mut other = 0u64;
    for (ai, a) in archives.iter().enumerate() {
        for e in a.entries() {
            for b in a.blobs(e) {
                if b.is_mount() {
                    continue;
                }
                if b.codec() != Codec::Zstd {
                    other += u64::from(b.raw_len);
                    continue;
                }
                let mut stored = vec![0; b.stored_len as usize];
                a.read_stored(b, &mut stored).unwrap();
                let mut raw = vec![0; b.raw_len as usize];
                a.decode(b, None, &stored, &mut raw).unwrap();
                blobs.push(Blob {
                    archive: ai,
                    blob: *b,
                    class: e.class,
                    stored,
                    raw,
                });
            }
        }
    }
    // Identical blobs share stored bytes in an archive; count each once.
    blobs.sort_by_key(|b| (b.archive, b.blob.offset));
    blobs.dedup_by_key(|b| (b.archive, b.blob.offset));

    // zstd chunks: (blob, chunk, offset into stored, offset into raw).
    let mut chunks = Vec::new();
    for (bi, b) in blobs.iter().enumerate() {
        let (mut s, mut r) = (0usize, 0usize);
        for (i, c) in (0u32..).zip(archives[b.archive].chunks(&b.blob)) {
            chunks.push((bi, i, s, r));
            s += c.stored_len as usize;
            r += b.blob.chunk_len(i) as usize;
        }
    }

    // Each blob's decoded bytes again as GDeflate 64 KiB pages at the cook's level, in an
    // archive the CPU decodes through as a loader does.
    let page = GDEFLATE_PAGE as usize;
    let start = Instant::now();
    let mut w = ArchiveWriter::create(Target::Memory).unwrap();
    w.set_gdeflate(Some(Arc::new(Libdeflate::new(LEVEL).unwrap())));
    let name = |bi: usize| format!("blob {bi}");
    for (bi, b) in blobs.iter().enumerate() {
        let mut key = [0; 32];
        key[..8].copy_from_slice(&(bi as u64).to_le_bytes());
        let head = BlobIn {
            mount: true,
            ..BlobIn::new(&[0])
        };
        let blobs = [head, BlobIn::new(&b.raw)];
        w.add(&name(bi), Class::USER_FIRST, 1, Hash32(key), &blobs)
            .unwrap();
    }
    let gd = Archive::from_memory(w.finish().unwrap().unwrap()).unwrap();
    let encode_s = start.elapsed().as_secs_f64();
    // (blob, its GDeflate blob, chunk) per page.
    let mut pages: Vec<(usize, orr_pack::Blob, u32)> = Vec::new();
    for bi in 0..blobs.len() {
        let e = gd.find(AssetId::from_name(&name(bi))).unwrap();
        let b = gd.blobs(e)[1];
        assert_eq!(b.codec(), Codec::GDeflate);
        pages.extend((0..u32::from(b.chunk_count)).map(|c| (bi, b, c)));
    }
    let compressed: Vec<&[u8]> = pages
        .iter()
        .map(|(_, b, c)| gd.stored(b, Some(*c)).unwrap())
        .collect();
    let page_raw = |i: usize| {
        let (bi, b, c) = pages[i];
        let at = c as usize * page;
        &blobs[bi].raw[at..at + b.chunk_len(c) as usize]
    };
    let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);

    // Sizes per class.
    let mut classes: std::collections::BTreeMap<u16, (u64, u64, u64)> = Default::default();
    for b in &blobs {
        let c = classes.entry(b.class).or_default();
        c.0 += b.raw.len() as u64;
        c.1 += b.stored.len() as u64;
    }
    for (i, c) in compressed.iter().enumerate() {
        classes.entry(blobs[pages[i].0].class).or_default().2 += c.len() as u64;
    }
    let raw_total: u64 = classes.values().map(|c| c.0).sum();
    let zstd_total: u64 = classes.values().map(|c| c.1).sum();
    let gd_total: u64 = classes.values().map(|c| c.2).sum();
    println!(
        "{} archives, {} zstd payload blobs, {} zstd chunks, {} GDeflate pages; {:.1} MB in other codecs skipped",
        archives.len(),
        blobs.len(),
        chunks.len(),
        pages.len(),
        other as f64 / 1e6
    );
    println!("GDeflate level {LEVEL} encode: {encode_s:.1} s");
    println!("class        raw MB   zstd+filter  GDeflate 64K");
    for (c, (r, z, g)) in &classes {
        println!(
            "{:<10} {:>8.1}   {:>6.1}%       {:>6.1}%",
            class_name(*c),
            *r as f64 / 1e6,
            100.0 * *z as f64 / *r as f64,
            100.0 * *g as f64 / *r as f64
        );
    }
    println!(
        "{:<10} {:>8.1}   {:>6.1}%       {:>6.1}%",
        "all",
        raw_total as f64 / 1e6,
        100.0 * zstd_total as f64 / raw_total as f64,
        100.0 * gd_total as f64 / raw_total as f64
    );
    let rate = |s: f64| raw_total as f64 / s / 1e9;

    // CPU zstd, filters undone, into per-thread scratch.
    let chunk_raw_max = blobs
        .iter()
        .map(|b| b.blob.chunk_raw_len() as usize)
        .max()
        .unwrap_or(0);
    let zstd = |threads: usize| {
        timed(|| {
            parallel(threads, chunks.len(), &|i| {
                thread_local! {
                    static DST: std::cell::RefCell<Vec<u8>> = Default::default();
                }
                let (bi, ci, s, r) = chunks[i];
                let b = &blobs[bi];
                let n = b.blob.chunk_len(ci) as usize;
                DST.with_borrow_mut(|dst| {
                    dst.resize(chunk_raw_max, 0);
                    archives[b.archive]
                        .decode(&b.blob, Some(ci), &b.stored[s..], &mut dst[..n])
                        .unwrap();
                    debug_assert!(dst[..n] == b.raw[r..r + n]);
                });
            })
        })
    };
    let gdeflate_cpu = |threads: usize| {
        timed(|| {
            parallel(threads, pages.len(), &|i| {
                thread_local! {
                    static DST: std::cell::RefCell<Vec<u8>> = Default::default();
                }
                let (_, b, c) = pages[i];
                let n = page_raw(i).len();
                DST.with_borrow_mut(|dst| {
                    dst.resize(page, 0);
                    gd.decode(&b, Some(c), compressed[i], &mut dst[..n])
                        .unwrap();
                });
            })
        })
    };
    let (z1, zn) = (zstd(1), zstd(threads));
    let (g1, gn) = (gdeflate_cpu(1), gdeflate_cpu(threads));
    println!(
        "CPU zstd+filter:   1 thread {:.2} GB/s, {threads} threads {:.2} GB/s",
        rate(z1),
        rate(zn)
    );
    println!(
        "CPU GDeflate:      1 thread {:.2} GB/s, {threads} threads {:.2} GB/s",
        rate(g1),
        rate(gn)
    );

    // GPU.
    let d = device();
    if !d.caps().memory_decompression {
        println!("no memory decompression on this device");
        return;
    }
    let limit = d.caps().limits.max_decompress_regions as usize;
    let loading = d.queue(QueueKind::Loading).unwrap();
    let mut offsets = Vec::with_capacity(compressed.len());
    let mut total = 0usize;
    for c in &compressed {
        offsets.push(total);
        total += c.len().next_multiple_of(4);
    }
    let mut staging = d
        .gpu_malloc::<u8>(MemoryKind::Staging, total as u64, "gdeflate pages")
        .unwrap();
    {
        let s = staging.as_mut_slice().unwrap();
        for (c, &o) in compressed.iter().zip(&offsets) {
            s[o..o + c.len()].copy_from_slice(c);
        }
    }
    let local = d
        .gpu_malloc::<u8>(
            MemoryKind::DeviceLocal,
            total as u64,
            "gdeflate pages local",
        )
        .unwrap();
    // Decoded pages at 64 KiB strides, and the decoded bytes in staging for the copy the CPU
    // path makes.
    let out_len = (pages.len() * page) as u64;
    let out = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, out_len, "gdeflate out")
        .unwrap();
    let mut raw_staging = d
        .gpu_malloc::<u8>(MemoryKind::Staging, raw_total, "decoded bytes")
        .unwrap();
    {
        let s = raw_staging.as_mut_slice().unwrap();
        let mut at = 0;
        for b in &blobs {
            s[at..at + b.raw.len()].copy_from_slice(&b.raw);
            at += b.raw.len();
        }
    }
    let raw_local = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, raw_total, "decoded bytes local")
        .unwrap();
    let mut list = loading.command_list().unwrap();
    list.copy(local.gpu(), staging.gpu(), total as u64);
    list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
    loading
        .wait(loading.submit(vec![list], &[]).unwrap(), WAIT)
        .unwrap();

    let regions_for = |src: u64| {
        Vec::from_fn(pages.len(), |i| DecompressRegion {
            src: src + offsets[i] as u64,
            dst: out.gpu().address().0 + (i * page) as u64,
            compressed_bytes: compressed[i].len() as u64,
            decompressed_bytes: page_raw(i).len() as u64,
        })
    };
    let upload = |v: &[DecompressRegion], name| {
        let mut a = d
            .gpu_malloc::<DecompressRegion>(MemoryKind::Upload, v.len() as u64, name)
            .unwrap();
        a.as_mut_slice().unwrap().copy_from_slice(v);
        a
    };
    let from_staging = upload(&regions_for(staging.gpu().address().0), "regions staging");
    let from_local = upload(&regions_for(local.gpu().address().0), "regions local");
    let imported = d
        .caps()
        .host_memory_import
        .then(|| import_pages(&compressed, &offsets, total));
    let from_imported = imported
        .as_ref()
        .map(|m| upload(&regions_for(m.gpu().0), "regions imported"));
    let counts: Vec<u32> = (0..pages.len())
        .step_by(limit)
        .map(|s| (pages.len() - s).min(limit) as u32)
        .collect();
    let mut count_at = d
        .gpu_malloc::<u32>(MemoryKind::Upload, counts.len() as u64, "counts")
        .unwrap();
    count_at.as_mut_slice().unwrap().copy_from_slice(&counts);

    // One timed pass; returns (GPU ms, wall ms from submit to wait).
    let run = |record: &dyn Fn(&mut orr_gpu::CommandList<'_>)| {
        let mut list = loading.command_list().unwrap();
        list.set_exact_timing(true);
        list.begin_pass("bench", false);
        record(&mut list);
        list.end_pass();
        list.barrier(Stages::ALL, Stages::HOST, Hazards::empty());
        let start = Instant::now();
        let done = loading.submit(vec![list], &[]).unwrap();
        loading.wait(done, WAIT).unwrap();
        let wall = start.elapsed().as_secs_f64() * 1e3;
        let gpu = d
            .pass_results(done)
            .unwrap_or_default()
            .iter()
            .map(|r| r.gpu_ms)
            .sum::<f64>();
        (gpu, wall)
    };
    let gpu_timed = |record: &dyn Fn(&mut orr_gpu::CommandList<'_>)| {
        run(record);
        let r: Vec<(f64, f64)> = Vec::from_fn(RUNS, |_| run(record));
        (
            median(r.iter().map(|x| x.0).collect()),
            median(r.iter().map(|x| x.1).collect()),
        )
    };
    let (counts, count_ptr) = (counts.as_slice(), count_at.gpu());
    let decompress = |regions: orr_gpu::GpuPtr<DecompressRegion>| {
        move |list: &mut orr_gpu::CommandList<'_>| {
            for (k, &n) in counts.iter().enumerate() {
                list.decompress(
                    regions.offset((k * limit) as u64),
                    count_ptr.offset(k as u64),
                    n,
                );
            }
        }
    };
    let report = |name: &str, (gpu, wall): (f64, f64)| {
        println!(
            "{name:<34} {:>7.2} ms GPU ({:>6.2} GB/s decoded), {:>7.2} ms submit to wait",
            gpu,
            raw_total as f64 / (gpu * 1e6),
            wall
        );
    };
    report(
        "GPU GDeflate from staging",
        gpu_timed(&decompress(from_staging.gpu())),
    );
    if let Some(regions) = &from_imported {
        report(
            "GPU GDeflate from imported memory",
            gpu_timed(&decompress(regions.gpu())),
        );
    }
    report(
        "GPU GDeflate from device-local",
        gpu_timed(&decompress(from_local.gpu())),
    );
    report(
        "copy decoded bytes staging->local",
        gpu_timed(&|list| list.copy(raw_local.gpu(), raw_staging.gpu(), raw_total)),
    );
    report(
        "copy GDeflate pages staging->local",
        gpu_timed(&|list| list.copy(local.gpu(), staging.gpu(), total as u64)),
    );

    // Check the GPU's output once.
    let host = readback::<u8>(out_len, "gdeflate readback");
    let mut list = loading.command_list().unwrap();
    decompress(from_staging.gpu())(&mut list);
    list.barrier(Stages::DECOMPRESS, Stages::TRANSFER, Hazards::empty());
    list.copy(host.gpu(), out.gpu(), out_len);
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    loading
        .wait(loading.submit(vec![list], &[]).unwrap(), WAIT)
        .unwrap();
    let got = host.as_slice().unwrap();
    let bad = (0..pages.len())
        .filter(|&i| {
            let r = page_raw(i);
            got[i * page..i * page + r.len()] != *r
        })
        .count();
    println!("GPU output check: {bad} of {} pages differ", pages.len());
}

/// Host memory the device imports, as the read arena is, holding the compressed pages at
/// `offsets`.
fn import_pages(compressed: &[&[u8]], offsets: &[usize], total: usize) -> ImportedMemory {
    struct Pages(NonNull<u8>, Layout);
    // SAFETY: the pages are plain bytes that only the import reads.
    unsafe impl Send for Pages {}
    // SAFETY: as above.
    unsafe impl Sync for Pages {}
    impl Drop for Pages {
        fn drop(&mut self) {
            // SAFETY: allocated below with this layout and freed once.
            unsafe { std::alloc::dealloc(self.0.as_ptr(), self.1) }
        }
    }
    let d = device();
    let align = d.caps().limits.host_import_align as usize;
    let layout = Layout::from_size_align(total.next_multiple_of(align), align).unwrap();
    // SAFETY: the layout is not empty.
    let ptr = NonNull::new(unsafe { std::alloc::alloc_zeroed(layout) }).expect("memory");
    // SAFETY: the allocation holds `layout.size()` bytes, past every page.
    let bytes = unsafe { std::slice::from_raw_parts_mut(ptr.as_ptr(), layout.size()) };
    for (c, &o) in compressed.iter().zip(offsets) {
        bytes[o..o + c.len()].copy_from_slice(c);
    }
    let len = layout.size() as u64;
    // SAFETY: `Pages` keeps the allocation until the import drops it.
    let m = unsafe {
        d.import_host_memory(
            ptr,
            len,
            Box::new(Pages(ptr, layout)),
            "gdeflate pages imported",
        )
    }
    .expect("host memory import");
    m.flush(0, len).unwrap();
    m
}
