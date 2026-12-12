//! GDeflate blobs written by the cook's encoder decompress bit-exact on the loading queue's
//! indirect-count path, one region per chunk as the archive stores them.

use std::sync::Arc;
use std::time::Duration;

use orr_cook::gdeflate::Libdeflate;
use orr_gpu::{DecompressRegion, Hazards, MemoryKind, QueueKind, Stages};
use orr_pack::{Archive, ArchiveWriter, BlobIn, Class, Codec, GDEFLATE_PAGE, Hash32, Target};
use tests::gpu::{assert_clean, device, readback, render, require, upload};

const WAIT: Duration = Duration::from_secs(60);

/// Text, all-zero and incompressible pages in turn, then a short last page.
fn source() -> Vec<u8> {
    let page = GDEFLATE_PAGE as usize;
    let mut x = 11u64;
    let mut random = |n: usize| -> Vec<u8> {
        Vec::from_fn(n, |_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
    };
    let mut bytes = Vec::new();
    for i in 0..30 {
        match i % 3 {
            0 => bytes.extend((0..page).map(|j| b"orr loads pages "[(j + i) % 16])),
            1 => bytes.resize(bytes.len() + page, 0),
            _ => bytes.extend(random(page)),
        }
    }
    bytes.extend(random(1001));
    bytes
}

/// A memory archive holding `bytes` as one GDeflate blob at `level`.
fn cooked(bytes: &[u8], level: i32) -> Archive {
    let mut w = ArchiveWriter::create(Target::Memory).unwrap();
    w.set_gdeflate(Some(Arc::new(Libdeflate::new(level).unwrap())));
    w.add(
        "pages",
        Class::USER_FIRST,
        1,
        Hash32([0; 32]),
        &[BlobIn::new(bytes)],
    )
    .unwrap();
    Archive::from_memory(w.finish().unwrap().unwrap()).unwrap()
}

#[test]
fn cooked_pages_decompress_on_the_loading_queue() {
    let d = device();
    if !require(
        d.caps().memory_decompression,
        "GDeflate needs memory decompression",
    ) {
        return;
    }
    let source = source();
    let loading = d.queue(QueueKind::Loading).unwrap();
    for level in [1, 12] {
        let a = cooked(&source, level);
        let b = a.blobs(&a.entries()[0])[0];
        assert_eq!(b.codec(), Codec::GDeflate);
        let chunks = a.chunks(&b);
        let n = chunks.len();
        let stored = upload(a.stored(&b, None).unwrap(), "gdeflate input");
        let out = d
            .gpu_malloc::<u8>(MemoryKind::DeviceLocal, source.len() as u64, "gdeflate out")
            .unwrap();
        let mut src = stored.gpu().address().0;
        let regions: Vec<DecompressRegion> = Vec::from_fn(n, |i| {
            let region = DecompressRegion {
                src,
                dst: out.gpu().address().0 + u64::from(b.chunk_raw_len()) * i as u64,
                compressed_bytes: u64::from(chunks[i].stored_len),
                decompressed_bytes: u64::from(b.chunk_len(i as u32)),
            };
            src += region.compressed_bytes;
            region
        });
        let regions = upload(&regions, "gdeflate regions");
        let cleared = upload(&vec![0xcdu8; source.len()], "gdeflate clear");
        let host = readback::<u8>(source.len() as u64, "gdeflate readback");
        // A count below the maximum leaves the regions after it untouched.
        for count in [n as u32, n as u32 - 5] {
            let count_at = upload(&[count], "gdeflate count");
            let mut list = loading.command_list().unwrap();
            list.copy(out.gpu(), cleared.gpu(), out.size());
            list.barrier(Stages::TRANSFER, Stages::DECOMPRESS, Hazards::empty());
            list.decompress(regions.gpu(), count_at.gpu(), n as u32);
            list.barrier(Stages::DECOMPRESS, Stages::TRANSFER, Hazards::empty());
            let decompressed = loading.submit(vec![list], &[]).unwrap();
            let mut list = render().command_list().unwrap();
            list.copy(host.gpu(), out.gpu(), out.size());
            list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
            let read = render().submit(vec![list], &[decompressed]).unwrap();
            render().wait(read, WAIT).unwrap();
            let got = host.as_slice().unwrap();
            let page = b.chunk_raw_len() as usize;
            for i in 0..n {
                let span = i * page..(i * page + page).min(source.len());
                if i < count as usize {
                    assert!(
                        got[span.clone()] == source[span],
                        "level {level}: page {i} of {count} differs"
                    );
                } else {
                    assert!(
                        got[span].iter().all(|&v| v == 0xcd),
                        "level {level}: page {i} past the count of {count} was written"
                    );
                }
            }
        }
    }
    assert_clean();
}

/// The bad input a corrupt-page test feeds the decompression.
#[derive(Copy, Clone)]
enum Corrupt {
    /// Random bytes of a page's stored length.
    Random,
    /// A page with every 97th byte flipped.
    Flipped,
    /// The first half of a page.
    Truncated,
    /// Zero bytes of a page's stored length.
    Zeroed,
    /// A good page, with 4 KiB fewer decoded bytes claimed than it holds.
    ShortClaim,
    /// The short last page, claiming a whole page.
    LongClaim,
    /// The first packet of a page alone.
    OnePacket,
}

/// Corrupt pages of one kind, as an untrusted archive can hold, leave the device working and
/// write nothing past their regions. Each kind is its own test, so a run in a process per test
/// shows which kinds lose the device.
fn corrupt_pages_stay_in_their_regions(kind: Corrupt) {
    if !tests::gpu::fault_allowed() {
        return;
    }
    let d = device();
    if !require(
        d.caps().memory_decompression,
        "GDeflate needs memory decompression",
    ) {
        return;
    }
    let source = source();
    let a = cooked(&source, 12);
    let b = a.blobs(&a.entries()[0])[0];
    let stored = a.stored(&b, None).unwrap();
    let mut pages: Vec<&[u8]> = Vec::new();
    let mut at = 0;
    for c in a.chunks(&b) {
        pages.push(&stored[at..at + c.stored_len as usize]);
        at += c.stored_len as usize;
    }
    let page = GDEFLATE_PAGE as usize;
    let mut x = 5u64;
    let mut noise = |n: usize| {
        Vec::from_fn(n, |_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
    };
    // (compressed bytes, decompressed length claimed), for the text, zero and random pages.
    let cases: Vec<(Vec<u8>, usize)> = match kind {
        Corrupt::LongClaim => vec![(pages[pages.len() - 1].to_vec(), page)],
        Corrupt::OnePacket => vec![(pages[0][..4].to_vec(), page)],
        _ => pages
            .iter()
            .take(6)
            .map(|&p| match kind {
                Corrupt::Random => (noise(p.len()), page),
                Corrupt::Flipped => {
                    let mut flipped = p.to_vec();
                    for k in (0..flipped.len()).step_by(97) {
                        flipped[k] ^= 0x5a;
                    }
                    (flipped, page)
                }
                Corrupt::Truncated => (p[..(p.len() / 2).next_multiple_of(4)].to_vec(), page),
                Corrupt::Zeroed => (vec![0; p.len()], page),
                _ => (p.to_vec(), page - 4096),
            })
            .collect(),
    };

    let mut src = Vec::new();
    let mut offsets = Vec::new();
    for (bytes, _) in &cases {
        offsets.push(src.len() as u64);
        src.extend_from_slice(bytes);
        src.resize(src.len().next_multiple_of(4), 0);
    }
    let src = upload(&src, "corrupt pages");
    // Each region writes at a stride of two pages, so the second page of each is a guard.
    let stride = 2 * page;
    let out_len = (cases.len() * stride) as u64;
    let out = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, out_len, "corrupt out")
        .unwrap();
    let regions: Vec<DecompressRegion> = Vec::from_fn(cases.len(), |i| DecompressRegion {
        src: src.gpu().address().0 + offsets[i],
        dst: out.gpu().address().0 + (i * stride) as u64,
        compressed_bytes: cases[i].0.len() as u64,
        decompressed_bytes: cases[i].1 as u64,
    });
    let n = regions.len() as u32;
    let regions = upload(&regions, "corrupt regions");
    let count_at = upload(&[n], "corrupt count");
    let cleared = upload(&vec![0xcdu8; out_len as usize], "corrupt clear");
    let host = readback::<u8>(out_len, "corrupt readback");
    let loading = d.queue(QueueKind::Loading).unwrap();
    let mut list = loading.command_list().unwrap();
    list.copy(out.gpu(), cleared.gpu(), out_len);
    list.barrier(Stages::TRANSFER, Stages::DECOMPRESS, Hazards::empty());
    list.decompress(regions.gpu(), count_at.gpu(), n);
    list.barrier(Stages::DECOMPRESS, Stages::TRANSFER, Hazards::empty());
    list.copy(host.gpu(), out.gpu(), out_len);
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    let done = loading.submit(vec![list], &[]).unwrap();
    loading
        .wait(done, WAIT)
        .expect("corrupt pages lost the device");
    let got = host.as_slice().unwrap();
    for (i, (_, claim)) in cases.iter().enumerate() {
        let region = &got[i * stride..i * stride + claim];
        let guard = &got[i * stride + claim..(i + 1) * stride];
        let written = region.iter().filter(|&&v| v != 0xcd).count();
        log::info!("page {i}: {written} of {claim} bytes written");
        assert!(
            guard.iter().all(|&v| v == 0xcd),
            "page {i}: wrote past its region"
        );
    }

    // The device still decompresses good pages.
    let good = upload(pages[0], "good page");
    let region = upload(
        &[DecompressRegion {
            src: good.gpu().address().0,
            dst: out.gpu().address().0,
            compressed_bytes: pages[0].len() as u64,
            decompressed_bytes: page as u64,
        }],
        "good region",
    );
    let count_at = upload(&[1u32], "good count");
    let mut list = loading.command_list().unwrap();
    list.decompress(region.gpu(), count_at.gpu(), 1);
    list.barrier(Stages::DECOMPRESS, Stages::TRANSFER, Hazards::empty());
    list.copy(host.gpu(), out.gpu(), page as u64);
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    let done = loading.submit(vec![list], &[]).unwrap();
    loading.wait(done, WAIT).unwrap();
    assert!(host.as_slice().unwrap()[..page] == source[..page]);
    assert_clean();
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn random_pages_stay_in_their_regions() {
    corrupt_pages_stay_in_their_regions(Corrupt::Random);
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn flipped_pages_stay_in_their_regions() {
    corrupt_pages_stay_in_their_regions(Corrupt::Flipped);
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn truncated_pages_stay_in_their_regions() {
    corrupt_pages_stay_in_their_regions(Corrupt::Truncated);
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn zeroed_pages_stay_in_their_regions() {
    corrupt_pages_stay_in_their_regions(Corrupt::Zeroed);
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn short_claims_stay_in_their_regions() {
    corrupt_pages_stay_in_their_regions(Corrupt::ShortClaim);
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn long_claims_stay_in_their_regions() {
    corrupt_pages_stay_in_their_regions(Corrupt::LongClaim);
}

#[test]
#[ignore = "can lose the device; ORR_GPU_EXPECT_FAULT=1 runs it"]
fn one_packet_stays_in_its_region() {
    corrupt_pages_stay_in_their_regions(Corrupt::OnePacket);
}
