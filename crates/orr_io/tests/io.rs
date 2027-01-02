//! The read ring against positioned reads, and short reads at the end of a file.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use orr_io::{
    AlignedBuf, RING_DEPTH, Read, ReadBuffers, ReadFile, Ring, SECTOR, Wake, open_shared, read_at,
};

fn path(name: &str) -> PathBuf {
    // Bazel's directory for the test, or else Cargo's.
    let dir = std::env::var_os("TEST_TMPDIR");
    let dir = dir.or_else(|| option_env!("CARGO_TARGET_TMPDIR").map(Into::into));
    PathBuf::from(dir.unwrap()).join(name)
}

fn bytes(len: usize) -> Vec<u8> {
    let mut x = 0x9e37_79b9_7f4a_7c15_u64;
    Vec::from_fn(len, |_| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x as u8
    })
}

/// An arena for fewer reads than a ring keeps in flight: the others take memory of their own.
fn buffers() -> ReadBuffers {
    ReadBuffers::new(RING_DEPTH / 2 * SECTOR).unwrap()
}

type Results = Arc<Mutex<Vec<Option<Vec<u8>>>>>;

fn run_ring(mut ring: Ring, file: &Arc<ReadFile>, reads: &[(u64, usize)]) -> Vec<Vec<u8>> {
    let results: Results = Arc::new(Mutex::new(vec![None; reads.len()]));
    for (i, &(offset, len)) in reads.iter().enumerate() {
        let results = Arc::clone(&results);
        ring.push(Read {
            file: Arc::clone(file),
            offset,
            len,
            into: None,
            done: Box::new(move |r| {
                let buf = r.expect("ring read");
                results.lock().unwrap()[i] = Some(buf.as_slice().to_vec());
            }),
        });
    }
    let wake = Wake::default();
    loop {
        ring.pump();
        if !ring.busy() {
            break;
        }
        wake.wait(Some(&ring), None);
    }
    let results = std::mem::take(&mut *results.lock().unwrap());
    results
        .into_iter()
        .map(|r| r.expect("every read completes"))
        .collect()
}

#[test]
fn ring_matches_positioned_reads() {
    // A file that ends on a sector takes one more read to find its end.
    for len in [37 * SECTOR + 123, 37 * SECTOR] {
        let data = bytes(len);
        let p = path("ring.bin");
        fs::write(&p, &data).unwrap();
        let file = Arc::new(ReadFile::open(&p).unwrap());
        let plain = fs::File::open(&p).unwrap();

        // More reads than the ring keeps in flight, with lengths that are not whole sectors and
        // reads that cross, end at and start past the end of the file.
        let mut reads: Vec<(u64, usize)> = Vec::from_fn(150, |i| {
            (
                (i * 7 % 36) as u64 * SECTOR as u64,
                1 + i * 997 % (3 * SECTOR),
            )
        });
        reads.extend([
            (36 * SECTOR as u64, 2 * SECTOR),
            (37 * SECTOR as u64, SECTOR),
            (37 * SECTOR as u64, 123),
            (38 * SECTOR as u64, SECTOR),
        ]);
        let expected: Vec<Vec<u8>> = reads
            .iter()
            .map(|&(offset, n)| {
                let mut buf = vec![0; n];
                let got = read_at(&plain, offset, &mut buf).unwrap();
                buf.truncate(got);
                buf
            })
            .collect();

        let buffers = buffers();
        let Some(ring) = Ring::native(&buffers) else {
            #[allow(clippy::print_stderr)]
            {
                eprintln!("skipping the ring: the system has none");
            }
            return;
        };
        let got = run_ring(ring, &file, &reads);
        for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
            assert!(g == e, "read {i} {:?}", reads[i]);
        }
    }
}

#[test]
fn a_ring_reads_on_while_buffers_held_on_another_thread_fill_its_arena() {
    // Two files, so the ring's file registrations change between and within bursts.
    let a = bytes(8 * SECTOR);
    let b: Vec<u8> = a.iter().rev().copied().collect();
    let files: Vec<(Arc<ReadFile>, Vec<u8>)> = [("held-a.bin", a), ("held-b.bin", b)]
        .into_iter()
        .map(|(name, data)| {
            let p = path(name);
            fs::write(&p, &data).unwrap();
            (Arc::new(ReadFile::open(&p).unwrap()), data)
        })
        .collect();
    // Room for two of the sixteen reads a burst: the others take memory of their own.
    let buffers = ReadBuffers::new(2 * SECTOR).unwrap();
    let Some(mut ring) = Ring::native(&buffers) else {
        return;
    };
    let (held, holder) = std::sync::mpsc::channel::<AlignedBuf>();
    let holder = std::thread::spawn(move || {
        for buf in holder {
            std::thread::sleep(Duration::from_millis(2));
            drop(buf);
        }
    });
    let wrong = Arc::new(Mutex::new(Vec::new()));
    let wake = Wake::default();
    let finished = AtomicBool::new(false);
    let limit = Duration::from_secs(10);
    let start = Instant::now();
    std::thread::scope(|s| {
        // Ends a wait that nothing else would, so that a stuck ring fails the test.
        s.spawn(|| {
            while !finished.load(Ordering::Relaxed) && start.elapsed() < limit {
                std::thread::sleep(Duration::from_millis(10));
            }
            wake.set();
        });
        for burst in 0..6 {
            for i in 0..16 {
                let f = if burst < 4 { burst % 2 } else { i % 2 };
                let (file, data) = &files[f];
                let offset = i % 8 * SECTOR;
                let want = data[offset..offset + SECTOR].to_vec();
                let (held, wrong) = (held.clone(), Arc::clone(&wrong));
                ring.push(Read {
                    file: Arc::clone(file),
                    offset: offset as u64,
                    len: SECTOR,
                    into: None,
                    done: Box::new(move |r| {
                        let buf = r.expect("ring read");
                        if buf.as_slice() != want {
                            wrong.lock().unwrap().push((burst, i));
                        }
                        held.send(buf).unwrap();
                    }),
                });
            }
            loop {
                ring.pump();
                if !ring.busy() {
                    break;
                }
                wake.wait(Some(&ring), None);
                assert!(start.elapsed() < limit, "the ring stopped reading");
            }
        }
        finished.store(true, Ordering::Relaxed);
    });
    drop(held);
    holder.join().unwrap();
    assert_eq!(*wrong.lock().unwrap(), []);
    let whole = buffers
        .try_take(2 * SECTOR)
        .expect("the held ranges came back");
    assert_eq!(buffers.offset(&whole), Some(0));
}

#[test]
fn ring_finishes_when_every_read_completes_before_the_wait() {
    let p = path("drain.bin");
    fs::write(&p, bytes(SECTOR)).unwrap();
    let file = Arc::new(ReadFile::open(&p).unwrap());
    let Some(mut ring) = Ring::native(&buffers()) else {
        return;
    };
    // More reads than the ring keeps in flight.
    for _ in 0..200 {
        ring.push(Read {
            file: Arc::clone(&file),
            offset: 0,
            len: SECTOR,
            into: None,
            done: Box::new(|r| drop(r.expect("ring read"))),
        });
    }
    let wake = Wake::default();
    let finished = AtomicBool::new(false);
    let limit = Duration::from_secs(10);
    let start = Instant::now();
    std::thread::scope(|s| {
        // Ends a wait that nothing else would, so that a stuck ring fails the test.
        s.spawn(|| {
            while !finished.load(Ordering::Relaxed) && start.elapsed() < limit {
                std::thread::sleep(Duration::from_millis(10));
            }
            wake.set();
        });
        loop {
            ring.pump();
            if !ring.busy() {
                break;
            }
            // Everything in flight finishes here, so the wait takes the event for all of it.
            std::thread::sleep(Duration::from_millis(20));
            wake.wait(Some(&ring), None);
            assert!(start.elapsed() < limit, "the ring stopped reading");
        }
        finished.store(true, Ordering::Relaxed);
    });
}

#[test]
fn read_at_is_short_only_at_end_of_file() {
    let p = path("short.bin");
    let data = bytes(SECTOR + 10);
    fs::write(&p, &data).unwrap();
    let f = fs::File::open(&p).unwrap();
    for (offset, want) in [
        (0, 64),
        (SECTOR as u64 - 6, 16),
        (SECTOR as u64 + 10, 0),
        (2 * SECTOR as u64, 0),
    ] {
        let mut buf = vec![0; 64];
        let n = read_at(&f, offset, &mut buf).unwrap();
        assert_eq!(n, want, "offset {offset}");
        assert_eq!(&buf[..n], &data[data.len().min(offset as usize)..][..n]);
    }
}

#[test]
fn reads_on_many_threads_match_the_file() {
    // A file that ends on a sector takes one more read to find its end.
    for len in [64 * SECTOR + 123, 64 * SECTOR] {
        let data = bytes(len);
        let p = path("threads.bin");
        fs::write(&p, &data).unwrap();
        let file = ReadFile::open(&p).unwrap();
        std::thread::scope(|s| {
            for t in 0..8 {
                let (file, data) = (&file, &data);
                s.spawn(move || {
                    let mut buf = AlignedBuf::new(3 * SECTOR);
                    for i in 0..200 {
                        // Every thread reaches the last sectors and the sector past the end.
                        let offset = (i * 7 + t) % 66 * SECTOR;
                        file.read(offset as u64, &mut buf).unwrap();
                        let start = offset.min(len);
                        let end = (offset + 3 * SECTOR).min(len);
                        assert!(buf.as_slice() == &data[start..end], "offset {offset}");
                    }
                });
            }
        });
    }
}

#[test]
fn open_file_can_be_replaced_by_rename() {
    let p = path("replace.bin");
    let new = path("replace.new");
    fs::write(&p, b"old contents").unwrap();
    let shared = open_shared(&p).unwrap();
    let file = Arc::new(ReadFile::open(&p).unwrap());

    fs::write(&new, b"new").unwrap();
    fs::rename(&new, &p).unwrap();
    assert_eq!(fs::read(&p).unwrap(), b"new");

    let mut buf = [0; 32];
    let n = read_at(&shared, 0, &mut buf).unwrap();
    assert_eq!(&buf[..n], b"old contents");
    let mut sector = AlignedBuf::new(SECTOR);
    file.read(0, &mut sector).unwrap();
    assert_eq!(sector.as_slice(), b"old contents");
    let buffers = buffers();
    if let Some(ring) = Ring::native(&buffers) {
        assert_eq!(run_ring(ring, &file, &[(0, SECTOR)]), [b"old contents"]);
    }
}

#[test]
fn handles_opened_together_name_one_file_while_the_path_is_replaced() {
    let dir = path("together");
    // A link that an earlier run left would be to the same file, which a rename leaves as it is.
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    let (p, new) = (dir.join("read.bin"), dir.join("new.bin"));
    fs::write(&p, [0; SECTOR]).unwrap();
    // Links to files that stay replace the path more often than new files would.
    let files = [1, 2].map(|i| {
        let file = dir.join(format!("{i}.bin"));
        fs::write(&file, [i; SECTOR]).unwrap();
        file
    });
    std::thread::scope(|s| {
        let reader = s.spawn(|| {
            for _ in 0..500 {
                let (file, shared) = ReadFile::open_with_shared(&p).unwrap();
                let mut sector = AlignedBuf::new(SECTOR);
                file.read(0, &mut sector).unwrap();
                let mut byte = [0];
                read_at(&shared, 0, &mut byte).unwrap();
                assert_eq!(sector.as_slice()[0], byte[0]);
            }
        });
        for file in files.iter().cycle() {
            if reader.is_finished() {
                break;
            }
            fs::hard_link(file, &new).unwrap();
            fs::rename(&new, &p).unwrap();
        }
    });
}

#[test]
fn an_arena_starts_at_an_alignment_past_the_page_and_holds_its_bytes() {
    let align = 1 << 21;
    let buffers = ReadBuffers::aligned(3 * SECTOR, align).unwrap();
    let (at, len) = buffers.pages();
    assert!(at.as_ptr().addr().is_multiple_of(align) && len == 3 * SECTOR);
    let mut buf = buffers.try_take(len).expect("the whole arena");
    buf.spare_capacity_mut().fill(std::mem::MaybeUninit::new(7));
    // SAFETY: every byte was just written.
    unsafe { buf.set_filled(len) };
    assert!(buf.as_slice().iter().all(|&b| b == 7));
}
