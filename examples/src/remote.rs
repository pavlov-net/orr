//! Packs on a server, of which a run fetches the ranges it reads and nothing else. What it fetched
//! stays in the OS temp directory for later runs.

use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use orr::pack::{Archive, AssetId};
use orr::scene::{AlignedBuf, PackSource, RangeReads, ReadDone};

/// Requests that run at once: over a link with a delay they, not its rate, bound small reads.
const CONNECTIONS: usize = 32;
/// The most bytes one request asks for: a large read takes all connections, and ends soon after
/// the slowest of them has little left.
const PIECE: usize = 256 << 10;
/// Bytes that the record of what is kept counts by.
const SECTOR: u64 = 4096;
/// How long a thread with nothing to read waits before it records what was kept.
const IDLE: Duration = Duration::from_secs(1);
/// How often a request that a broken connection ends is made again.
const TRIES: u32 = 5;

/// The pack `name`: a file in `dir`, or a URL.
pub fn source(dir: &Path, name: &str) -> PackSource {
    if is_url(name) {
        let remote = Remote::open(name).unwrap_or_else(|e| panic!("{name}: {e}"));
        PackSource::Ranges(Arc::new(remote))
    } else {
        PackSource::File(dir.join(name))
    }
}

pub fn is_url(name: &str) -> bool {
    name.starts_with("http://") || name.starts_with("https://")
}

/// Opens the archive a mount of `source` reads.
pub fn archive(source: &PackSource) -> Archive {
    match source {
        PackSource::File(path) => Archive::open(path),
        PackSource::Memory(bytes) => Archive::from_memory(Arc::clone(bytes)),
        PackSource::Ranges(reads) => Archive::open_ranges(Arc::clone(reads)),
    }
    .unwrap_or_else(|e| panic!("{source:?}: {e}"))
}

/// A file on a server that answers requests for ranges and names its versions with an `ETag`.
pub struct Remote(Arc<Shared>);

struct Shared {
    url: String,
    tag: String,
    bytes: u64,
    agent: ureq::Agent,
    jobs: Mutex<VecDeque<Job>>,
    /// A job came, or the file closed.
    changed: Condvar,
    closed: AtomicBool,
    kept: Kept,
    fetched: AtomicU64,
}

/// A piece of a read: `len` bytes at `at` of its buffer.
struct Job {
    at: usize,
    len: usize,
    read: Arc<Pieces>,
}

/// A read whose pieces come in any order.
struct Pieces {
    offset: u64,
    state: Mutex<Gathered>,
}

struct Gathered {
    buf: AlignedBuf,
    left: usize,
    /// The first piece's that failed.
    error: Option<io::Error>,
    /// Taken by the last piece.
    done: Option<ReadDone>,
}

impl Remote {
    pub fn open(url: &str) -> io::Result<Self> {
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .max_idle_connections(CONNECTIONS)
            .max_idle_connections_per_host(CONNECTIONS)
            .build()
            .into();
        let head =
            (agent.get(url).header("Range", "bytes=0-0").call()).map_err(io::Error::other)?;
        let field = |name: &str| head.headers().get(name)?.to_str().ok();
        let bytes = field("content-range")
            .and_then(|r| r.rsplit_once('/')?.1.parse().ok())
            .ok_or_else(|| io::Error::other("the server serves no ranges"))?;
        let tag = field("etag")
            .ok_or_else(|| io::Error::other("the server names no version"))?
            .to_owned();
        let shared = Arc::new(Shared {
            kept: Kept::open(&format!("{url} {tag}"), bytes)?,
            url: url.to_owned(),
            tag,
            bytes,
            agent,
            jobs: Mutex::default(),
            changed: Condvar::new(),
            closed: AtomicBool::new(false),
            fetched: AtomicU64::new(0),
        });
        for _ in 0..CONNECTIONS {
            let shared = Arc::clone(&shared);
            std::thread::Builder::new()
                .name("remote pack".into())
                .spawn(move || shared.run())?;
        }
        Ok(Self(shared))
    }
}

impl Drop for Remote {
    fn drop(&mut self) {
        self.0.closed.store(true, Ordering::Relaxed);
        self.0.changed.notify_all();
    }
}

impl RangeReads for Remote {
    fn bytes(&self) -> u64 {
        self.0.bytes
    }

    fn read(&self, offset: u64, len: usize, mut buf: AlignedBuf, done: ReadDone) {
        let len = (len as u64).min(self.0.bytes.saturating_sub(offset)) as usize;
        let kept = match self.0.kept.read(offset, len, &mut buf) {
            Ok(kept) => kept,
            Err(e) => return done(Err(e)),
        };
        if kept {
            return done(Ok(buf));
        }
        let zeros = |to: &mut [u8]| {
            to.fill(0);
            Ok(to.len())
        };
        buf.fill_from(len, zeros).expect("zeros");
        let read = Arc::new(Pieces {
            offset,
            state: Mutex::new(Gathered {
                buf,
                left: len.div_ceil(PIECE),
                error: None,
                done: Some(done),
            }),
        });
        let mut jobs = self.0.jobs.lock().expect("the jobs");
        jobs.extend((0..len).step_by(PIECE).map(|at| Job {
            at,
            len: PIECE.min(len - at),
            read: Arc::clone(&read),
        }));
        self.0.changed.notify_all();
    }
}

impl Shared {
    fn run(&self) {
        let mut told = 0;
        loop {
            let jobs = self.jobs.lock().expect("the jobs");
            let idle =
                |jobs: &mut VecDeque<Job>| jobs.is_empty() && !self.closed.load(Ordering::Relaxed);
            let (mut jobs, waited) =
                (self.changed.wait_timeout_while(jobs, IDLE, idle)).expect("the jobs");
            let job = jobs.pop_front();
            drop(jobs);
            if let Some(job) = job {
                let bytes = self.fetch(job.read.offset + job.at as u64, job.len);
                job.read.gather(job.at, bytes);
            } else {
                let fetched = self.fetched.load(Ordering::Relaxed);
                if self.kept.record() && fetched != told {
                    let [fetched, all] = [fetched, self.bytes].map(|b| b as f64 / 1e6);
                    log::info!("fetched {fetched:.1} of {all:.0} MB of {}", self.url);
                }
                told = fetched;
                if !waited.timed_out() {
                    return;
                }
            }
        }
    }

    fn fetch(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut tries = 1;
        let bytes = loop {
            match self.request(offset, len) {
                Ok(bytes) => break bytes,
                Err(e) if tries == TRIES => return Err(e),
                Err(e) => log::warn!("{}: {e}; trying again", self.url),
            }
            std::thread::sleep(Duration::from_millis(100 << tries));
            tries += 1;
        };
        self.fetched.fetch_add(len as u64, Ordering::Relaxed);
        self.kept.write(offset, &bytes)?;
        Ok(bytes)
    }

    fn request(&self, offset: u64, len: usize) -> io::Result<Vec<u8>> {
        let mut response = (self.agent.get(&self.url))
            .header(
                "Range",
                format!("bytes={offset}-{}", offset + len as u64 - 1),
            )
            .header("If-Match", &self.tag)
            .call()
            .map_err(io::Error::other)?;
        if response.status() != 206 {
            return Err(io::Error::other(format!(
                "{} to a range",
                response.status()
            )));
        }
        let mut bytes = Vec::with_capacity(len);
        response.body_mut().as_reader().read_to_end(&mut bytes)?;
        if bytes.len() != len {
            return Err(io::ErrorKind::UnexpectedEof.into());
        }
        Ok(bytes)
    }
}

impl Pieces {
    /// Takes the piece at `at`, and hands the read over with the last.
    fn gather(&self, at: usize, piece: io::Result<Vec<u8>>) {
        let mut state = self.state.lock().expect("the pieces");
        match piece {
            Ok(bytes) => state.buf.as_mut_slice()[at..at + bytes.len()].copy_from_slice(&bytes),
            Err(e) => {
                state.error.get_or_insert(e);
            }
        }
        state.left -= 1;
        if state.left > 0 {
            return;
        }
        let done = state.done.take().expect("one last piece");
        let read = match state.error.take() {
            Some(e) => Err(e),
            None => Ok(std::mem::replace(&mut state.buf, AlignedBuf::new(0))),
        };
        drop(state);
        done(read);
    }
}

/// The ranges fetched so far, in a file as long as the server's, and a record of which they are: a
/// byte for each sector.
struct Kept {
    data: Mutex<File>,
    marks: Mutex<Marks>,
}

struct Marks {
    file: File,
    kept: Vec<u8>,
    /// Sectors written since the file last held the record.
    written: Vec<u64>,
}

impl Kept {
    /// What earlier runs kept of the file of `bytes` that `version` names.
    fn open(version: &str, bytes: u64) -> io::Result<Self> {
        let dir = std::env::temp_dir().join("orr-packs");
        std::fs::create_dir_all(&dir)?;
        let open = |extension: &str| {
            let name = format!("{}.{extension}", AssetId::from_name(version));
            (File::options().read(true).write(true).create(true))
                .truncate(false)
                .open(dir.join(name))
        };
        let data = open("orr")?;
        data.set_len(bytes)?;
        let mut file = open("kept")?;
        file.set_len(bytes.div_ceil(SECTOR))?;
        let mut kept = Vec::new();
        file.read_to_end(&mut kept)?;
        Ok(Self {
            data: Mutex::new(data),
            marks: Mutex::new(Marks {
                file,
                kept,
                written: Vec::new(),
            }),
        })
    }

    /// Fills `buf` with a range if all of it is kept, as an empty one is.
    fn read(&self, offset: u64, len: usize, buf: &mut AlignedBuf) -> io::Result<bool> {
        let sectors = offset / SECTOR..(offset + len as u64).div_ceil(SECTOR);
        let all = {
            let marks = self.marks.lock().expect("the record");
            marks.kept[sectors.start as usize..sectors.end as usize]
                .iter()
                .all(|&k| k != 0)
        };
        if all {
            let mut data = self.data.lock().expect("the kept ranges");
            data.seek(SeekFrom::Start(offset))?;
            buf.fill_from(len, |to| data.read(to))?;
        }
        Ok(all)
    }

    /// Keeps `bytes`, which lie at `offset`.
    fn write(&self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let mut data = self.data.lock().expect("the kept ranges");
        data.seek(SeekFrom::Start(offset))?;
        data.write_all(bytes)?;
        let end = offset + bytes.len() as u64;
        let whole = if end == data.metadata()?.len() {
            end.div_ceil(SECTOR)
        } else {
            end / SECTOR
        };
        drop(data);
        let mut marks = self.marks.lock().expect("the record");
        for sector in offset.div_ceil(SECTOR)..whole {
            if std::mem::replace(&mut marks.kept[sector as usize], 1) == 0 {
                marks.written.push(sector);
            }
        }
        Ok(())
    }

    /// Records the sectors written so far once the disk holds them, so that a power cut leaves no
    /// sector recorded without its bytes. Returns whether there were any.
    fn record(&self) -> bool {
        let written = std::mem::take(&mut self.marks.lock().expect("the record").written);
        if written.is_empty() {
            return false;
        }
        let record = || {
            (self.data.lock().expect("the kept ranges")).sync_data()?;
            let mut marks = self.marks.lock().expect("the record");
            for sector in &written {
                marks.file.seek(SeekFrom::Start(*sector))?;
                marks.file.write_all(&[1])?;
            }
            io::Result::Ok(())
        };
        if let Err(e) = record() {
            log::warn!("what was fetched is not kept: {e}");
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    use super::*;

    /// Serves ranges of `bytes`, and returns its address and how many it served.
    fn serve(bytes: Arc<Vec<u8>>) -> (String, Arc<AtomicU64>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
        // The port tells runs of this test apart, whose files stay in the temp directory.
        let tag = format!("\"{}-{}\"", std::process::id(), bytes.len());
        let url = format!("http://{}/pack", listener.local_addr().expect("a port"));
        let served = Arc::new(AtomicU64::new(0));
        let count = Arc::clone(&served);
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let (bytes, tag, count) = (Arc::clone(&bytes), tag.clone(), Arc::clone(&count));
                std::thread::spawn(move || {
                    let mut stream = stream.expect("a connection");
                    let mut lines = BufReader::new(stream.try_clone().expect("a reader")).lines();
                    while let Some(Ok(line)) = lines.next() {
                        let Some(range) = line
                            .to_lowercase()
                            .strip_prefix("range: bytes=")
                            .map(str::to_owned)
                        else {
                            continue;
                        };
                        lines.by_ref().map_while(Result::ok).find(String::is_empty);
                        let (from, to) = range.split_once('-').expect("a range");
                        let [from, to] = [from, to].map(|v| v.parse::<usize>().expect("a place"));
                        let part = &bytes[from..=to];
                        count.fetch_add(part.len() as u64, Ordering::Relaxed);
                        write!(
                            stream,
                            "HTTP/1.1 206 Partial Content\r\nETag: {tag}\r\nContent-Length: {}\r\n\
                             Content-Range: bytes {from}-{to}/{}\r\n\r\n",
                            part.len(),
                            bytes.len()
                        )
                        .and_then(|()| stream.write_all(part))
                        .expect("an answer");
                    }
                });
            }
        });
        (url, served)
    }

    #[test]
    fn ranges_are_the_files_and_fetched_once() {
        let bytes: Arc<Vec<u8>> = Arc::new((0..50_001_u32).map(|i| ((i * i) >> 7) as u8).collect());
        let (url, served) = serve(Arc::clone(&bytes));
        let read = |remote: &Remote, offset: usize, len: usize| {
            let mut out = vec![0; len];
            let (send, wait) = std::sync::mpsc::channel();
            let done = Box::new(move |r| send.send(r).expect("the test waits"));
            remote.read(offset as u64, len, AlignedBuf::new(len), done);
            let buf = wait.recv().expect("an answer").expect("a read");
            out.truncate(buf.len());
            out.copy_from_slice(buf.as_slice());
            out
        };
        let remote = Remote::open(&url).expect("the file");
        assert_eq!(read(&remote, 8192, 12_288), bytes[8192..20_480]);
        // Past the end, whose sector is not whole.
        assert_eq!(read(&remote, 45_056, 8192), bytes[45_056..]);
        let once = served.load(Ordering::Relaxed);
        assert_eq!(read(&remote, 12_288, 4096), bytes[12_288..16_384]);
        assert_eq!(read(&remote, 49_152, 4096), bytes[49_152..]);
        assert_eq!(served.load(Ordering::Relaxed), once, "kept ranges");
        // Part of a sector is not kept as all of it.
        assert_eq!(read(&remote, 4096, 10), bytes[4096..4106]);
        assert_eq!(read(&remote, 4096, 4096), bytes[4096..8192]);
    }
}
