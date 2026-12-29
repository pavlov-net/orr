//! Downloading a scene published online, once, into a directory later runs find it in.

use std::fs::{File, TryLockError};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use orr::pack::AssetId;

/// Downloads that run at once.
const CONNECTIONS: usize = 8;

/// A directory of this run's own, removed when it drops, however the run ends.
pub struct TempDir(pub PathBuf);

impl TempDir {
    pub fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        if let Err(e) = std::fs::remove_dir_all(&self.0) {
            log::warn!("could not remove {}: {e}", self.0.display());
        }
    }
}

/// Downloads `{base}{name}` for each of `names`, a few at a time, and returns the directory that
/// holds them by name: `example`'s for `base`, under the OS temp directory, which the system may
/// clear. A file it already holds isn't downloaded again, even where `base` has come to serve
/// another: name a fixed version in `base` where the site has them. A file takes its name there only
/// once it is whole, and one run at a time downloads while others wait.
pub fn download_all<S: AsRef<str>>(example: &str, base: &str, names: &[S]) -> PathBuf {
    let files: Vec<_> = names.iter().map(|n| (n.as_ref(), n.as_ref())).collect();
    download_as(example, base, &files)
}

/// [`download_all`] for files that take other names here: each of `files` is what follows `base` in
/// its address, and its name in the directory.
pub fn download_as<S: AsRef<str>>(example: &str, base: &str, files: &[(S, S)]) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("orr-{example}-{}", AssetId::from_name(base)));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    // The system releases the lock of a run that dies.
    let lock = dir.join("lock");
    let _lock = lock_file(&lock).unwrap_or_else(|e| panic!("{}: {e}", lock.display()));
    let missing: Vec<(&str, PathBuf)> = files
        .iter()
        .map(|(from, name)| (from.as_ref(), dir.join(name.as_ref())))
        .filter(|(_, path)| !path.exists())
        .collect();
    if missing.is_empty() {
        log::info!("reading {} files kept in {}", files.len(), dir.display());
        return dir;
    }
    let started = Instant::now();
    let agent = ureq::Agent::new_with_defaults();
    let next = AtomicUsize::new(0);
    let bytes: u64 = std::thread::scope(|s| {
        let workers: Vec<_> = (0..CONNECTIONS.min(missing.len()))
            .map(|_| {
                s.spawn(|| {
                    let mut bytes = 0;
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some((from, path)) = missing.get(i) else {
                            return bytes;
                        };
                        bytes += download(&agent, &format!("{base}{from}"), path);
                    }
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().expect("download"))
            .sum()
    });
    log::info!(
        "downloaded {} files from {base} to {}, {:.1} MB in {:.1} s",
        missing.len(),
        dir.display(),
        bytes as f64 / 1e6,
        started.elapsed().as_secs_f64()
    );
    dir
}

/// The file at `path`, locked by this run once no other holds it.
fn lock_file(path: &Path) -> std::io::Result<File> {
    let file = File::create(path)?;
    match file.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            log::info!("waiting for another run's download");
            file.lock()?;
        }
        Err(TryLockError::Error(e)) => return Err(e),
    }
    Ok(file)
}

/// Downloads `url` to `path`, through a file beside it that takes its name once it is whole, and
/// returns its size in bytes.
fn download(agent: &ureq::Agent, url: &str, path: &Path) -> u64 {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    }
    let mut response = agent
        .get(url)
        .call()
        .unwrap_or_else(|e| panic!("{url}: {e}"));
    let part = path.with_added_extension("part");
    let mut file = File::create(&part).unwrap_or_else(|e| panic!("{}: {e}", part.display()));
    let bytes = std::io::copy(&mut response.body_mut().as_reader(), &mut file)
        .unwrap_or_else(|e| panic!("{url}: {e}"));
    // A power cut must not leave the name on a file whose bytes never reached the disk.
    file.sync_all()
        .and_then(|()| std::fs::rename(&part, path))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    bytes
}
