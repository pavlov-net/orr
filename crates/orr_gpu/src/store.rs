//! The files of a pipeline store: a directory with a file per pipeline, which holds what the
//! backend makes the pipeline from without compiling, then a BLAKE3 hash of it.
//!
//! A file's name is the hash of what the pipeline is created from and of the store's scope:
//! whatever else decides whether this device can use the file, such as the driver. So programs,
//! releases and drivers that differ in any of it keep files of their own beside each other's.
//!
//! A process writes a pipeline's file when it compiles the pipeline, so a killed process keeps
//! what it finished. A kill while writing leaves a bad hash, which reads as a miss. The file
//! stays locked from before the compile until it is written, and another process that wants the
//! pipeline waits for that instead of compiling too. The system drops the lock of a process that
//! dies. A wait pays only if the driver then takes the file, so the first awaited file it refuses
//! ends waiting for the rest of the device's life.

use std::fs::{File, TryLockError};
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use crate::Error;

/// How a device's pipeline store has served its pipelines so far. Without a store both are 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PipelineStoreReport {
    /// Pipelines that came without compiling: from the store, on Metal from this device's earlier
    /// ones, or on Vulkan from the driver's own cache, where a cached-only handle looks last.
    pub hits: u32,
    /// Pipelines compiled from source.
    pub misses: u32,
}

/// Changes with the layout of the files, which their names cover.
const FORMAT: u32 = 3;
const CHECKSUM: usize = 32;
/// How often a wait for another process's compile checks the lock. It polls so that any thread
/// can end the wait for all of them.
const WAIT_POLL: Duration = Duration::from_millis(50);

pub(crate) struct Files {
    dir: PathBuf,
    scope: blake3::Hash,
    /// Whether to wait for a pipeline another process is compiling.
    waits: AtomicBool,
}

impl Files {
    /// The store in `dir`, making the directory, for files that `scope` tells apart from others.
    pub(crate) fn open(dir: &Path, scope: &[u8]) -> Self {
        if let Err(e) = std::fs::create_dir_all(dir) {
            log::warn!("pipeline store {}: {e}", dir.display());
        }
        Self {
            dir: dir.to_path_buf(),
            scope: blake3::hash(scope),
            waits: AtomicBool::new(true),
        }
    }

    #[cfg(target_vendor = "apple")]
    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    /// The name of the file of the pipeline `key` tells apart from others.
    pub(crate) fn name(&self, key: &blake3::Hash) -> blake3::Hash {
        let mut name = blake3::Hasher::new();
        name.update(&FORMAT.to_le_bytes());
        name.update(self.scope.as_bytes());
        name.update(key.as_bytes());
        name.finalize()
    }

    fn path(&self, name: &blake3::Hash) -> PathBuf {
        self.dir.join(name.to_hex().as_str()).with_extension("bin")
    }

    /// What `load` makes of the payload of the file `name`; `None` when there is no such file, it
    /// is damaged or `load` refuses it.
    pub(crate) fn load<T>(
        &self,
        name: &blake3::Hash,
        load: impl Fn(&[u8]) -> Result<T, String>,
    ) -> Option<T> {
        let path = self.path(name);
        // Without the lock: processes that load the same pipelines don't hold each other up.
        // While another writes the file, Windows refuses the read and the hash fails elsewhere.
        let made = read(&mut File::open(&path).ok()?, &path, load)?.ok()?;
        if let Err(e) = orr_shaders::lru::mark_used(&path) {
            log::warn!("pipeline store {}: {e}", path.display());
        }
        Some(made)
    }

    /// What `compile` makes, writing the payload it returns to the file `name`, or what `load`
    /// makes of the file when another process wrote it meanwhile. Returns whether it was loaded.
    pub(crate) fn compile<T>(
        &self,
        name: &blake3::Hash,
        load: impl Fn(&[u8]) -> Result<T, String>,
        compile: impl FnOnce() -> Result<(T, Option<Vec<u8>>), Error>,
    ) -> Result<(T, bool), Error> {
        let path = self.path(name);
        let opened = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .and_then(|file| self.wait_for(&file).map(|lock| (file, lock)));
        let (mut file, lock) = match opened {
            Ok(opened) => opened,
            Err(e) => {
                log::warn!("pipeline store {}: {e}", path.display());
                return compile().map(|(made, _)| (made, false));
            }
        };
        if lock != Lock::Refused {
            match read(&mut file, &path, load) {
                Some(Ok(made)) => return Ok((made, true)),
                Some(Err(()))
                    if lock == Lock::Waited && self.waits.swap(false, Ordering::Relaxed) =>
                {
                    log::info!("pipeline store: an awaited pipeline was refused, so waiting ends");
                }
                _ => {}
            }
        }
        // The pipeline exists whether or not the store takes it.
        let (made, payload) = compile()?;
        // Without the lock another process is still writing the file, which then stays its own.
        if let Some(payload) = payload
            && (lock != Lock::Refused || file.try_lock().is_ok())
        {
            let written = file
                .rewind()
                .and_then(|()| file.set_len(0))
                .and_then(|()| file.write_all(&seal(payload)));
            if let Err(e) = written {
                log::warn!("pipeline store {}: {e}", path.display());
            }
        }
        Ok((made, false))
    }

    /// Takes `file`'s lock, waiting for a process that holds it unless waiting has ended.
    fn wait_for(&self, file: &File) -> std::io::Result<Lock> {
        let mut lock = Lock::Free;
        loop {
            match file.try_lock() {
                Ok(()) => return Ok(lock),
                Err(TryLockError::Error(e)) => return Err(e),
                Err(TryLockError::WouldBlock) if !self.waits.load(Ordering::Relaxed) => {
                    return Ok(Lock::Refused);
                }
                Err(TryLockError::WouldBlock) => {
                    lock = Lock::Waited;
                    std::thread::sleep(WAIT_POLL);
                }
            }
        }
    }
}

/// How [`Files::wait_for`] came by a file's lock.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Lock {
    Free,
    Waited,
    /// Another process holds it.
    Refused,
}

/// What `load` makes of the payload of `file`, at `path`, or that it refused it. `None` when the
/// file holds no whole payload.
fn read<T>(
    file: &mut File,
    path: &Path,
    load: impl Fn(&[u8]) -> Result<T, String>,
) -> Option<Result<T, ()>> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    Some(load(unseal(&bytes)?).map_err(|e| {
        log::warn!(
            "pipeline store {}: the driver refused it ({e})",
            path.display()
        );
    }))
}

/// A file's bytes: the payload, then its hash.
fn seal(mut payload: Vec<u8>) -> Vec<u8> {
    let sum = blake3::hash(&payload);
    payload.extend_from_slice(sum.as_bytes());
    payload
}

/// The payload of a file's bytes, unless they are damaged or cut short.
fn unseal(file: &[u8]) -> Option<&[u8]> {
    let (payload, sum) = file.split_at_checked(file.len().checked_sub(CHECKSUM)?)?;
    (blake3::hash(payload).as_bytes() == sum).then_some(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file the driver refuses after a wait ends waiting, so programs whose pipelines the driver
    /// won't share don't compile one after another.
    #[test]
    fn a_refused_wait_ends_waiting() {
        let dir = std::env::temp_dir().join(format!("orr-store-{}", std::process::id()));
        let files = Files::open(&dir, b"");
        let hold = |name: &blake3::Hash| {
            let file = File::create(files.path(name)).unwrap();
            file.lock().unwrap();
            file
        };
        let refuse = |_: &[u8]| Err::<(), _>("refused".to_owned());
        let compile = |name| files.compile(name, refuse, || Ok(((), None))).unwrap();
        let [first, second] = [b"first", b"other"].map(|n| blake3::hash(n));

        let mut held = hold(&first);
        std::thread::scope(|s| {
            let waiting = s.spawn(|| compile(&first));
            std::thread::sleep(4 * WAIT_POLL);
            assert!(!waiting.is_finished());
            held.write_all(&seal(b"payload".to_vec())).unwrap();
            drop(held);
            assert!(!waiting.join().unwrap().1);
        });
        let held = hold(&second);
        assert!(!compile(&second).1);
        drop(held);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
