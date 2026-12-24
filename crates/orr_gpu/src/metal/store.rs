//! The files of a pipeline store: a directory with a file per pipeline, which holds what Metal
//! makes the pipeline from without compiling, then a BLAKE3 hash of it.
//!
//! A file's name is the hash of what the pipeline is created from and of the store's scope:
//! whatever else decides whether this device can use the file, such as the OS. So programs,
//! releases and systems that differ in any of it keep files of their own beside each other's.
//!
//! A process writes a pipeline's file when it compiles the pipeline, so a killed process keeps
//! what it finished. A kill while writing leaves a bad hash, which reads as a miss. The file
//! stays locked from before the compile until it is written, and another process that wants the
//! pipeline waits for that instead of compiling too. The system drops the lock of a process that
//! dies.

use std::fs::File;
use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use crate::Error;

/// Changes with the layout of the files, which their names cover.
const FORMAT: u32 = 3;
const CHECKSUM: usize = 32;

pub(super) struct Files {
    dir: PathBuf,
    scope: blake3::Hash,
}

impl Files {
    /// The store in `dir`, making the directory, for files that `scope` tells apart from others.
    pub(super) fn open(dir: &Path, scope: &[u8]) -> Self {
        if let Err(e) = std::fs::create_dir_all(dir) {
            log::warn!("pipeline store {}: {e}", dir.display());
        }
        Self {
            dir: dir.to_path_buf(),
            scope: blake3::hash(scope),
        }
    }

    pub(super) fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file of the pipeline `key` tells apart from others.
    fn path(&self, key: &blake3::Hash) -> PathBuf {
        let mut name = blake3::Hasher::new();
        name.update(&FORMAT.to_le_bytes());
        name.update(self.scope.as_bytes());
        name.update(key.as_bytes());
        let name = name.finalize();
        self.dir.join(name.to_hex().as_str()).with_extension("bin")
    }

    /// The pipeline of `key`, and whether it was loaded: what `load` makes of the payload of its
    /// file, else what `compile` makes, whose payload the file then holds. Refused with
    /// `cached_only` instead of compiling.
    pub(super) fn get<T>(
        &self,
        key: &blake3::Hash,
        cached_only: bool,
        load: impl Fn(&[u8]) -> Result<T, String>,
        compile: impl FnOnce() -> Result<(T, Option<Vec<u8>>), Error>,
    ) -> Result<(T, bool), Error> {
        let path = self.path(key);
        // Without the lock: processes that load the same pipelines don't hold each other up.
        // The hash of a file another process is writing fails.
        if let Some(made) = File::open(&path).ok().and_then(|f| read(f, &path, &load)) {
            if let Err(e) = orr_shaders::lru::mark_used(&path) {
                log::warn!("pipeline store {}: {e}", path.display());
            }
            return Ok((made, true));
        }
        if cached_only {
            return Err(Error::CompileRequired);
        }
        let opened = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(&path)
            .and_then(|file| file.lock().map(|()| file));
        let mut file = match opened {
            Ok(file) => file,
            Err(e) => {
                log::warn!("pipeline store {}: {e}", path.display());
                return compile().map(|(made, _)| (made, false));
            }
        };
        // Another process may have written it before this one had the lock.
        if let Some(made) = read(&file, &path, &load) {
            return Ok((made, true));
        }
        let (made, payload) = compile()?;
        // The pipeline exists whether or not the store takes it.
        if let Some(payload) = payload {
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
}

/// What `load` makes of the payload of `file`, at `path`. `None` when the file holds no whole
/// payload or `load` fails.
fn read<T>(
    mut file: impl Read,
    path: &Path,
    load: impl Fn(&[u8]) -> Result<T, String>,
) -> Option<T> {
    let mut bytes = Vec::new();
    file.read_to_end(&mut bytes).ok()?;
    load(unseal(&bytes)?)
        .inspect_err(|e| log::warn!("pipeline store {}: not loaded ({e})", path.display()))
        .ok()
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
