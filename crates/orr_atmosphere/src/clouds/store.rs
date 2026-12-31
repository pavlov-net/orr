//! A directory of settled airflows, so that a program does not run the same air again. A file's name
//! is the hash of all that the air follows from and the step it has come to; it holds the flow's
//! state, then a BLAKE3 hash of that.

use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use orr_shaders::lru;

const CHECKSUM: u64 = blake3::OUT_LEN as u64;

/// Removes the files of the airflow store at `dir` ([`CloudState::set_air_store`]) that nothing has
/// used for longer than `max_age`, then those used longest ago until the rest hold at most
/// `max_bytes`. A missing `dir` is an empty store.
///
/// [`CloudState::set_air_store`]: crate::CloudState::set_air_store
pub fn trim_air_store(dir: &Path, max_age: Duration, max_bytes: u64) -> std::io::Result<()> {
    let entries = match std::fs::read_dir(dir) {
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
        entries => entries?,
    };
    // An entry whose metadata is gone was removed since the listing.
    let files = entries
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            entry_key(name.to_str()?)?;
            let meta = entry.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), entry.path()))
        })
        .collect();
    lru::trim(files, max_age, max_bytes);
    Ok(())
}

fn path(dir: &Path, key: &blake3::Hash, step: i64) -> PathBuf {
    dir.join(format!("{}.{step}.air", key.to_hex()))
}

/// Names written by [`save`]. Other files, including unfinished writes, belong to their writers.
fn entry_key(name: &str) -> Option<(blake3::Hash, i64)> {
    let (key, step) = name.strip_suffix(".air")?.split_once('.')?;
    Some((blake3::Hash::from_hex(key).ok()?, step.parse().ok()?))
}

/// The last step within `steps` that `dir` has the air of `key` at.
pub(crate) fn latest(dir: &Path, key: &blake3::Hash, steps: Range<i64>) -> Option<i64> {
    std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .filter_map(|entry| {
            let name = entry.file_name();
            let (stored, step) = entry_key(name.to_str()?)?;
            (stored == *key).then_some(step)
        })
        .filter(|step| steps.contains(step))
        .max()
}

/// Reads the air of `key` at `step` into `state`, and returns whether it is whole.
pub(crate) fn load(dir: &Path, key: &blake3::Hash, step: i64, state: &mut [u8]) -> bool {
    let path = path(dir, key, step);
    let mut read = || -> std::io::Result<bool> {
        let mut file = File::open(&path)?;
        if file.metadata()?.len() != state.len() as u64 + CHECKSUM {
            return Ok(false);
        }
        file.read_exact(state)?;
        let mut sum = [0; CHECKSUM as usize];
        file.read_exact(&mut sum)?;
        Ok(blake3::hash(state) == sum)
    };
    match read() {
        Ok(true) => {
            if let Err(e) = lru::mark_used(&path) {
                log::warn!("airflow store {}: {e}", path.display());
            }
            true
        }
        Ok(false) => {
            log::warn!("airflow store {}: damaged", path.display());
            false
        }
        Err(e) => {
            log::warn!("airflow store {}: {e}", path.display());
            false
        }
    }
}

/// Writes the air of `key` at `step`. The file takes its name once it is whole.
pub(crate) fn save(dir: &Path, key: &blake3::Hash, step: i64, state: &[u8]) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let path = path(dir, key, step);
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    let part = path.with_extension(format!("{}.{id}.part", std::process::id()));
    let write = || {
        let mut file = File::create(&part)?;
        file.write_all(state)?;
        file.write_all(blake3::hash(state).as_bytes())?;
        drop(file);
        std::fs::rename(&part, &path)
    };
    write().inspect_err(|_| {
        let _ = std::fs::remove_file(&part);
    })
}
