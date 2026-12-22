//! Content-addressed cache of cooked entries: the entries one cook job wrote, as an archive
//! at `<cache>/<cook key>`. Files are written by rename, so an interrupted cook leaves only
//! whole archives, and the next cook links them. What an import spends long on is there too, as
//! an entry no archive takes ([`Cache::keep`]).

use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::SystemTime;

use orr_pack::{Archive, ArchiveWriter, BlobIn, Class, Hash32, Target};

use crate::key::{from_hex, hex, schema};
use crate::{Error, Result};

pub(crate) struct Cache {
    dir: PathBuf,
    /// Nothing in it is found, only written.
    force: bool,
}

impl Cache {
    pub(crate) fn new(dir: &Path, force: bool) -> Result<Self> {
        fs::create_dir_all(dir).map_err(|source| Error::Write {
            path: dir.to_owned(),
            source,
        })?;
        Ok(Self {
            dir: dir.to_owned(),
            force,
        })
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.dir
    }

    pub(crate) fn path(&self, key: Hash32) -> PathBuf {
        self.dir.join(hex(key))
    }

    /// The cached archive of `key` if it opens and every entry carries the key. Marks it
    /// used now, for eviction by last use.
    pub(crate) fn find(&self, key: Hash32) -> Option<Archive> {
        if self.force {
            return None;
        }
        let path = self.path(key);
        let a = Archive::open(&path).ok()?;
        if a.entries().is_empty() || a.entries().iter().any(|e| e.cook_key != key) {
            return None;
        }
        if let Ok(f) = File::options().write(true).open(&path) {
            let _ = f.set_modified(SystemTime::now());
        }
        Some(a)
    }

    /// Keeps `bytes`, what an import made from all that `key` covers.
    pub(crate) fn keep(&self, key: Hash32, class: Class, bytes: &[u8]) -> Result<()> {
        static WRITTEN: AtomicU64 = AtomicU64::new(0);
        // Imports and cooks that run at once may keep the same.
        let n = WRITTEN.fetch_add(1, Ordering::Relaxed);
        let own = format!("{}.{}.{n}", hex(key), std::process::id());
        let own = self.dir.join(own);
        let mut w = ArchiveWriter::create(Target::File(own.clone()))?;
        let class = class as u16;
        w.add(&hex(key), class, schema(class), key, &[BlobIn::new(bytes)])?;
        w.finish()?;
        let path = self.path(key);
        fs::rename(own, &path).map_err(|source| Error::Write { path, source })
    }

    /// What [`Self::keep`] kept by `key`.
    pub(crate) fn kept(&self, key: Hash32) -> Option<Vec<u8>> {
        let a = self.find(key)?;
        let blob = a.blobs(a.entries().first()?).first()?;
        let mut bytes = vec![0; blob.raw_len as usize];
        a.read(blob, &mut bytes).ok()?;
        Some(bytes)
    }

    /// Removes the least recently used archives until the cache holds at most `cap` bytes.
    pub(crate) fn evict(&self, cap: u64) -> Result<()> {
        let rd = fs::read_dir(&self.dir).map_err(|source| Error::Read {
            path: self.dir.clone(),
            source,
        })?;
        let mut files: Vec<(SystemTime, u64, PathBuf)> = rd
            .filter_map(|e| {
                let e = e.ok()?;
                from_hex(e.file_name().to_str()?)?;
                let meta = e.metadata().ok()?;
                Some((meta.modified().ok()?, meta.len(), e.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        files.sort();
        for (_, len, path) in files {
            if total <= cap {
                break;
            }
            if fs::remove_file(&path).is_ok() {
                total -= len;
            }
        }
        Ok(())
    }
}
