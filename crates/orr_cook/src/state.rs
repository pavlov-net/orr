//! What a cook remembers between runs, in `<archive>.cookstate`: a stat memo (path, size,
//! modification time -> blake3) so unchanged inputs are not rehashed, and one record per
//! source naming the files it read and the keys of the entries it cooked.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::mem::DropGuard;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use orr_pack::Hash32;
use serde::{Deserialize, Serialize};

use crate::assembly::Assembly;
use crate::key::{from_hex, hex};
use crate::{Error, Result};

const STATE_VERSION: u32 = 3;

/// Files modified this recently are not memoised: a write within the clock's resolution
/// could keep size and time and change the bytes.
const SETTLE: Duration = Duration::from_secs(2);

#[derive(Copy, Clone, PartialEq, Eq)]
struct Stat {
    size: u64,
    mtime: u64,
}

impl Stat {
    fn of(meta: &fs::Metadata) -> Option<Self> {
        let mtime = meta
            .modified()
            .ok()?
            .duration_since(SystemTime::UNIX_EPOCH)
            .ok()?;
        Some(Self {
            size: meta.len(),
            mtime: u64::try_from(mtime.as_nanos()).ok()?,
        })
    }

    fn settled(self) -> bool {
        SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .is_ok_and(|now| u128::from(self.mtime) + SETTLE.as_nanos() < now.as_nanos())
    }
}

/// Content hashes of input files, memoised by size and modification time.
#[derive(Default)]
pub(crate) struct Memo {
    files: Mutex<HashMap<PathBuf, (Stat, Hash32)>>,
}

impl Memo {
    fn insert(&self, path: PathBuf, stat: Stat, hash: Hash32) {
        self.files
            .lock()
            .expect("memo lock")
            .insert(path, (stat, hash));
    }

    /// The file's content hash; reads and hashes it only when its size or time changed. A
    /// directory's is that of its entries' names, so an input can watch for a file appearing.
    pub(crate) fn hash(&self, path: &Path) -> Result<Hash32> {
        let meta = fs::metadata(path).map_err(|source| read_error(path, source))?;
        if meta.is_dir() {
            return hash_names(path);
        }
        let stat = Stat::of(&meta);
        if let Some(stat) = stat
            && let Some((s, h)) = self.files.lock().expect("memo lock").get(path)
            && *s == stat
        {
            return Ok(*h);
        }
        let hash = hash_file(path)?;
        if let Some(stat) = stat {
            self.insert(path.to_owned(), stat, hash);
        }
        Ok(hash)
    }

    /// Reads a file for an importer, memoising its hash; the stat comes first, so a write
    /// during the read leaves a stat that no longer matches.
    pub(crate) fn read(&self, path: &Path) -> Result<(Vec<u8>, Hash32)> {
        let stat = fs::metadata(path).ok().as_ref().and_then(Stat::of);
        let bytes = fs::read(path).map_err(|source| read_error(path, source))?;
        let hash = hash_bytes(&bytes);
        if let Some(stat) = stat {
            self.insert(path.to_owned(), stat, hash);
        }
        Ok((bytes, hash))
    }

    fn get(&self, path: &Path) -> Option<(Stat, Hash32)> {
        self.files.lock().expect("memo lock").get(path).copied()
    }

    /// Fails with [`Error::Changed`] when the file no longer has content hash `hash`: its
    /// memoized size and time are compared, and without them the file is hashed again.
    pub(crate) fn check(&self, path: &Path, hash: Hash32) -> Result<()> {
        if self.hash(path)? != hash {
            return Err(Error::Changed {
                path: path.to_owned(),
            });
        }
        Ok(())
    }
}

/// What [`Memo::hash`] gives `path`, with no memo to draw on.
pub(crate) fn hash_path(path: &Path) -> Result<Hash32> {
    if path.is_dir() {
        hash_names(path)
    } else {
        hash_file(path)
    }
}

/// Hashes the names of a directory's entries.
fn hash_names(path: &Path) -> Result<Hash32> {
    let entries = fs::read_dir(path).map_err(|source| read_error(path, source))?;
    let mut names = entries
        .map(|e| Ok(e?.file_name()))
        .collect::<std::io::Result<Vec<_>>>()
        .map_err(|source| read_error(path, source))?;
    names.sort_unstable();
    let mut h = blake3::Hasher::new();
    for name in &names {
        h.update(name.as_encoded_bytes());
        h.update(&[0]);
    }
    Ok(Hash32(*h.finalize().as_bytes()))
}

/// Hashes `bytes` into `h`, in parallel where that is faster.
pub(crate) fn update(h: &mut blake3::Hasher, bytes: &[u8]) {
    // Below 128 KiB blake3 advises against hashing in parallel.
    if bytes.len() < 128 << 10 {
        h.update(bytes);
    } else {
        h.update_rayon(bytes);
    }
}

/// [`Hash32::of`] a file's bytes, in parallel.
fn hash_bytes(bytes: &[u8]) -> Hash32 {
    let mut h = blake3::Hasher::new();
    update(&mut h, bytes);
    Hash32(*h.finalize().as_bytes())
}

/// Hashes a file without holding it whole.
pub(crate) fn hash_file(path: &Path) -> Result<Hash32> {
    const CHUNK: u64 = 8 << 20;
    let mut h = blake3::Hasher::new();
    let mut read = || {
        let mut file = fs::File::open(path)?;
        let mut chunk = Vec::new();
        while file.by_ref().take(CHUNK).read_to_end(&mut chunk)? > 0 {
            update(&mut h, &chunk);
            chunk.clear();
        }
        Ok(())
    };
    read().map_err(|source| read_error(path, source))?;
    Ok(Hash32(*h.finalize().as_bytes()))
}

/// Reads a file whose hash a plan recorded; fails if it changed since.
pub(crate) fn read_checked(path: &Path, hash: Hash32) -> Result<Vec<u8>> {
    let bytes = fs::read(path).map_err(|source| read_error(path, source))?;
    if hash_bytes(&bytes) != hash {
        return Err(Error::Changed {
            path: path.to_owned(),
        });
    }
    Ok(bytes)
}

fn read_error(path: &Path, source: std::io::Error) -> Error {
    Error::Read {
        path: path.to_owned(),
        source,
    }
}

/// The files a source read and the keys of the entries it cooked.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct Record {
    #[serde(with = "hex_hash")]
    pub(crate) identity: Hash32,
    pub(crate) files: Vec<Input>,
    pub(crate) units: Vec<RecordUnit>,
    /// The source's models with assemblies, which its linked units do not hold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) assemblies: Vec<Assembly>,
    /// What the report says of the source, which its linked units do not hold.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub(crate) warnings: Vec<String>,
    /// The keys of the source geometry its foliage models' copies place
    /// ([`source_keys`](crate::mesh::copies::source_keys)), which another source's copies match
    /// where they may share it.
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "hex_hashes")]
    pub(crate) shapes: Vec<Hash32>,
    /// Whether a model of another source shared one, so that its units hang on that source too.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub(crate) shared: bool,
}

/// A unit a source cooked: its key, its planned working set, which places it in the payload, and
/// for a texture its content key ([`crate::texture::content_key`]), which the meshes reading it
/// fingerprint it by.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub(crate) struct RecordUnit {
    #[serde(with = "hex_hash")]
    pub(crate) key: Hash32,
    pub(crate) planned: u64,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        with = "opt_hex_hash"
    )]
    pub(crate) content: Option<Hash32>,
}

/// A file an importer read and the hash of the bytes it read.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Input {
    pub(crate) path: PathBuf,
    #[serde(with = "hex_hash")]
    pub(crate) hash: Hash32,
}

impl Input {
    /// The hash of a file an importer looked for and could not read: the import stands only
    /// while that stays so.
    pub(crate) const ABSENT: Hash32 = Hash32([0; 32]);
}

#[derive(Default, Serialize, Deserialize)]
struct StateFile {
    version: u32,
    files: Vec<FileStat>,
    sources: Vec<Record>,
}

#[derive(Serialize, Deserialize)]
struct FileStat {
    path: PathBuf,
    size: u64,
    mtime: u64,
    #[serde(with = "hex_hash")]
    hash: Hash32,
}

fn state_path(archive: &Path) -> PathBuf {
    let mut s = archive.as_os_str().to_owned();
    s.push(".cookstate");
    s.into()
}

/// Loads a cookstate into the memo and returns its records. A missing or unreadable state
/// is empty: the cook then rehashes and recooks, which is always correct.
pub(crate) fn load(archive: &Path, memo: &Memo) -> Vec<Record> {
    let Ok(text) = fs::read(state_path(archive)) else {
        return Vec::new();
    };
    let Ok(state) = serde_json::from_slice::<StateFile>(&text) else {
        return Vec::new();
    };
    if state.version != STATE_VERSION {
        return Vec::new();
    }
    let mut files = memo.files.lock().expect("memo lock");
    for f in state.files {
        let stat = Stat {
            size: f.size,
            mtime: f.mtime,
        };
        files.entry(f.path).or_insert((stat, f.hash));
    }
    drop(files);
    state.sources
}

/// Writes the cookstate of an archive: the memo entries of `files` and the records.
pub(crate) fn save(
    archive: &Path,
    memo: &Memo,
    files: &[PathBuf],
    sources: Vec<Record>,
) -> Result<()> {
    let mut stats: Vec<FileStat> = files
        .iter()
        .filter_map(|p| {
            let (stat, hash) = memo.get(p)?;
            stat.settled().then(|| FileStat {
                path: p.clone(),
                size: stat.size,
                mtime: stat.mtime,
                hash,
            })
        })
        .collect();
    stats.sort_by(|a, b| a.path.cmp(&b.path));
    stats.dedup_by(|a, b| a.path == b.path);
    let state = StateFile {
        version: STATE_VERSION,
        files: stats,
        sources,
    };
    let bytes = serde_json::to_vec(&state).expect("cookstate serializes");
    let path = state_path(archive);
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(".tmp");
    // A failed write or rename leaves no partial file behind; the error being returned is the
    // one that matters, so a failed removal is not reported.
    let tmp = DropGuard::new(PathBuf::from(tmp), |t| {
        let _ = fs::remove_file(t);
    });
    fs::write(&*tmp, bytes).map_err(|source| Error::Write {
        path: tmp.to_path_buf(),
        source,
    })?;
    fs::rename(&*tmp, &path).map_err(|source| Error::Write { path, source })?;
    DropGuard::dismiss(tmp);
    Ok(())
}

fn parse_hex<E: serde::de::Error>(s: &str) -> Result<Hash32, E> {
    from_hex(s).ok_or_else(|| E::custom("not a 64-digit hex hash"))
}

mod hex_hashes {
    use super::*;

    pub(super) fn serialize<S: serde::Serializer>(h: &[Hash32], s: S) -> Result<S::Ok, S::Error> {
        s.collect_seq(h.iter().map(|h| hex(*h)))
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Vec<Hash32>, D::Error> {
        Vec::<String>::deserialize(d)?
            .iter()
            .map(|s| parse_hex(s))
            .collect()
    }
}

mod opt_hex_hash {
    use super::*;

    pub(super) fn serialize<S: serde::Serializer>(
        h: &Option<Hash32>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex(h.expect("skipped when none")))
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Hash32>, D::Error> {
        hex_hash::deserialize(d).map(Some)
    }
}

mod hex_hash {
    use super::*;

    pub(super) fn serialize<S: serde::Serializer>(h: &Hash32, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&hex(*h))
    }

    pub(super) fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Hash32, D::Error> {
        let s = String::deserialize(d)?;
        parse_hex(&s)
    }
}
