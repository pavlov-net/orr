//! The container a variant of a module's code is kept in, in a kernel store: a header, the
//! sections' tags and lengths, the sections, and a blake3 hash of all of it before.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
#[cfg(feature = "build")]
use std::sync::atomic::{AtomicU32, Ordering};

use crate::kernel::{Code, KernelError, StageCalls};

const ENTRY_MAGIC: &[u8; 4] = b"ORRK";
const VERSION: u32 = 1;

const SPIRV: u32 = 1;
const DEBUG: u32 = 2;
const METALLIB: u32 = 3;
const METALLIB_FRAGMENT: u32 = 4;
const METALLIB_STAGES: u32 = 5;
/// `<entry>\0<function>\0` for each entry with a Metal function.
const METAL_NAMES: u32 = 6;
/// For each entry with stage calls `<entry>\0`, a byte of [`TRACES`], [`INVOKES`] and
/// [`ANY_CALLABLE`], the count of callable indices and the indices, each a little-endian `u32`.
const STAGE_CALLS: u32 = 7;

const TRACES: u8 = 1;
const INVOKES: u8 = 2;
const ANY_CALLABLE: u8 = 4;

const FLAG_OMM: u32 = 1;

/// A variant key: the module's key and the variant, hashed.
pub(crate) type Key = [u8; 32];

/// The [`Code::id`] of the code of variant key `key`.
pub(crate) fn id(key: &Key) -> u64 {
    u64::from_le_bytes(key[..8].try_into().expect("8 bytes"))
}

#[cfg(feature = "build")]
/// `code` as a container.
pub(crate) fn encode(code: &Code) -> Vec<u8> {
    let mut names = Vec::new();
    for (entry, function) in &code.metal_names {
        names.extend_from_slice(entry.as_bytes());
        names.push(0);
        names.extend_from_slice(function.as_bytes());
        names.push(0);
    }
    let mut calls = Vec::new();
    for (entry, stage) in &code.stage_calls {
        calls.extend_from_slice(entry.as_bytes());
        let flag = |bit: u8, on: bool| if on { bit } else { 0 };
        let flags = flag(TRACES, stage.traces)
            | flag(INVOKES, stage.invokes)
            | flag(ANY_CALLABLE, stage.callables.is_none());
        calls.extend_from_slice(&[0, flags]);
        let indices = stage.callables.as_deref().unwrap_or_default();
        calls.extend_from_slice(&(indices.len() as u32).to_le_bytes());
        calls.extend_from_slice(bytemuck::cast_slice(indices));
    }
    let sections: [(u32, &[u8]); 7] = [
        (SPIRV, bytemuck::cast_slice(&code.spirv)),
        (DEBUG, bytemuck::cast_slice(&code.debug)),
        (METALLIB, &code.metallib),
        (METALLIB_FRAGMENT, &code.metallib_fragment),
        (METALLIB_STAGES, &code.metallib_stages),
        (METAL_NAMES, &names),
        (STAGE_CALLS, &calls),
    ];
    let mut out = Vec::new();
    out.extend_from_slice(ENTRY_MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(if code.omm { FLAG_OMM } else { 0 }).to_le_bytes());
    out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
    for (tag, bytes) in &sections {
        out.extend_from_slice(&tag.to_le_bytes());
        out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    }
    for (_, bytes) in &sections {
        out.extend_from_slice(bytes);
    }
    let hash = blake3::hash(&out);
    out.extend_from_slice(hash.as_bytes());
    out
}

/// The code in the container `bytes`, of variant key `key`.
pub(crate) fn decode(bytes: &[u8], key: &Key) -> Result<Code, String> {
    let (body, hash) = bytes
        .split_last_chunk::<32>()
        .ok_or("shorter than its checksum")?;
    if blake3::hash(body).as_bytes() != hash {
        return Err("its checksum does not match".into());
    }
    let mut at = 0;
    let mut take = |n: usize| -> Result<&[u8], String> {
        let out = body.get(at..at + n).ok_or("truncated")?;
        at += n;
        Ok(out)
    };
    let u32_at = |b: &[u8]| u32::from_le_bytes(b.try_into().expect("4 bytes"));
    if take(4)? != ENTRY_MAGIC {
        return Err("not a kernel store entry".into());
    }
    let version = u32_at(take(4)?);
    if version != VERSION {
        return Err(format!("format {version}, not {VERSION}"));
    }
    let flags = u32_at(take(4)?);
    let count = u32_at(take(4)?) as usize;
    let mut lengths = Vec::with_capacity(count);
    for _ in 0..count {
        let tag = u32_at(take(4)?);
        let len = u64::from_le_bytes(take(8)?.try_into().expect("8 bytes"));
        lengths.push((
            tag,
            usize::try_from(len).map_err(|_| "a section too large")?,
        ));
    }
    let mut code = Code {
        spirv: Box::new([]),
        debug: Box::new([]),
        metallib: Box::new([]),
        metallib_fragment: Box::new([]),
        metallib_stages: Box::new([]),
        metal_names: BTreeMap::new(),
        stage_calls: BTreeMap::new(),
        omm: flags & FLAG_OMM != 0,
        id: id(key),
    };
    let words = |b: &[u8]| -> Result<Box<[u32]>, String> {
        if !b.len().is_multiple_of(4) {
            return Err("SPIR-V of a partial word".into());
        }
        Ok(b.as_chunks::<4>()
            .0
            .iter()
            .map(|&w| u32::from_le_bytes(w))
            .collect())
    };
    for (tag, len) in lengths {
        let bytes = take(len)?;
        match tag {
            SPIRV => code.spirv = words(bytes)?,
            DEBUG => code.debug = words(bytes)?,
            METALLIB => code.metallib = bytes.into(),
            METALLIB_FRAGMENT => code.metallib_fragment = bytes.into(),
            METALLIB_STAGES => code.metallib_stages = bytes.into(),
            METAL_NAMES => {
                let text = std::str::from_utf8(bytes).map_err(|_| "Metal names not UTF-8")?;
                let mut parts = text.split_terminator('\0');
                while let (Some(entry), Some(function)) = (parts.next(), parts.next()) {
                    code.metal_names
                        .insert(entry.to_owned(), function.to_owned());
                }
            }
            STAGE_CALLS => {
                let mut rest = bytes;
                while !rest.is_empty() {
                    let cut = "stage calls cut short";
                    let end = rest.iter().position(|&b| b == 0).ok_or(cut)?;
                    let entry =
                        std::str::from_utf8(&rest[..end]).map_err(|_| "an entry not UTF-8")?;
                    let (&[flags, a, b, c, d], after) =
                        rest[end + 1..].split_first_chunk().ok_or(cut)?;
                    let count = u32::from_le_bytes([a, b, c, d]) as usize;
                    let indices = after.get(..count * 4).ok_or(cut)?;
                    rest = &after[count * 4..];
                    let indices = indices.as_chunks::<4>().0.iter();
                    let stage = StageCalls {
                        callables: (flags & ANY_CALLABLE == 0)
                            .then(|| indices.map(|&w| u32::from_le_bytes(w)).collect()),
                        traces: flags & TRACES != 0,
                        invokes: flags & INVOKES != 0,
                    };
                    code.stage_calls.insert(entry.to_owned(), stage);
                }
            }
            other => return Err(format!("unknown section {other}")),
        }
    }
    if at != body.len() {
        return Err("bytes past its last section".into());
    }
    Ok(code)
}

/// The extensions of an entry of code, one of a build's interfaces, the lock an entry's writers
/// take, and an entry being written. A shard folder is named by an entry name's first two hex
/// digits.
const ENTRY: &str = "orrk";
const INTERFACE: &str = "orri";
const LOCK: &str = "lock";
const TMP: &str = "tmp";

/// Where the store keeps the variant `key`.
pub(crate) fn entry_path(dir: &Path, key: &Key) -> PathBuf {
    path_of(dir, key, ENTRY)
}

/// Where the store keeps the interface entry `key`.
#[cfg(feature = "build")]
pub(crate) fn interface_path(dir: &Path, key: &Key) -> PathBuf {
    path_of(dir, key, INTERFACE)
}

/// Whether the store's file at `path` is an interface entry.
#[cfg(feature = "build")]
pub(crate) fn is_interface(path: &Path) -> bool {
    path.extension().is_some_and(|e| e == INTERFACE)
}

fn path_of(dir: &Path, key: &Key, extension: &str) -> PathBuf {
    let name = blake3::Hash::from_bytes(*key).to_hex();
    dir.join(&name[..2])
        .join(name.as_str())
        .with_extension(extension)
}

/// The lock writers of the entry at `path` take.
#[cfg(any(test, feature = "build"))]
pub(crate) fn lock_path(path: &Path) -> PathBuf {
    path.with_extension(LOCK)
}

/// Every file of the store in `dir`, each its modification time, length and path: entries,
/// their locks and leftover temporary files, in the shard folders. Nothing else in `dir` is the
/// store's. A missing `dir` is an empty store; a file whose metadata is gone was removed since
/// the listing.
pub(crate) fn files(dir: &Path) -> std::io::Result<Vec<(std::time::SystemTime, u64, PathBuf)>> {
    let shards = match fs::read_dir(dir) {
        Ok(shards) => shards,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    let mut files = Vec::new();
    for shard in shards.flatten() {
        let name = shard.file_name();
        let is_shard = name
            .to_str()
            .is_some_and(|n| n.len() == 2 && n.bytes().all(|b| b.is_ascii_hexdigit()));
        let Some(entries) = is_shard.then(|| fs::read_dir(shard.path()).ok()).flatten() else {
            continue;
        };
        files.extend(entries.flatten().filter_map(|entry| {
            let path = entry.path();
            let ext = path.extension()?;
            if ![ENTRY, INTERFACE, LOCK, TMP].iter().any(|e| ext == *e) {
                return None;
            }
            let meta = entry.metadata().ok().filter(fs::Metadata::is_file)?;
            Some((meta.modified().ok()?, meta.len(), path))
        }));
    }
    Ok(files)
}

/// What a store holds for a variant key.
pub(crate) enum Entry {
    None,
    Code(Code),
    /// An entry that does not decode, and why.
    Damaged(String),
}

/// The entry of variant key `key` at `path`.
pub(crate) fn read_entry(path: &Path, key: &Key) -> Result<Entry, KernelError> {
    match fs::read(path) {
        Ok(bytes) => Ok(decode(&bytes, key).map_or_else(Entry::Damaged, Entry::Code)),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Entry::None),
        Err(e) => Err(KernelError::Io {
            path: path.to_path_buf(),
            message: e.to_string(),
        }),
    }
}

/// The two parts of the interface entry at `path`, if it is there and whole.
#[cfg(feature = "build")]
pub(crate) fn read_interface(path: &Path) -> Option<(Vec<u8>, Vec<u8>)> {
    let bytes = fs::read(path).ok()?;
    let (body, hash) = bytes.split_last_chunk::<32>()?;
    if blake3::hash(body).as_bytes() != hash {
        return None;
    }
    let (len, body) = body.split_first_chunk::<8>()?;
    let (about, rest) = body.split_at_checked(usize::try_from(u64::from_le_bytes(*len)).ok()?)?;
    Some((about.to_vec(), rest.to_vec()))
}

/// Writes the interface entry at `path`: the length of `about`, `about`, `rest`, and a blake3
/// hash of all of it before.
#[cfg(feature = "build")]
pub(crate) fn write_interface(path: &Path, about: &[u8], rest: &[u8]) -> std::io::Result<()> {
    let mut out = Vec::with_capacity(40 + about.len() + rest.len());
    out.extend_from_slice(&(about.len() as u64).to_le_bytes());
    out.extend_from_slice(about);
    out.extend_from_slice(rest);
    let hash = blake3::hash(&out);
    out.extend_from_slice(hash.as_bytes());
    write_entry(path, &out)
}

/// Writes `bytes` to `path` whole: to a file beside it, then renamed over it. Creates the
/// directory.
#[cfg(feature = "build")]
pub(crate) fn write_entry(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().expect("an entry is in a directory");
    fs::create_dir_all(dir)?;
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let tmp = dir.join(format!(
        ".{}.{}.{}.{TMP}",
        path.file_name().expect("a file").to_string_lossy(),
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    let written = fs::write(&tmp, bytes).and_then(|()| fs::rename(&tmp, path));
    if written.is_err() {
        // The write's error is the one to report.
        let _ = fs::remove_file(&tmp);
    }
    written
}

#[cfg(all(test, feature = "build"))]
mod tests {
    use super::*;

    /// Code written to the store comes back whole, and a damaged entry is refused.
    #[test]
    fn entries_round_trip_and_refuse_damage() {
        let code = Code {
            spirv: vec![0x0723_0203, 1, 7].into(),
            debug: vec![1; 3].into(),
            metallib: vec![1, 2, 3].into(),
            metallib_fragment: Box::new([]),
            metallib_stages: vec![9; 5].into(),
            metal_names: BTreeMap::from([("main".into(), "fixture_main".into())]),
            stage_calls: BTreeMap::from([
                (
                    "hit".into(),
                    StageCalls {
                        callables: Some(vec![5, 13]),
                        traces: false,
                        invokes: false,
                    },
                ),
                (
                    "raygen".into(),
                    StageCalls {
                        callables: None,
                        traces: true,
                        invokes: true,
                    },
                ),
            ]),
            omm: true,
            id: 0,
        };
        let dir = std::env::temp_dir().join(format!("orr-store-{}", std::process::id()));
        let path = entry_path(&dir, &[3; 32]);
        let mut bytes = encode(&code);
        write_entry(&path, &bytes).unwrap();
        let Entry::Code(got) = read_entry(&path, &[3; 32]).unwrap() else {
            panic!("no entry");
        };
        assert_eq!(
            (
                &got.spirv,
                &got.debug,
                &got.metallib,
                &got.metallib_fragment,
                &got.metallib_stages
            ),
            (
                &code.spirv,
                &code.debug,
                &code.metallib,
                &code.metallib_fragment,
                &code.metallib_stages
            )
        );
        assert_eq!(
            (got.metal_names, got.stage_calls, got.omm, got.id),
            (code.metal_names, code.stage_calls, code.omm, id(&[3; 32]))
        );

        bytes[30] ^= 1;
        write_entry(&path, &bytes).unwrap();
        assert!(
            matches!(read_entry(&path, &[3; 32]).unwrap(), Entry::Damaged(m) if m == "its checksum does not match")
        );
        fs::remove_dir_all(&dir).unwrap();
    }
}
