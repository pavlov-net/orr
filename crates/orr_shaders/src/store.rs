//! The container a variant of a module's code is kept in, in the store and in packs: a header,
//! the sections' tags and lengths, the sections, and a blake3 hash of all of it before.

use std::path::{Path, PathBuf};
use std::{env, fs};

use crate::kernel::{Code, KernelError};

const ENTRY_MAGIC: &[u8; 4] = b"ORRK";
const PACK_MAGIC: &[u8; 4] = b"ORRP";
const VERSION: u32 = 1;

const SPIRV: u32 = 1;
const DEBUG: u32 = 2;
const METALLIB: u32 = 3;
const METALLIB_FRAGMENT: u32 = 4;
const METALLIB_STAGES: u32 = 5;
/// `<entry>\0<function>\0` for each entry with a Metal function.
const METAL_NAMES: u32 = 6;

const FLAG_OMM: u32 = 1;

/// A variant key: the module's key and the variant, hashed.
pub(crate) type Key = [u8; 32];

/// The [`Code::id`] of the code of variant key `key`.
pub(crate) fn id(key: &Key) -> u64 {
    u64::from_le_bytes(key[..8].try_into().expect("8 bytes"))
}

pub(crate) fn hex(key: &Key) -> String {
    key.iter().map(|b| format!("{b:02x}")).collect()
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
    let sections: [(u32, &[u8]); 6] = [
        (SPIRV, bytemuck::cast_slice(&code.spirv)),
        (DEBUG, bytemuck::cast_slice(&code.debug)),
        (METALLIB, &code.metallib),
        (METALLIB_FRAGMENT, &code.metallib_fragment),
        (METALLIB_STAGES, &code.metallib_stages),
        (METAL_NAMES, &names),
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

/// The code in the container `bytes`, which `id` names.
pub(crate) fn decode(bytes: &[u8], id: u64) -> Result<Code, String> {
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
        metal_names: Vec::new(),
        omm: flags & FLAG_OMM != 0,
        id,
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
                        .push((entry.to_owned(), function.to_owned()));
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

/// The store: `ORR_KERNEL_STORE`, else `orr/kernels` in the user's cache directory.
pub(crate) fn dir() -> Result<PathBuf, KernelError> {
    if let Some(dir) = env::var_os("ORR_KERNEL_STORE").filter(|d| !d.is_empty()) {
        return Ok(PathBuf::from(dir));
    }
    let var = |name| {
        env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    let cache = if cfg!(windows) {
        var("LOCALAPPDATA")
    } else if cfg!(target_vendor = "apple") {
        var("HOME").map(|h| h.join("Library").join("Caches"))
    } else {
        var("XDG_CACHE_HOME").or_else(|| var("HOME").map(|h| h.join(".cache")))
    };
    cache
        .map(|c| c.join("orr").join("kernels"))
        .ok_or(KernelError::NoStore)
}

/// Where the store keeps the variant `key`.
pub(crate) fn entry_path(dir: &Path, key: &Key) -> PathBuf {
    let name = hex(key);
    dir.join(&name[..2]).join(format!("{name}.orrk"))
}

#[cfg(feature = "build")]
/// Writes `bytes` to `path` whole: to a file beside it, then renamed over it. Creates the
/// directory.
pub(crate) fn write_entry(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    write_whole(path, |file| std::io::Write::write_all(file, bytes))
}

/// Writes `path` with `write`: to a file beside it, then renamed over it. Creates the directory.
#[cfg(feature = "build")]
fn write_whole(
    path: &Path,
    write: impl FnOnce(&mut std::io::BufWriter<fs::File>) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let dir = path.parent().expect("a file is in a directory");
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name().expect("a file").to_string_lossy(),
        std::process::id()
    ));
    let mut file = std::io::BufWriter::new(fs::File::create(&tmp)?);
    write(&mut file)?;
    std::io::Write::flush(&mut file)?;
    drop(file);
    fs::rename(&tmp, path)
}

/// A pack: store entries by key, in one file. Reads its index when opened and each entry when
/// asked for it.
pub(crate) struct Pack {
    pub(crate) path: PathBuf,
    file: std::sync::Mutex<fs::File>,
    index: std::collections::HashMap<Key, (u64, u64)>,
}

/// The pack header: magic, version and entry count.
const PACK_HEADER: usize = 4 + 4 + 8;
/// An index row: a variant key, then its entry's offset and length.
const PACK_ROW: usize = 32 + 8 + 8;

impl Pack {
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        use std::io::Read;
        let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
        let size = file.metadata().map_err(|e| e.to_string())?.len();
        let mut header = [0; PACK_HEADER];
        file.read_exact(&mut header)
            .map_err(|_| "not a kernel pack".to_owned())?;
        if &header[..4] != PACK_MAGIC {
            return Err("not a kernel pack".into());
        }
        let version = u32::from_le_bytes(header[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(format!("format {version}, not {VERSION}"));
        }
        let count = u64::from_le_bytes(header[8..16].try_into().expect("8 bytes"));
        let rows = count
            .checked_mul(PACK_ROW as u64)
            .filter(|&n| n <= size - PACK_HEADER as u64)
            .ok_or("its index is truncated")?;
        let mut rows = vec![0; rows as usize];
        file.read_exact(&mut rows)
            .map_err(|_| "its index is truncated".to_owned())?;
        let mut index = std::collections::HashMap::with_capacity(rows.len() / PACK_ROW);
        for r in rows.as_chunks::<PACK_ROW>().0 {
            let key: Key = r[..32].try_into().expect("32 bytes");
            let offset = u64::from_le_bytes(r[32..40].try_into().expect("8 bytes"));
            let len = u64::from_le_bytes(r[40..48].try_into().expect("8 bytes"));
            if offset.checked_add(len).is_none_or(|end| end > size) {
                return Err(format!("entry {} is past its end", hex(&key)));
            }
            index.insert(key, (offset, len));
        }
        Ok(Self {
            path: path.to_path_buf(),
            file: std::sync::Mutex::new(file),
            index,
        })
    }

    /// The entry of `key`, if the pack holds one.
    pub(crate) fn get(&self, key: &Key) -> Option<Result<Vec<u8>, String>> {
        use std::io::{Read, Seek, SeekFrom};
        let &(offset, len) = self.index.get(key)?;
        let mut file = self.file.lock().expect("pack");
        let mut bytes = vec![0; len as usize];
        Some(
            file.seek(SeekFrom::Start(offset))
                .and_then(|_| file.read_exact(&mut bytes))
                .map(|()| bytes)
                .map_err(|e| e.to_string()),
        )
    }
}

/// Writes a pack of `entries`, each a variant key and its container, to `path`.
#[cfg(feature = "build")]
pub(crate) fn write_pack(path: &Path, entries: &[(Key, Vec<u8>)]) -> std::io::Result<()> {
    use std::io::Write;
    write_whole(path, |out| {
        out.write_all(PACK_MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&(entries.len() as u64).to_le_bytes())?;
        let mut offset = (PACK_HEADER + entries.len() * PACK_ROW) as u64;
        for (key, bytes) in entries {
            out.write_all(key)?;
            out.write_all(&offset.to_le_bytes())?;
            out.write_all(&(bytes.len() as u64).to_le_bytes())?;
            offset += bytes.len() as u64;
        }
        entries
            .iter()
            .try_for_each(|(_, bytes)| out.write_all(bytes))
    })
}

#[cfg(all(test, feature = "build"))]
mod tests {
    use super::*;

    fn code(seed: u32) -> Code {
        Code {
            spirv: vec![0x0723_0203, seed, 7].into(),
            debug: vec![seed; 3].into(),
            metallib: vec![1, 2, 3].into(),
            metallib_fragment: Box::new([]),
            metallib_stages: vec![9; 5].into(),
            metal_names: vec![("main".into(), "fixture_main".into())],
            omm: seed % 2 == 1,
            id: 0,
        }
    }

    /// Codes written to a pack come back whole by key, and a damaged entry is refused.
    #[test]
    fn packs_round_trip_and_refuse_damage() {
        let dir = env::temp_dir().join(format!("orr-store-pack-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let path = dir.join("k.pack");
        let entries: Vec<(Key, Vec<u8>)> = (0..3u8)
            .map(|i| ([i; 32], encode(&code(i.into()))))
            .collect();
        write_pack(&path, &entries).unwrap();
        let pack = Pack::open(&path).unwrap();
        for (i, (key, _)) in entries.iter().enumerate() {
            let got = decode(&pack.get(key).unwrap().unwrap(), 5).unwrap();
            let want = code(i as u32);
            assert_eq!(
                (
                    &got.spirv,
                    &got.debug,
                    &got.metallib,
                    &got.metallib_fragment,
                    &got.metallib_stages
                ),
                (
                    &want.spirv,
                    &want.debug,
                    &want.metallib,
                    &want.metallib_fragment,
                    &want.metallib_stages
                )
            );
            assert_eq!(
                (got.metal_names, got.omm, got.id),
                (want.metal_names, want.omm, 5)
            );
        }
        assert!(pack.get(&[9; 32]).is_none());

        let mut bytes = entries[1].1.clone();
        bytes[30] ^= 1;
        assert_eq!(
            decode(&bytes, 0).unwrap_err(),
            "its checksum does not match"
        );
    }
}
