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
/// Writes `bytes` to `path` whole: to a file beside it, then renamed over it.
pub(crate) fn write_entry(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let dir = path.parent().expect("an entry is in a directory");
    fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(
        ".{}.{}.tmp",
        path.file_name().expect("a file").to_string_lossy(),
        std::process::id()
    ));
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)
}

/// A pack: store entries by key, in one file.
pub(crate) struct Pack {
    pub(crate) path: PathBuf,
    bytes: Vec<u8>,
    index: std::collections::HashMap<Key, (usize, usize)>,
}

impl Pack {
    pub(crate) fn read(path: &Path) -> Result<Self, String> {
        let bytes = fs::read(path).map_err(|e| e.to_string())?;
        let header = 4 + 4 + 8;
        if bytes.len() < header || &bytes[..4] != PACK_MAGIC {
            return Err("not a kernel pack".into());
        }
        let version = u32::from_le_bytes(bytes[4..8].try_into().expect("4 bytes"));
        if version != VERSION {
            return Err(format!("format {version}, not {VERSION}"));
        }
        let count = u64::from_le_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let count = usize::try_from(count).map_err(|_| "too many entries")?;
        let row = 32 + 8 + 8;
        let rows = bytes
            .get(header..header + count * row)
            .ok_or("its index is truncated")?;
        let mut index = std::collections::HashMap::with_capacity(count);
        for r in rows.chunks_exact(row) {
            let key: Key = r[..32].try_into().expect("32 bytes");
            let offset = u64::from_le_bytes(r[32..40].try_into().expect("8 bytes"));
            let len = u64::from_le_bytes(r[40..48].try_into().expect("8 bytes"));
            let (offset, len) = (offset as usize, len as usize);
            if offset.checked_add(len).is_none_or(|end| end > bytes.len()) {
                return Err(format!("entry {} is past its end", hex(&key)));
            }
            index.insert(key, (offset, len));
        }
        Ok(Self {
            path: path.to_path_buf(),
            bytes,
            index,
        })
    }

    pub(crate) fn get(&self, key: &Key) -> Option<&[u8]> {
        let &(offset, len) = self.index.get(key)?;
        Some(&self.bytes[offset..offset + len])
    }
}
