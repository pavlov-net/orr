use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufWriter, Seek, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use fearless_simd::Level;

use orr_io::MetalIoWriter;

use crate::format::{
    FORMAT_VERSION, HEADER_LEN, Layout, MAGIC, METAL_IO_HASH_LEN, MOUNT_ALIGN, PAGE, codec_byte,
    hash_blob,
};
use crate::{
    Archive, AssetId, Blob, Chunk, Codec, Entry, Error, Filter, GDEFLATE_PAGE, GDeflate, Hash32,
    Header, METAL_IO_CHUNK, MetalIoMethod, Result, StrRef, metal_io_path,
};

/// One blob to add.
#[derive(Copy, Clone, Debug)]
pub struct BlobIn<'a> {
    /// The decoded bytes.
    pub bytes: &'a [u8],
    /// How to compress each chunk. [`Codec::GDeflate`] needs the writer's [`GDeflate`] codec.
    pub codec: Codec,
    /// The transform applied to each chunk before compression.
    pub filter: Filter,
    /// Store the blob in the mount section, with the others that a mount reads first.
    pub mount: bool,
    /// The CPU parses the decoded bytes, so a writer with a GDeflate encoder or a Metal IO file
    /// keeps the blob as asked instead of storing it for the GPU ([`Blob::CPU`]).
    pub cpu: bool,
    /// Decoded chunk length: a power of two from 4096 up, or 0 for the default (256 KiB
    /// chunks for payload blobs over 256 KiB, else one chunk). Mount blobs are one chunk;
    /// GDeflate chunks are at most 64 KiB, and 64 KiB by default.
    pub chunk_len: u32,
}

impl<'a> BlobIn<'a> {
    /// A zstd payload blob with default chunking.
    pub fn new(bytes: &'a [u8]) -> Self {
        Self {
            bytes,
            codec: Codec::Zstd,
            filter: Filter::None,
            mount: false,
            cpu: false,
            chunk_len: 0,
        }
    }

    /// Compresses the blob as a writer with this zstd level and GDeflate codec would, on the
    /// calling thread, for [`EntryBlobs::push_encoded`].
    pub fn encode(
        &self,
        zstd_level: i32,
        gdeflate: Option<&dyn GDeflate>,
    ) -> Result<EncodedBlob<'a>> {
        self.encode_with_simd(zstd_level, gdeflate, Level::new())
    }

    /// Like [`Self::encode`], with an explicit SIMD level for the archive filters.
    pub fn encode_with_simd(
        &self,
        zstd_level: i32,
        gdeflate: Option<&dyn GDeflate>,
        filter_simd: Level,
    ) -> Result<EncodedBlob<'a>> {
        let plan = Plan::new(self, gdeflate.is_some(), false)?;
        self.encode_planned(&plan, zstd_level, gdeflate, filter_simd)
    }

    fn encode_planned(
        &self,
        plan: &Plan,
        zstd_level: i32,
        gdeflate: Option<&dyn GDeflate>,
        filter_simd: Level,
    ) -> Result<EncodedBlob<'a>> {
        let mut stored = Vec::new();
        let mut lens = Vec::new();
        let mut filtered = Vec::new();
        let raw_chunks: Vec<&[u8]> = if self.bytes.is_empty() {
            vec![&[]]
        } else {
            self.bytes.chunks(plan.chunk as usize).collect()
        };
        let (mut codec, mut filter) = (plan.codec, plan.filter);
        for c in &raw_chunks {
            let src = if filter == Filter::None {
                c
            } else {
                filter.apply(filter_simd, c, &mut filtered);
                &filtered[..]
            };
            let n = stored.len();
            match codec {
                Codec::Zstd => stored.extend(zstd::bulk::compress(src, zstd_level)?),
                Codec::GDeflate => {
                    let g = gdeflate.ok_or(Error::InvalidBlob("no GDeflate codec"))?;
                    g.compress(src, &mut stored)?;
                    if !(stored.len() - n).is_multiple_of(4) {
                        return Err(Error::Encode(
                            "GDeflate page length not a multiple of 4".into(),
                        ));
                    }
                }
                Codec::None | Codec::MetalIo => stored.extend_from_slice(src),
            }
            lens.push((stored.len() - n) as u32);
        }
        if !matches!(codec, Codec::None | Codec::MetalIo) && stored.len() >= self.bytes.len() {
            (codec, filter) = (Codec::None, Filter::None);
            stored.clear();
            stored.extend_from_slice(self.bytes);
            lens = raw_chunks.iter().map(|c| c.len() as u32).collect();
        }
        Ok(EncodedBlob {
            rec: Blob {
                offset: 0,
                stored_len: 0,
                raw_len: self.bytes.len() as u32,
                first_chunk: 0,
                chunk_count: lens.len() as u16,
                codec: codec_byte(codec, filter),
                flags: self.flags(),
            },
            key: plan.key(self),
            raw: Cow::Borrowed(self.bytes),
            stored,
            chunks: lens,
        })
    }
}

impl BlobIn<'_> {
    /// The blob's [`Blob::flags`].
    fn flags(&self) -> u8 {
        (u8::from(self.mount) * Blob::MOUNT) | (u8::from(self.cpu) * Blob::CPU)
    }
}

/// How a blob is stored: its codec and filter after the writer's GDeflate and Metal IO rules,
/// and its decoded chunk length.
struct Plan {
    codec: Codec,
    filter: Filter,
    chunk: u32,
}

impl Plan {
    /// With a Metal IO file, payload blobs the GPU reads asked for as zstd go there, without a
    /// filter; else with a GDeflate codec they are stored as GDeflate, with the filter
    /// [`Filter::for_gdeflate`] gives. Mount blobs are one chunk; GDeflate chunks are at most
    /// 64 KiB.
    fn new(b: &BlobIn, gdeflate: bool, metal_io: bool) -> Result<Self> {
        let (codec, filter) = match b.codec {
            _ if b.bytes.is_empty() => (Codec::None, Filter::None),
            Codec::Zstd if metal_io && !b.mount && !b.cpu => (Codec::MetalIo, Filter::None),
            Codec::Zstd if gdeflate && !b.mount && !b.cpu => {
                (Codec::GDeflate, b.filter.for_gdeflate())
            }
            Codec::MetalIo => {
                return Err(Error::InvalidBlob(
                    "a blob asked for as Metal IO; the writer picks it for zstd blobs",
                ));
            }
            Codec::GDeflate if b.mount => {
                return Err(Error::InvalidBlob("GDeflate blob in the mount section"));
            }
            Codec::GDeflate if !b.filter.gpu_undoes() => {
                return Err(Error::InvalidBlob(
                    "a filter the GPU can't undo on a GDeflate blob",
                ));
            }
            c => (c, b.filter),
        };
        let raw_len =
            u32::try_from(b.bytes.len()).map_err(|_| Error::InvalidBlob("blob over 4 GiB"))?;
        let chunk = match b.chunk_len {
            _ if b.mount => raw_len.max(1),
            0 if raw_len > DEFAULT_CHUNK => DEFAULT_CHUNK,
            0 => raw_len.max(1),
            c if c.is_power_of_two() && u64::from(c) >= PAGE => c,
            _ => {
                return Err(Error::InvalidBlob(
                    "chunk length is not a power of two from 4096",
                ));
            }
        };
        let chunk = match codec {
            Codec::GDeflate => chunk.min(GDEFLATE_PAGE),
            _ => chunk,
        };
        if raw_len.div_ceil(chunk) > u32::from(u16::MAX) {
            return Err(Error::InvalidBlob("more than 65535 chunks"));
        }
        Ok(Self {
            codec,
            filter,
            chunk,
        })
    }

    /// Dedup key of the decoded bytes and how they are stored.
    fn key(&self, b: &BlobIn) -> Hash32 {
        let mut key = blake3::Hasher::new();
        key.update(b"raw");
        key.update(&[self.codec as u8, self.filter.code(), b.flags()]);
        key.update(&self.chunk.to_le_bytes());
        key.update(b.bytes);
        Hash32::finish(&key)
    }
}

/// A blob compressed by [`BlobIn::encode`]; it borrows or holds the decoded bytes for the
/// entry's content hash.
pub struct EncodedBlob<'a> {
    rec: Blob,
    /// Dedup key of the decoded bytes and settings.
    key: Hash32,
    raw: Cow<'a, [u8]>,
    stored: Vec<u8>,
    chunks: Vec<u32>,
}

impl EncodedBlob<'static> {
    /// A zstd blob of `bytes` with default chunking, in the mount section with `mount`, as
    /// [`BlobIn::encode`] makes it; it holds `bytes`.
    pub fn owned(
        bytes: Vec<u8>,
        mount: bool,
        zstd_level: i32,
        gdeflate: Option<&dyn GDeflate>,
    ) -> Result<Self> {
        let b = BlobIn {
            mount,
            ..BlobIn::new(&bytes)
        };
        let EncodedBlob {
            rec,
            key,
            stored,
            chunks,
            ..
        } = b.encode(zstd_level, gdeflate)?;
        Ok(EncodedBlob {
            rec,
            key,
            raw: Cow::Owned(bytes),
            stored,
            chunks,
        })
    }
}

impl EncodedBlob<'_> {
    /// The hash of the decoded bytes and the settings they are stored with.
    pub fn key(&self) -> Hash32 {
        self.key
    }

    /// Length of the stored bytes.
    pub fn stored_len(&self) -> usize {
        self.stored.len()
    }

    /// The blob's filter.
    pub fn filter(&self) -> Filter {
        self.rec.filter()
    }
}

/// The blobs of an entry being added by [`ArchiveWriter::add_streamed`].
pub struct EntryBlobs<'w> {
    writer: &'w mut ArchiveWriter,
    content: &'w mut blake3::Hasher,
}

impl EntryBlobs<'_> {
    /// Encodes and appends a blob.
    pub fn push(&mut self, b: &BlobIn) -> Result<()> {
        let rec = self.writer.encode(b)?;
        hash_blob(self.content, b.bytes);
        self.writer.blobs.push(rec);
        Ok(())
    }

    /// Appends a blob encoded elsewhere.
    pub fn push_encoded(&mut self, e: &EncodedBlob) -> Result<()> {
        let rec = if self.writer.to_metal_io(&e.rec) {
            self.writer.reencode(&e.rec, &e.raw)?
        } else {
            match self.writer.seen.get(&e.key) {
                Some(r) => *r,
                None => self
                    .writer
                    .place(e.rec, &e.stored, &e.chunks, Some(e.key))?,
            }
        };
        hash_blob(self.content, &e.raw);
        self.writer.blobs.push(rec);
        Ok(())
    }
}

/// Where [`ArchiveWriter::finish`] puts the archive.
#[derive(Clone, Debug)]
pub enum Target {
    /// Written to `<path>.payload.tmp`, then renamed over the path.
    File(PathBuf),
    /// Returned as bytes; the same bytes a file target would hold.
    Memory,
}

/// Decoded length of the chunks of a payload blob over it whose [`BlobIn::chunk_len`] is 0.
pub const DEFAULT_CHUNK: u32 = 256 << 10;

enum Payload {
    Memory(Vec<u8>),
    File {
        out: BufWriter<File>,
        scratch: PathBuf,
        path: PathBuf,
        len: u64,
    },
}

/// The Metal IO file being written beside a file archive.
struct MetalIoOut {
    method: MetalIoMethod,
    writer: MetalIoWriter,
    scratch: PathBuf,
    path: PathBuf,
    /// Decoded length so far, a multiple of [`METAL_IO_CHUNK`].
    len: u64,
    hash: blake3::Hasher,
}

/// Builds an archive. Mount blobs and payload blobs each land in call order, so the same
/// calls give the same bytes.
pub struct ArchiveWriter {
    payload: Option<Payload>,
    metal_io: Option<MetalIoOut>,
    entries: Vec<Entry>,
    blobs: Vec<Blob>,
    chunks: Vec<Chunk>,
    names: String,
    mount: Vec<u8>,
    ids: HashSet<AssetId>,
    /// Blob records by a hash of their decoded bytes and settings, and by a hash of their
    /// stored bytes and layout.
    seen: HashMap<Hash32, Blob>,
    zstd_level: i32,
    gdeflate: Option<Arc<dyn GDeflate>>,
    filter_simd: Level,
}

impl ArchiveWriter {
    /// An empty archive that writes to `target`.
    pub fn create(target: Target) -> Result<Self> {
        // The header's page comes first; finish writes it.
        let payload = match target {
            Target::Memory => Payload::Memory(vec![0; PAGE as usize]),
            Target::File(path) => {
                let scratch = suffixed(&path, ".payload.tmp");
                let mut out = BufWriter::with_capacity(
                    1 << 20,
                    File::options()
                        .write(true)
                        .create(true)
                        .truncate(true)
                        .open(&scratch)?,
                );
                out.write_all(&[0; PAGE as usize])?;
                Payload::File {
                    out,
                    scratch,
                    path,
                    len: PAGE,
                }
            }
        };
        Ok(Self {
            payload: Some(payload),
            metal_io: None,
            entries: Vec::new(),
            blobs: Vec::new(),
            chunks: Vec::new(),
            names: String::new(),
            mount: Vec::new(),
            ids: HashSet::new(),
            seen: HashMap::new(),
            zstd_level: 19,
            gdeflate: None,
            filter_simd: Level::new(),
        })
    }

    /// zstd compression level for blobs added from now on (default 19).
    pub fn set_zstd_level(&mut self, level: i32) {
        self.zstd_level = level;
    }

    /// SIMD level used by the writer's archive filters, auto-detected by default.
    pub fn set_filter_simd(&mut self, level: Level) {
        self.filter_simd = level;
    }

    /// The zstd level set by [`Self::set_zstd_level`], for [`BlobIn::encode`].
    pub fn zstd_level(&self) -> i32 {
        self.zstd_level
    }

    /// GDeflate codec for blobs added from now on (default none). With one, payload blobs
    /// added as zstd that the CPU doesn't parse ([`BlobIn::cpu`]) are stored as GDeflate pages,
    /// with their filter where the GPU undoes it ([`Filter::gpu_fields`]): BC6H and BC7 splits
    /// become [`Filter::BytePlanes16`], and BC4 splits are dropped. Blobs added as GDeflate are
    /// accepted.
    pub fn set_gdeflate(&mut self, gdeflate: Option<Arc<dyn GDeflate>>) {
        self.gdeflate = gdeflate;
    }

    /// Writes the payload blobs the GPU reads that are added as zstd ([`BlobIn::cpu`] unset) to
    /// a Metal IO file beside the archive ([`metal_io_path`]) compressed with `method`, as
    /// [`Codec::MetalIo`] blobs, and copies and pushes such zstd blobs there too. Only for a
    /// file target before any blob is added, and only on Apple platforms.
    pub fn set_metal_io(&mut self, method: MetalIoMethod) -> Result<()> {
        let Some(Payload::File { path, .. }) = &self.payload else {
            return Err(Error::MetalIo("a Metal IO file needs a file target".into()));
        };
        if !self.blobs.is_empty() || self.metal_io.is_some() {
            return Err(Error::MetalIo(
                "set the Metal IO method once, before adding blobs".into(),
            ));
        }
        let path = metal_io_path(path);
        let scratch = suffixed(&path, ".tmp");
        let writer = MetalIoWriter::create(&scratch, method, METAL_IO_CHUNK as usize)
            .map_err(|e| Error::MetalIo(e.to_string()))?;
        self.metal_io = Some(MetalIoOut {
            method,
            writer,
            scratch,
            path,
            len: 0,
            hash: blake3::Hasher::new(),
        });
        Ok(())
    }

    /// Whether a stored blob moves to the Metal IO file when copied or pushed.
    fn to_metal_io(&self, b: &Blob) -> bool {
        self.metal_io.is_some() && matches!(b.codec(), Codec::Zstd | Codec::MetalIo) && b.flags == 0
    }

    /// The GDeflate codec set by [`Self::set_gdeflate`], for [`BlobIn::encode`].
    pub fn gdeflate(&self) -> Option<Arc<dyn GDeflate>> {
        self.gdeflate.clone()
    }

    /// Whether an asset named `name` has been added.
    pub fn contains(&self, name: &str) -> bool {
        self.ids.contains(&AssetId::from_name(name))
    }

    /// Adds an asset named `name` and returns its id.
    pub fn add(
        &mut self,
        name: &str,
        class: u16,
        schema: u16,
        cook_key: Hash32,
        blobs: &[BlobIn],
    ) -> Result<AssetId> {
        self.add_streamed(name, class, schema, cook_key, |e| {
            blobs.iter().try_for_each(|b| e.push(b))
        })
    }

    /// Adds an asset whose blobs `push_blobs` pushes in order, so they need not all be in
    /// memory at once. On failure the entry and its blob records are dropped.
    pub fn add_streamed<E: From<Error>>(
        &mut self,
        name: &str,
        class: u16,
        schema: u16,
        cook_key: Hash32,
        push_blobs: impl FnOnce(&mut EntryBlobs<'_>) -> Result<(), E>,
    ) -> Result<AssetId, E> {
        let entry = Entry {
            id: AssetId::NONE,
            class,
            schema,
            flags: 0,
            content_hash: Hash32([0; 32]),
            cook_key,
            first_blob: 0,
            blob_count: 0,
            name: StrRef::default(),
            _reserved: [0; 6],
        };
        let mut content = blake3::Hasher::new();
        let first = self.blobs.len();
        let id = self.insert(name, entry, |w| {
            push_blobs(&mut EntryBlobs {
                writer: w,
                content: &mut content,
            })
        })?;
        let e = self.entries.last_mut().expect("just inserted");
        e.content_hash = Hash32::finish(&content);
        e.blob_count = (self.blobs.len() - first) as u32;
        Ok(id)
    }

    /// Copies an entry from another archive with its stored bytes as they are.
    /// A [`Codec::MetalIo`] blob, and a zstd blob the GPU reads when this writer has a Metal IO
    /// file, are decoded and added again instead.
    pub fn copy_entry(&mut self, from: &Archive, e: &Entry) -> Result<()> {
        self.insert::<Error>(from.name(e), *e, |w| {
            let mut buf = Vec::new();
            for b in from.blobs(e) {
                if w.to_metal_io(b) || b.codec() == Codec::MetalIo {
                    buf.resize(b.raw_len as usize, 0);
                    from.read(b, &mut buf)?;
                    let rec = w.reencode(b, &buf)?;
                    w.blobs.push(rec);
                    continue;
                }
                let stored = match from.stored(b, None) {
                    Some(s) => s,
                    None => {
                        buf.resize(b.stored_len as usize, 0);
                        from.read_stored(b, &mut buf)?;
                        &buf
                    }
                };
                let chunks: Vec<u32> = from.chunks(b).iter().map(|c| c.stored_len).collect();
                let rec = w.place(*b, stored, &chunks, None)?;
                w.blobs.push(rec);
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Adds `entry` under `name` with the blob records `push_blobs` appends. On failure the
    /// entry and its blob records are dropped.
    fn insert<E: From<Error>>(
        &mut self,
        name: &str,
        entry: Entry,
        push_blobs: impl FnOnce(&mut Self) -> Result<(), E>,
    ) -> Result<AssetId, E> {
        let id = AssetId::from_name(name);
        if id == AssetId::NONE || self.ids.contains(&id) {
            return Err(Error::Duplicate(name.into()).into());
        }
        let first_blob = self.blobs.len();
        if let Err(e) = push_blobs(self) {
            self.blobs.truncate(first_blob);
            return Err(e);
        }
        self.ids.insert(id);
        self.entries.push(Entry {
            id,
            first_blob: first_blob as u32,
            name: StrRef {
                offset: self.names.len() as u32,
                len: name.len() as u32,
            },
            ..entry
        });
        self.names.push_str(name);
        Ok(id)
    }

    /// Encodes `raw`, the decoded bytes of `b`, again in this writer's codecs, in chunks of
    /// `b`'s size.
    fn reencode(&mut self, b: &Blob, raw: &[u8]) -> Result<Blob> {
        self.encode(&BlobIn {
            chunk_len: b.chunk_raw_len().next_power_of_two().max(PAGE as u32),
            ..BlobIn::new(raw)
        })
    }

    fn encode(&mut self, b: &BlobIn) -> Result<Blob> {
        let plan = Plan::new(b, self.gdeflate.is_some(), self.metal_io.is_some())?;
        if let Some(rec) = self.seen.get(&plan.key(b)) {
            return Ok(*rec);
        }
        let e = b.encode_planned(
            &plan,
            self.zstd_level,
            self.gdeflate.as_deref(),
            self.filter_simd,
        )?;
        self.place(e.rec, &e.stored, &e.chunks, Some(e.key))
    }

    /// Stores encoded bytes once and returns the blob record pointing at them.
    fn place(
        &mut self,
        mut rec: Blob,
        stored: &[u8],
        chunks: &[u32],
        raw_key: Option<Hash32>,
    ) -> Result<Blob> {
        let mut key = blake3::Hasher::new();
        key.update(b"stored");
        key.update(&[rec.codec, rec.flags]);
        key.update(&rec.raw_len.to_le_bytes());
        key.update(bytemuck::cast_slice(chunks));
        key.update(stored);
        let key = Hash32::finish(&key);
        if let Some(&r) = self.seen.get(&key) {
            if let Some(k) = raw_key {
                self.seen.insert(k, r);
            }
            return Ok(r);
        }
        rec.stored_len =
            u32::try_from(stored.len()).map_err(|_| Error::InvalidBlob("blob over 4 GiB"))?;
        rec.first_chunk = self.chunks.len() as u32;
        rec.chunk_count = chunks.len() as u16;
        self.chunks
            .extend(chunks.iter().map(|&stored_len| Chunk { stored_len }));
        rec.offset = if rec.is_mount() {
            let at = self.mount.len().next_multiple_of(MOUNT_ALIGN);
            self.mount.resize(at, 0);
            self.mount.extend_from_slice(stored);
            at as u64
        } else if rec.codec() == Codec::MetalIo {
            self.write_metal_io(stored)?
        } else {
            self.write_payload(stored)?
        };
        self.seen.insert(key, rec);
        if let Some(k) = raw_key {
            self.seen.insert(k, rec);
        }
        Ok(rec)
    }

    /// Appends to the payload and pads it to 4096 bytes; returns the archive offset.
    fn write_payload(&mut self, bytes: &[u8]) -> Result<u64> {
        let pad = &[0; PAGE as usize][..bytes.len().next_multiple_of(PAGE as usize) - bytes.len()];
        Ok(match self.payload.as_mut().expect("writer is live") {
            Payload::Memory(v) => {
                let at = v.len() as u64;
                v.extend_from_slice(bytes);
                v.extend_from_slice(pad);
                at
            }
            Payload::File { out, len, .. } => {
                let at = *len;
                out.write_all(bytes)?;
                out.write_all(pad)?;
                *len += (bytes.len() + pad.len()) as u64;
                at
            }
        })
    }

    /// Appends to the Metal IO file and pads it to [`METAL_IO_CHUNK`]; returns the decoded
    /// offset.
    fn write_metal_io(&mut self, bytes: &[u8]) -> Result<u64> {
        let m = self
            .metal_io
            .as_mut()
            .expect("a Metal IO blob needs the file");
        static PAD: [u8; METAL_IO_CHUNK as usize] = [0; METAL_IO_CHUNK as usize];
        let n = bytes.len().next_multiple_of(METAL_IO_CHUNK as usize);
        for part in [bytes, &PAD[..n - bytes.len()]] {
            m.writer.append(part)?;
            m.hash.update(part);
        }
        let at = m.len;
        m.len += n as u64;
        Ok(at)
    }

    /// Writes the index range after the payload and the header in front, and completes the
    /// archive. A file target's payload file is synced and renamed over the path; readers
    /// that opened the old file with delete sharing keep reading the old bytes. Returns the
    /// bytes for a memory target.
    pub fn finish(mut self) -> Result<Option<Arc<[u8]>>> {
        let l = Layout::new(
            self.entries.len(),
            self.blobs.len(),
            self.chunks.len(),
            self.names.len(),
            self.mount.len(),
        );
        let index_len = u32::try_from(l.index_len)
            .map_err(|_| Error::InvalidBlob("tables and mount blobs over 4 GiB"))?;
        let payload = self.payload.take().expect("writer is live");
        let index_offset = match &payload {
            Payload::Memory(v) => v.len() as u64,
            Payload::File { len, .. } => *len,
        };
        for b in self.blobs.iter_mut().filter(|b| b.is_mount()) {
            b.offset += index_offset + l.mount as u64;
        }
        self.entries.sort_unstable_by_key(|e| e.id);

        let mut index = vec![0u8; l.index_len];
        index[l.entries..l.blobs].copy_from_slice(bytemuck::cast_slice(&self.entries));
        index[l.blobs..l.chunks].copy_from_slice(bytemuck::cast_slice(&self.blobs));
        index[l.chunks..l.names].copy_from_slice(bytemuck::cast_slice(&self.chunks));
        index[l.names..l.names + self.names.len()].copy_from_slice(self.names.as_bytes());
        index[l.mount..l.mount + self.mount.len()].copy_from_slice(&self.mount);

        let header = Header {
            magic: MAGIC,
            version: FORMAT_VERSION,
            index_len,
            file_len: index_offset + l.index_len as u64,
            entry_count: self.entries.len() as u32,
            blob_count: self.blobs.len() as u32,
            chunk_count: self.chunks.len() as u32,
            names_len: self.names.len() as u32,
            mount_offset: l.mount as u32,
            mount_len: self.mount.len() as u32,
            toc_hash: Hash32::of(&index[HEADER_LEN..l.mount]),
            metal_io_len: self
                .metal_io
                .as_ref()
                .map_or(0, |m| m.len + METAL_IO_HASH_LEN),
            metal_io_method: self.metal_io.as_ref().map_or(0, |m| m.method.code() + 1),
            metal_io_hash: self
                .metal_io
                .as_ref()
                .map_or(Hash32([0; 32]), |m| Hash32::finish(&m.hash)),
            _reserved: 0,
        };
        index[..HEADER_LEN].copy_from_slice(bytemuck::bytes_of(&header));

        match payload {
            Payload::Memory(mut v) => {
                v.extend_from_slice(&index);
                v[..HEADER_LEN].copy_from_slice(&index[..HEADER_LEN]);
                Ok(Some(v.into()))
            }
            Payload::File {
                out, scratch, path, ..
            } => {
                // Both files are written and synced before either moves into place, so a
                // failure on the way leaves the old pair as it was. The Metal IO file moves
                // first: a reader of the new archive finds it, and one still opening the old
                // archive gets a hash mismatch, not wrong bytes.
                let metal_io = self.metal_io.take();
                let io_scratch = metal_io.as_ref().map(|m| m.scratch.clone());
                let staged = metal_io
                    .map(|m| finish_metal_io(m, &header.metal_io_hash))
                    .transpose()
                    .and_then(|io| Ok((io, write_file(&path, &scratch, &index, out)?)));
                let (io, tmp) = match staged {
                    Ok(s) => s,
                    Err(e) => {
                        let _ = fs::remove_file(&scratch);
                        if let Some(s) = io_scratch {
                            let _ = fs::remove_file(s);
                        }
                        return Err(e);
                    }
                };
                if let Some((from, to)) = io {
                    fs::rename(from, to).map_err(|e| Error::MetalIo(e.to_string()))?;
                }
                fs::rename(&tmp, &path).map_err(|source| Error::Replace { path, source })?;
                Ok(None)
            }
        }
    }
}

/// Ends Metal IO file `m` with `hash` and syncs it; returns where it waits and its path.
fn finish_metal_io(m: MetalIoOut, hash: &Hash32) -> Result<(PathBuf, PathBuf)> {
    let MetalIoOut {
        mut writer,
        scratch,
        path,
        ..
    } = m;
    let written = writer
        .append(&hash.0)
        .and_then(|()| writer.finish())
        .and_then(|()| File::open(&scratch)?.sync_all());
    written.map_err(|e| Error::MetalIo(e.to_string()))?;
    Ok((scratch, path))
}

impl Drop for ArchiveWriter {
    fn drop(&mut self) {
        if let Some(Payload::File { scratch, .. }) = self.payload.take() {
            let _ = fs::remove_file(scratch);
        }
        if let Some(m) = self.metal_io.take() {
            let _ = fs::remove_file(&m.scratch);
        }
    }
}

/// Appends `index` to the payload in the payload's own file, writes its header over the first
/// page and syncs it, then renames it to `<path>.tmp`, which it returns: the finished archive
/// waits there when the path cannot be replaced.
fn write_file(
    path: &Path,
    scratch: &Path,
    index: &[u8],
    payload: BufWriter<File>,
) -> Result<PathBuf> {
    let mut out = payload;
    out.write_all(index)?;
    let mut f = out.into_inner().map_err(io::IntoInnerError::into_error)?;
    f.seek(io::SeekFrom::Start(0))?;
    f.write_all(&index[..HEADER_LEN])?;
    f.sync_all()?;
    drop(f);
    let tmp = suffixed(path, ".tmp");
    fs::rename(scratch, &tmp)?;
    Ok(tmp)
}

fn suffixed(path: &Path, suffix: &str) -> PathBuf {
    let mut s = OsString::from(path.as_os_str());
    s.push(suffix);
    s.into()
}
