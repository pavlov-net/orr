use bytemuck::{Pod, Zeroable};

use crate::{
    AssetId, Codec, Error, Filter, GDEFLATE_PAGE, Hash32, METAL_IO_CHUNK, MetalIoMethod, Result,
};

pub(crate) const FORMAT_VERSION: u32 = 2;
pub(crate) const MAGIC: [u8; 8] = *b"ORRPACK\0";
pub(crate) const PAGE: u64 = 4096;
pub(crate) const MOUNT_ALIGN: usize = 16;

/// First 128 bytes of an archive, alone in its first 4096 bytes. Payload blobs follow, and the
/// index range ends the archive: a copy of the header, the table of contents in this order:
/// entries, blobs, chunks, names; then the mount section at 16-byte alignment, then zeros up
/// to [`index_len`](Self::index_len).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Header {
    /// `ORRPACK\0`.
    pub magic: [u8; 8],
    /// The archive format version.
    pub version: u32,
    /// Length of the index range at the end of the archive, a multiple of 4096.
    pub index_len: u32,
    /// Length of the whole archive, a multiple of 4096.
    pub file_len: u64,
    /// The number of [`Entry`] records.
    pub entry_count: u32,
    /// The number of [`Blob`] records.
    pub blob_count: u32,
    /// The number of [`Chunk`] records.
    pub chunk_count: u32,
    /// Length in bytes of the name table.
    pub names_len: u32,
    /// Offset of the mount section in the index range.
    pub mount_offset: u32,
    /// Length in bytes of the mount section.
    pub mount_len: u32,
    /// blake3 of the bytes from the end of the header to [`mount_offset`](Self::mount_offset).
    pub toc_hash: Hash32,
    /// Decoded length of the archive's Metal IO file ([`crate::metal_io_path`]), which holds
    /// its [`Codec::MetalIo`] blobs; 0 without one.
    pub metal_io_len: u64,
    /// The method the Metal IO file is compressed with: a [`MetalIoMethod`] code plus 1, 0
    /// without one.
    pub metal_io_method: u32,
    /// blake3 of the Metal IO file's decoded bytes before its last 32, which hold the same
    /// hash, so a reader tells that the file and the archive were written together.
    pub metal_io_hash: Hash32,
    /// Zero.
    pub _reserved: u32,
}

/// A string in the name table.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, Pod, Zeroable)]
pub struct StrRef {
    /// Byte offset of the string in the name table.
    pub offset: u32,
    /// Length in bytes of the UTF-8 string.
    pub len: u32,
}

/// One asset in the table of contents (128 bytes). Entries are sorted by [`id`](Self::id).
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Entry {
    /// The id of [`Self::name`] ([`AssetId::from_name`]).
    pub id: AssetId,
    /// The asset class: a [`Class`](crate::Class) value, or a consumer class from
    /// [`Class::USER_FIRST`](crate::Class::USER_FIRST).
    pub class: u16,
    /// The version of the class's format the entry was written in.
    pub schema: u16,
    /// Zero.
    pub flags: u32,
    /// blake3 over every blob in order: its decoded length as a little-endian u64, then its
    /// decoded bytes.
    pub content_hash: Hash32,
    /// Hash of everything the cook read to produce the entry.
    pub cook_key: Hash32,
    /// Index of the entry's first [`Blob`] record; its blobs are consecutive.
    pub first_blob: u32,
    /// The number of blobs.
    pub blob_count: u32,
    /// The entry's logical name.
    pub name: StrRef,
    /// Zero.
    pub _reserved: [u32; 6],
}

/// One blob (24 bytes). Payload blobs start on a 4096-byte boundary; mount blobs sit in the
/// index range's mount section at 16-byte alignment. Identical blobs share their stored
/// bytes.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Blob {
    /// Offset of the stored bytes in the archive.
    pub offset: u64,
    /// Length of the stored bytes: every chunk, back to back.
    pub stored_len: u32,
    /// Decoded length.
    pub raw_len: u32,
    /// Index of the blob's first [`Chunk`] record; its chunks are consecutive.
    pub first_chunk: u32,
    /// The number of chunks.
    pub chunk_count: u16,
    /// Bits 0-3 [`Codec`], bits 4-7 [`Filter`].
    pub codec: u8,
    /// [`Blob::MOUNT`] and [`Blob::CPU`].
    pub flags: u8,
}

/// Stored length of one chunk. Chunks are packed back to back inside their blob.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, Pod, Zeroable)]
pub struct Chunk {
    /// Length of the chunk's stored bytes.
    pub stored_len: u32,
}

const _: () = {
    assert!(size_of::<Header>() == 128);
    assert!(size_of::<Entry>() == 128);
    assert!(size_of::<Blob>() == 24);
};

impl Header {
    /// Offset of the index range: the end of the payload.
    pub(crate) fn index_offset(&self) -> u64 {
        self.file_len - u64::from(self.index_len)
    }

    /// Where payload blobs lie: past the header's page, before the index range.
    pub fn payload(&self) -> std::ops::Range<u64> {
        PAGE..self.index_offset()
    }

    /// The method of the archive's Metal IO file, if it has one.
    pub fn metal_io(&self) -> Option<MetalIoMethod> {
        self.metal_io_method
            .checked_sub(1)
            .and_then(MetalIoMethod::from_code)
    }
}

impl Blob {
    /// [`Blob::flags`] bit of a blob in the mount section.
    pub const MOUNT: u8 = 1;
    /// [`Blob::flags`] bit of a payload blob that the CPU parses, which stays in a codec the CPU
    /// decodes.
    pub const CPU: u8 = 2;

    /// How the chunks are compressed.
    pub fn codec(&self) -> Codec {
        Codec::from_code(self.codec & 0xF).expect("a validated blob record")
    }

    /// The transform applied to each chunk before compression.
    pub fn filter(&self) -> Filter {
        Filter::from_code(self.codec >> 4).expect("a validated blob record")
    }

    /// Whether the blob sits in the mount section, with the others that a mount reads first.
    pub fn is_mount(&self) -> bool {
        self.flags & Self::MOUNT != 0
    }

    /// Whether the CPU parses the blob's decoded bytes.
    pub fn is_cpu(&self) -> bool {
        self.flags & Self::CPU != 0
    }

    /// Decoded length of every chunk but the last, which may be shorter. Chunk lengths are powers
    /// of two, so this follows from [`raw_len`](Self::raw_len) and
    /// [`chunk_count`](Self::chunk_count).
    pub fn chunk_raw_len(&self) -> u32 {
        if self.chunk_count <= 1 {
            self.raw_len
        } else {
            self.raw_len
                .div_ceil(u32::from(self.chunk_count))
                .next_power_of_two()
        }
    }

    /// Decoded length of chunk `i`.
    pub fn chunk_len(&self, i: u32) -> u32 {
        let c = self.chunk_raw_len();
        self.raw_len.saturating_sub(i.saturating_mul(c)).min(c)
    }
}

pub(crate) fn codec_byte(codec: Codec, filter: Filter) -> u8 {
    codec as u8 | filter.code() << 4
}

pub(crate) const HEADER_LEN: usize = size_of::<Header>();

/// Byte offsets of the tables inside the index range.
#[derive(Copy, Clone)]
pub(crate) struct Layout {
    pub(crate) entries: usize,
    pub(crate) blobs: usize,
    pub(crate) chunks: usize,
    pub(crate) names: usize,
    pub(crate) mount: usize,
    pub(crate) index_len: usize,
}

impl Layout {
    pub(crate) fn new(
        entries: usize,
        blobs: usize,
        chunks: usize,
        names: usize,
        mount: usize,
    ) -> Self {
        let e = HEADER_LEN;
        let b = e + entries * size_of::<Entry>();
        let c = b + blobs * size_of::<Blob>();
        let n = c + chunks * size_of::<Chunk>();
        let m = (n + names).next_multiple_of(MOUNT_ALIGN);
        Self {
            entries: e,
            blobs: b,
            chunks: c,
            names: n,
            mount: m,
            index_len: (m + mount).next_multiple_of(PAGE as usize),
        }
    }

    fn of(h: &Header) -> Self {
        Self::new(
            h.entry_count as usize,
            h.blob_count as usize,
            h.chunk_count as usize,
            h.names_len as usize,
            h.mount_len as usize,
        )
    }
}

/// Adds one blob to an entry's content hash: its decoded length as a little-endian u64, then
/// its decoded bytes.
pub(crate) fn hash_blob(h: &mut blake3::Hasher, raw: &[u8]) {
    h.update(&(raw.len() as u64).to_le_bytes());
    h.update(raw);
}

/// Reads the header from the first bytes of an archive.
pub(crate) fn read_header(head: &[u8]) -> Result<Header> {
    let Some(bytes) = head.get(..HEADER_LEN) else {
        return Err(Error::Truncated {
            need: HEADER_LEN as u64,
            have: head.len() as u64,
        });
    };
    let h: Header = bytemuck::pod_read_unaligned(bytes);
    if h.magic != MAGIC {
        return Err(Error::NotArchive);
    }
    if h.version != FORMAT_VERSION {
        return Err(Error::Version {
            found: h.version,
            expected: FORMAT_VERSION,
        });
    }
    if h.index_len == 0
        || !u64::from(h.index_len).is_multiple_of(PAGE)
        || !h.file_len.is_multiple_of(PAGE)
        || h.file_len < PAGE + u64::from(h.index_len)
        || h.mount_offset > h.index_len
    {
        return Err(Error::Malformed("index or file length"));
    }
    // Blobs start on chunks of the Metal IO file and its hash follows the last.
    let metal_io = match h.metal_io_method {
        0 => h.metal_io_len == 0,
        m => {
            MetalIoMethod::from_code(m - 1).is_some()
                && h.metal_io_len % u64::from(METAL_IO_CHUNK) == METAL_IO_HASH_LEN
        }
    };
    if !metal_io {
        return Err(Error::Malformed("Metal IO file"));
    }
    Ok(h)
}

/// Bytes of the hash that ends a Metal IO file.
pub(crate) const METAL_IO_HASH_LEN: u64 = 32;

/// Checks the table of contents against its header and returns its layout. `toc` starts with the
/// header's copy and may go on past the table.
pub(crate) fn validate(h: &Header, toc: &[u8]) -> Result<Layout> {
    let l = Layout::of(h);
    if l.mount != h.mount_offset as usize || l.index_len != h.index_len as usize {
        return Err(Error::CorruptToc);
    }
    if toc.len() < l.mount {
        return Err(Error::Truncated {
            need: l.mount as u64,
            have: toc.len() as u64,
        });
    }
    if Hash32::of(&toc[HEADER_LEN..l.mount]) != h.toc_hash {
        return Err(Error::CorruptToc);
    }
    let entries: &[Entry] = bytemuck::cast_slice(&toc[l.entries..l.blobs]);
    let blobs: &[Blob] = bytemuck::cast_slice(&toc[l.blobs..l.chunks]);
    let chunks: &[Chunk] = bytemuck::cast_slice(&toc[l.chunks..l.names]);
    let names = std::str::from_utf8(&toc[l.names..l.names + h.names_len as usize])
        .map_err(|_| Error::Malformed("name table is not UTF-8"))?;

    if !entries.windows(2).all(|w| w[0].id < w[1].id) {
        return Err(Error::Malformed("entries not sorted by id"));
    }
    for e in entries {
        let end = u64::from(e.first_blob) + u64::from(e.blob_count);
        if end > blobs.len() as u64 {
            return Err(Error::Malformed("entry blob range"));
        }
        let (o, n) = (e.name.offset as usize, e.name.len as usize);
        if names.get(o..o + n).is_none() {
            return Err(Error::Malformed("entry name"));
        }
    }
    let mount = h.index_offset() + u64::from(h.mount_offset);
    let mount = mount..mount + u64::from(h.mount_len);
    for b in blobs {
        let first = b.first_chunk as usize;
        let Some(cs) = chunks.get(first..first + usize::from(b.chunk_count)) else {
            return Err(Error::Malformed("blob chunk range"));
        };
        if b.chunk_count == 0
            || Codec::from_code(b.codec & 0xF).is_none()
            || Filter::from_code(b.codec >> 4).is_none()
            || b.flags & !(Blob::MOUNT | Blob::CPU) != 0
        {
            return Err(Error::Malformed("blob record"));
        }
        let c = u64::from(b.chunk_raw_len());
        let n = u64::from(b.chunk_count);
        if n > 1 && (n - 1) * c >= u64::from(b.raw_len) {
            return Err(Error::Malformed("blob chunk count"));
        }
        if cs.iter().map(|c| u64::from(c.stored_len)).sum::<u64>() != u64::from(b.stored_len) {
            return Err(Error::Malformed("chunk lengths do not sum to the blob"));
        }
        if b.codec() == Codec::GDeflate {
            if cs.iter().any(|c| !c.stored_len.is_multiple_of(4)) {
                return Err(Error::Malformed(
                    "GDeflate chunk length not a multiple of 4",
                ));
            }
            if b.chunk_raw_len() > GDEFLATE_PAGE || !b.filter().gpu_undoes() || b.is_mount() {
                return Err(Error::Malformed(
                    "GDeflate blob with a filter the GPU can't undo, in the mount section or over \
                     64 KiB chunks",
                ));
            }
        }
        // Stored as they decode, every chunk is its decoded length, and every chunk but the
        // last a whole number of pages, so each starts on a page and reads straight into
        // its destination. A Metal IO blob's chunks are its chunks in the Metal IO file.
        let as_decoded =
            b.filter() == Filter::None && matches!(b.codec(), Codec::None | Codec::MetalIo);
        if as_decoded
            && ((n > 1 && !c.is_multiple_of(PAGE))
                || (0..).zip(cs).any(|(i, ch)| ch.stored_len != b.chunk_len(i)))
        {
            return Err(Error::Malformed("chunks of a blob stored as it decodes"));
        }
        let end = b.offset + u64::from(b.stored_len);
        let placed = if b.codec() == Codec::MetalIo {
            // The file's chunks decode alone, and a blob starts on one.
            b.filter() == Filter::None
                && !b.is_mount()
                && !b.is_cpu()
                && b.offset.is_multiple_of(u64::from(METAL_IO_CHUNK))
                && end + METAL_IO_HASH_LEN <= h.metal_io_len
        } else if b.is_mount() {
            b.offset >= mount.start && end <= mount.end
        } else {
            let payload = h.payload();
            b.offset.is_multiple_of(PAGE) && b.offset >= payload.start && end <= payload.end
        };
        if !placed {
            return Err(Error::Malformed("blob outside its section"));
        }
    }
    Ok(l)
}
