use std::fs::File;
use std::io;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use orr_io::{MetalIoFile, open_shared};

use crate::codec::decode_chunk;
use crate::format::{
    HEADER_LEN, Layout, METAL_IO_HASH_LEN, PAGE, hash_blob, read_header, validate,
};
use crate::{
    AssetId, Blob, Chunk, Class, Codec, Entry, Error, Hash32, Header, MetalIoLoad, Result,
    metal_io_path,
};

/// A 4096-byte-aligned file range covering stored bytes, for unbuffered reads. The stored bytes
/// start [`skip`](Self::skip) bytes into it, 0 for a payload blob, and for each chunk of a payload
/// blob stored without a codec or filter.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct StoredRange {
    /// Offset in the archive, a multiple of 4096.
    pub offset: u64,
    /// Length, a multiple of 4096.
    pub len: u32,
    /// Where the stored bytes start in the range.
    pub skip: u32,
}

/// Archive bytes with the alignment the tables need.
enum Bytes {
    Boxed(Box<[u8]>),
    Shared(Arc<[u8]>),
    Copied(Box<[u64]>, usize),
}

impl Bytes {
    fn boxed(b: Box<[u8]>) -> Self {
        if b.as_ptr().cast::<u64>().is_aligned() {
            Self::Boxed(b)
        } else {
            Self::copy(&b)
        }
    }

    fn shared(b: Arc<[u8]>) -> Self {
        if b.as_ptr().cast::<u64>().is_aligned() {
            Self::Shared(b)
        } else {
            Self::copy(&b)
        }
    }

    fn copy(b: &[u8]) -> Self {
        let mut words = vec![0u64; b.len().div_ceil(8)].into_boxed_slice();
        bytemuck::cast_slice_mut::<u64, u8>(&mut words)[..b.len()].copy_from_slice(b);
        Self::Copied(words, b.len())
    }

    fn get(&self) -> &[u8] {
        match self {
            Self::Boxed(b) => b,
            Self::Shared(b) => b,
            Self::Copied(w, n) => &bytemuck::cast_slice(w)[..*n],
        }
    }
}

/// An open archive: the whole archive in memory, or its table of contents and the open file, from
/// which blobs are read. `Send + Sync`; every read takes `&self`.
pub struct Archive {
    /// The header's copy and the table of contents, or the whole archive in memory.
    bytes: Bytes,
    /// Where the header's copy starts in `bytes`.
    index_at: usize,
    file: Option<(File, PathBuf)>,
    header: Header,
    layout: Layout,
    /// The Metal IO file of an archive that has one, or why it can't be read here.
    metal_io: Option<Result<MetalIoFile, String>>,
}

impl Archive {
    /// Bytes to read first: enough to find the table of contents.
    pub const HEAD_LEN: usize = 4096;

    /// Where the header's copy and the table of contents lie, from the first
    /// [`Archive::HEAD_LEN`] bytes, or fewer if the archive is shorter.
    pub fn toc_range(head: &[u8]) -> Result<StoredRange> {
        let h = read_header(head)?;
        Ok(StoredRange {
            offset: h.index_offset(),
            len: h.mount_offset.next_multiple_of(PAGE as u32),
            skip: 0,
        })
    }

    /// A file archive from a handle the caller opened with read and delete sharing, and the
    /// bytes of its [`Archive::toc_range`]: the archive stays the file that handle names even
    /// after another file is renamed over `path`.
    pub fn from_file(file: File, path: &Path, toc: Box<[u8]>) -> Result<Archive> {
        let header = read_header(&toc)?;
        let len = file.metadata()?.len();
        if len < header.file_len {
            return Err(Error::Truncated {
                need: header.file_len,
                have: len,
            });
        }
        let layout = validate(&header, &toc)?;
        let metal_io = open_metal_io(&header, path)?;
        Ok(Self {
            bytes: Bytes::boxed(toc),
            index_at: 0,
            file: Some((file, path.to_owned())),
            header,
            layout,
            metal_io,
        })
    }

    /// An archive held entirely in memory; reads never do IO.
    pub fn from_memory(bytes: Arc<[u8]>) -> Result<Archive> {
        let header = read_header(&bytes)?;
        if (bytes.len() as u64) < header.file_len {
            return Err(Error::Truncated {
                need: header.file_len,
                have: bytes.len() as u64,
            });
        }
        let bytes = Bytes::shared(bytes);
        let index_at = header.index_offset() as usize;
        let index = &bytes.get()[index_at..header.file_len as usize];
        // File readers take the copy, so the two must agree for both to read the same archive.
        if index[..HEADER_LEN] != bytes.get()[..HEADER_LEN] {
            return Err(Error::CorruptToc);
        }
        let layout = validate(&header, index)?;
        let metal_io = header
            .metal_io()
            .map(|_| Err("an archive in memory has no Metal IO file".into()));
        Ok(Self {
            bytes,
            index_at,
            file: None,
            header,
            layout,
            metal_io,
        })
    }

    /// Opens a file archive with two positioned reads: the head, then the table of contents.
    pub fn open(path: &Path) -> Result<Archive> {
        let file = open_shared(path)?;
        let mut head = vec![0; Self::HEAD_LEN];
        let n = orr_io::read_at(&file, 0, &mut head)?;
        let range = Self::toc_range(&head[..n])?;
        let mut toc = vec![0; range.len as usize].into_boxed_slice();
        read_exact(&file, range.offset, &mut toc)?;
        Self::from_file(file, path, toc)
    }

    /// The archive's header.
    pub fn header(&self) -> &Header {
        &self.header
    }

    /// Every entry, sorted by id.
    pub fn entries(&self) -> &[Entry] {
        let l = self.layout;
        bytemuck::cast_slice(&self.toc()[l.entries..l.blobs])
    }

    /// The header's copy and the table of contents, from which [`Layout`] counts.
    fn toc(&self) -> &[u8] {
        &self.bytes.get()[self.index_at..self.index_at + self.layout.mount]
    }

    /// The entry with `id`, if the archive has one.
    pub fn find(&self, id: AssetId) -> Option<&Entry> {
        let entries = self.entries();
        entries
            .binary_search_by_key(&id, |e| e.id)
            .ok()
            .map(|i| &entries[i])
    }

    /// The entry for `id`, checked to be of `class` at `schema`.
    pub fn expect(&self, id: AssetId, class: u16, schema: u16) -> Result<&Entry> {
        let e = self.find(id).ok_or(Error::Missing(id))?;
        if e.class != class {
            return Err(Error::Class {
                name: self.name(e).into(),
                found: e.class,
                expected: class,
            });
        }
        if e.schema != schema {
            return Err(Error::Schema {
                name: self.name(e).into(),
                found: e.schema,
                expected: schema,
            });
        }
        Ok(e)
    }

    /// The blobs of `e`, in order.
    pub fn blobs(&self, e: &Entry) -> &[Blob] {
        let l = self.layout;
        let all: &[Blob] = bytemuck::cast_slice(&self.toc()[l.blobs..l.chunks]);
        &all[e.first_blob as usize..(e.first_blob + e.blob_count) as usize]
    }

    /// The chunks of `b`, in order.
    pub fn chunks(&self, b: &Blob) -> &[Chunk] {
        let l = self.layout;
        let all: &[Chunk] = bytemuck::cast_slice(&self.toc()[l.chunks..l.names]);
        &all[b.first_chunk as usize..b.first_chunk as usize + usize::from(b.chunk_count)]
    }

    /// The logical name of `e`.
    pub fn name(&self, e: &Entry) -> &str {
        let l = self.layout;
        let o = l.names + e.name.offset as usize;
        // The name table was checked to be UTF-8 and every name to lie on char boundaries.
        std::str::from_utf8(&self.toc()[o..o + e.name.len as usize]).unwrap_or_default()
    }

    /// Archive offset and stored length of the whole blob or of one chunk.
    fn span(&self, b: &Blob, chunk: Option<u32>) -> (u64, u32) {
        match chunk {
            None => (b.offset, b.stored_len),
            Some(i) => {
                let cs = &self.chunks(b)[..=i as usize];
                let before: u64 = cs[..i as usize]
                    .iter()
                    .map(|c| u64::from(c.stored_len))
                    .sum();
                (b.offset + before, cs[i as usize].stored_len)
            }
        }
    }

    /// Offset in the archive's Metal IO file ([`metal_io_path`]) of the decoded bytes of a
    /// [`Codec::MetalIo`] blob or one chunk, for loads through a handle of the caller's own;
    /// `None` for other codecs. Panics if `chunk` is not below `b.chunk_count`.
    pub fn metal_io_offset(&self, b: &Blob, chunk: Option<u32>) -> Option<u64> {
        (b.codec() == Codec::MetalIo).then(|| self.span(b, chunk).0)
    }

    /// The 4096-byte-aligned range covering the stored bytes of a blob or one chunk. Panics if
    /// `chunk` is not below `b.chunk_count`. A [`Codec::MetalIo`] blob has none in the archive:
    /// [`Self::load_metal_io`] loads it.
    pub fn stored_range(&self, b: &Blob, chunk: Option<u32>) -> StoredRange {
        let (offset, len) = self.span(b, chunk);
        let start = offset / PAGE * PAGE;
        let end = (offset + u64::from(len)).next_multiple_of(PAGE);
        StoredRange {
            offset: start,
            len: (end - start) as u32,
            skip: (offset - start) as u32,
        }
    }

    /// Stored bytes in place, for memory archives; `None` for file archives. Panics if `chunk` is
    /// not below `b.chunk_count`.
    pub fn stored(&self, b: &Blob, chunk: Option<u32>) -> Option<&[u8]> {
        if self.file.is_some() || b.codec() == Codec::MetalIo {
            return None;
        }
        let (offset, len) = self.span(b, chunk);
        Some(&self.bytes.get()[offset as usize..][..len as usize])
    }

    /// Decodes stored bytes the caller already has. `stored` starts at the stored bytes of the
    /// blob or chunk and may run past them. `dst` holds exactly the decoded length:
    /// `b.raw_len` for the whole blob, `b.chunk_len(i)` for chunk `i`.
    pub fn decode(
        &self,
        b: &Blob,
        chunk: Option<u32>,
        stored: &[u8],
        dst: &mut [u8],
    ) -> Result<()> {
        check_chunk(b, chunk)?;
        let (codec, filter) = (b.codec(), b.filter());
        if codec == Codec::MetalIo {
            return Err(Error::MetalIo(
                "a blob in the Metal IO file has no stored bytes to decode".into(),
            ));
        }
        let (_, len) = self.span(b, chunk);
        let stored = stored.get(..len as usize).ok_or(Error::BufferSize {
            need: len as usize,
            have: stored.len(),
        })?;
        match chunk {
            Some(i) => {
                check_len(dst, b.chunk_len(i) as usize)?;
                decode_chunk(codec, filter, stored, dst)
            }
            None => {
                check_len(dst, b.raw_len as usize)?;
                let (mut src, mut out) = (0, 0);
                for (i, c) in (0..).zip(self.chunks(b)) {
                    let (n, m) = (c.stored_len as usize, b.chunk_len(i) as usize);
                    let (s, d) = (&stored[src..src + n], &mut dst[out..out + m]);
                    decode_chunk(codec, filter, s, d)?;
                    src += n;
                    out += m;
                }
                Ok(())
            }
        }
    }

    /// Reads and decodes a whole blob into `dst` (`b.raw_len` bytes). Positioned reads on a
    /// file archive, none for memory archives.
    pub fn read(&self, b: &Blob, dst: &mut [u8]) -> Result<()> {
        self.read_part(b, None, dst)
    }

    /// Reads and decodes chunk `chunk` into `dst` (`b.chunk_len(chunk)` bytes).
    pub fn read_chunk(&self, b: &Blob, chunk: u32, dst: &mut [u8]) -> Result<()> {
        check_chunk(b, Some(chunk))?;
        self.read_part(b, Some(chunk), dst)
    }

    fn read_part(&self, b: &Blob, chunk: Option<u32>, dst: &mut [u8]) -> Result<()> {
        if b.codec() == Codec::MetalIo {
            let (offset, len) = self.span(b, chunk);
            check_len(dst, len as usize)?;
            return Ok(self.metal_io_file()?.read(offset, dst)?);
        }
        if let Some(s) = self.stored(b, chunk) {
            return self.decode(b, chunk, s, dst);
        }
        let (offset, len) = self.span(b, chunk);
        let mut stored = vec![0; len as usize];
        self.read_file(offset, &mut stored)?;
        self.decode(b, chunk, &stored, dst)
    }

    /// Loads the decoded bytes of [`Codec::MetalIo`] blob `b`, or of its chunk `chunk`, to
    /// `dst` through the archive's Metal IO file, and calls `done` once they have landed, or
    /// with why they didn't, on a thread of Metal's.
    ///
    /// # Safety
    ///
    /// `dst` holds the decoded length (`b.raw_len`, or `b.chunk_len(chunk)`), which stays
    /// valid, and which nothing else reads or writes, until `done` is called.
    pub unsafe fn load_metal_io(
        &self,
        b: &Blob,
        chunk: Option<u32>,
        dst: NonNull<u8>,
        done: MetalIoLoad,
    ) {
        if b.codec() != Codec::MetalIo || check_chunk(b, chunk).is_err() {
            done(Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "not a Metal IO blob or chunk",
            )));
            return;
        }
        let (offset, len) = self.span(b, chunk);
        match self.metal_io_file() {
            // SAFETY: the caller's contract, for the decoded length `len`.
            Ok(f) => unsafe { f.load(offset, dst, len as usize, done) },
            Err(e) => done(Err(io::Error::other(e.to_string()))),
        }
    }

    /// The archive's open Metal IO file.
    fn metal_io_file(&self) -> Result<&MetalIoFile> {
        match &self.metal_io {
            Some(Ok(f)) => Ok(f),
            Some(Err(e)) => Err(Error::MetalIo(e.clone())),
            None => Err(Error::Malformed("a Metal IO blob without a Metal IO file")),
        }
    }

    /// Reads the stored bytes of a blob as they are (`b.stored_len` bytes). A
    /// [`Codec::MetalIo`] blob has none in the archive.
    pub fn read_stored(&self, b: &Blob, dst: &mut [u8]) -> Result<()> {
        check_len(dst, b.stored_len as usize)?;
        self.read_stored_at(b, 0, dst)
    }

    /// Reads `dst.len()` of the stored bytes of a blob as they are, from `start` on.
    pub fn read_stored_at(&self, b: &Blob, start: u32, dst: &mut [u8]) -> Result<()> {
        if b.codec() == Codec::MetalIo {
            return Err(Error::MetalIo(
                "a blob in the Metal IO file has no stored bytes in the archive".into(),
            ));
        }
        let end = u64::from(start) + dst.len() as u64;
        if end > u64::from(b.stored_len) {
            return Err(Error::BufferSize {
                need: b.stored_len.saturating_sub(start) as usize,
                have: dst.len(),
            });
        }
        match self.stored(b, None) {
            Some(s) => dst.copy_from_slice(&s[start as usize..end as usize]),
            None => self.read_file(b.offset + u64::from(start), dst)?,
        }
        Ok(())
    }

    fn read_file(&self, offset: u64, dst: &mut [u8]) -> Result<()> {
        let (file, _) = self.file.as_ref().expect("memory archives read in place");
        read_exact(file, offset, dst)
    }

    /// Decodes every blob of `e`, checks its content hash, and checks its schema when this
    /// crate defines the class.
    pub fn verify(&self, e: &Entry) -> Result<()> {
        if let Some(expected) = Class::from_u16(e.class).and_then(Class::schema)
            && e.schema != expected
        {
            return Err(Error::Schema {
                name: self.name(e).into(),
                found: e.schema,
                expected,
            });
        }
        let mut hasher = blake3::Hasher::new();
        let mut raw = Vec::new();
        for b in self.blobs(e) {
            raw.resize(b.raw_len as usize, 0);
            self.read_part(b, None, &mut raw)?;
            hash_blob(&mut hasher, &raw);
        }
        if Hash32::finish(&hasher) != e.content_hash {
            return Err(Error::ContentHash {
                name: self.name(e).into(),
            });
        }
        Ok(())
    }
}

/// The Metal IO file beside the archive at `path`, when its header names one: open, and checked
/// to end in the header's hash, so the two were written together. Where Metal IO files don't
/// open, the reason, which reads of its blobs return.
fn open_metal_io(h: &Header, path: &Path) -> Result<Option<Result<MetalIoFile, String>>> {
    let Some(method) = h.metal_io() else {
        return Ok(None);
    };
    let path = metal_io_path(path);
    let f = match MetalIoFile::open(&path, method) {
        Ok(f) => f,
        Err(e) if e.kind() == io::ErrorKind::Unsupported => return Ok(Some(Err(e.to_string()))),
        Err(e) => return Err(e.into()),
    };
    let mut hash = Hash32([0; 32]);
    f.read(h.metal_io_len - METAL_IO_HASH_LEN, &mut hash.0)?;
    if hash != h.metal_io_hash {
        return Err(Error::MetalIo(format!(
            "{} was not written with this archive",
            path.display()
        )));
    }
    Ok(Some(Ok(f)))
}

fn check_chunk(b: &Blob, chunk: Option<u32>) -> Result<()> {
    match chunk {
        Some(i) if i >= u32::from(b.chunk_count) => {
            Err(Error::InvalidBlob("chunk index out of range"))
        }
        _ => Ok(()),
    }
}

fn check_len(dst: &[u8], need: usize) -> Result<()> {
    if dst.len() == need {
        Ok(())
    } else {
        Err(Error::BufferSize {
            need,
            have: dst.len(),
        })
    }
}

fn read_exact(file: &File, offset: u64, buf: &mut [u8]) -> Result<()> {
    let n = orr_io::read_at(file, offset, buf)?;
    if n == buf.len() {
        Ok(())
    } else {
        Err(Error::Truncated {
            need: offset + buf.len() as u64,
            have: offset + n as u64,
        })
    }
}
