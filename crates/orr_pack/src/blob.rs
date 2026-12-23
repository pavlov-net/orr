//! Little-endian POD tables inside class blobs.

use bytemuck::checked::CheckedBitPattern;
use bytemuck::{NoUninit, Pod};

use crate::{Error, Result, Span};

pub(crate) fn read<T: Pod>(b: &[u8], at: usize) -> Option<T> {
    b.get(at..at.checked_add(size_of::<T>())?)
        .map(bytemuck::pod_read_unaligned)
}

/// The bytes of table `s` of `T`.
pub(crate) fn records<T>(blob: &[u8], s: Span) -> Result<&[u8]> {
    let len = s.count as usize * size_of::<T>();
    let at = s.first as usize;
    at.checked_add(len)
        .and_then(|end| blob.get(at..end))
        .ok_or(Error::Malformed("table outside its blob"))
}

pub(crate) fn table<T: CheckedBitPattern>(blob: &[u8], s: Span) -> Result<Vec<T>> {
    records::<T>(blob, s)?
        .chunks_exact(size_of::<T>())
        .map(|r| {
            bytemuck::checked::try_pod_read_unaligned(r)
                .map_err(|_| Error::Malformed("table record out of range"))
        })
        .collect()
}

pub(crate) fn put_table<T: NoUninit>(out: &mut Vec<u8>, t: &[T]) -> Span {
    put_table_aligned(out, t, 4)
}

/// [`put_table`] for a table the GPU reads in units wider than a word.
pub(crate) fn put_table_aligned<T: NoUninit>(out: &mut Vec<u8>, t: &[T], align: usize) -> Span {
    out.resize(out.len().next_multiple_of(align), 0);
    let first = out.len() as u32;
    out.extend_from_slice(bytemuck::cast_slice(t));
    Span {
        first,
        count: t.len() as u32,
    }
}

/// Records `s` of `t`, `s.first` the first index.
pub(crate) fn span<T>(t: &[T], s: Span) -> Option<&[T]> {
    let at = s.first as usize;
    t.get(at..at.checked_add(s.count as usize)?)
}

/// [`span`] of a table whose blob is malformed where it holds no such records.
pub(crate) fn slice<T>(t: &[T], s: Span) -> Result<&[T]> {
    span(t, s).ok_or(Error::Malformed("index span outside its table"))
}

/// The indices at `s` of `t`, which ascend and name records of a table of `len`.
pub(crate) fn ascending(t: &[u32], s: Span, len: usize) -> Result<Vec<u32>> {
    let indices = slice(t, s)?;
    let held = indices.last().is_none_or(|&i| (i as usize) < len);
    if !held || !indices.is_sorted_by(|a, b| a < b) {
        return Err(Error::Malformed(
            "indices out of order or outside their table",
        ));
    }
    Ok(indices.to_vec())
}

/// Appends `items` to `table` and returns where they stand in it.
pub(crate) fn append<T>(table: &mut Vec<T>, items: impl IntoIterator<Item = T>) -> Span {
    let first = table.len();
    table.extend(items);
    Span {
        first: first as u32,
        count: (table.len() - first) as u32,
    }
}

/// The UTF-8 string at byte span `s` of `bytes`.
pub(crate) fn text(bytes: &[u8], s: Span) -> Option<&str> {
    std::str::from_utf8(span(bytes, s)?).ok()
}

/// The string at span `s` of the string table.
pub(crate) fn string(strings: &[u8], s: Span) -> Result<String> {
    text(strings, s)
        .map(str::to_owned)
        .ok_or(Error::Malformed("string outside its table"))
}

/// The string table being written, and the span of the string it added last.
#[derive(Default)]
pub(crate) struct Strings(Vec<u8>, Span);

impl Strings {
    /// A string added twice in a row is written once, as the records made of one source object
    /// name it.
    pub(crate) fn add(&mut self, s: &str) -> Span {
        if self.1.count as usize == s.len() && self.0.ends_with(s.as_bytes()) {
            return self.1;
        }
        let first = self.0.len() as u32;
        self.0.extend_from_slice(s.as_bytes());
        self.1 = Span {
            first,
            count: s.len() as u32,
        };
        self.1
    }

    /// The table's bytes.
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }
}
