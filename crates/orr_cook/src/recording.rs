//! The sound class: a sound file as an entry of [`orr_pack::sound`].
//!
//! The crate's docs say which files are stored as FLAC. It has no place for loops and other points
//! in time, and says which speakers its channels are for.

use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::path::PathBuf;

use flac_codec::byteorder::{BigEndian, Endianness, LittleEndian};
use flac_codec::encode::{FlacByteWriter, Options};
use openusd::ar::SharedBuffer;
use orr_pack::{ArchiveWriter, BlobIn, Codec, Hash32, sound};

use crate::state::read_checked;
use crate::{Error, Result};

/// Sound files to cook, by entry name.
pub(crate) type Recordings = BTreeMap<String, Recording>;

/// A sound file to cook.
pub(crate) enum Recording {
    /// A file, by its hash.
    File(PathBuf, Hash32),
    /// A file read already.
    Held(SharedBuffer),
}

impl Recording {
    /// Peak bytes of its cook: the file and its FLAC.
    pub(crate) fn working_set(&self) -> u64 {
        2 * match self {
            Self::File(path, _) => std::fs::metadata(path).map_or_default(|m| m.len()),
            Self::Held(bytes) => bytes.len() as u64,
        }
    }

    /// Writes entry `name`.
    pub(crate) fn cook(
        &self,
        w: &mut ArchiveWriter,
        name: &str,
        class: u16,
        key: Hash32,
    ) -> Result<()> {
        let read;
        let file: &[u8] = match self {
            Self::File(path, hash) => {
                read = read_checked(path, *hash)?;
                &read
            }
            Self::Held(bytes) => bytes,
        };
        let refused = |message| Error::Import {
            asset: name.into(),
            message,
        };
        let flac = smaller(file).map_err(refused)?;
        let blob = BlobIn {
            codec: Codec::None,
            ..BlobIn::new(flac.as_deref().unwrap_or(file))
        };
        w.add(name, class, sound::SCHEMA, key, &[blob])?;
        Ok(())
    }
}

/// What tells the kinds of sound files apart.
enum Kind {
    Wave,
    Aiff,
    /// Compressed already.
    Packed,
}

fn kind(file: &[u8]) -> Result<Kind, String> {
    let has = |at: usize, b: &[u8]| file.get(at..).is_some_and(|f| f.starts_with(b));
    // An Ogg page with one segment, as the first of a stream is, has its packet at byte 28.
    let ogg = |packet: &[u8]| has(0, b"OggS") && has(28, packet);
    // A frame's sync word, then its layer.
    let mpeg = |layer: u8| matches!(file, [0xFF, b, ..] if b & 0xE6 == 0xE0 | layer << 1);
    Ok(match () {
        () if has(0, b"RIFF") && has(8, b"WAVE") => Kind::Wave,
        () if has(0, b"FORM") && (has(8, b"AIFF") || has(8, b"AIFC")) => Kind::Aiff,
        () if has(0, b"fLaC") || has(0, b"ID3") || ogg(b"\x01vorbis") || mpeg(1) => Kind::Packed,
        () if has(4, b"ftyp") => return Err("an MPEG-4 sound file (M4A); WAV and FLAC are".into()),
        () if ogg(b"OpusHead") => return Err("an Ogg Opus sound file; Ogg Vorbis is".into()),
        () => return Err("no FLAC, WAV, AIFF, MP3 or Ogg Vorbis sound file".into()),
    })
}

/// Fails where the cook does not take `file`, saying what it is.
pub(crate) fn check(file: &[u8]) -> Result<(), String> {
    kind(file).map(drop)
}

/// The samples of a WAV or AIFF file.
struct Samples<'a> {
    /// Whole samples of every channel, `bits / 8` bytes each.
    bytes: &'a [u8],
    big_endian: bool,
    channels: u8,
    bits: u16,
    rate: u32,
}

/// The `WAVEFORMATEXTENSIBLE` speakers FLAC takes 1 to 8 channels for (RFC 9639, 9.1.3).
const SPEAKERS: [u32; 8] = [0x4, 0x3, 0x7, 0x33, 0x37, 0x3F, 0x70F, 0x63F];

/// `file` as FLAC, where that holds all it says in less.
fn smaller(file: &[u8]) -> Result<Option<Vec<u8>>, String> {
    let samples = match kind(file)? {
        Kind::Wave => wave(file)?,
        Kind::Aiff => aiff(file)?,
        Kind::Packed => None,
    };
    let Some(s) = samples else {
        return Ok(None);
    };
    let flac = match s.big_endian {
        true => encode::<BigEndian>(&s),
        false => encode::<LittleEndian>(&s),
    };
    let flac = flac.map_err(|e| format!("as FLAC: {e}"))?;
    Ok((flac.len() < file.len()).then_some(flac))
}

fn encode<E: Endianness>(s: &Samples<'_>) -> Result<Vec<u8>, flac_codec::Error> {
    let mut out = Cursor::new(Vec::new());
    let (bits, len) = (u32::from(s.bits), Some(s.bytes.len() as u64));
    let options = Options::best().no_padding();
    let mut w = FlacByteWriter::<_, E>::new(&mut out, options, s.rate, bits, s.channels, len)?;
    // The writer copies all it is given at once.
    for part in s.bytes.chunks(1 << 16) {
        w.write_all(part)?;
    }
    w.finalize()?;
    Ok(out.into_inner())
}

/// The chunks of a RIFF or IFF file, each its name and its bytes, as far as the file goes: a
/// program that could not go back to state a length leaves it too long.
fn chunks(file: &[u8], big_endian: bool) -> impl Iterator<Item = (&[u8; 4], &[u8])> {
    let mut rest = &file[12..];
    std::iter::from_fn(move || {
        let (name, after) = rest.split_first_chunk::<4>()?;
        let (len, body) = after.split_first_chunk::<4>()?;
        let len = match big_endian {
            true => u32::from_be_bytes(*len),
            false => u32::from_le_bytes(*len),
        } as usize;
        // Chunks start at even bytes.
        rest = body.get(len.next_multiple_of(2)..).unwrap_or_default();
        Some((name, &body[..len.min(body.len())]))
    })
}

/// The `N` bytes of `b` from `at` on, 0s past its end.
fn field<const N: usize>(b: &[u8], at: usize) -> [u8; N] {
    std::array::from_fn(|i| b.get(at + i).copied().unwrap_or_default())
}

/// The samples of `bits` in `bytes`, if FLAC takes them.
fn samples(
    bytes: &[u8],
    big_endian: bool,
    channels: u16,
    bits: u16,
    rate: u32,
) -> Option<Samples<'_>> {
    if !matches!(channels, 1..=8) || !matches!(bits, 16 | 24) || !(1..1 << 20).contains(&rate) {
        return None;
    }
    let frame = usize::from(channels * bits / 8);
    let bytes = &bytes[..bytes.len() / frame * frame];
    (!bytes.is_empty()).then_some(Samples {
        bytes,
        big_endian,
        channels: channels as u8,
        bits,
        rate,
    })
}

/// The samples of a WAV file that FLAC can stand in for.
fn wave(file: &[u8]) -> Result<Option<Samples<'_>>, String> {
    const PCM: u16 = 1;
    const EXTENSIBLE: u16 = 0xFFFE;
    let (mut format, mut data, mut marked) = (None, None, false);
    for (name, b) in chunks(file, false) {
        match name {
            b"fmt " => format = Some(b),
            b"data" => data = data.or(Some(b)),
            b"smpl" => marked |= u32::from_le_bytes(field(b, 28)) > 0,
            b"cue " => marked |= u32::from_le_bytes(field(b, 0)) > 0,
            _ => {}
        }
    }
    let (Some(f), Some(data)) = (format, data) else {
        return Err("a WAV file without its format or its samples".into());
    };
    let u16_at = |at| u16::from_le_bytes(field(f, at));
    let (channels, align, bits) = (u16_at(2), u16_at(12), u16_at(14));
    // The speakers its channels are for, 0 where it does not say.
    let speakers = match u16_at(0) {
        PCM => 0,
        EXTENSIBLE if u16_at(24) == PCM && u16_at(18) == bits => u32::from_le_bytes(field(f, 20)),
        _ => return Ok(None),
    };
    let usual = SPEAKERS.get(usize::from(channels).wrapping_sub(1)) == Some(&speakers);
    let whole = u32::from(align) * 8 == u32::from(channels) * u32::from(bits);
    if marked || !whole || !(usual || speakers == 0 && channels <= 2) {
        return Ok(None);
    }
    let rate = u32::from_le_bytes(field(f, 4));
    Ok(samples(data, false, channels, bits, rate))
}

/// The samples of an AIFF file that FLAC can stand in for.
fn aiff(file: &[u8]) -> Result<Option<Samples<'_>>, String> {
    let (mut common, mut data, mut marked) = (None, None, false);
    for (name, b) in chunks(file, true) {
        match name {
            b"COMM" => common = Some(b),
            b"SSND" => data = Some(b),
            b"MARK" => marked |= u16::from_be_bytes(field(b, 0)) > 0,
            _ => {}
        }
    }
    let (Some(c), Some(data)) = (common, data) else {
        return Err("an AIFF file without its format or its samples".into());
    };
    let u16_at = |at| u16::from_be_bytes(field(c, at));
    let (channels, bits) = (u16_at(0), u16_at(6));
    let little_endian = match &field(c, 18) {
        _ if &file[8..12] == b"AIFF" => false,
        b"NONE" => false,
        b"sowt" => true,
        _ => return Ok(None),
    };
    // An 80-bit float: 15 bits of exponent, then a mantissa with its first bit before the point.
    let mantissa = u64::from_be_bytes(field(c, 10));
    let rate = match 16383 + 63 - u32::from(u16_at(8) & 0x7FFF).min(16383 + 63) {
        shift @ 32..64 if mantissa.trailing_zeros() >= shift => (mantissa >> shift) as u32,
        _ => return Ok(None),
    };
    // More channels than two stand for other speakers than FLAC's.
    if marked || channels > 2 {
        return Ok(None);
    }
    let offset = u32::from_be_bytes(field(data, 0)) as usize;
    let data = data.get(8 + offset..).unwrap_or_default();
    Ok(samples(data, !little_endian, channels, bits, rate))
}
