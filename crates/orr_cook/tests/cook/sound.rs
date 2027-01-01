//! Sound files as entries of the sound class.

use std::io::Read;

use flac_codec::byteorder::LittleEndian;
use flac_codec::decode::FlacByteReader;
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source};
use orr_pack::{Archive, AssetId, Class, Target};

use crate::common::{fresh, ramp, wav};

/// The bytes a file cooks to, or why it is refused.
fn cooked(name: &str, file: &[u8]) -> Result<Vec<u8>, String> {
    let path = fresh(format!("sound-{name}")).join(name);
    std::fs::write(&path, file).unwrap();
    let source = Source::Sound { path };
    let asset = AssetSpec {
        name: "s".into(),
        source,
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, vec![asset])],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).map_err(|e| e.to_string())?;
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    let e = a.find(AssetId::from_name("s")).unwrap();
    assert_eq!(Class::from_u16(e.class), Some(Class::Sound));
    let b = &a.blobs(e)[0];
    // Stored without compression, for a decoder to stream.
    assert_eq!(b.raw_len, b.stored_len);
    let mut out = vec![0; b.raw_len as usize];
    a.read(b, &mut out).unwrap();
    Ok(out)
}

/// An AIFF file of 16-bit mono samples, given as little-endian bytes.
fn aiff(samples: &[u8]) -> Vec<u8> {
    let mut common = vec![0, 1];
    common.extend((samples.len() as u32 / 2).to_be_bytes());
    // 16 bits at 48 kHz, as an 80-bit float.
    common.extend([0, 16, 0x40, 0x0E, 0xBB, 0x80, 0, 0, 0, 0, 0, 0]);
    let mut data = vec![0; 8];
    data.extend(samples.chunks(2).flat_map(|s| [s[1], s[0]]));
    let mut body = b"AIFF".to_vec();
    for (name, chunk) in [(b"COMM", common), (b"SSND", data)] {
        body.extend(name);
        body.extend((chunk.len() as u32).to_be_bytes());
        body.extend(chunk);
    }
    [b"FORM", &(body.len() as u32).to_be_bytes()[..], &body].concat()
}

/// Samples of 16 and 24 bits come back from the FLAC a file is stored as, in less than it took.
#[test]
fn plain_recordings_store_as_flac_of_the_same_samples() {
    let pcm = ramp(8000);
    for (name, file) in [
        ("mono.wav", wav(16, 1, &pcm, b"")),
        ("stereo.wav", wav(16, 2, &pcm, b"")),
        ("deep.wav", wav(24, 1, &pcm[..15999], b"")),
        ("mono.aiff", aiff(&pcm)),
    ] {
        let flac = cooked(name, &file).unwrap();
        assert!(
            flac.starts_with(b"fLaC") && flac.len() < file.len(),
            "{name}"
        );
        let mut reader = FlacByteReader::endian(&flac[..], LittleEndian).unwrap();
        let mut back = Vec::new();
        reader.read_to_end(&mut back).unwrap();
        let want = if name == "deep.wav" {
            &pcm[..15999]
        } else {
            &pcm[..]
        };
        assert!(back == want, "{name}");
    }
}

/// A file that says more than FLAC can, or that is compressed, keeps its bytes.
#[test]
fn other_recordings_keep_their_bytes() {
    let mut looped = b"smpl".to_vec();
    looped.extend(60u32.to_le_bytes());
    looped.extend([0; 28]);
    looped.extend(1u32.to_le_bytes());
    looped.extend([0; 28]);
    let pcm = ramp(8000);
    for (name, file) in [
        ("looped.wav", wav(16, 1, &pcm, &looped)),
        ("byte.wav", wav(8, 1, &pcm, b"")),
        // Four channels of no stated speakers, as an ambisonic recording has.
        ("ambisonic.wav", wav(16, 4, &pcm, b"")),
        ("a.mp3", b"ID3\x04 and frames".to_vec()),
    ] {
        assert!(cooked(name, &file).unwrap() == file, "{name}");
    }
    for (name, file, says) in [
        ("a.m4a", &b"\0\0\0\x20ftypM4A "[..], "M4A"),
        ("a.txt", b"hello", "no FLAC"),
    ] {
        let e = cooked(name, file).unwrap_err();
        assert!(e.contains(says), "{name}: {e}");
    }
}
