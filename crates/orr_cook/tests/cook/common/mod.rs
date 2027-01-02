//! Fixtures shared by the cook tests.

pub(crate) mod assembly;
pub(crate) mod dag;
pub(crate) mod float_ktx2;
pub(crate) mod glb;
pub(crate) mod skinned;
pub(crate) mod splats;
pub(crate) mod tagged;
pub(crate) mod tangent_quads;
pub(crate) mod texels;

use std::path::{Path, PathBuf};

/// The directory for the tests' files: Bazel's for the test, or else Cargo's.
pub(crate) fn scratch() -> PathBuf {
    std::env::var_os("TEST_TMPDIR")
        .or_else(|| option_env!("CARGO_TARGET_TMPDIR").map(Into::into))
        .unwrap()
        .into()
}

/// An empty directory `name` in [`scratch`].
pub(crate) fn fresh(name: impl AsRef<Path>) -> PathBuf {
    let dir = scratch().join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A GLB with two sections (two quads, materials 0 and 1), written once per test process.
pub(crate) fn block_glb() -> PathBuf {
    static PATH: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    PATH.get_or_init(write_block_glb).clone()
}

fn write_block_glb() -> PathBuf {
    let path = scratch().join("block.glb");
    let pos: [[f32; 3]; 8] = [
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [0.0, 1.0, 1.0],
    ];
    let idx: [u32; 12] = [0, 1, 2, 0, 2, 3, 4, 6, 5, 4, 7, 6];
    let mut bin = Vec::new();
    bin.extend_from_slice(bytemuck::cast_slice(&pos));
    bin.extend_from_slice(bytemuck::cast_slice(&idx));
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"material":0}},{{"attributes":{{"POSITION":0}},"indices":2,"material":1}}]}}],
"materials":[{{}},{{"doubleSided":true}}],
"buffers":[{{"byteLength":{}}}],
"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":96}},{{"buffer":0,"byteOffset":96,"byteLength":48}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":8,"type":"VEC3","min":[0,0,0],"max":[1,1,1]}},
 {{"bufferView":1,"byteOffset":0,"componentType":5125,"count":6,"type":"SCALAR"}},
 {{"bufferView":1,"byteOffset":24,"componentType":5125,"count":6,"type":"SCALAR"}}]}}"#,
        bin.len()
    );
    let mut json = json.into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut glb = Vec::new();
    glb.extend_from_slice(b"glTF");
    glb.extend_from_slice(&2u32.to_le_bytes());
    glb.extend_from_slice(&((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
    glb.extend_from_slice(&(json.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"JSON");
    glb.extend_from_slice(&json);
    glb.extend_from_slice(&(bin.len() as u32).to_le_bytes());
    glb.extend_from_slice(b"BIN\0");
    glb.extend_from_slice(&bin);
    std::fs::write(&path, glb).unwrap();
    path
}

/// How many shape meshes `a` holds.
pub(crate) fn shape_count(a: &orr_pack::Archive) -> usize {
    let shape = |e: &&orr_pack::Entry| a.name(e).starts_with("shape/");
    a.entries().iter().filter(shape).count()
}

/// `n` 16-bit samples, little-endian, of a tone that grows.
pub(crate) fn ramp(n: usize) -> Vec<u8> {
    let sample = |i: usize| (i as f32 * 0.05).sin() * i as f32 / n as f32 * 30000.0;
    (0..n)
        .flat_map(|i| (sample(i) as i16).to_le_bytes())
        .collect()
}

/// A WAV file at 48 kHz of `samples`, with the chunks in `extra` after them.
pub(crate) fn wav(bits: u16, channels: u16, samples: &[u8], extra: &[u8]) -> Vec<u8> {
    let (rate, align) = (48000u32, channels * bits / 8);
    let mut body = b"WAVEfmt \x10\0\0\0\x01\0".to_vec();
    body.extend(channels.to_le_bytes());
    body.extend(rate.to_le_bytes());
    body.extend((rate * u32::from(align)).to_le_bytes());
    body.extend(align.to_le_bytes());
    body.extend(bits.to_le_bytes());
    body.extend(b"data");
    body.extend((samples.len() as u32).to_le_bytes());
    body.extend(samples);
    body.resize(body.len().next_multiple_of(2), 0);
    body.extend(extra);
    [b"RIFF", &(body.len() as u32).to_le_bytes()[..], &body].concat()
}
