#![allow(clippy::print_stdout)] // the test reports measured figures

//! Cooks neural texture sets, with the `ntc` feature, LibNTC and a CUDA device. Every glTF file
//! under `ORR_NTC_SET=<dir>` cooks them beside its BC textures: each set holds no more bytes than
//! the BC textures it stands in for, and each texture meets the PSNR floor.
//!
//! `ORR_NTC_SET=<dir> ORR_NTC_LIB=<path of libntc> bazelisk test --ntc //crates/orr_cook:neural_test`

use std::path::{Path, PathBuf};

use orr_cook::{
    ArchiveSpec, AssetSpec, GltfSettings, Manifest, NeuralSettings, Source, TextureRules,
};
use orr_pack::neural::NeuralInfo;
use orr_pack::texture::{TextureInfo, vk};
use orr_pack::{Archive, AssetId, Class, Target};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for e in std::fs::read_dir(dir).unwrap() {
        let p = e.unwrap().path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "gltf" || x == "glb") {
            out.push(p);
        }
    }
}

fn read_blob(a: &Archive, e: &orr_pack::Entry, i: usize) -> Vec<u8> {
    let b = &a.blobs(e)[i];
    let mut out = vec![0; b.raw_len as usize];
    a.read(b, &mut out).unwrap();
    out
}

#[test]
#[ignore = "needs LibNTC and a CUDA device: `bazelisk test --ntc //crates/orr_cook:neural_test`"]
fn neural_sets_meet_the_floor() {
    let dir = PathBuf::from(std::env::var_os("ORR_NTC_SET").expect("ORR_NTC_SET"));
    let mut paths = Vec::new();
    files(&dir, &mut paths);
    paths.sort();
    let floor = NeuralSettings::default().min_psnr;
    let mut sets = 0;
    for path in paths {
        let settings = GltfSettings {
            textures: TextureRules {
                neural: Some(NeuralSettings::default()),
                ..Default::default()
            },
            ..Default::default()
        };
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![AssetSpec {
                    name: "g".into(),
                    source: Source::Gltf {
                        path: path.clone(),
                        settings,
                    },
                }],
            )],
        };
        let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
        let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
        for r in cooked.report.assets.iter().flat_map(|a| &a.entries) {
            let Some(n) = &r.neural else { continue };
            sets += 1;
            println!(
                "{} {}: {:.2} bpp, {} bytes against {} BC, {:.1} dB over {} runs",
                path.display(),
                r.name,
                n.bits_per_pixel,
                n.bytes,
                n.bc_bytes,
                n.psnr,
                n.runs
            );
            for t in &n.textures {
                println!("  {} {:?}", t.name, t.psnr);
            }
            assert!(n.bytes <= n.bc_bytes, "{}: more bytes than BC", r.name);
            for t in &n.textures {
                assert!(
                    t.psnr.iter().all(|&p| p >= floor),
                    "{}: {} under {floor} dB: {:?}",
                    r.name,
                    t.name,
                    t.psnr
                );
            }
            let e = a.find(AssetId::from_name(&r.name)).unwrap();
            assert_eq!(e.class, Class::NeuralTextureSet as u16);
            let info = NeuralInfo::parse(&read_blob(&a, e, 0)).unwrap();
            assert_eq!(info.textures.len(), n.textures.len());
            let latents = a.find(info.header.latents).unwrap();
            let t = TextureInfo::parse(&read_blob(&a, latents, 0)).unwrap();
            assert_eq!(t.header.vk_format, vk::A4R4G4B4_UNORM_PACK16);
            assert_eq!(t.header.color_primaries(), None, "latents hold no color");
            assert_eq!(
                u32::from(t.header.layers) * 4,
                u32::from(info.header.latent_features)
            );
        }
    }
    assert!(sets > 0, "no neural sets cooked");
}
