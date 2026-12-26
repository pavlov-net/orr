#![allow(clippy::print_stdout)] // the tests report measured figures

use crate::common::float_ktx2;
use crate::common::texels;

use std::f32::consts::{PI, TAU};
use std::path::Path;

use crate::common::fresh;
use float_ktx2::{float_ktx2, with_swizzle};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, DataFormat, GltfSettings, InputChannels, Manifest,
    MaterialPatch, PayloadCodec, Primaries, Quality, Source, TextureOverride, TextureRules,
    TextureSettings, Usage,
};
use orr_math::Vec3;
use orr_pack::material::{Material, slot};
use orr_pack::model::ModelInfo;
use orr_pack::texture::{FormatInfo, TextureInfo, octahedral, vk};
use orr_pack::{Archive, AssetId, BcLayout, Class, Codec, Filter, Target};
use texels::{decode, mips, read_blob, write_glb};

fn cook(assets: Vec<AssetSpec>) -> Archive {
    cook_at(assets, CookOptions::default().quality)
}

fn cook_at(assets: Vec<AssetSpec>, quality: Quality) -> Archive {
    cook_with(ArchiveSpec::new(Target::Memory, assets), quality)
}

/// A zstd archive, whose payload blobs keep their filters.
fn cook_zstd(assets: Vec<AssetSpec>) -> Archive {
    let spec = ArchiveSpec {
        codec: Some(PayloadCodec::Zstd),
        ..ArchiveSpec::new(Target::Memory, assets)
    };
    cook_with(spec, CookOptions::default().quality)
}

fn cook_with(spec: ArchiveSpec, quality: Quality) -> Archive {
    let cooked = orr_cook::cook(
        &Manifest {
            archives: vec![spec],
        },
        &CookOptions {
            quality,
            ..Default::default()
        },
    )
    .unwrap();
    Archive::from_memory(std::sync::Arc::clone(&cooked.memory[0])).unwrap()
}

fn texture(path: &Path, name: &str, settings: TextureSettings) -> AssetSpec {
    AssetSpec {
        name: name.into(),
        source: Source::Texture {
            path: path.into(),
            settings,
        },
    }
}

/// Cooks the GLB at `path` as asset `g`; the archive and its first material.
fn cook_glb_at(path: &Path, settings: GltfSettings, quality: Quality) -> (Archive, Material) {
    let a = cook_at(
        vec![AssetSpec {
            name: "g".into(),
            source: Source::Gltf {
                path: path.to_path_buf(),
                settings,
            },
        }],
        quality,
    );
    let e = a.find(AssetId::from_name("g/material/0")).unwrap();
    let m = Material::from_bytes(&read_blob(&a, e, 0)).unwrap();
    (a, m)
}

fn cook_glb(path: &Path, settings: GltfSettings) -> (Archive, Material) {
    cook_glb_at(path, settings, CookOptions::default().quality)
}

fn psnr(a: &[f32], b: &[f32]) -> f64 {
    let mse = a
        .iter()
        .zip(b)
        .map(|(x, y)| f64::from(x - y).powi(2))
        .sum::<f64>()
        / a.len() as f64;
    10.0 * (1.0 / mse).log10()
}

fn write_png(path: &Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) {
    let img = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba(f(x, y)));
    img.save(path).unwrap();
}

#[test]
fn bc7_mip0_keeps_the_source() {
    let d = fresh("bc7");
    let (w, h) = (300, 200);
    let px = |x: u32, y: u32| {
        let (fx, fy) = (x as f32 / w as f32, y as f32 / h as f32);
        [
            (255.0 * (0.5 + 0.5 * (fx * 9.0).sin())) as u8,
            (255.0 * fy) as u8,
            (255.0 * (0.5 + 0.5 * ((fx + fy) * 5.0).cos())) as u8,
            255,
        ]
    };
    let path = d.join("color.png");
    write_png(&path, w, h, px);
    let a = cook(vec![texture(&path, "color", TextureSettings::default())]);
    let (info, levels) = mips(&a, "color");
    let hd = info.header;
    assert_eq!(
        (hd.vk_format, hd.width, hd.height, hd.mip_count),
        (vk::BC7_SRGB, w, h, 9)
    );
    assert_eq!(hd.tail_first_mip, 0);
    assert!(hd.alpha_cutoff.is_nan());
    let got = decode(vk::BC7_SRGB, w, h, &levels[0][0]);
    let (mut src, mut dec) = (Vec::new(), Vec::new());
    for y in 0..h {
        for x in 0..w {
            let p = px(x, y);
            let g = got[(y * w + x) as usize];
            for c in 0..3 {
                src.push(f32::from(p[c]) / 255.0);
                dec.push(g[c]);
            }
        }
    }
    let db = psnr(&src, &dec);
    assert!(db > 40.0, "BC7 mip 0 PSNR {db:.1} dB");
}

/// Data textures keep one mip unless asked for more, at the size limit; a texture asked for
/// no mips keeps only its source's mip 0.
#[test]
fn textures_keep_the_mips_their_usage_or_settings_ask_for() {
    let d = fresh("mips");
    let (w, h) = (300, 200);
    let px = |x: u32, y: u32| [(x * 7) as u8, (y * 3) as u8, (x ^ y) as u8, (x + y) as u8];
    let path = d.join("data.png");
    write_png(&path, w, h, px);
    let (color, color_blocks) = ktx2(64, 64, ctt::Format::BC7_SRGB_BLOCK, |m, x, y| {
        [(x * 4) as u8, (y * 4) as u8, (m * 40) as u8, 255]
    });
    let color_path = d.join("color.ktx2");
    std::fs::write(&color_path, color).unwrap();
    let data = |max_size, mips| TextureSettings {
        usage: Usage::Data(DataFormat::Rgba8),
        max_size,
        mips,
        ..TextureSettings::default()
    };
    let a = cook(vec![
        texture(&path, "one", data(None, None)),
        texture(&path, "all", data(None, Some(true))),
        texture(&path, "small", data(Some(128), None)),
        texture(
            &color_path,
            "color",
            TextureSettings {
                mips: Some(false),
                ..TextureSettings::default()
            },
        ),
    ]);
    let (info, levels) = mips(&a, "one");
    assert_eq!(info.header.mip_count, 1);
    let texels: Vec<u8> = (0..w * h).flat_map(|i| px(i % w, i / w)).collect();
    assert_eq!(levels[0][0], texels);
    assert_eq!(mips(&a, "all").0.header.mip_count, 9);
    let small = mips(&a, "small").0.header;
    assert_eq!((small.width, small.height, small.mip_count), (75, 50, 1));
    let (info, levels) = mips(&a, "color");
    assert_eq!(info.header.mip_count, 1);
    assert_eq!(levels[0][0], color_blocks[0]);
}

#[test]
fn bc_split_keeps_the_blocks() {
    let d = fresh("bc-split");
    let path = d.join("noise.png");
    write_png(&path, 520, 260, |x, y| {
        let v = (x * 7 + y * 13) ^ (x * y);
        [v as u8, (v >> 3) as u8, (x + y) as u8, (v >> 5) as u8]
    });
    for (usage, layout) in [
        (Usage::ColorAlpha, BcLayout::Bc7),
        (Usage::Normal, BcLayout::Bc5),
        (Usage::Linear1, BcLayout::Bc4),
    ] {
        let a = cook_zstd(
            [None, Some(false), Some(true)]
                .into_iter()
                .enumerate()
                .map(|(i, bc_split)| {
                    let settings = TextureSettings {
                        usage,
                        bc_split,
                        ..TextureSettings::default()
                    };
                    texture(&path, &i.to_string(), settings)
                })
                .collect(),
        );
        let levels = ["0", "1", "2"].map(|n| mips(&a, n).1);
        assert!(
            levels[0] == levels[1] && levels[1] == levels[2],
            "{usage:?}"
        );
        for (n, filter) in [
            ("0", Filter::BcSplit(layout)),
            ("1", Filter::None),
            ("2", Filter::BcSplit(layout)),
        ] {
            let e = a.find(AssetId::from_name(n)).unwrap();
            let blobs = a.blobs(e);
            assert_eq!(blobs[0].filter(), Filter::None);
            assert!(
                blobs[1..]
                    .iter()
                    .all(|b| b.filter() == filter || b.codec() == Codec::None),
                "{usage:?} {n}"
            );
            assert_eq!(blobs[1].filter(), filter, "{usage:?} {n}");
        }
    }
}

/// A BC6H cube with every mip, written as KTX2, cooks to the same blocks.
#[test]
fn bc6h_cube_from_ktx2_round_trips() {
    let d = fresh("cube");
    let n = 384;
    let faces: Vec<Vec<u8>> = Vec::from_fn(6, |f| {
        (0..n * n)
            .flat_map(|i| {
                let (x, y) = ((i % n) as f32 / n as f32, (i / n) as f32 / n as f32);
                let v = (f as f32 + 1.0) * (1.0 + 8.0 * x * y);
                [v, v * 0.5 * (1.0 + y), 0.1 + x, 1.0]
            })
            .flat_map(f32::to_le_bytes)
            .collect()
    });
    let image = ctt::ImageRef {
        surfaces: faces
            .iter()
            .map(|f| {
                vec![ctt::SurfaceRef {
                    data: f,
                    width: n,
                    height: n,
                    depth: 1,
                    stride: n * 16,
                    slice_stride: 0,
                }]
            })
            .collect(),
        kind: ctt::TextureKind::Cubemap,
        desc: ctt::FormatDesc {
            format: ctt::Format::R32G32B32A32_SFLOAT,
            color_space: ctt::ColorSpace::Linear,
            alpha: ctt::AlphaMode::Opaque,
        },
    };
    let ktx = ctt::convert_and_encode(
        image,
        ctt::ConvertSettings {
            format: Some(ctt::TargetFormat::Compressed {
                format: ctt::Format::BC6H_UFLOAT_BLOCK,
                encoder: ctt::encoders::Encoder::Intel(Default::default()),
            }),
            quality: Quality::Fast,
            mipmap: true,
            ..Default::default()
        },
        ctt::Container::ktx2(),
    )
    .unwrap();
    let path = d.join("cube.ktx2");
    std::fs::write(&path, &ktx).unwrap();
    let src = ctt::input::decode_container(&ktx, Default::default())
        .unwrap()
        .unwrap();

    let a = cook(vec![texture(
        &path,
        "cube",
        TextureSettings {
            usage: Usage::Hdr,
            ..TextureSettings::default()
        },
    )]);
    let (info, levels) = mips(&a, "cube");
    let hd = info.header;
    assert_eq!(
        (
            hd.vk_format,
            hd.kind,
            hd.layers,
            hd.mip_count,
            hd.tail_first_mip
        ),
        (
            vk::BC6H_UFLOAT,
            orr_pack::texture::TextureHeader::CUBE,
            6,
            9,
            1
        )
    );
    for (face, mips) in src.surfaces.iter().enumerate() {
        for (m, s) in mips.iter().enumerate() {
            assert_eq!(levels[face][m], s.data, "face {face} mip {m}");
        }
    }
}

/// Equirectangular radiance: a sky gradient, a ground and a few soft features.
fn sky(dir: [f32; 3]) -> [f32; 3] {
    let up = dir[1];
    let base = if up > 0.0 {
        [0.3 + 0.7 * up, 0.5 + 0.8 * up, 1.0 + 1.5 * up]
    } else {
        [0.25, 0.2, 0.15]
    };
    let blob = |c: [f32; 3], k: f32, s: f32| {
        let d = Vec3::from(dir).dot(Vec3::from(c));
        s * (k * (d - 1.0)).exp()
    };
    let a = blob([0.6, 0.3, -0.74], 40.0, 3.0);
    let b = blob([-0.7, 0.1, 0.7], 15.0, 1.5);
    [base[0] + a, base[1] + a + b, base[2] + b]
}

fn equirect_dir(u: f32, v: f32) -> [f32; 3] {
    let (theta, phi) = (v * PI, u * TAU - PI);
    [
        theta.sin() * phi.sin(),
        theta.cos(),
        -theta.sin() * phi.cos(),
    ]
}

fn write_hdr(path: &Path, w: u32, h: u32, f: impl Fn(u32, u32) -> [f32; 3]) {
    let px: Vec<image::Rgb<f32>> = (0..w * h).map(|i| image::Rgb(f(i % w, i / w))).collect();
    let file = std::io::BufWriter::new(std::fs::File::create(path).unwrap());
    image::codecs::hdr::HdrEncoder::new(file)
        .encode(&px, w as usize, h as usize)
        .unwrap();
}

/// Bilinear sample of a decoded octahedral map along `d`, folding across the map's edges.
fn sample_octahedral(map: &[[f32; 4]], n: u32, d: [f32; 3]) -> [f32; 3] {
    let [s, t] = octahedral::from_dir(d);
    let (x, y) = (s * n as f32 - 0.5, t * n as f32 - 0.5);
    let (x0, y0) = (x.floor() as i64, y.floor() as i64);
    let (fx, fy) = (x - x0 as f32, y - y0 as f32);
    let n = i64::from(n);
    let at = |mut x: i64, mut y: i64| {
        if x < 0 {
            (x, y) = (0, n - 1 - y);
        } else if x >= n {
            (x, y) = (n - 1, n - 1 - y);
        }
        if y < 0 {
            (x, y) = (n - 1 - x, 0);
        } else if y >= n {
            (x, y) = (n - 1 - x, n - 1);
        }
        map[(y * n + x) as usize]
    };
    std::array::from_fn(|c| {
        let top = at(x0, y0)[c] * (1.0 - fx) + at(x0 + 1, y0)[c] * fx;
        let bot = at(x0, y0 + 1)[c] * (1.0 - fx) + at(x0 + 1, y0 + 1)[c] * fx;
        top * (1.0 - fy) + bot * fy
    })
}

/// PSNR of `x / (1 + x)` between a source equirect and the map resampled back, both at
/// $w \times w / 2$.
fn equirect_round_trip_psnr(
    src: impl Fn(f32, f32) -> [f32; 3],
    map: &[[f32; 4]],
    n: u32,
    w: u32,
) -> f64 {
    let h = w / 2;
    let (mut a, mut b) = (Vec::new(), Vec::new());
    let tm = |v: f32| v / (1.0 + v);
    for y in 0..h {
        for x in 0..w {
            let (u, v) = ((x as f32 + 0.5) / w as f32, (y as f32 + 0.5) / h as f32);
            let s = src(u, v);
            let m = sample_octahedral(map, n, equirect_dir(u, v));
            for c in 0..3 {
                a.push(tm(s[c]));
                b.push(tm(m[c]));
            }
        }
    }
    psnr(&a, &b)
}

#[test]
fn environment_map_resamples_back_to_the_source() {
    let d = fresh("env");
    let (w, h) = (2048, 1024);
    let n = 512;
    let path = d.join("sky.hdr");
    write_hdr(&path, w, h, |x, y| {
        sky(equirect_dir(
            (x as f32 + 0.5) / w as f32,
            (y as f32 + 0.5) / h as f32,
        ))
    });
    let a = cook(vec![texture(
        &path,
        "sky",
        TextureSettings {
            usage: Usage::Environment {
                light_threshold: None,
                max_lights: 4,
            },
            max_size: Some(n),
            ..TextureSettings::default()
        },
    )]);
    let (info, levels) = mips(&a, "sky");
    let hd = info.header;
    assert_eq!(
        (hd.vk_format, hd.width, hd.height, hd.mip_count),
        (vk::BC6H_UFLOAT, n, n, 10)
    );
    assert!(info.lights.is_empty());
    let map = decode(vk::BC6H_UFLOAT, n, n, &levels[0][0]);
    // The source at the map's resolution (n x n / 2 equirect texels hold about as many samples as
    // the n x n map).
    let db = equirect_round_trip_psnr(|u, v| sky(equirect_dir(u, v)), &map, n, n);
    println!("environment round trip: {db:.1} dB");
    assert!(db > 45.0, "round trip PSNR {db:.1} dB");
}

/// Each light holds its disc's energy, points at it and takes its radius: at the zenith, off
/// axis and on the horizon. The source's texel `a` and its bilinear read widen a disc of radius
/// `r` to $\sqrt{r^2 + a^2}$, under 0.5% at 11 texels; the bound leaves room for the texels at
/// its rim that fall under the threshold.
#[test]
fn environment_lights_keep_energy_direction_and_size() {
    let d = fresh("discs");
    let (w, h) = (2048, 1024);
    let radius = 2.0f32.to_radians();
    let discs = [
        ([0.0f32, 1.0, 0.0], [60000.0f32, 50000.0, 40000.0]),
        ([0.3, 0.8, -0.52], [40000.0, 36000.0, 30000.0]),
        ([-0.8, 0.0, 0.6], [20000.0, 18000.0, 15000.0]),
    ];
    let discs = discs.map(|(c, v)| (Vec3::from(c).normalize(), v));
    let sky = [0.4f32, 0.6, 1.0];
    let radiance = |dir: [f32; 3]| {
        let lit = discs
            .iter()
            .find(|(c, _)| Vec3::from(dir).dot(*c) >= radius.cos());
        lit.map_or(sky, |(_, e)| *e)
    };
    let path = d.join("discs.hdr");
    // Texels near a disc average 8x8 samples, so the source holds the discs' energy closely.
    let near = (radius + 4.0 * PI / h as f32).cos();
    let texel = |x: u32, y: u32| {
        let at =
            |i: f32, j: f32| equirect_dir((x as f32 + i) / w as f32, (y as f32 + j) / h as f32);
        let center = Vec3::from(at(0.5, 0.5));
        if discs.iter().all(|(c, _)| center.dot(*c) < near) {
            return sky;
        }
        let mut acc = [0.0f32; 3];
        for j in 0..8 {
            for i in 0..8 {
                let r = radiance(at((i as f32 + 0.5) / 8.0, (j as f32 + 0.5) / 8.0));
                for c in 0..3 {
                    acc[c] += r[c] / 64.0;
                }
            }
        }
        acc
    };
    let src: Vec<[f32; 3]> = (0..w * h).map(|i| texel(i % w, i / w)).collect();
    write_hdr(&path, w, h, |x, y| src[(y * w + x) as usize]);
    let n = 256;
    let a = cook(vec![texture(
        &path,
        "discs",
        TextureSettings {
            usage: Usage::Environment {
                light_threshold: Some(100.0),
                max_lights: 4,
            },
            max_size: Some(n),
            ..TextureSettings::default()
        },
    )]);
    let (info, levels) = mips(&a, "discs");
    assert_eq!(info.lights.len(), 3);
    let map = decode(vk::BC6H_UFLOAT, n, n, &levels[0][0]);

    // Energy: the source's radiance integral against the map's plus the lights'.
    let mut source = [0.0f64; 3];
    for y in 0..h {
        let theta = (f64::from(y) + 0.5) / f64::from(h) * std::f64::consts::PI;
        let sr = theta.sin()
            * (std::f64::consts::TAU / f64::from(w))
            * (std::f64::consts::PI / f64::from(h));
        for x in 0..w {
            for c in 0..3 {
                source[c] += f64::from(src[(y * w + x) as usize][c]) * sr;
            }
        }
    }
    let texel_sr = 4.0 * std::f64::consts::PI / f64::from(n * n);
    let mut cooked = [0.0f64; 3];
    for p in &map {
        for c in 0..3 {
            cooked[c] += f64::from(p[c]) * texel_sr;
        }
    }
    for l in &info.lights {
        for (c, e) in cooked.iter_mut().zip(l.illuminance) {
            *c += f64::from(e);
        }
    }
    for c in 0..3 {
        let rel = cooked[c] / source[c] - 1.0;
        println!(
            "channel {c}: map plus lights {:+.3}% of the source",
            rel * 100.0
        );
        assert!(
            rel.abs() < 0.01,
            "channel {c}: energy off by {:.3}%",
            rel * 100.0
        );
    }

    // Brightest first, each pointing at its disc within half a texel, with its energy and size.
    let half_texel = 0.5 * (4.0 * PI / (n * n) as f32).sqrt();
    for (l, (c, e)) in info.lights.iter().zip(&discs) {
        let d = l.direction_to_light;
        let cos = Vec3::from(d).dot(*c).min(1.0);
        assert!(
            cos.acos() <= half_texel,
            "light off its disc by {} rad",
            cos.acos()
        );
        let solid = TAU * (1.0 - radius.cos());
        let want = e[1] * solid;
        let size = l.angular_radius / radius;
        println!(
            "light at {c}: {:.4} of its disc's energy, {:.3} texels off, radius {size:.4} of the disc's",
            l.illuminance[1] / want,
            cos.acos() / (2.0 * half_texel),
        );
        assert!(
            (l.illuminance[1] / want - 1.0).abs() < 0.02,
            "light {} against disc {want}",
            l.illuminance[1]
        );
        assert!(
            (size - 1.0).abs() < 0.01,
            "radius {size} of the disc's at {c}"
        );
    }
}
fn png(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba(f(x, y)));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, image::ImageFormat::Png).unwrap();
    out.into_inner()
}

/// Resident bytes of a full mip chain.
fn chain_bytes(format: u32, w: u32, h: u32) -> u64 {
    let f = FormatInfo::of(format).unwrap();
    (0..orr_pack::texture::full_mip_count(w, h))
        .map(|m| {
            let [mw, mh] = orr_pack::texture::mip_size(w, h, m);
            f.mip_bytes(mw, mh) as u64
        })
        .sum()
}

/// A KTX2 of $w \times h$ RGBA8 texels `f(mip, x, y)` in `format` with every mip, and its mips
/// as blocks.
fn ktx2(
    w: u32,
    h: u32,
    format: ctt::Format,
    f: impl Fn(u32, u32, u32) -> [u8; 4],
) -> (Vec<u8>, Vec<Vec<u8>>) {
    let mips: Vec<([u32; 2], Vec<u8>)> = (0..orr_pack::texture::full_mip_count(w, h))
        .map(|m| {
            let [mw, mh] = orr_pack::texture::mip_size(w, h, m);
            let texels = (0..mw * mh).flat_map(|i| f(m, i % mw, i / mw)).collect();
            ([mw, mh], texels)
        })
        .collect();
    let srgb = format == ctt::Format::BC7_SRGB_BLOCK;
    let image = ctt::ImageRef {
        surfaces: vec![
            mips.iter()
                .map(|([mw, mh], texels)| ctt::SurfaceRef {
                    data: texels,
                    width: *mw,
                    height: *mh,
                    depth: 1,
                    stride: mw * 4,
                    slice_stride: 0,
                })
                .collect(),
        ],
        kind: ctt::TextureKind::Texture2D,
        desc: ctt::FormatDesc {
            format: if srgb {
                ctt::Format::R8G8B8A8_SRGB
            } else {
                ctt::Format::R8G8B8A8_UNORM
            },
            color_space: if srgb {
                ctt::ColorSpace::Srgb
            } else {
                ctt::ColorSpace::Linear
            },
            alpha: ctt::AlphaMode::Straight,
        },
    };
    let encoder = match format {
        _ if srgb => ctt::encoders::Encoder::Bc7enc(Default::default()),
        // The only encoder of the signed forms.
        ctt::Format::BC4_SNORM_BLOCK | ctt::Format::BC5_SNORM_BLOCK => {
            ctt::encoders::Encoder::Amd(Default::default())
        }
        _ => ctt::encoders::Encoder::Intel(Default::default()),
    };
    let bytes = ctt::convert_and_encode(
        image,
        ctt::ConvertSettings {
            format: Some(ctt::TargetFormat::Compressed { format, encoder }),
            quality: Quality::Fast,
            mipmap: false,
            ..Default::default()
        },
        ctt::Container::ktx2(),
    )
    .unwrap();
    let src = ctt::input::decode_container(&bytes, Default::default())
        .unwrap()
        .unwrap();
    let blocks = src.surfaces[0].iter().map(|s| s.data.to_vec()).collect();
    (bytes, blocks)
}

/// A map of mesh space directions stores each component on the codes where 0 and both ends are
/// exact: a file's flat texels, at 128 or 127 read as `2v - 1`, store as code 128 and read back
/// as 0.
#[test]
fn object_normal_maps_hold_zero_components_on_a_code() {
    let d = fresh("object-normal-codes");
    let n = 64;
    let tilted = [200u8, 90, 220];
    let file = png(n, n, |x, _| {
        let [r, g, b] = if x < n / 2 { [128, 127, 255] } else { tilted };
        [r, g, b, 255]
    });
    std::fs::write(d.join("o.png"), file).unwrap();
    let doc = d.join("m.mtlx");
    let body = r#"<?xml version="1.0"?>
<materialx version="1.38">
  <image name="i" type="vector3"><input name="file" type="filename" value="o.png"/></image>
  <normalmap name="n" type="vector3">
    <input name="in" type="vector3" nodename="i"/>
    <input name="space" type="string" value="object"/>
  </normalmap>
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="geometry_normal" type="vector3" nodename="n"/>
  </open_pbr_surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="S"/>
  </surfacematerial>
</materialx>
"#;
    std::fs::write(&doc, body).unwrap();
    let a = cook_at(
        vec![AssetSpec {
            name: "u".into(),
            source: Source::MaterialX {
                path: doc,
                material: "M".into(),
                textures: TextureRules::default(),
            },
        }],
        Quality::Fast,
    );
    let e = a.find(AssetId::from_name("u")).unwrap();
    let m = Material::from_bytes(&read_blob(&a, e, 0)).unwrap();
    let t = m.textures[slot::NORMAL].texture;
    let (info, levels) = mips(&a, a.name(a.find(t).unwrap()));
    assert_eq!(info.header.vk_format, vk::BC7_UNORM);
    let texels = decode(vk::BC7_UNORM, n, n, &levels[0][0]);
    let v = |t: [f32; 4]| [0, 1, 2].map(|c| orr_pack::texture::object_normal::decode(t[c]));
    for row in 0..n {
        let [x, y, z] = v(texels[(row * n + 4) as usize]);
        assert_eq!((x, y), (0.0, 0.0), "flat texel reads {x} {y} {z}");
        assert!((z - 1.0).abs() < 1e-6, "{z}");
    }
    // A tilted texel reads its own normal within the encoder's error.
    let want = Vec3::from(tilted.map(|c| 2.0 * f32::from(c) / 255.0 - 1.0)).normalize();
    let got = Vec3::from(v(texels[(8 * n + 48) as usize]));
    assert!(got.angle_between(want) < 0.02, "{got} against {want}");
}

/// BCn images that already hold what the material wants keep their blocks: every mip, or
/// at qualities that remake mips, mip 0 where the cook makes the other mips (Toksvig
/// roughness). Below those, a texture made from other channels of BCn images encodes the
/// images' own mips. An opaque material's base color keeps its alpha, which nothing reads
/// as opacity. Two-channel images hold roughness and metalness in red and green, and
/// overrides name other channels.
#[test]
fn bcn_material_textures_keep_their_blocks() {
    let d = fresh("bcn-pass");
    let n = 64;
    let wave =
        |x: u32, y: u32, k: u32| (128.0 + 100.0 * ((x * k + y * 3) as f32 * 0.21).sin()) as u8;
    // Alpha below mip 0 is not what filtering mip 0 gives.
    let (color, color_blocks) = ktx2(n, n, ctt::Format::BC7_SRGB_BLOCK, |m, x, y| {
        let a = if m == 0 { (2 * (x + y)) as u8 } else { 200 };
        [wave(x, y, 1), wave(x, y, 2), wave(x, y, 3), a]
    });
    // A normal map's blocks pass where they hold x and y as they are.
    let (normal, normal_blocks) = ktx2(n, n, ctt::Format::BC5_SNORM_BLOCK, |_, x, y| {
        [wave(x, y, 5), wave(y, x, 4), 255, 255]
    });
    let (rm, rm_blocks) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |_, x, y| {
        [wave(x, y, 2), wave(y, x, 7), 0, 255]
    });
    let (specular, specular_blocks) = ktx2(n, n, ctt::Format::BC4_UNORM_BLOCK, |_, x, y| {
        [wave(x, y, 6), 0, 0, 255]
    });
    // Constant metalness: roughness alone, a BC4 taken from the red half of the BC5.
    let (rough, rough_blocks) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |_, x, y| {
        [wave(x, y, 3), 0, 0, 255]
    });
    let path = d.join("bcn.glb");
    write_glb(
        &path,
        &[
            r#"{"pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":2}},
                "normalTexture":{"index":1}}"#
                .into(),
            r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":2}},
                "extensions":{"KHR_materials_specular":{"specularTexture":{"index":3}}}}"#
                .into(),
            r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":4}},
                "normalTexture":{"index":1}}"#
                .into(),
            r#"{"pbrMetallicRoughness":{"baseColorTexture":{"index":0}},"alphaMode":"MASK"}"#.into(),
        ],
        &[color, normal, rm, specular, rough],
    );
    // The specular image keeps its weight in red, not glTF's alpha.
    let overrides = vec![(
        "image 3".to_string(),
        TextureOverride {
            channels: InputChannels {
                specular: Some(0),
                ..InputChannels::default()
            },
            ..TextureOverride::default()
        },
    )];
    for quality in [Quality::Fast, Quality::Slow] {
        let remade = quality == Quality::Slow;
        let a = cook_at(
            vec![AssetSpec {
                name: "g".into(),
                source: Source::Gltf {
                    path: path.clone(),
                    settings: GltfSettings {
                        textures: TextureRules {
                            overrides: overrides.clone(),
                            ..TextureRules::default()
                        },
                        ..GltfSettings::default()
                    },
                },
            }],
            quality,
        );
        bcn_material_checks(
            &a,
            remade,
            [
                &color_blocks,
                &normal_blocks,
                &rm_blocks,
                &specular_blocks,
                &rough_blocks,
            ],
        );
    }
}

/// A `KTXswizzle` that moves stored channels into glTF's places keeps the blocks, and the
/// bindings read the stored channels: roughness in red and metalness in green under `1rg1`.
/// Mips made below a passed mip 0 read the channels as swizzled.
#[test]
fn swizzled_roughness_and_metalness_keep_their_blocks() {
    let d = fresh("bcn-swizzle");
    let n = 64;
    let (rough, metal) = (210u8, 50u8);
    let wobble = |x: u32| (x % 2 * 20) as u8;
    let (rm, rm_blocks) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |_, x, _| {
        [rough + wobble(x), metal + wobble(x), 0, 255]
    });
    // Constant metalness: roughness alone, a BC4 taken from the red half of the BC5.
    let (smooth, smooth_blocks) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |_, x, _| {
        [rough + wobble(x), metal, 0, 255]
    });
    let normal = png(n, n, |x, _| [118 + (x % 2 * 20) as u8, 128, 255, 255]);
    let path = d.join("swizzled.glb");
    write_glb(
        &path,
        &[
            r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":0}}}"#.into(),
            r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":1}}}"#.into(),
            r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":0}},
                "normalTexture":{"index":2}}"#
                .into(),
        ],
        &[
            with_swizzle(&rm, "1rg1"),
            with_swizzle(&smooth, "1rg1"),
            normal,
        ],
    );
    let cooked = |quality| {
        let a = cook_at(
            vec![AssetSpec {
                name: "g".into(),
                source: Source::Gltf {
                    path: path.clone(),
                    settings: GltfSettings::default(),
                },
            }],
            quality,
        );
        let material = |i: usize| {
            let e = a
                .find(AssetId::from_name(&format!("g/material/{i}")))
                .unwrap();
            Material::from_bytes(&read_blob(&a, e, 0)).unwrap()
        };
        let m = [0, 1, 2].map(material);
        (a, m)
    };
    let name = |a: &Archive, t: AssetId| a.name(a.find(t).unwrap()).to_string();

    let (a, [m0, m1, _]) = cooked(Quality::Fast);
    let (r, t) = (m0.textures[slot::ROUGHNESS], m0.textures[slot::METALNESS]);
    assert_eq!(r.texture, t.texture);
    assert_eq!((r.channels, t.channels), (0, 1));
    assert_eq!(mips(&a, &name(&a, r.texture)).1[0], rm_blocks);
    assert_eq!(m1.textures[slot::METALNESS].texture, AssetId::NONE);
    let (info, levels) = mips(&a, &name(&a, m1.textures[slot::ROUGHNESS].texture));
    assert_eq!(info.header.vk_format, vk::BC4_UNORM);
    let red: Vec<Vec<u8>> = smooth_blocks
        .iter()
        .map(|m| {
            m.as_chunks::<16>()
                .0
                .iter()
                .flat_map(|b| &b[..8])
                .copied()
                .collect()
        })
        .collect();
    assert_eq!(levels[0], red);

    // Toksvig roughness makes the mips below mip 0.
    let (a, [_, _, m2]) = cooked(Quality::Slow);
    let (r, t) = (m2.textures[slot::ROUGHNESS], m2.textures[slot::METALNESS]);
    assert_eq!(r.texture, t.texture);
    let (_, levels) = mips(&a, &name(&a, r.texture));
    assert_eq!(levels[0][0], rm_blocks[0]);
    let texels = decode(vk::BC5_UNORM, n / 2, n / 2, &levels[0][1]);
    let mean = |c: u8| texels.iter().map(|t| t[usize::from(c)]).sum::<f32>() / texels.len() as f32;
    let (got_rough, got_metal) = (mean(r.channels), mean(t.channels));
    let (rough, metal) = (f32::from(rough + 10) / 255.0, f32::from(metal + 10) / 255.0);
    assert!(got_rough >= rough - 0.05, "roughness {got_rough}");
    assert!((got_metal - metal).abs() < 0.05, "metalness {got_metal}");
}

/// Mips made below a passed mip 0 hold their channels where mip 0 does, which is where the
/// material's bindings read them.
#[test]
fn swapped_roughness_and_metalness_keep_their_channels_below_mip_0() {
    let d = fresh("bcn-swapped");
    let n = 64;
    let (metal, rough) = (50.0 / 255.0, 210.0 / 255.0);
    let (rm, _) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |_, x, _| {
        let wobble = (x % 2 * 20) as u8;
        [40 + wobble, 200 + wobble, 0, 255]
    });
    let normal = png(n, n, |x, _| [118 + (x % 2 * 20) as u8, 128, 255, 255]);
    let path = d.join("swapped.glb");
    write_glb(
        &path,
        &[
            r#"{"pbrMetallicRoughness":{"metallicRoughnessTexture":{"index":0}},
            "normalTexture":{"index":1}}"#
                .into(),
        ],
        &[rm, normal],
    );
    let channels = InputChannels {
        roughness: Some(1),
        metalness: Some(0),
        ..InputChannels::default()
    };
    let overrides = vec![(
        "image 0".to_string(),
        TextureOverride {
            channels,
            ..TextureOverride::default()
        },
    )];
    let settings = GltfSettings {
        textures: TextureRules {
            overrides,
            ..TextureRules::default()
        },
        ..GltfSettings::default()
    };
    let (a, m) = cook_glb_at(&path, settings, Quality::Slow);
    let (r, t) = (m.textures[slot::ROUGHNESS], m.textures[slot::METALNESS]);
    assert_eq!(r.texture, t.texture);
    let (_, levels) = mips(&a, a.name(a.find(r.texture).unwrap()));
    for (mip, size) in [(0, n), (1, n / 2)] {
        let texels = decode(vk::BC5_UNORM, size, size, &levels[0][mip]);
        let mean =
            |c: u8| texels.iter().map(|t| t[usize::from(c)]).sum::<f32>() / texels.len() as f32;
        let (got_rough, got_metal) = (mean(r.channels), mean(t.channels));
        assert!(
            got_rough >= rough - 0.05,
            "mip {mip}: roughness {got_rough}"
        );
        assert!(
            (got_metal - metal).abs() < 0.05,
            "mip {mip}: metalness {got_metal}"
        );
    }
}

#[test]
fn two_channel_normals_rebuild_z_when_they_are_reencoded() {
    let d = fresh("rg-normal");
    let n = 64;
    // Two halves tilted 45 degrees either way; the block format holds no z.
    let tilt = 0.5f32.sqrt();
    let (image, _) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |m, x, _| {
        let stored = if x << m < n / 2 { 1.0 } else { -1.0 } * tilt * 0.5 + 0.5;
        [(stored * 255.0).round() as u8, 128, 0, 255]
    });
    // Green 128 reads 1/255 at `2v - 1`, which stores as exactly 0.
    let x_of = |a: &Archive, name: &str| {
        let (info, levels) = mips(a, name);
        assert_eq!(info.header.vk_format, vk::BC5_SNORM);
        let [x, y, ..] = decode(vk::BC5_SNORM, n, n, &levels[0][0])[8 * n as usize + 8];
        assert_eq!(y, 0.0, "{name}");
        x
    };

    // A normal scale stops the blocks passing through, whichever path remakes them.
    let path = d.join("scaled.glb");
    write_glb(
        &path,
        &[r#"{"normalTexture":{"index":0,"scale":0.5}}"#.into()],
        std::slice::from_ref(&image),
    );
    let scaled = 0.5 / 1.25f32.sqrt();
    for quality in [Quality::Fast, Quality::Slow] {
        let (a, m) = cook_glb_at(&path, GltfSettings::default(), quality);
        let name = a.name(a.find(m.textures[slot::NORMAL].texture).unwrap());
        let x = x_of(&a, name);
        assert!((x - scaled).abs() < 0.02, "{quality:?}: {x}, not {scaled}");
    }

    let path = d.join("standalone.ktx2");
    std::fs::write(&path, &image).unwrap();
    let settings = TextureSettings {
        usage: Usage::Normal,
        atlas_grid: Some([2, 2]),
        ..TextureSettings::default()
    };
    let x = x_of(&cook(vec![texture(&path, "n", settings)]), "n");
    assert!((x - tilt).abs() < 0.02, "{x}, not {tilt}");
}

/// An 8-bit unsigned normal map read as `2c/255 - 1` stores code `c` at snorm code `c - 128`
/// from 128 up and `c - 127` below: both codes tools write for flat read exactly flat. Each
/// block holds one code per channel, which BC5 keeps.
#[test]
fn unsigned_normal_codes_store_on_the_snorm_codes_around_them() {
    let d = fresh("normal-codes");
    let n = 64u32;
    let code = |x: u32, y: u32| (x / 4 + 16 * (y / 4), 127 + (y / 4) % 2);
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R8G8_UNORM);
    let bytes = float_ktx2(n, n, format, false, |x, y| {
        let (cx, cy) = code(x, y);
        [cx as f32 / 255.0, cy as f32 / 255.0, 0.0, 1.0]
    });
    let check = |a: &Archive, name: &str| {
        let (info, levels) = mips(a, name);
        assert_eq!(info.header.vk_format, vk::BC5_SNORM);
        let texels = decode(vk::BC5_SNORM, n, n, &levels[0][0]);
        for (i, t) in texels.iter().enumerate() {
            let (cx, _) = code(i as u32 % n, i as u32 / n);
            let want = if cx >= 128 {
                cx as i32 - 128
            } else {
                cx as i32 - 127
            };
            assert_eq!((t[0] * 127.0).round() as i32, want, "{name}: code {cx}");
            assert_eq!(t[1], 0.0, "{name}: code {cx}");
        }
    };
    let path = d.join("codes.ktx2");
    std::fs::write(&path, &bytes).unwrap();
    let settings = TextureSettings {
        usage: Usage::Normal,
        ..TextureSettings::default()
    };
    check(&cook(vec![texture(&path, "n", settings)]), "n");
    let glb = d.join("codes.glb");
    write_glb(&glb, &[r#"{"normalTexture":{"index":0}}"#.into()], &[bytes]);
    let (a, m) = cook_glb(&glb, GltfSettings::default());
    check(
        &a,
        a.name(a.find(m.textures[slot::NORMAL].texture).unwrap()),
    );
}

/// A normal map whose green runs down the image cooks as its flipped twin does, alone and under a
/// glTF material.
#[test]
fn green_down_normals_turn_up() {
    let d = fresh("green-down");
    let map = |down: bool| {
        png(64, 64, move |x, y| {
            let green = (64 + 2 * y) as u8;
            let green = if down { 255 - green } else { green };
            [(64 + 2 * x) as u8, green, 230, 255]
        })
    };
    let texels = |a: &Archive, name: &str| {
        let (_, levels) = mips(a, name);
        decode(vk::BC5_SNORM, 64, 64, &levels[0][0])
    };
    let cooked = [false, true].map(|green_down| {
        let path = d.join(format!("{green_down}.png"));
        std::fs::write(&path, map(green_down)).unwrap();
        let settings = TextureSettings {
            usage: Usage::Normal,
            green_down,
            ..TextureSettings::default()
        };
        let alone = texels(&cook(vec![texture(&path, "n", settings)]), "n");
        let glb = d.join(format!("{green_down}.glb"));
        let material = r#"{"normalTexture":{"index":0}}"#;
        write_glb(&glb, &[material.into()], &[map(green_down)]);
        let of = TextureOverride {
            green_down: Some(green_down),
            ..TextureOverride::default()
        };
        let settings = GltfSettings {
            textures: TextureRules {
                overrides: vec![(String::new(), of)],
                ..TextureRules::default()
            },
            ..GltfSettings::default()
        };
        let (a, m) = cook_glb(&glb, settings);
        let name = a.name(a.find(m.textures[slot::NORMAL].texture).unwrap());
        [alone, texels(&a, name)]
    });
    for (up, down) in cooked[0].iter().zip(&cooked[1]) {
        for (a, b) in up.iter().zip(down) {
            assert!((a[1] - b[1]).abs() < 0.02 && (a[0] - b[0]).abs() < 0.02);
        }
        assert!(up[0][1] < -0.4 && up[63 * 64][1] > 0.4, "green runs up");
    }
}

/// A direction in the tangent plane stores its components themselves, so one along u reads 0
/// across: glTF's anisotropy texture holds them at $0.5 v + 0.5$, where 128 reads 1/255.
#[test]
fn anisotropy_directions_hold_zero_components_on_a_code() {
    let d = fresh("direction-codes");
    let n = 32u32;
    let image = png(n, n, |x, _| {
        if x < n / 2 {
            [255, 128, 255, 255]
        } else {
            [128, 255, 128, 255]
        }
    });
    let path = d.join("aniso.glb");
    write_glb(
        &path,
        &[
            r#"{"extensions":{"KHR_materials_anisotropy":{"anisotropyStrength":0.5,
            "anisotropyTexture":{"index":0}}}}"#
                .into(),
        ],
        &[image],
    );
    let (a, m) = cook_glb(&path, GltfSettings::default());
    let t = m.textures[slot::TANGENT].texture;
    let (info, levels) = mips(&a, a.name(a.find(t).unwrap()));
    assert_eq!(info.header.vk_format, vk::BC5_SNORM);
    let texels = decode(vk::BC5_SNORM, n, n, &levels[0][0]);
    assert_eq!(texels[(8 * n + 4) as usize][..2], [1.0, 0.0]);
    assert_eq!(texels[(8 * n + 28) as usize][..2], [0.0, 1.0]);
}

/// A texture holds its source's values and the material's field its factor, so a small factor
/// keeps every 8-bit level: roughness 0.1 times 256 levels would store as 26 codes. Each block
/// holds one value per channel, which BC4 and BC5 keep.
#[test]
fn scalar_factors_stay_in_their_fields() {
    let d = fresh("scalar-factors");
    let n = 64u32;
    let level = |x: u32, y: u32| x / 4 + 16 * (y / 4);
    let image = png(n, n, |x, y| {
        let k = level(x, y) as u8;
        [k, k, 255 - k, 255]
    });
    let path = d.join("factors.glb");
    write_glb(
        &path,
        &[
            r#"{"pbrMetallicRoughness":{"roughnessFactor":0.1,"metallicFactor":0.3,
                "metallicRoughnessTexture":{"index":0}},
            "extensions":{"KHR_materials_clearcoat":{"clearcoatFactor":0.2,
                "clearcoatTexture":{"index":0}}}}"#
                .into(),
        ],
        &[image],
    );
    let (a, m) = cook_glb(&path, GltfSettings::default());
    assert_eq!(
        (m.specular_roughness, m.metalness, m.coat_weight),
        (0.1, 0.3, 0.2)
    );
    let codes = |s: usize| {
        let b = m.textures[s];
        let (info, levels) = mips(&a, a.name(a.find(b.texture).unwrap()));
        let texels = decode(info.header.vk_format, n, n, &levels[0][0]);
        let c = usize::from(b.channels);
        texels
            .iter()
            .map(|t| (t[c] * 255.0).round() as u32)
            .collect::<Vec<_>>()
    };
    let (rough, metal, coat) = (
        codes(slot::ROUGHNESS),
        codes(slot::METALNESS),
        codes(slot::COAT),
    );
    for (i, ((r, m), c)) in rough.iter().zip(&metal).zip(&coat).enumerate() {
        let k = level(i as u32 % n, i as u32 / n);
        assert_eq!([*r, *m, *c], [k, 255 - k, k], "texel {i}");
    }
}

/// Roughness beside a normal map folds its factor only where Toksvig adds variance to it: where
/// the texture keeps its source's mips it takes none, so its blocks pass and the field keeps the
/// factor. Where mips are remade the factor folds and the field reads 1.
#[test]
fn roughness_folds_its_factor_only_under_toksvig() {
    let d = fresh("toksvig-factor");
    let n = 64u32;
    let (rough, rough_blocks) = ktx2(n, n, ctt::Format::BC5_UNORM_BLOCK, |_, x, y| {
        [
            (128.0 + 100.0 * ((x * 3 + y * 5) as f32 * 0.21).sin()) as u8,
            0,
            0,
            255,
        ]
    });
    let normal = png(n, n, |x, _| [118 + (x % 2 * 20) as u8, 128, 255, 255]);
    let path = d.join("toksvig.glb");
    write_glb(
        &path,
        &[r#"{"pbrMetallicRoughness":{"roughnessFactor":0.1,"metallicRoughnessTexture":{"index":0}},
            "normalTexture":{"index":1}}"#
            .into()],
        &[rough, normal],
    );
    let (a, m) = cook_glb_at(&path, GltfSettings::default(), Quality::Fast);
    assert_eq!(m.specular_roughness, 0.1);
    let t = m.textures[slot::ROUGHNESS].texture;
    let (info, levels) = mips(&a, a.name(a.find(t).unwrap()));
    assert_eq!(info.header.vk_format, vk::BC4_UNORM);
    // A BC5 block is the red BC4 block, then the green one.
    let red = |level: &[u8]| -> Vec<u8> {
        level
            .as_chunks::<16>()
            .0
            .iter()
            .flat_map(|b| b[..8].to_vec())
            .collect()
    };
    let want: Vec<Vec<u8>> = rough_blocks.iter().map(|l| red(l)).collect();
    assert_eq!(levels[0], want);

    let (_, m) = cook_glb_at(&path, GltfSettings::default(), Quality::Slow);
    assert_eq!(
        m.specular_roughness, 1.0,
        "Toksvig roughness holds its factor"
    );
}

/// A scatter anisotropy stores itself, so 0 is a code: unsigned where it reads no negatives,
/// with twice the codes over 0..1, snorm where it does.
#[test]
fn scatter_anisotropies_hold_zero_on_a_code() {
    let d = fresh("anisotropy-codes");
    let n = 32u32;
    let unsigned = png(n, n, |x, _| [if x < n / 2 { 0 } else { 153 }, 0, 0, 255]);
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R8_SNORM);
    let signed = float_ktx2(n, n, format, false, |x, _| {
        [if x < n / 2 { 0.0 } else { -0.5 }, 0.0, 0.0, 1.0]
    });
    for (file, bytes, format, tilted) in [
        ("g.png", unsigned, vk::BC4_UNORM, 0.6),
        ("g.ktx2", signed, vk::BC4_SNORM, -0.5),
    ] {
        std::fs::write(d.join(file), bytes).unwrap();
        let doc = d.join("m.mtlx");
        let body = format!(
            r#"<?xml version="1.0"?>
<materialx version="1.38">
  <image name="i" type="float"><input name="file" type="filename" value="{file}"/></image>
  <open_pbr_surface name="S" type="surfaceshader">
    <input name="subsurface_weight" type="float" value="1"/>
    <input name="subsurface_scatter_anisotropy" type="float" nodename="i"/>
  </open_pbr_surface>
  <surfacematerial name="M" type="material">
    <input name="surfaceshader" type="surfaceshader" nodename="S"/>
  </surfacematerial>
</materialx>
"#
        );
        std::fs::write(&doc, body).unwrap();
        let a = cook(vec![AssetSpec {
            name: "u".into(),
            source: Source::MaterialX {
                path: doc,
                material: "M".into(),
                textures: TextureRules::default(),
            },
        }]);
        let e = a.find(AssetId::from_name("u")).unwrap();
        let m = Material::from_bytes(&read_blob(&a, e, 0)).unwrap();
        assert_eq!(m.subsurface_scatter_anisotropy, 1.0, "{file}");
        let t = m.textures[slot::SUBSURFACE_ANISOTROPY].texture;
        let (info, levels) = mips(&a, a.name(a.find(t).unwrap()));
        assert_eq!(info.header.vk_format, format, "{file}");
        let texels = decode(format, n, n, &levels[0][0]);
        assert_eq!(texels[(8 * n + 4) as usize][0], 0.0, "{file}");
        let got = texels[(8 * n + 28) as usize][0];
        assert!((got - tilted).abs() < 0.01, "{file}: {got}");
    }
}

#[test]
fn signed_two_channel_normals_read_their_own_values() {
    let d = fresh("snorm-normal");
    let n = 64u32;
    let tilt = 0.5f32.sqrt();
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R8G8_SNORM);
    let bytes = float_ktx2(n, n, format, false, |x, _| {
        [if x < n / 2 { tilt } else { -tilt }, 0.0, 0.0, 1.0]
    });
    let path = d.join("signed.ktx2");
    std::fs::write(&path, &bytes).unwrap();
    let check = |a: &Archive, name: &str| {
        let (_, levels) = mips(a, name);
        let texels = decode(vk::BC5_SNORM, n, n, &levels[0][0]);
        for (x, want) in [(8, tilt), (56, -tilt)] {
            let got = texels[8 * n as usize + x];
            assert!((got[0] - want).abs() < 0.02, "{got:?}, not {want}");
            assert_eq!(got[1], 0.0, "{got:?}");
        }
    };
    let settings = TextureSettings {
        usage: Usage::Normal,
        ..TextureSettings::default()
    };
    check(&cook(vec![texture(&path, "n", settings)]), "n");

    let glb = d.join("signed.glb");
    write_glb(&glb, &[r#"{"normalTexture":{"index":0}}"#.into()], &[bytes]);
    let (a, m) = cook_glb(&glb, GltfSettings::default());
    check(
        &a,
        a.name(a.find(m.textures[slot::NORMAL].texture).unwrap()),
    );

    // As plain data, a signed value is that value.
    let settings = TextureSettings {
        usage: Usage::Data(DataFormat::R32f),
        ..TextureSettings::default()
    };
    let a = cook(vec![texture(&path, "data", settings)]);
    let (_, levels) = mips(&a, "data");
    let value = |x: usize| {
        let at = (8 * n as usize + x) * 4;
        f32::from_le_bytes(levels[0][0][at..at + 4].try_into().unwrap())
    };
    assert!((value(8) - tilt).abs() < 0.02, "{}", value(8));
    assert!((value(56) + tilt).abs() < 0.02, "{}", value(56));
}

fn signed_blocks(format: ctt::Format) -> ctt::TargetFormat {
    ctt::TargetFormat::Compressed {
        format,
        encoder: ctt::encoders::Encoder::Amd(Default::default()),
    }
}

fn height_material(factor: f32, offset: f32) -> String {
    format!(
        r#"{{"extensions":{{"KHR_materials_displacement":{{"displacementGeometryTexture":{{"index":0}},
            "displacementGeometryFactor":{factor},"displacementGeometryOffset":{offset}}}}}}}"#
    )
}

/// R16 unorm texels of a material's displacement texture, read as 0..1.
fn stored_heights(a: &Archive, m: &Material) -> Vec<f32> {
    let texture = a.find(m.textures[slot::DISPLACEMENT].texture).unwrap();
    let (info, levels) = mips(a, a.name(texture));
    assert_eq!(info.header.vk_format, vk::R16_UNORM);
    levels[0][0]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|t| f32::from(u16::from_le_bytes(*t)) / 65535.0)
        .collect()
}

/// A material's height stores across the range the image measures, with the difference in its
/// factors: it reads back as the source height, inside the material's range, and the mesh cook
/// takes it. Blocks hold their extremes in the last blocks read, and the image of part of 0..1
/// gets a pair that rounds a step past the range the importer declared.
#[test]
fn material_heights_read_back_through_compensated_factors() {
    let path = fresh("height-range").join("heights.glb");
    let n = 64u32;
    let ramp = |lo: f32, hi: f32| -> Vec<f32> {
        (0..n)
            .map(|x| lo + (hi - lo) * x as f32 / (n - 1) as f32)
            .collect()
    };
    let file =
        |format, h: &[f32]| float_ktx2(n, n, format, false, |x, _| [h[x as usize], 0.0, 0.0, 1.0]);
    let raw = ctt::TargetFormat::Uncompressed;
    let bytes: Vec<u8> = (0..n).map(|x| (16 + 239 * x / (n - 1)) as u8).collect();
    let partial: Vec<f32> = bytes.iter().map(|&v| f32::from(v) / 255.0).collect();
    let signed = ramp(-1.0, 1.0);
    let float = ramp(-2.0, 3.0);
    for (image, heights, factor, offset) in [
        (
            png(n, n, |x, _| [bytes[x as usize], 0, 0, 255]),
            &partial,
            0.2,
            0.0,
        ),
        (
            file(raw(ctt::Format::R32G32B32A32_SFLOAT), &float),
            &float,
            0.2,
            0.05,
        ),
        (
            file(signed_blocks(ctt::Format::BC4_SNORM_BLOCK), &signed),
            &signed,
            0.2,
            0.05,
        ),
        (
            file(raw(ctt::Format::R16_SNORM), &signed),
            &signed,
            0.2,
            0.05,
        ),
    ] {
        write_glb(&path, &[height_material(factor, offset)], &[image]);
        let (a, m) = cook_glb(&path, GltfSettings::default());
        let stored = stored_heights(&a, &m);
        // The range widens by under a code where that puts zero displacement on one.
        let code = 1.0 / 65535.0;
        assert!(stored.iter().copied().fold(f32::MAX, f32::min) <= code);
        assert!(stored.iter().copied().fold(f32::MIN, f32::max) >= 1.0 - code);
        for (i, u) in stored.iter().enumerate() {
            let got = m.displacement_scale * u + m.displacement_offset;
            let want = factor * heights[i % n as usize] + offset;
            assert!((got - want).abs() < 0.005, "texel {i}: {got}, not {want}");
            assert!(m.displacement_min - 1e-6 <= got && got <= m.displacement_max + 1e-6);
        }
    }

    // A range a patch declares past the texture's stays.
    let (_, m) = cook_glb(
        &path,
        GltfSettings {
            material_overrides: vec![(
                String::new(),
                MaterialPatch {
                    displacement_max: Some(1.0),
                    ..Default::default()
                },
            )],
            ..Default::default()
        },
    );
    assert_eq!(m.displacement_max, 1.0);
    assert!((m.displacement_min + 0.15).abs() <= 0.4 / 65535.0);
}

/// The source height that displaces by nothing stores on a code, so it reads back as exactly 0
/// through `scale * texel + offset` with the product rounded, wherever the range around it ends.
#[test]
fn material_heights_hold_zero_displacement_on_a_code() {
    let path = fresh("height-zero").join("heights.glb");
    let n = 16u32;
    for (factor, offset) in [(0.2f32, 0.0f32), (0.2, 0.05)] {
        let raw = ctt::TargetFormat::Uncompressed(ctt::Format::R32G32B32A32_SFLOAT);
        let zero = -offset / factor;
        // Neither end puts the zero on a code by itself.
        let height = |x: u32| match x {
            0 => -0.7,
            1 => 1.9,
            _ if x.is_multiple_of(2) => zero,
            _ => 0.37 * x as f32 / n as f32,
        };
        let image = float_ktx2(n, n, raw, false, |x, _| [height(x), 0.0, 0.0, 1.0]);
        write_glb(&path, &[height_material(factor, offset)], &[image]);
        let (a, m) = cook_glb(&path, GltfSettings::default());
        for (i, u) in stored_heights(&a, &m).into_iter().enumerate() {
            let x = i as u32 % n;
            let got = m.displacement_scale * u + m.displacement_offset;
            if x.is_multiple_of(2) && x > 0 {
                assert_eq!(got, 0.0, "{offset}: texel {i} reads {got}");
            } else {
                let want = factor * height(x) + offset;
                assert!((got - want).abs() < 1e-5, "texel {i}: {got}, not {want}");
            }
        }
    }
}

/// A constant height has no span to store across: the offset holds it.
#[test]
fn constant_material_heights_fold_into_the_offset() {
    let path = fresh("height-constant").join("constant.glb");
    let (factor, offset) = (0.2, 0.05);
    for (format, height) in [
        (ctt::Format::R16_SNORM, -0.5),
        (ctt::Format::R32G32B32A32_SFLOAT, 3.0),
    ] {
        let format = ctt::TargetFormat::Uncompressed(format);
        let image = float_ktx2(8, 8, format, false, |_, _| [height, 0.0, 0.0, 1.0]);
        write_glb(&path, &[height_material(factor, offset)], &[image]);
        let (a, m) = cook_glb(&path, GltfSettings::default());
        assert!(stored_heights(&a, &m).iter().all(|&u| u == 0.0));
        assert_eq!(m.displacement_scale, 0.0);
        let want = factor * height + offset;
        assert!((m.displacement_offset - want).abs() < 1e-4, "{m:?}");
        assert!(m.displacement_min <= want + 1e-4 && want - 1e-4 <= m.displacement_max);
    }
}

/// A float source's heights store as they are and displace geometry at every mip: non-finite
/// texels take finite values, and the filter's overshoot at a step stays in the source's range.
#[test]
fn float_standalone_heights_stay_finite_and_in_range_at_every_mip() {
    let path = fresh("float-heights").join("h.ktx2");
    let n = 32u32;
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R32G32B32A32_SFLOAT);
    let bytes = float_ktx2(n, n, format, false, |x, y| {
        let height = match (x, y) {
            (5, 5) => f32::NAN,
            (9, 9) => f32::INFINITY,
            (25, 25) => f32::NEG_INFINITY,
            _ if x < n / 2 => -2.5,
            _ => 3.0,
        };
        [height, 0.0, 0.0, 1.0]
    });
    std::fs::write(&path, bytes).unwrap();
    let settings = TextureSettings {
        usage: Usage::Displacement,
        ..TextureSettings::default()
    };
    let (info, levels) = mips(&cook(vec![texture(&path, "t", settings)]), "t");
    assert_eq!(info.header.vk_format, vk::R32_SFLOAT);
    for (m, level) in levels[0].iter().enumerate() {
        for &t in level.as_chunks::<4>().0 {
            let h = f32::from_le_bytes(t);
            assert!((-2.5..=3.0).contains(&h), "mip {m}: {h}");
        }
    }
}

/// A material's non-finite heights settle before filtering, which would spread them through
/// the mips: the smallest mip is the mean of the finite image, not a hole.
#[test]
fn non_finite_material_heights_stay_out_of_the_mips() {
    let path = fresh("height-non-finite").join("heights.glb");
    let n = 32u32;
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R32G32B32A32_SFLOAT);
    let image = float_ktx2(n, n, format, false, |x, y| {
        let height = match (x, y) {
            (5, 5) => f32::NAN,
            (9, 9) => f32::INFINITY,
            (25, 25) => f32::NEG_INFINITY,
            _ if x < n / 2 => 1.0,
            _ => 3.0,
        };
        [height, 0.0, 0.0, 1.0]
    });
    write_glb(&path, &[height_material(0.2, 0.0)], &[image]);
    let (a, m) = cook_glb(&path, GltfSettings::default());
    let texture = a.find(m.textures[slot::DISPLACEMENT].texture).unwrap();
    let (_, levels) = mips(&a, a.name(texture));
    let last = levels[0].last().unwrap();
    let mean = f32::from(u16::from_le_bytes([last[0], last[1]])) / 65535.0;
    assert!((mean - 0.5).abs() < 0.05, "{mean}");
}

/// With no factor to compensate in, the stored format carries the sign. Every mip of these
/// negative red texels stays negative, down through the partial blocks.
#[test]
fn signed_standalone_sources_keep_their_values_in_signed_formats() {
    let d = fresh("snorm-standalone");
    let (w, h) = (18u32, 10u32);
    let red = |x: u32| -0.7 + 0.4 * x as f32 / (w - 1) as f32;
    let green = |y: u32| 0.3 + 0.4 * y as f32 / (h - 1) as f32;
    let read = |vk_format: u32, w: u32, h: u32, data: &[u8]| -> Vec<[f32; 4]> {
        if vk_format == vk::R32_SFLOAT {
            return data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&t| [f32::from_le_bytes(t), 0.0, 0.0, 0.0])
                .collect();
        }
        if vk_format == vk::R16_SNORM {
            return data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|t| {
                    let v = f32::from(i16::from_le_bytes(*t)) / 32767.0;
                    [v, 0.0, 0.0, 0.0]
                })
                .collect();
        }
        decode(vk_format, w, h, data)
    };
    for (usage, source, vk_format, channels) in [
        (Usage::Linear1, ctt::Format::R8_SNORM, vk::BC4_SNORM, 1),
        (Usage::Linear2, ctt::Format::R8G8_SNORM, vk::BC5_SNORM, 2),
        (
            Usage::Linear2,
            ctt::Format::R32G32B32A32_SFLOAT,
            vk::BC5_SNORM,
            2,
        ),
        (
            Usage::Displacement,
            ctt::Format::R32G32B32A32_SFLOAT,
            vk::R32_SFLOAT,
            1,
        ),
        (
            Usage::Displacement,
            ctt::Format::R16_SNORM,
            vk::R16_SNORM,
            1,
        ),
    ] {
        let path = d.join(format!("{vk_format}.ktx2"));
        let format = ctt::TargetFormat::Uncompressed(source);
        let bytes = float_ktx2(w, h, format, false, |x, y| [red(x), green(y), 0.0, 1.0]);
        std::fs::write(&path, bytes).unwrap();
        let settings = TextureSettings {
            usage,
            filter: orr_cook::MipFilter::Box,
            ..TextureSettings::default()
        };
        let (info, levels) = mips(&cook(vec![texture(&path, "t", settings)]), "t");
        assert_eq!(info.header.vk_format, vk_format);
        assert_eq!(levels[0].len(), 5);
        let texels = read(vk_format, w, h, &levels[0][0]);
        for (i, t) in texels.iter().enumerate() {
            let want = [red(i as u32 % w), green(i as u32 / w)];
            for c in 0..channels {
                assert!(
                    (t[c] - want[c]).abs() < 0.02,
                    "texel {i}: {t:?}, not {want:?}"
                );
            }
        }
        for (m, level) in levels[0].iter().enumerate() {
            let [mw, mh] = orr_pack::texture::mip_size(w, h, m as u32);
            for t in read(vk_format, mw, mh, level) {
                assert!((t[0] + 0.5).abs() < 0.25, "mip {m}: {t:?}");
                assert!(channels == 1 || (t[1] - 0.5).abs() < 0.25, "mip {m}: {t:?}");
            }
        }
    }

    // A float source's values say whether it is signed, in the channels the usage keeps.
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R32G32B32A32_SFLOAT);
    let bytes = float_ktx2(w, h, format, false, |_, _| [0.5, -0.5, 0.0, 1.0]);
    let path = d.join("positive.ktx2");
    std::fs::write(&path, bytes).unwrap();
    let settings = TextureSettings {
        usage: Usage::Linear1,
        ..TextureSettings::default()
    };
    let (info, _) = mips(&cook(vec![texture(&path, "t", settings)]), "t");
    assert_eq!(info.header.vk_format, vk::BC4_UNORM);

    // A cutoff makes the channel an alpha, 0..1 whatever the source stores.
    let settings = TextureSettings {
        usage: Usage::Linear1,
        alpha_cutoff: Some(0.5),
        ..TextureSettings::default()
    };
    let path = d.join(format!("{}.ktx2", vk::BC4_SNORM));
    let (info, _) = mips(&cook(vec![texture(&path, "t", settings)]), "t");
    assert_eq!(info.header.vk_format, vk::BC4_UNORM);

    // A source already in the signed format keeps its blocks.
    for (usage, format) in [
        (Usage::Linear1, ctt::Format::BC4_SNORM_BLOCK),
        (Usage::Linear2, ctt::Format::BC5_SNORM_BLOCK),
    ] {
        let bytes = float_ktx2(16, 16, signed_blocks(format), true, |x, y| {
            [-(x as f32) / 16.0, -(y as f32) / 16.0, 0.0, 1.0]
        });
        let src = ctt::input::decode_container(&bytes, Default::default())
            .unwrap()
            .unwrap();
        let path = d.join("blocks.ktx2");
        std::fs::write(&path, &bytes).unwrap();
        let settings = TextureSettings {
            usage,
            ..TextureSettings::default()
        };
        let (_, levels) = mips(&cook(vec![texture(&path, "t", settings)]), "t");
        assert_eq!(levels[0].len(), src.surfaces[0].len());
        for (got, want) in levels[0].iter().zip(&src.surfaces[0]) {
            assert_eq!(got[..], want.data[..]);
        }
    }
}

/// A constant out of 0..1 folds into a factor as the value a texture of it would store.
#[test]
fn constants_fold_into_factors_clamped_to_their_domain() {
    let d = fresh("constant-clamp");
    let scalars =
        r#""metallicRoughnessTexture":{"index":0},"metallicFactor":0.5,"roughnessFactor":0.5"#;
    let extensions = r#""extensions":{
            "KHR_materials_specular":{"specularTexture":{"index":0},"specularFactor":0.5},
            "KHR_materials_clearcoat":{"clearcoatTexture":{"index":0},"clearcoatFactor":0.5},
            "KHR_materials_transmission":{"transmissionTexture":{"index":0},"transmissionFactor":0.5}}"#;
    // A glTF color image below 0 fails the cook, so the colors fold only from above 1.
    for (format, value, want, colors) in [
        (ctt::Format::R8G8B8A8_SNORM, -0.2, 0.0, false),
        (ctt::Format::R32G32B32A32_SFLOAT, 1.5, 0.5, true),
    ] {
        let material = if colors {
            format!(
                r#"{{"alphaMode":"BLEND","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},
                "baseColorFactor":[0.5,0.5,0.5,0.5],{scalars}}},
                "emissiveTexture":{{"index":0}},"emissiveFactor":[0.5,0.5,0.5],{extensions}}}"#
            )
        } else {
            format!(r#"{{"pbrMetallicRoughness":{{{scalars}}},{extensions}}}"#)
        };
        let format = ctt::TargetFormat::Uncompressed(format);
        let image = float_ktx2(8, 8, format, false, |_, _| [value; 4]);
        let path = d.join("constant.glb");
        write_glb(&path, &[material], &[image]);
        let (_, m) = cook_glb(&path, GltfSettings::default());
        assert!(m.textures.iter().all(|b| b.texture == AssetId::NONE));
        let mut got = vec![
            m.specular_roughness,
            m.metalness,
            m.specular_weight,
            m.coat_weight,
            m.transmission_weight,
        ];
        if colors {
            got.extend([m.base_color[0], m.geometry_opacity, m.emission_color[0]]);
        }
        for got in got {
            assert_eq!(got, want, "{m:?}");
        }
    }
}

/// A weight's varying texels clamp before its factor, as a constant's do.
#[test]
fn weight_texels_clamp_before_their_factor() {
    let path = fresh("weight-clamp").join("weight.glb");
    let material = r#"{"extensions":{"KHR_materials_clearcoat":
        {"clearcoatTexture":{"index":0},"clearcoatFactor":0.5}}}"#;
    let format = ctt::TargetFormat::Uncompressed(ctt::Format::R32G32B32A32_SFLOAT);
    let image = float_ktx2(8, 8, format, false, |x, _| {
        [if x < 4 { 1.5 } else { 0.25 }; 4]
    });
    write_glb(&path, &[material.into()], &[image]);
    let (a, m) = cook_glb(&path, GltfSettings::default());
    let texture = a.find(m.textures[slot::COAT].texture).unwrap();
    let (info, levels) = mips(&a, a.name(texture));
    let texels = decode(info.header.vk_format, 8, 8, &levels[0][0]);
    // The texel holds the clamped source and the field the factor.
    assert_eq!(m.coat_weight, 0.5);
    assert!((texels[0][0] - 1.0).abs() < 0.01, "{:?}", texels[0]);
}

/// No format says how float texels hold normals, so their vectors decide, on both paths: unit
/// vectors read as they are, and 0..1 values, stray texel or not, at `2v - 1`.
#[test]
fn float_normals_read_the_way_that_gives_unit_vectors() {
    let d = fresh("float-normals");
    let n = 32u32;
    let (x, z) = (0.6f32, 0.8f32);
    let tilted = |px: u32| if px < n / 2 { x } else { -x };
    let packed = |v: f32| 0.5 * v + 0.5;
    let raw = ctt::TargetFormat::Uncompressed;
    let rgb = || raw(ctt::Format::R32G32B32A32_SFLOAT);
    let rg = || raw(ctt::Format::R16G16_SFLOAT);
    // One firefly, and one ringing texel inside the circle only as stored.
    let stray = |px: u32, py: u32, v: f32, s: f32| if (px, py) == (3, 3) { s } else { v };
    let files = [
        float_ktx2(n, n, rgb(), false, |px, _| [tilted(px), 0.0, z, 1.0]),
        float_ktx2(n, n, rg(), false, |px, _| [tilted(px), 0.0, 0.0, 1.0]),
        float_ktx2(n, n, rgb(), false, |px, py| {
            [stray(px, py, packed(tilted(px)), -6e4), 0.5, packed(z), 1.0]
        }),
        float_ktx2(n, n, rg(), false, |px, py| {
            [stray(px, py, packed(tilted(px)), -0.05), 0.5, 0.0, 1.0]
        }),
    ];
    let check = |a: &Archive, name: &str, file: usize| {
        let (_, levels) = mips(a, name);
        let texels = decode(vk::BC5_SNORM, n, n, &levels[0][0]);
        for (px, want) in [(8usize, x), (24, -x)] {
            let got = texels[24 * n as usize + px][0];
            assert!((got - want).abs() < 0.03, "file {file}: {got}, not {want}");
        }
    };
    // Toksvig roughness reads the same vectors from either storage.
    let mut roughness = Vec::new();
    for (i, bytes) in files.iter().enumerate() {
        let path = d.join(format!("{i}.ktx2"));
        std::fs::write(&path, bytes).unwrap();
        let settings = TextureSettings {
            usage: Usage::Normal,
            ..TextureSettings::default()
        };
        check(&cook(vec![texture(&path, "n", settings)]), "n", i);

        let glb = d.join(format!("{i}.glb"));
        let material =
            r#"{"normalTexture":{"index":0},"pbrMetallicRoughness":{"roughnessFactor":0.25}}"#;
        write_glb(&glb, &[material.into()], std::slice::from_ref(bytes));
        let (a, m) = cook_glb_at(&glb, GltfSettings::default(), Quality::Slow);
        check(
            &a,
            a.name(a.find(m.textures[slot::NORMAL].texture).unwrap()),
            i,
        );
        let (info, levels) = mips(
            &a,
            a.name(a.find(m.textures[slot::ROUGHNESS].texture).unwrap()),
        );
        let last = u32::from(info.header.mip_count) - 1;
        roughness.push(decode(vk::BC4_UNORM, 1, 1, &levels[0][last as usize])[0][0]);
    }
    assert!(roughness[0] > 0.3, "{roughness:?}");
    assert!(
        roughness.iter().all(|r| (r - roughness[0]).abs() < 0.02),
        "{roughness:?}"
    );
}

fn bcn_material_checks(a: &Archive, remade: bool, blocks: [&Vec<Vec<u8>>; 5]) {
    let [
        color_blocks,
        normal_blocks,
        rm_blocks,
        specular_blocks,
        rough_blocks,
    ] = blocks;
    let n = 64;
    let material = |i: usize| {
        let e = a
            .find(AssetId::from_name(&format!("g/material/{i}")))
            .unwrap();
        Material::from_bytes(&read_blob(a, e, 0)).unwrap()
    };
    let (m0, m1) = (material(0), material(1));
    let name = |t: AssetId| a.name(a.find(t).unwrap()).to_string();
    let all = |t: AssetId, want: &[Vec<u8>]| {
        let (info, levels) = mips(a, &name(t));
        assert_eq!(info.header.mip_count as usize, want.len());
        assert_eq!(levels[0], want, "{}", name(t));
    };
    all(m0.textures[slot::BASE_COLOR].texture, color_blocks);
    all(m0.textures[slot::NORMAL].texture, normal_blocks);
    all(m1.textures[slot::SPECULAR_WEIGHT].texture, specular_blocks);
    assert_eq!(m1.textures[slot::SPECULAR_WEIGHT].channels, 0);
    // Without a normal map every mip passes; with one, mip 0 does.
    let rough = |m: &Material| {
        let b = (m.textures[slot::ROUGHNESS], m.textures[slot::METALNESS]);
        assert_eq!(b.0.texture, b.1.texture);
        (
            (b.0.channels, b.1.channels),
            mips(a, &name(b.0.texture)).1.remove(0),
        )
    };
    let (channels, levels) = rough(&m1);
    assert_eq!((channels, levels), ((0, 1), rm_blocks.clone()));
    let (channels, levels) = rough(&m0);
    assert_eq!(channels, (0, 1));
    if remade {
        assert_eq!(levels[0], rm_blocks[0]);
        assert_ne!(
            levels[1], rm_blocks[1],
            "Toksvig raises roughness below mip 0"
        );
    } else {
        assert_eq!(levels, *rm_blocks);
    }
    let m2 = material(2);
    assert_eq!(m2.textures[slot::METALNESS].texture, AssetId::NONE);
    let (info, levels) = mips(a, &name(m2.textures[slot::ROUGHNESS].texture));
    assert_eq!(info.header.vk_format, vk::BC4_UNORM);
    assert_eq!(levels[0].len(), rough_blocks.len());
    let red: Vec<u8> = rough_blocks[0]
        .as_chunks::<16>()
        .0
        .iter()
        .flat_map(|b| &b[..8])
        .copied()
        .collect();
    assert_eq!(levels[0][0], red);
    // Opacity from the base color's alpha: the source's own alpha mips unless remade.
    let m3 = material(3);
    let (info, levels) = mips(a, &name(m3.textures[slot::OPACITY].texture));
    assert_eq!(info.header.vk_format, vk::BC4_UNORM);
    assert_eq!(info.header.alpha_cutoff, 0.5);
    let s = n / 2;
    let err = decode(vk::BC4_UNORM, s, s, &levels[0][1])
        .iter()
        .map(|t| (t[0] - 200.0 / 255.0).abs())
        .fold(0.0, f32::max);
    assert_eq!(err < 0.05, !remade, "{err}");
}

#[test]
fn gltf_materials_cook_their_canonical_channel_set() {
    let d = fresh("gltf-textures");
    let n = 256;
    let images = vec![
        // 0: base color with a leafy alpha.
        png(n, n, |x, y| {
            let (dx, dy) = (x as f32 - 128.0, y as f32 - 128.0);
            let a = if dx * dx / 9000.0 + dy * dy / 3000.0 < 1.0 {
                255
            } else {
                0
            };
            [(x % 256) as u8, (y % 256) as u8, 90, a]
        }),
        // 1: metallic-roughness: varying roughness (G), constant metalness 51/255 (B).
        png(n, n, |x, _| [0, (40 + x / 2) as u8, 51, 255]),
        // 2: a bumpy normal map.
        png(n, n, |x, y| {
            let (sx, sy) = ((x as f32 * 0.3).sin() * 0.4, (y as f32 * 0.2).cos() * 0.4);
            let l = (1.0 + sx * sx + sy * sy).sqrt();
            let e = |v: f32| ((v / l * 0.5 + 0.5) * 255.0).round() as u8;
            [e(-sx), e(-sy), e(1.0), 255]
        }),
        // 3: constant emissive, folded into the factor.
        png(8, 8, |_, _| [255, 128, 0, 255]),
    ];
    let mat = |name: &str, metal: f32| {
        format!(
            r#"{{"name":"{name}","alphaMode":"MASK","alphaCutoff":0.4,
               "pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}},"metallicFactor":{metal},
                 "roughnessFactor":0.8,"metallicRoughnessTexture":{{"index":1}}}},
               "normalTexture":{{"index":2,"scale":0.5}},
               "emissiveTexture":{{"index":3}},"emissiveFactor":[2,2,2]}}"#
        )
    };
    let path = d.join("quad.glb");
    // Material 1 differs only in its metalness factor, which folds into the material
    // because the metalness channel is constant, so the two share every texture.
    write_glb(&path, &[mat("a", 1.0), mat("b", 0.5)], &images);
    let a = cook(vec![AssetSpec {
        name: "quad".into(),
        source: Source::Gltf {
            path,
            settings: GltfSettings::default(),
        },
    }]);
    let model = a.find(AssetId::from_name("quad")).unwrap();
    let model = ModelInfo::parse(&read_blob(&a, model, 0)).unwrap();
    let mats: Vec<Material> = model
        .materials
        .iter()
        .map(|id| Material::from_bytes(&read_blob(&a, a.find(*id).unwrap(), 0)).unwrap())
        .collect();
    let [m0, m1] = [mats[0], mats[1]];
    for (m, metal) in [(m0, 1.0), (m1, 0.5)] {
        let t = |s: usize| m.textures[s].texture;
        assert_ne!(t(slot::BASE_COLOR), AssetId::NONE);
        assert_ne!(t(slot::OPACITY), AssetId::NONE);
        assert_ne!(t(slot::NORMAL), AssetId::NONE);
        assert_ne!(t(slot::ROUGHNESS), AssetId::NONE);
        assert_eq!(t(slot::METALNESS), AssetId::NONE);
        assert_eq!(t(slot::EMISSION), AssetId::NONE);
        assert!(
            (m.metalness - metal * 0.2).abs() < 1e-6,
            "metalness {}",
            m.metalness
        );
        assert_eq!(
            m.specular_roughness, 1.0,
            "roughness is folded into its texture"
        );
        assert_eq!(m.geometry_opacity, 1.0);
        let half = orr_color::srgb_decode(128.0 / 255.0);
        let want = orr_color::rec709_to_rec2020([2.0, 2.0 * half, 0.0]);
        for c in 0..3 {
            let e = f64::from(m.emission_color[c]);
            assert!((e - want[c]).abs() < 1e-4, "{:?}", m.emission_color);
        }
    }
    for s in 0..slot::COUNT {
        assert_eq!(m0.textures[s], m1.textures[s], "slot {s} is shared");
    }
    let format = |s: usize| {
        let e = a.find(m0.textures[s].texture).unwrap();
        TextureInfo::parse(&read_blob(&a, e, 0)).unwrap().header
    };
    assert_eq!(format(slot::BASE_COLOR).vk_format, vk::BC7_SRGB);
    assert_eq!(format(slot::NORMAL).vk_format, vk::BC5_SNORM);
    assert_eq!(format(slot::ROUGHNESS).vk_format, vk::BC4_UNORM);
    let opacity = format(slot::OPACITY);
    assert_eq!(
        (opacity.vk_format, opacity.alpha_cutoff),
        (vk::BC4_UNORM, 0.4)
    );

    // Toksvig: the roughness texture's coarse mips are rougher than the base value.
    let (rough, levels) = mips(&a, "quad/texture/0/roughness");
    let [w, h] = rough.header.mip_size(4);
    let mip4 = decode(vk::BC4_UNORM, w, h, &levels[0][4]);
    let mip0 = decode(vk::BC4_UNORM, n, n, &levels[0][0]);
    let mean = |m: &[[f32; 4]]| m.iter().map(|p| p[0]).sum::<f32>() / m.len() as f32;
    assert!(mean(&mip4) > mean(&mip0) + 0.02);

    // Resident bytes of the packed set against one texture per image (BC7 for color and
    // packed data, BC5 for normals).
    let packed: u64 = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::Texture as u16)
        .map(|e| {
            let h = TextureInfo::parse(&read_blob(&a, e, 0)).unwrap().header;
            chain_bytes(h.vk_format, h.width, h.height)
        })
        .sum();
    let per_image = chain_bytes(vk::BC7_SRGB, n, n)
        + chain_bytes(vk::BC7_UNORM, n, n)
        + chain_bytes(vk::BC5_UNORM, n, n)
        + chain_bytes(vk::BC7_SRGB, 8, 8);
    println!("texture bytes: packed {packed}, one texture per image {per_image}");
}

/// glTF 2.0's images are sRGB Rec.709, so an override that gives one other primaries fails the
/// cook.
#[test]
fn a_gltf_image_refuses_a_primaries_override() {
    let d = fresh("gltf-primaries-override");
    let path = d.join("quad.glb");
    write_glb(
        &path,
        &[r#"{"emissiveTexture":{"index":0},"emissiveFactor":[2,1,0.5]}"#.into()],
        &[png(8, 8, |_, _| [255, 128, 0, 255])],
    );
    let assets = vec![AssetSpec {
        name: "quad".into(),
        source: Source::Gltf {
            path,
            settings: GltfSettings {
                textures: TextureRules {
                    overrides: vec![(
                        "image 0".into(),
                        TextureOverride {
                            primaries: Some(Primaries::DisplayP3),
                            ..TextureOverride::default()
                        },
                    )],
                    ..TextureRules::default()
                },
                ..GltfSettings::default()
            },
        },
    }];
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let error = orr_cook::cook(&manifest, &Default::default()).unwrap_err();
    assert!(error.to_string().contains("primaries"), "{error}");
}
