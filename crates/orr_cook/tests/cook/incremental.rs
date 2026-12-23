//! Incremental cook: keys, links from the replaced archive and the cache, determinism.

use crate::common::assembly as common_assembly;
use crate::common::shape_count;
use crate::common::texels::read_blob;

use std::assert_matches;
use std::cmp::Reverse;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use orr_cook::{
    ArchiveSpec, AssemblySettings, AssetSpec, CookOptions, Cooked, DataFormat, GltfSettings,
    Instances, Linear, LodMode, Manifest, MipFilter, Outcome, PayloadCodec, Placement, Platform,
    PrototypeSpec, Quality, Source, TextureSettings, Usage, UsdSettings,
};
use orr_math::{DVec3, Quat, Vec3};
use orr_pack::collision::CollisionGeometry;
use orr_pack::names::ModelName;
use orr_pack::{Archive, ArchiveWriter, AssetId, BlobIn, Class, Target};

fn dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn write_png(path: &Path, n: u32, seed: u32) {
    let img = image::RgbaImage::from_fn(n, n, |x, y| {
        image::Rgba([
            (x * 7 + seed) as u8,
            (y * 5 + 2 * seed) as u8,
            ((x ^ y) + seed) as u8,
            255,
        ])
    });
    img.save(path).unwrap();
}

/// A quad per material: positions scaled by `size`.
fn write_bin(path: &Path, size: f32) {
    let pos: [[f32; 3]; 4] = [
        [0.0, 0.0, 0.0],
        [size, 0.0, 0.0],
        [size, size, 0.0],
        [0.0, size, 0.0],
    ];
    let nrm = [[0.0f32, 0.0, 1.0]; 4];
    let uv: [[f32; 2]; 4] = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let idx: [u32; 6] = [0, 1, 2, 0, 2, 3];
    let mut bin = Vec::new();
    bin.extend_from_slice(bytemuck::cast_slice(&pos));
    bin.extend_from_slice(bytemuck::cast_slice(&nrm));
    bin.extend_from_slice(bytemuck::cast_slice(&uv));
    bin.extend_from_slice(bytemuck::cast_slice(&idx));
    std::fs::write(path, bin).unwrap();
}

/// `quad.gltf` with its buffer and three images as files beside it: material 0 reads a
/// base color and a normal map, material 1 a base color.
fn write_scene(d: &Path) {
    write_bin(&d.join("quad.bin"), 1.0);
    write_png(&d.join("a.png"), 64, 1);
    write_png(&d.join("b.png"), 64, 2);
    write_png(&d.join("c.png"), 64, 3);
    write_png(&d.join("tex.png"), 32, 4);
    let prim = |m: u32| {
        format!(
            r#"{{"attributes":{{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2}},"indices":3,"material":{m}}}"#
        )
    };
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{},{}]}}],
"materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}},"normalTexture":{{"index":1}}}},
 {{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":2}}}}}}],
"textures":[{{"source":0}},{{"source":1}},{{"source":2}}],
"images":[{{"uri":"a.png"}},{{"uri":"b.png"}},{{"uri":"c.png"}}],
"buffers":[{{"uri":"quad.bin","byteLength":152}}],
"bufferViews":[{{"buffer":0,"byteOffset":0,"byteLength":48}},{{"buffer":0,"byteOffset":48,"byteLength":48}},
 {{"buffer":0,"byteOffset":96,"byteLength":32}},{{"buffer":0,"byteOffset":128,"byteLength":24}}],
"accessors":[{{"bufferView":0,"componentType":5126,"count":4,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}},
 {{"bufferView":1,"componentType":5126,"count":4,"type":"VEC3"}},
 {{"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"}},
 {{"bufferView":3,"componentType":5125,"count":6,"type":"SCALAR"}}]}}"#,
        prim(0),
        prim(1)
    );
    std::fs::write(d.join("quad.gltf"), json).unwrap();
}

fn assets(d: &Path, tex_filter: MipFilter) -> Vec<AssetSpec> {
    let records = (0..6)
        .map(|i| Placement {
            position: DVec3::new(f64::from(i) * 300.0 - 700.0, 2.0, f64::from(i % 2) * 300.0)
                .to_array(),
            linear: Linear::Scaled {
                rotation: Quat::from_rotation_y(i as f32).to_array(),
                scale: Vec3::splat(1.0 + i as f32 * 0.1).to_array(),
            },
            prototype: 0,
        })
        .collect();
    vec![
        AssetSpec {
            name: "quad".into(),
            source: Source::Gltf {
                path: d.join("quad.gltf"),
                settings: GltfSettings::default(),
            },
        },
        AssetSpec {
            name: "tex".into(),
            source: Source::Texture {
                path: d.join("tex.png"),
                settings: TextureSettings {
                    filter: tex_filter,
                    ..Default::default()
                },
            },
        },
        AssetSpec {
            name: "data".into(),
            source: Source::User {
                class: Class::USER_FIRST + 3,
                schema: 2,
                version: 1,
                bytes: (0..5000u32).flat_map(|v| (v * v).to_le_bytes()).collect(),
            },
        },
        AssetSpec {
            name: "scatter".into(),
            source: Source::Instances(Instances {
                records,
                prototypes: vec![PrototypeSpec {
                    model: "quad".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
        },
    ]
}

fn manifest(d: &Path, output: Target, tex_filter: MipFilter) -> Manifest {
    Manifest {
        archives: vec![ArchiveSpec::new(output, assets(d, tex_filter))],
    }
}

fn opts(jobs: usize) -> CookOptions {
    CookOptions {
        jobs,
        ..Default::default()
    }
}

fn names(c: &Cooked, outcome: Outcome) -> BTreeSet<String> {
    c.report
        .assets
        .iter()
        .flat_map(|a| &a.entries)
        .filter(|e| e.outcome == outcome)
        .map(|e| e.name.clone())
        .collect()
}

fn entry_count(c: &Cooked) -> usize {
    c.report.assets.iter().map(|a| a.entries.len()).sum()
}

fn set(names: &[&str]) -> BTreeSet<String> {
    names.iter().map(|s| (*s).to_string()).collect()
}

fn set_mtime(path: &Path, t: SystemTime) {
    std::fs::File::options()
        .write(true)
        .open(path)
        .unwrap()
        .set_modified(t)
        .unwrap();
}

#[test]
fn same_inputs_give_the_same_bytes() {
    let d = dir("incremental-same");
    write_scene(&d);
    let memory = |o: &CookOptions| {
        orr_cook::cook(&manifest(&d, Target::Memory, MipFilter::Kaiser), o)
            .unwrap()
            .memory
            .remove(0)
    };
    let one = memory(&opts(1));
    assert_eq!(*one, *memory(&opts(8)));
    // Every job waits for the one before it to be written.
    let tight = CookOptions {
        jobs: 4,
        working_set: 1,
        reorder_window: 0,
        ..Default::default()
    };
    assert_eq!(*one, *memory(&tight));

    // The same assets in two archives cook once and give both archives the same bytes.
    let twice = Manifest {
        archives: vec![
            ArchiveSpec::new(Target::Memory, assets(&d, MipFilter::Kaiser)),
            ArchiveSpec::new(Target::Memory, assets(&d, MipFilter::Kaiser)),
        ],
    };
    let cache = CookOptions {
        jobs: 8,
        cache: Some(d.join("cache")),
        ..Default::default()
    };
    let both = orr_cook::cook(&twice, &cache).unwrap();
    assert_eq!(*one, *both.memory[0]);
    assert_eq!(*one, *both.memory[1]);

    let file = d.join("out.orr");
    orr_cook::cook(
        &manifest(&d, Target::File(file.clone()), MipFilter::Kaiser),
        &opts(3),
    )
    .unwrap();
    assert_eq!(*one, *std::fs::read(&file).unwrap());
    // With the window full, units wait in a scratch directory, gone after the cook.
    let spilled = d.join("spilled.orr");
    orr_cook::cook(
        &manifest(&d, Target::File(spilled.clone()), MipFilter::Kaiser),
        &CookOptions {
            jobs: 8,
            reorder_window: 0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(*one, *std::fs::read(&spilled).unwrap());
    assert!(!d.join("spilled.orr.units").exists());

    let a = Archive::from_memory(one).unwrap();
    let pages = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
        .count();
    assert!(pages >= 3, "{pages} instance pages");
    for e in a.entries() {
        a.verify(e).unwrap();
    }
}

#[test]
fn cache_links_equal_a_fresh_cook() {
    let d = dir("incremental-cache");
    write_scene(&d);
    let cache = d.join("cache");
    let with_cache = CookOptions {
        cache: Some(cache.clone()),
        ..Default::default()
    };
    let m = manifest(&d, Target::Memory, MipFilter::Kaiser);
    let fresh = orr_cook::cook(&m, &opts(0)).unwrap();
    let first = orr_cook::cook(&m, &with_cache).unwrap();
    assert_eq!(names(&first, Outcome::Cooked).len(), entry_count(&first));
    let linked = orr_cook::cook(&m, &with_cache).unwrap();
    assert!(names(&linked, Outcome::Cooked).is_empty());
    assert_eq!(names(&linked, Outcome::Cache).len(), entry_count(&linked));
    assert_eq!(*fresh.memory[0], *first.memory[0]);
    assert_eq!(*fresh.memory[0], *linked.memory[0]);

    // A file cook from the cache, as after an interrupted run, writes the same bytes.
    let file = d.join("out.orr");
    let resumed = orr_cook::cook(
        &manifest(&d, Target::File(file.clone()), MipFilter::Kaiser),
        &with_cache,
    )
    .unwrap();
    assert!(names(&resumed, Outcome::Cooked).is_empty());
    assert_eq!(*fresh.memory[0], *std::fs::read(&file).unwrap());

    let evict = CookOptions {
        cache_cap: Some(0),
        ..with_cache
    };
    orr_cook::cook(&m, &evict).unwrap();
    assert_eq!(std::fs::read_dir(&cache).unwrap().count(), 0);
}

#[test]
fn rebuilds_cook_only_what_changed() {
    let d = dir("incremental-rebuild");
    write_scene(&d);
    let file = d.join("out.orr");
    let cook = |f: MipFilter| {
        orr_cook::cook(&manifest(&d, Target::File(file.clone()), f), &opts(0)).unwrap()
    };
    let fresh = |f: MipFilter| {
        orr_cook::cook(&manifest(&d, Target::Memory, f), &opts(0))
            .unwrap()
            .memory
            .remove(0)
    };

    let first = cook(MipFilter::Kaiser);
    assert_eq!(names(&first, Outcome::Cooked).len(), entry_count(&first));
    let bytes = std::fs::read(&file).unwrap();

    // Nothing changed: every entry matches and the archive is left alone.
    let again = cook(MipFilter::Kaiser);
    assert!(!again.report.archives[0].written);
    assert_eq!(names(&again, Outcome::Archive).len(), entry_count(&again));
    assert_eq!(bytes, std::fs::read(&file).unwrap());

    // New times, same bytes.
    let past = SystemTime::UNIX_EPOCH + Duration::from_secs(1_500_000_000);
    for f in [
        "quad.gltf",
        "quad.bin",
        "a.png",
        "b.png",
        "c.png",
        "tex.png",
    ] {
        set_mtime(&d.join(f), past);
    }
    let touched = cook(MipFilter::Kaiser);
    assert!(!touched.report.archives[0].written);
    assert!(names(&touched, Outcome::Cooked).is_empty());

    // One image of material 1: only its texture cooks.
    write_png(&d.join("c.png"), 64, 9);
    let image = cook(MipFilter::Kaiser);
    assert!(image.report.archives[0].written);
    assert_eq!(
        names(&image, Outcome::Cooked),
        set(&["quad/texture/1/base_color"])
    );
    assert_eq!(*fresh(MipFilter::Kaiser), *std::fs::read(&file).unwrap());

    // Settings of one texture source.
    let settings = cook(MipFilter::Box);
    assert_eq!(names(&settings, Outcome::Cooked), set(&["tex"]));
    assert_eq!(*fresh(MipFilter::Box), *std::fs::read(&file).unwrap());

    // Geometry: the mesh, then what depends on it: the model, the instance pages placing it,
    // the scene's own at the origin and the scatter's. The layout names instance sources, not
    // pages, and stays.
    write_bin(&d.join("quad.bin"), 2.0);
    let geometry = cook(MipFilter::Box);
    let cooked = names(&geometry, Outcome::Cooked);
    let pages: BTreeSet<String> = cooked
        .iter()
        .filter(|n| n.starts_with("scatter/"))
        .cloned()
        .collect();
    assert!(!pages.is_empty());
    let whole = ModelName::WHOLE;
    let mut expected: BTreeSet<String> = [
        whole.entry("quad"),
        whole.mesh("quad"),
        orr_pack::names::page(&orr_pack::names::instances("quad", 0), [0, 0, 0], 0),
    ]
    .into();
    let quad = expected.len();
    expected.extend(pages);
    assert_eq!(cooked, expected);
    let all_pages = geometry.report.assets[3].entries.len();
    assert_eq!(cooked.len(), quad + all_pages);
    assert_eq!(*fresh(MipFilter::Box), *std::fs::read(&file).unwrap());

    // Another quality at the same compression levels cooks every texture anew, and what
    // reads them; the user entry links.
    let o = CookOptions {
        quality: Quality::Slow,
        zstd_level: Some(orr_cook::zstd_level(opts(0).quality)),
        gdeflate_level: Some(orr_cook::gdeflate_level(opts(0).quality)),
        ..opts(0)
    };
    let m = manifest(&d, Target::File(file.clone()), MipFilter::Box);
    let slow = names(&orr_cook::cook(&m, &o).unwrap(), Outcome::Cooked);
    let textures = slow
        .iter()
        .filter(|n| *n == "tex" || n.contains("/texture/"))
        .count();
    assert_eq!(textures, 5);
    assert!(!slow.contains("data"));

    // Another zstd level stores every blob anew: nothing links.
    let level = CookOptions {
        zstd_level: Some(19),
        ..opts(0)
    };
    let recompressed = orr_cook::cook(
        &manifest(&d, Target::File(file.clone()), MipFilter::Box),
        &level,
    )
    .unwrap();
    assert_eq!(
        names(&recompressed, Outcome::Cooked).len(),
        entry_count(&recompressed)
    );
}

/// An archive holding every entry in another order, as one planned under other estimates does,
/// is written anew in planned order.
#[test]
fn linked_entries_in_another_order_are_written_in_planned_order() {
    let d = dir("incremental-order");
    write_scene(&d);
    let file = d.join("out.orr");
    let m = manifest(&d, Target::File(file.clone()), MipFilter::Kaiser);
    orr_cook::cook(&m, &opts(0)).unwrap();
    let clean = std::fs::read(&file).unwrap();
    let a = Archive::from_memory(clean.clone().into()).unwrap();
    let mut entries: Vec<_> = a.entries().iter().collect();
    entries.sort_by_key(|e| Reverse(e.name.offset));
    let mut w = ArchiveWriter::create(Target::File(file.clone())).unwrap();
    for e in entries {
        w.copy_entry(&a, e).unwrap();
    }
    w.finish().unwrap();
    assert_ne!(clean, std::fs::read(&file).unwrap());

    let warm = orr_cook::cook(&m, &opts(0)).unwrap();
    assert_eq!(names(&warm, Outcome::Archive).len(), entry_count(&warm));
    assert_eq!(clean, std::fs::read(&file).unwrap());
}

#[test]
fn recook_replaces_an_archive_a_reader_holds() {
    let d = dir("incremental-reader");
    write_scene(&d);
    let file = d.join("out.orr");
    let m = manifest(&d, Target::File(file.clone()), MipFilter::Kaiser);
    orr_cook::cook(&m, &opts(0)).unwrap();
    let old_bytes = std::fs::read(&file).unwrap();
    // std opens files with delete sharing.
    let reader = Archive::open(&file).unwrap();

    write_png(&d.join("a.png"), 64, 7);
    orr_cook::cook(&m, &opts(0)).unwrap();
    let new_bytes = std::fs::read(&file).unwrap();
    assert_ne!(old_bytes, new_bytes);

    let old = Archive::from_memory(old_bytes.into()).unwrap();
    let id = AssetId::from_name("quad/texture/0/base_color");
    let read_all = |a: &Archive| {
        let e = a.find(id).unwrap();
        a.blobs(e)
            .iter()
            .map(|b| {
                let mut v = vec![0; b.raw_len as usize];
                a.read(b, &mut v).unwrap();
                v
            })
            .collect::<Vec<_>>()
    };
    assert_eq!(read_all(&reader), read_all(&old));
    for e in reader.entries() {
        reader.verify(e).unwrap();
    }
    let new = Archive::open(&file).unwrap();
    assert_ne!(read_all(&new), read_all(&old));
}

#[test]
fn manifests_load_from_toml() {
    let d = dir("incremental-toml");
    write_scene(&d);
    let path = d.join("cook.toml");
    std::fs::write(
        &path,
        r#"
[[archive]]
output = "out.orr"
cell_log2 = 7
platform = "metal"
codec = "gdeflate"

[[archive.asset]]
name = "quad"
gltf = { path = "quad.gltf", settings = { textures = { max_size = 32 }, mesh = { position_step_log2 = -10, lod = { discrete = { errors = [0.01, 0.1] } }, merge_level = 2 }, models = [{ node = "quad" }], joined = ["quad"], parts_from_attribute = { name = "_ID", parts = 4, by_section = true }, mesh_overrides = [["quad", { max_vertices = 64 }]], material_overrides = [["", { surface = 2, subsurface_radius = 0.01 }]] } }

[[archive.asset]]
name = "tex"
texture = { path = "tex.png", settings = { usage = { data = "rgba8" }, filter = "box", wrap = ["clamp", "mirror"] } }

[[archive.asset]]
name = "sky"
texture = { path = "tex.png", settings = { usage = { environment = { max_lights = 2 } } } }

[[archive.asset]]
name = "data"
user = { class = 32771, schema = 2, version = 1, bytes = [1, 2, 3] }

[[archive.asset]]
name = "scatter"
[archive.asset.instances]
prototypes = [{ model = "quad", sections = [{ hidden = true }] }]
records = [
    { position = [1.0, 2.0, 3.0], linear = { rotation = [0.0, 0.0, 0.0, 1.0], scale = [1.0, 1.0, 1.0] }, prototype = 0 },
    { position = [4.0, 5.0, 6.0], linear = [[1.0, 0.0, 0.0], [0.5, 1.0, 0.0], [0.0, 0.0, 1.0]], prototype = 0 },
]

[[archive.asset]]
name = "paint"
material = { base_color = [0.5, 0.25, 0.125], surface = 4 }
"#,
    )
    .unwrap();
    let m = Manifest::load(&path).unwrap();
    let a = &m.archives[0];
    assert_matches!(&a.output, Target::File(p) if *p == d.join("out.orr"));
    assert_eq!(a.cell_log2, 7);
    assert_eq!(a.platform, Platform::Metal);
    assert_eq!(a.codec, Some(PayloadCodec::GDeflate));
    let Source::Gltf { path: p, settings } = &a.assets[0].source else {
        panic!("gltf");
    };
    assert_eq!(*p, d.join("quad.gltf"));
    assert_eq!(settings.textures.max_size, Some(32));
    assert_eq!(settings.mesh.position_step_log2, -10);
    assert_eq!(settings.mesh.max_triangles, 128);
    assert_eq!(
        settings.mesh.lod,
        LodMode::Discrete {
            errors: vec![0.01, 0.1]
        }
    );
    assert_eq!(settings.mesh.merge_level, Some(2));
    assert_eq!(settings.models[0].node, "quad");
    assert_eq!(settings.joined, ["quad"]);
    let parts = settings.parts_from_attribute.as_ref().unwrap();
    assert_eq!(
        (parts.name.as_str(), parts.parts, parts.by_section),
        ("_ID", 4, true)
    );
    assert_eq!(settings.mesh_overrides[0].1.max_vertices, Some(64));
    let patch = &settings.material_overrides[0].1;
    assert_eq!(
        (patch.surface, patch.subsurface_radius),
        (Some(2), Some(0.01))
    );
    let Source::Texture { settings, .. } = &a.assets[1].source else {
        panic!("texture");
    };
    assert_eq!(settings.usage, Usage::Data(DataFormat::Rgba8));
    assert_eq!(settings.filter, MipFilter::Box);
    let Source::Texture { settings, .. } = &a.assets[2].source else {
        panic!("texture");
    };
    assert_eq!(
        settings.usage,
        Usage::Environment {
            light_threshold: None,
            max_lights: 2
        }
    );
    assert_matches!(
        &a.assets[3].source,
        Source::User { class: 32771, bytes, .. } if *bytes == [1, 2, 3]
    );
    let Source::Instances(i) = &a.assets[4].source else {
        panic!("instances");
    };
    assert_eq!(i.records[0].position, [1.0, 2.0, 3.0]);
    assert_matches!(i.records[0].linear, Linear::Scaled { .. });
    assert_matches!(i.records[1].linear, Linear::Matrix(_));
    assert!(i.prototypes[0].sections[0].hidden);
    let Source::Material(paint) = &a.assets[5].source else {
        panic!("material");
    };
    assert_eq!(
        (paint.base_color, paint.surface),
        (Some([0.5, 0.25, 0.125]), Some(4))
    );

    std::fs::write(&path, "[[archive]]\noutput = \"x\"\nbogus = 1\n").unwrap();
    assert_matches!(Manifest::load(&path), Err(orr_cook::Error::Manifest { .. }));
}

#[test]
fn accessors_past_their_views_fail_to_import() {
    let d = dir("incremental-accessor");
    write_scene(&d);
    let gltf = d.join("quad.gltf");
    let json = std::fs::read_to_string(&gltf).unwrap();
    let bad = json.replace(
        r#""count":6,"type":"SCALAR""#,
        r#""count":60,"type":"SCALAR""#,
    );
    assert_ne!(json, bad);
    std::fs::write(&gltf, bad).unwrap();
    let err =
        orr_cook::cook(&manifest(&d, Target::Memory, MipFilter::Kaiser), &opts(1)).unwrap_err();
    assert_matches!(
        &err,
        orr_cook::Error::Import { message, .. } if message.contains("runs past"),
        "{err}"
    );
}

/// GDeflate archives: payload blobs are GDeflate pages of at most 64 KiB in whole 4-byte
/// packets, mount blobs stay zstd, the decoded bytes equal the zstd archive's, and the keys
/// differ, so switching an archive to GDeflate recooks it.
#[test]
fn gdeflate_archives_store_payload_pages() {
    use orr_pack::Codec;

    let d = dir("incremental-gdeflate");
    write_scene(&d);
    let mut pages: Vec<u8> = b"orr pages "
        .iter()
        .copied()
        .cycle()
        .take(3 << 16)
        .collect();
    let mut x = 9u32;
    pages.extend((0..(1 << 16) + 1000).map(|_| {
        x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (x >> 24) as u8
    }));
    let spec = |output, gdeflate| {
        let mut assets = assets(&d, MipFilter::Kaiser);
        assets.push(AssetSpec {
            name: "pages".into(),
            source: Source::User {
                class: Class::USER_FIRST + 4,
                schema: 1,
                version: 1,
                bytes: pages.clone(),
            },
        });
        ArchiveSpec {
            codec: Some(match gdeflate {
                true => PayloadCodec::GDeflate,
                false => PayloadCodec::Zstd,
            }),
            ..ArchiveSpec::new(output, assets)
        }
    };
    let cooked = orr_cook::cook(
        &Manifest {
            archives: vec![spec(Target::Memory, false), spec(Target::Memory, true)],
        },
        &opts(4),
    )
    .unwrap();
    let zstd = Archive::from_memory(std::sync::Arc::clone(&cooked.memory[0])).unwrap();
    let gd = Archive::from_memory(std::sync::Arc::clone(&cooked.memory[1])).unwrap();
    let mut gdeflate_blobs = 0;
    for (z, e) in zstd.entries().iter().zip(gd.entries()) {
        assert_eq!(zstd.name(z), gd.name(e));
        assert_eq!(z.content_hash, e.content_hash, "{}", gd.name(e));
        assert_ne!(z.cook_key, e.cook_key, "{}", gd.name(e));
        gd.verify(e).unwrap();
        for b in gd.blobs(e) {
            if b.is_mount() {
                assert_ne!(b.codec(), Codec::GDeflate, "{}", gd.name(e));
            } else {
                assert_ne!(b.codec(), Codec::Zstd, "{}", gd.name(e));
            }
            if b.codec() == Codec::GDeflate {
                gdeflate_blobs += 1;
                assert!(b.chunk_raw_len() <= 64 << 10);
                assert!(gd.chunks(b).iter().all(|c| c.stored_len.is_multiple_of(4)));
            }
        }
    }
    assert!(gdeflate_blobs >= 2, "{gdeflate_blobs} GDeflate blobs");
    let e = gd
        .expect(AssetId::from_name("pages"), Class::USER_FIRST + 4, 1)
        .unwrap();
    let b = gd.blobs(e)[0];
    assert_eq!((b.codec(), b.chunk_count), (Codec::GDeflate, 5));

    let file = d.join("out.orr");
    let cook_file = |gdeflate| {
        orr_cook::cook(
            &Manifest {
                archives: vec![spec(Target::File(file.clone()), gdeflate)],
            },
            &opts(4),
        )
        .unwrap()
    };
    cook_file(false);
    let switched = cook_file(true);
    assert!(names(&switched, Outcome::Archive).is_empty());
    assert_eq!(*std::fs::read(&file).unwrap(), *cooked.memory[1]);
    let again = cook_file(true);
    assert_eq!(names(&again, Outcome::Cooked), BTreeSet::new());
}

#[test]
fn linked_imports_still_expand_assemblies() {
    let d = dir("incremental-assembly");
    let path = d.join("rack.glb");
    common_assembly::write(&path, 12, true);
    let manifest = |output: Target, n: usize| {
        let mut settings = GltfSettings::default();
        settings.mesh.assemblies = Some(AssemblySettings::default());
        let records = Vec::from_fn(n, |i| Placement {
            position: DVec3::new(10.0 * i as f64, 0.0, 5.0).to_array(),
            linear: Linear::Scaled {
                rotation: Quat::from_rotation_y(i as f32).to_array(),
                scale: [1.0; 3],
            },
            prototype: 0,
        });
        let assets = vec![
            AssetSpec {
                name: "rack".into(),
                source: Source::Gltf {
                    path: path.clone(),
                    settings,
                },
            },
            AssetSpec {
                name: "scatter".into(),
                source: Source::Instances(Instances {
                    records,
                    prototypes: vec![PrototypeSpec {
                        model: "rack".into(),
                        ..Default::default()
                    }],
                    ..Default::default()
                }),
            },
        ];
        Manifest {
            archives: vec![ArchiveSpec::new(output, assets)],
        }
    };
    let file = d.join("out.orr");
    let first = orr_cook::cook(&manifest(Target::File(file.clone()), 2), &opts(0)).unwrap();
    assert_eq!(names(&first, Outcome::Cooked).len(), entry_count(&first));

    let more = orr_cook::cook(&manifest(Target::File(file.clone()), 3), &opts(0)).unwrap();
    let cooked = names(&more, Outcome::Cooked);
    assert!(!cooked.is_empty());
    assert!(
        cooked.iter().all(|n| n.starts_with("scatter/")),
        "{cooked:?}"
    );
    assert_eq!(more.report.assets[0].assemblies[0].units[0].copies, 12);
    let fresh = orr_cook::cook(&manifest(Target::Memory, 3), &opts(0))
        .unwrap()
        .memory
        .remove(0);
    assert_eq!(*fresh, *std::fs::read(&file).unwrap());
    let a = Archive::open(&file).unwrap();
    let records = |source: &str| -> usize {
        a.entries()
            .iter()
            .filter(|e| e.class == Class::InstancePage as u16)
            .filter(|e| orr_pack::names::parse_page(a.name(e)).is_some_and(|p| p.0 == source))
            .map(|e| {
                let mut head = vec![0; a.blobs(e)[0].raw_len as usize];
                a.read(&a.blobs(e)[0], &mut head).unwrap();
                let info = orr_pack::instance::InstancePageInfo::parse(&head).unwrap();
                usize::from(info.header.record_count)
            })
            .sum()
    };
    // Each copy of the rack, and the rack the scene itself places at the origin.
    assert_eq!(records("scatter"), 3 * (1 + 12));
    assert_eq!(records(&orr_pack::names::instances("rack", 0)), 1 + 12);
}

/// A tree stage: a wood mesh on a two-joint skeleton and a leaf instancer whose instances bind
/// its second joint, at scale `scale`, the leaf a prototype of one joint holding triangles
/// over `points`, alpha-tested by image `texture` where given, as the wood is by `bark`.
fn tree_stage(path: &Path, points: &str, scale: f32, texture: Option<&str>, bark: Option<&str>) {
    let looks = |name: &str, file: Option<&str>| {
        file.map_or(String::new(), |file| {
            format!(
                r#"
    def Material "{name}"
    {{
        token outputs:surface.connect = </Tree/{name}/Surface.outputs:surface>
        def Shader "Surface"
        {{
            uniform token info:id = "UsdPreviewSurface"
            float inputs:opacity.connect = </Tree/{name}/Color.outputs:a>
            float inputs:opacityThreshold = 0.5
            token outputs:surface
        }}
        def Shader "Color"
        {{
            uniform token info:id = "UsdUVTexture"
            asset inputs:file = @{file}@
            float2 inputs:st.connect = </Tree/{name}/St.outputs:result>
            float outputs:a
        }}
        def Shader "St"
        {{
            uniform token info:id = "UsdPrimvarReader_float2"
            string inputs:varname = "st"
            float2 outputs:result
        }}
    }}"#
            )
        })
    };
    let textured = |name: &str, file: Option<&str>, uvs: &str| {
        file.map_or(String::new(), |_| {
            format!(
                r#"texCoord2f[] primvars:st = [{uvs}] (
                        interpolation = "vertex"
                    )
                    rel material:binding = </Tree/{name}>"#
            )
        })
    };
    let leaf_uvs = textured("LeafLook", texture, "(0, 0), (1, 0), (0, 1), (1, 1)");
    let bark_uvs = textured("BarkLook", bark, "(0, 0), (1, 0), (0, 1)");
    let looks = looks("BarkLook", bark) + &looks("LeafLook", texture);
    std::fs::write(
        path,
        format!(
            r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)

def Xform "Tree" (
    prepend apiSchemas = ["NaniteAssemblyRootAPI"]
)
{{
    uniform token unreal:naniteAssembly:meshType = "skeletalMesh"
    rel unreal:naniteAssembly:skeleton = </Tree/Wood/Rig>

    def SkelRoot "Wood" (
        prepend apiSchemas = ["SkelBindingAPI"]
    )
    {{
        rel skel:skeleton = </Tree/Wood/Rig>

        def Skeleton "Rig"
        {{
            uniform token[] joints = ["Trunk", "Trunk/Branch"]
            uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)), ((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 1, 0, 1))]
        }}

        def Mesh "Bark" (
            prepend apiSchemas = ["SkelBindingAPI"]
        )
        {{
            uniform token subdivisionScheme = "none"
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(0, 0, 0), (0.2, 0, 0), (0, 2, 0)]
            {bark_uvs}
            int[] primvars:skel:jointIndices = [0] (
                elementSize = 1
                interpolation = "constant"
            )
            float[] primvars:skel:jointWeights = [1] (
                elementSize = 1
                interpolation = "constant"
            )
        }}
    }}

    def PointInstancer "Leaves" (
        prepend apiSchemas = ["NaniteAssemblySkelBindingAPI"]
    )
    {{
        rel prototypes = [</Tree/Leaves/Protos/Leaf>]
        int[] protoIndices = [0, 0]
        point3f[] positions = [(0, 1, 0), (0, 1.5, 0)]
        float3[] scales = [({scale}, {scale}, {scale}), ({scale}, {scale}, {scale})]
        uniform token[] primvars:unreal:naniteAssembly:bindJoints = ["Trunk/Branch", "Trunk/Branch"] (
            elementSize = 1
            interpolation = "varying"
        )
        float[] primvars:unreal:naniteAssembly:bindJointWeights = [1, 1] (
            elementSize = 1
            interpolation = "varying"
        )

        def Scope "Protos"
        {{
            def SkelRoot "Leaf" (
                prepend apiSchemas = ["SkelBindingAPI"]
            )
            {{
                rel skel:skeleton = </Tree/Leaves/Protos/Leaf/Rig>

                def Skeleton "Rig"
                {{
                    uniform token[] joints = ["Root"]
                    uniform matrix4d[] bindTransforms = [((1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))]
                }}

                def Mesh "Blade" (
                    prepend apiSchemas = ["SkelBindingAPI"]
                )
                {{
                    int[] primvars:skel:jointIndices = [0] (
                        elementSize = 1
                        interpolation = "constant"
                    )
                    float[] primvars:skel:jointWeights = [1] (
                        elementSize = 1
                        interpolation = "constant"
                    )
                    uniform token subdivisionScheme = "none"
                    int[] faceVertexCounts = [3, 3]
                    int[] faceVertexIndices = [0, 1, 2, 0, 2, 3]
                    point3f[] points = {points}
                    {leaf_uvs}
                }}
            }}
        }}
    }}{looks}
}}
"#
        ),
    )
    .unwrap();
}

/// A cook of the [`tree_stage`]s `names` in `d`, their leaves placed as copies of one geometry.
fn trees(d: &Path, names: &[&str], output: Target) -> Manifest {
    use orr_cook::{FoliageSettings, MeshSettings};
    let settings = UsdSettings {
        parts_from_skin: true,
        mesh: MeshSettings {
            lod: LodMode::Discrete { errors: vec![0.01] },
            foliage: Some(FoliageSettings::default()),
            ..MeshSettings::default()
        },
        ..Default::default()
    };
    let asset = |n: &&str| AssetSpec {
        name: (*n).into(),
        source: Source::Usd {
            path: d.join(format!("{n}.usda")),
            settings: settings.clone(),
        },
    };
    Manifest {
        archives: vec![ArchiveSpec::new(output, names.iter().map(asset).collect())],
    }
}

/// An unchanged source whose foliage another source's edit now shares a leaf with recooks with
/// it, as a clean cook would, and one that shares nothing links, its shape with it.
#[test]
fn an_edit_that_shares_a_leaf_recooks_the_tree_it_shares_with() {
    let d = dir("incremental-family");
    let leaf = "[(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)]";
    let other = "[(0, 0, 0), (0.2, 0, 0), (0, 0.1, 0), (0, 0, 0.3)]";
    tree_stage(&d.join("a.usda"), leaf, 1.0, None, None);
    tree_stage(&d.join("b.usda"), other, 2.0, None, None);
    let own = "[(0, 0, 0), (0.3, 0, 0), (0, 0.2, 0), (0, 0, 0.1)]";
    tree_stage(&d.join("c.usda"), own, 1.0, None, None);
    let manifest = |output| trees(&d, &["a", "b", "c"], output);
    let file = d.join("out.orr");
    orr_cook::cook(&manifest(Target::File(file.clone())), &opts(0)).unwrap();
    tree_stage(&d.join("b.usda"), leaf, 2.0, None, None);
    let again = orr_cook::cook(&manifest(Target::File(file.clone())), &opts(0)).unwrap();
    assert!(
        names(&again, Outcome::Cooked)
            .iter()
            .all(|n| !n.starts_with("c/"))
    );
    let clean = orr_cook::cook(&manifest(Target::Memory), &opts(0)).unwrap();
    let a = Archive::from_memory(std::sync::Arc::clone(&clean.memory[0])).unwrap();
    assert_eq!(
        shape_count(&a),
        2,
        "the trees sharing a leaf place one shape"
    );
    assert!(*clean.memory[0] == *std::fs::read(&file).unwrap());
}

/// Trees of three files whose leaves share one geometry and one alpha-tested image place one
/// shape, that of the larger copies, though each file names its own texture of the image; and once
/// the first of them, which wrote the shape, goes, a warm cook writes the bytes a clean cook does.
#[test]
fn trees_sharing_a_textured_leaf_cook_warm_as_clean() {
    let d = dir("incremental-textured-family");
    let image = image::RgbaImage::from_fn(16, 16, |x, y| {
        image::Rgba([40, 120, 30, if (x + y) % 3 == 0 { 0 } else { 255 }])
    });
    image.save(d.join("leaf.png")).unwrap();
    image::RgbaImage::from_pixel(4, 4, image::Rgba([90, 60, 30, 255]))
        .save(d.join("bark.png"))
        .unwrap();
    let leaf = "[(0, 0, 0), (0.1, 0, 0), (0, 0.1, 0), (0, 0, 0.1)]";
    for (n, scale) in [("a", 1.0), ("b", 2.0), ("c", 2.0)] {
        // The leaf's image is the second of "b"'s.
        let bark = (n == "b").then_some("bark.png");
        let path = d.join(format!("{n}.usda"));
        tree_stage(&path, leaf, scale, Some("leaf.png"), bark);
    }
    let file = d.join("out.orr");
    orr_cook::cook(
        &trees(&d, &["a", "b", "c"], Target::File(file.clone())),
        &opts(0),
    )
    .unwrap();
    let all = Archive::from_memory(std::fs::read(&file).unwrap().into()).unwrap();
    assert_eq!(
        shape_count(&all),
        1,
        "the trees place one shape of the leaf"
    );
    let left = |output| trees(&d, &["b", "c"], output);
    let warm = orr_cook::cook(&left(Target::File(file.clone())), &opts(0)).unwrap();
    assert!(
        names(&warm, Outcome::Cooked)
            .iter()
            .all(|n| !n.starts_with("b/") && !n.starts_with("c/")),
        "the trees left link"
    );
    let clean = orr_cook::cook(&left(Target::Memory), &opts(0)).unwrap();
    assert!(*clean.memory[0] == *std::fs::read(&file).unwrap());
}

/// Meshes that differ by their size alone share the search for their parts, which a changed stage
/// doesn't repeat.
#[test]
fn a_convex_decomposition_is_made_once() {
    let d = dir("incremental-parts");
    let path = d.join("l.usda");
    let write = |sizes: &[u32]| {
        let mesh = |size: &u32| {
            format!(
                r#"
def Mesh "L{size}" (
    prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
)
{{
    uniform token physics:approximation = "convexDecomposition"
    uniform token subdivisionScheme = "none"
    float3 xformOp:scale = ({size}, {size}, {size})
    uniform token[] xformOpOrder = ["xformOp:scale"]
    point3f[] points = [(0, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0), (1, 2, 0), (0, 2, 0),
        (0, 0, 1), (2, 0, 1), (2, 1, 1), (1, 1, 1), (1, 2, 1), (0, 2, 1)]
    int[] faceVertexCounts = [6, 6, 4, 4, 4, 4, 4, 4]
    int[] faceVertexIndices = [5, 4, 3, 2, 1, 0, 6, 7, 8, 9, 10, 11, 0, 1, 7, 6, 1, 2, 8, 7,
        2, 3, 9, 8, 3, 4, 10, 9, 4, 5, 11, 10, 5, 0, 6, 11]
}}
"#
            )
        };
        let head = "#usda 1.0\n(\n    metersPerUnit = 1\n    upAxis = \"Y\"\n)\n";
        let meshes: String = sizes.iter().map(mesh).collect();
        std::fs::write(&path, format!("{head}{meshes}")).unwrap();
    };
    let hulls = |options: &CookOptions| {
        let settings = UsdSettings::default();
        let source = Source::Usd {
            path: path.clone(),
            settings,
        };
        let asset = AssetSpec {
            name: "l".into(),
            source,
        };
        let archives = vec![ArchiveSpec::new(Target::Memory, vec![asset])];
        let mut cooked = orr_cook::cook(&Manifest { archives }, options).unwrap();
        let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
        let shapes = a.entries().iter();
        let shapes = shapes.filter(|e| e.class == Class::Collision as u16);
        let hulls = shapes.map(|e| CollisionGeometry::parse(&read_blob(&a, e, 0)).unwrap());
        hulls.collect::<Vec<_>>()
    };
    let cached = CookOptions {
        cache: Some(d.join("cache")),
        ..Default::default()
    };
    write(&[1, 3]);
    let made = hulls(&cached);
    let two = |g: &CollisionGeometry| matches!(g, CollisionGeometry::Hulls(h) if h.len() == 2);
    assert!(made.len() == 2 && made.iter().all(two), "{made:?}");

    // The one entry of the cache that is no archive's, named by its key.
    let files = std::fs::read_dir(d.join("cache")).unwrap();
    let files: Vec<PathBuf> = files.map(|f| f.unwrap().path()).collect();
    let kept = |path: &&PathBuf| {
        let a = Archive::open(path).unwrap();
        a.name(&a.entries()[0]) == path.file_name().unwrap().to_str().unwrap()
    };
    let kept: Vec<&PathBuf> = files.iter().filter(kept).collect();
    let [kept] = kept[..] else {
        panic!("{kept:?}");
    };
    let e = Archive::open(kept).unwrap().entries()[0];
    let name = kept.file_name().unwrap().to_str().unwrap();
    let tetrahedron = |size: f32| {
        let corners = [
            [0.0; 3],
            [0.0, 0.0, size],
            [0.0, size, 0.0],
            [size, 0.0, 0.0],
        ];
        CollisionGeometry::Hulls(vec![corners.to_vec()])
    };
    let mut w = ArchiveWriter::create(Target::File(kept.clone())).unwrap();
    let bytes = tetrahedron(1.0).to_bytes();
    let blob = BlobIn::new(&bytes);
    w.add(name, e.class, e.schema, e.cook_key, &[blob]).unwrap();
    w.finish().unwrap();
    write(&[5]);
    assert_eq!(hulls(&cached), [tetrahedron(5.0)]);
    let force = CookOptions {
        force: true,
        ..cached.clone()
    };
    assert!(hulls(&force).iter().all(two));
    assert!(hulls(&cached).iter().all(two));
}
