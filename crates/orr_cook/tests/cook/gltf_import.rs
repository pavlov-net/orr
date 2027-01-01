//! glTF import beyond plain float meshes: quantized and meshopt-compressed buffers, default
//! morph weights, hidden nodes, part attributes, material extensions and overrides, model
//! selection with joined grids, and the textures a mesh cook reads (opacity for opaque-first
//! triangles and micromaps, displacement bounds).

use crate::common::float_ktx2;
use crate::common::glb;

use std::assert_matches;
use std::path::Path;

use crate::common::fresh;
use float_ktx2::float_ktx2;
use glb::{Glb, I8, U16};
use orr_cook::{
    ArchiveSpec, AssetSpec, GltfLayout, GltfSettings, LodMode, Manifest, MaterialPatch, MeshPatch,
    MeshSettings, NodeSelect, OmmSettings, PartAttribute, Source,
};
use orr_pack::material::{Material, slot};
use orr_pack::mesh::{self, Cluster, MeshInfo, PageView};
use orr_pack::model::ModelInfo;
use orr_pack::names::{Derived, ModelBase, ModelName};
use orr_pack::sound::SoundMaterial;
use orr_pack::texture::TextureInfo;
use orr_pack::{Archive, AssetId, Class, Target};

fn cook(path: &Path, settings: GltfSettings) -> orr_cook::Result<(Archive, orr_cook::CookReport)> {
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "g".into(),
                source: Source::Gltf {
                    path: path.into(),
                    settings,
                },
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default())?;
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    for e in a.entries() {
        a.verify(e).unwrap();
    }
    Ok((a, cooked.report))
}

/// glTF's linear Rec.709 `c` as the linear Rec.2020 of a cooked material.
fn rec2020(c: [f32; 3]) -> [f32; 3] {
    orr_color::rec709_to_rec2020(c.map(f64::from))
        .as_vec3()
        .to_array()
}

fn read(a: &Archive, b: &orr_pack::Blob) -> Vec<u8> {
    let mut v = vec![0; b.raw_len as usize];
    a.read(b, &mut v).unwrap();
    v
}

/// A cluster with its triangles' corner uvs and positions and its vertex normals.
type Corners = (
    Cluster,
    Vec<[[f32; 2]; 3]>,
    Vec<[[f32; 3]; 3]>,
    Vec<[f32; 3]>,
);

/// The mesh entry `name`: its info and every cluster, corner uvs from uv set `set`.
struct Cooked {
    info: MeshInfo,
    clusters: Vec<Corners>,
}

fn mesh_of(a: &Archive, name: &str, set: usize) -> Cooked {
    let e = a.find(AssetId::from_name(name)).unwrap();
    let blobs = a.blobs(e);
    let info = MeshInfo::parse(&read(a, &blobs[0])).unwrap();
    let mut clusters = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        mesh::decode_page(&read(a, &blobs[p.blob as usize]), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for i in 0..view.cluster_count() {
            let c = view.cluster(i);
            let tris = (0..u32::from(c.tri_count)).map(|t| view.triangle(&c, t).map(u32::from));
            let uvs = tris
                .clone()
                .map(|t| t.map(|v| view.uv(&c, v, set)))
                .collect();
            let pos = tris.map(|t| t.map(|v| view.position(&c, v))).collect();
            let normals = (0..u32::from(c.vertex_count))
                .map(|v| view.normal(&c, v))
                .collect();
            clusters.push((c, uvs, pos, normals));
        }
    }
    Cooked { info, clusters }
}

/// Triangle positions as bits, corners rotated so the smallest comes first.
fn triangle_set(c: &Cooked) -> Vec<[[u32; 3]; 3]> {
    let mut out: Vec<_> = c
        .clusters
        .iter()
        .flat_map(|(_, _, p, _)| p.iter())
        .map(|t| {
            let b = t.map(|v| v.map(f32::to_bits));
            let r = (0..3).min_by_key(|&i| b[i]).unwrap();
            [b[r], b[(r + 1) % 3], b[(r + 2) % 3]]
        })
        .collect();
    out.sort_unstable();
    out
}

/// A $n \times n$ grid of quads on $[0, 1]^2$ in xz, uv = xz, height from `h`.
fn grid(n: u32, h: impl Fn(f32, f32) -> f32) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let (mut p, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..=n {
        for i in 0..=n {
            let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
            p.push([u, h(u, v), v]);
            uv.push([u, v]);
        }
    }
    let w = n + 1;
    for j in 0..n {
        for i in 0..n {
            let c = j * w + i;
            idx.extend([c, c + w, c + 1, c + 1, c + w, c + w + 1]);
        }
    }
    (p, uv, idx)
}

fn encode(format: image::ImageFormat, w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    let img = image::RgbaImage::from_fn(w, h, |x, y| image::Rgba(f(x, y)));
    let mut out = std::io::Cursor::new(Vec::new());
    img.write_to(&mut out, format).unwrap();
    out.into_inner()
}

fn png(w: u32, h: u32, f: impl Fn(u32, u32) -> [u8; 4]) -> Vec<u8> {
    encode(image::ImageFormat::Png, w, h, f)
}

#[test]
fn quantized_compressed_files_cook_like_float_ones() {
    let d = fresh("gltf-quantized");
    let (pos, uv, idx) = grid(24, |u, v| 0.2 * (u * 7.0).sin() * (v * 5.0).cos());
    // Quantized: positions u16 on [0, 65535] with the node's scale and translation.
    let q: Vec<[u16; 4]> = pos
        .iter()
        .map(|p| {
            let c = p.map(|x| ((x + 0.5) * 32000.0).round() as u16);
            [c[0], c[1], c[2], 0]
        })
        .collect();
    let normals: Vec<[i8; 4]> = pos.iter().map(|_| [0, 127, 0, 0]).collect();
    let uvq: Vec<[u16; 2]> = uv
        .iter()
        .map(|t| t.map(|x| (x * 65535.0).round() as u16))
        .collect();
    let node =
        r#"{"mesh":0,"scale":[0.00003125,0.00003125,0.00003125],"translation":[-0.25,1.0,3.5]}"#;

    let mut g = Glb::default();
    let pv = g.compressed_view(bytemuck::cast_slice(&q), 8, "ATTRIBUTES", true);
    let pa = g.accessor(
        pv,
        U16,
        q.len(),
        "VEC3",
        r#","min":[0,0,0],"max":[65535,65535,65535]"#,
    );
    let nv = g.compressed_view(bytemuck::cast_slice(&normals), 4, "ATTRIBUTES", true);
    let na = g.accessor(nv, I8, normals.len(), "VEC3", r#","normalized":true"#);
    let tv = g.view(bytemuck::cast_slice(&uvq), None);
    let ta = g.accessor(tv, U16, uvq.len(), "VEC2", r#","normalized":true"#);
    let iv = g.compressed_view(bytemuck::cast_slice(&idx), 4, "TRIANGLES", false);
    let ia = g.accessor(iv, glb::U32, idx.len(), "SCALAR", "");
    let compressed = d.join("compressed.glb");
    g.write(
        &compressed,
        &format!(
            r#""extensionsUsed":["KHR_mesh_quantization","EXT_meshopt_compression"],
"extensionsRequired":["KHR_mesh_quantization","EXT_meshopt_compression"],
"scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{node}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{ta}}},"indices":{ia}}}]}}]"#
        ),
    );

    // The same values as floats.
    let mut g = Glb::default();
    let qf: Vec<[f32; 3]> = q
        .iter()
        .map(|c| [c[0], c[1], c[2]].map(f32::from))
        .collect();
    let pa = g.floats(&qf, "VEC3");
    let na = g.floats(&vec![[0.0f32, 1.0, 0.0]; qf.len()], "VEC3");
    let uvf: Vec<[f32; 2]> = uvq
        .iter()
        .map(|t| t.map(|x| f32::from(x) / 65535.0))
        .collect();
    let ta = g.floats(&uvf, "VEC2");
    let ia = g.indices(&idx);
    let plain = d.join("plain.glb");
    g.write(
        &plain,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{node}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{ta}}},"indices":{ia}}}]}}]"#
        ),
    );
    let (a, _) = cook(&compressed, GltfSettings::default()).unwrap();
    let (b, _) = cook(&plain, GltfSettings::default()).unwrap();
    let (ma, mb) = (mesh_of(&a, "g/mesh", 0), mesh_of(&b, "g/mesh", 0));
    assert_eq!(triangle_set(&ma), triangle_set(&mb));
    assert_eq!(triangle_set(&ma).len(), idx.len() / 3);
    for (_, _, _, n) in &ma.clusters {
        assert!(n.iter().all(|n| (n[1] - 1.0).abs() < 1e-4));
    }
}

#[test]
fn float_part_attributes_round_to_parts() {
    let d = fresh("gltf-parts");
    let (pos, _, idx) = grid(20, |_, _| 0.0);
    // Joint by x band, with float noise that rounds back to the band.
    let ids: Vec<[f32; 1]> = pos
        .iter()
        .enumerate()
        .map(|(i, p)| [(p[0] * 6.99).floor() + if i.is_multiple_of(3) { 0.4 } else { -0.3 }])
        .collect();
    let mut g = Glb::default();
    let pa = g.floats(&pos, "VEC3");
    let id = g.floats(&ids, "SCALAR");
    let ia = g.indices(&idx);
    let path = d.join("parts.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"_ID":{id}}},"indices":{ia}}}]}}]"#
        ),
    );
    let settings = GltfSettings {
        parts_from_attribute: Some(PartAttribute {
            name: "_ID".into(),
            parts: 9,
            ..Default::default()
        }),
        ..Default::default()
    };
    let (a, _) = cook(&path, settings).unwrap();
    let m = mesh_of(&a, "g/mesh", 0);
    assert_eq!(m.info.parts.len(), 9);
    let mut cooked = [0u32; 9];
    for (c, ..) in &m.clusters {
        cooked[usize::from(c.part)] += u32::from(c.tri_count);
    }
    // A triangle belongs to every part its corners name.
    let mut expected = [0u32; 9];
    for t in idx.chunks(3) {
        let mut v = [0, 1, 2]
            .map(|k| ids[t[k] as usize][0].round() as usize)
            .to_vec();
        v.sort_unstable();
        v.dedup();
        for value in v {
            expected[value] += 1;
        }
    }
    assert_eq!(cooked, expected);
    assert_eq!(cooked[7..], [0, 0]);
}

/// A grid skinned to two joints by x band, `base` and its child `limb`; vertex `blend`
/// splits its weight between them. A third joint, which no vertex follows, has an inverse
/// bind without an inverse.
fn rigid_skin(path: &Path, blend: Option<usize>) -> (Vec<u32>, Vec<usize>) {
    let (pos, _, idx) = grid(8, |_, _| 0.0);
    let joint: Vec<usize> = pos.iter().map(|p| usize::from(p[0] > 0.5)).collect();
    let joints: Vec<[u8; 4]> = joint.iter().map(|&j| [j as u8, 1, 0, 0]).collect();
    let weights: Vec<[f32; 4]> = Vec::from_fn(pos.len(), |i| match blend {
        Some(b) if b == i => [0.5, 0.5, 0.0, 0.0],
        _ => [1.0, 0.0, 0.0, 0.0],
    });
    let ib =
        |t: [f32; 3]| orr_math::Mat4::from_translation(-orr_math::Vec3::from(t)).to_cols_array();
    let flat = orr_math::Mat4::from_scale(orr_math::Vec3::ZERO).to_cols_array();
    let binds = [ib([0.0, 0.0, 0.25]), ib([0.5, 0.0, 0.0]), flat];
    let mut g = Glb::default();
    let pa = g.floats(&pos, "VEC3");
    let jv = g.view(bytemuck::cast_slice(&joints), None);
    let ja = g.accessor(jv, 5121, joints.len(), "VEC4", "");
    let wa = g.floats(&weights, "VEC4");
    let ba = g.floats(&binds, "MAT4");
    let ia = g.indices(&idx);
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,2,3]}}],
"nodes":[{{"name":"base","translation":[0,0,0.25],"children":[1]}},
{{"name":"limb","translation":[0.5,0,-0.25]}},{{"mesh":0,"skin":0}},{{"name":"spare"}}],
"skins":[{{"joints":[0,1,3],"inverseBindMatrices":{ba}}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"JOINTS_0":{ja},"WEIGHTS_0":{wa}}},"indices":{ia}}}]}}]"#
        ),
    );
    (idx, joint)
}

#[test]
fn single_joint_skins_cook_as_rigid_parts() {
    let d = fresh("gltf-rigid-skin");
    let path = d.join("rigid.glb");
    let (idx, joint) = rigid_skin(&path, None);
    let settings = GltfSettings {
        parts_from_skin: true,
        ..Default::default()
    };
    let (a, _) = cook(&path, settings.clone()).unwrap();
    let m = mesh_of(&a, "g/mesh", 0);
    assert_eq!(m.info.header.attributes & mesh::MeshHeader::SKIN, 0);
    let pivots: Vec<_> = m.info.parts.iter().map(|p| (p.pivot, p.joint)).collect();
    assert_eq!(
        pivots,
        [
            ([0.0; 3], 0),
            ([0.0, 0.0, 0.25], 1),
            ([0.5, 0.0, 0.0], 2),
            ([0.0; 3], 3)
        ]
    );
    // Part 0 is the still joint, which no vertex follows: both joints here take a pose.
    let mut cooked = [0u32; 3];
    for (c, ..) in &m.clusters {
        cooked[usize::from(c.part)] += u32::from(c.tri_count);
        assert_ne!(c.flags & Cluster::ANIMATED_PART, 0);
    }
    // A triangle across both joints belongs to both parts.
    let mut expected = [0u32; 3];
    for t in idx.chunks(3) {
        let mut v = [0, 1, 2].map(|k| joint[t[k] as usize]).to_vec();
        v.sort_unstable();
        v.dedup();
        for j in v {
            expected[1 + j] += 1;
        }
    }
    assert_eq!(cooked, expected);
    let model = ModelInfo::parse(&read(
        &a,
        &a.blobs(a.find(AssetId::from_name("g")).unwrap())[0],
    ));
    assert_eq!(
        model.unwrap().header.skeleton,
        AssetId::from_name("g/skeleton")
    );

    rigid_skin(&path, Some(3));
    let Err(e) = cook(&path, settings) else {
        panic!("a blended vertex cooked");
    };
    let e = e.to_string();
    assert!(e.contains("vertex 3 follows 2 joints"), "{e}");
}

/// One triangle per material, side by side.
fn per_material(g: &mut Glb, materials: usize) -> String {
    let mut prims = Vec::new();
    for m in 0..materials {
        let x = m as f32 * 2.0;
        let pos = [[x, 0.0, 0.0], [x + 1.0, 0.0, 0.0], [x, 0.0, 1.0]];
        let pa = g.floats(&pos, "VEC3");
        let na = g.floats(&[[0.0f32, 1.0, 0.0]; 3], "VEC3");
        let ia = g.indices(&[0, 2, 1]);
        prims.push(format!(
            r#"{{"attributes":{{"POSITION":{pa},"NORMAL":{na}}},"indices":{ia},"material":{m}}}"#
        ));
    }
    prims.join(",")
}

/// What sound takes a material to be made of comes from the override, then the file's tag, the
/// material's name, its base color image's name and its values.
#[test]
fn materials_settle_their_sound() {
    let write = |name: &str, tag: &str| {
        let mut g = Glb::default();
        let prims = per_material(&mut g, 6);
        let image = g.image(&png(4, 4, |_, _| [128; 4]));
        let path = fresh(name).join("sounds.glb");
        let dull = r#""pbrMetallicRoughness":{"metallicFactor":0.0}"#;
        g.write(
            &path,
            &format!(
                r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{prims}]}}],
"textures":[{{"source":0}}],
"images":[{{"bufferView":{image},"mimeType":"image/png","name":"old/plaster_diff.png"}}],
"materials":[
 {{"name":"Brick",{dull},"extras":{{"orr:sound":"concrete"}}}},
 {{"name":"Carpet_01",{dull},"extras":{{"orr:sound":"{tag}"}}}},
 {{"name":"Carpet_02",{dull}}},
 {{"name":"Material.003","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}},
 {{"name":"Material.004"}},
 {{"name":"Gold_Trim","extras":{{"orr:sound":"unknown"}}}}]"#
            ),
        );
        path
    };
    let settings = || GltfSettings {
        material_overrides: vec![(
            "Brick".into(),
            MaterialPatch {
                sound: Some(SoundMaterial::Sand),
                ..Default::default()
            },
        )],
        ..Default::default()
    };
    let (_, report) = cook(&write("gltf-sounds", "stone"), settings()).unwrap();
    let sound = |i: usize| {
        let name = format!("g/material/{i}");
        let mut entries = report.assets[0].entries.iter();
        entries.find(|e| e.name == name).unwrap().sound.unwrap()
    };
    assert_eq!(
        std::array::from_fn(sound),
        ["sand", "stone", "carpet", "plaster", "metal", "unknown"]
    );

    let error = cook(&write("gltf-sound-unknown", "stoone"), settings())
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("material 1") && error.contains("stoone"),
        "{error}"
    );
}

#[test]
fn material_extensions_map_to_openpbr() {
    let d = fresh("gltf-materials");
    let mut g = Glb::default();
    let prims = per_material(&mut g, 6);
    let path = d.join("materials.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{prims}]}}],
"extensionsUsed":["KHR_materials_clearcoat","KHR_materials_sheen","KHR_materials_specular","KHR_materials_ior","KHR_materials_anisotropy","KHR_materials_iridescence","KHR_materials_transmission","KHR_materials_volume","KHR_materials_dispersion","KHR_materials_diffuse_transmission","KHR_materials_emissive_strength"],
"extensionsRequired":["KHR_materials_clearcoat"],
"materials":[
 {{"name":"lacquer","extensions":{{
   "KHR_materials_clearcoat":{{"clearcoatFactor":0.7,"clearcoatRoughnessFactor":0.2}},
   "KHR_materials_sheen":{{"sheenColorFactor":[0.5,0.25,0.1],"sheenRoughnessFactor":0.4}},
   "KHR_materials_specular":{{"specularFactor":0.6,"specularColorFactor":[1.0,0.9,0.8]}},
   "KHR_materials_ior":{{"ior":1.7}},
   "KHR_materials_anisotropy":{{"anisotropyStrength":0.3,"anisotropyRotation":0.5}},
   "KHR_materials_iridescence":{{"iridescenceFactor":1.0,"iridescenceIor":1.25,"iridescenceThicknessMaximum":350.0}}}}}},
 {{"name":"glass","extensions":{{
   "KHR_materials_transmission":{{"transmissionFactor":0.9}},
   "KHR_materials_volume":{{"thicknessFactor":0.02,"attenuationDistance":0.5,"attenuationColor":[0.9,0.5,0.2]}},
   "KHR_materials_dispersion":{{"dispersion":0.5}}}}}},
 {{"name":"film","extensions":{{"KHR_materials_transmission":{{"transmissionFactor":1.0}}}}}},
 {{"name":"skin leaf","doubleSided":true,"extensions":{{
   "KHR_materials_diffuse_transmission":{{"diffuseTransmissionFactor":0.4,"diffuseTransmissionColorFactor":[0.3,0.8,0.2]}}}}}},
 {{"name":"lamp","emissiveFactor":[1.0,1.0,1.0],"emissiveStrength":4.0}},
 {{"name":"both","emissiveFactor":[1.0,1.0,1.0],"emissiveStrength":4.0,"extensions":{{
   "KHR_materials_emissive_strength":{{"emissiveStrength":2.0}}}}}}]"#
        ),
    );
    let settings = GltfSettings {
        material_overrides: vec![
            (
                "skin".into(),
                MaterialPatch {
                    surface: Some(3),
                    subsurface_radius: Some(0.004),
                    thin_walled: Some(0),
                    ..Default::default()
                },
            ),
            (
                "glass".into(),
                MaterialPatch {
                    transmission_scatter_anisotropy: Some(0.25),
                    ..Default::default()
                },
            ),
        ],
        ..Default::default()
    };
    let (a, report) = cook(&path, settings).unwrap();
    let m = |i: usize| {
        let e = a
            .expect(
                AssetId::from_name(&format!("g/material/{i}")),
                Class::Material as u16,
                orr_pack::material::SCHEMA,
            )
            .unwrap();
        Material::from_bytes(&read(&a, &a.blobs(e)[0])).unwrap()
    };
    let lacquer = m(0);
    assert_eq!(
        (
            lacquer.coat_weight,
            lacquer.coat_roughness,
            lacquer.coat_ior
        ),
        (0.7, 0.2, 1.5)
    );
    assert_eq!(
        (
            lacquer.fuzz_weight,
            lacquer.fuzz_color,
            lacquer.fuzz_roughness
        ),
        (1.0, rec2020([0.5, 0.25, 0.1]), 0.4)
    );
    assert_eq!(
        (lacquer.specular_weight, lacquer.specular_color),
        (0.6, rec2020([1.0, 0.9, 0.8]))
    );
    assert_eq!(lacquer.specular_ior, 1.7);
    assert_eq!(
        (lacquer.specular_anisotropy, lacquer.specular_rotation),
        (0.3, 0.5)
    );
    assert_eq!(
        (lacquer.thin_film_thickness, lacquer.thin_film_ior),
        (350.0, 1.25)
    );
    let glass = m(1);
    assert_eq!(glass.transmission_weight, 0.9);
    assert_eq!(
        (glass.transmission_color, glass.transmission_depth),
        (rec2020([0.9, 0.5, 0.2]), 0.5)
    );
    assert_eq!(glass.thin_walled, 0);
    assert_eq!(
        (
            glass.transmission_dispersion_scale,
            glass.transmission_dispersion_abbe_number
        ),
        (1.0, 40.0)
    );
    assert_eq!(glass.transmission_scatter_anisotropy, 0.25);
    let film = m(2);
    assert_eq!((film.transmission_weight, film.thin_walled), (1.0, 1));
    let leaf = m(3);
    assert_eq!(
        (leaf.subsurface_weight, leaf.subsurface_color),
        (0.4, rec2020([0.3, 0.8, 0.2]))
    );
    assert_eq!(
        (leaf.surface, leaf.subsurface_radius, leaf.thin_walled),
        (3, 0.004, 0)
    );
    assert_eq!(m(4).emission_luminance, 4.0);
    assert_eq!(m(5).emission_luminance, 2.0);

    // The patched leaf scatters below the surface of an open triangle: the cook warns.
    let warnings: Vec<&String> = report
        .assets
        .iter()
        .flat_map(|a| &a.entries)
        .flat_map(|e| &e.warnings)
        .collect();
    assert_eq!(warnings.len(), 1, "{warnings:?}");
    assert!(warnings[0].contains("section 3") && warnings[0].contains("border edges"));
}

/// Two models from one scene: a 1 m box and a 5 km slab, with their nodes' transforms.
fn rocks(path: &Path, a: &str, b: &str) {
    let mut g = Glb::default();
    let mut meshes = Vec::new();
    for size in [1.0f32, 5000.0] {
        let pos = [
            [0.0, 0.0, 0.0],
            [size, 0.0, 0.0],
            [0.0, 0.0, 0.5],
            [size, 0.3, 0.5],
        ];
        let pa = g.floats(&pos, "VEC3");
        let ia = g.indices(&[0, 2, 1, 1, 2, 3]);
        meshes.push(format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}]}}"#
        ));
    }
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1,2]}}],
"nodes":[{{"name":"rock_a","mesh":0,{a}}},{{"name":"rock_b","mesh":1,{b}}},{{"name":"stray","mesh":0}}],
"meshes":[{}]"#,
            meshes.join(",")
        ),
    );
}

#[test]
fn selected_models_join_on_one_grid() {
    let d = fresh("gltf-joined");
    let path = d.join("rocks.glb");
    rocks(
        &path,
        r#""translation":[3.0,0.5,-1.0]"#,
        r#""translation":[-2.0,0.0,0.25],"rotation":[0.0,0.70710677,0.0,0.70710677]"#,
    );
    let settings = GltfSettings {
        models: vec![NodeSelect {
            node: "rock".into(),
        }],
        joined: vec!["rock".into()],
        ..Default::default()
    };
    let (a, _) = cook(&path, settings.clone()).unwrap();
    for model in ["rock_a", "rock_b"].map(ModelName::source) {
        assert!(a.find(AssetId::from_name(&model.entry("g"))).is_some());
        let m = mesh_of(&a, &model.mesh("g"), 0);
        // The slab alone needs 2^-10 m; the box takes it too.
        assert_eq!(m.info.header.position_exponent, -10);
    }
    assert!(a.find(AssetId::from_name("g/mesh")).is_none());
    // Not joined, the box keeps the finest step; a mesh override reaches only its model.
    let (a, _) = cook(
        &path,
        GltfSettings {
            joined: Vec::new(),
            mesh_overrides: vec![(
                "rock_b".into(),
                MeshPatch {
                    position_step_log2: Some(-8),
                    ..Default::default()
                },
            )],
            ..settings.clone()
        },
    )
    .unwrap();
    let k = |name: &str| mesh_of(&a, name, 0).info.header.position_exponent;
    assert_eq!(
        (
            k(&ModelName::source("rock_a").mesh("g")),
            k(&ModelName::source("rock_b").mesh("g"))
        ),
        (-11, -8)
    );

    for (ta, tb) in [
        (
            r#""translation":[3.0001,0.5,-1.0]"#,
            r#""translation":[0.0,0.0,0.0]"#,
        ),
        (
            r#""translation":[3.0,0.5,-1.0]"#,
            r#""rotation":[0.0,0.38268343,0.0,0.9238795]"#,
        ),
        (
            r#""translation":[3.0,0.5,-1.0]"#,
            r#""scale":[2.0,2.0,2.0]"#,
        ),
    ] {
        rocks(&path, ta, tb);
        let err = cook(&path, settings.clone()).err().unwrap();
        assert_matches!(err, orr_cook::Error::Import { .. }, "{err}");
    }
}

/// Opaque triangles of a cut-out texture, sampled through `transform` (a
/// `KHR_texture_transform` object) when given, never cover cut-out texels; returns the
/// material's opacity uv transform.
fn cut_out(name: &str, transform: Option<&str>) -> [f32; 6] {
    let d = fresh(name);
    let (pos, uv, idx) = grid(32, |_, _| 0.0);
    // Opaque disc with a ragged edge, cut out elsewhere.
    let tex = png(128, 128, |x, y| {
        let (dx, dy) = (x as f32 - 60.0, y as f32 - 70.0);
        let r = (dx * dx + dy * dy).sqrt() + 4.0 * ((x * 7 + y * 3) % 5) as f32;
        let a = if r < 45.0 { 255 } else { 0 };
        [200, 180, 40, a]
    });
    let mut g = Glb::default();
    let pa = g.floats(&pos, "VEC3");
    let ta = g.floats(&uv, "VEC2");
    let ia = g.indices(&idx);
    let img = g.image(&tex);
    let path = d.join("alpha.glb");
    let ext =
        transform.map_or_default(|t| format!(r#","extensions":{{"KHR_texture_transform":{t}}}"#));
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"extensionsUsed":["KHR_texture_transform"],"extensionsRequired":["KHR_texture_transform"],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"TEXCOORD_0":{ta}}},"indices":{ia},"material":0}}]}}],
"materials":[{{"alphaMode":"MASK","alphaCutoff":0.5,"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0{ext}}}}}}}],
"textures":[{{"source":0}}],"images":[{{"bufferView":{img},"mimeType":"image/png"}}]"#
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    let e = a.find(AssetId::from_name("g/material/0")).unwrap();
    let material = Material::from_bytes(&read(&a, &a.blobs(e)[0])).unwrap();
    let t = material.uv_transforms[slot::OPACITY];
    let mapped = |p: [f32; 2]| {
        [
            (1.0 + t[0]) * p[0] + t[1] * p[1] + t[2],
            t[3] * p[0] + (1.0 + t[4]) * p[1] + t[5],
        ]
    };
    let opacity = texture_mip(&a, "g/texture/0/opacity", 0);
    let m = mesh_of(&a, "g/mesh", 0);
    let (mut opaque, mut tested) = (0, 0);
    for (c, uvs, ..) in &m.clusters {
        for (t, uv) in uvs.iter().enumerate() {
            if t < usize::from(c.alpha_first) {
                opaque += 1;
                // Bilinear samples over the triangle all pass the cutoff.
                for i in 0..=8 {
                    for j in 0..=8 - i {
                        let (b0, b1) = (i as f32 / 8.0, j as f32 / 8.0);
                        let p = [0, 1]
                            .map(|k| uv[0][k] * (1.0 - b0 - b1) + uv[1][k] * b0 + uv[2][k] * b1);
                        let p = mapped(p);
                        assert!(opacity.bilinear(p) >= 0.5, "opaque triangle samples {p:?}");
                    }
                }
            } else {
                tested += 1;
            }
        }
    }
    assert!(
        opaque > 100 && tested > 100,
        "{opaque} opaque, {tested} alpha-tested"
    );
    t
}

#[test]
fn opaque_triangles_never_cover_cut_out_texels() {
    assert_eq!(cut_out("gltf-alpha", None), [0.0; 6]);
}

/// A texture transform reaches the material and the cook's opacity reads.
#[test]
fn texture_transforms_map_the_uvs_the_cook_reads() {
    let t = r#"{"offset":[0.2,-0.1],"rotation":0.4,"scale":[0.8,1.2]}"#;
    let got = cut_out("gltf-alpha-transform", Some(t));
    let (s, c) = 0.4f32.sin_cos();
    let want = [c * 0.8 - 1.0, s * 1.2, 0.2, -s * 0.8, c * 1.2 - 1.0, -0.1];
    for (g, w) in got.iter().zip(want) {
        assert!((g - w).abs() < 1e-6, "{got:?} against {want:?}");
    }
}

/// Micromap index of barycentrics (u, v) at `level`, for the point `c0 w + c1 u + c2 v`
/// (the Vulkan specification's reference code).
fn bary_to_index(u: f32, v: f32, level: u32) -> u32 {
    let n = 1u32 << level;
    let (fu, fv) = (u.clamp(0.0, 1.0) * n as f32, v.clamp(0.0, 1.0) * n as f32);
    let (mut iu, iv) = ((fu as u32).min(n - 1), (fv as u32).min(n - 1));
    let (uf, vf) = (fu - iu as f32, fv - iv as f32);
    let iuv = iu + iv;
    if iuv >= n {
        iu -= iuv - n + 1;
    }
    let mut iw = !(iu + iv);
    if uf + vf >= 1.0 && iuv < n - 1 {
        iw = iw.wrapping_sub(1);
    }
    let mut b0 = !(iu ^ iw) & (n - 1);
    let t = (iu ^ iv) & b0;
    let mut f = t;
    f ^= f >> 1;
    f ^= f >> 2;
    f ^= f >> 4;
    f ^= f >> 8;
    let mut b1 = ((f ^ iu) & !b0) | t;
    for b in [&mut b0, &mut b1] {
        *b = (*b | (*b << 8)) & 0x00ff00ff;
        *b = (*b | (*b << 4)) & 0x0f0f0f0f;
        *b = (*b | (*b << 2)) & 0x33333333;
        *b = (*b | (*b << 1)) & 0x55555555;
    }
    b0 | (b1 << 1)
}

/// A $4 \times 4$ card atlas of 64-texel leaves with soft, ragged edges; odd cells have a one-texel
/// transparent vein through the leaf.
fn card_atlas() -> Vec<u8> {
    png(256, 256, |x, y| {
        let cell = (y / 64) * 4 + x / 64;
        let (lx, ly) = ((x % 64) as f32 + 0.5 - 32.0, (y % 64) as f32 + 0.5 - 32.0);
        let (rx, ry) = (
            14.0 + (cell % 4) as f32 * 4.0,
            26.0 - (cell / 4) as f32 * 2.0,
        );
        let d = ((lx / rx).powi(2) + (ly / ry).powi(2)).sqrt();
        let ragged = 0.08 * (((x * 13 + y * 7) % 11) as f32 / 11.0);
        let mut a = ((1.0 - d - ragged) * 6.0 + 0.3).clamp(0.0, 1.0);
        if cell % 2 == 1 && (lx - ly * 0.3).abs() < 0.5 {
            a = 0.0;
        }
        [60, 140, 40, (a * 255.0).round() as u8]
    })
}

/// `count` cards of $2 \times 2$ quads at scattered places and turns, each over one atlas cell.
fn cards(count: u32) -> (Vec<[f32; 3]>, Vec<[f32; 2]>, Vec<u32>) {
    let (mut pos, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32
    };
    for c in 0..count {
        let origin = [rand() * 4.0, rand() * 4.0, rand() * 4.0];
        let (yaw, pitch) = (rand() * std::f32::consts::TAU, rand() * 3.0 - 1.5);
        let right = [yaw.cos(), 0.0, yaw.sin()];
        let up = [
            -yaw.sin() * pitch.sin(),
            pitch.cos(),
            yaw.cos() * pitch.sin(),
        ];
        let cell = c % 16;
        let (u0, v0) = ((cell % 4) as f32 * 0.25, (cell / 4) as f32 * 0.25);
        let flip = c.is_multiple_of(3);
        let first = pos.len() as u32;
        for j in 0..3 {
            for i in 0..3 {
                let (s, t) = (i as f32 / 2.0, j as f32 / 2.0);
                pos.push([0, 1, 2].map(|a| origin[a] + 0.3 * (s * right[a] + t * up[a])));
                let s = if flip { 1.0 - s } else { s };
                uv.push([u0 + (s * 62.0 + 1.0) / 256.0, v0 + (t * 62.0 + 1.0) / 256.0]);
            }
        }
        for j in 0..2 {
            for i in 0..2 {
                let k = first + j * 3 + i;
                idx.extend([k, k + 3, k + 1, k + 1, k + 3, k + 4]);
            }
        }
    }
    (pos, uv, idx)
}

#[test]
fn micromap_states_never_contradict_the_alpha_test() {
    let d = fresh("gltf-omm");
    let (pos, uv, idx) = cards(80);
    let mut g = Glb::default();
    let pa = g.floats(&pos, "VEC3");
    let ta = g.floats(&uv, "VEC2");
    let ia = g.indices(&idx);
    let img = g.image(&card_atlas());
    let path = d.join("cards.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"TEXCOORD_0":{ta}}},"indices":{ia},"material":0}}]}}],
"materials":[{{"alphaMode":"MASK","alphaCutoff":0.3,"doubleSided":true,"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}}}}],
"textures":[{{"source":0}}],"images":[{{"bufferView":{img},"mimeType":"image/png"}}]"#
        ),
    );
    let defaults = OmmSettings::default();
    let capped = OmmSettings {
        max_level: 4,
        target_edge: 0.0,
        cluster_bytes_max: 1024,
    };
    let discrete = LodMode::Discrete {
        errors: vec![0.01, 0.05],
    };
    for (lod, omm) in [
        (discrete.clone(), defaults.clone()),
        (discrete, capped.clone()),
        (LodMode::Dag, defaults),
    ] {
        let settings = GltfSettings {
            mesh: MeshSettings {
                lod,
                omm: Some(omm.clone()),
                ..Default::default()
            },
            ..Default::default()
        };
        let (a, report) = cook(&path, settings).unwrap();
        let opacity = texture_mip(&a, "g/texture/0/opacity", 0);
        let e = a.find(AssetId::from_name("g/mesh")).unwrap();
        let blobs = a.blobs(e);
        let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
        let (mut known, mut samples, mut top_level) = (0u64, 0u64, 0);
        for p in &info.pages {
            let mut page = vec![0; p.resident_len as usize];
            mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
            let view = PageView::new(&page, &info.header).unwrap();
            let maps = view.micromaps(&[]).unwrap();
            corrupt_micromaps_are_rejected(&page, &info.header);
            for i in 0..maps.entry_count() {
                top_level = top_level.max(maps.entry(i).level);
            }
            for ci in 0..view.cluster_count() {
                let c = view.cluster(ci);
                for t in u32::from(c.alpha_first)..u32::from(c.tri_count) {
                    let index = view
                        .omm_index(&c, t)
                        .expect("alpha-tested triangles have micromaps");
                    let uv = view.triangle(&c, t).map(|v| view.uv(&c, u32::from(v), 0));
                    let level =
                        u32::try_from(index).map_or_default(|e| u32::from(maps.entry(e).level));
                    let n = (2 << level).min(32);
                    for j in 0..n {
                        for i in 0..n - j {
                            for (du, dv) in [(0.2, 0.3), (0.65, 0.25)] {
                                let (bu, bv) =
                                    ((i as f32 + du) / n as f32, (j as f32 + dv) / n as f32);
                                if bu + bv > 1.0 {
                                    continue;
                                }
                                let state = match u32::try_from(index) {
                                    Ok(e) => maps.state(e, bary_to_index(bu, bv, level)),
                                    Err(_) => (-1 - index) as u8,
                                };
                                samples += 1;
                                if state >= 2 {
                                    continue;
                                }
                                known += 1;
                                let bw = 1.0 - bu - bv;
                                let p =
                                    [0, 1].map(|k| uv[0][k] * bw + uv[1][k] * bu + uv[2][k] * bv);
                                let pass = opacity.bilinear(p) >= 0.3;
                                assert_eq!(
                                    pass,
                                    state == 1,
                                    "state {state} at {p:?}, triangle {t}"
                                );
                            }
                        }
                    }
                }
            }
        }
        assert!(
            known * 2 > samples,
            "{known} of {samples} samples in known states"
        );
        if omm == capped {
            // Unadaptive level 4 is 64 B per triangle, over the cap.
            assert!(
                top_level < omm.max_level.into(),
                "level {top_level} under the cap"
            );
        }
        let entry = report.assets[0]
            .entries
            .iter()
            .find(|e| e.name == "g/mesh")
            .unwrap();
        // The 1 KiB cap leaves the cards at low levels, about 0.6 of them unknown.
        let unknown_max = if omm == capped { 0.65 } else { 0.5 };
        for l in &entry.mesh.as_ref().unwrap().levels {
            assert!(l.omm_triangles > 0 && l.omm_bytes > 0);
            assert!(
                l.omm_unknown > 0.0 && l.omm_unknown < unknown_max,
                "unknown share {}",
                l.omm_unknown
            );
        }
    }
}

/// A usage count off by one, an entry past the page and an index past the entries each fail
/// [`PageView::micromaps`].
fn corrupt_micromaps_are_rejected(page: &[u8], mesh: &mesh::MeshHeader) {
    let h: mesh::PageHeader = bytemuck::pod_read_unaligned(&page[..size_of::<mesh::PageHeader>()]);
    let rejects = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut p = page.to_vec();
        edit(&mut p);
        PageView::new(&p, mesh).unwrap().micromaps(&[]).is_err()
    };
    let usage = std::mem::offset_of!(mesh::PageHeader, omm_usage);
    assert!(rejects(&|p| p[usage] ^= 1));
    let entry = h.omm_offset as usize;
    assert!(rejects(
        &|p| p[entry..entry + 4].copy_from_slice(&h.len.to_le_bytes())
    ));
    let view = PageView::new(page, mesh).unwrap();
    let c = (0..view.cluster_count())
        .map(|i| view.cluster(i))
        .find(|c| c.omm_first != Cluster::NO_OMM)
        .unwrap();
    let at = (h.omm_offset + c.omm_first) as usize;
    let past = view.micromaps(&[]).unwrap().entry_count() as i16;
    assert!(rejects(
        &|p| p[at..at + 2].copy_from_slice(&past.to_le_bytes())
    ));
}

/// One mip of a cooked single-channel texture: BC4 or R16.
struct Mip {
    w: u32,
    h: u32,
    texels: Vec<f32>,
}

impl Mip {
    fn texel(&self, x: i64, y: i64) -> f32 {
        let x = x.rem_euclid(i64::from(self.w)) as usize;
        let y = y.rem_euclid(i64::from(self.h)) as usize;
        self.texels[y * self.w as usize + x]
    }

    fn bilinear(&self, uv: [f32; 2]) -> f32 {
        let x = f64::from(uv[0]) * f64::from(self.w) - 0.5;
        let y = f64::from(uv[1]) * f64::from(self.h) - 0.5;
        let (fx, fy) = ((x - x.floor()) as f32, (y - y.floor()) as f32);
        let (x0, y0) = (x.floor() as i64, y.floor() as i64);
        let t = |dx, dy| self.texel(x0 + dx, y0 + dy);
        let top = t(0, 0) + (t(1, 0) - t(0, 0)) * fx;
        let bottom = t(0, 1) + (t(1, 1) - t(0, 1)) * fx;
        top + (bottom - top) * fy
    }
}

fn texture_mip(a: &Archive, name: &str, mip: u32) -> Mip {
    let e = a.find(AssetId::from_name(name)).unwrap();
    let blobs = a.blobs(e);
    let info = TextureInfo::parse(&read(a, &blobs[0])).unwrap();
    let h = info.header;
    let bytes = info
        .mip_texels(&read(a, &blobs[h.mip_blob(mip)]), mip, 0)
        .unwrap();
    let [w, hh] = h.mip_size(mip);
    let texels = if h.vk_format == orr_pack::texture::vk::R16_UNORM {
        bytes
            .chunks(2)
            .map(|c| f32::from(u16::from_le_bytes([c[0], c[1]])) / 65535.0)
            .collect()
    } else {
        let (bw, bh) = (w.div_ceil(4) as usize, hh.div_ceil(4) as usize);
        let mut out = vec![0.0; (w * hh) as usize];
        for by in 0..bh {
            for bx in 0..bw {
                let mut px = [0u8; 16];
                bcdec_rs::bc4(&bytes[(by * bw + bx) * 8..][..8], &mut px, 4, false);
                for (i, &v) in px.iter().enumerate() {
                    let (x, y) = (bx * 4 + i % 4, by * 4 + i / 4);
                    if x < w as usize && y < hh as usize {
                        out[y * w as usize + x] = f32::from(v) / 255.0;
                    }
                }
            }
        }
        out
    };
    Mip { w, h: hh, texels }
}

/// A displaced plane in two uv islands that meet at x = 0.5 with different uvs there.
fn displaced(path: &Path, tex: &[u8]) {
    let (mut pos, mut uv, mut idx) = (Vec::new(), Vec::new(), Vec::new());
    for island in 0..2u32 {
        let base = pos.len() as u32;
        let n = 12;
        for j in 0..=n {
            for i in 0..=n {
                let (u, v) = (i as f32 / n as f32, j as f32 / n as f32);
                pos.push([0.5 * (island as f32 + u), 0.0, v]);
                uv.push([0.45 * u + 0.55 * island as f32, v]);
            }
        }
        let w = n + 1;
        for j in 0..n {
            for i in 0..n {
                let c = base + j * w + i;
                idx.extend([c, c + w, c + 1, c + 1, c + w, c + w + 1]);
            }
        }
    }
    let mut g = Glb::default();
    let pa = g.floats(&pos, "VEC3");
    let na = g.floats(&vec![[0.0f32, 1.0, 0.0]; pos.len()], "VEC3");
    let ta = g.floats(&uv, "VEC2");
    let ia = g.indices(&idx);
    let img = g.image(tex);
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{ta}}},"indices":{ia},"material":0}}]}}],
"extensionsUsed":["KHR_materials_displacement"],
"materials":[{{"extensions":{{"KHR_materials_displacement":{{"displacementGeometryFactor":0.4,"displacementGeometryOffset":-0.1,"displacementGeometryTexture":{{"index":0}}}}}}}}],
"textures":[{{"source":0}}],"images":[{{"bufferView":{img},"mimeType":"image/png"}}]"#
        ),
    );
}

#[test]
fn displacement_bounds_hold_every_mip() {
    let d = fresh("gltf-displacement");
    let tex = png(64, 64, |x, y| {
        let v = (128.0 + 100.0 * ((x as f32 * 0.4).sin() * (y as f32 * 0.25).cos())) as u8;
        [v, v, v, 255]
    });
    let path = d.join("displaced.glb");
    displaced(&path, &tex);
    let (a, report) = cook(&path, GltfSettings::default()).unwrap();
    let e = a
        .find(AssetId::from_name("g/texture/0/displacement"))
        .unwrap();
    let info = TextureInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
    let mips: Vec<Mip> = (0..u32::from(info.header.mip_count))
        .map(|m| texture_mip(&a, "g/texture/0/displacement", m))
        .collect();
    assert!(mips.len() > 3);
    let e = a.find(AssetId::from_name("g/material/0")).unwrap();
    let material = Material::from_bytes(&read(&a, &a.blobs(e)[0])).unwrap();
    let m = mesh_of(&a, "g/mesh", 0);
    let half = |b: u16| half::f16::from_bits(b).to_f32();
    let mut checked = 0;
    for (c, uvs, pos, _) in &m.clusters {
        let (lo, hi) = (half(c.displacement_min), half(c.displacement_max));
        assert!(-0.1 <= lo && lo <= hi && hi <= 0.3 + 1e-3);
        let step = 2f32.powi(i32::from(m.info.header.position_exponent));
        let aabb_lo = c.anchor.map(|g| g as f32 * step);
        for (uv, p) in uvs.iter().zip(pos) {
            for (uv, p) in uv.iter().zip(p) {
                for mip in &mips {
                    let disp = material.displacement_scale * mip.bilinear(*uv)
                        + material.displacement_offset;
                    assert!(lo <= disp && disp <= hi, "{disp} outside {lo}..{hi}");
                    // Displaced along +y, the vertex stays in the rest AABB grown by the bound.
                    let y = p[1] + disp;
                    let top = aabb_lo[1] + c.local_max[1] as f32 * step;
                    assert!(aabb_lo[1] - lo.abs().max(hi.abs()) <= y);
                    assert!(y <= top + lo.abs().max(hi.abs()));
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 1000);
    // The islands' uvs at x = 0.5 sample different displacement.
    let warnings: Vec<&String> = report
        .assets
        .iter()
        .flat_map(|a| &a.entries)
        .flat_map(|e| &e.warnings)
        .collect();
    assert!(
        warnings.iter().any(|w| w.contains("uv seam")),
        "{warnings:?}"
    );

    // A declared range narrower than the texture fails.
    let settings = GltfSettings {
        material_overrides: vec![(
            String::new(),
            MaterialPatch {
                displacement_max: Some(0.1),
                ..Default::default()
            },
        )],
        ..Default::default()
    };
    let err = cook(&path, settings).err().unwrap();
    assert_matches!(err, orr_cook::Error::Mesh { .. }, "{err}");
}

#[test]
fn material_textures_bind_their_slots() {
    let d = fresh("gltf-slots");
    let noise = |seed: u32| {
        png(16, 16, move |x, y| {
            let v = ((x * 37 + y * 11 + seed * 5) % 251) as u8;
            [v, v / 2, 255 - v, v]
        })
    };
    let mut g = Glb::default();
    let prims = per_material(&mut g, 1);
    let images: Vec<usize> = (0..4).map(|i| g.image(&noise(i))).collect();
    let path = d.join("slots.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{prims}]}}],
"materials":[{{"extensions":{{
  "KHR_materials_specular":{{"specularTexture":{{"index":0}}}},
  "KHR_materials_clearcoat":{{"clearcoatFactor":0.5,"clearcoatTexture":{{"index":1}}}},
  "KHR_materials_transmission":{{"transmissionFactor":0.8,"transmissionTexture":{{"index":2}}}},
  "KHR_materials_diffuse_transmission":{{"diffuseTransmissionFactor":1.0,"diffuseTransmissionColorTexture":{{"index":3}}}}}}}}],
"textures":[{{"source":0}},{{"source":1}},{{"source":2}},{{"source":3}}],
"images":[{}]"#,
            images
                .iter()
                .map(|v| format!(r#"{{"bufferView":{v},"mimeType":"image/png"}}"#))
                .collect::<Vec<_>>()
                .join(",")
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    let e = a.find(AssetId::from_name("g/material/0")).unwrap();
    let m = Material::from_bytes(&read(&a, &a.blobs(e)[0])).unwrap();
    let roles = [
        (slot::SPECULAR_WEIGHT, "specular_weight"),
        (slot::COAT, "coat"),
        (slot::TRANSMISSION, "transmission"),
        (slot::SUBSURFACE_COLOR, "subsurface_color"),
    ];
    for (s, role) in roles {
        assert_eq!(
            m.textures[s].texture,
            AssetId::from_name(&format!("g/texture/0/{role}")),
            "{role}"
        );
    }
    // Weight factors stay in their fields, which the textures' values multiply.
    assert_eq!((m.coat_weight, m.transmission_weight), (0.5, 0.8));
    let coat = texture_mip(&a, "g/texture/0/coat", 0);
    assert!(coat.texels.iter().any(|&t| t > 0.5 + 1.0 / 255.0));
}

#[test]
fn webp_textures_replace_their_core_source() {
    let d = fresh("gltf-webp");
    let texel = |x: u32, y: u32| {
        [
            (255 - 12 * y - 3 * x) as u8,
            0,
            0,
            (64 + 8 * x + 4 * y) as u8,
        ]
    };
    let mut g = Glb::default();
    let prims = per_material(&mut g, 1);
    let webp = g.image(&encode(image::ImageFormat::WebP, 16, 16, texel));
    let fallback = g.image(&png(16, 16, |_, _| [255; 4]));
    let path = d.join("webp.glb");
    // Texture 0 falls back to an opaque PNG; texture 1 has only the WebP image.
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{prims}]}}],
"extensionsUsed":["EXT_texture_webp","KHR_materials_clearcoat"],
"extensionsRequired":["EXT_texture_webp"],
"materials":[{{"alphaMode":"BLEND","pbrMetallicRoughness":{{"baseColorTexture":{{"index":0}}}},
  "extensions":{{"KHR_materials_clearcoat":{{"clearcoatFactor":1.0,"clearcoatTexture":{{"index":1}}}}}}}}],
"textures":[{{"source":1,"extensions":{{"EXT_texture_webp":{{"source":0}}}}}},{{"extensions":{{"EXT_texture_webp":{{"source":0}}}}}}],
"images":[{{"bufferView":{webp},"mimeType":"image/webp"}},{{"bufferView":{fallback},"mimeType":"image/png"}}]"#
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    for (role, channel) in [("opacity", 3), ("coat", 0)] {
        let mip = texture_mip(&a, &format!("g/texture/0/{role}"), 0);
        for y in 0..16 {
            for x in 0..16 {
                let want = f32::from(texel(x, y)[channel]) / 255.0;
                let got = mip.texel(x.into(), y.into());
                assert!((got - want).abs() <= 4.0 / 255.0, "{role} ({x}, {y})");
            }
        }
    }
}

/// An animated WebP of $16 \times 16$ frames from lossless stills, canvas flags on, frames not
/// blended.
fn animated_webp(frames: &[Vec<u8>]) -> Vec<u8> {
    let chunk = |tag: &[u8; 4], data: &[u8]| {
        let mut c = tag.to_vec();
        c.extend((data.len() as u32).to_le_bytes());
        c.extend(data);
        c.resize(c.len().next_multiple_of(2), 0);
        c
    };
    // Canvas and frame sizes are stored minus one, in 24 bits.
    let size = [15, 0, 0, 15, 0, 0];
    let mut body = b"WEBP".to_vec();
    body.extend(chunk(b"VP8X", &[&[0x02, 0, 0, 0][..], &size].concat()));
    body.extend(chunk(b"ANIM", &[0; 6]));
    for still in frames {
        // A still is RIFF, its size and WEBP, then the frame's chunk.
        let duration = [100, 0, 0];
        let frame = [&[0; 6][..], &size, &duration, &[0x02], &still[12..]].concat();
        body.extend(chunk(b"ANMF", &frame));
    }
    let mut file = b"RIFF".to_vec();
    file.extend((body.len() as u32).to_le_bytes());
    file.extend(body);
    file
}

#[test]
fn animated_webp_warns_on_every_cook() {
    let d = fresh("gltf-webp-animated");
    let still = |v: u8, ramp: u8| {
        encode(image::ImageFormat::WebP, 16, 16, |x, _| {
            [v + ramp * x as u8, 0, 0, 255]
        })
    };
    let glb = |name: &str, webp: &[u8]| {
        let mut g = Glb::default();
        let prims = per_material(&mut g, 1);
        let image = g.image(webp);
        let path = d.join(name);
        g.write(
            &path,
            &format!(
                r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{prims}]}}],
"extensionsUsed":["EXT_texture_webp","KHR_materials_clearcoat"],
"extensionsRequired":["EXT_texture_webp"],
"materials":[{{"extensions":{{"KHR_materials_clearcoat":{{"clearcoatFactor":1.0,"clearcoatTexture":{{"index":0}}}}}}}}],
"textures":[{{"extensions":{{"EXT_texture_webp":{{"source":0}}}}}}],
"images":[{{"name":"flip","bufferView":{image},"mimeType":"image/webp"}}]"#
            ),
        );
        path
    };
    let webp = animated_webp(&[still(40, 1), still(200, 1)]);
    let varied = glb("varied.glb", &webp);
    // A flat first frame folds into the material's factor, with no texture to carry a warning.
    let flat = glb("flat.glb", &animated_webp(&[still(40, 0), still(200, 1)]));
    let (file, quiet) = (d.join("animated.webp"), d.join("still.webp"));
    std::fs::write(&file, &webp).unwrap();
    std::fs::write(&quiet, still(40, 1)).unwrap();

    let (a, _) = cook(&varied, GltfSettings::default()).unwrap();
    let mip = texture_mip(&a, "g/texture/0/coat", 0);
    for x in 0..16u8 {
        let want = f32::from(40 + x) / 255.0;
        let got = mip.texel(x.into(), 3);
        assert!((got - want).abs() <= 4.0 / 255.0, "texel {x}: {got}");
    }

    let gltf = |name: &str, path: &Path| AssetSpec {
        name: name.into(),
        source: Source::Gltf {
            path: path.into(),
            settings: GltfSettings::default(),
        },
    };
    let texture = |name: &str, path: &Path| AssetSpec {
        name: name.into(),
        source: Source::Texture {
            path: path.into(),
            settings: Default::default(),
        },
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::File(d.join("out.orr")),
            vec![
                gltf("varied", &varied),
                gltf("flat", &flat),
                texture("file", &file),
                texture("still", &quiet),
            ],
        )],
    };
    let warning =
        |image: &str| format!("image {image} is animated; only its first frame is cooked");
    // The second cook links every entry from the first's archive.
    for outcome in [orr_cook::Outcome::Cooked, orr_cook::Outcome::Archive] {
        let report = orr_cook::cook(&manifest, &Default::default())
            .unwrap()
            .report;
        let assets = &report.assets;
        assert!(
            assets
                .iter()
                .flat_map(|a| &a.entries)
                .all(|e| e.outcome == outcome)
        );
        assert_eq!(assets[0].warnings, [warning("flip")], "{outcome:?}");
        assert_eq!(assets[1].warnings, [warning("flip")], "{outcome:?}");
        assert!(!assets[1].entries.iter().any(|e| e.class == "texture"));
        assert_eq!(assets[2].warnings, [warning("file")], "{outcome:?}");
        assert!(assets[3].warnings.is_empty());
    }
}

#[test]
fn a_texture_on_texcoord_1_binds_uv_set_1_and_the_mesh_stores_it() {
    let d = fresh("gltf-texcoord-1");
    let mut g = Glb::default();
    let pos = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    let uv1 = |p: [f32; 3]| [0.25 + 0.5 * p[0], 0.5 + 0.5 * p[2]];
    let pa = g.floats(&pos, "VEC3");
    let na = g.floats(&[[0.0f32, 1.0, 0.0]; 4], "VEC3");
    let t0 = g.floats(&[[0.0f32; 2]; 4], "VEC2");
    let t1 = g.floats(&pos.map(uv1), "VEC2");
    let ia = g.indices(&[0, 2, 1, 1, 2, 3]);
    let image = g.image(&png(16, 16, |x, y| {
        [(x * 16) as u8, (y * 16) as u8, 0, 255]
    }));
    let path = d.join("texcoord1.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{t0},"TEXCOORD_1":{t1}}},"indices":{ia},"material":0}}]}}],
"materials":[{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0,"texCoord":1}}}}}}],
"textures":[{{"source":0}}],
"images":[{{"bufferView":{image},"mimeType":"image/png"}}]"#
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    let e = a.find(AssetId::from_name("g/material/0")).unwrap();
    let m = Material::from_bytes(&read(&a, &a.blobs(e)[0])).unwrap();
    assert_eq!(m.textures[slot::BASE_COLOR].uv_set, 1);
    let mesh = mesh_of(&a, "g/mesh", 1);
    assert_ne!(mesh.info.header.attributes & mesh::MeshHeader::UV1, 0);
    let corners: Vec<_> = mesh
        .clusters
        .iter()
        .flat_map(|(_, uvs, pos, _)| uvs.iter().flatten().zip(pos.iter().flatten()))
        .collect();
    assert_eq!(corners.len(), 6);
    for (got, &p) in corners {
        let want = uv1(p);
        assert!(
            (0..2).all(|k| (got[k] - want[k]).abs() < 1e-4),
            "{got:?} {want:?}"
        );
    }
}

/// A GLB whose mesh 0 is one triangle facing -z, with these nodes and scene roots.
fn triangle_nodes(path: &Path, roots: &str, nodes: &str) {
    triangle_facing(path, [0.0, 0.0, -1.0], roots, nodes);
}

fn triangle_facing(path: &Path, normal: [f32; 3], roots: &str, nodes: &str) {
    let mut g = Glb::default();
    let pa = g.floats(&TRIANGLE, "VEC3");
    let na = g.floats(&[normal; 3], "VEC3");
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":{roots}}}],"nodes":{nodes},
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"NORMAL":{na}}}}}]}}]"#
        ),
    );
}

const TRIANGLE: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 1.0]];

fn corners(c: &Cooked) -> Vec<orr_math::Vec3> {
    let tris = c.clusters.iter().flat_map(|c| c.2.iter());
    tris.flatten().map(|&p| p.into()).collect()
}

/// Asserts `c` holds a triangle's worth of corners at `want`.
fn assert_corners(c: &Cooked, want: impl IntoIterator<Item = orr_math::Vec3>) {
    let got = corners(c);
    for w in want {
        assert!(
            got.iter().any(|g| g.abs_diff_eq(w, 1e-3)),
            "{w} not among {got:?}"
        );
    }
}

fn assert_normal(c: &Cooked, want: orr_math::Vec3) {
    let mut got = c.clusters.iter().flat_map(|c| c.3.iter());
    assert!(
        got.any(|&n| orr_math::Vec3::from(n).abs_diff_eq(want, 0.01)),
        "{want} not among the normals"
    );
}

/// A flattened node keeps its surface, and a node scaled to nothing leaves the others to cook.
#[test]
fn a_flattened_node_keeps_its_surface() {
    use orr_math::{Mat3, Vec3};
    let d = fresh("gltf-zero-scale");
    let path = d.join("scaled.glb");
    let m = [
        -1.0f32, 0.5, 0.0, 0.0, 0.0, 1.0, 0.25, 0.0, 0.75, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
    ];
    triangle_nodes(
        &path,
        "[0,1,2]",
        &format!(
            r#"[{{"mesh":0,"scale":[0,0,0]}},{{"mesh":0,"scale":[2,2,0]}},{{"mesh":0,"matrix":{m:?}}}]"#
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    let c = mesh_of(&a, "g/mesh", 0);
    assert_corners(&c, [Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0]);
    assert_normal(&c, Vec3::NEG_Z);
    let linear = Mat3::from_mat4(orr_math::Mat4::from_cols_array(&m));
    assert_normal(&c, (linear.inverse().transpose() * Vec3::NEG_Z).normalize());
}

/// A collapsed transform cannot be a placement, whose inverse the renderer needs, so each one
/// bakes its surface.
#[test]
fn meshes_layout_bakes_collapsed_nodes() {
    use orr_math::Vec3;
    let d = fresh("gltf-meshes-collapsed");
    let path = d.join("scene.glb");
    triangle_nodes(
        &path,
        "[0,1,2]",
        r#"[{"mesh":0,"scale":[2,2,0],"translation":[1,0,0]},
{"mesh":0,"matrix":[1,0,0,0, 0,1,0,0, 1,1,0,0, 0,0,3,1]},
{"mesh":0,"scale":[0,0,0]}]"#,
    );
    let settings = GltfSettings {
        layout: GltfLayout::Meshes,
        ..GltfSettings::default()
    };
    let (a, _) = cook(&path, settings).unwrap();
    assert!(
        a.find(AssetId::from_name(
            &ModelName::new(ModelBase::Mesh(0)).mesh("g")
        ))
        .is_none()
    );
    let flat = mesh_of(
        &a,
        &ModelName::new(ModelBase::Mesh(0))
            .with(Derived::Baked(0))
            .mesh("g"),
        0,
    );
    assert_corners(&flat, [Vec3::ZERO, Vec3::X * 2.0, Vec3::Y * 2.0]);
    assert_normal(&flat, Vec3::NEG_Z);
    let at = |model: &str, t: Vec3| {
        let got = placements(&a, model);
        assert_eq!(got.len(), 1);
        let want = orr_math::Mat4::from_translation(t);
        assert!(got[0].abs_diff_eq(want, 0.01), "{model}: {:?}", got[0]);
    };
    at(
        &ModelName::new(ModelBase::Mesh(0))
            .with(Derived::Baked(0))
            .entry("g"),
        Vec3::X,
    );
    let sheared = mesh_of(
        &a,
        &ModelName::new(ModelBase::Mesh(0))
            .with(Derived::Baked(1))
            .mesh("g"),
        0,
    );
    assert_corners(&sheared, [Vec3::ZERO, Vec3::X, Vec3::new(1.0, 2.0, 0.0)]);
    assert_normal(&sheared, Vec3::NEG_Z);
    at(
        &ModelName::new(ModelBase::Mesh(0))
            .with(Derived::Baked(1))
            .entry("g"),
        Vec3::Z * 3.0,
    );
    at(
        &ModelName::new(ModelBase::Mesh(0))
            .with(Derived::Baked(2))
            .entry("g"),
        Vec3::ZERO,
    );
}

/// A selected model is in its node's space, which its node's own transform and those above it
/// do not enter, however they flatten. Where they flatten it, a model baked beside it takes its
/// one copy.
#[test]
fn a_selected_model_needs_no_inverse_of_its_node() {
    use orr_math::Vec3;
    let d = fresh("gltf-selected-flat");
    let path = d.join("scene.glb");
    triangle_nodes(
        &path,
        "[0,2]",
        r#"[{"scale":[2,2,0],"children":[1]},{"name":"under","mesh":0},
{"name":"on","scale":[0,0,0],"mesh":0,"children":[3]},{"mesh":0,"scale":[3,3,3]}]"#,
    );
    let select = |node: &str| NodeSelect { node: node.into() };
    let settings = GltfSettings {
        models: vec![select("under"), select("on")],
        ..GltfSettings::default()
    };
    let (a, _) = cook(&path, settings).unwrap();
    let source = TRIANGLE.map(Vec3::from);
    assert_corners(
        &mesh_of(&a, &ModelName::source("under").mesh("g"), 0),
        source,
    );
    let on = mesh_of(&a, &ModelName::source("on").mesh("g"), 0);
    assert_corners(&on, source);
    assert_corners(&on, source.map(|p| p * 3.0));
    for node in ["under", "on"] {
        let name = ModelName::source(node);
        assert!(placements(&a, &name.entry("g")).is_empty(), "{node}");
        let baked = name.with(Derived::Baked(0));
        assert_eq!(placements(&a, &baked.entry("g")).len(), 1, "{node}");
    }
    let under = ModelName::source("under").with(Derived::Baked(0));
    assert_corners(
        &mesh_of(&a, &under.mesh("g"), 0),
        source.map(|p| p * Vec3::new(2.0, 2.0, 0.0)),
    );
}

/// Rigid meshes on a named joint and on an ancestor no skin names, both flattened at rest:
/// the skeleton's matrices take their bind-space vertices to where the nodes put them.
#[test]
fn rigid_meshes_follow_joints_with_a_flattened_rest_pose() {
    use orr_math::{Affine3, Mat4, Vec3};
    let d = fresh("gltf-skin-flat");
    let path = d.join("scene.glb");
    let mut g = Glb::default();
    let pa = g.floats(&TRIANGLE, "VEC3");
    let jv = g.view(bytemuck::cast_slice(&[[0u8; 4]; 3]), None);
    let ja = g.accessor(jv, 5121, 3, "VEC4", "");
    let wa = g.floats(&[[1.0f32, 0.0, 0.0, 0.0]; 3], "VEC4");
    let ta = g.floats(&[[0.0f32], [1.0]], "SCALAR");
    let sa = g.floats(&[[2.0f32, 2.0, 0.0], [2.0, 2.0, 2.0]], "VEC3");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,4]}}],
"animations":[{{"samplers":[{{"input":{ta},"output":{sa}}}],
"channels":[{{"sampler":0,"target":{{"node":0,"path":"scale"}}}}]}}],
"nodes":[{{"name":"root","scale":[2,2,0],"children":[1,3]}},
{{"name":"hip","translation":[1,0,0],"children":[2]}},
{{"mesh":0,"translation":[0,1,0]}},{{"mesh":0,"translation":[0,0,5]}},
{{"mesh":1,"skin":0}}],
"skins":[{{"joints":[1]}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}}}}]}},
{{"primitives":[{{"attributes":{{"POSITION":{pa},"JOINTS_0":{ja},"WEIGHTS_0":{wa}}}}}]}}]"#
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    let e = a.find(AssetId::from_name("g/skeleton")).unwrap();
    let sk = orr_pack::skeleton::SkeletonInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
    assert_eq!(sk.names, ["root", "hip"]);
    let c = mesh_of(&a, "g/mesh", 0);
    let got = corners(&c);
    let t = Mat4::from_translation;
    // The flat rest pose, and a pose that unflattens the root: the depth comes back.
    for scale in [[2.0, 2.0, 0.0], [2.0, 2.0, 2.0]] {
        let mut pose = sk.rest.clone();
        pose[0].scale = scale;
        let (mut model, mut palette) = (vec![Affine3::IDENTITY; 2], vec![Affine3::IDENTITY; 2]);
        sk.model_pose(&pose, &mut model);
        sk.palette(&model, &mut palette);
        let scene = Mat4::from_scale(scale.into());
        for (skin, world) in [
            (palette[1], scene * t(Vec3::X) * t(Vec3::Y)),
            (palette[0], scene * t(Vec3::Z * 5.0)),
        ] {
            for p in TRIANGLE.map(Vec3::from) {
                let want = world.transform_point3(p);
                assert!(
                    got.iter()
                        .any(|&b| skin.transform_point3(b).abs_diff_eq(want, 1e-3)),
                    "{scale:?}: {want} not reached from {got:?}"
                );
            }
        }
    }
}

/// `1e39` is past f32: the transform is what is wrong, not a rotation.
#[test]
fn a_transform_past_f32_says_so() {
    let d = fresh("gltf-non-finite");
    let path = d.join("scene.glb");
    triangle_nodes(&path, "[0]", r#"[{"mesh":0,"scale":[1e39,1,1]}]"#);
    let settings = GltfSettings {
        layout: GltfLayout::Meshes,
        ..GltfSettings::default()
    };
    let e = cook(&path, settings).err().unwrap().to_string();
    assert!(e.contains("transform") && e.contains("not finite"), "{e}");
}

/// Rotations either side of a flattening scale leave a determinant of pure rounding, whose
/// sign f32 and f64 can disagree on. The winding and the normals have to take the same one.
#[test]
fn winding_and_normals_agree_on_flat_products() {
    use orr_math::{Quat, Vec3};
    let d = fresh("gltf-flat-products");
    let path = d.join("scene.glb");
    let count = 16;
    let (outer, inner) = (
        Vec3::new(1.0, 2.0, 3.0).normalize(),
        Vec3::new(3.0, -1.0, 2.0).normalize(),
    );
    let nodes: Vec<String> = Vec::from_fn(count, |i| {
        let angle = i as f32 * 0.4 + 0.1;
        let a = Quat::from_axis_angle(outer, angle).to_array();
        let b = Quat::from_axis_angle(inner, angle * 0.1).to_array();
        let child = 2 * i + 1;
        format!(
            r#"{{"rotation":{a:?},"scale":[2,2,0],"children":[{child}]}},{{"mesh":0,"rotation":{b:?}}}"#
        )
    });
    let roots: Vec<usize> = Vec::from_fn(count, |i| 2 * i);
    let [p, q, r] = TRIANGLE.map(Vec3::from);
    triangle_facing(
        &path,
        (q - p).cross(r - p).normalize().to_array(),
        &format!("{roots:?}"),
        &format!("[{}]", nodes.join(",")),
    );
    let settings = GltfSettings {
        layout: GltfLayout::Meshes,
        ..GltfSettings::default()
    };
    let (a, _) = cook(&path, settings).unwrap();
    for k in 0..count {
        let model = ModelName::new(ModelBase::Mesh(0)).with(Derived::Baked(k as u32));
        let c = mesh_of(&a, &model.mesh("g"), 0);
        let [p, q, r] = c.clusters[0].2[0].map(Vec3::from);
        let normal = Vec3::from(c.clusters[0].3[0]);
        assert!((q - p).cross(r - p).dot(normal) > 0.0, "product {k}");
    }
}

/// A primitive without the uv set its material reads fails in either layout, even when
/// another primitive of the mesh has it.
#[test]
fn a_primitive_without_the_uv_set_its_material_reads_warns() {
    let d = fresh("gltf-uv1-primitive");
    let mut g = Glb::default();
    let pos = [[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
    let pa = g.floats(&pos, "VEC3");
    let na = g.floats(&[[0.0f32, 0.0, 1.0]; 3], "VEC3");
    let t0 = g.floats(&[[0.0f32; 2]; 3], "VEC2");
    let t1 = g.floats(&[[0.5f32; 2]; 3], "VEC2");
    let image = g.image(&png(16, 16, |x, y| {
        [(x * 16) as u8, (y * 16) as u8, 0, 255]
    }));
    let path = d.join("uv1.glb");
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[
{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{t0},"TEXCOORD_1":{t1}}},"material":0}},
{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TEXCOORD_0":{t0}}},"material":1}}]}}],
"materials":[{{}},{{"pbrMetallicRoughness":{{"baseColorTexture":{{"index":0,"texCoord":1}}}}}}],
"textures":[{{"source":0}}],
"images":[{{"bufferView":{image},"mimeType":"image/png"}}]"#
        ),
    );
    for layout in [GltfLayout::Scene, GltfLayout::Meshes] {
        let settings = GltfSettings {
            layout,
            ..GltfSettings::default()
        };
        let (_, report) = cook(&path, settings).unwrap();
        let warnings = &report.assets[0].warnings;
        assert!(
            warnings.iter().any(|w| w.contains("TEXCOORD_1")),
            "{layout:?}: {warnings:?}"
        );
    }
}

/// A scene with a plain node and an instanced one: node `tree` carries
/// `EXT_mesh_gpu_instancing` (required) and a translation of its own.
fn instanced(path: &Path, instances: &[([f32; 3], [f32; 4], [f32; 3])]) {
    let mut g = Glb::default();
    let quad = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    let pa = g.floats(&quad, "VEC3");
    let ia = g.indices(&[0, 2, 1, 1, 2, 3]);
    let t = g.floats(&instances.iter().map(|i| i.0).collect::<Vec<_>>(), "VEC3");
    let r = g.floats(&instances.iter().map(|i| i.1).collect::<Vec<_>>(), "VEC4");
    let s = g.floats(&instances.iter().map(|i| i.2).collect::<Vec<_>>(), "VEC3");
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1]}}],
"extensionsUsed":["EXT_mesh_gpu_instancing"],"extensionsRequired":["EXT_mesh_gpu_instancing"],
"nodes":[{{"name":"ground","mesh":0,"scale":[8,1,8]}},
 {{"name":"tree","mesh":0,"translation":[10,0,0],"extensions":{{"EXT_mesh_gpu_instancing":{{"attributes":{{"TRANSLATION":{t},"ROTATION":{r},"SCALE":{s}}}}}}}}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}]}}]"#
        ),
    );
}

/// Joined, every instance's triangles stand in the scene's one mesh where its placement would
/// put them.
#[test]
fn joined_instances_are_vertices_of_their_scene() {
    let path = fresh("gltf-joined-instances").join("tree.glb");
    let still = [0.0, 0.0, 0.0, 1.0];
    let instances = [
        ([0.0, 0.0, 0.0], still, [1.0, 1.0, 1.0]),
        ([3.0, 0.5, -2.0], still, [2.0, 2.0, 2.0]),
    ];
    instanced(&path, &instances);
    let settings = GltfSettings {
        join_instances: true,
        ..GltfSettings::default()
    };
    let (a, _) = cook(&path, settings).unwrap();
    let models = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::Model as u16);
    assert_eq!(models.count(), 1);
    let bounds = mesh_of(&a, "g/mesh", 0).info.header.bounds;
    // The ground reaches 8 m from the origin, the second copy 2 m from (13, 0.5, -2).
    assert_eq!(
        (bounds.min, bounds.max),
        ([0.0, 0.0, -2.0], [15.0, 0.5, 8.0])
    );
}

#[test]
fn gpu_instancing_becomes_instance_pages() {
    let d = fresh("gltf-instancing");
    let path = d.join("forest.glb");
    let q = orr_math::Quat::from_rotation_y(0.7).to_array();
    let instances = [
        ([0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0]),
        ([3.0, 0.5, -2.0], q, [2.0, 2.0, 2.0]),
        ([300.0, 0.0, 40.0], q, [1.0, 1.5, 1.0]),
    ];
    instanced(&path, &instances);
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();

    // The instanced node is a model in its mesh's space; the scene model keeps the rest.
    let mesh = mesh_of(&a, &ModelName::source("tree").mesh("g"), 0);
    assert_eq!(mesh.info.header.bounds.max, [1.0, 0.0, 1.0]);
    assert_eq!(
        mesh_of(&a, "g/mesh", 0).info.header.bounds.max,
        [8.0, 0.0, 8.0]
    );
    let model = AssetId::from_name(&ModelName::source("tree").entry("g"));
    let pages: Vec<&orr_pack::Entry> = a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
        .collect();
    assert_eq!(pages.len(), 3, "one page per cell");
    let mut placed = Vec::new();
    for e in pages {
        assert!(a.name(e).starts_with("g/instances/"));
        let blobs = a.blobs(e);
        let head = read(&a, &blobs[0]);
        let info = orr_pack::instance::InstancePageInfo::parse(&head).unwrap();
        assert!(info.prototypes.iter().any(|p| p.model == model));
        let bytes = read(&a, &blobs[1]);
        let (cell, records) = orr_pack::instance::decode(&head, &bytes).unwrap();
        let edge = 256.0;
        for (p, m) in records {
            if info.prototypes[usize::from(p)].model != model {
                continue;
            }
            let p = m.translation + orr_math::IVec3::from(cell).as_vec3() * edge;
            placed.push((p.to_array(), m.matrix3.x_axis.to_array()));
        }
    }
    assert_eq!(placed.len(), instances.len());
    placed.sort_by(|a, b| a.0[0].total_cmp(&b.0[0]));
    for ((p, x), (t, r, s)) in placed.iter().zip(&instances) {
        let r = orr_math::Quat::from_array(*r);
        let want_p = orr_math::Vec3::from(*t) + orr_math::Vec3::new(10.0, 0.0, 0.0);
        let want_x = r * orr_math::Vec3::X * s[0];
        assert!(
            (orr_math::Vec3::from(*p) - want_p).abs().max_element() < 0.01,
            "{p:?} {want_p}"
        );
        assert!(
            (orr_math::Vec3::from(*x) - want_x).abs().max_element() < 0.01,
            "{x:?} {want_x}"
        );
    }

    // An unchanged rebuild links the pages with the rest.
    let file = d.join("forest.orr");
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::File(file.clone()),
            vec![AssetSpec {
                name: "g".into(),
                source: Source::Gltf {
                    path,
                    settings: GltfSettings::default(),
                },
            }],
        )],
    };
    let first = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let bytes = std::fs::read(&file).unwrap();
    let again = orr_cook::cook(&manifest, &Default::default()).unwrap();
    assert!(!again.report.archives[0].written);
    assert_eq!(std::fs::read(&file).unwrap(), bytes);
    let count = |c: &orr_cook::Cooked| c.report.assets[0].entries.len();
    assert_eq!(count(&again), count(&first));
}

/// Every placement of `model` in the archive's instance pages, in world space.
fn placements(a: &Archive, model: &str) -> Vec<orr_math::Mat4> {
    let id = AssetId::from_name(model);
    let mut out = Vec::new();
    for e in a
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
    {
        let blobs = a.blobs(e);
        let head = read(a, &blobs[0]);
        let info = orr_pack::instance::InstancePageInfo::parse(&head).unwrap();
        let bytes = read(a, &blobs[1]);
        let (cell, records) = orr_pack::instance::decode(&head, &bytes).unwrap();
        for (p, mut m) in records {
            if info.prototypes[usize::from(p)].model != id {
                continue;
            }
            m.translation += orr_math::IVec3::from(cell).as_vec3() * 256.0;
            out.push(m.into());
        }
    }
    out
}

#[test]
fn meshes_layout_places_each_mesh_and_keeps_shears() {
    let d = fresh("gltf-meshes");
    let path = d.join("scene.gltf");
    let mut g = Glb::default();
    let quad = [
        [0.0f32, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 1.0],
    ];
    let pv = g.compressed_view(bytemuck::cast_slice(&quad), 12, "ATTRIBUTES", true);
    let pa = g.accessor(pv, 5126, 4, "VEC3", r#","min":[0,0,0],"max":[1,0,1]"#);
    let ia = g.indices(&[0, 2, 1, 1, 2, 3]);
    let ib = g.indices(&[0, 2, 1]);
    let instances = [[2.0f32, 0.0, 0.0], [0.0, 0.0, 7.0]];
    let it = g.floats(&instances, "VEC3");
    let q = orr_math::Quat::from_rotation_y(0.6);
    let qa = q.to_array();
    g.write_split(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1,2,4]}}],
"extensionsUsed":["EXT_mesh_gpu_instancing","EXT_meshopt_compression"],
"extensionsRequired":["EXT_mesh_gpu_instancing","EXT_meshopt_compression"],
"materials":[{{"name":"a"}},{{"name":"b"}}],
"nodes":[{{"mesh":0,"translation":[5,0,0]}},
 {{"mesh":0,"rotation":{qa:?},"scale":[-1,2,1]}},
 {{"scale":[2,1,1],"children":[3]}},
 {{"mesh":1,"rotation":{qa:?}}},
 {{"mesh":1,"translation":[0,3,0],"extensions":{{"EXT_mesh_gpu_instancing":{{"attributes":{{"TRANSLATION":{it}}}}}}}}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}]}},
 {{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia},"material":1}},
  {{"attributes":{{"POSITION":{pa}}},"indices":{ib},"material":0}}]}}]"#
        ),
    );
    let settings = GltfSettings {
        layout: GltfLayout::Meshes,
        ..GltfSettings::default()
    };
    let (a, _) = cook(&path, settings).unwrap();

    let close = |got: &[orr_math::Mat4], want: &[orr_math::Mat4]| {
        assert_eq!(got.len(), want.len());
        for w in want {
            assert!(
                got.iter().any(|g| g.abs_diff_eq(*w, 0.01)),
                "{w:?} not among {got:?}"
            );
        }
    };
    let t = orr_math::Mat4::from_translation;
    let shear = orr_math::Mat4::from_scale(orr_math::Vec3::new(2.0, 1.0, 1.0))
        * orr_math::Mat4::from_quat(q);
    // A mirrored copy is placed as it is, not baked.
    close(
        &placements(&a, &ModelName::new(ModelBase::Mesh(0)).entry("g")),
        &[
            t(orr_math::Vec3::new(5.0, 0.0, 0.0)),
            orr_math::Mat4::from_scale_rotation_translation(
                orr_math::Vec3::new(-1.0, 2.0, 1.0),
                q,
                orr_math::Vec3::ZERO,
            ),
        ],
    );
    // The sheared copy shares the model of the others.
    close(
        &placements(&a, &ModelName::new(ModelBase::Mesh(1)).entry("g")),
        &[
            t(orr_math::Vec3::new(2.0, 3.0, 0.0)),
            t(orr_math::Vec3::new(0.0, 3.0, 7.0)),
            shear,
        ],
    );
    assert!(
        a.find(AssetId::from_name(
            &ModelName::new(ModelBase::Mesh(1))
                .with(Derived::Baked(0))
                .entry("g")
        ))
        .is_none()
    );
    // Sections in material order, with the second primitive's material first.
    let plain = mesh_of(&a, &ModelName::new(ModelBase::Mesh(1)).mesh("g"), 0);
    assert_eq!(plain.info.sections.len(), 2);
    let tris = |s: u16| {
        plain
            .clusters
            .iter()
            .filter(|c| c.0.section == s)
            .map(|c| c.1.len())
            .sum::<usize>()
    };
    assert_eq!((tris(0), tris(1)), (1, 2));
    let model = |name: &str| {
        let e = a.find(AssetId::from_name(name)).unwrap();
        ModelInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap()
    };
    assert_eq!(
        model(&ModelName::new(ModelBase::Mesh(1)).entry("g")).materials,
        [
            AssetId::from_name("g/material/0"),
            AssetId::from_name("g/material/1")
        ]
    );
}

/// A unit quad facing +z as a library mesh with `material`, then texture asset `texture`
/// from `pixels` ($64 \times 64$, one channel), cooked.
fn library_quad(
    material: Material,
    settings: MeshSettings,
    texture: &str,
    pixels: impl Fn(u32, u32) -> u8,
) -> Archive {
    let file = png(64, 64, |x, y| [pixels(x, y); 4]);
    library_quad_file(material, settings, texture, orr_cook::Usage::Linear1, &file)
}

/// [`library_quad`] with texture asset `texture` cooked from image file `file` as `usage`.
fn library_quad_file(
    material: Material,
    settings: MeshSettings,
    texture: &str,
    usage: orr_cook::Usage,
    file: &[u8],
) -> Archive {
    use orr_cook::{MeshInput, TextureSettings};
    use orr_math::{Vec2, Vec3};
    let path = fresh(format!("library-{texture}")).join("t.img");
    std::fs::write(&path, file).unwrap();
    let quad = MeshInput {
        positions: vec![
            Vec3::new(0.0, 0.0, 0.0),
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(1.0, 1.0, 0.0),
            Vec3::new(0.0, 1.0, 0.0),
        ],
        normals: vec![Vec3::Z; 4],
        uvs: Some(vec![
            Vec2::new(0.0, 1.0),
            Vec2::new(1.0, 1.0),
            Vec2::new(1.0, 0.0),
            Vec2::new(0.0, 0.0),
        ]),
        indices: vec![0, 1, 2, 0, 2, 3],
        sections: vec![orr_pack::Span { first: 0, count: 6 }],
        ..MeshInput::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                AssetSpec {
                    name: "quad".into(),
                    source: Source::Mesh {
                        mesh: quad,
                        materials: vec![material],
                        settings,
                    },
                },
                AssetSpec {
                    name: texture.into(),
                    source: Source::Texture {
                        path,
                        settings: TextureSettings {
                            usage,
                            ..TextureSettings::default()
                        },
                    },
                },
            ],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    assert_eq!(cooked.report.assets[0].name, "quad");
    Archive::from_memory(cooked.memory.remove(0)).unwrap()
}

#[test]
fn a_library_mesh_takes_micromaps_from_a_texture_asset_listed_after_it() {
    let mut leaf = Material {
        alpha_mode: Material::MASK,
        alpha_cutoff: 0.5,
        ..Material::default()
    };
    leaf.textures[slot::OPACITY].texture = AssetId::from_name("half");
    let a = library_quad(leaf, MeshSettings::default(), "half", |x, _| {
        if x < 40 { 255 } else { 0 }
    });
    let e = a.find(AssetId::from_name("quad/mesh")).unwrap();
    let blobs = a.blobs(e);
    let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
    let mut alpha = 0;
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for ci in 0..view.cluster_count() {
            let c = view.cluster(ci);
            for t in u32::from(c.alpha_first)..u32::from(c.tri_count) {
                alpha += 1;
                assert!(
                    view.omm_index(&c, t).is_some(),
                    "alpha-tested triangle {t} has no micromap"
                );
            }
        }
    }
    assert!(alpha > 0, "no alpha-tested triangles");
}

#[test]
fn a_statically_displaced_library_mesh_binds_its_material_without_displacement() {
    let mut bumpy = Material {
        displacement_scale: 0.05,
        displacement_max: 0.05,
        ..Material::default()
    };
    bumpy.textures[slot::DISPLACEMENT].texture = AssetId::from_name("bumps");
    let settings = MeshSettings {
        displace_static: Some(orr_cook::StaticDisplacement {
            max_edge: 0.05,
            target_error: 0.001,
        }),
        ..MeshSettings::default()
    };
    let a = library_quad(bumpy, settings, "bumps", |x, y| {
        ((x * 7 + y * 3) % 64 * 4) as u8
    });
    let e = a.find(AssetId::from_name("quad")).unwrap();
    let model = ModelInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
    assert_eq!(
        model.materials,
        vec![AssetId::from_name("quad/material/0/static")]
    );
    let e = a.find(model.materials[0]).unwrap();
    let m: Material = bytemuck::pod_read_unaligned(&read(&a, &a.blobs(e)[0]));
    assert_eq!(m.textures[slot::DISPLACEMENT].texture, AssetId::NONE);
    assert_eq!(m.displacement_scale, 0.0);
}

#[test]
fn a_library_mesh_reads_a_displacement_texture_with_negative_heights() {
    for (format, height) in [
        (ctt::Format::R16_SNORM, -0.5),
        (ctt::Format::R32G32B32A32_SFLOAT, -2.5),
    ] {
        let want = 0.1 * height;
        let mut bumpy = Material {
            displacement_scale: 0.1,
            displacement_min: -0.3,
            displacement_max: 0.1,
            ..Material::default()
        };
        bumpy.textures[slot::DISPLACEMENT].texture = AssetId::from_name("dents");
        let format = ctt::TargetFormat::Uncompressed(format);
        let file = float_ktx2(64, 64, format, false, |_, _| [height, 0.0, 0.0, 1.0]);
        let usage = orr_cook::Usage::Displacement;
        let a = library_quad_file(bumpy, MeshSettings::default(), "dents", usage, &file);
        let m = mesh_of(&a, "quad/mesh", 0);
        let half = |b: u16| half::f16::from_bits(b).to_f32();
        for (c, ..) in &m.clusters {
            let (lo, hi) = (half(c.displacement_min), half(c.displacement_max));
            assert!(lo <= want && (want..0.0).contains(&hi), "{lo}..{hi}");
        }
    }
}

/// A normal-mapped $16 \times 16$ grid whose tangents follow its uvs, except on the vertex column
/// at x = 0.5 with `seam`, where they turn 90 degrees.
fn normal_mapped(path: &Path, seam: bool) {
    let (pos, uv, idx) = grid(16, |_, _| 0.0);
    let tangents: Vec<[f32; 4]> = pos
        .iter()
        .map(|p| {
            if seam && (p[0] - 0.5).abs() < 1e-4 {
                [0.0, 0.0, 1.0, 1.0]
            } else {
                [1.0, 0.0, 0.0, 1.0]
            }
        })
        .collect();
    // Tilted toward -x everywhere, more toward the middle rows; y varies by column.
    let tex = png(64, 64, |x, y| {
        let nx = -0.3 - 0.2 * (y as f32 * 0.1).sin().abs();
        let ny = 0.4 * (x as f32 * 0.2).sin();
        let nz = (1.0 - nx * nx - ny * ny).sqrt();
        let b = |v: f32| (127.5 * v + 127.5).round() as u8;
        [b(nx), b(ny), b(nz), 255]
    });
    let mut g = Glb::default();
    let pa = g.floats(&pos, "VEC3");
    let na = g.floats(&vec![[0.0f32, 1.0, 0.0]; pos.len()], "VEC3");
    let ta = g.floats(&tangents, "VEC4");
    let ua = g.floats(&uv, "VEC2");
    let ia = g.indices(&idx);
    let img = g.image(&tex);
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa},"NORMAL":{na},"TANGENT":{ta},"TEXCOORD_0":{ua}}},"indices":{ia},"material":0}}]}}],
"materials":[{{"normalTexture":{{"index":0}}}}],
"textures":[{{"source":0}}],"images":[{{"bufferView":{img},"mimeType":"image/png"}}]"#
        ),
    );
}

#[test]
fn tangents_are_derived_unless_a_seam_turns_the_shading() {
    let d = fresh("gltf-tangents");
    let tangents = |seam: bool| {
        let path = d.join(format!("grid-{seam}.glb"));
        normal_mapped(&path, seam);
        let (a, report) = cook(&path, GltfSettings::default()).unwrap();
        let mesh = report
            .assets
            .iter()
            .flat_map(|a| &a.entries)
            .find_map(|e| e.mesh.clone())
            .unwrap();
        (a, mesh)
    };

    let (a, mesh) = tangents(false);
    let t = mesh.tangents.unwrap();
    assert!(t.derived && t.angle_p99.unwrap() <= 0.1, "{t:?}");
    assert!(t.texels >= 64 * 64);
    assert_eq!(t.bytes_saved, 4 * mesh.vertices);
    assert_eq!(
        mesh_of(&a, "g/mesh", 0).info.header.attributes & mesh::MeshHeader::TANGENT,
        0
    );

    // BC5 snorm holds x as it is: every texel tilts toward -x, by 0.3 to 0.5.
    let e = a.find(AssetId::from_name("g/texture/0/normal")).unwrap();
    let blobs = a.blobs(e);
    let info = TextureInfo::parse(&read(&a, &blobs[0])).unwrap();
    assert_eq!(info.header.vk_format, orr_pack::texture::vk::BC5_SNORM);
    let bytes = info.mip_texels(&read(&a, &blobs[1]), 0, 0).unwrap();
    for block in bytes.as_chunks::<16>().0 {
        let mut px = [0u8; 32];
        bcdec_rs::bc5(block, &mut px, 8, true);
        for xy in px.as_chunks::<2>().0 {
            let snorm = |v: u8| (f32::from(v.cast_signed()) / 127.0).max(-1.0);
            let [x, _, _] = orr_pack::texture::normal::decode(xy.map(snorm));
            assert!((-0.53..=-0.27).contains(&x), "{x}");
        }
    }

    let (a, mesh) = tangents(true);
    let t = mesh.tangents.unwrap();
    assert!(!t.derived && t.angle_p99.unwrap() > 10.0, "{t:?}");
    assert_eq!(t.bytes_saved, 0);
    assert_ne!(
        mesh_of(&a, "g/mesh", 0).info.header.attributes & mesh::MeshHeader::TANGENT,
        0
    );
}

#[test]
fn morph_targets_cook_at_each_nodes_default_weights() {
    let d = fresh("gltf-morph");
    let path = d.join("morph.glb");
    let mut g = Glb::default();
    let (pos, _, idx) = grid(1, |_, _| 0.0);
    let pa = g.floats(&pos, "VEC3");
    let da = g.floats(&[[0.0f32; 3], [0.0; 3], [0.0; 3], [0.0, 2.0, 0.0]], "VEC3");
    let ia = g.indices(&idx);
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1]}}],
"nodes":[{{"name":"quad_a","mesh":0}},{{"name":"quad_b","mesh":0,"weights":[1.0]}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia},"targets":[{{"POSITION":{da}}}]}}],"weights":[0.5]}}]"#
        ),
    );
    let settings = GltfSettings {
        models: vec![NodeSelect {
            node: "quad".into(),
        }],
        ..Default::default()
    };
    let (a, _) = cook(&path, settings).unwrap();
    let top = |name: &str| mesh_of(&a, name, 0).info.header.bounds.max[1];
    assert_eq!(
        (
            top(&ModelName::source("quad_a").mesh("g")),
            top(&ModelName::source("quad_b").mesh("g"))
        ),
        (1.0, 2.0)
    );
}

#[test]
fn weights_that_do_not_match_the_morph_targets_are_refused() {
    let d = fresh("gltf-morph-counts");
    let (pos, _, idx) = grid(1, |_, _| 0.0);
    let path = d.join("morph.glb");
    let refusal = |nodes: &str, meshes: &str| {
        let mut g = Glb::default();
        let pa = g.floats(&pos, "VEC3");
        let da = g.floats(&vec![[0.0f32, 1.0, 0.0]; pos.len()], "VEC3");
        let ia = g.indices(&idx);
        let prim = |targets: usize| {
            let target = format!(r#"{{"POSITION":{da}}}"#);
            let targets = vec![target; targets].join(",");
            format!(r#"{{"attributes":{{"POSITION":{pa}}},"indices":{ia},"targets":[{targets}]}}"#)
        };
        let meshes = meshes
            .replace(
                "PLAIN",
                &format!(r#"{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}"#),
            )
            .replace("ONE", &prim(1))
            .replace("TWO", &prim(2));
        g.write(
            &path,
            &format!(
                r#""scene":0,"scenes":[{{"nodes":[0]}}],"nodes":[{nodes}],"meshes":[{meshes}]"#
            ),
        );
        cook(&path, GltfSettings::default())
            .err()
            .map(|e| e.to_string())
    };
    let mesh_node = r#"{"mesh":0}"#;
    // A primitive without targets beside one with them is valid, and takes no weights.
    assert_eq!(
        refusal(mesh_node, r#"{"primitives":[PLAIN,ONE],"weights":[0.5]}"#),
        None
    );
    assert_eq!(
        refusal(
            r#"{"mesh":0,"weights":[0.5,0.5]}"#,
            r#"{"primitives":[TWO]}"#
        ),
        None
    );
    for (nodes, meshes, want) in [
        (
            mesh_node,
            r#"{"primitives":[TWO],"weights":[0.5]}"#,
            "mesh 0: 1 weights for 2",
        ),
        (
            mesh_node,
            r#"{"primitives":[ONE],"weights":[0.5,0.5]}"#,
            "mesh 0: 2 weights for 1",
        ),
        (
            mesh_node,
            r#"{"primitives":[PLAIN],"weights":[0.5]}"#,
            "mesh 0: 1 weights for 0",
        ),
        (
            r#"{"mesh":0,"weights":[1.0]}"#,
            r#"{"primitives":[TWO]}"#,
            "node 0: 1 weights for 2",
        ),
        (
            r#"{"mesh":0,"weights":[1.0]}"#,
            r#"{"primitives":[PLAIN]}"#,
            "node 0: 1 weights for 0",
        ),
        (
            r#"{"weights":[1.0]}"#,
            r#"{"primitives":[ONE]}"#,
            "node 0: 1 weights for 0",
        ),
        (
            mesh_node,
            r#"{"primitives":[ONE,TWO]}"#,
            "mesh 0: primitives differ",
        ),
    ] {
        let got = refusal(nodes, meshes).unwrap_or_else(|| panic!("{nodes} {meshes} cooked"));
        assert!(got.contains(want), "{got}");
    }
}

#[test]
fn hidden_nodes_hide_their_subtrees() {
    let d = fresh("gltf-visibility");
    let path = d.join("hidden.glb");
    let mut g = Glb::default();
    let (pos, _, idx) = grid(1, |_, _| 0.0);
    let pa = g.floats(&pos, "VEC3");
    let ia = g.indices(&idx);
    let hide = r#""extensions":{"KHR_node_visibility":{"visible":false}}"#;
    let shown = r#""extensions":{"KHR_node_visibility":{"visible":true}}"#;
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1,2]}}],
"extensionsUsed":["KHR_node_visibility"],"extensionsRequired":["KHR_node_visibility"],
"nodes":[{{"mesh":0}},{{"mesh":0,"translation":[10,0,0],"children":[3],{hide}}},
 {{"mesh":0,"translation":[20,0,0],"visible":false}},{{"mesh":0,"translation":[0,0,5],{shown}}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}]}}]"#
        ),
    );
    let (a, _) = cook(&path, GltfSettings::default()).unwrap();
    assert_eq!(
        mesh_of(&a, "g/mesh", 0).info.header.bounds.max,
        [1.0, 0.0, 1.0]
    );
}

#[test]
fn a_model_pattern_that_matches_only_hidden_nodes_says_so() {
    let d = fresh("gltf-select-hidden");
    let path = d.join("hidden.glb");
    let mut g = Glb::default();
    let (pos, _, idx) = grid(1, |_, _| 0.0);
    let pa = g.floats(&pos, "VEC3");
    let ia = g.indices(&idx);
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1]}}],
"nodes":[{{"name":"shown","mesh":0,"children":[3]}},
 {{"name":"off","mesh":0,"visible":false,"children":[2]}},
 {{"name":"off_child","mesh":0}},{{"name":"kid","mesh":0}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}]}}]"#
        ),
    );
    let error = |patterns: &[&str]| {
        let settings = GltfSettings {
            models: patterns
                .iter()
                .map(|p| NodeSelect { node: (*p).into() })
                .collect(),
            ..Default::default()
        };
        cook(&path, settings).map(|_| ()).unwrap_err().to_string()
    };
    let hidden = error(&["off"]);
    assert!(
        hidden.contains(r#"matches only hidden nodes: ["off", "off_child"]"#),
        "{hidden}"
    );
    let nested = error(&["shown", "kid"]);
    assert!(
        nested.contains(r#"matches only nodes inside other selected models: ["kid"]"#),
        "{nested}"
    );
    let missing = error(&["nothing"]);
    assert!(
        missing.contains("matches no node") && !missing.contains("hidden"),
        "{missing}"
    );
}

/// glTF cameras cook into the layout's camera records as glTF 2.0's Cameras section defines
/// them: each looks down its node's −Z axis with +Y up, `yfov` is the vertical field of view
/// and `znear` the near plane, which the node's scale, uniform or not, leaves as they are (the
/// view takes only its rotation and translation); the record is that field of view, with the
/// `aspectRatio` where there is one. A name taken gains the node's index. An
/// orthographic camera, a mirrored one and one whose `zfar` is not beyond its `znear` are not
/// cooked, and they and a `zfar` warn.
#[test]
fn gltf_cameras_cook_into_layout_records() {
    use orr_math::{DQuat, DVec3, Quat};
    use orr_pack::layout::{CameraFrame, CameraSource, LayoutInfo};

    let d = fresh("gltf-cameras");
    let path = d.join("cameras.glb");
    let mut g = Glb::default();
    let pa = g.floats(
        &[[0.0f32, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        "VEC3",
    );
    let ia = g.indices(&[0, 1, 2]);
    let turn = DQuat::from_rotation_y(30f64.to_radians());
    let [x, y, z, w] = turn.to_array();
    g.write(
        &path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,1,2,4,5,6,7]}}],
"nodes":[
  {{"mesh":0}},
  {{"name":"Shot","camera":0,"translation":[1,2,3],"rotation":[{x},{y},{z},{w}]}},
  {{"name":"Rig","scale":[2,3,4],"translation":[0,0,5],"children":[3]}},
  {{"camera":1}},
  {{"name":"Top","camera":2}},
  {{"name":"Mirror","camera":0,"scale":[-1,1,1]}},
  {{"name":"Shot","camera":3,"translation":[0,1,0]}},
  {{"name":"Crossed","camera":4}}
],
"cameras":[
  {{"type":"perspective","perspective":{{"yfov":0.8,"znear":0.1,"aspectRatio":2.0}}}},
  {{"name":"Lens","type":"perspective","perspective":{{"yfov":1.0,"znear":0.05,"zfar":100}}}},
  {{"type":"orthographic","orthographic":{{"xmag":1,"ymag":1,"znear":0.1,"zfar":10}}}},
  {{"type":"perspective","perspective":{{"yfov":1.0,"znear":0.1}}}},
  {{"type":"perspective","perspective":{{"yfov":1.0,"znear":0.1,"zfar":0.05}}}}
],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{pa}}},"indices":{ia}}}]}}]"#
        ),
    );
    let (a, report) = cook(&path, GltfSettings::default()).unwrap();
    let e = a
        .find(AssetId::from_name(&orr_pack::names::layout("g")))
        .unwrap();
    let info = LayoutInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
    let cameras = &info.partitions[0].cameras;

    let want = [
        CameraSource {
            name: "Shot".into(),
            position: DVec3::new(1.0, 2.0, 3.0),
            rotation: turn.as_quat(),
            near: 0.1,
            frame: CameraFrame::Fov {
                fov_y: 0.8,
                aspect: Some(2.0),
            },
        },
        // Named after its camera; the view takes no scale of the rig's, uniform or not. With no
        // `aspectRatio` the aspect is the output's.
        CameraSource {
            name: "Lens".into(),
            position: DVec3::new(0.0, 0.0, 5.0),
            rotation: Quat::IDENTITY,
            near: 0.05,
            frame: CameraFrame::Fov {
                fov_y: 1.0,
                aspect: None,
            },
        },
        // A second node of a name taken gains its index.
        CameraSource {
            name: "Shot (node 6)".into(),
            position: DVec3::Y,
            rotation: Quat::IDENTITY,
            near: 0.1,
            frame: CameraFrame::Fov {
                fov_y: 1.0,
                aspect: None,
            },
        },
    ];
    assert_eq!(cameras.len(), want.len(), "{cameras:?}");
    for (c, w) in cameras.iter().zip(&want) {
        assert!(
            c.name == w.name
                && c.position.abs_diff_eq(w.position, 1e-6)
                && c.rotation.abs_diff_eq(w.rotation, 1e-6)
                && c.near == w.near
                && c.frame == w.frame,
            "{c:?}\nwant {w:?}"
        );
    }
    let warnings = &report.assets[0].warnings;
    for node in [
        "camera Top:",
        "camera Mirror:",
        "camera Lens: zfar",
        "camera Crossed:",
    ] {
        assert!(
            warnings.iter().any(|w| w.starts_with(node)),
            "no warning {node}: {warnings:?}"
        );
    }
}
