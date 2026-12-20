//! A foliage model's far forms: its cards model and its proxy, with their baked card micromaps.

use orr_cook::{
    ArchiveSpec, AssetSpec, FoliageSettings, Instances, Linear, Manifest, MeshInput, MeshSettings,
    Placement, PrototypeSpec, Source,
};
use orr_math::{Affine3, Vec2, Vec3};
use orr_pack::instance::{self, InstancePageInfo, Prototype};
use orr_pack::material::Material;
use orr_pack::mesh::{self, CARD_SUPER_SAMPLE, Cluster, JointRest, MeshInfo, PageView};
use orr_pack::{Archive, AssetId, Span, Target};

/// A trunk (one opaque quad standing up) under a crown of double-sided leaf quads, each leaf a
/// tenth of a meter, tilted every way.
fn bush() -> MeshInput {
    let mut m = MeshInput::default();
    let quad = |m: &mut MeshInput, c: Vec3, u: Vec3, v: Vec3| {
        let base = m.positions.len() as u32;
        let n = u.cross(v).normalize();
        for (a, b) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            m.positions.push(c + u * (a - 0.5) + v * (b - 0.5));
            m.normals.push(n);
            m.uvs.get_or_insert_default().push(Vec2::new(a, b));
        }
        m.indices
            .extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    quad(&mut m, Vec3::new(0.0, 0.5, 0.0), Vec3::X * 0.1, Vec3::Y);
    m.sections.push(Span { first: 0, count: 6 });
    let mut seed = 7u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    for _ in 0..2000 {
        let c = Vec3::new(next() * 0.5, 1.5 + next() * 0.5, next() * 0.5);
        let u = Vec3::new(next(), next(), next()).normalize_or(Vec3::X) * 0.1;
        let v = u
            .cross(Vec3::new(next(), next(), next()))
            .normalize_or(Vec3::Z)
            * 0.1;
        quad(&mut m, c, u, v);
    }
    m.sections.push(Span {
        first: 6,
        count: m.indices.len() as u32 - 6,
    });
    m
}

fn read(a: &Archive, b: &orr_pack::Blob) -> Vec<u8> {
    let mut v = vec![0; b.raw_len as usize];
    a.read(b, &mut v).unwrap();
    v
}

#[test]
fn foliage_cooks_baked_cards_and_a_proxy() {
    let leaf = Material {
        double_sided: 1,
        ..Material::default()
    };
    let settings = MeshSettings {
        foliage: Some(FoliageSettings {
            cards_error: Some(0.2),
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                AssetSpec {
                    name: "m".into(),
                    source: Source::Mesh {
                        mesh: bush(),
                        materials: vec![Material::default(), leaf],
                        settings,
                    },
                },
                AssetSpec {
                    name: "forest".into(),
                    source: Source::Instances(Instances {
                        records: (0..4)
                            .map(|i| Placement {
                                position: [3.0 * f64::from(i), 0.0, 1.0],
                                linear: Linear::Scaled {
                                    rotation: [
                                        0.0,
                                        (0.4 * i as f32).sin(),
                                        0.0,
                                        (0.4 * i as f32).cos(),
                                    ],
                                    scale: [1.0 + 0.25 * i as f32; 3],
                                },
                                prototype: 0,
                            })
                            .collect(),
                        prototypes: vec![PrototypeSpec {
                            model: "m".into(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                },
            ],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    for e in a.entries() {
        a.verify(e).unwrap();
    }
    // Per far form: its card triangles, those with a record, the opaque micro-triangles and the
    // record sides that hold an occlusion ratio.
    let far = |name: &str| {
        let e = a.find(AssetId::from_name(name)).unwrap();
        let blobs = a.blobs(e);
        let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
        assert_eq!(
            info.sections.len(),
            3,
            "{name}: the mesh's sections, then the cards'"
        );
        let (mut cards, mut recorded, mut opaque, mut ratios) = (0, 0, 0, 0);
        for p in &info.pages {
            let mut page = vec![0; p.resident_len as usize];
            mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
            let view = PageView::new(&page, &info.header).unwrap();
            let maps = view.micromaps().unwrap();
            for c in (0..view.cluster_count()).map(|i| view.cluster(i)) {
                assert_eq!(c.flags & Cluster::CARDS != 0, c.section == 2, "{name}");
            }
            for i in 0..maps.card_count() {
                let card = maps.card(i);
                let entry = maps.entry(i);
                assert_eq!(entry.level, u16::from(card.level) + CARD_SUPER_SAMPLE);
                assert!(card.section < 2);
                let (_, records) = maps.card_data(i);
                cards += 1;
                recorded += usize::from(!records.is_empty());
                ratios += records
                    .iter()
                    .flatten()
                    .filter(|r| r.uv_ao >> 24 != 0)
                    .count();
                opaque += (0..1u32 << (2 * entry.level))
                    .filter(|&m| maps.state(i, m) == 1)
                    .count();
            }
        }
        (cards, recorded, opaque, ratios)
    };
    let (cards, recorded, opaque, ratios) = far("m/cards/mesh");
    assert!(
        cards > 0 && recorded > 0 && opaque > 0 && ratios > 0,
        "{cards} {recorded} {opaque} {ratios}"
    );
    // The proxy's records hold no occlusion ratio, which shading reads as none.
    let (cards, recorded, opaque, ratios) = far("m/proxy/mesh");
    assert_eq!(cards, 3);
    assert!(
        recorded == 3 && opaque > 0 && ratios == 0,
        "{recorded} {opaque} {ratios}"
    );
    assert!(a.find(AssetId::from_name("m/cards")).is_some());
    assert!(a.find(AssetId::from_name("m/proxy")).is_some());

    // The page's aggregate: the four copies' proxy cards, sharing the proxy's card entries.
    let page = a
        .entries()
        .iter()
        .find(|e| orr_pack::names::parse_page(a.name(e)).is_some())
        .unwrap();
    let info = InstancePageInfo::parse(&read(&a, &a.blobs(page)[0])).unwrap();
    let head = info.header;
    let aggregate = orr_pack::names::aggregate(a.name(page));
    // It stands in for the copies of "m" as the page's last record, in a partition of its own.
    let (_, records) =
        instance::decode(&read(&a, &a.blobs(page)[0]), &read(&a, &a.blobs(page)[1])).unwrap();
    let records: Vec<_> = records.collect();
    assert_eq!(records.len(), 5);
    let (last, at) = records[4];
    assert_eq!(at, Affine3::IDENTITY);
    let protos = &info.prototypes;
    assert_eq!(
        protos[usize::from(last)].model,
        AssetId::from_name(&aggregate)
    );
    assert_eq!(
        protos[usize::from(records[0].0)].flags & Prototype::AGGREGATED,
        Prototype::AGGREGATED
    );
    assert_eq!(info.partitions.last(), Some(&4));
    let proxy = a.find(AssetId::from_name("m/proxy/mesh")).unwrap();
    let proxy = MeshInfo::parse(&read(&a, &a.blobs(proxy)[0])).unwrap();
    // The proxy stands in at its error over the default 1 px, which past its still arc over
    // 2.5 px is where the sample's group starts; the largest copy is 1.75 times the model.
    let reach = proxy.header.aggregate_reach;
    assert_eq!(
        reach,
        proxy.levels[0].error.max(proxy.header.still_arc / 2.5)
    );
    assert!((head.aggregate_start - reach * 1.75).abs() < 1e-3 * reach);
    let mesh = a
        .find(AssetId::from_name(&orr_pack::names::mesh(&aggregate)))
        .unwrap();
    let blobs = a.blobs(mesh);
    let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
    let (mut triangles, mut entries) = (0, 0);
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        entries += view.micromaps().unwrap().card_count();
        triangles += (0..view.cluster_count())
            .map(|i| u32::from(view.cluster(i).tri_count))
            .sum::<u32>();
    }
    assert_eq!(triangles, 12);
    assert!(entries <= 9 * info.pages.len() as u32, "{entries}");
}

/// A plant with no leaves, every section opaque and single-sided, still takes its far forms,
/// their cards showing its first section's material as the sample's show its geometry's first.
#[test]
fn leafless_foliage_takes_far_forms_of_its_first_material() {
    let settings = MeshSettings {
        foliage: Some(FoliageSettings {
            cards_error: Some(0.2),
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let bark = Material {
        base_color: [0.3, 0.2, 0.1],
        ..Material::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "m".into(),
                source: Source::Mesh {
                    mesh: bush(),
                    materials: vec![bark, Material::default()],
                    settings,
                },
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    for name in ["m/cards", "m/proxy"] {
        let e = a.find(AssetId::from_name(name)).unwrap();
        let model = orr_pack::model::ModelInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
        let materials = &model.materials;
        assert_eq!(materials.len(), 3, "{name}");
        assert_eq!(materials[2], materials[0], "{name}: the cards' material");
    }
}

/// A tree rigged as glTF joints: a trunk joint holding a skinned trunk, eight branches up it,
/// each with a twig holding a cluster of double-sided leaves that follows it rigidly.
fn rigged_tree(path: &std::path::Path) {
    use crate::common::glb::Glb;
    let mut g = Glb::default();
    let tq = [
        [-0.1f32, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.1, 4.0, 0.0],
        [-0.1, 4.0, 0.0],
    ];
    let uv4 = [[0.0f32, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let trunk = [
        g.floats(&tq, "VEC3"),
        g.floats(&[[0.0f32, 0.0, 1.0]; 4], "VEC3"),
        g.floats(&uv4, "VEC2"),
    ];
    let jv = g.view(bytemuck::cast_slice(&[[0u8; 4]; 4]), None);
    let joints = g.accessor(jv, 5121, 4, "VEC4", "");
    let weights = g.floats(&[[1.0f32, 0.0, 0.0, 0.0]; 4], "VEC4");
    let trunk_idx = g.indices(&[0, 1, 2, 0, 2, 3]);
    let (mut lp, mut ln, mut lu, mut li) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut seed = 11u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    for _ in 0..60 {
        let c = Vec3::new(next(), next(), next()) * 0.3;
        let u = Vec3::new(next(), next(), next()).normalize_or(Vec3::X) * 0.05;
        let v = u
            .cross(Vec3::new(next(), next(), next()))
            .normalize_or(Vec3::Z)
            * 0.05;
        let n = u.cross(v).normalize();
        let base = lp.len() as u32;
        for (k, (a, b)) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
            .into_iter()
            .enumerate()
        {
            lp.push((c + u * (a - 0.5) + v * (b - 0.5)).to_array());
            ln.push(n.to_array());
            lu.push(uv4[k]);
        }
        li.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    let leaves = [
        g.floats(&lp, "VEC3"),
        g.floats(&ln, "VEC3"),
        g.floats(&lu, "VEC2"),
    ];
    let leaf_idx = g.indices(&li);
    // Joint nodes: the trunk, then the branches, then their twigs; leaf nodes; the trunk mesh.
    let mut globals = vec![Vec3::ZERO];
    let mut nodes = vec![format!(
        r#"{{"name":"trunk","children":[{}]}}"#,
        (1..=8).map(|b| b.to_string()).collect::<Vec<_>>().join(",")
    )];
    let dirs: Vec<Vec3> = (0..8)
        .map(|b| {
            let a = b as f32 * std::f32::consts::FRAC_PI_4;
            Vec3::new(a.cos(), 0.0, a.sin())
        })
        .collect();
    for b in 0..8 {
        let at = Vec3::new(0.0, 1.5 + 0.3 * b as f32, 0.0);
        globals.push(at);
        nodes.push(format!(
            r#"{{"name":"branch{b}","translation":{:?},"children":[{}]}}"#,
            at.to_array(),
            9 + b
        ));
    }
    for (b, d) in dirs.iter().enumerate() {
        globals.push(globals[1 + b] + *d * 1.2);
        nodes.push(format!(
            r#"{{"name":"twig{b}","translation":{:?},"children":[{}]}}"#,
            (*d * 1.2).to_array(),
            17 + b
        ));
    }
    for _ in 0..8 {
        nodes.push(r#"{"mesh":1}"#.into());
    }
    nodes.push(r#"{"mesh":0,"skin":0}"#.into());
    let binds: Vec<[f32; 16]> = globals
        .iter()
        .map(|&p| orr_math::Mat4::from_translation(-p).to_cols_array())
        .collect();
    let ib = g.floats(&binds, "MAT4");
    let [tp, tn, tu] = trunk;
    let [lp, ln, lu] = leaves;
    g.write(
        path,
        &format!(
            r#""scene":0,"scenes":[{{"nodes":[0,25]}}],
"nodes":[{}],
"skins":[{{"joints":[{}],"inverseBindMatrices":{ib}}}],
"materials":[{{}},{{"doubleSided":true}}],
"meshes":[{{"primitives":[{{"attributes":{{"POSITION":{tp},"NORMAL":{tn},"TEXCOORD_0":{tu},"JOINTS_0":{joints},"WEIGHTS_0":{weights}}},"indices":{trunk_idx},"material":0}}]}},
{{"primitives":[{{"attributes":{{"POSITION":{lp},"NORMAL":{ln},"TEXCOORD_0":{lu}}},"indices":{leaf_idx},"material":1}}]}}]"#,
            nodes.join(","),
            (0..17).map(|j| j.to_string()).collect::<Vec<_>>().join(",")
        ),
    );
}

/// A rigged foliage model planted densely: its source sways every joint on its own, its cards
/// model steps through part levels that merge joints into their ancestors, and its proxy
/// sways by its root alone.
#[test]
fn rigged_foliage_takes_part_levels_by_density() {
    let path = std::path::PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("rigged-tree.glb");
    rigged_tree(&path);
    let settings = orr_cook::GltfSettings {
        parts_from_skin: true,
        mesh: MeshSettings {
            foliage: Some(FoliageSettings {
                density: Some(0.05),
                // So that the small tree's swing still shows where its cards stand in.
                motion_pixels: 0.5,
                ..FoliageSettings::default()
            }),
            ..MeshSettings::default()
        },
        ..Default::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "g".into(),
                source: Source::Gltf { path, settings },
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    let info = |name: &str| {
        let e = a
            .find(AssetId::from_name(name))
            .unwrap_or_else(|| panic!("{name}"));
        MeshInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap()
    };
    let e = a.find(AssetId::from_name("g/skeleton")).unwrap();
    let skeleton = orr_pack::skeleton::SkeletonInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap();
    let joints = skeleton.joint_count();
    let joint = |name: &str| skeleton.find(name).unwrap();
    let source = info("g/mesh");
    assert_eq!(source.motion_levels.len(), 1);
    assert_eq!(source.survivors, (0..joints as u16).collect::<Vec<_>>());
    let (trunk, twig) = (
        source.joint_motion[joint("trunk")],
        source.joint_motion[joint("twig0")],
    );
    assert!(
        twig.lean > trunk.lean && twig.sway_still > 0.0,
        "{trunk:?} {twig:?}"
    );
    assert_eq!(source.joints.len(), joints);
    let rest = |name: &str| source.joints[joint(name)];
    let (trunk, twig) = (rest("trunk"), rest("twig0"));
    assert!(twig.flags & JointRest::LEAF != 0 && trunk.flags & JointRest::LEAF == 0);
    assert_eq!(
        twig.depth,
        source.joints[usize::from(twig.parent)].depth + 1
    );
    let deepest = source.joints.iter().map(|j| j.depth).max().unwrap();
    assert_eq!(source.header.deepest_joint, u32::from(deepest));

    let cards = info("g/cards/mesh");
    assert_eq!(cards.joints, source.joints);
    let levels = cards.motion_levels.len();
    assert!(levels > 1, "{levels} part levels");
    assert!(cards.motion_levels.is_sorted_by(|a, b| a.error <= b.error));
    let rows: Vec<&[u16]> = cards.survivors.chunks(joints).collect();
    let moving = |row: &[u16]| (0..joints).filter(|&j| usize::from(row[j]) == j).count();
    assert!(moving(rows[levels - 1]) < moving(rows[0]), "{rows:?}");
    for (row, motion) in rows.iter().zip(cards.joint_motion.chunks(joints)) {
        for j in 0..joints {
            if usize::from(row[j]) != j {
                assert_eq!(
                    motion[j],
                    Default::default(),
                    "a merged joint has no motion"
                );
            }
        }
    }
    let cards_error = cards.levels[0].error;

    let proxy = info("g/proxy/mesh");
    assert_eq!(proxy.motion_levels.len(), 1);
    assert_eq!(proxy.parts.len(), source.parts.len());
    let root = |j: u16| source.joints[usize::from(j)].parent == orr_pack::skeleton::NO_PARENT;
    assert!(
        proxy.survivors.iter().all(|&j| root(j)),
        "{:?}",
        proxy.survivors
    );
    assert!(
        (0..joints as u16).any(|j| root(j) && proxy.joint_motion[usize::from(j)].sway > 0.0),
        "the proxy sways by its root"
    );
    assert!(proxy.motion_levels[0].error >= cards.motion_levels[levels - 1].error);
    assert!(proxy.header.still_arc >= proxy.motion_levels[0].error);
    assert_eq!(source.header.still_arc, proxy.header.still_arc);
    assert!(
        cards_error > 0.0 && cards_error < proxy.levels[0].error,
        "{cards_error}"
    );
}
