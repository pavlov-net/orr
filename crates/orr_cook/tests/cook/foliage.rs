//! A foliage model's far forms: its cards model and its proxy, with their baked card micromaps.

use crate::common::{fresh, shape_count};

use orr_cook::{
    ArchiveSpec, AssetSpec, FoliageSettings, Instances, Linear, Manifest, MeshInput, MeshSettings,
    Placement, PrototypeSpec, Source,
};
use orr_math::{Affine3, Vec2, Vec3};
use orr_pack::cards::{CARD_SUPER_SAMPLE, CardSet};
use orr_pack::instance::{self, InstancePageInfo, Prototype};
use orr_pack::material::{Material, slot};
use orr_pack::mesh::{self, Cluster, JointRest, MeshInfo, PageView};
use orr_pack::{Archive, AssetId, Span, Target};

/// A trunk (one opaque quad standing up) under a dense crown of double-sided leaf quads, each leaf
/// a tenth of a meter, tilted every way.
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
        let c = Vec3::new(next() * 0.25, 1.5 + next() * 0.25, next() * 0.25);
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

/// Blob 0 of each card set mesh `info` names.
fn card_sets(a: &Archive, info: &MeshInfo) -> Vec<Vec<u8>> {
    let schema = orr_pack::cards::SCHEMA;
    let class = orr_pack::Class::Cards as u16;
    (info.card_sets.iter())
        .map(|r| read(a, &a.blobs(a.expect(r.set, class, schema).unwrap())[0]))
        .collect()
}

#[test]
fn foliage_cooks_baked_cards_and_a_proxy() {
    let leaf = Material {
        double_sided: 1,
        ..Material::default()
    };
    let settings = MeshSettings {
        foliage: Some(FoliageSettings {
            cards_error: Some(0.06),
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
                        // The same four copies in two cells, whose pages' aggregates name one
                        // card set.
                        records: (0..8)
                            .map(|j| {
                                let (i, cell) = (j % 4, f64::from(j / 4));
                                Placement {
                                    position: [3.0 * f64::from(i) + 300.0 * cell, 0.0, 1.0],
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
                                }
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
    // Per far form: its card triangles, those with a record and the opaque micro-triangles.
    let far = |name: &str| {
        let e = a.find(AssetId::from_name(name)).unwrap();
        let blobs = a.blobs(e);
        let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
        assert_eq!(
            info.sections.len(),
            3,
            "{name}: the mesh's sections, then the cards'"
        );
        let sets = card_sets(&a, &info);
        let sets: Vec<CardSet<'_>> = sets.iter().map(|b| CardSet::parse(b).unwrap()).collect();
        let counts: Vec<u32> = sets.iter().map(CardSet::card_count).collect();
        assert!(info.card_sections.iter().all(|&s| s < 2), "{name}");
        for p in &info.pages {
            let mut page = vec![0; p.resident_len as usize];
            mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
            let view = PageView::new(&page, &info.header).unwrap();
            view.micromaps(&counts).unwrap();
            for c in (0..view.cluster_count()).map(|i| view.cluster(i)) {
                assert_eq!(c.flags & Cluster::CARDS != 0, c.section == 2, "{name}");
            }
        }
        let (mut cards, mut recorded, mut opaque) = (0, 0, 0);
        for set in &sets {
            for i in 0..set.card_count() {
                let card = set.card(i);
                let entry = set.entry(i);
                assert_eq!(entry.level, u16::from(card.level) + CARD_SUPER_SAMPLE);
                let (_, records) = set.card_data(i);
                cards += 1;
                recorded += usize::from(!records.is_empty());
                opaque += (0..1u32 << (2 * entry.level))
                    .filter(|&m| set.state(i, m) == 1)
                    .count();
            }
        }
        (cards, recorded, opaque)
    };
    let (cards, recorded, opaque) = far("m/cards/mesh");
    assert!(
        cards > 0 && recorded > 0 && opaque > 0,
        "{cards} {recorded} {opaque}"
    );
    let (cards, recorded, opaque) = far("m/proxy/mesh");
    assert_eq!(cards, 3);
    assert!(recorded == 3 && opaque > 0, "{recorded} {opaque}");
    assert!(a.find(AssetId::from_name("m/cards")).is_some());
    assert!(a.find(AssetId::from_name("m/proxy")).is_some());

    // Each page's aggregate: the four copies' proxy cards, naming the proxy's card set.
    let pages: Vec<_> = (a.entries().iter())
        .filter(|e| orr_pack::names::parse_page(a.name(e)).is_some())
        .collect();
    assert_eq!(pages.len(), 2);
    let page = pages[0];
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
    // The proxy stands in at its error over the default 1 px, which, past where its copies stop
    // swaying (none: it has no skeleton), is where the group starts; the largest copy is 1.75
    // times the model.
    let reach = proxy.header.aggregate_reach;
    assert_eq!(proxy.header.still_arc, 0.0);
    assert_eq!(reach, proxy.levels[0].error);
    assert!((head.aggregate_start - reach * 1.75).abs() < 1e-3 * reach);
    let mesh = a
        .find(AssetId::from_name(&orr_pack::names::mesh(&aggregate)))
        .unwrap();
    let blobs = a.blobs(mesh);
    let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
    let mut triangles = 0;
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        view.micromaps(&[3]).unwrap();
        triangles += (0..view.cluster_count())
            .map(|i| u32::from(view.cluster(i).tri_count))
            .sum::<u32>();
    }
    assert_eq!(triangles, 12);
    let sets: Vec<_> = info.card_sets.iter().map(|r| r.set).collect();
    assert_eq!(sets, [proxy.card_sets[0].set]);
}

/// A plant with no leaves, every section opaque and single-sided, still takes its far forms,
/// their cards showing its first section's material.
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
    // A flat trunk of two quads, whose middle row the cards model washes out.
    let tq = [
        [-0.1f32, 0.0, 0.0],
        [0.1, 0.0, 0.0],
        [0.1, 2.0, 0.0],
        [-0.1, 2.0, 0.0],
        [0.1, 4.0, 0.0],
        [-0.1, 4.0, 0.0],
    ];
    let trunk = [
        g.floats(&tq, "VEC3"),
        g.floats(&[[0.0f32, 0.0, 1.0]; 6], "VEC3"),
        g.floats(&tq.map(|p| [5.0 * p[0] + 0.5, p[1] / 4.0]), "VEC2"),
    ];
    let jv = g.view(bytemuck::cast_slice(&[[0u8; 4]; 6]), None);
    let joints = g.accessor(jv, 5121, 6, "VEC4", "");
    let weights = g.floats(&[[1.0f32, 0.0, 0.0, 0.0]; 6], "VEC4");
    let trunk_idx = g.indices(&[0, 1, 2, 0, 2, 3, 3, 2, 4, 3, 4, 5]);
    let (lp, ln, lu, li) = sprig(60, 0.3);
    let rows = |v: &[Vec3]| -> Vec<[f32; 3]> { v.iter().map(Vec3::to_array).collect() };
    let lu: Vec<[f32; 2]> = lu.iter().map(Vec2::to_array).collect();
    let leaves = [
        g.floats(&rows(&lp), "VEC3"),
        g.floats(&rows(&ln), "VEC3"),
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
    let path = crate::common::scratch().join("rigged-tree.glb");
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

/// A foliage model of a trunk, a flat grid that simplifies to two triangles, and copies of one
/// leaf geometry, `leaf` (positions, uvs and triangles of a double-sided leaf on z = 0), each
/// copy turned about the trunk and scaled by `scales`, its source the cook may share.
fn leafy(leaf: &(Vec<Vec3>, Vec<Vec2>, Vec<u32>), scales: &[f64]) -> MeshInput {
    use orr_cook::{MeshCopies, MeshParts};
    use orr_math::{DAffine3, DQuat, DVec3};
    let mut m = MeshInput::default();
    let mut of = Vec::new();
    let mut push = |m: &mut MeshInput, p: Vec3, n: Vec3, uv: Vec2, copy: u32| {
        m.positions.push(p);
        m.normals.push(n);
        m.uvs.get_or_insert_default().push(uv);
        of.push(copy);
    };
    let grid = 8u32;
    for j in 0..=grid {
        for i in 0..=grid {
            let (u, v) = (i as f32 / grid as f32, j as f32 / grid as f32);
            let p = Vec3::new(0.2 * (u - 0.5), 2.0 * v, 0.0);
            push(&mut m, p, Vec3::Z, Vec2::new(u, v), MeshCopies::NONE);
        }
    }
    for j in 0..grid {
        for i in 0..grid {
            let a = j * (grid + 1) + i;
            let (b, c, d) = (a + 1, a + grid + 2, a + grid + 1);
            m.indices.extend([a, b, c, a, c, d]);
        }
    }
    m.sections.push(Span {
        first: 0,
        count: m.indices.len() as u32,
    });
    let mut placements = Vec::new();
    let (lp, lu, li) = leaf;
    for (k, &s) in scales.iter().enumerate() {
        let turn = DQuat::from_rotation_y(0.7 * k as f64) * DQuat::from_rotation_x(0.3);
        let at = DVec3::new(0.0, 1.0 + 0.04 * k as f64, 0.0) + turn * DVec3::X * 0.5;
        let placement = DAffine3::from_scale_rotation_translation(DVec3::splat(s), turn, at);
        let base = m.positions.len() as u32;
        let n = (turn * DVec3::Z).as_vec3();
        for (p, uv) in lp.iter().zip(lu) {
            let p = placement.transform_point3(p.as_dvec3()).as_vec3();
            push(&mut m, p, n, *uv, k as u32);
        }
        m.indices.extend(li.iter().map(|i| base + i));
        placements.push(placement);
    }
    m.sections.push(Span {
        first: m.sections[0].count,
        count: m.indices.len() as u32 - m.sections[0].count,
    });
    let n = m.positions.len();
    m.parts = Some(MeshParts {
        values: vec![0; n],
        count: 1,
        copies: Some(MeshCopies {
            of,
            sources: vec![0; scales.len()],
            placements,
        }),
        ..Default::default()
    });
    m
}

/// A leaf of `segments` triangles fanned about its stem, slightly cupped.
fn leaf(segments: u32) -> (Vec<Vec3>, Vec<Vec2>, Vec<u32>) {
    let mut p = vec![Vec3::ZERO];
    let mut uv = vec![Vec2::new(0.5, 0.0)];
    let mut tris = Vec::new();
    for k in 0..=segments {
        let a = std::f32::consts::PI * k as f32 / segments as f32;
        let (x, y) = (0.05 * a.cos(), 0.1 * a.sin());
        p.push(Vec3::new(x, y, 4.0 * x * x));
        uv.push(Vec2::new(0.5 + x * 10.0, y * 10.0));
        if k > 0 {
            tris.extend([0, k, k + 1]);
        }
    }
    (p, uv, tris)
}

/// The positions, normals, uvs and triangles of a sprig: `n` leaflets of 5 cm tilted every way in
/// a cube reaching `reach` meters from its middle.
fn sprig(n: u32, reach: f32) -> (Vec<Vec3>, Vec<Vec3>, Vec<Vec2>, Vec<u32>) {
    let (mut p, mut normals, mut uv, mut tris) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut seed = 11u32;
    let mut next = move || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    for _ in 0..n {
        let c = Vec3::new(next(), next(), next()) * reach;
        let u = Vec3::new(next(), next(), next()).normalize_or(Vec3::X) * 0.05;
        let v = u
            .cross(Vec3::new(next(), next(), next()))
            .normalize_or(Vec3::Z)
            * 0.05;
        let base = p.len() as u32;
        for (a, b) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)] {
            p.push(c + u * (a - 0.5) + v * (b - 0.5));
            normals.push(u.cross(v).normalize());
            uv.push(Vec2::new(a, b));
        }
        tris.extend([base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (p, normals, uv, tris)
}

/// A library mesh's joints pose it as a skin's do a glTF tree: its mesh and its cards model name
/// each with its pivot and what it hangs from, the first roots of a plant from its first joint.
#[test]
fn library_joints_sway() {
    use orr_cook::{MeshJoints, MeshMaker};
    use orr_pack::skeleton::NO_PARENT;
    let mut mesh = leafy(&leaf(7), &[0.8, 1.0, 1.2]);
    let parts = mesh.parts.as_mut().unwrap();
    // The ground, the trunk from it, and each leaf from the trunk.
    let copies = parts.copies.as_ref().unwrap();
    parts.count = 2 + copies.placements.len() as u16;
    parts.values = (copies.of.iter())
        .map(|&c| {
            if c == orr_cook::MeshCopies::NONE {
                1
            } else {
                2 + c as u16
            }
        })
        .collect();
    let [a, b, c] = copies.placements[..] else {
        panic!("three leaves");
    };
    let [a, b, c] = [a, b, c].map(|p| p.translation.as_vec3());
    let pivots = [Vec3::ZERO, Vec3::Y * 0.1, a, b, c];
    parts.joints = Some(MeshJoints {
        parents: vec![NO_PARENT, NO_PARENT, 1, 1, 1],
        pivots: pivots.to_vec(),
    });
    let leaves = Material {
        double_sided: 1,
        ..Material::default()
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: "m".into(),
                source: Source::MakeMesh {
                    make: MeshMaker::new(move || mesh.clone()),
                    materials: vec![Material::default(), leaves],
                    settings: MeshSettings {
                        foliage: Some(FoliageSettings {
                            density: Some(0.05),
                            ..FoliageSettings::default()
                        }),
                        ..MeshSettings::default()
                    },
                },
            }],
        )],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    let info = |name: &str| {
        let e = a.find(AssetId::from_name(name)).unwrap();
        MeshInfo::parse(&read(&a, &a.blobs(e)[0])).unwrap()
    };
    let (tree, cards) = (info("m/mesh"), info("m/cards/mesh"));
    let parents: Vec<u16> = tree.joints.iter().map(|j| j.parent).collect();
    assert_eq!(parents, [NO_PARENT, 0, 1, 1, 1]);
    let rests: Vec<[f32; 3]> = tree.joints.iter().map(|j| j.pivot).collect();
    assert_eq!(rests, pivots.map(|p| p.to_array()));
    assert!(tree.joint_motion[2..].iter().all(|m| m.sway_still > 0.0));
    assert_eq!(cards.joints, tree.joints);
}

/// Two foliage models whose copies place one leaf geometry bake as one family: both place one
/// shape of it, shrunk by the larger scale either places it at, and their cards models take one
/// error. A model that shares nothing cooks as it does where no family forms.
#[test]
fn models_sharing_a_leaf_bake_as_one_family() {
    let leaf_material = Material {
        double_sided: 1,
        ..Material::default()
    };
    let settings = |density: f32| MeshSettings {
        lod: orr_cook::LodMode::Discrete {
            errors: vec![0.002, 0.008],
        },
        foliage: Some(FoliageSettings {
            density: Some(density),
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let small: Vec<f64> = (0..24).map(|k| 0.6 + 0.3 * f64::from(k) / 23.0).collect();
    let large: Vec<f64> = (0..24).map(|k| 1.0 + 0.5 * f64::from(k) / 23.0).collect();
    let model = |name: &str, mesh: MeshInput, density: f32| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh,
            materials: vec![Material::default(), leaf_material],
            settings: settings(density),
        },
    };
    let shared = leaf(12);
    let cook = |assets: Vec<AssetSpec>| {
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(Target::Memory, assets)],
        };
        let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
        Archive::from_memory(cooked.memory.remove(0)).unwrap()
    };
    let lone = || model("c", leafy(&leaf(7), &small), 0.5);
    let family = cook(vec![
        model("a", leafy(&shared, &small), 0.5),
        model("b", leafy(&shared, &large), 2.0),
        lone(),
    ]);
    let apart = cook(vec![model("b", leafy(&shared, &large), 2.0), lone()]);
    let info = |a: &Archive, name: &str| {
        let e = a.find(AssetId::from_name(name)).unwrap();
        MeshInfo::parse(&read(a, &a.blobs(e)[0])).unwrap()
    };
    let shape = |a: &Archive, name: &str| {
        let shapes = info(a, name).shapes;
        assert_eq!(shapes.len(), 1, "{name}");
        shapes[0].mesh
    };
    // One shape for both, which is the one the larger copies give alone: their geometry, shrunk
    // by their scale.
    assert_eq!(shape(&family, "a/mesh"), shape(&family, "b/mesh"));
    assert_eq!(shape(&family, "a/mesh"), shape(&apart, "b/mesh"));
    assert_eq!(shape_count(&family), 2);
    // One error for both cards models, each of which simplified a part at it.
    let error = |name: &str| info(&family, name).levels[0].error;
    assert!(error("a/cards/mesh") > 0.0);
    assert_eq!(error("a/cards/mesh"), error("b/cards/mesh"));
    // The model that shares nothing, its shape and its card sets are the same bytes either way.
    let lone_shape = shape(&family, "c/mesh");
    let sets = |a: &Archive, name: &str| -> Vec<AssetId> {
        info(a, name).card_sets.iter().map(|r| r.set).collect()
    };
    let entries = |a: &Archive| -> Vec<(String, Vec<Vec<u8>>)> {
        let lone_sets = [sets(a, "c/cards/mesh"), sets(a, "c/proxy/mesh")].concat();
        let mut out: Vec<_> = a
            .entries()
            .iter()
            .filter(|e| {
                a.name(e).starts_with("c/") || e.id == lone_shape || lone_sets.contains(&e.id)
            })
            .map(|e| {
                let blobs = a.blobs(e).iter().map(|b| read(a, b)).collect();
                (a.name(e).to_owned(), blobs)
            })
            .collect();
        out.sort();
        out
    };
    let lone_entries = entries(&family);
    assert!(lone_entries.len() > 4);
    assert!(lone_entries == entries(&apart));

    // Cards models whose leaves turn to cards bake the shared leaf's once: both name one stored
    // card set of it, each with its own sections, and the archive holds each set once.
    let carded = |name: &str, mesh: MeshInput| AssetSpec {
        name: name.into(),
        source: Source::Mesh {
            mesh,
            materials: vec![Material::default(), leaf_material],
            settings: MeshSettings {
                foliage: Some(FoliageSettings {
                    cards_error: Some(0.03),
                    ..FoliageSettings::default()
                }),
                ..settings(1.0)
            },
        },
    };
    let (positions, _, uvs, tris) = sprig(200, 0.1);
    let sprigs = (positions, uvs, tris);
    let both = cook(vec![
        carded("d", leafy(&sprigs, &small)),
        carded("e", leafy(&sprigs, &large)),
    ]);
    let (d, e) = (sets(&both, "d/cards/mesh"), sets(&both, "e/cards/mesh"));
    let common: Vec<&AssetId> = d.iter().filter(|s| e.contains(s)).collect();
    assert_eq!(common.len(), 1, "{d:?} {e:?}");
    let mut named: Vec<AssetId> = [
        "d/cards/mesh",
        "e/cards/mesh",
        "d/proxy/mesh",
        "e/proxy/mesh",
    ]
    .into_iter()
    .flat_map(|name| sets(&both, name))
    .collect();
    named.sort_unstable();
    named.dedup();
    let stored = both.entries().iter();
    let stored = stored.filter(|e| e.class == orr_pack::Class::Cards as u16);
    assert_eq!(stored.count(), named.len());
}

/// Blob 0 of the plant `mesh` ([`leafy`]) and of its leaves' shape, cooked with levels at 2 and
/// 8 mm, and per level whether one of its own vertices is at `hook`; with `foliage` far forms
/// stand in for it, and else its last level holds its leaves.
fn plant_levels(mesh: MeshInput, foliage: bool, hook: Vec3) -> (MeshInfo, MeshInfo, Vec<bool>) {
    let settings = MeshSettings {
        lod: orr_cook::LodMode::Discrete {
            errors: vec![0.002, 0.008],
        },
        foliage: foliage.then(|| FoliageSettings {
            density: Some(0.5),
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let leaf_material = Material {
        double_sided: 1,
        ..Material::default()
    };
    let assets = vec![AssetSpec {
        name: "plant".into(),
        source: Source::Mesh {
            mesh,
            materials: vec![Material::default(), leaf_material],
            settings,
        },
    }];
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets)],
    };
    let mut cooked = orr_cook::cook(&manifest, &Default::default()).unwrap();
    let a = Archive::from_memory(cooked.memory.remove(0)).unwrap();
    let blobs = a.blobs(a.find(AssetId::from_name("plant/mesh")).unwrap());
    let info = MeshInfo::parse(&read(&a, &blobs[0])).unwrap();
    let shape = a.blobs(a.find(info.shapes[0].mesh).unwrap());
    let shape = MeshInfo::parse(&read(&a, &shape[0])).unwrap();
    // Per cluster, in page order.
    let mut hooked = Vec::new();
    for p in &info.pages {
        let mut page = vec![0; p.resident_len as usize];
        mesh::decode_page(&read(&a, &blobs[p.blob as usize]), &mut page).unwrap();
        let view = PageView::new(&page, &info.header).unwrap();
        for c in (0..view.cluster_count()).map(|i| view.cluster(i)) {
            let mut at = (0..u32::from(c.vertex_count)).map(|v| view.position(&c, v));
            hooked.push(at.any(|p| p == hook.to_array()));
        }
    }
    let hooked = (info.levels.iter().map(|l| l.clusters))
        .map(|c| hooked[c.first as usize..(c.first + c.count) as usize].contains(&true))
        .collect();
    (info, shape, hooked)
}

/// A level that shows its leaves as elements has the error of what it shows: the greater of its
/// trunk's own, as another plant's shows whose leaves are flat, and of its leaves' at that level.
/// So each element takes the leaves' level of the same number.
#[test]
fn levels_of_a_plant_have_the_error_of_what_they_show() {
    let flat = |mut leaf: (Vec<Vec3>, Vec<Vec2>, Vec<u32>)| {
        leaf.0.iter_mut().for_each(|p| p.z = 0.0);
        leaf
    };
    // Bumps of the trunk that level 1 keeps and level 2 takes away.
    let plant = |leaf: &(Vec<Vec3>, Vec<Vec2>, Vec<u32>)| {
        let mut mesh = leafy(leaf, &[0.7, 1.0, 1.3]);
        for (k, p) in mesh.positions[..81].iter_mut().enumerate() {
            p.z = 0.006 * (k as f32 * 2.4).sin();
        }
        mesh
    };
    for foliage in [true, false] {
        let (trunk, ..) = plant_levels(plant(&flat(leaf(24))), foliage, Vec3::ZERO);
        let (own, leaves, _) = plant_levels(plant(&leaf(24)), foliage, Vec3::ZERO);
        let scale = own.elements.iter().map(|e| e.scale).fold(0.0, f32::max);
        let errors = [&own, &trunk, &leaves].map(|m| [1, 2].map(|l| m.levels[l].error));
        let leaves = errors[2].map(|e| e * scale);
        assert!(
            errors[1][0] < leaves[0] && errors[1][1] > leaves[1],
            "{errors:?}"
        );
        assert_eq!(errors[0], [leaves[0], errors[1][1]], "{foliage}");
    }
}

/// The trunk keeps the vertex a leaf hangs on at every level that places the leaf.
#[test]
fn a_trunk_stays_where_its_leaves_hang() {
    use orr_math::DVec3;
    let mut mesh = leafy(&leaf(24), &[0.7, 1.0, 1.3]);
    // The first leaf hangs on a vertex inside the trunk's flat grid.
    let copies = mesh.parts.as_mut().unwrap().copies.as_mut().unwrap();
    let hook = Vec3::Y;
    let shift = hook - copies.placements[0].translation.as_vec3();
    copies.placements[0].translation = DVec3::from(hook);
    for (p, _) in (mesh.positions.iter_mut().zip(&copies.of)).filter(|(_, of)| **of == 0) {
        *p += shift;
    }
    for foliage in [true, false] {
        let (.., hooked) = plant_levels(mesh.clone(), foliage, hook);
        assert_eq!(hooked[..3], [true; 3], "{foliage}");
    }
}

/// A mount finds what its models read in its own archive, so the archive of pages that place
/// another archive's foliage holds the materials of their aggregates and the textures of those.
#[test]
fn pages_take_the_materials_of_foliage_in_another_archive() {
    let d = fresh("foliage-archives");
    let image = d.join("leaf.png");
    image::RgbImage::from_fn(16, 16, |x, y| image::Rgb([x as u8 * 16, 200, y as u8 * 16]))
        .save(&image)
        .unwrap();
    let mut leaf = Material {
        double_sided: 1,
        ..Material::default()
    };
    leaf.textures[slot::BASE_COLOR].texture = AssetId::from_name("leaf");
    let files = ["plants", "pages"].map(|n| d.join(n).with_extension("orr"));
    let [plants, pages] = files.clone().map(Target::File);
    let manifest = Manifest {
        archives: vec![
            ArchiveSpec::new(
                plants,
                vec![
                    AssetSpec {
                        name: "leaf".into(),
                        source: Source::Texture {
                            path: image,
                            settings: Default::default(),
                        },
                    },
                    AssetSpec {
                        name: "m".into(),
                        source: Source::Mesh {
                            mesh: bush(),
                            materials: vec![Material::default(), leaf],
                            settings: MeshSettings {
                                foliage: Some(FoliageSettings {
                                    cards_error: Some(0.06),
                                    ..FoliageSettings::default()
                                }),
                                ..MeshSettings::default()
                            },
                        },
                    },
                ],
            ),
            ArchiveSpec::new(
                pages,
                vec![AssetSpec {
                    name: "forest".into(),
                    source: Source::Instances(Instances {
                        records: vec![Placement {
                            position: [8.0, 0.0, 8.0],
                            linear: Linear::Scaled {
                                rotation: [0.0, 0.0, 0.0, 1.0],
                                scale: [1.0; 3],
                            },
                            prototype: 0,
                        }],
                        prototypes: vec![PrototypeSpec {
                            model: "m".into(),
                            ..Default::default()
                        }],
                        ..Default::default()
                    }),
                }],
            ),
        ],
    };
    let cook = || {
        orr_cook::cook(&manifest, &Default::default()).unwrap();
        let [plants, pages] = files.each_ref().map(|f| Archive::open(f).unwrap());
        let model = orr_pack::names::aggregate("forest/0_0_0/0");
        let model = pages.find(AssetId::from_name(&model)).unwrap();
        let model = read(&pages, &pages.blobs(model)[0]);
        let mut ids = orr_pack::model::ModelInfo::parse(&model).unwrap().materials;
        ids.push(AssetId::from_name("leaf"));
        for id in ids {
            let [held, own] = [&pages, &plants].map(|a| {
                let e = a.find(id).unwrap();
                let blobs = a.blobs(e).iter().map(|b| read(a, b));
                (e.class, blobs.collect::<Vec<_>>())
            });
            assert!(held == own, "{id}");
        }
        std::fs::read(&files[1]).unwrap()
    };
    let first = cook();
    // The plants are then linked from the archive that holds them, not cooked.
    std::fs::remove_file(&files[1]).unwrap();
    assert!(cook() == first);
}
