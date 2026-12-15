//! A moving view of the pond's edge. The forest, the grove and the stones use independent
//! seeds so a change to one leaves the others in place.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use gltf::binary::Glb;
use orr::Renderer;
use orr::math::{Affine3, DVec3, Mat3, Vec3};
use orr::pack::material::{Material, slot};
use orr::pack::{AffineRows, Archive, AssetId, Class, instance};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, ModelId, MountId, SceneWriter,
    TransformGroupDesc, TransformGroupId,
};
use orr_cook::{AssetSpec, GltfLayout, GltfSettings, MeshSettings, Source, TextureSettings, Usage};
use serde_json::{Value, json};

use super::{CELL, EYE_HEIGHT, Heights, Rng, Settings, Stand, anchor, cell_of, water_level};
use crate::{gray_png, mesh::MeshBuilder};

pub(super) const MEADOW: [f32; 2] = [65.0, -121.0];

pub(super) fn camera(h: &Heights, t: f32) -> (Vec3, Vec3) {
    let phase = 0.24 * t;
    let x = 112.0 + 16.0 * (phase - 0.9).sin();
    let z = -116.5 - 2.0 * phase.sin();
    let eye = Vec3::new(x, h.at(x, z) + EYE_HEIGHT, z);
    let yaw = -1.15 + 0.35 * (phase + 0.7).cos();
    (eye, eye + Vec3::new(yaw.cos(), -0.22, yaw.sin()))
}

fn variants(nodes: &[Value], roots: &[Value], pattern: &str, out: &mut Vec<Value>) {
    for root in roots {
        let node = &nodes[root.as_u64().expect("node index") as usize];
        if node["visible"] == false || node["extensions"]["KHR_node_visibility"]["visible"] == false
        {
            continue;
        }
        if node["name"]
            .as_str()
            .is_some_and(|name| name.contains(pattern))
        {
            let mut tree = node.clone();
            let obj = tree.as_object_mut().expect("tree node");
            for key in ["translation", "rotation", "scale", "matrix"] {
                obj.remove(key);
            }
            out.push(tree);
        } else if let Some(children) = node["children"].as_array() {
            variants(nodes, children, pattern, out);
        }
    }
}

// Instanced children lose their parent in cooked pages. Select the subtree before cooking.
fn copy_node(src: &[Value], dst: &mut Vec<Value>, mut node: Value) -> usize {
    if let Some(children) = node.get_mut("children").and_then(Value::as_array_mut) {
        for child in children {
            *child = copy_node(
                src,
                dst,
                src[child.as_u64().expect("node index") as usize].clone(),
            )
            .into();
        }
    }
    dst.push(node);
    dst.len() - 1
}

fn selected_glb(path: &Path, pattern: &str, dir: &Path, files: &mut Vec<PathBuf>) {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut glb = Glb::from_reader(file).expect("grove GLB");
    let mut doc: Value = serde_json::from_slice(&glb.json).expect("grove scene");
    let scene = doc["scene"].as_u64().unwrap_or(0) as usize;
    let roots = doc["scenes"][scene]["nodes"]
        .as_array()
        .expect("scene roots");
    let mut trees = Vec::new();
    variants(
        doc["nodes"].as_array().expect("tree nodes"),
        roots,
        pattern,
        &mut trees,
    );
    assert!(
        !trees.is_empty(),
        "no visible {pattern} in {}",
        path.display()
    );
    let base = std::path::absolute(path).expect("tree path");
    let base = base
        .parent()
        .expect("tree directory")
        .to_str()
        .expect("UTF-8 path")
        .replace('%', "%25");
    for key in ["buffers", "images"] {
        for item in doc
            .get_mut(key)
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten()
        {
            if let Some(Value::String(uri)) = item.get_mut("uri")
                && !uri.starts_with("data:")
            {
                *uri = format!("{base}/{uri}");
            }
        }
    }
    let nodes = doc["nodes"].take();
    let nodes = nodes.as_array().expect("tree nodes");
    assert!(
        doc.get("animations").is_none() && doc.get("skins").is_none(),
        "--grove expects static trees"
    );
    for tree in trees {
        let mut selected = Vec::new();
        let root = copy_node(nodes, &mut selected, tree);
        doc["nodes"] = Value::Array(selected);
        doc["scene"] = 0.into();
        doc["scenes"] = json!([{"nodes":[root]}]);
        glb.json = serde_json::to_vec(&doc).expect("grove scene").into();
        let path = dir.join(format!("tree-{}.glb", files.len()));
        glb.to_writer(std::fs::File::create(&path).expect("grove file"))
            .expect("write grove");
        files.push(path);
    }
}

fn selected_usd(input: &Path, node: &str, path: PathBuf) -> PathBuf {
    let file = std::path::absolute(input).expect("tree path");
    let file = file
        .to_str()
        .expect("UTF-8 path")
        .replace('\\', "/")
        .replace("@@@", "\\@@@");
    // Reference the whole asset so its prototype can still bind sibling materials.
    let stage = format!(
        r#"#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Y"
)
def PointInstancer "Tree"
{{
    rel prototypes = [</Tree/Asset/{node}>]
    int[] protoIndices = [0]
    point3f[] positions = [(0,0,0)]
    def "Asset" (references = @@@{file}@@@) {{}}
}}
"#
    );
    std::fs::write(&path, stage).expect("write tree selection");
    path
}
fn usd(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|x| x.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("usd" | "usda" | "usdc" | "usdz")
    )
}

pub(super) fn grove_assets(
    settings: &Settings,
    dir: &Path,
    assets: &mut Vec<AssetSpec>,
) -> Vec<AssetId> {
    let mut files = Vec::new();
    for file in &settings.grove {
        match settings.grove_node.as_deref() {
            Some(node) if usd(file) => {
                let path = dir.join(format!("tree-{}.usda", files.len()));
                files.push(selected_usd(file, node, path));
            }
            Some(node) => selected_glb(file, node, dir, &mut files),
            None => files.push(file.clone()),
        }
    }
    let mut layouts = Vec::new();
    for (i, path) in files.into_iter().enumerate() {
        let name = format!("grove {i}");
        let mesh = MeshSettings {
            group_static: settings.group_static,
            lod: if settings.grove_dag {
                orr_cook::LodMode::Dag
            } else {
                Default::default()
            },
            ..Default::default()
        };
        let source = if usd(&path) {
            Source::Usd {
                path,
                settings: orr_cook::UsdSettings {
                    mesh,
                    ..Default::default()
                },
            }
        } else {
            Source::Gltf {
                path,
                settings: GltfSettings {
                    mesh,
                    layout: GltfLayout::Meshes,
                    ..Default::default()
                },
            }
        };
        layouts.push(AssetId::from_name(&orr::pack::names::layout(&name)));
        assets.push(AssetSpec { name, source });
    }
    layouts
}

pub(super) struct Tree(Vec<(ModelId, Vec<Affine3>)>);

pub(super) fn trees(
    renderer: &Renderer,
    mount: MountId,
    pack: &Archive,
    layouts: &[AssetId],
) -> Vec<Tree> {
    let pages: HashMap<_, _> = pack
        .entries()
        .iter()
        .filter(|e| e.class == Class::InstancePage as u16)
        .map(|e| (renderer.instance_page(mount, e.id).expect("grove page"), e))
        .collect();
    layouts
        .iter()
        .map(|&id| {
            let layout = renderer.layout(mount, id).expect("grove layout");
            let mut parts = BTreeMap::<AssetId, Vec<Affine3>>::new();
            for p in layout.partitions {
                assert!(
                    p.posed.is_empty() && p.posed_pages.is_empty(),
                    "--grove expects static trees"
                );
                for page in p.pages {
                    let entry = pages[&page];
                    let info = &renderer.page(page).expect("grove page").info;
                    assert!(info.motion_times.is_empty(), "--grove expects static trees");
                    let blob = &pack.blobs(entry)[1];
                    let mut bytes = vec![0; blob.raw_len as usize];
                    pack.read(blob, &mut bytes).expect("grove records");
                    let (records, table) =
                        instance::records(&info.header, &bytes).expect("grove records");
                    let origin = Vec3::from_array(info.header.cell.map(|v| v as f32)) * CELL;
                    for record in records {
                        let mut local = instance::decode_record(&info.header, &table, &record);
                        local.translation += origin;
                        parts
                            .entry(info.prototypes[usize::from(record.prototype)].model)
                            .or_default()
                            .push(local);
                    }
                }
            }
            assert!(
                !parts.is_empty(),
                "no grove geometry, check the scene and --grove-node"
            );
            Tree(
                parts
                    .into_iter()
                    .map(|(id, at)| (renderer.model(mount, id).expect("grove model"), at))
                    .collect(),
            )
        })
        .collect()
}

fn placements<'f>(
    w: &mut SceneWriter<'f>,
    group: TransformGroupId,
    first: &mut u32,
    model: ModelId,
    copies: u32,
    rt_range: f32,
) -> &'f mut [AffineRows] {
    let out = w.transforms(group, *first, copies).expect("placements");
    w.add_instances(&InstancesDesc {
        model,
        copies,
        transforms: group,
        first: *first,
        pose: None,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range,
        animation_range: 0.0,
        user_tag: 0,
    })
    .expect("instances");
    *first += copies;
    out
}

pub(super) fn plant_grove(
    w: &mut SceneWriter<'_>,
    trees: &[Tree],
    stands: &[Stand],
    rt_range: f32,
) {
    for stand in stands {
        let parts = &trees[stand.model].0;
        let count = parts.iter().map(|(_, local)| local.len()).sum::<usize>() * stand.at.len();
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: count as u32,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: anchor(stand.cell).as_dvec3(),
            })
            .expect("grove transforms");
        let mut first = 0;
        for (model, local) in parts {
            let copies = (stand.at.len() * local.len()) as u32;
            let out = placements(w, group, &mut first, *model, copies, rt_range);
            for (&tree, dst) in stand.at.iter().zip(out.chunks_exact_mut(local.len())) {
                for (&part, row) in local.iter().zip(dst) {
                    *row = (Affine3::from(tree) * part).into();
                }
            }
        }
    }
}

pub(super) fn grove(h: &Heights, models: usize) -> Vec<Stand> {
    let mut rng = Rng::new(701);
    let cell = cell_of(MEADOW[0], MEADOW[1]);
    let mut groups: Vec<_> = (0..models)
        .map(|model| Stand {
            model,
            cell,
            at: Vec::new(),
        })
        .collect();
    for row in 0..9 {
        for col in 0..15 {
            let x = 68.0 + 6.0 * col as f32 + rng.range(-1.8, 1.8);
            let z = -128.0 + 6.0 * row as f32 + rng.range(-1.8, 1.8);
            let y = h.at(x, z);
            if y <= water_level() || ((93.0..133.0).contains(&x) && (-119.0..-104.0).contains(&z)) {
                continue;
            }
            let model = (rng.next() * groups.len() as f32) as usize;
            let turn = Mat3::from_rotation_y(rng.range(0.0, std::f32::consts::TAU));
            let at = Vec3::new(x, y - 0.1, z) - anchor(cell);
            groups[model]
                .at
                .push(Affine3::from_mat3_translation(turn * rng.range(0.7, 1.2), at).into());
        }
    }
    groups.retain(|s| !s.at.is_empty());
    groups
}

const STONES: usize = 128;
const MAPS: usize = 16;

fn stone_name(i: usize) -> String {
    format!("bank stone {i}")
}

pub(super) fn rocks(dir: &Path, assets: &mut Vec<AssetSpec>) {
    let mut rng = Rng::new(307);
    let mut maps = Vec::new();
    for i in 0..MAPS {
        let name = format!("stone veins {i}");
        let path = dir.join(format!("veins-{i}.png"));
        let offset = rng.range(0.0, std::f32::consts::TAU);
        let slope = (i % 5) as f32;
        gray_png(&path, 512, |u, v| {
            let x = u * std::f32::consts::TAU;
            let y = v * std::f32::consts::TAU;
            let band = slope * x + 4.0 * y + (x + offset).sin() + 0.35 * (6.0 * x + y).sin();
            let grain = (91.0 * x + 37.0 * y).sin() * (57.0 * y - 23.0 * x + offset).cos();
            (160.0 + 42.0 * band.sin() + 22.0 * (7.0 * band + grain).sin() + 28.0 * grain) as u8
        });
        maps.push(AssetId::from_name(&name));
        assets.push(AssetSpec {
            name,
            source: Source::Texture {
                path,
                settings: TextureSettings {
                    usage: Usage::Color,
                    ..TextureSettings::default()
                },
            },
        });
    }
    for i in 0..STONES {
        let wet = i % 2 == 0;
        let mut material = Material {
            base_color: crate::rec2020([
                rng.range(0.15, 0.47),
                rng.range(0.13, 0.34),
                rng.range(0.08, 0.23),
            ])
            .to_array(),
            specular_roughness: rng.range(0.45, 0.95),
            coat_weight: if wet { 1.0 } else { 0.0 },
            coat_roughness: rng.range(0.06, 0.25),
            ..Material::default()
        };
        material.textures[slot::BASE_COLOR].texture = maps[i % MAPS];
        material.textures[slot::ROUGHNESS].texture = maps[(i / MAPS + i + 1) % MAPS];
        let mut shape = MeshBuilder::default();
        shape.sphere(0, Vec3::ZERO, 1.0, 9);
        let mut mesh = shape.finish();
        let axes = Vec3::new(1.0, rng.range(0.3, 0.8), rng.range(0.55, 1.1));
        let k = Vec3::new(rng.range(2.0, 5.0), 3.0, rng.range(-5.0, 5.0));
        // Radial displacement on the unit sphere. Transform its normal by the inverse scale.
        for (p, n) in mesh.positions.iter_mut().zip(&mut mesh.normals) {
            let (s, c) = k.dot(*p).sin_cos();
            let radius = 1.0 + 0.12 * s;
            let grad = (k - *p * k.dot(*p)) * (0.12 * c);
            *n = ((*p * radius - grad) / axes).normalize();
            *p *= axes * radius;
        }
        assets.push(AssetSpec {
            name: stone_name(i),
            source: Source::Mesh {
                mesh,
                materials: vec![material],
                settings: MeshSettings::default(),
            },
        });
    }
}

pub(super) fn stone_models(renderer: &Renderer, mount: MountId) -> Vec<ModelId> {
    (0..STONES)
        .map(|i| {
            renderer
                .model(mount, AssetId::from_name(&stone_name(i)))
                .expect("stone model")
        })
        .collect()
}

pub(super) fn scatter(w: &mut SceneWriter<'_>, h: &Heights, stones: &[ModelId], rt_range: f32) {
    let mut rng = Rng::new(269);
    let mut sets = vec![Vec::new(); stones.len()];
    for _ in 0..4096 {
        let x = rng.range(75.0, 165.0);
        let z = rng.range(-172.0, -117.0);
        let y = h.at(x, z);
        let wet = y <= water_level() + 0.08;
        let index = 2 * ((rng.next() * (STONES / 2) as f32) as usize) + usize::from(!wet);
        let radius = 0.08 + 0.92 * rng.next().powi(5);
        let turn = Mat3::from_rotation_y(rng.range(0.0, std::f32::consts::TAU));
        sets[index].push(Affine3::from_mat3_translation(turn * radius, Vec3::new(x, y, z)).into());
    }
    let group = w
        .create_transform_group(&TransformGroupDesc {
            count: 4096,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .expect("stone transforms");
    let mut first = 0;
    for (&model, at) in stones.iter().zip(sets).filter(|(_, at)| !at.is_empty()) {
        let copies = at.len() as u32;
        placements(w, group, &mut first, model, copies, rt_range).copy_from_slice(&at);
    }
}
