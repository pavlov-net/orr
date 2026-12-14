//! A moving view of the pond's edge. The forest, the grove and the stones use independent
//! seeds so a change to one leaves the others in place.

use std::path::Path;

use gltf::binary::Glb;
use orr::Renderer;
use orr::math::{Affine3, DVec3, Mat3, Mat4, Vec3};
use orr::pack::AssetId;
use orr::pack::material::{Material, slot};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, ModelId, MountId, SceneWriter,
    TransformGroupDesc,
};
use orr_cook::{AssetSpec, GltfLayout, GltfSettings, MeshSettings, Source, TextureSettings, Usage};
use serde_json::{Value, json};

use super::{EYE_HEIGHT, Heights, Rng, Settings, Stand, anchor, cell_of, water_level};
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
            for key in ["translation", "rotation", "scale"] {
                obj.remove(key);
            }
            out.push(tree);
        } else if let Some(children) = node["children"].as_array() {
            variants(nodes, children, pattern, out);
        }
    }
}

// glTF nodes have one parent. Copy the nodes for each tree, sharing all meshes and accessors.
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

pub(super) fn plant_grove(
    settings: &Settings,
    h: &Heights,
    dir: &Path,
    assets: &mut Vec<AssetSpec>,
) -> (Vec<Stand>, Vec<AssetId>) {
    let mut sources = Vec::new();
    let mut trees = Vec::new();
    for path in &settings.grove {
        let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let glb = Glb::from_reader(file).expect("grove GLB");
        let mut doc: Value = serde_json::from_slice(&glb.json).expect("grove scene");
        assert!(
            doc.get("animations").is_none() && doc.get("skins").is_none(),
            "--grove expects static trees"
        );
        let scene = doc["scene"].as_u64().unwrap_or(0) as usize;
        let roots = doc["scenes"][scene]["nodes"]
            .as_array()
            .expect("scene roots");
        let start = trees.len();
        if let Some(pattern) = &settings.grove_node {
            variants(
                doc["nodes"].as_array().expect("tree nodes"),
                roots,
                pattern,
                &mut trees,
            );
            assert!(
                trees.len() > start,
                "no visible {pattern} in {}",
                path.display()
            );
        } else {
            trees.push(json!({"children":roots}));
        }
        // External textures and buffers still live beside the input, not the temporary scene.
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
        sources.push((glb, doc, start..trees.len()));
    }
    let mut layouts = Vec::new();
    let stands = grove(h, trees.len());
    for (i, (mut glb, mut doc, range)) in sources.into_iter().enumerate() {
        let src = doc["nodes"].take();
        let src = src.as_array().expect("tree nodes");
        let mut nodes = Vec::new();
        let mut roots = Vec::new();
        for stand in stands.iter().filter(|s| range.contains(&s.model)) {
            for &at in &stand.at {
                let world = Affine3::from_translation(anchor(stand.cell)) * Affine3::from(at);
                let mut tree = trees[stand.model].clone();
                tree["matrix"] = json!(Mat4::from(world).to_cols_array());
                roots.push(copy_node(src, &mut nodes, tree));
            }
        }
        if roots.is_empty() {
            continue;
        }
        doc["nodes"] = Value::Array(nodes);
        doc["scene"] = 0.into();
        doc["scenes"] = json!([{"nodes":roots}]);
        glb.json = serde_json::to_vec(&doc).expect("grove scene").into();
        let name = format!("grove {i}");
        let path = dir.join(format!("{name}.glb"));
        glb.to_writer(std::fs::File::create(&path).expect("grove file"))
            .expect("write grove");
        layouts.push(AssetId::from_name(&orr::pack::names::layout(&name)));
        assets.push(AssetSpec {
            name,
            source: Source::Gltf {
                path,
                settings: GltfSettings {
                    layout: GltfLayout::Meshes,
                    ..Default::default()
                },
            },
        });
    }
    (stands, layouts)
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
        w.transforms(group, first, copies)
            .expect("stone placement")
            .copy_from_slice(&at);
        w.add_instances(&InstancesDesc {
            model,
            copies,
            transforms: group,
            first,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("bank stones");
        first += copies;
    }
}
