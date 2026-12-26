//! A moving view of the pond's edge. The forest, the grove and the stones use independent
//! seeds so a change to one leaves the others in place.

use std::collections::{BTreeMap, HashMap};
use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use gltf::binary::Glb;
use openusd::usd;
use openusd_schemas::geom::XformCache;
use orr::Renderer;
use orr::gpu::Allocation;
use orr::math::{Affine3, DMat4, DQuat, DVec3, Mat3, Vec2, Vec3};
use orr::pack::material::{Material, slot};
use orr::pack::model::ModelInfo;
use orr::pack::{AffineRows, Archive, AssetId, Class, Target, instance};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstanceRange, InstancesDesc, ModelId, MountId,
    PixelSwitch, Pose, SceneCompute, SceneWriter, TransformGroupDesc, TransformGroupId, Wind,
    WindBend,
};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, FoliageSettings, FoliageSize, GltfLayout, GltfSettings,
    Manifest, MeshSettings, Source, TextureSettings, Usage, UsdSettings,
};
use serde_json::{Value, json};

use super::{CELL, EYE_HEIGHT, Heights, Rng, Settings, Stand, anchor, cell_of, crown, water_level};
use crate::{entries, gray_png, mesh::MeshBuilder, read_blob, zeroed_bend};

pub(super) const MEADOW: [f32; 2] = [65.0, -121.0];

pub(super) fn camera(h: &Heights, t: f32) -> (Vec3, Vec3) {
    let phase = 0.24 * t;
    let x = 112.0 + 16.0 * (phase - 0.9).sin();
    let z = -116.5 - 2.0 * phase.sin();
    let eye = Vec3::new(x, h.at(x, z) + EYE_HEIGHT, z);
    let yaw = -1.15 + 0.35 * (phase + 0.7).cos();
    (eye, eye + Vec3::new(yaw.cos(), -0.22, yaw.sin()))
}

/// m between the grove's trees.
const GROVE_SPACING: f32 = 6.0;
/// The air over the grove, m/s along world x and z.
const WIND: Vec2 = Vec2::new(3.0, 1.5);

/// The transform of a glTF node in its parent's space.
fn local(node: &Value) -> DMat4 {
    let read = |key: &str| {
        let values = node[key].as_array()?.iter();
        Some(
            values
                .map(|v| v.as_f64().expect("node transform"))
                .collect::<Vec<_>>(),
        )
    };
    if let Some(m) = read("matrix") {
        return DMat4::from_cols_slice(&m);
    }
    DMat4::from_scale_rotation_translation(
        read("scale").map_or(DVec3::ONE, |v| DVec3::from_slice(&v)),
        read("rotation").map_or(DQuat::IDENTITY, |v| DQuat::from_slice(&v)),
        read("translation").map_or(DVec3::ZERO, |v| DVec3::from_slice(&v)),
    )
}

/// The topmost visible nodes among `ids` and below whose names hold `pattern`, each with where it
/// stands, given that of the parent of `ids`.
fn variants(
    nodes: &[Value],
    ids: &[usize],
    parent: DMat4,
    pattern: &str,
    out: &mut Vec<(usize, DVec3)>,
) {
    for &id in ids {
        let node = &nodes[id];
        if node["visible"] == false || node["extensions"]["KHR_node_visibility"]["visible"] == false
        {
            continue;
        }
        let at = parent * local(node);
        if node["name"]
            .as_str()
            .is_some_and(|name| name.contains(pattern))
        {
            out.push((id, at.w_axis.truncate()));
        } else {
            variants(nodes, &indices(&node["children"]), at, pattern, out);
        }
    }
}

/// The nodes a glTF array names, none without it.
fn indices(ids: &Value) -> Vec<usize> {
    let ids = ids.as_array().into_iter().flatten();
    ids.map(|i| i.as_u64().expect("node index") as usize)
        .collect()
}

/// Writes each tree of a GLB, a visible node whose name holds `pattern`, to a file of its own that
/// draws only that node, moved to the origin. Instanced children lose their parent in cooked pages,
/// so the trees part before the cook.
fn selected_glb(path: &Path, pattern: &str, dir: &Path, files: &mut Vec<PathBuf>) {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let mut glb = Glb::from_reader(file).expect("grove GLB");
    let mut doc: Value = serde_json::from_slice(&glb.json).expect("grove scene");
    let scene = doc["scene"].as_u64().unwrap_or(0) as usize;
    let roots = indices(&doc["scenes"][scene]["nodes"]);
    let nodes = doc["nodes"].as_array().expect("tree nodes");
    let mut trees = Vec::new();
    variants(nodes, &roots, DMat4::IDENTITY, pattern, &mut trees);
    assert!(
        !trees.is_empty(),
        "no visible {pattern} in {}",
        path.display()
    );
    let count = nodes.len();
    let base = path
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
    doc["scene"] = 0.into();
    doc["scenes"] = json!([{ "nodes": [count] }]);
    for (tree, at) in trees {
        let mut doc = doc.clone();
        let nodes = doc["nodes"].as_array_mut().expect("tree nodes");
        let mut drawn = vec![false; count];
        let mut below = vec![tree];
        while let Some(i) = below.pop() {
            drawn[i] = true;
            below.extend(indices(&nodes[i]["children"]));
        }
        // The other nodes stay: they place the tree, and may be the joints of its skins.
        for (node, _) in nodes.iter_mut().zip(drawn).filter(|(_, drawn)| !drawn) {
            let node = node.as_object_mut().expect("tree node");
            for key in ["camera", "extensions", "mesh", "skin", "weights"] {
                node.remove(key);
            }
        }
        nodes.push(json!({ "children": roots, "translation": (-at).to_array() }));
        glb.json = serde_json::to_vec(&doc).expect("grove scene").into();
        let path = dir.join(format!("tree-{}.glb", files.len()));
        write_tree(&path, &glb.to_vec().expect("grove file"));
        files.push(path);
    }
}

/// A stage that draws only the prim at `node` under the default prim of `input`, moved to the
/// origin.
fn selected_usd(input: &Path, node: &str) -> String {
    let file = input.to_str().expect("UTF-8 path").replace('\\', "/");
    let stage = usd::Stage::builder()
        .schema_registry(openusd_schemas::schema_registry())
        .open(&file)
        .unwrap_or_else(|e| panic!("{file}: {e}"));
    let root = stage
        .default_prim()
        .unwrap_or_else(|| panic!("{file} has no default prim"));
    let root = stage.prim(format!("/{root}")).expect("default prim");
    let tree = stage
        .prim(format!("{}/{node}", root.path()))
        .unwrap_or_else(|e| panic!("--grove-node {node}: {e}"));
    assert!(
        tree.is_valid().expect("tree prim"),
        "no prim {node} in {file}"
    );
    let at = XformCache::new(usd::TimeCode::new(0.0))
        .local_to_world_transform(&tree)
        .expect("tree transform")
        .extract_translation();
    let mut asset = String::new();
    let mut prim = tree;
    while prim.path() != root.path() {
        let parent = prim.parent().expect("under the default prim");
        // What is beside the tree stays, unseen: it may hold the tree's materials.
        let mut inside = String::new();
        for child in parent.children().expect("prims beside the tree") {
            let name = child.path().name().expect("prim name");
            if child.path() == prim.path() {
                inside += &format!("over \"{name}\" (instanceable = false) {{\n{asset}}}\n");
            } else {
                inside += &format!("over \"{name}\" {{ token visibility = \"invisible\" }}\n");
            }
        }
        asset = inside;
        prim = parent;
    }
    let [x, y, z] = [-at.x, -at.y, -at.z];
    let file = file.replace("@@@", "\\@@@");
    format!(
        r#"#usda 1.0
(
    defaultPrim = "Tree"
    metersPerUnit = 1
    upAxis = "Y"
)
def Xform "Tree"
{{
    double3 xformOp:translate = ({x}, {y}, {z})
    uniform token[] xformOpOrder = ["xformOp:translate"]
    def "Asset" (
        instanceable = false
        references = @@@{file}@@@
    )
    {{
{asset}    }}
}}
"#
    )
}

/// Writes a tree's file, which another run may be cooking, whole, and only if it changed.
fn write_tree(path: &Path, bytes: &[u8]) {
    if std::fs::read(path).is_ok_and(|held| held == bytes) {
        return;
    }
    let part = path.with_extension(format!("{}.part", std::process::id()));
    std::fs::write(&part, bytes)
        .and_then(|()| std::fs::rename(&part, path))
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}

fn is_usd(path: &Path) -> bool {
    matches!(
        path.extension()
            .and_then(|x| x.to_str())
            .map(str::to_ascii_lowercase)
            .as_deref(),
        Some("usd" | "usda" | "usdc" | "usdz")
    )
}

fn grove_name(i: usize) -> String {
    format!("grove {i}")
}

/// Cooks the grove's trees, an asset each, with their cards and proxies into an archive under the
/// OS temp directory, whose name follows from the files and `--grove-node`; the cook leaves an
/// archive whose inputs did not change as it is. `None` without a tree file.
pub(super) fn cook_grove(settings: &Settings) -> Option<PathBuf> {
    if settings.grove.is_empty() {
        return None;
    }
    let started = Instant::now();
    let inputs: Vec<PathBuf> = settings
        .grove
        .iter()
        .map(|f| std::path::absolute(f).expect("tree path"))
        .collect();
    let mut h = DefaultHasher::new();
    (&inputs, &settings.grove_node).hash(&mut h);
    let dir = std::env::temp_dir()
        .join("orr-grove")
        .join(format!("{:016x}", h.finish()));
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let mut files = Vec::new();
    for file in inputs {
        match settings.grove_node.as_deref() {
            Some(node) if is_usd(&file) => {
                let path = dir.join(format!("tree-{}.usda", files.len()));
                write_tree(&path, selected_usd(&file, node).as_bytes());
                files.push(path);
            }
            Some(node) => selected_glb(&file, node, &dir, &mut files),
            None => files.push(file),
        }
    }
    let mesh = MeshSettings {
        foliage: Some(FoliageSettings {
            density: Some(1.0 / (GROVE_SPACING * GROVE_SPACING * files.len() as f32)),
            size: FoliageSize::Large,
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let assets = files
        .into_iter()
        .enumerate()
        .map(|(i, path)| AssetSpec {
            name: grove_name(i),
            source: if is_usd(&path) {
                Source::Usd {
                    path,
                    settings: UsdSettings {
                        mesh: mesh.clone(),
                        parts_from_skin: true,
                        ..UsdSettings::default()
                    },
                }
            } else {
                Source::Gltf {
                    path,
                    settings: GltfSettings {
                        layout: GltfLayout::Meshes,
                        mesh: mesh.clone(),
                        parts_from_skin: true,
                        ..GltfSettings::default()
                    },
                }
            },
        })
        .collect();
    let out = dir.join("grove.orr");
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::File(out.clone()), assets)],
    };
    orr_cook::cook(&manifest, &CookOptions::default()).expect("cook the grove");
    log::info!(
        "cooked the grove into {} in {:.1} s",
        out.display(),
        started.elapsed().as_secs_f64()
    );
    Some(out)
}

/// A tree of the grove: everything its file places.
pub(super) struct Tree {
    /// How far it reaches from its trunk, m.
    pub(super) crown: f32,
    parts: Vec<Part>,
}

/// A model of a tree.
struct Part {
    model: ModelId,
    /// The transforms in a copy's pose block, 0 for a model that does not sway.
    block: u32,
    /// Its copies in the tree's space.
    at: Vec<Affine3>,
}

/// Switches the models of `pack` that have cards and a proxy to them with distance.
pub(super) fn set_chains(renderer: &mut Renderer, mount: MountId, pack: &Archive) {
    for e in entries(pack, Class::Model) {
        let name = pack.name(e);
        let far = ["cards", "proxy"].map(|step| {
            let id = AssetId::from_name(&format!("{name}/{step}"));
            renderer.model(mount, id)
        });
        if let [Ok(cards), Ok(proxy)] = far {
            let model = renderer.model(mount, e.id).expect("grove model");
            renderer
                .set_pixel_chain(model, &[cards, proxy], PixelSwitch::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
        }
    }
}

/// The trees of `pack`, which [`cook_grove`] made.
pub(super) fn trees(renderer: &Renderer, mount: MountId, pack: &Archive) -> Vec<Tree> {
    let part = |model, at| {
        let rig = renderer.model_skeleton(model).expect("grove model");
        let block = if rig.is_some() {
            renderer.pose_block(model).expect("grove model")
        } else {
            0
        };
        Part { model, block, at }
    };
    let bounds: HashMap<ModelId, _> = entries(pack, Class::Model)
        .map(|e| {
            let info = ModelInfo::parse(&read_blob(pack, e, 0)).expect("grove model");
            (
                renderer.model(mount, e.id).expect("grove model"),
                info.header.bounds,
            )
        })
        .collect();
    let pages: HashMap<_, _> = entries(pack, Class::InstancePage)
        .map(|e| (renderer.instance_page(mount, e.id).expect("grove page"), e))
        .collect();
    (0..entries(pack, Class::Layout).count())
        .map(|i| {
            let id = AssetId::from_name(&orr::pack::names::layout(&grove_name(i)));
            let layout = renderer.layout(mount, id).expect("grove layout");
            let mut parts = Vec::new();
            let mut placed = BTreeMap::<AssetId, Vec<Affine3>>::new();
            for p in layout.partitions {
                for model in p.posed {
                    let rig = renderer.model_skeleton(model).expect("grove model");
                    let rig = renderer
                        .skeleton_info(mount, rig.expect("a posed model's skeleton"))
                        .expect("grove skeleton");
                    let at = Affine3::from_translation(rig.origin.as_vec3());
                    parts.push(part(model, vec![at]));
                }
                for page in p.pages.into_iter().chain(p.posed_pages) {
                    let entry = pages[&page];
                    let info = &renderer.page(page).expect("grove page").info;
                    assert!(
                        info.motion_times.is_empty() && info.header.frame_skeleton == AssetId::NONE,
                        "--grove expects trees whose instances nothing moves"
                    );
                    let bytes = read_blob(pack, entry, 1);
                    let (mut records, table) =
                        instance::records(&info.header, &bytes).expect("grove records");
                    if info.header.aggregate_start > 0.0 {
                        // Its last record stands in for the others far off.
                        records.pop();
                    }
                    let origin = Vec3::from_array(info.header.cell.map(|v| v as f32)) * CELL;
                    for record in records {
                        let mut local = instance::decode_record(&info.header, &table, &record);
                        local.translation += origin;
                        placed
                            .entry(info.prototypes[usize::from(record.prototype)].model)
                            .or_default()
                            .push(local);
                    }
                }
            }
            parts.extend(
                placed
                    .into_iter()
                    .map(|(id, at)| part(renderer.model(mount, id).expect("grove model"), at)),
            );
            assert!(
                !parts.is_empty(),
                "no grove geometry, check the scene and --grove-node"
            );
            let reach = parts
                .iter()
                .flat_map(|p| p.at.iter().map(|&at| (bounds[&p.model], at)));
            Tree {
                crown: crown(reach),
                parts,
            }
        })
        .collect()
}

/// The grove's copies that sway, each range with the transforms in a copy's pose block.
pub(super) struct Sway {
    copies: Vec<(InstanceRange, u32)>,
    bend: Allocation<WindBend>,
}

impl Sway {
    pub(super) fn record(&self, c: &mut SceneCompute<'_, '_>) {
        for &(copies, parts) in &self.copies {
            c.sway(&Wind {
                copies,
                parts,
                wind: WIND,
                field: None,
                bend: self.bend.gpu(),
                wake: None,
            })
            .expect("sway");
        }
    }
}

fn placements<'f>(
    w: &mut SceneWriter<'f>,
    group: TransformGroupId,
    first: &mut u32,
    model: ModelId,
    pose: Option<Pose>,
    copies: u32,
    settings: &Settings,
) -> (InstanceRange, &'f mut [AffineRows]) {
    let out = w.transforms(group, *first, copies).expect("placements");
    let range = w
        .add_instances(&InstancesDesc {
            model,
            copies,
            transforms: group,
            first: *first,
            pose,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: settings.rt_range,
            animation_range: if pose.is_some() {
                settings.animation_range
            } else {
                0.0
            },
            user_tag: 0,
        })
        .expect("instances");
    *first += copies;
    (range, out)
}

/// Plants `stands` of `trees`, each copy that sways with a pose of its own.
pub(super) fn plant_grove(
    w: &mut SceneWriter<'_>,
    trees: &[Tree],
    stands: &[Stand],
    settings: &Settings,
) -> Sway {
    let mut swaying = Vec::new();
    for stand in stands {
        let parts = &trees[stand.model].parts;
        let each = parts.iter().map(|p| p.at.len()).sum::<usize>();
        log::info!(
            "grove tree {}: {} places, {} models in {each} copies at each",
            stand.model,
            stand.at.len(),
            parts.len(),
        );
        for part in parts {
            let copies = (stand.at.len() * part.at.len()) as u32;
            // A copy finds its pose block by its place in this group.
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: copies,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: anchor(stand.cell).as_dvec3(),
                })
                .expect("grove transforms");
            let pose = (settings.part_animation && part.block > 0).then(|| Pose {
                group: w
                    .create_transform_group(&TransformGroupDesc {
                        count: copies * part.block,
                        writer: GroupWriter::Gpu,
                        kind: GroupKind::Poses,
                        anchor: DVec3::ZERO,
                    })
                    .expect("grove poses"),
                index: 0,
                variants: 1,
                stride: 1,
            });
            let (range, out) = placements(w, group, &mut 0, part.model, pose, copies, settings);
            for (&tree, dst) in stand.at.iter().zip(out.chunks_exact_mut(part.at.len())) {
                for (&at, row) in part.at.iter().zip(dst) {
                    *row = (Affine3::from(tree) * at).into();
                }
            }
            if pose.is_some() {
                swaying.push((range, part.block));
            }
        }
    }
    Sway {
        copies: swaying,
        bend: zeroed_bend(),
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
            let x = 68.0 + GROVE_SPACING * col as f32 + rng.range(-1.8, 1.8);
            let z = -128.0 + GROVE_SPACING * row as f32 + rng.range(-1.8, 1.8);
            let y = h.at(x, z);
            if y <= water_level() || ((93.0..133.0).contains(&x) && (-119.0..-104.0).contains(&z)) {
                continue;
            }
            let model = (rng.unit() * groups.len() as f32) as usize;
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

pub(super) fn scatter(
    w: &mut SceneWriter<'_>,
    h: &Heights,
    stones: &[ModelId],
    settings: &Settings,
) {
    let mut rng = Rng::new(269);
    let mut sets = vec![Vec::new(); stones.len()];
    for _ in 0..4096 {
        let x = rng.range(75.0, 165.0);
        let z = rng.range(-172.0, -117.0);
        let y = h.at(x, z);
        let wet = y <= water_level() + 0.08;
        let index = 2 * ((rng.unit() * (STONES / 2) as f32) as usize) + usize::from(!wet);
        let radius = 0.08 + 0.92 * rng.unit().powi(5);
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
        let (_, out) = placements(w, group, &mut first, model, None, copies, settings);
        out.copy_from_slice(&at);
    }
}
