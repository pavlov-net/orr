//! A moving view of the pond's edge. The forest, the grove and the stones use independent
//! seeds so a change to one leaves the others in place.

use std::hash::{DefaultHasher, Hash, Hasher};
use std::path::{Path, PathBuf};
use std::time::Instant;

use orr::Renderer;
use orr::gpu::{Allocation, Device, MemoryKind};
use orr::math::{Affine3, DVec3, Mat3, Vec2, Vec3};
use orr::pack::material::{Material, slot};
use orr::pack::{AffineRows, Archive, AssetId, Class, Target};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstanceRange, InstancesDesc, ModelId, MountId,
    PixelSwitch, Pose, SceneCompute, SceneWriter, TransformGroupDesc, TransformGroupId, Wind,
    WindBend,
};
use orr_cook::{
    ArchiveSpec, AssetSpec, CookOptions, FoliageSettings, FoliageSize, GltfSettings, Manifest,
    MeshSettings, NodeSelect, Source, TextureSettings, Usage, UsdSettings,
};

use super::{
    EYE_HEIGHT, Heights, Rng, Settings, Stand, anchor, cell_of, crown, mesh_info, water_level,
};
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

/// m between the grove's trees.
const GROVE_SPACING: f32 = 6.0;
/// The air over the grove, m/s along world x and z.
const WIND: Vec2 = Vec2::new(3.0, 1.5);

fn usd(path: &Path) -> bool {
    path.extension().is_some_and(|e| {
        ["usd", "usda", "usdc", "usdz"]
            .iter()
            .any(|u| e.eq_ignore_ascii_case(u))
    })
}

fn grove_name(i: usize) -> String {
    format!("grove {i}")
}

/// Cooks the grove's trees with their cards and proxies into an archive under the OS temp
/// directory, named after the files and the settings; the cook leaves an archive whose inputs did
/// not change as it is. `None` without a tree file.
pub(super) fn cook_grove(settings: &Settings) -> Option<PathBuf> {
    if settings.grove.is_empty() {
        return None;
    }
    let started = Instant::now();
    let files: Vec<PathBuf> = settings
        .grove
        .iter()
        .map(|f| std::fs::canonicalize(f).unwrap_or_else(|e| panic!("{}: {e}", f.display())))
        .collect();
    let mut h = DefaultHasher::new();
    (&files, &settings.grove_node).hash(&mut h);
    let dir = std::env::temp_dir().join("orr-grove");
    std::fs::create_dir_all(&dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display()));
    let out = dir.join(format!("grove-{:016x}.orr", h.finish()));
    let mesh = MeshSettings {
        foliage: Some(FoliageSettings {
            density: Some(1.0 / (GROVE_SPACING * GROVE_SPACING * files.len() as f32)),
            size: FoliageSize::Large,
            ..FoliageSettings::default()
        }),
        ..MeshSettings::default()
    };
    let models: Vec<NodeSelect> = settings
        .grove_node
        .iter()
        .map(|n| NodeSelect { node: n.clone() })
        .collect();
    let assets = files
        .into_iter()
        .enumerate()
        .map(|(i, path)| AssetSpec {
            name: grove_name(i),
            source: if usd(&path) {
                Source::Usd {
                    path,
                    settings: UsdSettings {
                        models: models.clone(),
                        mesh: mesh.clone(),
                        parts_from_skin: true,
                        ..UsdSettings::default()
                    },
                }
            } else {
                Source::Gltf {
                    path,
                    settings: GltfSettings {
                        models: models.clone(),
                        mesh: mesh.clone(),
                        parts_from_skin: true,
                        ..GltfSettings::default()
                    },
                }
            },
        })
        .collect();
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

/// The grove's trees, each switching to its cards and its proxy with distance: every model of
/// the archive that has them, with how far it reaches from its trunk.
pub(super) fn trees(
    renderer: &mut Renderer,
    mount: MountId,
    pack: &Archive,
) -> Vec<(ModelId, f32)> {
    let mut names: Vec<&str> = pack
        .entries()
        .iter()
        .filter(|e| e.class == Class::Model as u16)
        .filter_map(|e| pack.name(e).strip_suffix("/cards"))
        .collect();
    names.sort_unstable();
    assert!(!names.is_empty(), "no foliage in the grove's files");
    names
        .into_iter()
        .map(|name| {
            let model = |name: &str| {
                renderer
                    .model(mount, AssetId::from_name(name))
                    .unwrap_or_else(|e| panic!("{name}: {e}"))
            };
            let tree = model(name);
            let steps = [
                model(&format!("{name}/cards")),
                model(&format!("{name}/proxy")),
            ];
            renderer
                .set_pixel_chain(tree, &steps, PixelSwitch::default())
                .unwrap_or_else(|e| panic!("{name}: {e}"));
            let mesh = mesh_info(pack, name).unwrap_or_else(|| panic!("{name} has no mesh"));
            (tree, crown(&mesh))
        })
        .collect()
}

/// The grove's copies that sway, by stand.
pub(super) struct Sway {
    stands: Vec<(InstanceRange, u32)>,
    bend: Allocation<WindBend>,
}

impl Sway {
    pub(super) fn record(&self, c: &mut SceneCompute<'_, '_>) {
        for &(copies, parts) in &self.stands {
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

/// Plants `stands` of `trees`, whose pose blocks hold `blocks` transforms, each copy with a pose
/// of its own.
pub(super) fn plant_grove(
    w: &mut SceneWriter<'_>,
    gpu: &Device,
    trees: &[(ModelId, f32)],
    blocks: &[u32],
    stands: &[Stand],
    rt_range: f32,
) -> Sway {
    let mut bend = gpu
        .gpu_malloc::<WindBend>(MemoryKind::Readback, 1, "grove bend")
        .expect("grove bend");
    bend.as_mut_slice()
        .expect("mapped")
        .fill(bytemuck::Zeroable::zeroed());
    let stands = stands
        .iter()
        .map(|stand| {
            let copies = stand.at.len() as u32;
            let parts = blocks[stand.model];
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: copies,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: anchor(stand.cell).as_dvec3(),
                })
                .expect("grove transforms");
            w.transforms(group, 0, copies)
                .expect("placements")
                .copy_from_slice(&stand.at);
            let poses = w
                .create_transform_group(&TransformGroupDesc {
                    count: copies * parts,
                    writer: GroupWriter::Gpu,
                    kind: GroupKind::Poses,
                    anchor: DVec3::ZERO,
                })
                .expect("grove poses");
            let range = w
                .add_instances(&InstancesDesc {
                    model: trees[stand.model].0,
                    copies,
                    transforms: group,
                    first: 0,
                    pose: Some(Pose {
                        group: poses,
                        index: 0,
                        variants: 1,
                        stride: 1,
                    }),
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range,
                    animation_range: rt_range,
                    user_tag: 0,
                })
                .expect("grove trees");
            (range, parts)
        })
        .collect();
    Sway { stands, bend }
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

pub(super) fn scatter(w: &mut SceneWriter<'_>, h: &Heights, stones: &[ModelId], rt_range: f32) {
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
        placements(w, group, &mut first, model, copies, rt_range).copy_from_slice(&at);
    }
}
