//! A made-up broadleaf tree the examples cook from glTF: a trunk of two joints, branches up it,
//! side branches off each and twigs off those, each a joint whose wood and leaves follow it
//! rigidly through one skin, as a foliage cook with rigid parts from the skin takes it. Leaves
//! are double-sided quads clustered around each twig's end. The same seed gives the same tree.

use std::path::Path;

use orr::math::{Mat4, Quat, Vec3};

use crate::vegetation::Rng;

/// m from the ground to the trunk's top.
pub const HEIGHT: f32 = 9.0;
/// Branches up the trunk.
const BRANCHES: usize = 14;
/// Side branches along each branch.
const SIDES: usize = 3;
/// Twigs along each side branch.
const TWIGS: usize = 3;
/// Leaves around each twig's end.
const LEAVES: usize = 32;
/// m of a leaf's length and width.
const LEAF: [f32; 2] = [0.14, 0.09];
/// m from a twig's end that its leaves reach.
const CLUSTER: f32 = 0.3;

/// A joint: where it pivots, which way its wood grows and how far, and its parent.
struct Joint {
    at: Vec3,
    grows: Vec3,
    radius: [f32; 2],
    parent: Option<usize>,
}

/// Vertex streams of one skinned mesh, each vertex on one joint.
#[derive(Default)]
struct Streams {
    positions: Vec<[f32; 3]>,
    normals: Vec<[f32; 3]>,
    joints: Vec<[u16; 4]>,
    indices: Vec<u32>,
}

impl Streams {
    fn vertex(&mut self, p: Vec3, n: Vec3, joint: usize) -> u32 {
        self.positions.push(p.to_array());
        self.normals.push(n.to_array());
        self.joints.push([joint as u16, 0, 0, 0]);
        self.positions.len() as u32 - 1
    }

    /// An open tapered tube of `sides` along `j`'s wood.
    fn tube(&mut self, j: &Joint, joint: usize, sides: u32) {
        let axis = j.grows.normalize();
        let u = axis.any_orthonormal_vector();
        let v = axis.cross(u);
        let base = self.positions.len() as u32;
        for (end, r) in j.radius.into_iter().enumerate() {
            for k in 0..sides {
                let a = std::f32::consts::TAU * k as f32 / sides as f32;
                let n = u * a.cos() + v * a.sin();
                self.vertex(j.at + j.grows * end as f32 + n * r, n, joint);
            }
        }
        for k in 0..sides {
            let (a, b) = (base + k, base + (k + 1) % sides);
            let (c, d) = (b + sides, a + sides);
            self.indices.extend([a, b, c, a, c, d]);
        }
    }
}

/// The tree's joints, parents first.
fn skeleton(seed: &mut Rng) -> Vec<Joint> {
    let split = HEIGHT * 0.45;
    let mut joints = vec![
        Joint {
            at: Vec3::ZERO,
            grows: Vec3::Y * split,
            radius: [0.3, 0.22],
            parent: None,
        },
        Joint {
            at: Vec3::Y * split,
            grows: Vec3::Y * (HEIGHT - split),
            radius: [0.22, 0.06],
            parent: Some(0),
        },
    ];
    let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
    for b in 0..BRANCHES {
        let t = b as f32 / (BRANCHES - 1) as f32;
        let y = HEIGHT * (0.33 + 0.6 * t);
        let yaw = golden * b as f32 + 0.3 * seed.range(-1.0, 1.0);
        let pitch = (0.5 + 0.35 * t + 0.1 * seed.range(-1.0, 1.0)).min(1.4);
        let out = Vec3::new(
            yaw.cos() * pitch.cos(),
            pitch.sin(),
            yaw.sin() * pitch.cos(),
        );
        let branch = joints.len();
        joints.push(Joint {
            at: Vec3::Y * y,
            grows: out * (4.0 - 2.2 * t),
            radius: [0.1 - 0.04 * t, 0.035],
            parent: Some(if y < split { 0 } else { 1 }),
        });
        for s in 0..SIDES {
            let along = 0.4 + 0.25 * s as f32;
            let p = &joints[branch];
            let turn = Quat::from_axis_angle(
                p.grows.normalize().any_orthonormal_vector(),
                0.7 * if s % 2 == 0 { 1.0 } else { -1.0 },
            );
            let spin = Quat::from_axis_angle(p.grows.normalize(), seed.range(-1.0, 1.0) * 3.1);
            let dir = (spin * turn * p.grows.normalize() + Vec3::Y * 0.3).normalize();
            let side = joints.len();
            joints.push(Joint {
                at: p.at + p.grows * along,
                grows: dir * (1.5 - 0.3 * s as f32),
                radius: [0.03, 0.012],
                parent: Some(branch),
            });
            for w in 0..TWIGS {
                let p = &joints[side];
                let jitter = Vec3::new(
                    seed.range(-1.0, 1.0),
                    seed.range(-1.0, 1.0),
                    seed.range(-1.0, 1.0),
                ) * 0.6;
                let dir = (p.grows.normalize() + jitter + Vec3::Y * 0.2).normalize();
                joints.push(Joint {
                    at: p.at + p.grows * (0.45 + 0.275 * w as f32),
                    grows: dir * 0.45,
                    radius: [0.01, 0.005],
                    parent: Some(side),
                });
            }
        }
    }
    joints
}

/// Writes the tree as a GLB to `path`, grown from `seed`: two meshes on one skin, the wood
/// (rough brown) and the leaves (double-sided green).
pub fn write_glb(path: &Path, seed: u64) {
    let mut seed = Rng::new(seed);
    let joints = skeleton(&mut seed);
    let mut wood = Streams::default();
    let mut leaves = Streams::default();
    for (i, j) in joints.iter().enumerate() {
        wood.tube(j, i, if j.radius[0] > 0.05 { 10 } else { 5 });
        if j.radius[0] > 0.015 {
            continue;
        }
        let end = j.at + j.grows;
        for _ in 0..LEAVES {
            let c = end
                + Vec3::new(
                    seed.range(-1.0, 1.0),
                    seed.range(-1.0, 1.0),
                    seed.range(-1.0, 1.0),
                ) * CLUSTER;
            let n = Vec3::new(
                seed.range(-1.0, 1.0),
                seed.range(-1.0, 1.0) + 0.6,
                seed.range(-1.0, 1.0),
            )
            .normalize_or(Vec3::Y);
            let u = n.any_orthonormal_vector();
            let spin = Quat::from_axis_angle(n, seed.range(-1.0, 1.0) * 3.1);
            let (u, v) = (spin * u * LEAF[0], spin * n.cross(u) * LEAF[1]);
            let at = [c - u * 0.5, c - v * 0.5, c + u * 0.5, c + v * 0.5];
            let k = at.map(|p| leaves.vertex(p, n, i));
            leaves.indices.extend([k[0], k[1], k[2], k[0], k[2], k[3]]);
        }
    }

    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut accessors = Vec::new();
    let mut add = |bytes: &[u8], component: u32, count: usize, ty: &str, bounds: String| {
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            bin.len(),
            bytes.len()
        ));
        bin.extend_from_slice(bytes);
        bin.resize(bin.len().next_multiple_of(4), 0);
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":{component},"count":{count},"type":"{ty}"{bounds}}}"#,
            views.len() - 1
        ));
        accessors.len() - 1
    };
    let mut primitive = |s: &Streams, material: usize| {
        let lo: [f32; 3] =
            std::array::from_fn(|a| s.positions.iter().map(|p| p[a]).fold(f32::MAX, f32::min));
        let hi: [f32; 3] =
            std::array::from_fn(|a| s.positions.iter().map(|p| p[a]).fold(f32::MIN, f32::max));
        let n = s.positions.len();
        let p = add(
            bytemuck::cast_slice(&s.positions),
            5126,
            n,
            "VEC3",
            format!(r#","min":{lo:?},"max":{hi:?}"#),
        );
        let nm = add(
            bytemuck::cast_slice(&s.normals),
            5126,
            n,
            "VEC3",
            String::new(),
        );
        let j = add(
            bytemuck::cast_slice(&s.joints),
            5123,
            n,
            "VEC4",
            String::new(),
        );
        let w = add(
            bytemuck::cast_slice(&vec![[1.0f32, 0.0, 0.0, 0.0]; n]),
            5126,
            n,
            "VEC4",
            String::new(),
        );
        let i = add(
            bytemuck::cast_slice(&s.indices),
            5125,
            s.indices.len(),
            "SCALAR",
            String::new(),
        );
        format!(
            r#"{{"attributes":{{"POSITION":{p},"NORMAL":{nm},"JOINTS_0":{j},"WEIGHTS_0":{w}}},"indices":{i},"material":{material}}}"#
        )
    };
    let wood = primitive(&wood, 0);
    let leaves = primitive(&leaves, 1);
    let binds: Vec<[f32; 16]> = joints
        .iter()
        .map(|j| Mat4::from_translation(-j.at).to_cols_array())
        .collect();
    let ib = add(
        bytemuck::cast_slice(&binds),
        5126,
        binds.len(),
        "MAT4",
        String::new(),
    );

    let nodes: Vec<String> = joints
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let local = j.at - j.parent.map_or(Vec3::ZERO, |p| joints[p].at);
            let children: Vec<String> = (0..joints.len())
                .filter(|&c| joints[c].parent == Some(i))
                .map(|c| c.to_string())
                .collect();
            let children = if children.is_empty() {
                String::new()
            } else {
                format!(r#","children":[{}]"#, children.join(","))
            };
            format!(
                r#"{{"name":"joint {i}","translation":{:?}{children}}}"#,
                local.to_array()
            )
        })
        .chain([r#"{"name":"tree","mesh":0,"skin":0}"#.to_string()])
        .collect();
    let joint_list: Vec<String> = (0..joints.len()).map(|j| j.to_string()).collect();
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0,{mesh}]}}],
"nodes":[{nodes}],
"skins":[{{"joints":[{joint_list}],"inverseBindMatrices":{ib}}}],
"materials":[{{"pbrMetallicRoughness":{{"baseColorFactor":[0.22,0.15,0.1,1],"metallicFactor":0,"roughnessFactor":0.9}}}},
{{"doubleSided":true,"pbrMetallicRoughness":{{"baseColorFactor":[0.12,0.3,0.06,1],"metallicFactor":0,"roughnessFactor":0.6}}}}],
"meshes":[{{"primitives":[{wood},{leaves}]}}],
"accessors":[{accessors}],
"bufferViews":[{views}],
"buffers":[{{"byteLength":{len}}}]}}"#,
        mesh = joints.len(),
        nodes = nodes.join(","),
        joint_list = joint_list.join(","),
        accessors = accessors.join(","),
        views = views.join(","),
        len = bin.len(),
    );
    let mut json = json.into_bytes();
    json.resize(json.len().next_multiple_of(4), b' ');
    let mut glb = Vec::new();
    glb.extend(b"glTF");
    glb.extend(2u32.to_le_bytes());
    glb.extend(((12 + 8 + json.len() + 8 + bin.len()) as u32).to_le_bytes());
    glb.extend((json.len() as u32).to_le_bytes());
    glb.extend(b"JSON");
    glb.extend(&json);
    glb.extend((bin.len() as u32).to_le_bytes());
    glb.extend(b"BIN\0");
    glb.extend(&bin);
    std::fs::write(path, glb).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
}
