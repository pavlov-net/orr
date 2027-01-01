//! orr_animation's skinned pool on the GPU: the pose kernel's palette entries against the CPU's
//! pose, the joints read back, and the pool's placements and their motion across a move of its
//! anchor.

use std::f32::consts::TAU;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use orr::pack::clip::Clip;
use orr::pack::names::ModelName;
use orr::pack::skeleton::SkeletonInfo;
use orr::pack::{AffineRows, Archive, AssetId, Target};
use orr::scene::{InstanceFlags, SceneDesc, SceneRoot, TransformGroupId};
use orr::{FrameDesc, Renderer};
use orr_animation::{
    ClipId, ClipSource, JointReads, PieceDesc, PoolDesc, PoseArrays, PoseKernels, Rig, Sample,
    SkinnedPool, joint_remap,
};
use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, MeshSettings, NodeSelect, Source};
use orr_gpu::GpuPtr;
use orr_math::{Affine3, DVec3, Mat3, Quat, Vec3};
use tests::gpu::{assert_clean, device, read_buffer, wait};
use tests::pack::read;
use tests::renderer::{Workers, renderer_desc, time};
use tests::scene::mount_pack;

const RIG: &str = "rig";
/// The rig's models: the body, skinned to all four joints, and the arm, skinned to the top two
/// through a skeleton of its own.
const MODELS: [&str; 2] = ["body", "arm"];
const CLIPS: [&str; 2] = ["a", "b"];
const JOINTS: usize = 4;
/// m from the base to the top of the body.
const HEIGHT: f32 = 1.5;
const SLOTS: usize = 3;

/// Palette entries are of order 1, and the faults this test is for (a wrong joint, slot,
/// sample, weight or remap) move them by 0.1 or more. The kernel makes the CPU's float
/// operations over a chain of four joints, where rounding stays near 1e-6; the rest of the
/// room is for the device's sin, cos and acos in slerp, which Vulkan bounds only loosely.
const PALETTE_TOLERANCE: f32 = 1e-4;
/// Offsets kilometers from the anchor round to f32's spacing there, 2^-11 m up to 8 km.
const PLACEMENT_TOLERANCE: f64 = 1e-3;

/// A pool of three pieces poses three slots: from model-space transforms computed and edited
/// on the CPU, from a single clip sample, and from a stack of six crossfades. One piece is posed by the rig's joints in order, one by the same
/// model through a reversed remap, and one is a model of fewer joints with a skeleton of its
/// own. Each palette entry matches the CPU's pose. The next frame poses nothing, so every
/// slot holds its pose, teleports one slot and then moves the pool's anchor kilometers away:
/// every copy stays where it was placed, and none shows motion. Joints read back in both frames
/// have the CPU's transforms and stand where the slots then did.
#[test]
fn the_pose_kernel_matches_the_cpu_pose_and_holds_it_across_an_anchor_move() {
    let pack = cook();
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
    let workers = Workers::with_loading(r.loading(), 1);
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let archive = Archive::from_memory(Arc::clone(&pack)).unwrap();
    let id = AssetId::from_name;
    let names = MODELS.map(ModelName::source);
    let models = names
        .each_ref()
        .map(|n| r.model(mount, id(&n.entry(RIG))).unwrap());
    let skeleton_ids = models.map(|m| r.model_skeleton(m).unwrap().unwrap());
    assert_eq!(skeleton_ids, names.each_ref().map(|n| id(&n.skeleton(RIG))));
    let skeletons = skeleton_ids.map(|s| r.skeleton(mount, s).unwrap());
    let infos = skeleton_ids.map(|s| r.skeleton_info(mount, s).unwrap());
    for (n, info) in names.iter().zip(&infos) {
        let cooked = SkeletonInfo::parse(&blob(&archive, &n.skeleton(RIG), 0)).unwrap();
        assert_eq!(**info, cooked);
    }
    let info = &infos[0];
    assert_eq!(info.joint_count(), JOINTS);
    assert_ne!(info.rest[1].shear, [0.0; 3], "the rest pose shears");
    let arm = joint_remap(info, &infos[1]).unwrap();
    assert!(arm.len() < JOINTS, "the arm has a skeleton of its own");
    let mut rig = Rig::new(Arc::clone(info));
    let [a, b] = CLIPS.map(|clip| {
        let name = names[0].clip(RIG, clip);
        let cpu = r.decode_clip(mount, id(&name)).unwrap();
        let cooked = [0, 1].map(|k| blob(&archive, &name, k));
        assert_eq!(cpu, Clip::parse(&cooked[0], &cooked[1]).unwrap());
        let gpu = r.clip(mount, id(&name)).unwrap();
        assert_eq!(gpu.events[..], cpu.events);
        assert_eq!(&*gpu.events[0].name, clip, "the event write_glb gives it");
        rig.add_clip(ClipSource {
            cpu: Some(cpu),
            gpu: Some(gpu),
        })
    });
    let kernels = PoseKernels::new(&mut r).unwrap();
    let scene = r
        .create_scene(
            &SceneDesc {
                skinned_clusters: 256,
                ..SceneDesc::default()
            },
            &Default::default(),
        )
        .unwrap();

    let reversed: Vec<u16> = (0..JOINTS as u16).rev().collect();
    // Per piece: its skeleton, and the rig joint that poses each of its joints.
    let in_order: Vec<u16> = (0..JOINTS as u16).collect();
    let layout: [(&SkeletonInfo, &[u16]); 3] =
        [(info, &in_order), (info, &reversed), (&infos[1], &arm)];
    let piece = |m: usize, remap| PieceDesc {
        model: models[m],
        skeleton: skeletons[m],
        remap,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: 100.0,
    };
    let pieces = [
        piece(0, None),
        piece(0, Some(&reversed)),
        piece(1, Some(&arm)),
    ];
    let entries_per_slot: usize = layout.iter().map(|(k, _)| k.joint_count()).sum();
    let sample = |clip: ClipId, time, weight| Sample { clip, time, weight };
    // Slot 0 is posed on the CPU, so the jobs that sample, which come first, aren't in slot
    // order.
    let blends = [
        vec![sample(b, 0.55, 1.0)],
        vec![sample(a, 0.3, 1.0)],
        vec![
            sample(a, 0.7, 1.0),
            sample(b, 0.2, 0.6),
            sample(a, 0.95, 0.3),
            sample(b, 0.8, 0.45),
            sample(a, 0.1, 0.2),
            sample(b, 0.35, 0.7),
            sample(a, 0.5, 0.15),
        ],
    ];
    let mut poses = PoseArrays::new(JOINTS, SLOTS);
    for (i, blend) in blends.iter().enumerate() {
        poses.sample(&rig, i, blend);
        poses.pose_mut(i).update_model(&rig);
    }
    poses
        .pose_mut(0)
        .rotate_joint(&rig, 2, Quat::from_rotation_z(0.4));
    let places: [(DVec3, Mat3); SLOTS] = [
        (DVec3::new(1.0, 0.0, 2.0), Mat3::IDENTITY),
        (DVec3::new(-3.0, 0.5, 1.0), Mat3::from_rotation_y(1.2)),
        (DVec3::new(2.0, 0.0, -4.0), Mat3::from_rotation_x(0.3) * 1.5),
    ];
    // Where each copy stands in the world: the origin of the space its model was cooked in at
    // the slot's position.
    let world =
        |(at, linear): (DVec3, Mat3)| (at + (linear * info.origin.as_vec3()).as_dvec3(), linear);

    // The first frame makes the pool and poses its slots.
    frame += 1;
    let listed = [scene];
    let mut f = r.begin_frame(frame_desc(frame, &listed)).unwrap();
    let mut w = f.scene(scene).unwrap();
    let mut pool = SkinnedPool::new(
        device(),
        &mut w,
        &PoolDesc {
            scene,
            rig: &rig,
            skeleton: skeletons[0],
            pieces: &pieces,
            capacity: SLOTS as u32,
            anchor: DVec3::ZERO,
        },
    )
    .unwrap();
    let slots = places.map(|(at, linear)| {
        let slot = pool.alloc().unwrap();
        pool.set_transform(slot, at, linear);
        slot
    });
    pool.pose_cpu(slots[0], poses.pose_mut(0).model());
    pool.pose_gpu(slots[1], &blends[1]);
    pool.pose_gpu(slots[2], &blends[2]);
    pool.write(&mut w).unwrap();
    drop(w);
    let mut reads = JointReads::new();
    let asked = [(slots[2], 3), (slots[0], 2), (slots[1], 0), (slots[1], 3)];
    let posed_at = f.id();
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| {
        root = c.root;
        pool.record(c, &kernels).unwrap();
        reads
            .record(device(), c, &pool, &kernels, posed_at, &asked)
            .unwrap();
    })
    .unwrap();
    wait(f.end().unwrap());
    let palette = SLOTS * entries_per_slot;
    let (posed, _) = entries(root, pool.palette(), palette);
    let (near, _) = entries(root, pool.placements(), SLOTS);

    let mut first = 0;
    for (p, &(skeleton, remap)) in layout.iter().enumerate() {
        for (s, slot) in slots.iter().enumerate() {
            let pose = poses.pose_mut(slot.index());
            let model = pose.model();
            for (j, &rig_joint) in remap.iter().enumerate() {
                let want =
                    AffineRows::from(model[usize::from(rig_joint)] * skeleton.inverse_binds[j]);
                let got = posed[first + s * remap.len() + j];
                let off = want
                    .rows
                    .iter()
                    .flatten()
                    .zip(got.rows.iter().flatten())
                    .map(|(w, g)| (w - g).abs())
                    .fold(0.0, f32::max);
                assert!(
                    off < PALETTE_TOLERANCE,
                    "piece {p}, slot {s}, joint {j}: {off} from the CPU's pose"
                );
            }
        }
        first += SLOTS * remap.len();
    }
    for (s, &place) in places.iter().enumerate() {
        let (at, linear) = world(place);
        let got = Affine3::from(near[s]);
        assert_eq!(got.matrix3, linear, "slot {s} turns");
        let off = got.translation.as_dvec3() - at;
        assert!(off.length() < 1e-6, "slot {s} stands {off} m off");
    }

    // The second frame poses nothing, teleports slot 1 and moves the anchor.
    let far = DVec3::new(5000.0, 0.0, -3000.0);
    let jump = (DVec3::new(4.0, 1.0, -1.0), Mat3::from_rotation_z(0.2));
    frame += 1;
    let mut f = r.begin_frame(frame_desc(frame, &listed)).unwrap();
    let mut w = f.scene(scene).unwrap();
    pool.teleport(slots[1], jump.0, jump.1);
    pool.write(&mut w).unwrap();
    pool.move_anchor(&mut w, far).unwrap();
    drop(w);
    // Not for this frame, which the writer has left.
    pool.set_transform(slots[0], DVec3::ZERO, Mat3::IDENTITY);
    let held_at = f.id();
    f.update_scenes(&mut |c| {
        root = c.root;
        pool.record(c, &kernels).unwrap();
        reads
            .record(device(), c, &pool, &kernels, held_at, &asked)
            .unwrap();
    })
    .unwrap();
    wait(f.end().unwrap());
    let (held, _) = entries(root, pool.palette(), palette);
    assert_eq!(held, posed, "held poses change");
    let (current, previous) = entries(root, pool.placements(), SLOTS);
    let placed = [places[0], jump, places[2]];
    for (s, &place) in placed.iter().enumerate() {
        let (at, linear) = world(place);
        let [now, before] = [current[s], previous[s]].map(Affine3::from);
        assert_eq!(now.matrix3, linear, "slot {s} turns with the move");
        let off = now.translation.as_dvec3() + far - at;
        assert!(
            off.length() < PLACEMENT_TOLERANCE,
            "slot {s} stands {off} m off after the move"
        );
        let motion = now.translation.as_dvec3() - before.translation.as_dvec3();
        assert!(
            now.matrix3 == before.matrix3 && motion.length() < PLACEMENT_TOLERANCE,
            "slot {s} shows motion {motion} m"
        );
    }

    for (at, places) in [(posed_at, &places), (held_at, &placed)] {
        let [read] = &reads.take(at)[..] else {
            panic!("one read of frame {at}");
        };
        assert_eq!(read.frame, at);
        let of = |j: &orr_animation::JointPose| (j.slot, j.joint);
        assert!(read.joints.iter().map(of).eq(asked));
        for j in &read.joints {
            let want = poses.pose_mut(j.slot.index()).model()[j.joint];
            assert!(
                j.model.abs_diff_eq(want, PALETTE_TOLERANCE),
                "{j:?} for {want}"
            );
            let (stands, linear) = world(places[j.slot.index()]);
            let want = stands + (linear * want.translation).as_dvec3();
            let off = j.position.distance(want);
            assert!(
                off < 2.0 * f64::from(PALETTE_TOLERANCE),
                "{j:?} is {off} m off"
            );
        }
    }

    let mut f = r.begin_frame(frame_desc(frame + 1, &listed)).unwrap();
    let mut w = f.scene(scene).unwrap();
    pool.remove(&mut w);
    drop(w);
    f.update_scenes(&mut |_| {}).unwrap();
    wait(f.end().unwrap());
    drop(workers);
    drop(r);
    assert_clean();
}

fn frame_desc(frame: u32, scenes: &[orr::scene::SceneId]) -> FrameDesc<'_> {
    FrameDesc {
        time: time(frame),
        scenes,
        display: None,
    }
}

/// The first `count` entries of transform group `group`'s current and previous buffers, as
/// the scene `root` holds them.
fn entries(
    root: GpuPtr<SceneRoot>,
    group: TransformGroupId,
    count: usize,
) -> (Vec<AffineRows>, Vec<AffineRows>) {
    let root: SceneRoot = read_buffer(root, 1)[0];
    let g = read_buffer(root.groups.offset(u64::from(group.0)), 1)[0];
    let count = count as u64;
    (
        read_buffer(g.current.cast(), count),
        read_buffer(g.previous.cast(), count),
    )
}

/// Blob `index` of entry `name`, decoded.
fn blob(archive: &Archive, name: &str, index: usize) -> Vec<u8> {
    let entry = archive.find(AssetId::from_name(name)).unwrap();
    read(archive, &archive.blobs(entry)[index])
}

/// The rig, cooked from the glTF [`write_glb`] writes, into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let dir = std::env::temp_dir().join(format!("orr-animation-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path: PathBuf = dir.join("rig.glb");
    write_glb(&path);
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: RIG.into(),
                source: Source::Gltf {
                    path,
                    settings: GltfSettings {
                        models: MODELS.map(|node| NodeSelect { node: node.into() }).to_vec(),
                        mesh: MeshSettings {
                            deformation_bound: 2.0,
                            ..MeshSettings::default()
                        },
                        ..GltfSettings::default()
                    },
                },
            }],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0);
    let _ = std::fs::remove_dir_all(&dir);
    pack
}

/// Key times of both clips, s.
const KEYS: [f32; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];

/// A rotation of `angle` about `axis` as glTF stores it.
fn turn(axis: Vec3, angle: f32) -> Vec<f32> {
    Quat::from_axis_angle(axis, angle).to_array().to_vec()
}

/// One animated channel: the node, the path and its value at each of [`KEYS`].
type Channel = (usize, &'static str, fn(f32) -> Vec<f32>);

/// A column of rings from height `low` to `high`, `shift` m along x, skinned across `segments`
/// equal segments to the two skin joints nearest each ring, from skin joint 0 at `low`: its
/// positions, joints, weights and indices.
fn column(
    low: f32,
    high: f32,
    shift: f32,
    segments: u8,
) -> (Vec<f32>, Vec<u8>, Vec<f32>, Vec<u32>) {
    let (rings, sides, radius) = (6u32, 6u32, 0.15f32);
    let mut positions: Vec<f32> = Vec::new();
    let mut joints: Vec<u8> = Vec::new();
    let mut weights: Vec<f32> = Vec::new();
    for r in 0..=rings {
        let v = r as f32 / rings as f32;
        let s = (v * f32::from(segments)).min(f32::from(segments) - 1e-3);
        let (j, u) = (s as u8, s.fract());
        for k in 0..sides {
            let t = TAU * k as f32 / sides as f32;
            let y = low + (high - low) * v;
            positions.extend([shift + radius * t.cos(), y, -radius * t.sin()]);
            joints.extend([j, j + 1, 0, 0]);
            weights.extend([1.0 - u, u, 0.0, 0.0]);
        }
    }
    let at = |r: u32, k: u32| r * sides + k % sides;
    let mut indices: Vec<u32> = Vec::new();
    for r in 0..rings {
        for k in 0..sides {
            let (a, b, c, d) = (at(r, k), at(r, k + 1), at(r + 1, k + 1), at(r + 1, k));
            indices.extend([a, b, c, a, c, d]);
        }
    }
    (positions, joints, weights, indices)
}

/// A chain of four joints with two skinned columns: the body up all four, and the arm, beside
/// it, skinned to a chain of its own named after the top two. Joint 1's rest pose shears, joint 2's scales,
/// and the clips move rotations, translations and scales: `a` turns joints 0, 2 and 3 and
/// slides joint 2, `b` turns joints 0 and 3 and stretches joint 2. Each has an event of its name.
fn write_glb(path: &Path) {
    let segment = HEIGHT / 3.0;
    let arm_shift = 0.3;
    let clips: [(&str, Vec<Channel>); 2] = [
        (
            "a",
            vec![
                (0, "rotation", |t| turn(Vec3::Y, 0.6 * (TAU * t).sin())),
                (2, "rotation", |t| turn(Vec3::Z, 0.5 * (TAU * t).sin())),
                (2, "translation", |t| vec![0.1 * (TAU * t).sin(), 0.5, 0.05]),
                (3, "rotation", |t| {
                    turn(Vec3::X, 0.7 * ((TAU * t).cos() - 1.0))
                }),
            ],
        ),
        (
            "b",
            vec![
                (0, "rotation", |t| turn(Vec3::X, 0.4 * t)),
                (2, "scale", |t| vec![1.0 + 0.3 * t, 0.9, 1.0 - 0.2 * t]),
                (3, "rotation", |t| turn(Vec3::new(0.0, 0.6, 0.8), 1.1 * t)),
            ],
        ),
    ];

    let mut bin: Vec<u8> = Vec::new();
    let mut views = Vec::new();
    let mut add = |bytes: &[u8]| {
        views.push(format!(
            r#"{{"buffer":0,"byteOffset":{},"byteLength":{}}}"#,
            bin.len(),
            bytes.len()
        ));
        bin.extend_from_slice(bytes);
        bin.resize(bin.len().next_multiple_of(4), 0);
        views.len() - 1
    };
    let mut accessors = vec![format!(
        r#"{{"bufferView":{},"componentType":5126,"count":{},"type":"SCALAR","min":[0],"max":[1]}}"#,
        add(bytemuck::cast_slice(&KEYS)),
        KEYS.len()
    )];
    // Per column: its skin's joint nodes, the rest height of the first in segments, and its
    // shift along x.
    let columns = [
        ([0, 1, 2, 3].as_slice(), 0u8, 0.0),
        ([6, 7].as_slice(), 2, arm_shift),
    ];
    let mut meshes = Vec::new();
    let mut skins = Vec::new();
    for &(skin, base, shift) in &columns {
        let segments = skin.len() as u8 - 1;
        let low = f32::from(base) * segment;
        let (positions, joints, weights, indices) = column(low, HEIGHT, shift, segments);
        let vertices = positions.len() / 3;
        let points = positions.chunks(3).map(|p| Vec3::from_slice(p));
        let (lo, hi) = points.fold((Vec3::MAX, Vec3::MIN), |(lo, hi), p| (lo.min(p), hi.max(p)));
        let first = accessors.len();
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5126,"count":{vertices},"type":"VEC3","min":[{},{},{}],"max":[{},{},{}]}}"#,
            add(bytemuck::cast_slice(&positions)),
            lo.x,
            lo.y,
            lo.z,
            hi.x,
            hi.y,
            hi.z,
        ));
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5121,"count":{vertices},"type":"VEC4"}}"#,
            add(&joints)
        ));
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5126,"count":{vertices},"type":"VEC4"}}"#,
            add(bytemuck::cast_slice(&weights))
        ));
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5125,"count":{},"type":"SCALAR"}}"#,
            add(bytemuck::cast_slice(&indices)),
            indices.len()
        ));
        // Each joint's bind pose stands at its rest height, the column's shift along x.
        let inverse_binds: Vec<f32> = (usize::from(base)..usize::from(base) + skin.len())
            .flat_map(|j| {
                let y = -(j as f32) * segment;
                [
                    1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0., -shift, y, 0., 1.,
                ]
            })
            .collect();
        accessors.push(format!(
            r#"{{"bufferView":{},"componentType":5126,"count":{},"type":"MAT4"}}"#,
            add(bytemuck::cast_slice(&inverse_binds)),
            skin.len()
        ));
        meshes.push(format!(
            r#"{{"primitives":[{{"attributes":{{"POSITION":{},"JOINTS_0":{},"WEIGHTS_0":{}}},"indices":{}}}]}}"#,
            first,
            first + 1,
            first + 2,
            first + 3
        ));
        let joints: Vec<String> = skin.iter().map(ToString::to_string).collect();
        skins.push(format!(
            r#"{{"joints":[{}],"inverseBindMatrices":{}}}"#,
            joints.join(","),
            first + 4
        ));
    }
    let mut animations = Vec::new();
    for (name, channels) in &clips {
        let mut samplers = Vec::new();
        let mut targets = Vec::new();
        for (node, target, value) in channels {
            let values: Vec<f32> = KEYS.iter().flat_map(|&t| value(t)).collect();
            let kind = if *target == "rotation" {
                "VEC4"
            } else {
                "VEC3"
            };
            accessors.push(format!(
                r#"{{"bufferView":{},"componentType":5126,"count":{},"type":"{kind}"}}"#,
                add(bytemuck::cast_slice(&values)),
                KEYS.len()
            ));
            samplers.push(format!(
                r#"{{"input":0,"output":{},"interpolation":"LINEAR"}}"#,
                accessors.len() - 1
            ));
            targets.push(format!(
                r#"{{"sampler":{},"target":{{"node":{node},"path":"{target}"}}}}"#,
                samplers.len() - 1
            ));
        }
        animations.push(format!(
            r#"{{"name":"{name}","extras":{{"orr_events":{{"{name}":0.5}}}},"samplers":[{}],"channels":[{}]}}"#,
            samplers.join(","),
            targets.join(",")
        ));
    }
    let json = format!(
        r#"{{"asset":{{"version":"2.0"}},"scene":0,"scenes":[{{"nodes":[0,4,5,6]}}],
"nodes":[{{"name":"j0","rotation":[0,0.2,0,0.98],"children":[1]}},
{{"name":"j1","matrix":[1,0,0,0, 0.25,1,0,0, 0,0,1,0, 0,{segment},0,1],"children":[2]}},
{{"name":"j2","translation":[0,{segment},0],"scale":[1.1,0.9,1],"children":[3]}},
{{"name":"j3","translation":[0,{segment},0]}},
{{"name":"body","mesh":0,"skin":0}},
{{"name":"arm","mesh":1,"skin":1}},
{{"name":"j2","translation":[{arm_shift},{arm_base},0],"children":[7]}},
{{"name":"j3","translation":[0,{segment},0]}}],
"skins":[{skins}],
"meshes":[{meshes}],
"animations":[{animations}],
"accessors":[{accessors}],
"bufferViews":[{views}],
"buffers":[{{"byteLength":{len}}}]}}"#,
        arm_base = 2.0 * segment,
        skins = skins.join(","),
        meshes = meshes.join(","),
        animations = animations.join(","),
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
    std::fs::write(path, glb).unwrap();
}
