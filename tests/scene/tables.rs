//! Scene tables, uploads, groups, lights and views against what was written.

use std::assert_matches;

use orr_gpu::{GpuPtr, Hazards, MemoryKind, Stages};
use orr_math::{DQuat, DVec3, Quat, UVec2, Vec2, Vec3, Vec4};
use orr_pack::AffineRows;
use orr_scene::{
    CopyVariant, DebugLod, FrameDesc, FrameTime, GroupKind, GroupWriter, InstanceFlags,
    InstanceGpu, InstanceRange, InstancesDesc, Lens, Light, LightGpu, MaterialGpu, MaterialId,
    Pose, Projection, SceneCompute, SceneDesc, SceneId, SceneRoot, Scenes, SlotStateGpu,
    TextureFilter, TransformGroupDesc, TransformGroupId, ViewConstants, ViewDesc, ViewHistoryId,
    WorldPos,
};
use tests::gpu::{assert_clean, device, dispatch, read_buffer, wait};
use tests::renderer::renderer_desc;
use tests::scene::shaders::{placement, reconstruct};
use tests::scene::{focus, mount_quad, slot_records};

fn frame<'a>(scenes: &'a [SceneId]) -> FrameDesc<'a> {
    FrameDesc {
        time: FrameTime {
            absolute: 0.0,
            delta: 1.0 / 60.0,
        },
        scenes,
        low_latency: None,
    }
}

fn transform(i: u32, mark: f32) -> AffineRows {
    let f = i as f32;
    AffineRows {
        rows: [
            [1.0, 0.0, mark, f * 0.5],
            [0.0, 1.0, 0.0, -f],
            [0.0, 0.0, 1.0, mark + f * 0.25],
        ],
    }
}

/// Runs one frame of `scene` with `write`, waits for it and returns the scene root.
fn run_frame(
    scenes: &mut Scenes,
    scene: SceneId,
    write: impl FnOnce(&mut orr_scene::SceneWriter<'_>),
) -> SceneRoot {
    run_frame_with(scenes, scene, None, write, |_| {})
}

/// [`run_frame`] with the scene's focus set at `at`.
fn run_frame_at(
    scenes: &mut Scenes,
    scene: SceneId,
    at: DVec3,
    write: impl FnOnce(&mut orr_scene::SceneWriter<'_>),
) -> SceneRoot {
    run_frame_with(scenes, scene, Some(at), write, |_| {})
}

/// [`run_frame`] with a focus at `at`, if any, and `compute` at the scene compute point.
fn run_frame_with(
    scenes: &mut Scenes,
    scene: SceneId,
    at: Option<DVec3>,
    write: impl FnOnce(&mut orr_scene::SceneWriter<'_>),
    mut compute: impl FnMut(&mut SceneCompute<'_, '_>),
) -> SceneRoot {
    let list = [scene];
    let mut f = scenes.begin_frame(&frame(&list)).unwrap();
    if let Some(at) = at {
        f.add_focus(scene, focus(at)).unwrap();
    }
    write(&mut f.scene(scene).unwrap());
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| {
        root = c.root;
        compute(c);
    })
    .unwrap();
    wait(f.end(&[]).unwrap());
    read_buffer(root, 1)[0]
}

#[test]
fn instance_and_material_tables_read_back_as_written() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let (_workers, model) = mount_quad(&mut scenes);
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let list = [s];
    let mut f = scenes.begin_frame(&frame(&list)).unwrap();
    let mut mats = f.materials();
    let materials: Vec<(MaterialId, MaterialGpu)> = (0..3)
        .map(|i| {
            let mut m: MaterialGpu = bytemuck::Zeroable::zeroed();
            m.base_color = [i as f32, 0.5, 0.25];
            m.specular_ior = 1.5;
            m.surface = i;
            (mats.create(&m).unwrap(), m)
        })
        .collect();
    let mut w = f.scene(s).unwrap();
    let g = w
        .create_transform_group(&TransformGroupDesc {
            count: 1000,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::new(100.0, 0.0, -50.0),
        })
        .unwrap();
    let pose_group = w
        .create_transform_group(&TransformGroupDesc {
            count: 64,
            writer: GroupWriter::Gpu,
            kind: GroupKind::Poses,
            anchor: DVec3::ZERO,
        })
        .unwrap();
    for (i, t) in w.transforms(g, 0, 1000).unwrap().iter_mut().enumerate() {
        *t = transform(i as u32, 0.0);
    }
    let a = w
        .add_instances(&InstancesDesc {
            model,
            copies: 600,
            transforms: g,
            first: 0,
            pose: Some(Pose {
                group: pose_group,
                index: 3,
                variants: 4,
                stride: 4,
            }),
            material_set: Some(12),
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 300.0,
            animation_range: 50.0,
            user_tag: 77,
        })
        .unwrap();
    let b = w
        .add_instances(&InstancesDesc {
            model,
            copies: 400,
            transforms: g,
            first: 600,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::NO_CAMERA,
            rt_range: 0.0,
            animation_range: 0.0,
            user_tag: 3,
        })
        .unwrap();
    assert_eq!((a.first, b.first), (0, 600));
    // A later write of the flags and of the debug hold over part of a range, and an earlier variant write overlapped
    // by a later one.
    let part = InstanceRange {
        first: 100,
        count: 50,
    };
    w.set_instance_flags(part, InstanceFlags::CAST_ONLY);
    w.debug_lod(part, Some(DebugLod::Level(2)));
    let first = CopyVariant {
        pose: 1,
        material_set: 2,
        section_mask: 0xf0f0,
    };
    w.copy_variants(b, 10, &[first; 20]).unwrap();
    let second = CopyVariant {
        pose: 7,
        material_set: 0,
        section_mask: 1,
    };
    w.copy_variants(b, 25, &[second; 10]).unwrap();
    drop(w);
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| root = c.root).unwrap();
    wait(f.end(&[]).unwrap());

    let root: SceneRoot = read_buffer(root, 1)[0];
    let got = slot_records(&root, 0, 1000);
    for (slot, inst) in got.iter().enumerate() {
        let slot = slot as u32;
        let variant = match slot {
            635.. => 0,
            625.. => u32::from_le_bytes([7, 0, 1, 0]),
            610.. => u32::from_le_bytes([1, 2, 0xf0, 0xf0]),
            _ => 0,
        };
        let flagged = (100..150).contains(&slot);
        let expected = if slot < 600 {
            InstanceGpu {
                group: g.0,
                group_index: slot,
                model: model.0,
                material_base: 12,
                pose_group: pose_group.0,
                pose_index: 3,
                rt_range: 0x5cb0, // 300 as f16
                animation_range: 0x5240,
                flags: if flagged { 4 } else { 3 },
                page_flags: if flagged { 6 } else { 4 },
                pose_variants: 4,
                pose_stride: 4,
                debug_lod: if flagged { 0x8002 } else { 0 },
                user_tag: 77,
                variant,
                first_emissive: u32::MAX,
                emissive_count: 0,
                // Copies of one material set show one row of runs.
                run: got[0].run,
            }
        } else {
            InstanceGpu {
                group: g.0,
                group_index: slot,
                model: model.0,
                material_base: u32::MAX,
                pose_group: 0,
                pose_index: 0,
                rt_range: 0,
                animation_range: 0,
                flags: 65,
                page_flags: 4,
                pose_variants: 0,
                pose_stride: 0,
                debug_lod: 0,
                user_tag: 3,
                variant,
                first_emissive: u32::MAX,
                emissive_count: 0,
                run: 0,
            }
        };
        assert_eq!(
            bytemuck::bytes_of(inst),
            bytemuck::bytes_of(&expected),
            "slot {slot}: {inst:?}"
        );
    }
    // Zeroed when handed out; then the PTLAS kernel marks each slot seen, and traces none of
    // the copies whose flags hide them from every ray.
    let untraced = SlotStateGpu {
        stable_frames: 30,
        rt_flags: 8,
        ..bytemuck::Zeroable::zeroed()
    };
    let state: Vec<SlotStateGpu> = read_buffer(root.slot_state, 1000);
    assert!(
        state[600..]
            .iter()
            .all(|s| bytemuck::bytes_of(s) == bytemuck::bytes_of(&untraced))
    );
    let last = materials.iter().map(|(id, _)| id.0).max().unwrap();
    let table = read_buffer(root.materials, u64::from(last) + 1);
    for (id, m) in &materials {
        let got = &table[id.0 as usize];
        let stored = MaterialGpu {
            texture_streams: scenes.texture_streams(),
            ..*m
        };
        assert_eq!(
            bytemuck::bytes_of(&stored),
            bytemuck::bytes_of(got),
            "{id:?}"
        );
    }
    assert_clean();
}

#[test]
fn ptlas_groups_neighbors_across_copy_ranges_without_moving_slots() {
    let mut scenes = Scenes::new(device(), &renderer_desc()).unwrap();
    let (_workers, model) = mount_quad(&mut scenes);
    let scene = scenes
        .create_scene(&SceneDesc {
            partition_instances: 2,
            ..SceneDesc::default()
        })
        .unwrap();
    let root = run_frame_at(&mut scenes, scene, DVec3::ZERO, |w| {
        for i in 0..2 {
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: 2,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::X * f64::from(i),
                })
                .unwrap();
            let range = w
                .add_instances(&InstancesDesc {
                    model,
                    copies: 2,
                    transforms: group,
                    first: 0,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RAY,
                    rt_range: 200.0,
                    animation_range: 0.0,
                    user_tag: i,
                })
                .unwrap();
            assert_eq!(range.first, i * 2);
            let near = transform(0, 0.0);
            let mut far = near;
            far.rows[0][3] = 80.0;
            w.transforms(group, 0, 2).unwrap().fill(near);
            w.transforms(group, 1 - i, 1).unwrap()[0] = far;
        }
    });
    let held = read_buffer(root.slot_ptlas, 4);
    let partitions = held.iter().map(|h| h.partition).collect::<Vec<_>>();
    assert_ne!(partitions[0], partitions[1]);
    assert_eq!(partitions[0], partitions[3]);
    assert_eq!(partitions[1], partitions[2]);
    let copies = slot_records(&root, 0, 4);
    for (i, copy) in copies.iter().enumerate() {
        assert_eq!(
            (copy.user_tag, copy.group_index),
            (i as u32 / 2, i as u32 % 2)
        );
    }
    assert_clean();
}

/// Copies of one call share an entry of what they have in common, but for one that shows another
/// material set, until it turns back.
#[test]
fn copies_share_an_entry_while_they_show_one_material_set() {
    let mut scenes = Scenes::new(device(), &renderer_desc()).unwrap();
    let (_workers, model) = mount_quad(&mut scenes);
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let mut copies = None;
    let mut show = |material_set| {
        let root = run_frame(&mut scenes, s, |w| {
            let range = *copies.get_or_insert_with(|| {
                let transforms = w
                    .create_transform_group(&TransformGroupDesc {
                        count: 3,
                        writer: GroupWriter::Cpu,
                        kind: GroupKind::Placements,
                        anchor: DVec3::ZERO,
                    })
                    .unwrap();
                w.add_instances(&InstancesDesc {
                    model,
                    copies: 3,
                    transforms,
                    first: 0,
                    pose: None,
                    material_set: Some(0),
                    flags: InstanceFlags::RASTER,
                    rt_range: 0.0,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .unwrap()
            });
            let variant = CopyVariant {
                material_set,
                ..CopyVariant::default()
            };
            w.copy_variants(range, 1, &[variant]).unwrap();
        });
        let copies = read_buffer(root.copies, 3);
        let runs = slot_records(&root, 0, 3)
            .iter()
            .map(|r| r.run)
            .collect::<Vec<_>>();
        (copies.iter().map(|c| c.placed).collect::<Vec<_>>(), runs)
    };
    let (placed, runs) = show(1);
    assert!(
        placed[0] == placed[2] && placed[0] != placed[1],
        "{placed:?}"
    );
    assert!(runs[0] == runs[2] && runs[0] != runs[1], "{runs:?}");
    let (back, runs) = show(0);
    assert_eq!(back, [placed[0]; 3]);
    assert_eq!(runs, [runs[0]; 3]);
    assert_clean();
}

/// The tables of a scene of many copies stay where they are as it takes more, those that only hold
/// what a frame writes too, and hold the copies it had.
#[test]
fn large_copy_tables_grow_in_place() {
    const MORE: u32 = 40_000;
    let mut scenes = Scenes::new(device(), &renderer_desc()).unwrap();
    let (_workers, model) = mount_quad(&mut scenes);
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let mut groups = Vec::new();
    let mut tables = Vec::new();
    for _ in 0..5 {
        let root = run_frame(&mut scenes, s, |w| {
            let transforms = w
                .create_transform_group(&TransformGroupDesc {
                    count: MORE,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            let range = w
                .add_instances(&InstancesDesc {
                    model,
                    copies: MORE,
                    transforms,
                    first: 0,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RASTER,
                    rt_range: 0.0,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .unwrap();
            groups.push((range.first, transforms.0));
        });
        for &(first, group) in &groups {
            let held = slot_records(&root, first, MORE);
            let wrong = (0..MORE)
                .find(|&i| (held[i as usize].group, held[i as usize].group_index) != (group, i));
            assert_eq!(wrong, None, "of {} copies", groups.len() as u32 * MORE);
        }
        let cut = read_buffer(root.cut, 1)[0];
        let held = [root.copies.address(), root.slot_state.address()];
        tables.push((held, [cut.slots.address(), cut.listed.address()]));
    }
    assert_eq!(tables[1..], [tables[1]; 4], "{tables:?}");
    assert_clean();
}

#[test]
fn transforms_land_in_one_scatter_from_one_or_four_threads() {
    const N: u32 = 100_000;
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let mut groups = [TransformGroupId(0); 2];
    run_frame(&mut scenes, s, |w| {
        for g in &mut groups {
            *g = w
                .create_transform_group(&TransformGroupDesc {
                    count: N,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
        }
    });
    let list = [s];
    let mut f = scenes.begin_frame(&frame(&list)).unwrap();
    {
        let mut w = f.scene(s).unwrap();
        for (i, t) in w
            .transforms(groups[0], 0, N)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *t = transform(i as u32, 1.0);
        }
        let all = w.transforms(groups[1], 0, N).unwrap();
        std::thread::scope(|scope| {
            for (q, quarter) in all.chunks_mut((N / 4) as usize).enumerate() {
                scope.spawn(move || {
                    for (i, t) in quarter.iter_mut().enumerate() {
                        *t = transform((q * (N / 4) as usize + i) as u32, 1.0);
                    }
                });
            }
        });
    }
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| root = c.root).unwrap();
    let point = f.end(&[]).unwrap();
    wait(point);

    let root: SceneRoot = read_buffer(root, 1)[0];
    let records = read_buffer(root.groups, 3);
    let one = read_buffer::<AffineRows>(records[groups[0].0 as usize].current.cast(), u64::from(N));
    let four =
        read_buffer::<AffineRows>(records[groups[1].0 as usize].current.cast(), u64::from(N));
    assert!(
        one.iter()
            .enumerate()
            .all(|(i, t)| *t == transform(i as u32, 1.0))
    );
    assert_eq!(one, four, "four threads wrote a different table");

    // The frame's figures arrive once a later frame starts after it completed.
    let f = scenes.begin_frame(&frame(&list)).unwrap();
    f.end(&[]).unwrap();
    let stats = scenes.stats();
    assert_eq!(stats.scatter_dispatches, 1);
    let words = 2 * u64::from(N) * 12;
    assert!(stats.scatter_words >= words && stats.scatter_words < words + 1024);
    let upload = stats.gpu.iter().find(|p| p.name == "upload").unwrap();
    if device().caps().pass_statistics {
        assert!(upload.stats.unwrap().compute >= words);
    }
    assert!(stats.upload_bytes >= 2 * u64::from(N) * 48);
    assert_clean();
}

#[test]
fn scene_compute_uploads_a_slice_contiguously() {
    const N: usize = 37;
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let values: Vec<[f32; 3]> = (0..N).map(|i| [i as f32, -(i as f32), 0.5]).collect();
    let bytes = size_of_val(values.as_slice()) as u64;
    let out = d
        .gpu_malloc::<[f32; 3]>(MemoryKind::Readback, N as u64, "slice")
        .unwrap();
    let list = [s];
    let mut f = scenes.begin_frame(&frame(&list)).unwrap();
    f.update_scenes(&mut |c| {
        // A value before it leaves the window off a 16-byte boundary.
        c.put(&7u32).unwrap();
        let src = c.put_slice(&values).unwrap();
        assert_eq!(src.address().0 % 16, 0);
        c.cmd
            .barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        c.cmd.copy(out.gpu().cast(), src.cast(), bytes);
        c.cmd
            .barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    })
    .unwrap();
    wait(f.end(&[]).unwrap());
    assert_eq!(out.as_slice().unwrap(), values.as_slice());
    assert_clean();
}

#[test]
fn previous_transforms_follow_writes() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let mut g = TransformGroupId(0);
    let write = |w: &mut orr_scene::SceneWriter<'_>, g: TransformGroupId, mark: f32| {
        for (i, t) in w.transforms(g, 0, 4).unwrap().iter_mut().enumerate() {
            *t = transform(i as u32, mark);
        }
    };
    let read = |root: &SceneRoot, g: TransformGroupId| {
        let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
        let cur = read_buffer::<AffineRows>(r.current.cast(), 4);
        let prev = read_buffer::<AffineRows>(r.previous.cast(), 4);
        (r.current == r.previous, cur, prev)
    };
    let expect = |mark: f32| (0..4).map(|i| transform(i, mark)).collect::<Vec<_>>();

    let root = run_frame(&mut scenes, s, |w| {
        g = w
            .create_transform_group(&TransformGroupDesc {
                count: 4,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .unwrap();
        write(w, g, 1.0);
    });
    let (same, cur, _) = read(&root, g);
    assert!(same, "a new group's previous is its current");
    assert_eq!(cur, expect(1.0));

    let root = run_frame(&mut scenes, s, |w| write(w, g, 2.0));
    let (same, cur, prev) = read(&root, g);
    assert!(!same);
    assert_eq!((cur, prev), (expect(2.0), expect(1.0)));

    let root = run_frame(&mut scenes, s, |_| {});
    let (same, cur, _) = read(&root, g);
    assert!(same, "an unwritten group keeps previous == current");
    assert_eq!(cur, expect(2.0));

    let root = run_frame(&mut scenes, s, |w| write(w, g, 3.0));
    let (_, cur, prev) = read(&root, g);
    assert_eq!((cur, prev), (expect(3.0), expect(2.0)));

    // Entries 1 and 2 teleport: their previous is their new transform, the others move.
    let root = run_frame(&mut scenes, s, |w| {
        w.transforms(g, 0, 1).unwrap()[0] = transform(0, 4.0);
        for (i, t) in w
            .transforms_without_motion(g, 1, 2)
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            *t = transform(i as u32 + 1, 4.0);
        }
    });
    let (_, cur, prev) = read(&root, g);
    let mut moved = expect(4.0);
    moved[3] = transform(3, 3.0);
    assert_eq!(cur, moved);
    assert_eq!(prev, [transform(0, 3.0), moved[1], moved[2], moved[3]]);
    assert_clean();
}

/// `t` moved by `d` in its translation.
fn shifted(t: AffineRows, d: Vec3) -> AffineRows {
    let mut rows = t.rows;
    for (r, d) in rows.iter_mut().zip(d.to_array()) {
        r[3] += d;
    }
    AffineRows { rows }
}

#[test]
fn a_moved_group_keeps_last_frames_transforms_in_place() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    // Into another cell; every sum below is exact in f32.
    let (from, to) = (
        DVec3::new(100.5, 0.0, -50.25),
        DVec3::new(400.5, 8.0, -1074.25),
    );
    let back = (from - to).as_vec3();
    let read = |root: &SceneRoot, g: TransformGroupId| {
        let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
        (
            read_buffer::<AffineRows>(r.current.cast(), 4),
            read_buffer::<AffineRows>(r.previous.cast(), 4),
        )
    };
    let anchor = |root: &SceneRoot, g: TransformGroupId| {
        let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
        WorldPos {
            cell: r.anchor_cell.into(),
            offset: r.anchor_offset.into(),
        }
    };
    // Made and moved in one frame, it starts where the move put it.
    let mut g = TransformGroupId(0);
    let root = run_frame(&mut scenes, s, |w| {
        g = w
            .create_transform_group(&TransformGroupDesc {
                count: 4,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::new(-700.0, 0.0, 0.0),
            })
            .unwrap();
        w.move_transform_group(g, from).unwrap();
        for (i, t) in w.transforms(g, 0, 3).unwrap().iter_mut().enumerate() {
            *t = transform(i as u32, 0.5);
        }
    });
    assert_eq!(anchor(&root, g), WorldPos::new(from, 8));
    // Written in the frame before the move too, so the move leaves its buffers as they were.
    run_frame(&mut scenes, s, |w| {
        for (i, t) in w.transforms(g, 0, 3).unwrap().iter_mut().enumerate() {
            *t = transform(i as u32, 1.0);
        }
    });
    // Entry 0 stays as written and moves with the anchor; entry 1 is written back where it
    // stood, with motion; entry 2 teleports, written before the move; entry 3 stays hidden.
    let root = run_frame(&mut scenes, s, |w| {
        w.transforms_without_motion(g, 2, 1).unwrap()[0] = transform(2, 5.0);
        w.move_transform_group(g, to).unwrap();
        w.transforms(g, 1, 1).unwrap()[0] = shifted(transform(1, 1.0), back);
    });
    let zero = AffineRows {
        rows: [[0.0; 4]; 3],
    };
    let (cur, prev) = read(&root, g);
    assert_eq!(
        cur,
        [
            transform(0, 1.0),
            shifted(transform(1, 1.0), back),
            transform(2, 5.0),
            zero
        ]
    );
    assert_eq!(
        prev,
        [
            shifted(transform(0, 1.0), back),
            shifted(transform(1, 1.0), back),
            transform(2, 5.0),
            zero
        ]
    );
    assert_eq!(anchor(&root, g), WorldPos::new(to, 8));

    // The frame after, unwritten, it holds still where the move left it.
    let root = run_frame(&mut scenes, s, |_| {});
    let (cur, prev) = read(&root, g);
    assert_eq!(cur, prev);
    assert_clean();
}

#[test]
fn a_moved_gpu_group_finds_last_frames_transforms_relative_to_its_new_anchor() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let (from, to) = (DVec3::new(-3.0, 1.5, 7.0), DVec3::new(509.0, 1.5, -2041.0));
    // Runs a frame whose scene compute copies `values`, if any, over the group's current
    // transforms at `current`, and returns the scene root.
    let run = |scenes: &mut Scenes,
               write: &mut dyn FnMut(&mut orr_scene::SceneWriter<'_>),
               current: Option<(GpuPtr<u8>, &[AffineRows])>| {
        run_frame_with(scenes, s, None, write, |c| {
            if let Some((dst, values)) = current {
                let src = c.put_slice(values).unwrap();
                c.cmd
                    .barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
                c.cmd.copy(dst, src.cast(), size_of_val(values) as u64);
                c.cmd
                    .barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
            }
        })
    };
    let record = |root: &SceneRoot, g: TransformGroupId| {
        read_buffer(root.groups.offset(u64::from(g.0)), 1)[0]
    };
    let mut g = TransformGroupId(0);
    run(
        &mut scenes,
        &mut |w| {
            g = w
                .create_transform_group(&TransformGroupDesc {
                    count: 3,
                    writer: GroupWriter::Gpu,
                    kind: GroupKind::Placements,
                    anchor: from,
                })
                .unwrap();
        },
        None,
    );
    // Its buffers swap each frame: a frame's previous is the next one's current.
    let first = run(&mut scenes, &mut |_| {}, None);
    let next = record(&first, g).previous;
    let held = [transform(0, 2.0), transform(1, 2.0), transform(2, 2.0)];
    let after = run(&mut scenes, &mut |_| {}, Some((next, &held)));
    // The other buffer is the moved frame's current.
    let moved = record(&after, g).previous;
    let now = [transform(0, 3.0), transform(1, 3.0), transform(2, 3.0)];
    let root = run(
        &mut scenes,
        &mut |w| w.move_transform_group(g, to).unwrap(),
        Some((moved, &now)),
    );
    let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
    assert_eq!((r.current, r.previous), (moved, next));
    let back = (from - to).as_vec3();
    assert_eq!(read_buffer::<AffineRows>(r.current.cast(), 3), now);
    assert_eq!(
        read_buffer::<AffineRows>(r.previous.cast(), 3),
        held.map(|t| shifted(t, back))
    );
    assert_clean();
}

/// A view of `scene` of 64 by 64 pixels from `position`.
fn view(scene: SceneId, history: ViewHistoryId, position: DVec3) -> ViewDesc {
    ViewDesc {
        scene,
        history,
        position,
        rotation: Quat::IDENTITY,
        projection: Projection::Centered {
            fov_y: 1.0,
            near: 0.1,
        },
        lens: Lens::default(),
        render_extent: UVec2::splat(64),
        output_extent: UVec2::splat(64),
        jitter: Vec2::ZERO,
        camera_cut: false,
        mip_bias: 0.0,
        texture_filter: TextureFilter::Hardware,
        sample_index: 0,
        seed: 0,
    }
}

/// Each frame gives a group that kernels write another buffer, and keeps last frame's transforms and,
/// once a view has motion blur, those of the frame before: for groups made, moved and removed on the
/// way, and past frames that were lost. A frame that does no more for its groups writes no record of
/// one.
#[test]
fn gpu_written_groups_keep_the_transforms_of_the_frames_before() {
    const FRAMES: u32 = 48;
    /// From this frame on a view has motion blur.
    const BLURRED: u32 = 20;
    /// Each does something to the groups, in turn, and the third of them is lost.
    const EVERY: u32 = 5;
    /// Frames after the change until nothing of it is left to do.
    const SETTLED: u32 = 3;
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let history = scenes.create_view_history().unwrap();
    let desc = |count| TransformGroupDesc {
        count,
        writer: GroupWriter::Gpu,
        kind: GroupKind::Placements,
        anchor: DVec3::ZERO,
    };
    // Each group and where the last frames' transforms are, this frame's last.
    let mut groups: Vec<(TransformGroupId, Vec<GpuPtr<u8>>)> = Vec::new();
    // The records of an idle frame without a view and with one.
    let mut idle = [None; 2];
    let list = [s];
    for i in 0..FRAMES {
        let change = (i % EVERY == 0).then_some(i / EVERY);
        // Whether the frame is lost, and then run again without the change, which stays.
        let lost = change.is_some_and(|c| c % 3 == 2);
        for run in 0..1 + u32::from(lost) {
            let mut f = scenes.begin_frame(&frame(&list)).unwrap();
            let mut w = f.scene(s).unwrap();
            if let Some(c) = change.filter(|_| run == 0) {
                if c % 2 == 1 {
                    w.remove_transform_group(groups.swap_remove(0).0);
                }
                let k = c as usize % groups.len().max(1);
                if let Some(&(g, _)) = groups.get(k) {
                    w.move_transform_group(g, DVec3::new(f64::from(i), 0.0, 0.0))
                        .unwrap();
                }
                if let Some(&(g, _)) = groups.get(k + 1) {
                    w.spins(g, 0, 1).unwrap();
                }
                for _ in 0..2 {
                    groups.push((w.create_transform_group(&desc(2)).unwrap(), Vec::new()));
                }
            }
            drop(w);
            let mut root = GpuPtr::NULL;
            f.update_scenes(&mut |c| root = c.root).unwrap();
            if lost && run == 0 {
                continue;
            }
            if i >= BLURRED {
                f.raster_view_with(
                    &view(s, history, DVec3::ZERO),
                    &orr_scene::turn_requests([64; 2]),
                    None,
                )
                .unwrap();
            }
            wait(f.end(&[]).unwrap());
            let root: SceneRoot = read_buffer(root, 1)[0];
            for (g, held) in &mut groups {
                let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
                let what = format!("frame {i}, {g:?}");
                // What it had in its first frame is the last one's too.
                let last = held.last().copied().unwrap_or(r.current);
                assert_eq!(r.previous, last, "{what}");
                assert!(held.is_empty() || r.current != last, "{what}");
                // A view has motion blur first after its frame's update.
                if i > BLURRED && held.len() > 1 {
                    assert_eq!(r.before, held[held.len() - 2], "{what}");
                }
                held.push(r.current);
            }
            // Kernels turn the buffers of all of them by now.
            if i % EVERY > SETTLED {
                let records = scenes.stats().scatter_records;
                let idle = &mut idle[usize::from(i > BLURRED)];
                assert_eq!(records, *idle.get_or_insert(records), "frame {i}");
            }
        }
    }
    assert_clean();
}

#[test]
fn a_removed_group_gives_its_id_to_the_next_and_one_in_use_stays() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let (_workers, model) = mount_quad(&mut scenes);
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let desc = |count| TransformGroupDesc {
        count,
        writer: GroupWriter::Cpu,
        kind: GroupKind::Placements,
        anchor: DVec3::ZERO,
    };
    let (mut g, mut range) = (TransformGroupId(0), InstanceRange { first: 0, count: 0 });
    run_frame(&mut scenes, s, |w| {
        g = w.create_transform_group(&desc(4)).unwrap();
        range = w
            .add_instances(&InstancesDesc {
                model,
                copies: 4,
                transforms: g,
                first: 0,
                pose: None,
                material_set: None,
                flags: InstanceFlags::RASTER,
                rt_range: 0.0,
                animation_range: 0.0,
                user_tag: 0,
            })
            .unwrap();
    });
    let mut taken = TransformGroupId(0);
    let root = run_frame(&mut scenes, s, |w| {
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            w.remove_transform_group(g);
        }));
        assert!(refused.is_err(), "a group its copies read was removed");
        w.remove(range);
        w.remove_transform_group(g);
        let removed = w.create_transform_group(&desc(4)).unwrap();
        let stale = w.transforms(removed, 0, 4).unwrap();
        w.remove_transform_group(removed);
        taken = w.create_transform_group(&desc(2)).unwrap();
        stale.fill(transform(0, 1.0));
    });
    assert_eq!(taken, g);
    let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
    assert_eq!(r.count, 2, "the id holds the new group's record");
    let rows = read_buffer::<AffineRows>(r.current.cast(), 2);
    assert!(bytemuck::bytes_of(&rows[0]).iter().all(|&b| b == 0));
    assert_clean();
}

#[test]
fn an_unlisted_scene_records_nothing() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let a = scenes.create_scene(&SceneDesc::default()).unwrap();
    let b = scenes.create_scene(&SceneDesc::default()).unwrap();
    let both = [a, b];
    let mut f = scenes.begin_frame(&frame(&both)).unwrap();
    let mut roots = Vec::new();
    f.update_scenes(&mut |c| roots.push(c.root)).unwrap();
    wait(f.end(&[]).unwrap());

    let only_b = [b];
    let mut f = scenes.begin_frame(&frame(&only_b)).unwrap();
    let frame_b = f.id();
    assert_matches!(f.scene(a).err(), Some(orr_scene::Error::NotListed(_)));
    let mut computed = Vec::new();
    f.update_scenes(&mut |c| computed.push(c.scene)).unwrap();
    wait(f.end(&[]).unwrap());
    assert_eq!(computed, [b]);
    let ra: SceneRoot = read_buffer(roots[0], 1)[0];
    let rb: SceneRoot = read_buffer(roots[1], 1)[0];
    assert_eq!(
        ra.frame_index,
        frame_b as u32 - 1,
        "the unlisted scene's root was written"
    );
    assert_eq!(rb.frame_index, frame_b as u32);

    let f = scenes.begin_frame(&frame(&[])).unwrap();
    f.end(&[]).unwrap();
    assert_eq!(scenes.stats().scenes_updated, 1);
    assert_clean();
}

#[test]
fn lights_move_with_the_render_origin() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let far = DVec3::new(20_000.25, 30.5, -9_000.125);
    let light = Light::Sphere {
        position: far,
        radius: 0.1,
        intensity: Vec3::new(1.0, 0.0, 0.0),
        shaping: None,
        shadows: true,
    };
    let origin_of = |root: &SceneRoot| {
        DVec3::new(
            f64::from(root.origin_cell[0]),
            f64::from(root.origin_cell[1]),
            f64::from(root.origin_cell[2]),
        ) * 256.0
    };
    let rect_center = DVec3::new(-31_000.5, 12.0, 4_000.75);
    let rect = Light::Rect {
        center: rect_center,
        edge_x: Vec3::X,
        edge_y: Vec3::Z,
        luminance: Vec3::ONE,
        shaping: None,
        shadows: true,
    };
    let sun = Light::Directional(orr_scene::DirectionalLight {
        direction_to_light: Vec3::Y,
        illuminance: Vec3::splat(1e5),
        angular_radius: 0.0047,
        disc: orr_scene::DiscProfile::LimbDarkened,
    });
    let check = |root: &SceneRoot| {
        let l: Vec<LightGpu> = read_buffer(root.lights, 3);
        // Render positions equal the CPU's from the f64 inputs.
        assert_eq!(Vec3::from(l[0].position), (far - origin_of(root)).as_vec3());
        assert_eq!(
            Vec3::from(l[1].position),
            (rect_center - origin_of(root)).as_vec3()
        );
        assert_eq!((l[0].kind, l[1].kind, l[2].kind), (2, 3, 1));
        assert_eq!(l[2].position, [0.0; 3]);
    };
    // The lights are written against the old origin and the focus moves in the same frame.
    let root = run_frame_at(&mut scenes, s, far + DVec3::new(10.0, 0.0, 0.0), |w| {
        for l in [&light, &rect, &sun] {
            w.add_light(l).unwrap();
        }
    });
    assert_eq!(origin_of(&root), DVec3::new(19_968.0, 0.0, -9_216.0));
    check(&root);
    // A focus 2 km away moves the origin and the lights without rewriting them.
    let root = run_frame_at(&mut scenes, s, far + DVec3::new(2000.0, 0.0, 0.0), |_| {});
    assert_eq!(origin_of(&root).x, 22_016.0);
    check(&root);
    assert_clean();
}

#[test]
fn view_constants_project_and_reconstruct_render_positions() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let history = scenes.create_view_history().unwrap();
    let camera = DVec3::new(-12_345.5, 210.0, 8_000.75);
    let rotation = (DQuat::from_rotation_y(0.7) * DQuat::from_rotation_x(-0.2)).as_quat();
    // A render size an upscaler rounds to; the output's aspect ratio is 16:9.
    let extent = UVec2::new(853, 480);
    let jitter = Vec2::new(0.3, -0.4);
    let list = [s];
    let mut f = scenes.begin_frame(&frame(&list)).unwrap();
    f.add_focus(s, focus(camera)).unwrap();
    f.update_scenes(&mut |_| {}).unwrap();
    let view = f
        .raster_view(&ViewDesc {
            scene: s,
            history,
            position: camera,
            rotation,
            projection: Projection::Centered {
                fov_y: 1.0,
                near: 0.1,
            },
            lens: Lens::default(),
            render_extent: extent,
            output_extent: UVec2::new(1280, 720),
            jitter,
            camera_cut: true,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: 0,
            seed: 0,
        })
        .unwrap();

    // Render-space points in front of the camera, projected on the CPU with the
    // constants' own matrices.
    let vc: ViewConstants = {
        let point = f.end(&[]).unwrap();
        wait(point);
        read_buffer(view.view, 1)[0]
    };
    let root: SceneRoot = read_buffer(view.scene, 1)[0];
    let origin = WorldPos {
        cell: orr_math::IVec3::from_slice(&root.origin_cell[..3]),
        offset: Vec3::ZERO,
    };
    let eye = WorldPos::new(camera, 8).relative_to(origin, 8);
    assert_eq!(Vec3::from_slice(&vc.eye_render[..3]), eye);
    let rows = |m: [[f32; 4]; 4]| orr_math::Mat4::from_cols_array_2d(&m).transpose();
    let clip = rows(vc.clip_from_view_jittered);
    let unjittered = rows(vc.clip_from_view);
    let aspect = unjittered.y_axis.y.abs() / unjittered.x_axis.x;
    assert!((aspect - 16.0 / 9.0).abs() < 1e-5, "aspect {aspect}");

    // A point on the view axis lands at the image center plus the jitter, so each sample
    // sits at its pixel center minus the jitter.
    let axis = clip * Vec4::new(0.0, 0.0, -10.0, 1.0);
    let pixel = (axis.truncate().truncate() / axis.w * 0.5 + 0.5) * extent.as_vec2();
    let center = extent.as_vec2() * 0.5 + jitter;
    assert!(
        (pixel - center).abs().max_element() < 1e-3,
        "{pixel} vs {center}"
    );
    // Reverse Z, infinite far: depth 1 at the near plane.
    let near = clip * Vec4::new(0.0, 0.0, -0.1, 1.0);
    assert!((near.z / near.w - 1.0).abs() < 1e-6);

    let mut points = Vec::new();
    let mut samples = Vec::new();
    for i in 0..256 {
        let t = i as f32 / 256.0;
        let local = Vec3::new(
            (t * 37.0).sin() * 3.0,
            (t * 11.0).cos() * 2.0,
            -1.0 - 400.0 * t * t,
        );
        let render = rotation * local + eye;
        let c = clip * local.extend(1.0);
        let ndc = c.truncate() / c.w;
        samples.push([ndc.x * 0.5 + 0.5, ndc.y * 0.5 + 0.5, ndc.z, 0.0]);
        points.push(render);
    }
    let mut samples_buf = d
        .gpu_malloc::<[f32; 4]>(MemoryKind::Upload, 256, "samples")
        .unwrap();
    samples_buf
        .as_mut_slice()
        .unwrap()
        .copy_from_slice(&samples);
    let out = d
        .gpu_malloc::<[f32; 4]>(MemoryKind::Readback, 256, "out")
        .unwrap();
    let mut root_buf = d
        .gpu_malloc::<reconstruct::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    root_buf.as_mut_slice().unwrap()[0] = reconstruct::Root {
        view: view.view,
        samples: samples_buf.gpu(),
        out: out.gpu(),
        count: 256,
        _pad: 0,
    };
    // The constants stay in the frame's upload window until a later frame reuses it.
    dispatch(&reconstruct::MODULE, "main", root_buf.gpu(), 4);
    for (got, want) in out.as_slice().unwrap().iter().zip(&points) {
        let got = Vec3::from_slice(&got[..3]);
        let err = (got - *want).length() / (*want - eye).length();
        assert!(err < 1e-4, "{got} vs {want}");
    }
    assert_clean();
}

#[test]
fn exposure_slots_advance_per_render_of_a_view() {
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let history = scenes.create_view_history().unwrap();
    let list = [s];
    let mut slots = Vec::new();
    // The view renders on frames 1, 2 and 4 only.
    for frame_id in 1..=4 {
        let mut f = scenes.begin_frame(&frame(&list)).unwrap();
        if frame_id != 3 {
            let view = f.raster_view(&view(s, history, DVec3::ZERO)).unwrap();
            wait(f.end(&[]).unwrap());
            let vc: ViewConstants = read_buffer(view.view, 1)[0];
            slots.push([vc.exposure_slot, vc.exposure_newest, vc.exposure_next]);
        } else {
            wait(f.end(&[]).unwrap());
        }
    }
    // Lit with the exposure of the render two before where the last one's output passes may still
    // be writing theirs.
    let delayed = d.caps().occupancy_priority && d.queue(orr_gpu::QueueKind::Compute).is_some();
    let lit = if delayed { [2, 0, 1] } else { [0, 1, 2] };
    assert_eq!(slots, [[lit[0], 0, 1], [lit[1], 1, 2], [lit[2], 2, 0]]);
    assert_clean();
}

#[test]
fn copies_are_placed_relative_to_the_eye_from_cells() {
    const N: u32 = 64;
    let d = device();
    let mut scenes = Scenes::new(d, &renderer_desc()).unwrap();
    let (_workers, model) = mount_quad(&mut scenes);
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let history = scenes.create_view_history().unwrap();
    let anchor = DVec3::new(20_480.75, 12.0, -31_999.5);
    let camera = DVec3::new(20_300.125, 40.0, -31_500.0);
    let list = [s];
    let mut f = scenes.begin_frame(&frame(&list)).unwrap();
    {
        let mut w = f.scene(s).unwrap();
        let g = w
            .create_transform_group(&TransformGroupDesc {
                count: N,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor,
            })
            .unwrap();
        for (i, t) in w.transforms(g, 0, N).unwrap().iter_mut().enumerate() {
            *t = transform(i as u32, 0.125);
        }
        w.add_instances(&InstancesDesc {
            model,
            copies: N,
            transforms: g,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER,
            rt_range: 0.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .unwrap();
        f.add_focus(s, focus(camera)).unwrap();
    }
    f.update_scenes(&mut |_| {}).unwrap();
    let view = f.raster_view(&view(s, history, camera)).unwrap();
    wait(f.end(&[]).unwrap());

    let out = d
        .gpu_malloc::<[f32; 4]>(MemoryKind::Readback, u64::from(2 * N), "placements")
        .unwrap();
    let mut root = d
        .gpu_malloc::<placement::Root>(MemoryKind::Upload, 1, "root")
        .unwrap();
    root.as_mut_slice().unwrap()[0] = placement::Root {
        scene: view.scene,
        view: view.view,
        out: out.gpu(),
        count: N,
        _pad: 0,
    };
    dispatch(&placement::MODULE, "main", root.gpu(), 1);
    let eye = WorldPos::new(camera, 8);
    let base = WorldPos::new(anchor, 8).relative_to(eye, 8);
    for (i, got) in out.as_slice().unwrap().chunks(2).enumerate() {
        let t = transform(i as u32, 0.125).rows;
        let want = base + Vec3::new(t[0][3], t[1][3], t[2][3]);
        assert_eq!(Vec3::from_slice(&got[0][..3]), want, "copy {i}");
        assert_eq!(got[0][..3], got[1][..3], "a new group's previous transform");
        let exact = anchor - camera + DVec3::new(t[0][3].into(), t[1][3].into(), t[2][3].into());
        assert!((want.as_dvec3() - exact).abs().max_element() < 1e-4);
    }
    assert_clean();
}
