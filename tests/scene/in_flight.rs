//! Frames in flight: the CPU records frame N + 1 while the GPU still has frame N, an upload
//! window is reused only after its frame has completed, and a group takes memory for its motion
//! once it moves and frees it once its removal's frame has completed. In its own process: a host
//! timeline holds frame N, and the render queue behind it, and the device's memory figures are
//! this target's own. Its tests take turns.

use std::sync::{Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use orr_gpu::{GpuPtr, MemoryKind, QueueKind, TimelinePoint};
use orr_math::DVec3;
use orr_pack::AffineRows;
use orr_scene::testing::{assert_clean, device, read_buffer, wait};
use orr_scene::{
    FrameDesc, FrameTime, GroupKind, GroupWriter, RendererDesc, SceneDesc, SceneRoot, SceneWriter,
    Scenes, TransformGroupDesc, TransformGroupId,
};

fn filled(mark: f32) -> AffineRows {
    AffineRows {
        rows: [[mark; 4]; 3],
    }
}

fn one_at_a_time() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

#[test]
fn cpu_records_ahead_and_windows_wait_for_their_frame() {
    let _turn = one_at_a_time();
    let d = device();
    let render = d.queue(QueueKind::Render).unwrap();
    let mut scenes = Scenes::new(d, &RendererDesc::default()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let list = [s];
    let desc = FrameDesc {
        time: FrameTime::default(),
        scenes: &list,
        low_latency: None,
    };

    // Three groups, one written by each of the next three frames.
    let mut groups = [TransformGroupId(0); 3];
    let mut f = scenes.begin_frame(&desc).unwrap();
    {
        let mut w = f.scene(s).unwrap();
        for g in &mut groups {
            *g = w
                .create_transform_group(&TransformGroupDesc {
                    count: 1024,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
        }
    }
    let mut root = GpuPtr::NULL;
    f.update_scenes(&mut |c| root = c.root).unwrap();
    wait(f.end(&[]).unwrap());

    // Frame N waits for a gate the CPU opens, so it cannot start until then.
    let gate = d.create_host_timeline("gate").unwrap();

    let write = |scenes: &mut Scenes, g: TransformGroupId, mark: f32, wait: &[TimelinePoint]| {
        let mut f = scenes.begin_frame(&desc).unwrap();
        f.scene(s)
            .unwrap()
            .transforms(g, 0, 1024)
            .unwrap()
            .fill(filled(mark));
        let written = Instant::now();
        f.update_scenes(&mut |_| {}).unwrap();
        (f.end(wait).unwrap(), written)
    };
    let (n, _) = write(&mut scenes, groups[0], 1.0, &[gate.point(1)]);
    let started = Instant::now();
    let (_, written_n1) = write(&mut scenes, groups[1], 2.0, &[]);
    assert!(
        started.elapsed() < Duration::from_millis(200),
        "frame N + 1 waited for the GPU"
    );
    assert!(render.completed() < n.value(), "frame N ran past the gate");

    // Frame N + 2 reuses frame N's window, so it waits for frame N.
    let waited = Instant::now();
    let n2 = std::thread::scope(|t| {
        t.spawn(|| {
            std::thread::sleep(Duration::from_millis(300));
            gate.signal(1);
        });
        write(&mut scenes, groups[2], 3.0, &[]).0
    });
    assert!(
        waited.elapsed() >= Duration::from_millis(250),
        "frame N + 2 did not wait"
    );
    wait(n2);
    assert!(render.completed() >= n.value());

    // Each frame's data came from its own window.
    let root: SceneRoot = read_buffer(root, 1)[0];
    let records = read_buffer(root.groups, 4);
    for (g, mark) in groups.iter().zip([1.0, 2.0, 3.0]) {
        let t = read_buffer::<AffineRows>(records[g.0 as usize].current.cast(), 1024);
        assert!(t.iter().all(|t| *t == filled(mark)), "{g:?}");
    }

    // The GPU timestamps of frame N start after the CPU wrote frame N + 1.
    if d.caps().calibrated_timestamps {
        let passes = d.pass_results(n).unwrap();
        let (start, _) = passes[0].cpu.unwrap();
        assert!(
            start > written_n1,
            "frame N started before frame N + 1 was written"
        );
    }
    assert_clean();
}

/// A CPU-written group holds one buffer of transforms until the first frame that writes or moves it
/// after the one that made it, which shows its motion from where it stood; both go with the group.
#[test]
fn a_group_takes_memory_for_its_motion_once_it_moves_and_frees_all_of_it() {
    const COUNT: u32 = 1 << 20;
    const BUFFER: u64 = COUNT as u64 * size_of::<AffineRows>() as u64;
    let _turn = one_at_a_time();
    let d = device();
    let mut scenes = Scenes::new(d, &RendererDesc::default()).unwrap();
    let s = scenes.create_scene(&SceneDesc::default()).unwrap();
    let list = [s];
    let desc = FrameDesc {
        time: FrameTime::default(),
        scenes: &list,
        low_latency: None,
    };
    let run = |scenes: &mut Scenes, write: &mut dyn FnMut(&mut SceneWriter<'_>)| {
        let mut f = scenes.begin_frame(&desc).unwrap();
        write(&mut f.scene(s).unwrap());
        let mut root = GpuPtr::NULL;
        f.update_scenes(&mut |c| root = c.root).unwrap();
        wait(f.end(&[]).unwrap());
        root
    };
    let device_local = || {
        d.collect_garbage();
        d.memory_report().kind(MemoryKind::DeviceLocal).bytes
    };
    let write = |w: &mut SceneWriter<'_>, g| w.transforms(g, 7, 1).unwrap()[0] = filled(3.0);
    let moved = |w: &mut SceneWriter<'_>, g| {
        w.move_transform_group(g, DVec3::new(-2.0, 0.0, 0.0))
            .unwrap();
    };
    // Entry 7 of the frame's transforms and of the last one's, relative to the frame's anchor.
    let mut from_two = filled(1.0);
    from_two.rows[0][3] += 2.0;
    type Change<'a> = &'a dyn Fn(&mut SceneWriter<'_>, TransformGroupId);
    let changes: [(Change<'_>, _); 2] = [
        (&write, [filled(3.0), filled(1.0)]),
        (&moved, [filled(1.0), from_two]),
    ];
    // Frames after the scene's first, which makes what its updates keep.
    for _ in 0..2 {
        run(&mut scenes, &mut |_| {});
    }
    for (change, shown) in changes {
        let before = device_local();
        let mut g = TransformGroupId(0);
        run(&mut scenes, &mut |w| {
            g = w
                .create_transform_group(&TransformGroupDesc {
                    count: COUNT,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            w.transforms(g, 7, 1).unwrap()[0] = filled(1.0);
        });
        run(&mut scenes, &mut |_| {});
        let still = device_local() - before;
        assert!(
            (BUFFER..2 * BUFFER).contains(&still),
            "{still} bytes for a group at rest"
        );
        let root = run(&mut scenes, &mut |w| change(w, g));
        let taken = device_local() - before;
        assert!(taken >= 2 * BUFFER, "{taken} bytes for one that moved");
        let root: SceneRoot = read_buffer(root, 1)[0];
        let r = read_buffer(root.groups.offset(u64::from(g.0)), 1)[0];
        let entry = |p: GpuPtr<u8>| read_buffer::<AffineRows>(p.cast().offset(7), 1)[0];
        assert_eq!([entry(r.current), entry(r.previous)], shown);
        run(&mut scenes, &mut |w| w.remove_transform_group(g));
        // The frame after the removal's has seen it complete.
        run(&mut scenes, &mut |_| {});
        let left = device_local().saturating_sub(before);
        assert!(left < BUFFER, "{left} bytes left of the group");
    }
    assert_clean();
}
