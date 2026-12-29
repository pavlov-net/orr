//! Memory that runs out where a test asks, in every allocation a call makes.

use std::sync::LazyLock;

use libloading::{Library, Symbol};
use orr::Renderer;

use super::*;

/// How often work is tried with too little memory, each time with enough for one more
/// allocation, before it has all it needs or is given up.
#[derive(Clone, Copy)]
pub(super) enum Shortages {
    None,
    /// Until it succeeds, so that each allocation it makes has failed once.
    All,
    /// This many times.
    First(u32),
}

/// The layer that makes memory run out, where the tests run under it (`tests/software_gpu.bzl`).
pub(super) fn shortage() -> Option<&'static Library> {
    static LAYER: LazyLock<Option<Library>> = LazyLock::new(|| {
        let path = std::env::var_os("MEMORY_LAYER")?;
        // SAFETY: a library of this repository, without initializers.
        Some(unsafe { Library::new(path) }.unwrap())
    });
    LAYER.as_ref()
}

/// What `work` gives with memory for `takes` allocations of this thread, or of the process if
/// `everywhere`, and those after the next, which fails; whether one did. Beginning a list and a
/// submit allocate too if `commands`.
pub(super) fn with_takes<R>(
    layer: &Library,
    takes: u32,
    everywhere: bool,
    commands: bool,
    work: impl FnOnce() -> R,
) -> (R, bool) {
    // SAFETY: the types tests/memory_layer gives them.
    let (begin, end) = unsafe {
        let begin: Symbol<'_, extern "C" fn(u32, bool, bool)> =
            layer.get("shortage_begin").unwrap();
        let end: Symbol<'_, extern "C" fn() -> bool> = layer.get("shortage_end").unwrap();
        (begin, end)
    };
    begin(takes, everywhere, commands);
    let out = work();
    (out, end())
}

/// What `work` gives after `short`; `None` if it was given up.
pub(super) fn with_shortages<R, E: std::fmt::Display>(
    short: Shortages,
    mut work: impl FnMut() -> Result<R, E>,
) -> Option<R> {
    let (Some(layer), Shortages::All | Shortages::First(_)) = (shortage(), short) else {
        return Some(work().unwrap_or_else(|e| panic!("{e}")));
    };
    for takes in 0.. {
        if matches!(short, Shortages::First(n) if takes == n) {
            return None;
        }
        match with_takes(layer, takes, false, false, &mut work) {
            (Ok(out), _) => return Some(out),
            (Err(e), true) => {
                let why = e.to_string();
                assert!(why.contains("out of device memory"), "{why}");
            }
            (Err(e), false) => panic!("{e}"),
        }
    }
    None
}

/// What the process holds once the device is done with its work.
#[derive(Clone, Copy, Debug)]
struct Taken {
    /// Bytes of each kind of memory but the upload windows'.
    memory: [u64; 3],
    /// The image slot after the last of a few that are free: later, the more are taken.
    image_slot: u32,
    threads: usize,
}

impl Taken {
    fn more_than(&self, before: &Self) -> bool {
        // One block of staging stays to spare, whether or not it did before.
        let spare = [0, 0, renderer_desc().budgets.stream_block];
        (0..3).any(|i| self.memory[i] > before.memory[i].max(spare[i]))
            || self.image_slot > before.image_slot
            || self.threads > before.threads
    }
}

/// Checks that no more is taken than `before`, once the threads of what is gone have ended. Less is
/// no leak: the pools give back what they keep to spare when memory runs out.
fn assert_nothing_left(before: &Taken) {
    let start = Instant::now();
    let mut now = taken();
    while now.more_than(before) {
        assert!(
            start.elapsed() < tests::gpu::patience(),
            "{now:?}, {before:?} before"
        );
        std::thread::sleep(Duration::from_millis(1));
        now = taken();
    }
}

fn taken() -> Taken {
    let d = device();
    d.wait_submitted(tests::gpu::patience()).unwrap();
    d.collect_garbage();
    let free = [(); 256].map(|()| d.alloc_image_slot().unwrap());
    for slot in free {
        d.free_image_slot_after_submitted(slot);
    }
    d.collect_garbage();
    let report = d.memory_report();
    Taken {
        memory: [
            MemoryKind::DeviceLocal,
            MemoryKind::Readback,
            MemoryKind::Staging,
        ]
        .map(|k| report.kind(k).bytes),
        image_slot: free.into_iter().max().unwrap_or(0) + 1,
        threads: std::fs::read_dir("/proc/self/task").unwrap().count(),
    }
}

/// A command list that finds no memory to begin leaves its pool to the next.
#[test]
fn lists_that_cannot_begin_leave_their_pools() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    // SAFETY: the type tests/memory_layer gives it.
    let pools: Symbol<'_, extern "C" fn() -> u32> = unsafe { layer.get("command_pools") }.unwrap();
    let queue = device().queue(QueueKind::Render).unwrap();
    drop(queue.command_list().unwrap());
    let before = pools();
    // Without memory to reset the pool, then without any to begin its commands.
    for takes in [0, 1].repeat(4) {
        let (list, short) = with_takes(layer, takes, false, true, || queue.command_list().err());
        assert!(short && list.is_some(), "a list began without memory");
    }
    assert_eq!(pools(), before);
}

/// Whichever allocation of a renderer and its first scene fails, they leave no memory or image slot
/// taken and no thread running, and a renderer that is dropped leaves none either.
#[test]
fn a_renderer_that_runs_out_of_memory_as_it_is_made_leaves_nothing() {
    let _serial = serial();
    if shortage().is_none() {
        return;
    }
    // What the device keeps from its first renderer on.
    let made = || -> orr::Result<Renderer> {
        let mut renderer = Renderer::new(device(), renderer_desc())?;
        renderer.create_scene(&SceneDesc::default(), &Default::default())?;
        Ok(renderer)
    };
    drop(made().unwrap());
    let before = taken();
    drop(with_shortages(Shortages::All, || {
        assert_nothing_left(&before);
        made()
    }));
    assert_nothing_left(&before);
}

/// Arenas whose first blocks find memory and a later one none give those back.
#[test]
fn arenas_that_run_out_of_memory_leave_nothing() {
    let _serial = serial();
    if shortage().is_none() {
        return;
    }
    let before = taken();
    drop(with_shortages(Shortages::All, || {
        assert_nothing_left(&before);
        device().create_device_arenas(3, 1 << 16, "arenas")
    }));
    assert_nothing_left(&before);
}

/// Whichever allocation of a view's first render fails, the next frame renders the view, with a copy
/// where the frame that failed moved it, and in the end as if none had failed, in no more memory.
#[test]
fn a_render_that_runs_out_of_memory_leaves_its_work_to_the_next_frame() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    let copies = ["ball", "leaf", "door"].map(|model| Item {
        model,
        linear: Mat3::IDENTITY,
        at: Vec3::ZERO,
    });
    // Without shortages it moves the copy as frame `like` of the other run did, the first there to
    // fail and the last to move it.
    let render = |like: Option<u32>| {
        let mut w = World::new(&KernelSet::NONE);
        let mut placed = place(&mut w, &copies);
        // Lists that found no memory to grow drop work until they try again, once the streaming
        // budgets have had the frames to make room.
        w.short = true;
        let eye = DVec3::new(0.3, 1.0, 4.0);
        let mut lost = None;
        for takes in 0.. {
            w.scenes.destroy_view_history(placed.history);
            placed.history = w.scenes.create_view_history().unwrap();
            let mut shot = Shot::at(eye, DVec3::ZERO, 1);
            if lost.is_none() {
                let height = like.unwrap_or(takes) as f32 * 0.05;
                shot.moved = vec![(0, Affine3::from_translation(Vec3::Y * height))];
            }
            let mut f = begin_shot(&mut w, &placed, &shot, |_| {});
            f.update_scenes(&mut |_| {}).unwrap();
            let found = like.map_or(takes, |_| u32::MAX);
            let (out, short) = with_takes(layer, found, false, true, || {
                f.raster_view(&shot_view(&placed, &shot, placed.history))?;
                f.end(&[])
            });
            if let Err(e) = out {
                assert!(short, "takes {takes}: {e}");
                lost.get_or_insert(takes);
            } else if !short {
                break;
            }
            shoot(&mut w, &placed, &Shot::at(eye, DVec3::ZERO, 1));
        }
        let shot = Shot::at(eye, DVec3::ZERO, 1);
        for _ in 0..48 {
            shoot(&mut w, &placed, &shot);
        }
        let g = shoot(&mut w, &placed, &shot);
        ((g.ids, g.clusters, g.depth, g.a, g.b), taken(), lost)
    };
    let (rendered, after, lost) = render(None);
    assert!(lost.is_some(), "no frame failed");
    let (expected, before, _) = render(lost);
    assert!(rendered == expected, "the renders differ");
    assert!(!after.more_than(&before), "{after:?}, {before:?} without");
    assert_clean();
}

/// A table that grows past the memory budget is refused by name, and the frame says so. Once the
/// budget has room again, frames go on.
#[test]
fn a_scene_table_past_the_memory_budget_is_refused_by_name() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    // SAFETY: the type tests/memory_layer gives it.
    let budget: Symbol<'_, extern "C" fn(u64)> = unsafe { layer.get("memory_budget") }.unwrap();
    let copy = Item {
        model: "ball",
        linear: Mat3::IDENTITY,
        at: Vec3::ZERO,
    };
    let mut w = World::new(&KernelSet::NONE);
    let model = w.model(copy.model);
    let scene = place(&mut w, &[copy]).scene;
    let desc = FrameDesc {
        time: time(0),
        scenes: &[scene],
        low_latency: None,
    };
    // More than the memory blocks there are could have free.
    let blocks: u64 = (device().memory_report().heaps.iter())
        .map(|h| h.block_bytes)
        .sum();
    let count = u32::try_from(blocks / size_of::<Affine3>() as u64).unwrap();
    budget(1);
    let f = w.scenes.begin_frame(&desc).unwrap();
    let grown = f
        .scene(scene)
        .unwrap()
        .create_transform_group(&TransformGroupDesc {
            count,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        });
    budget(u64::MAX);
    let why = grown.expect_err("a table past the budget").to_string();
    let named = "memory budget: out of device memory for \"transforms\", ";
    assert!(why.starts_with(named), "{why}");
    f.end(&[]).unwrap();
    let f = w.scenes.begin_frame(&desc).unwrap();
    let mut s = f.scene(scene).unwrap();
    place_copies(&mut s, &[copy], &[model], DVec3::ZERO, 100.0, None, None);
    drop(s);
    wait(f.end(&[]).unwrap());
    assert_clean();
}

/// Whichever allocation of a mount and of its meshes' loads fails, of the many alike at the end one
/// in a few, the mount becomes ready or
/// fails, and leaves nothing taken once it is unmounted.
#[test]
fn a_mount_that_runs_out_of_memory_ends_and_leaves_nothing() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    let mut scenes = Scenes::new(device(), &renderer_desc()).unwrap();
    let _workers = Workers::start(&scenes, 2);
    let mut mount = |takes| {
        let (failed, short) = with_takes(layer, takes, true, true, || {
            let mount = scenes.mount(PackSource::Memory(Arc::clone(pack())));
            let start = Instant::now();
            // A frame without the memory to submit it leaves its work to the next.
            let frame = |scenes: &mut Scenes| {
                if let Err(e) = try_empty_frame(scenes) {
                    let why = e.to_string();
                    assert!(why.contains("out of device memory"), "{why}");
                }
            };
            while mount_pending(&scenes, mount) {
                frame(&mut scenes);
                std::thread::sleep(Duration::from_millis(1));
                assert!(
                    start.elapsed() < Duration::from_secs(20),
                    "takes {takes}: pending"
                );
            }
            if matches!(scenes.mount_state(mount), LoadState::Ready) {
                load_meshes(&mut scenes, mount, frame);
            }
            let failed = matches!(scenes.mount_state(mount), LoadState::Failed(_));
            scenes.unmount(mount);
            failed
        });
        // The frames that were on their way may still fail.
        for _ in 0..8 {
            if let Err(e) = try_empty_frame(&mut scenes) {
                assert!(short, "takes {takes}: {e}");
            }
        }
        (failed, short)
    };
    // What the pools keep from their first mount on.
    for _ in 0..3 {
        assert!(!mount(u32::MAX).0, "a mount with memory failed");
    }
    let before = taken();
    let mut takes = 0;
    loop {
        let (failed, short) = mount(takes);
        assert_nothing_left(&before);
        if !short {
            assert!(!failed, "takes {takes}: a mount with memory failed");
            break;
        }
        takes += 1 + takes / 64;
    }
    assert_clean();
}
