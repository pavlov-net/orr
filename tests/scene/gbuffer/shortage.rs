//! Memory that runs out where a test asks, in every allocation a call makes.

use std::sync::{LazyLock, Mutex};

use libloading::{Library, Symbol};
use orr::Renderer;
use orr_gpu::{Format, ImageSlots, Texture, TextureDesc, TextureMemory, TextureUsage};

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
    // An allocation that fails would find memory in what earlier work has left.
    device().wait_submitted(tests::gpu::patience()).unwrap();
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
    image_slots: u32,
    threads: usize,
}

impl Taken {
    fn more_than(&self, before: &Self) -> bool {
        // One block of staging stays to spare, whether or not it did before.
        let spare = [0, 0, renderer_desc().budgets.stream_block];
        (0..3).any(|i| self.memory[i] > before.memory[i].max(spare[i]))
            || self.image_slots > before.image_slots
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
    static TEXTURE: OnceLock<Texture> = OnceLock::new();
    static HIGHEST_SLOT: Mutex<u32> = Mutex::new(0);
    let d = device();
    let texture = TEXTURE.get_or_init(|| {
        let desc = TextureDesc::d2(Format::R8Unorm, 1, 1, TextureUsage::SAMPLED);
        (d.create_texture(&desc, TextureMemory::Dedicated, "slot probe")).unwrap()
    });
    d.wait_submitted(tests::gpu::patience()).unwrap();
    // Free slots that something has held come before those nothing has. The first time takes more
    // than the tests ever hold, so that from then on only this takes one nothing has held.
    let mut slots = ImageSlots::new(d);
    let mut highest = HIGHEST_SLOT.lock().unwrap();
    let (least, before) = (if *highest == 0 { 1024 } else { 1 }, *highest);
    let mut free = 0;
    while free < least || *highest == before {
        let view = slots.sampled(texture, &orr_gpu::ViewDesc::default());
        *highest = (*highest).max(view.unwrap().0);
        free += 1;
    }
    drop(slots);
    d.wait_submitted(tests::gpu::patience()).unwrap();
    let report = d.memory_report();
    Taken {
        memory: [
            MemoryKind::DeviceLocal,
            MemoryKind::Readback,
            MemoryKind::Staging,
        ]
        .map(|k| report.kind(k).bytes),
        image_slots: *highest + 1 - free,
        threads: threads(),
    }
}

/// The process's threads but the device's own, which each queue starts when it first needs one and
/// keeps.
fn threads() -> usize {
    let tasks = std::fs::read_dir("/proc/self/task").unwrap();
    let names = tasks.filter_map(|t| std::fs::read_to_string(t.unwrap().path().join("comm")).ok());
    // A name is cut off after 15 bytes.
    let of_queue = |name: &str| name.starts_with("orr ") && name.contains(" que");
    names.filter(|name| !of_queue(name)).count()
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

/// A block that a workspace makes smaller than usual where memory is short goes with the work that
/// asked for it.
#[test]
fn a_small_block_of_work_memory_does_not_outlast_the_shortage() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    // The device tries again once it has freed the blocks that earlier tests gave back, so those have
    // to be gone: it keeps them for less than this.
    std::thread::sleep(Duration::from_millis(500));
    let before = taken();
    let (made, short) = with_takes(layer, 0, false, false, || {
        let mut work = device().workspace();
        let bytes = (64 << 20) + 8;
        work.allocate::<u8>(MemoryKind::Readback, bytes).map(drop)
    });
    made.unwrap();
    assert!(short, "no allocation failed");
    let after = taken();
    assert!(!after.more_than(&before), "{after:?}, {before:?} before");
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
        let mut w = World::loaded_by(1, &renderer_desc(), pack());
        w.load_meshes();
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
    // The device asks for the budgets again only once its answer has some age.
    let set_budget = |bytes: u64| {
        budget(bytes);
        let limited = |h: &orr_gpu::HeapReport| h.budget == 1;
        while (device().memory_report().heaps.iter()).any(limited) != (bytes == 1) {
            std::thread::sleep(Duration::from_millis(1));
        }
    };
    set_budget(1);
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
    set_budget(u64::MAX);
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
    let archive = Archive::from_memory(Arc::clone(pack())).unwrap();
    let mut mount = |takes| {
        let (failed, short) = with_takes(layer, takes, true, true, || {
            let mount = scenes.mount(PackSource::Memory(Arc::clone(pack())));
            // A frame without the memory to submit it leaves its work to the next.
            let frame = |scenes: &mut Scenes| {
                if let Err(e) = try_empty_frame(scenes) {
                    let why = e.to_string();
                    assert!(why.contains("out of device memory"), "{why}");
                }
            };
            if matches!(settle(&mut scenes, mount, frame), LoadState::Ready) {
                load_meshes(&mut scenes, mount, &archive, frame);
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

/// Whichever allocation of the frame that lands an edit fails, the edit becomes ready or fails. What
/// the frame had written for it goes to memory of its own, though the edit is the first to take ids
/// in its page of the cluster table, and it leaves nothing taken once it is destroyed.
#[test]
fn an_edit_that_runs_out_of_memory_as_it_lands_leaves_nothing() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    // Each write has a block of its own, whose allocation can fail.
    let mut w = World::with(&RendererDesc {
        budgets: Budgets {
            upload_block: 1,
            ..Budgets::default()
        },
        ..renderer_desc()
    });
    let desc = EditDesc {
        model: w.model("ball"),
        touched: None,
        bounds: None,
        shapes: &[],
        expanded: &[],
    };
    let patience = tests::gpu::load_patience();
    let land = |w: &mut World, takes| {
        let e = w.scenes.create_edit(&desc).unwrap();
        // The frame that has it load.
        empty_frame(&mut w.scenes);
        let start = Instant::now();
        let mut short = false;
        while matches!(w.scenes.edit_state(e), LoadState::Pending) {
            assert!(start.elapsed() < patience, "takes {takes}: pending");
            // Most likely long enough for it to have loaded, so that the next frame lands it.
            std::thread::sleep(Duration::from_millis(20));
            // Once one has failed, the frames after it have memory.
            let takes = if short { u32::MAX } else { takes };
            let (frame, ran_out) = with_takes(layer, takes, false, false, || {
                try_empty_frame(&mut w.scenes)
            });
            short |= ran_out;
            if let Err(e) = frame {
                let why = e.to_string();
                assert!(ran_out && why.contains("out of device memory"), "{why}");
            }
        }
        let failed = match w.scenes.edit_state(e) {
            LoadState::Failed(why) => {
                let why = why.to_string();
                assert!(short && why.contains("out of device memory"), "{why}");
                true
            }
            _ => false,
        };
        (e, failed, short)
    };
    let table = |w: &World| {
        let pools = w.scenes.memory().pools;
        let table = pools.iter().find(|p| p.name == "resident clusters");
        table.expect("the cluster table").used
    };
    let used = table(&w);
    let destroy = |w: &mut World, e| {
        w.scenes.destroy_edit(e);
        let start = Instant::now();
        while table(w) > used {
            assert!(start.elapsed() < patience, "its page stays");
            empty_frame(&mut w.scenes);
        }
    };
    // Edits that stay, until the ids of the next are in a page that only it takes ids in.
    loop {
        let (e, failed, _) = land(&mut w, u32::MAX);
        assert!(!failed);
        if table(&w) > used {
            destroy(&mut w, e);
            break;
        }
    }
    let before = taken();
    let mut failures = 0;
    for takes in 0.. {
        let (e, failed, short) = land(&mut w, takes);
        destroy(&mut w, e);
        failures += u32::from(failed);
        assert_nothing_left(&before);
        if !short {
            break;
        }
    }
    assert!(failures > 0, "no edit failed");
    assert_clean();
}

/// A copy placed and posed anew in a frame without memory to keep its transforms from before
/// traces where the raster draws it and counts as moved, in that frame and those after it, or in
/// the next where that one is dropped. It then rests.
#[test]
fn a_copy_moved_without_memory_for_its_motion_moves_what_traces() {
    let _serial = serial();
    let Some(layer) = shortage() else {
        return;
    };
    // The other tests' failed allocations leave messages of their own.
    let messages = device().validation_messages();
    let (eye, target) = (DVec3::new(0.2, 0.0, 1.2), DVec3::new(0.2, 0.0, 0.0));
    let shot = |frame| Shot::at(eye, target, frame);
    let root = |g: &Frame| -> SceneRoot { read_buffer(g.view.scene, 1)[0] };
    let parity = |g: &Frame, still: u8, what: &str| {
        let r = rays(&g.view, &trace::MODULE, "pixels", 0);
        assert_parity(g, &r, 0.999, what);
        let copy = read_buffer(root(g).slot_state, 1)[0];
        assert_eq!(copy.stable_frames, still, "{what}");
    };
    for dropped in [false, true] {
        let mut w = finest_world();
        let (placed, pose) = place_door(&mut w, 0.0);
        // The part's BLAS follows its cut, a frame or two after the copy first takes a pose.
        for frame in 1..6 {
            shoot(&mut w, &placed, &shot(frame));
        }
        let moved = Shot {
            moved: vec![(0, Affine3::from_translation(Vec3::Y * 0.02))],
            ..shot(6)
        };
        let mut f = begin_shot(&mut w, &placed, &moved, |s| {
            s.transforms(pose, 1, 1).unwrap()[0] = Affine3::from_translation(Vec3::X * 0.4).into();
        });
        let (updated, short) = with_takes(layer, 0, false, false, || f.update_scenes(&mut |_| {}));
        updated.unwrap();
        assert!(short, "the pose took no memory");
        if dropped {
            drop(f);
        } else {
            let view = f
                .raster_view(&shot_view(&placed, &shot(6), placed.history))
                .unwrap();
            wait(f.end(&[]).unwrap());
            parity(&read_back(&view), 0, "the frame without memory");
        }
        let next = shoot(&mut w, &placed, &shot(7));
        parity(&next, (!dropped).into(), "the frame after");
        let g = shoot(&mut w, &placed, &shot(8));
        let group = read_buffer(root(&g).groups.offset(u64::from(pose.0)), 1)[0];
        assert_eq!(group.anew, 0, "the pose rests");
    }
    assert_eq!(device().validation_messages(), messages, "see the log");
}
