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
#[derive(Clone, Copy, PartialEq, Debug)]
struct Taken {
    /// Bytes of each kind of memory but the upload windows'.
    memory: [u64; 3],
    /// The image slot after the last of a few that are free: later, the more are taken.
    image_slot: u32,
    threads: usize,
    command_pools: u32,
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
    let command_pools = shortage().map_or(0, |layer| {
        // SAFETY: the type tests/memory_layer gives it.
        unsafe {
            layer
                .get::<extern "C" fn() -> u32>("command_pools")
                .unwrap()()
        }
    });
    Taken {
        memory: [
            MemoryKind::DeviceLocal,
            MemoryKind::Readback,
            MemoryKind::Staging,
        ]
        .map(|k| report.kind(k).bytes),
        image_slot: free.into_iter().max().unwrap_or(0) + 1,
        threads: std::fs::read_dir("/proc/self/task").unwrap().count(),
        command_pools,
    }
}

/// Whichever allocation of [`Renderer::new`] fails, it leaves no memory or image slot taken and no
/// thread running, and a renderer that is dropped leaves none either.
#[test]
fn a_renderer_that_runs_out_of_memory_as_it_is_made_leaves_nothing() {
    let _serial = serial();
    if shortage().is_none() {
        return;
    }
    // What the device keeps from its first renderer on.
    drop(Renderer::new(device(), renderer_desc()).unwrap());
    let before = taken();
    let made = with_shortages(Shortages::All, || {
        assert_eq!(taken(), before);
        Renderer::new(device(), renderer_desc())
    });
    drop(made);
    assert_eq!(taken(), before);
}

/// Whichever allocation of a mount and of its meshes' loads fails, the mount becomes ready or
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
        let (state, short) = with_takes(layer, takes, true, true, || {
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
        assert!(!state || short, "takes {takes}: a mount with memory failed");
        for _ in 0..8 {
            empty_frame(&mut scenes);
        }
        (taken(), short)
    };
    // What the pools keep from their first mount on.
    for _ in 0..2 {
        mount(u32::MAX);
    }
    let (before, _) = mount(u32::MAX);
    for takes in 0.. {
        let (after, short) = mount(takes);
        // The pools give back what they keep to spare when memory runs out.
        let more = (after.memory.iter().zip(&before.memory)).any(|(a, b)| a > b)
            || after.image_slot > before.image_slot
            || after.threads > before.threads
            || after.command_pools > before.command_pools;
        assert!(!more, "takes {takes}: {after:?}, {before:?} before");
        if !short {
            break;
        }
    }
}
