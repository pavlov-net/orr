//! Deferred frees wait for their timeline point and for the command lists open when they are
//! made, and come without a further call. In its own process so the allocation counts and heap slots it reads are its own; its
//! tests take turns for the same reason.

use std::cell::RefCell;
use std::sync::mpsc;
use std::time::{Duration, Instant};

use orr_gpu::interop::defer_after_submitted;
use orr_gpu::{
    Device, DeviceDesc, Format, Hazards, ImageSlots, MemoryKind, QueueKind, Stages, TextureDesc,
    TextureMemory, TextureUsage, ViewDesc, Workspace,
};
use tests::gpu::{assert_clean, device, readback, render, serial, upload};

const WAIT: Duration = Duration::from_secs(10);

/// Longer than what is due waits to be freed.
const LOOKED_AT: Duration = Duration::from_millis(50);

/// Waits until `done`, which nothing this thread does brings about.
fn eventually(done: impl Fn() -> bool, what: &str) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < WAIT, "{what}");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn device_local_allocations() -> u64 {
    device()
        .memory_report()
        .kind(MemoryKind::DeviceLocal)
        .allocations
}

#[test]
fn deferred_free_waits_for_its_point() {
    let _turn = serial();
    let d = device();
    let queue = d.queue(QueueKind::Render).unwrap();
    let victim = d
        .gpu_malloc::<u32>(MemoryKind::DeviceLocal, 1024, "victim")
        .unwrap();
    let desc = TextureDesc::d2(Format::R8Unorm, 1, 1, TextureUsage::SAMPLED);
    let texture = d.create_texture(&desc, TextureMemory::Dedicated, "viewed");
    let texture = texture.unwrap();
    let view = || {
        let mut slots = ImageSlots::new(d);
        let index = slots.sampled(&texture, &ViewDesc::default()).unwrap().0;
        (slots, index)
    };
    d.wait_submitted(WAIT).unwrap();
    let (slots, slot) = view();
    let live = device_local_allocations();

    let gate = d.create_host_timeline("gate").unwrap();
    let list = queue.command_list().unwrap();
    let point = queue.submit(vec![list], &[gate.point(1)]).unwrap();
    d.gpu_free(victim, point);
    drop(slots);
    let (told, tells) = mpsc::channel();
    d.when_complete(point, move || told.send(()).unwrap());
    std::thread::sleep(LOOKED_AT);
    assert_eq!(device_local_allocations(), live, "freed before its point");
    let (_other, other) = view();
    assert_ne!(other, slot, "slot reused before its point");
    assert!(tells.try_recv().is_err(), "told before the point");

    gate.signal(1);
    tells.recv_timeout(WAIT).unwrap();
    assert!(d.is_complete(point), "told before the point");
    eventually(|| device_local_allocations() == live - 1, "not freed");
    // Each view keeps its slot, so the next one takes another.
    let taken = RefCell::new(Vec::new());
    let returned = || {
        let (slots, index) = view();
        taken.borrow_mut().push(slots);
        index == slot
    };
    eventually(returned, "slot not returned after its point");
    assert_clean();
}

/// A buffer dropped while an open list has recorded a copy from it outlives that list's
/// submit, though everything submitted before the drop has completed: the copy reads what
/// the buffer held, not memory handed out again since.
#[test]
fn a_drop_waits_for_the_lists_open_at_it() {
    let _turn = serial();
    let d = device();
    const N: u32 = 4096;
    let held: Vec<u32> = (0..N).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
    let src = upload(&held, "dropped source");
    let dst = readback::<u32>(u64::from(N), "copy out");
    let mut list = render().command_list().unwrap();
    list.copy(dst.gpu().cast(), src.gpu().cast(), 4 * u64::from(N));
    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
    d.wait_submitted(WAIT).unwrap();
    drop(src);
    d.wait_submitted(WAIT).unwrap();
    let reused = upload(&vec![u32::MAX; N as usize], "after the drop");
    let point = render().submit(vec![list], &[]).unwrap();
    render().wait(point, WAIT).unwrap();
    assert!(
        dst.as_slice().unwrap() == held,
        "the copy read memory freed while its list was open"
    );
    drop(reused);
    assert_clean();
}

/// A list dropped unsubmitted holds no frees made while it was open, and a list opened after a
/// drop does not delay it.
#[test]
fn a_list_dropped_unsubmitted_holds_no_frees() {
    let _turn = serial();
    let d = device();
    let victim = d
        .gpu_malloc::<u32>(MemoryKind::DeviceLocal, 1024, "victim")
        .unwrap();
    d.wait_submitted(WAIT).unwrap();
    let live = device_local_allocations();
    let open = render().command_list().unwrap();
    drop(victim);
    let later = render().command_list().unwrap();
    d.wait_submitted(WAIT).unwrap();
    assert_eq!(
        device_local_allocations(),
        live,
        "freed while a list open at the drop could still use it"
    );
    drop(open);
    eventually(
        || device_local_allocations() == live - 1,
        "a list dropped unsubmitted, or one opened after the drop, held the free",
    );
    drop(later);
    assert_clean();
}

/// A workspace gives its memory to later ones, but not while a list open at its drop could still use
/// it.
#[test]
fn a_workspace_waits_for_open_lists_before_its_memory_goes_to_another() {
    let _turn = serial();
    let d = device();
    // More than other work of this process has asked for.
    let start = |w: &mut Workspace| {
        let start = w.allocate::<u8>(MemoryKind::DeviceLocal, 48 << 20);
        start.unwrap().address()
    };
    let list = d.queue(QueueKind::Render).unwrap().command_list().unwrap();
    let mut first = d.workspace();
    let given = start(&mut first);
    drop(first);
    let mut second = d.workspace();
    assert_ne!(start(&mut second), given, "reused under an open list");
    drop(list);
    let mut third = d.workspace();
    assert_eq!(start(&mut third), given, "not reused");
}

/// What a workspace gives back goes back to the system once no later one has taken it for a while.
#[test]
fn a_workspaces_memory_goes_once_no_other_takes_it() {
    let _turn = serial();
    let d = device();
    let queue = d.queue(QueueKind::Render).unwrap();
    let live = || d.memory_report().kind(MemoryKind::Upload).bytes;
    let point = queue
        .submit(vec![queue.command_list().unwrap()], &[])
        .unwrap();
    d.wait_submitted(WAIT).unwrap();
    let before = live();
    for give_back in [Workspace::free_after, Workspace::free_soon] {
        let mut w = d.workspace();
        w.allocate::<u8>(MemoryKind::Upload, 24 << 20).unwrap();
        give_back(w, point);
        eventually(|| live() <= before, "kept");
    }
}

/// What a release holds can be the last handle to the device, which then goes on the thread that
/// runs the release.
#[test]
fn a_release_can_hold_the_last_handle_to_the_device() {
    let _turn = serial();
    let d = Device::new(&DeviceDesc {
        name: "orr-test-last-handle",
        ..DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    let (gone, goes) = mpsc::channel();
    let held = d.clone();
    let list = d.queue(QueueKind::Render).unwrap().command_list().unwrap();
    defer_after_submitted(&d, move || {
        // Runs as the device goes.
        defer_after_submitted(&held, move || gone.send(()).unwrap());
    });
    drop(list);
    drop(d);
    goes.recv_timeout(WAIT).unwrap();
}
