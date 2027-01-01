//! Command lists: waits, lists recorded on two threads, passes and their timings, and a barrier that
//! is missing.

use std::assert_matches;
use std::time::{Duration, Instant};

use orr_gpu::{
    ClearColor, ColorAttachment, ColorLoad, Device, DeviceDesc, Error, Format, GpuPtr, Hazards,
    QueueKind, Rendering, Stages, StoreOp, TextureDesc, TextureMemory, TextureUsage,
};
use tests::gpu::shaders::{counters, pattern};
use tests::gpu::{
    assert_clean, assert_clean_on, device, on_cpu, pipeline, readback, render, run, upload,
};

/// A wait that goes on while the queue completes work outlasts its stall time behind a
/// submission that completes within it, and ends once the queue has completed nothing for
/// that long. On a device of its own, as another test's slow work ahead of these submissions would
/// stall the queue too.
#[test]
fn a_wait_goes_on_while_the_queue_completes_work() {
    let d = Device::new(&DeviceDesc {
        name: "tests wait",
        ..DeviceDesc::from_env().expect("device settings")
    })
    .expect("device");
    let queue = d.queue(QueueKind::Render).unwrap();
    let gate = d.create_host_timeline("gate").unwrap();
    let after = |value| {
        let list = queue.command_list().unwrap();
        queue.submit(vec![list], &[gate.point(value)]).unwrap()
    };
    let (first, second) = (after(1), after(2));
    let stall = Duration::from_secs(1);
    // Both wait for the gate, so the queue completes nothing.
    assert_matches!(
        queue.wait_while_completing(second, stall),
        Err(Error::Timeout)
    );
    // The first completes inside one stall time and the second inside the next.
    let started = Instant::now();
    std::thread::scope(|threads| {
        threads.spawn(|| {
            std::thread::sleep(stall / 2);
            gate.signal(1);
            std::thread::sleep(stall * 4 / 5);
            gate.signal(2);
        });
        queue.wait_while_completing(second, stall).unwrap();
    });
    assert!(
        started.elapsed() > stall,
        "the second submission completed {:?} in, within one stall time",
        started.elapsed()
    );
    assert!(queue.completed() >= second.value().max(first.value()));
    assert_clean_on(&d);
}

#[test]
fn lists_recorded_on_two_threads() {
    let count = 1 << 16;
    let a = readback::<u32>(count, "thread a");
    let b = readback::<u32>(count, "thread b");
    let root_a = upload(
        &[pattern::Root {
            out: a.gpu(),
            count: count as u32,
            seed: 1,
        }],
        "root a",
    );
    let root_b = upload(
        &[pattern::Root {
            out: b.gpu(),
            count: count as u32,
            seed: 2,
        }],
        "root b",
    );
    let p = pipeline(&pattern::MODULE, "main");
    let groups = [(count as u32).div_ceil(64), 1, 1];
    let queue = render();
    let lists = std::thread::scope(|s| {
        let record = |root: GpuPtr<pattern::Root>, stats: bool| {
            let p = &p;
            move || {
                let mut list = queue.command_list().unwrap();
                list.begin_pass("pattern", stats);
                list.dispatch(p, root, groups);
                list.end_pass();
                list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
                list
            }
        };
        let ta = s.spawn(record(root_a.gpu(), true));
        let tb = s.spawn(record(root_b.gpu(), false));
        vec![ta.join().unwrap(), tb.join().unwrap()]
    });
    let submitted = Instant::now();
    let point = queue.submit(lists, &[]).unwrap();
    queue.wait(point, Duration::from_secs(10)).unwrap();
    let completed = Instant::now();
    for (out, seed) in [(&a, 1u32), (&b, 2)] {
        let got = out.as_slice().unwrap();
        assert!(
            got.iter()
                .enumerate()
                .all(|(i, &v)| v == (i as u32).wrapping_mul(2_654_435_761) ^ seed)
        );
    }

    let results = device().pass_results(point).expect("completed");
    assert_eq!(results.len(), 2);
    assert!(
        results
            .iter()
            .all(|r| r.name == "pattern" && r.gpu_ms > 0.0)
    );
    if device().caps().pass_statistics {
        let stats = results[0].stats.expect("statistics were asked for");
        assert_eq!(stats.compute, u64::from(groups[0]) * 64);
    }
    assert!(results[1].stats.is_none());
    if device().caps().calibrated_timestamps {
        // The clocks are read one after the other, so a pass can seem to lie a little outside. Ticks
        // that count from another zero than a backend assumes put it far outside.
        let slack = Duration::from_millis(1);
        for r in &results {
            let (begin, end) = r.cpu.expect("calibrated span");
            assert!(begin <= end);
            assert!(submitted <= begin + slack && end <= completed + slack);
        }
    }
    assert_clean();
}

/// A list records more passes than one query pool holds, and each pass reads its own time and
/// invocation count.
#[test]
fn many_passes_keep_their_own_results() {
    const PASSES: u32 = 1100;
    let out = readback::<u32>(256, "out");
    let root = upload(
        &[pattern::Root {
            out: out.gpu(),
            count: 256,
            seed: 3,
        }],
        "root",
    );
    let p = pipeline(&pattern::MODULE, "main");
    let groups = |i: u32| i % 4 + 1;
    let queue = render();
    let mut list = queue.command_list().unwrap();
    for i in 0..PASSES {
        list.begin_pass("pattern", true);
        list.dispatch(&p, root.gpu(), [groups(i), 1, 1]);
        list.end_pass();
    }
    let point = queue.submit(vec![list], &[]).unwrap();
    queue.wait(point, Duration::from_secs(10)).unwrap();
    let results = device().pass_results(point).expect("completed");
    assert_eq!(results.len(), PASSES as usize);
    for (i, r) in (0..PASSES).zip(&results) {
        assert!(r.gpu_ms > 0.0, "pass {i}: {} ms", r.gpu_ms);
        if device().caps().pass_statistics {
            let stats = r.stats.expect("statistics were asked for");
            assert_eq!(stats.compute, u64::from(groups(i)) * 64, "pass {i}");
        }
    }
    assert_clean();
}

/// An exactly timed pass reads its own work's time, not the long pass's ahead of it on the
/// queue: in the same list, in an earlier list of the same submit, and in an earlier submit.
#[test]
fn exact_passes_time_their_own_work() {
    let data = readback::<f32>(1, "data");
    let root = |iterations| counters::Root {
        data: data.gpu(),
        n: 0,
        iterations,
        pad0: 0,
        pad1: 0,
        pad2: 0,
        pad3: 0,
    };
    let long = if on_cpu() { 1 << 12 } else { 1 << 16 };
    let roots = [long, 16].map(|iterations| upload(&[root(iterations)], "root"));
    let alu = pipeline(&counters::MODULE, "alu");
    let queue = render();
    let pass = |list: &mut orr_gpu::CommandList<'_>, name, root: usize| {
        list.set_exact_timing(true);
        list.begin_pass(name, false);
        list.dispatch(&alu, roots[root].gpu(), [4096, 1, 1]);
        list.end_pass();
    };
    let check = |results: &[orr_gpu::PassResult], how: &str| {
        let ms = |name| results.iter().find(|r| r.name == name).unwrap().gpu_ms;
        let (long, short) = (ms("long"), ms("short"));
        assert!(results.iter().all(|r| r.exact), "{how}: {results:?}");
        assert!(
            short * 20.0 < long,
            "{how}: long {long} ms, short {short} ms"
        );
    };

    let mut list = queue.command_list().unwrap();
    pass(&mut list, "long", 0);
    pass(&mut list, "short", 1);
    let point = queue.submit(vec![list], &[]).unwrap();
    queue.wait(point, Duration::from_secs(10)).unwrap();
    check(&device().pass_results(point).unwrap(), "one list");

    let mut first = queue.command_list().unwrap();
    pass(&mut first, "long", 0);
    let mut second = queue.command_list().unwrap();
    pass(&mut second, "short", 1);
    let point = queue.submit(vec![first, second], &[]).unwrap();
    queue.wait(point, Duration::from_secs(10)).unwrap();
    check(&device().pass_results(point).unwrap(), "two lists");

    let mut first = queue.command_list().unwrap();
    pass(&mut first, "long", 0);
    let a = queue.submit(vec![first], &[]).unwrap();
    let mut second = queue.command_list().unwrap();
    pass(&mut second, "short", 1);
    let b = queue.submit(vec![second], &[]).unwrap();
    queue.wait(b, Duration::from_secs(10)).unwrap();
    let mut results = device().pass_results(a).unwrap();
    results.extend(device().pass_results(b).unwrap());
    check(&results, "two submits");
    assert_clean();
}

/// A device at full validation reports a texture discarded right after a render pass
/// wrote it, and nothing when the discard waits for that write. Synchronization validation is
/// off unless asked for, so this is the check that full validation turns it on. Skipped
/// without the validation layer, which running the tests doesn't need.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn full_validation_reports_a_missing_barrier() {
    use orr_gpu::Validation;
    if !tests::gpu::require(
        !on_cpu(),
        "the driver crashes on the shaders the layer instruments",
    ) {
        return;
    }
    let d = match Device::new(&DeviceDesc {
        name: "tests full validation",
        validation: Validation::Full,
        // The driver offers it only when the environment asks; this test is about the layer.
        skip_extensions: &[c"VK_NV_ray_tracing_validation"],
        ..DeviceDesc::from_env().expect("device settings")
    }) {
        Ok(d) => d,
        Err(Error::Unsupported { device, missing }) if device == "instance" => {
            tests::gpu::require(false, &missing);
            return;
        }
        Err(e) => panic!("{e}"),
    };
    let queue = d.queue(QueueKind::Render).unwrap();
    let desc = TextureDesc::d2(Format::Rgba8Unorm, 16, 16, TextureUsage::COLOR);
    // The layer reports a hazard within one list as it records, so the count starts before.
    let render_then_discard = |wait: bool| {
        let t = d
            .create_texture(&desc, TextureMemory::Dedicated, "full validation texture")
            .unwrap();
        let mut list = queue.command_list().unwrap();
        let before = d.validation_messages();
        list.discard(&t);
        list.begin_rendering(&Rendering {
            extent: [16, 16],
            colors: &[ColorAttachment {
                texture: &t,
                load: ColorLoad::Clear(ClearColor::Float([0.0; 4])),
                store: StoreOp::Store,
            }],
            depth: None,
        });
        list.end_rendering();
        if wait {
            list.discard_after_use(&t);
        } else {
            list.discard(&t);
        }
        let point = queue.submit(vec![list], &[]).unwrap();
        queue.wait(point, Duration::from_secs(10)).unwrap();
        d.validation_messages() - before
    };
    assert_eq!(
        render_then_discard(true),
        0,
        "ordered discard (see the log)"
    );
    assert!(render_then_discard(false) > 0, "no hazard reported");
}

/// The next submit discards what a list that was dropped would have, also from another thread. It
/// does so before an image is filled, never after.
#[test]
fn a_dropped_list_wipes_no_image_that_another_fills() {
    let d = device();
    let fill = || {
        let desc = TextureDesc::d2(Format::Rgba8Unorm, 8, 8, TextureUsage::COLOR);
        let target = d
            .create_texture(&desc, TextureMemory::Dedicated, "target")
            .unwrap();
        let list = || {
            let mut list = render().command_list().unwrap();
            list.discard_after_use(&target);
            list.begin_rendering(&Rendering {
                extent: [8, 8],
                colors: &[ColorAttachment {
                    texture: &target,
                    load: ColorLoad::Clear(ClearColor::Float([0.0; 4])),
                    store: StoreOp::Store,
                }],
                depth: None,
            });
            list.end_rendering();
            list
        };
        drop(list());
        run(list());
    };
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| (0..500).for_each(|_| fill()));
        }
    });
    assert_clean();
}
