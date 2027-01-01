//! Heap slots, commands on memory by address, and allocations by priority.

use std::time::Duration;

use orr_gpu::{
    Device, DeviceDesc, Filter, Format, GpuPtr, Hazards, MemoryKind, QueueKind, SamplerDesc,
    SamplerIndex, Stages, TextureDesc, TextureMemory, TextureRegion, TextureUsage, ViewDesc,
};
use tests::gpu::shaders::{heap_views, pattern};
use tests::gpu::{assert_clean, assert_clean_on, device, pipeline, readback, render, run, upload};

#[test]
fn sampled_and_storage_views_in_adjacent_slots() {
    let d = device();
    let (w, h) = (1024u32, 1024u32);
    let desc = TextureDesc::d2(
        Format::Rgba32Float,
        w,
        h,
        TextureUsage::SAMPLED | TextureUsage::STORAGE,
    );
    let tex = d
        .create_texture(&desc, TextureMemory::Dedicated, "heap views")
        .unwrap();
    let storage_slot = d.alloc_image_slots(2).unwrap();
    let sampled_slot = storage_slot + 1;
    let target = d.write_storage(storage_slot, &tex, &ViewDesc::default());
    let source = d.write_sampled(sampled_slot, &tex, &ViewDesc::default());
    let nearest = SamplerIndex(3);
    d.write_sampler(
        nearest,
        &SamplerDesc {
            mag: Filter::Nearest,
            min: Filter::Nearest,
            mip: Filter::Nearest,
            ..SamplerDesc::default()
        },
    );

    let out = readback::<[f32; 4]>(u64::from(w * h), "heap views out");
    let texels = readback::<[f32; 4]>(u64::from(w * h), "heap views texels");
    let root = upload(
        &[heap_views::Root {
            out: out.gpu(),
            source,
            nearest,
            target,
            width: w,
            height: h,
            pad: 0,
        }],
        "heap views root",
    );
    let store = pipeline(&heap_views::MODULE, "store_main");
    let sample = pipeline(&heap_views::MODULE, "sample_main");
    let groups = [w.div_ceil(8), h.div_ceil(4), 1];
    let mut list = render().command_list().unwrap();
    list.discard(&tex);
    list.dispatch(&store, root.gpu(), groups);
    list.barrier(
        Stages::COMPUTE,
        Stages::COMPUTE | Stages::TRANSFER,
        Hazards::empty(),
    );
    list.dispatch(&sample, root.gpu(), groups);
    list.copy_from_texture(
        texels.gpu().cast(),
        &tex,
        &TextureRegion::whole_mip(&desc, 0),
    );
    list.barrier(
        Stages::COMPUTE | Stages::TRANSFER,
        Stages::HOST,
        Hazards::empty(),
    );
    let point = run(list);

    let expected = |x: u32, y: u32| {
        [
            (x as f32 + 0.5) / w as f32,
            (y as f32 + 0.5) / h as f32,
            (x ^ y) as f32,
            1.0,
        ]
    };
    let sampled = out.as_slice().unwrap();
    let copied = texels.as_slice().unwrap();
    let mut wrong = 0;
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            wrong += usize::from(sampled[i] != expected(x, y) || copied[i] != expected(x, y));
        }
    }
    assert_eq!(wrong, 0, "texels differing from the pattern");
    d.free_image_slot(storage_slot, point);
    d.free_image_slot(sampled_slot, point);
    assert_clean();
}

/// Buffer copies, a texture upload with padded rows and its readback, an indirect dispatch
/// and a compacted-size query on `d`, each checked against the CPU. Returns the compacted
/// size of a small BLAS.
fn address_command_workload(d: &Device) -> u64 {
    use orr_gpu::{
        ClassicBuild, ClassicDesc, ClassicGeometry, ClassicKind, DispatchArgs, MemoryKind,
        QueueKind, RtasFlags, ShaderStage, SpecData,
    };
    let queue = d.queue(QueueKind::Render).unwrap();
    let upload = |words: &[u32]| {
        let mut a = d
            .gpu_malloc::<u32>(MemoryKind::Upload, words.len() as u64, "workload upload")
            .unwrap();
        a.as_mut_slice().unwrap().copy_from_slice(words);
        a
    };
    let words: Vec<u32> = (0..4096u32).map(|i| i.wrapping_mul(0x9e37_79b9)).collect();
    let src = upload(&words);
    let middle = d
        .gpu_malloc::<u32>(MemoryKind::DeviceLocal, 4096, "workload middle")
        .unwrap();
    let copied = d
        .gpu_malloc::<u32>(MemoryKind::Readback, 4096, "workload copied")
        .unwrap();

    // 40x24 texels taken from rows 48 texels apart.
    let desc = TextureDesc::d2(Format::Rgba8Unorm, 40, 24, TextureUsage::SAMPLED);
    let region = TextureRegion::whole_mip(&desc, 0);
    let t = d
        .create_texture(&desc, TextureMemory::Dedicated, "workload texture")
        .unwrap();
    let texels = d
        .gpu_malloc::<u32>(MemoryKind::Readback, 40 * 24, "workload texels")
        .unwrap();

    let stage = ShaderStage::new(d, &pattern::MODULE, "main", SpecData::default()).unwrap();
    let p = d
        .create_compute_pipeline(&stage, "workload pattern")
        .unwrap();
    let n = 1000u32;
    let pattern_out = d
        .gpu_malloc::<u32>(MemoryKind::Readback, u64::from(n), "workload pattern")
        .unwrap();
    let mut root = d
        .gpu_malloc::<pattern::Root>(MemoryKind::Upload, 1, "workload root")
        .unwrap();
    root.as_mut_slice().unwrap()[0] = pattern::Root {
        out: pattern_out.gpu(),
        count: n,
        seed: 0x5eed,
    };
    let mut args = d
        .gpu_malloc::<DispatchArgs>(MemoryKind::Upload, 1, "workload args")
        .unwrap();
    args.as_mut_slice().unwrap()[0] = DispatchArgs {
        x: n.div_ceil(64),
        y: 1,
        z: 1,
    };

    let mut positions = d
        .gpu_malloc::<[f32; 3]>(MemoryKind::Upload, 3, "workload triangle")
        .unwrap();
    positions.as_mut_slice().unwrap().copy_from_slice(&[
        [0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ]);
    let blas_desc = ClassicDesc {
        kind: ClassicKind::Blas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Triangles {
            positions: positions.gpu(),
            vertex_count: 3,
            indices: GpuPtr::NULL,
            triangle_count: 1,
            opaque: true,
        },
    };
    let sizes = d.classic_sizes(&blas_desc);
    let blas_block = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, sizes.result_max, "workload blas")
        .unwrap();
    let scratch = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, sizes.scratch, "workload scratch")
        .unwrap();
    let blas = d
        .create_classic_as(ClassicKind::Blas, sizes.result_max, &blas_block, 0)
        .unwrap();
    let compacted = d
        .gpu_malloc::<u64>(MemoryKind::Readback, 1, "workload compacted")
        .unwrap();

    let mut list = queue.command_list().unwrap();
    list.copy(middle.gpu().cast(), src.gpu().cast(), 4 * 4096);
    list.discard(&t);
    list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
    list.copy(copied.gpu().cast(), middle.gpu().cast(), 4 * 4096);
    list.copy_rows_to_texture(&t, &region, src.gpu().cast(), 48);
    list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
    list.copy_from_texture(texels.gpu().cast(), &t, &region);
    list.dispatch_indirect(&p, root.gpu(), args.gpu());
    list.build_classic(&ClassicBuild {
        desc: &blas_desc,
        dst: &blas,
        scratch: scratch.gpu().address(),
    });
    list.classic_compacted_size(&blas, compacted.gpu());
    list.barrier(
        Stages::TRANSFER | Stages::COMPUTE,
        Stages::HOST,
        Hazards::empty(),
    );
    let point = queue.submit(vec![list], &[]).unwrap();
    queue.wait(point, Duration::from_secs(10)).unwrap();

    assert_eq!(copied.as_slice().unwrap(), &words[..], "buffer copies");
    let rows: Vec<u32> = (0..24)
        .flat_map(|y| words[y * 48..y * 48 + 40].iter().copied())
        .collect();
    assert_eq!(texels.as_slice().unwrap(), &rows[..], "texture rows");
    let want: Vec<u32> = (0..n)
        .map(|i| i.wrapping_mul(2_654_435_761) ^ 0x5eed)
        .collect();
    assert_eq!(
        pattern_out.as_slice().unwrap(),
        &want[..],
        "indirect dispatch"
    );
    let size = compacted.as_slice().unwrap()[0];
    assert!(
        size > 0 && size <= sizes.result_max,
        "compacted to {size} B"
    );
    size
}

/// The commands that take device addresses directly give the same results as their
/// buffer-handle forms on a device without `VK_KHR_device_address_commands`.
#[test]
fn address_commands_match_buffer_commands() {
    let d = device();
    if !tests::gpu::require(
        d.caps().device_address_commands,
        "no device address commands",
    ) || !tests::gpu::require(
        !d.caps().omm,
        "micromap builds need device address commands, so no device without them can be made",
    ) {
        return;
    }
    let with = address_command_workload(d);
    let without = Device::new(&DeviceDesc {
        name: "tests buffer commands",
        skip_extensions: &[lye::khr::device_address_commands::NAME],
        ..DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    assert!(!without.caps().device_address_commands);
    assert_eq!(address_command_workload(&without), with, "compacted sizes");
    assert_clean_on(&without);
    assert_clean();
}

/// A copy from an address outside every allocation is refused as it is recorded: the GPU would
/// fault on it, and lose the device.
#[test]
#[should_panic(expected = "not inside one gpu_malloc allocation")]
fn a_copy_from_address_0_is_refused() {
    let d = device();
    let out = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, 16, "copied into")
        .unwrap();
    let mut list = d.queue(QueueKind::Render).unwrap().command_list().unwrap();
    list.copy(out.gpu(), GpuPtr::NULL, 16);
}

#[test]
fn priorities_allocate_and_the_report_carries_the_pressure() {
    use orr_gpu::{MemoryKind, MemoryPriority};
    let d = device();
    for priority in [
        MemoryPriority::Low,
        MemoryPriority::Normal,
        MemoryPriority::High,
    ] {
        for kind in [MemoryKind::Upload, MemoryKind::DeviceLocal] {
            let a = d
                .gpu_malloc_with_priority::<u32>(kind, priority, 1 << 16, "priority")
                .unwrap();
            assert!(
                a.gpu().address().0.is_multiple_of(256),
                "{kind:?} {priority:?}"
            );
        }
    }
    d.collect_garbage();
    let p = d.memory_report().pressure();
    assert!(p > 0.0 && p.is_finite(), "pressure {p}");
    assert_clean();
}
