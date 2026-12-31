//! Kernels whose results the CPU knows: what a root holds and points at, atomics, constants folded
//! into a kernel, cooperative vectors and dispatches the device generates.

use bytemuck::Pod;
use orr_gpu::{
    Generated, GpuPtr, Hazards, MemoryKind, Sequence, ShaderModule, ShaderStage, SpecData, Stages,
};
use test_util::rng::Rng;
use tests::gpu::shaders::{
    atomic_add, atomic_max, bins, classify_bins, coopvec, fold, root_layout,
};
use tests::gpu::{assert_clean, device, pipeline, readback, render, run, upload};

#[test]
fn root_layout_reads_back_exact() {
    let rec = root_layout::Record {
        tag: 0xdead_beef,
        inner: root_layout::Inner {
            a: 17,
            b: [1.5, -2.25, 1e-3],
        },
        pad: 0,
        big: 0x0123_4567_89ab_cdef,
        tail: [-0.0, 3.0e9],
    };
    let rec = upload(&[rec], "root layout record");
    let out = readback::<u32>(30, "root layout out");
    let m = [
        [1.0, 2.0, 3.0, 4.0],
        [5.0, 6.0, 7.0, 8.0],
        [9.0, 10.0, 11.0, 12.0],
        [-1.0, -2.0, -3.0, -4.0],
    ];
    let v = [1.0, 0.5, -2.0, 4.0];
    let root = upload(
        &[root_layout::Root {
            m,
            v,
            rec: rec.gpu(),
            out: out.gpu(),
            seed: 99,
            pad0: 0,
            pad1: 0,
            pad2: 0,
        }],
        "root layout root",
    );
    let p = pipeline(&root_layout::MODULE, "main");
    let mut list = render().command_list().unwrap();
    list.dispatch(&p, root.gpu(), [1, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);

    let got = out.as_slice().unwrap();
    let floats = |range: std::ops::Range<usize>| {
        got[range]
            .iter()
            .map(|&w| f32::from_bits(w))
            .collect::<Vec<_>>()
    };
    assert_eq!(
        floats(0..16),
        m.iter().flatten().copied().collect::<Vec<_>>(),
        "matrix rows"
    );
    let mv: Vec<f32> = m
        .iter()
        .map(|r| r.iter().zip(&v).map(|(a, b)| a * b).sum())
        .collect();
    assert_eq!(floats(16..20), mv, "mul(m, v) uses rows");
    assert_eq!(&got[20..22], &[0xdead_beef, 17]);
    assert_eq!(floats(22..25), [1.5, -2.25, 1e-3]);
    assert_eq!(
        u64::from(got[25]) | u64::from(got[26]) << 32,
        0x0123_4567_89ab_cdef
    );
    assert_eq!(got[27], (-0.0f32).to_bits());
    assert_eq!(f32::from_bits(got[28]), 3.0e9);
    assert_eq!(got[29], 99);
    assert_clean();
}

/// The slots after `module`'s `main` runs one thread per value over `values`, with the root `root`
/// makes of the zeroed slots, the values and their counts.
fn atomic_slots<T: Pod, R: Pod>(
    module: &'static ShaderModule,
    values: &[T],
    slots: u64,
    root: impl FnOnce(GpuPtr<T>, GpuPtr<T>, u32, u32) -> R,
) -> Vec<T> {
    let count = values.len() as u32;
    let values = upload(values, "atomic values");
    let out = readback::<T>(slots, "atomic slots");
    let zero = upload(&vec![T::zeroed(); slots as usize], "atomic zero");
    let root = upload(
        &[root(out.gpu(), values.gpu(), count, slots as u32)],
        "atomic root",
    );
    let p = pipeline(module, "main");
    let mut list = render().command_list().unwrap();
    list.copy(out.gpu().cast(), zero.gpu().cast(), out.size());
    list.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    list.dispatch(&p, root.gpu(), [count.div_ceil(64), 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);
    out.as_slice().unwrap().to_vec()
}

#[test]
fn atomic_max_u64_matches_cpu() {
    let slots = 1000u64;
    let mut rng = Rng::new(1);
    let values: Vec<u64> = Vec::from_fn(1 << 20, |_| rng.next_u64());
    let mut expected = vec![0u64; slots as usize];
    for (i, &v) in values.iter().enumerate() {
        let s = &mut expected[i % slots as usize];
        *s = (*s).max(v);
    }
    let out = atomic_slots(
        &atomic_max::MODULE,
        &values,
        slots,
        |slots, values, count, slot_count| atomic_max::Root {
            slots,
            values,
            count,
            slot_count,
            pad0: 0,
            pad1: 0,
        },
    );
    assert_eq!(out, expected);
    assert_clean();
}

/// Many threads adding to few slots lose no add: whole numbers whose sums f32 holds exactly come
/// out as the CPU's sums.
#[test]
fn atomic_add_f32_matches_cpu() {
    let slots = 16u64;
    let mut rng = Rng::new(0x9e37_79b9);
    let mut rnd = || rng.f32();
    let values: Vec<f32> = Vec::from_fn(1 << 20, |_| (rnd() * 16.0).floor());
    let mut expected = vec![0.0f32; slots as usize];
    for (i, &v) in values.iter().enumerate() {
        expected[i % slots as usize] += v;
    }
    let out = atomic_slots(
        &atomic_add::MODULE,
        &values,
        slots,
        |slots, values, count, slot_count| atomic_add::Root {
            slots,
            values,
            count,
            slot_count,
            pad0: 0,
            pad1: 0,
        },
    );
    assert_eq!(out, expected);
    assert_clean();
}

/// A kernel whose feature mask the device folds into its module before the driver compiles it
/// writes the words the same kernel writes with the mask read from its root, where nothing
/// folds, for masks that leave each shape of its control flow live and dead.
#[test]
fn a_folded_mask_writes_what_a_root_mask_writes() {
    const COUNT: u32 = 256;
    let d = device();
    let reference = pipeline(&fold::MODULE, "reference");
    let out = readback::<u32>(u64::from(COUNT), "fold out");
    let write = |p: &orr_gpu::ComputePipeline, mask: u32| {
        let root = upload(
            &[fold::Root {
                out: out.gpu(),
                mask,
                count: COUNT,
            }],
            "fold root",
        );
        let mut list = render().command_list().unwrap();
        list.dispatch(p, root.gpu(), [COUNT.div_ceil(64), 1, 1]);
        list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
        run(list);
        out.as_slice().unwrap().to_vec()
    };
    // Each bit alone, none, all, and mixes that take every case of the kernel's switch.
    let masks = (0..9).map(|bit| 1 << bit).chain([
        0, 0x1ff, 0x003, 0x00b, 0x013, 0x033, 0x01f, 0x0c4, 0x155, 0x0aa, 0x1e7,
    ]);
    for mask in masks {
        let bytes = fold::Spec { mask }.bytes();
        let spec = SpecData {
            entries: fold::Spec::ENTRIES,
            bytes: &bytes,
        };
        let stage = ShaderStage::new(d, &fold::MODULE, "main", spec).unwrap();
        let folded = d.create_compute_pipeline(&stage, "fold").unwrap();
        let wanted = write(&reference, mask);
        // The root's mask is another, so only the folded one can give these words.
        assert_eq!(write(&folded, !mask), wanted, "mask {mask:#x}");
    }
    assert_clean();
}

/// 16x16 weights converted into the inference layout, on the GPU and on the host, multiply
/// FP16 vectors through `orr_shaders.coopvec` as a CPU matmul does, at every 64-byte placement of
/// the matrix and with a bias. FP16 weights always; E4M3 and E5M2 weights where the device
/// has 8-bit floats.
#[test]
fn cooperative_vector_matmul_matches_cpu() {
    use half::f16;
    use orr_gpu::ComponentType;
    let d = device();
    let supports = |w: ComponentType| {
        d.caps().cooperative_vector.iter().any(|c| {
            c.input == ComponentType::F16
                && c.input_interpretation == w
                && c.matrix_interpretation == w
                && c.bias_interpretation == ComponentType::F16
                && c.result == ComponentType::F16
        })
    };
    if !tests::gpu::require(supports(ComponentType::F16), "no FP16 cooperative vectors") {
        return;
    }
    const VECTORS: usize = 4096;
    let mut rng = Rng::new(7);
    let mut rnd = || rng.f32();
    let mut random = |scale: f32| f16::from_f32((rnd() * 2.0 - 1.0) * scale);
    let weights: Vec<f16> = Vec::from_fn(16 * 16, |_| random(1.0 / 8.0));
    let inputs: Vec<f16> = Vec::from_fn(16 * VECTORS, |_| random(1.0));
    let bias: Vec<f16> = Vec::from_fn(16, |_| random(0.5));
    coopvec_case(ComponentType::F16, "f16", &weights, &inputs, &bias);

    if !tests::gpu::require(d.caps().shader_float8, "no 8-bit floats") {
        return;
    }
    // Values with two mantissa bits, so FP16, E4M3 and E5M2 hold them exactly and the CPU
    // matmul needs no FP8 rounding.
    let mut rng = Rng::new(11);
    let mut rnd = || rng.f32();
    let mut exact = |min_exp: i32| {
        let r = (rnd() * 32.0) as u32;
        let sign = if r & 1 == 0 { 1.0 } else { -1.0 };
        let mantissa = 1.0 + ((r >> 1) & 3) as f32 / 4.0;
        f16::from_f32(sign * mantissa * 2f32.powi(-min_exp - ((r >> 3) & 3) as i32))
    };
    let weights: Vec<f16> = Vec::from_fn(16 * 16, |_| exact(3));
    let inputs: Vec<f16> = Vec::from_fn(16 * VECTORS, |_| exact(0));
    for (t, entry) in [(ComponentType::E4m3, "e4m3"), (ComponentType::E5m2, "e5m2")] {
        if tests::gpu::require(supports(t), "no cooperative vectors with this FP8 type") {
            coopvec_case(t, entry, &weights, &inputs, &bias);
        }
    }
}

/// Converts row-major FP16 `weights` into `component` in the inference layout and multiplies
/// `inputs` with them through the `entry` kernel, at each matrix placement and once with
/// `bias`, checking each result against a CPU matmul.
fn coopvec_case(
    component: orr_gpu::ComponentType,
    entry: &str,
    weights: &[half::f16],
    inputs: &[half::f16],
    bias: &[half::f16],
) {
    use orr_gpu::{ComponentType, MatrixConversion, MatrixFormat, MatrixLayout, MemoryKind};
    const N: usize = 16;
    let vectors = inputs.len() / N;
    let d = device();
    let conversion = MatrixConversion {
        rows: N as u32,
        columns: N as u32,
        src_format: MatrixFormat::new(ComponentType::F16, MatrixLayout::RowMajor),
        dst_format: MatrixFormat::new(component, MatrixLayout::InferencingOptimal),
    };
    let bytes = d
        .matrix_bytes(N as u32, N as u32, conversion.dst_format)
        .unwrap();

    // The GPU converts into device memory at offset 64; the host into upload memory at 128.
    let row_major = upload(weights, "row-major weights");
    let on_gpu = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, 64 + bytes, "gpu-converted weights")
        .unwrap();
    let mut on_host = d
        .gpu_malloc::<u8>(MemoryKind::Upload, 128 + bytes, "host-converted weights")
        .unwrap();
    let written = d
        .convert_matrix(
            &conversion,
            bytemuck::cast_slice(weights),
            &mut on_host.as_mut_slice().unwrap()[128..],
        )
        .unwrap();
    assert_eq!(written, bytes);
    // The bias starts 16 bytes into its allocation.
    let mut biased = vec![half::f16::ZERO; 8];
    biased.extend(bias);
    let bias_buf = upload(&biased, "coopvec bias");

    let as_f32: Vec<f32> = inputs.iter().map(|v| v.to_f32()).collect();
    let input = upload(&as_f32, "coopvec input");
    let gpu = on_gpu.gpu().address().0;
    let host = on_host.gpu().address().0;
    // (base, matrix address, matrix offset, bias offset): the matrix's start in the offset
    // operand, in the address, or split between them.
    let runs = [
        (gpu, gpu, 64, None),
        (gpu, gpu + 64, 0, None),
        (host, host, 128, None),
        (host, host + 64, 64, None),
        (host, host + 128, 0, None),
        (gpu, gpu + 64, 0, Some(16)),
    ];
    let outputs: Vec<_> = runs
        .iter()
        .map(|_| readback::<f32>((N * vectors) as u64, "coopvec output"))
        .collect();
    let roots: Vec<_> = runs
        .iter()
        .zip(&outputs)
        .map(|(&(_, weights, offset, bias), out)| {
            upload(
                &[coopvec::Root {
                    input: input.gpu(),
                    output: out.gpu(),
                    weights,
                    bias: bias.map_or_default(|_| bias_buf.gpu().address().0),
                    offset,
                    bias_offset: bias.unwrap_or(0),
                    count: vectors as u32,
                    pad: 0,
                }],
                "coopvec root",
            )
        })
        .collect();
    let p = pipeline(&coopvec::MODULE, entry);
    let mut list = render().command_list().unwrap();
    list.convert_matrix(
        &conversion,
        row_major.gpu().address(),
        on_gpu.gpu().offset(64).address(),
    );
    list.barrier(
        Stages::TRANSFER | Stages::HOST,
        Stages::COMPUTE,
        Hazards::empty(),
    );
    for root in &roots {
        list.dispatch(&p, root.gpu(), [(vectors as u32).div_ceil(32), 1, 1]);
    }
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);

    for (&(base, weights_at, offset, with_bias), out) in runs.iter().zip(&outputs) {
        let got = out.as_slice().unwrap();
        let (mut outside, mut worst) = (0, 0.0f32);
        for v in 0..vectors {
            for row in 0..N {
                let b = with_bias.map_or_default(|_| bias[row].to_f32());
                let want = b
                    + (0..N)
                        .map(|k| weights[row * N + k].to_f32() * as_f32[v * N + k])
                        .sum::<f32>();
                let err = (got[v * N + row] - want).abs();
                worst = worst.max(err);
                outside += usize::from(err > 2e-3 + 1e-2 * want.abs());
            }
        }
        let side = if base == gpu { "gpu" } else { "host" };
        let bias_note = if with_bias.is_some() {
            " with bias"
        } else {
            ""
        };
        let place = format!(
            "{entry}, {side}-converted, matrix at +{} offset {offset}{bias_note}",
            weights_at - base
        );
        log::info!("cooperative vectors {place}: max error {worst:.2e}");
        assert_eq!(outside, 0, "{place}: max error {worst}");
    }
    assert_clean();
}

/// 256 bins, half of them empty, each dispatched by its own pipeline: device-generated
/// sequences a kernel writes, preprocessed ahead and not, write the same words as
/// CPU-recorded indirect dispatches.
#[test]
fn generated_dispatches_match_recorded_dispatches() {
    let d = device();
    if !tests::gpu::require(d.caps().generated_commands, "no device-generated commands") {
        return;
    }
    const BINS: u32 = 256;
    let mut rng = Rng::new(0x6e9);
    let mut next = || rng.f32();
    // 37 is odd, so b * 37 % BINS visits every bin once: exactly half are empty.
    let items: Vec<u32> = (0..BINS)
        .map(|b| {
            let n = 1 + (next() * 300.0) as u32;
            if b * 37 % BINS < BINS / 2 { 0 } else { n }
        })
        .collect();
    let firsts: Vec<u32> = items
        .iter()
        .scan(0, |sum, &n| {
            let first = *sum;
            *sum += n;
            Some(first)
        })
        .collect();
    let total = u64::from(items.iter().sum::<u32>());
    let expected: Vec<u32> = (0..BINS)
        .flat_map(|b| (0..items[b as usize]).map(move |i| (b << 20) ^ (i * 0x9e37) ^ 0x5a17))
        .collect();

    let specs: Vec<_> = (0..BINS).map(|bin| bins::Spec { bin }.bytes()).collect();
    let stages: Vec<_> = specs
        .iter()
        .map(|bytes| {
            let spec = SpecData {
                entries: bins::Spec::ENTRIES,
                bytes,
            };
            ShaderStage::new(d, &bins::MODULE, "main", spec).unwrap()
        })
        .collect();
    let set = d.create_compute_set(&stages, "bins").unwrap();
    let recorded: Vec<_> = stages
        .iter()
        .map(|s| d.create_compute_pipeline(s, "bin").unwrap())
        .collect();
    let classify = pipeline(&classify_bins::MODULE, "main");

    let item_counts = upload(&items, "bin items");
    // Roots 64 bytes apart, the root alignment: one array per output.
    let roots = |out: GpuPtr<u32>, name| {
        let slots: Vec<[u32; 16]> = Vec::from_fn(BINS as usize, |b| {
            let root = bins::Root {
                out,
                first: firsts[b],
                count: items[b],
            };
            let mut slot = [0u32; 16];
            slot[..4].copy_from_slice(bytemuck::cast_slice(bytemuck::bytes_of(&root)));
            slot
        });
        upload(&slots, name)
    };
    let outputs: Vec<_> = Vec::from_fn(3, |i| readback::<u32>(total, &format!("bins out {i}")));
    let root_arrays: Vec<_> = outputs
        .iter()
        .map(|o| roots(o.gpu(), "bin roots"))
        .collect();
    let args = d
        .gpu_malloc::<u32>(MemoryKind::DeviceLocal, u64::from(BINS) * 3, "bin args")
        .unwrap();
    // Sequences and counts for the preprocessed and the directly executed runs.
    let sequences: Vec<_> = Vec::from_fn(2, |_| {
        d.gpu_malloc::<Sequence>(MemoryKind::DeviceLocal, u64::from(BINS), "bin sequences")
            .unwrap()
    });
    let counts: Vec<_> = Vec::from_fn(2, |_| upload(&[0u32], "bin sequence count"));
    let classify_roots: Vec<_> = Vec::from_fn(2, |i| {
        upload(
            &[classify_bins::Root {
                items: item_counts.gpu(),
                count: counts[i].gpu(),
                args: args.gpu(),
                sequences: sequences[i].gpu().address().0,
                roots: root_arrays[i].gpu().address().0,
                bins: BINS,
                pad0: 0,
            }],
            "classify bins root",
        )
    });
    let layout = set.preprocess_layout(BINS).unwrap();
    let mut arenas = d
        .create_device_arenas(1, 2 * layout.size() as u64 + 4096, "bin preprocess")
        .unwrap();
    let runs: Vec<_> = Vec::from_fn(2, |i| Generated {
        set: &set,
        sequences: sequences[i].gpu(),
        count: counts[i].gpu(),
        max: BINS,
        preprocess: arenas.allocate(layout).unwrap(),
    });

    let mut list = render().command_list().unwrap();
    let groups = [BINS.div_ceil(64), 1, 1];
    for r in &classify_roots {
        list.dispatch(&classify, r.gpu(), groups);
    }
    list.barrier(
        Stages::COMPUTE,
        Stages::PREPROCESS | Stages::COMPUTE,
        Hazards::DRAW_ARGUMENTS,
    );
    list.preprocess_generated(&runs[0]);
    list.barrier(Stages::PREPROCESS, Stages::COMPUTE, Hazards::DRAW_ARGUMENTS);
    list.execute_generated(&runs[0], true);
    list.execute_generated(&runs[1], false);
    for (b, p) in recorded.iter().enumerate() {
        let root = root_arrays[2].gpu().offset(b as u64).cast::<bins::Root>();
        let a = args.gpu().offset(3 * b as u64).cast();
        list.dispatch_indirect(p, root, a);
    }
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    let done = run(list);
    arenas.reset(done).unwrap();

    for c in &counts {
        assert_eq!(c.as_slice().unwrap()[0], BINS / 2, "sequences written");
    }
    for (i, o) in outputs.iter().enumerate() {
        assert!(
            o.as_slice().unwrap() == expected.as_slice(),
            "output {i} differs from the CPU model"
        );
    }
    assert_clean();
}
