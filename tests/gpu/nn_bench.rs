//! Times small networks. `ORR_NN_OUT` names the CSV it writes.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use half::f16;
use orr_gpu::{
    Allocation, ClassicDesc, ClassicGeometry, ClassicKind, CompileThreads, ComponentType,
    GpuPtr, Hazards, HitGroup, HitTable, MatrixConversion, MatrixFormat, MatrixLayout,
    MemoryKind, RayPipeline, RayPipelineDesc, RayPipelineFlags, RtasFlags, ShaderRecord,
    ShaderStage, SpecData, Stages,
};
use tests::gpu::clusters::{Builder, instance};
use tests::gpu::shaders::nn_bench::{self, Net, Root};
use tests::gpu::{device, noise, pipeline, render, upload};

const W: u32 = 1920;
const H: u32 = 1080;
const NETS: usize = 8;

struct Shape {
    name: &'static str,
    sizes: Vec<usize>,
}

fn shape(name: &'static str, i: usize, h: usize, l: usize, o: usize) -> Shape {
    let mut sizes = vec![i];
    sizes.extend(vec![h; l]);
    sizes.push(o);
    Shape { name, sizes }
}

impl Shape {
    fn macs(&self) -> usize {
        self.sizes.windows(2).map(|w| w[0] * w[1]).sum()
    }
}

/// One format's copy of the networks, back to back.
struct Copy {
    buffer: Allocation<u8>,
    stride: usize,
    w: [[u32; 4]; 2],
    b: [[u32; 4]; 2],
}

fn align(v: usize, a: usize) -> usize {
    v.div_ceil(a) * a
}

/// `nets[net][layer]` is a row-major matrix, then a bias.
type Nets = Vec<Vec<(Vec<f16>, Vec<f16>)>>;

fn nets(s: &Shape) -> Nets {
    let mut rnd = noise(5);
    (0..NETS)
        .map(|_| {
            s.sizes
                .windows(2)
                .map(|w| {
                    let r = (6.0 / w[0] as f32).sqrt();
                    let m = (0..w[0] * w[1])
                        .map(|_| f16::from_f32((rnd() * 2.0 - 1.0) * r))
                        .collect();
                    let b = (0..w[1])
                        .map(|_| f16::from_f32((rnd() * 2.0 - 1.0) * 0.1))
                        .collect();
                    (m, b)
                })
                .collect()
        })
        .collect()
}

/// Copies `nets` into `format`, or for `None` into the 4x4 blocks `soft_layer` reads.
fn copy(s: &Shape, nets: &Nets, format: Option<MatrixFormat>) -> Copy {
    let d = device();
    let (mut w_at, mut b_at) = ([[0u32; 4]; 2], [[0u32; 4]; 2]);
    let mut at = 0;
    for (l, w) in s.sizes.windows(2).enumerate() {
        w_at[l >> 2][l & 3] = at as u32;
        let bytes = match format {
            Some(f) => d.matrix_bytes(w[1] as u32, w[0] as u32, f).unwrap() as usize,
            None => w[0] * w[1] * 2,
        };
        at = align(at + bytes, 64);
        b_at[l >> 2][l & 3] = at as u32;
        at = align(at + w[1] * 2, 64);
    }
    let stride = align(at, 256);
    let mut host = d
        .gpu_malloc::<u8>(MemoryKind::Upload, (stride * nets.len()) as u64, "nets")
        .unwrap();
    let bytes = host.as_mut_slice().unwrap();
    bytes.fill(0);
    for (n, net) in nets.iter().enumerate() {
        for (l, (m, b)) in net.iter().enumerate() {
            let (k, rows) = (s.sizes[l], s.sizes[l + 1]);
            let w = n * stride + w_at[l >> 2][l & 3] as usize;
            let bias = n * stride + b_at[l >> 2][l & 3] as usize;
            bytes[bias..bias + rows * 2].copy_from_slice(bytemuck::cast_slice(b));
            if let Some(f) = format {
                let c = MatrixConversion {
                    rows: rows as u32,
                    columns: k as u32,
                    src_format: MatrixFormat::new(ComponentType::F16, MatrixLayout::RowMajor),
                    dst_format: f,
                };
                d.convert_matrix(&c, bytemuck::cast_slice(m), &mut bytes[w..])
                    .unwrap();
            } else {
                let mut out = Vec::with_capacity(m.len());
                for r in (0..rows).step_by(4) {
                    for c in 0..k {
                        out.extend((0..4).map(|i| m[(r + i) * k + c]));
                    }
                }
                bytes[w..w + out.len() * 2].copy_from_slice(bytemuck::cast_slice(&out));
            }
        }
    }
    let local = d
        .gpu_malloc::<u8>(MemoryKind::DeviceLocal, host.len(), "nets on the GPU")
        .unwrap();
    let mut list = render().command_list().unwrap();
    list.copy(local.gpu(), host.gpu(), host.len());
    list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
    tests::gpu::run(list);
    Copy {
        buffer: local,
        stride,
        w: w_at,
        b: b_at,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// The median time of `f`'s work over several exactly timed passes.
fn time(mut f: impl FnMut(&mut orr_gpu::CommandList<'_>)) -> f64 {
    let mut all = Vec::new();
    for round in 0..6 {
        let mut list = render().command_list().unwrap();
        list.set_exact_timing(true);
        for _ in 0..8 {
            list.begin_pass("nn", false);
            f(&mut list);
            list.end_pass();
            list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
        }
        let point = tests::gpu::run(list);
        if round > 0 {
            all.extend(device().pass_results(point).unwrap().iter().map(|p| p.gpu_ms));
        }
    }
    median(all)
}

fn ray_pipeline(entry: &str) -> (RayPipeline, Allocation<u8>, HitTable) {
    let d = device();
    let stages: Vec<_> = [entry, "hit", "miss"]
        .iter()
        .map(|e| ShaderStage::new(d, &nn_bench::MODULE, e, SpecData::default()).unwrap())
        .collect();
    let p = d
        .create_ray_pipeline(
            &RayPipelineDesc {
                stages: &stages,
                raygens: &[ShaderRecord::new(0).into()],
                misses: &[ShaderRecord::new(2)],
                hit_groups: &[HitGroup {
                    closest_hit: Some(1),
                    ..HitGroup::default()
                }],
                callables: &[],
                max_recursion: 1,
                flags: RayPipelineFlags::empty(),
                threads: CompileThreads::Spawned(1),
            },
            entry,
        )
        .unwrap();
    let stride = p.hit_stride();
    let mut records = d
        .gpu_malloc::<u8>(MemoryKind::Upload, stride, "hit records")
        .unwrap();
    p.write_hit_record(records.as_mut_slice().unwrap(), 0, &[]);
    let table = HitTable {
        address: records.gpu().address(),
        stride,
        count: 1,
    };
    (p, records, table)
}

fn has(module_entry: &str) -> bool {
    !device().caps().cooperative_vector.is_empty() || module_entry.contains("soft") || module_entry == "null"
}

#[test]
fn networks_cost() {
    let d = device();
    log::info!("{}", d.caps().device_name);
    let mut csv = String::from("what,stage,rays,reorder,live,nets,macs,ms\n");
    // A soup of small triangles in the unit cube.
    let mut rnd = noise(9);
    let mut corners: Vec<[f32; 3]> = Vec::new();
    for _ in 0..20_000 {
        let c = [rnd(), rnd(), rnd()];
        for _ in 0..3 {
            corners.push(c.map(|v| v + (rnd() - 0.5) * 0.06));
        }
    }
    let mut b = Builder::new();
    let positions = b.upload(&corners);
    let (blas, _) = b.build_classic(&ClassicDesc {
        kind: ClassicKind::Blas,
        flags: RtasFlags::FAST_TRACE,
        geometry: ClassicGeometry::Triangles {
            positions,
            vertex_count: corners.len() as u32,
            indices: GpuPtr::NULL,
            triangle_count: corners.len() as u32 / 3,
            opaque: true,
        },
    });
    b.list()
        .barrier(Stages::AS_BUILD, Stages::AS_BUILD, Hazards::ACCEL_STRUCT);
    let address = blas.address().0;
    let table = b.upload(&[address]);
    let tlas = b.build_tlas(table, &[instance([0.0; 3], 0, 0)]);
    b.keep_any(blas);
    b.list()
        .barrier(Stages::ALL, Stages::ALL, Hazards::ACCEL_STRUCT);
    b.flush();

    let shapes = [
        shape("16x2", 16, 16, 2, 4),
        shape("32x2", 36, 32, 2, 4),
        shape("64x2", 36, 64, 2, 4),
        shape("64x3", 36, 64, 3, 4),
        shape("64x4", 48, 64, 4, 4),
        shape("glass", 32, 64, 3, 12),
        shape("128x3", 36, 128, 3, 4),
    ];
    let out = d
        .gpu_malloc::<f32>(MemoryKind::DeviceLocal, u64::from(W * H), "out")
        .unwrap();
    let read = tests::gpu::readback::<f32>(u64::from(W * H), "read");
    let coop = !d.caps().cooperative_vector.is_empty();
    let f16_opt = MatrixFormat::new(ComponentType::F16, MatrixLayout::InferencingOptimal);
    let f8_opt = MatrixFormat::new(ComponentType::E4m3, MatrixLayout::InferencingOptimal);
    let mut images: BTreeMap<String, Vec<f32>> = BTreeMap::new();
    for (i, s) in shapes.iter().enumerate() {
        let n = nets(s);
        let soft = copy(s, &n, None);
        let cv = coop.then(|| copy(s, &n, Some(f16_opt)));
        let f8 = (coop && d.caps().shader_float8).then(|| copy(s, &n, Some(f8_opt)));
        let zero = [[0u32; 4]; 2];
        let net = upload(
            &[Net {
                cv_w: cv.as_ref().map_or(zero, |c| c.w),
                cv_b: cv.as_ref().map_or(zero, |c| c.b),
                f8_w: f8.as_ref().map_or(zero, |c| c.w),
                f8_b: f8.as_ref().map_or(zero, |c| c.b),
                soft_w: soft.w,
                soft_b: soft.b,
                train_w: zero,
                train_b: zero,
            }],
            "net",
        );
        let address = |c: Option<&Copy>| c.map_or(0, |c| c.buffer.gpu().address().0);
        let root = Root {
            out: out.gpu(),
            net: net.gpu(),
            cv: address(cv.as_ref()),
            soft: address(Some(&soft)),
            f8: address(f8.as_ref()),
            train: 0,
            grad: 0,
            master: GpuPtr::NULL,
            moments: GpuPtr::NULL,
            scene: tlas,
            width: W,
            height: H,
            live: 256,
            nets: 1,
            net_stride: cv.as_ref().map_or(0, |c| c.stride as u32),
            soft_stride: soft.stride as u32,
            f8_stride: f8.as_ref().map_or(0, |c| c.stride as u32),
            mode: 0,
            seed: 77,
            step: 0,
            scale: 0.0,
            count: 0,
        };
        let mut kinds: Vec<String> = Vec::new();
        if i == 0 {
            kinds.push("null".into());
        }
        if coop {
            kinds.push(format!("cv_{}", s.name));
            if f8.is_some() && s.sizes[1] >= 64 {
                kinds.push(format!("f8_{}", s.name));
            }
        }
        if i < 3 {
            kinds.push(format!("soft_{}", s.name));
        }
        for kind in kinds.iter().filter(|k| has(k)) {
            let mut row = |stage: &str, r: &Root, ms: f64| {
                let line = format!(
                    "{kind},{stage},{},{},{:.2},{},{},{ms:.4}",
                    r.mode & 1,
                    r.mode >> 1 & 1,
                    f64::from(r.live) / 256.0,
                    r.nets,
                    if kind == "null" { 0 } else { s.macs() }
                );
                log::info!("{line}");
                writeln!(csv, "{line}").unwrap();
            };
            let p = pipeline(&nn_bench::MODULE, &format!("c_{kind}"));
            for (live, nets) in [(256, 1), (64, 1), (16, 1), (256, 8)] {
                let r = Root { live, nets, ..root };
                let ms = time(|list| list.dispatch_inline(&p, &r, [W / 8, H / 4, 1]));
                row("compute", &r, ms);
                if live == 256 && nets == 1 {
                    let mut list = render().command_list().unwrap();
                    list.copy(read.gpu().cast(), out.gpu().cast(), u64::from(W * H) * 4);
                    list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
                    tests::gpu::run(list);
                    images.insert(kind.clone(), read.as_slice().unwrap().to_vec());
                }
            }
            let (p, _records, table) = ray_pipeline(&format!("r_{kind}"));
            for (mode, live, nets) in [
                (0, 256, 1),
                (0, 64, 1),
                (1, 0, 1),
                (1, 256, 1),
                (1, 64, 1),
                (1, 16, 1),
                (1, 256, 8),
                (3, 256, 1),
                (3, 64, 1),
            ] {
                let r = Root {
                    live,
                    nets,
                    mode,
                    ..root
                };
                let ms = time(|list| list.trace_rays(&p, 0, &table, &r, [W, H, 1]));
                row("raygen", &r, ms);
            }
        }
    }
    for name in ["16x2", "32x2", "64x2"] {
        if let (Some(a), Some(b)) = (
            images.get(&format!("cv_{name}")),
            images.get(&format!("soft_{name}")),
        ) {
            let (mut diff, mut size) = (0.0f64, 0.0f64);
            for (a, b) in a.iter().zip(b) {
                diff += f64::from((a - b).abs());
                size += f64::from(b.abs());
            }
            log::info!("cv against soft, {name}: {:.4}%", 100.0 * diff / size);
        }
    }
    for name in ["64x2", "64x3"] {
        if let (Some(a), Some(b)) = (
            images.get(&format!("cv_{name}")),
            images.get(&format!("f8_{name}")),
        ) {
            let (mut diff, mut size) = (0.0f64, 0.0f64);
            for (a, b) in a.iter().zip(b) {
                diff += f64::from((a - b).abs());
                size += f64::from(b.abs());
            }
            log::info!("f8 against cv, {name}: {:.4}%", 100.0 * diff / size);
        }
    }
    if let Ok(path) = std::env::var("ORR_NN_OUT") {
        std::fs::write(path, csv).unwrap();
    }
}

/// Four steps a frame of 16,384 samples each, then the copy queries read.
#[test]
fn training_cost() {
    let d = device();
    if d.caps().cooperative_vector.is_empty() {
        return;
    }
    const BATCH: u32 = 16_384;
    let train = MatrixFormat::new(ComponentType::F16, MatrixLayout::TrainingOptimal);
    let query = MatrixFormat::new(ComponentType::F16, MatrixLayout::InferencingOptimal);
    for (entry, s) in [
        ("train_64x2", shape("64x2", 36, 64, 2, 4)),
        ("train_64x3", shape("64x3", 36, 64, 3, 4)),
    ] {
        let one: Nets = nets(&s).into_iter().take(1).collect();
        let weights = copy(&s, &one, Some(train));
        let queries = copy(&s, &one, Some(query));
        let halves = weights.stride as u64 / 2;
        // The masters start as the training copy's halves.
        let host = tests::gpu::readback::<f16>(halves, "masters");
        let mut list = render().command_list().unwrap();
        list.copy(host.gpu().cast(), weights.buffer.gpu(), halves * 2);
        list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        tests::gpu::run(list);
        let floats: Vec<f32> = host.as_slice().unwrap().iter().map(|v| v.to_f32()).collect();
        let master = upload(&floats, "master");
        let moments = upload(&vec![0f32; floats.len() * 2], "moments");
        let grad = upload(&vec![f16::ZERO; floats.len()], "gradient");
        let on_gpu = |a: GpuPtr<u8>, bytes: u64| {
            let local = d
                .gpu_malloc::<u8>(MemoryKind::DeviceLocal, bytes, "training state")
                .unwrap();
            let mut list = render().command_list().unwrap();
            list.copy(local.gpu(), a, bytes);
            list.barrier(Stages::TRANSFER, Stages::ALL, Hazards::empty());
            tests::gpu::run(list);
            local
        };
        let master = on_gpu(master.gpu().cast(), halves * 4);
        let moments = on_gpu(moments.gpu().cast(), halves * 8);
        let grad = on_gpu(grad.gpu().cast(), halves * 2);
        let zero = [[0u32; 4]; 2];
        let net = upload(
            &[Net {
                cv_w: zero,
                cv_b: zero,
                f8_w: zero,
                f8_b: zero,
                soft_w: zero,
                soft_b: zero,
                train_w: weights.w,
                train_b: weights.b,
            }],
            "net",
        );
        let losses = tests::gpu::readback::<f32>(u64::from(BATCH), "losses");
        let back = pipeline(&nn_bench::MODULE, entry);
        let adam = pipeline(&nn_bench::MODULE, "adam");
        let root = Root {
            out: losses.gpu(),
            net: net.gpu(),
            cv: 0,
            soft: 0,
            f8: 0,
            train: weights.buffer.gpu().address().0,
            grad: grad.gpu().address().0,
            master: master.gpu().cast(),
            moments: moments.gpu().cast(),
            scene: device().empty_tlas(),
            width: 0,
            height: 0,
            live: 0,
            nets: 1,
            net_stride: 0,
            soft_stride: 0,
            f8_stride: 0,
            mode: 0,
            seed: 0,
            step: 0,
            scale: 256.0,
            count: BATCH,
        };
        let mut step = 0;
        let mut sums: BTreeMap<&str, Vec<f64>> = BTreeMap::new();
        for frame in 0..400u32 {
            let mut list = render().command_list().unwrap();
            // Whole frames on odd frames, each part apart on even ones.
            let whole = frame % 2 == 1;
            list.set_exact_timing(true);
            if whole {
                list.begin_pass("frame", false);
            }
            for _ in 0..4 {
                step += 1;
                let r = Root {
                    seed: step * 0x9e37,
                    step,
                    ..root
                };
                if !whole {
                    list.begin_pass("forward and backward", false);
                }
                list.dispatch_inline(&back, &r, [BATCH / 32, 1, 1]);
                if !whole {
                    list.end_pass();
                }
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
                let r = Root {
                    count: halves as u32,
                    ..r
                };
                if !whole {
                    list.begin_pass("adam", false);
                }
                list.dispatch_inline(&adam, &r, [(halves as u32).div_ceil(64), 1, 1]);
                if !whole {
                    list.end_pass();
                }
                list.barrier(
                    Stages::COMPUTE,
                    Stages::COMPUTE | Stages::TRANSFER,
                    Hazards::empty(),
                );
            }
            if !whole {
                list.begin_pass("convert", false);
            }
            for (l, w) in s.sizes.windows(2).enumerate() {
                let at = |c: &Copy| {
                    c.buffer
                        .gpu()
                        .offset(u64::from(c.w[l >> 2][l & 3]))
                        .address()
                };
                list.convert_matrix(
                    &MatrixConversion {
                        rows: w[1] as u32,
                        columns: w[0] as u32,
                        src_format: train,
                        dst_format: query,
                    },
                    at(&weights),
                    at(&queries),
                );
            }
            list.end_pass();
            list.barrier(
                Stages::COMPUTE | Stages::TRANSFER,
                Stages::HOST | Stages::COMPUTE,
                Hazards::empty(),
            );
            let point = tests::gpu::run(list);
            for p in device().pass_results(point).unwrap() {
                sums.entry(p.name).or_default().push(p.gpu_ms);
            }
            if [0, 1, 9, 49, 199, 399].contains(&frame) {
                let l = losses.as_slice().unwrap();
                log::info!(
                    "{entry} frame {frame}: loss {:.5}",
                    l.iter().sum::<f32>() / l.len() as f32
                );
            }
        }
        for (name, v) in sums {
            log::info!("{entry} {name}: {:.4} ms", median(v));
        }
    }
}
