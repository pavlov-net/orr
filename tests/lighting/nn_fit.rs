//! Fits small networks to orr's own shader functions, then times each network against the function
//! and measures how far off it is. `ORR_NN_OUT` names the CSV it writes, `ORR_NN_STEPS` the steps a
//! fit takes and `ORR_NN_ONLY` a part of the names to run.

use std::fmt::Write as _;
use std::time::Instant;

use bytemuck::Zeroable as _;
use half::f16;
use orr_gpu::{
    Allocation, ComponentType, ComputePipeline, GpuPtr, Hazards, MatrixConversion, MatrixFormat,
    MatrixLayout, MemoryKind, Stages,
};
use orr_lighting::{BsdfTables, SubsurfaceTable, WorldCacheGpu};
use orr_scene::SceneRoot;
use tests::lighting::shaders::nn_fit::{self, Root};
use tests::lighting::shaders::nn_fit_cv;
use tests::lighting::{device, pipeline, readback, render, run, upload};

const W: u32 = 1920;
const H: u32 = 1080;

fn local<T: bytemuck::Pod>(count: usize, name: &str) -> Allocation<T> {
    device()
        .gpu_malloc::<T>(MemoryKind::DeviceLocal, count as u64, name)
        .unwrap()
}

fn all() -> Hazards {
    Hazards::empty()
}

/// `values` in device memory.
fn place<T: bytemuck::Pod>(values: &[T], name: &str) -> Allocation<T> {
    let host = upload(values, name);
    let l = local::<T>(values.len(), name);
    let mut list = render().command_list().unwrap();
    list.copy(
        l.gpu().cast::<u8>(),
        host.gpu().cast::<u8>(),
        size_of_val(values) as u64,
    );
    list.barrier(Stages::TRANSFER, Stages::ALL, all());
    run(list);
    l
}

fn fetch<T: bytemuck::Pod>(from: GpuPtr<T>, count: usize) -> Vec<T> {
    let host = readback::<T>(count as u64, "read");
    let mut list = render().command_list().unwrap();
    list.barrier(Stages::ALL, Stages::TRANSFER, all());
    list.copy(
        host.gpu().cast::<u8>(),
        from.cast::<u8>(),
        (count * size_of::<T>()) as u64,
    );
    list.barrier(Stages::TRANSFER, Stages::HOST, all());
    run(list);
    host.as_slice().unwrap().to_vec()
}

/// The median time in ms of `f`'s work over several exactly timed passes.
fn time(mut f: impl FnMut(&mut orr_gpu::CommandList<'_>)) -> f64 {
    let mut ms = Vec::new();
    for round in 0..5 {
        let mut list = render().command_list().unwrap();
        list.set_exact_timing(true);
        for _ in 0..8 {
            list.begin_pass("nn", false);
            f(&mut list);
            list.end_pass();
            list.barrier(Stages::ALL, Stages::ALL, all());
        }
        let point = run(list);
        if round > 0 {
            ms.extend(
                device()
                    .pass_results(point)
                    .unwrap()
                    .iter()
                    .map(|p| p.gpu_ms),
            );
        }
    }
    ms.sort_by(f64::total_cmp);
    ms[ms.len() / 2]
}

struct Fit {
    target: &'static str,
    name: &'static str,
    inputs: usize,
    hidden: usize,
    layers: usize,
}

impl Fit {
    fn sizes(&self) -> Vec<usize> {
        let mut s = vec![self.inputs];
        s.extend(vec![self.hidden; self.layers]);
        s.push(4);
        s
    }
}

/// Mean error, mean absolute error, RMS error and the 99th percentile of the absolute error of `b`
/// against `a`, over `a`'s mean.
fn compare(a: &[[f32; 4]], b: &[[f32; 4]]) -> [f64; 5] {
    let (mut mean, mut bias, mut abs, mut sq) = (0.0, 0.0, 0.0, 0.0);
    let mut errors = Vec::with_capacity(a.len() * 3);
    let mut bad = 0;
    for (a, b) in a.iter().zip(b) {
        for c in 0..3 {
            if !a[c].is_finite() || !b[c].is_finite() {
                bad += 1;
                continue;
            }
            let (x, e) = (f64::from(a[c]), f64::from(b[c]) - f64::from(a[c]));
            mean += x;
            bias += e;
            abs += e.abs();
            sq += e * e;
            errors.push(e.abs());
        }
    }
    let n = errors.len() as f64;
    mean /= n;
    let at = errors.len() * 99 / 100;
    let (_, p99, _) = errors.select_nth_unstable_by(at, f64::total_cmp);
    [
        bias / n / mean,
        abs / n / mean,
        (sq / n).sqrt() / mean,
        *p99 / mean,
        f64::from(bad),
    ]
}

/// The fitted network in the layout cooperative vectors read, and its offsets.
fn cooperative(sizes: &[usize], layers: &[(Vec<f16>, Vec<f16>)]) -> (Allocation<u8>, [u32; 4], [u32; 4]) {
    let d = device();
    let f = MatrixFormat::new(ComponentType::F16, MatrixLayout::InferencingOptimal);
    let (mut w, mut b) = ([0u32; 4], [0u32; 4]);
    let mut bytes = vec![0u8; 1 << 20];
    let mut at = 0usize;
    for (l, (m, bias)) in layers.iter().enumerate() {
        let (k, r) = (sizes[l] as u32, sizes[l + 1] as u32);
        w[l] = at as u32;
        let c = MatrixConversion {
            rows: r,
            columns: k,
            src_format: MatrixFormat::new(ComponentType::F16, MatrixLayout::RowMajor),
            dst_format: f,
        };
        d.convert_matrix(&c, bytemuck::cast_slice(m), &mut bytes[at..])
            .unwrap();
        at = (at + d.matrix_bytes(r, k, f).unwrap() as usize).next_multiple_of(64);
        b[l] = at as u32;
        bytes[at..at + bias.len() * 2].copy_from_slice(bytemuck::cast_slice(bias));
        at = (at + bias.len() * 2).next_multiple_of(64);
    }
    bytes.truncate(at);
    (place(&bytes, "network"), w, b)
}

#[test]
fn networks_for_lookups() {
    let d = device();
    log::info!("{}", d.caps().device_name);
    let coop = !d.caps().cooperative_vector.is_empty();
    let steps: u32 = std::env::var("ORR_NN_STEPS").map_or(30_000, |s| s.parse().unwrap());
    let count: u32 = std::env::var("ORR_NN_COUNT").map_or(8192, |s| s.parse().unwrap());
    let only = std::env::var("ORR_NN_ONLY").unwrap_or_default();
    let _tables = BsdfTables::new(d).unwrap();
    let subsurface = SubsurfaceTable::new(d).unwrap();
    let pixels = (W * H) as usize;
    let out = local::<[f32; 4]>(pixels, "out");
    let mut csv = String::from("what,how,ms,bias,mean abs,rms,p99,bad\n");
    let mut row = |what: &str, how: &str, ms: f64, e: Option<[f64; 5]>| {
        let mut line = format!("{what},{how},{ms:.4}");
        for v in e.into_iter().flatten() {
            write!(line, ",{v:.5}").unwrap();
        }
        log::info!("{line}");
        writeln!(csv, "{line}").unwrap();
    };
    let null = Root {
        subsurface: subsurface.gpu(),
        weights: GpuPtr::NULL,
        moments: GpuPtr::NULL,
        inputs: GpuPtr::NULL,
        slopes: GpuPtr::NULL,
        losses: GpuPtr::NULL,
        out: out.gpu(),
        soft: GpuPtr::NULL,
        cache: GpuPtr::NULL,
        scene: GpuPtr::NULL,
        count,
        seed: 0,
        step: 0,
        rate: 0.0,
        width: W,
        height: H,
        coherent: 0,
        _pad0: 0,
    };
    let frame = [W / 8, H / 4, 1];
    let load = |entry: &str| pipeline(&nn_fit::MODULE, entry);

    let fit = |target, name, inputs, hidden, layers| Fit {
        target,
        name,
        inputs,
        hidden,
        layers,
    };
    let fits = [
        fit("energy", "energy_16x2", 4, 16, 2),
        fit("film", "film_32x2", 16, 32, 2),
        fit("film", "film_64x2", 16, 64, 2),
        fit("walk_albedo", "walk_albedo_32x2", 8, 32, 2),
        fit("walk_share", "walk_share_32x2", 12, 32, 2),
        fit("walk_share", "walk_share_64x2", 12, 64, 2),
        fit("eval", "eval_64x2", 24, 64, 2),
        fit("eval", "eval_64x3", 24, 64, 3),
        fit("albedo", "albedo_32x2", 12, 32, 2),
    ];
    // Draws no fit saw.
    let test = Root {
        seed: 0x7e57_0000,
        ..null
    };
    let mut timed = "";
    let mut truth = Vec::new();
    for f in fits.iter().filter(|f| f.name.contains(&only)) {
        if timed != f.target {
            timed = f.target;
            let p = load(&format!("{timed}_exact"));
            let ms = time(|l| l.dispatch_inline(&p, &test, frame));
            truth = fetch(out.gpu(), pixels);
            row(timed, "orr", ms, None);
        }
        let sizes = f.sizes();
        let mut rnd = tests::gpu::noise(3);
        let mut weights = Vec::new();
        for w in sizes.windows(2) {
            let reach = (6.0 / w[0] as f32).sqrt();
            for _ in 0..w[1] {
                weights.extend((0..w[0]).map(|_| (rnd() * 2.0 - 1.0) * reach));
                weights.push(0.0);
            }
        }
        let params = weights.len();
        let weights = place(&weights, "weights");
        let moments = place(&vec![0f32; 2 * params], "moments");
        let units: usize = sizes.iter().sum::<usize>() + sizes.len();
        let inputs = local::<f32>(units * count as usize, "inputs");
        let slopes = local::<f32>(units * count as usize, "slopes");
        let losses = local::<f32>(count as usize, "losses");
        let root = Root {
            weights: weights.gpu(),
            moments: moments.gpu(),
            inputs: inputs.gpu(),
            slopes: slopes.gpu(),
            losses: losses.gpu(),
            ..null
        };
        let pass = load(&format!("{}_pass", f.name));
        let step = load(&format!("{}_step", f.name));
        let began = Instant::now();
        let mut at = 0;
        while at < steps {
            let mut list = render().command_list().unwrap();
            for _ in 0..100.min(steps - at) {
                at += 1;
                let x = at as f32 / steps as f32;
                let r = Root {
                    seed: at,
                    step: at,
                    rate: 1e-5 + 3e-3 * 0.5 * (1.0 + (x * std::f32::consts::PI).cos()),
                    ..root
                };
                list.dispatch_inline(&pass, &r, [count.div_ceil(32), 1, 1]);
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, all());
                list.dispatch_inline(&step, &r, [(params as u32).div_ceil(32), 1, 1]);
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, all());
            }
            run(list);
            if at % (steps / 5).max(1) == 0 || at == steps {
                let l = fetch(losses.gpu(), count as usize);
                let mean = l.iter().sum::<f32>() / l.len() as f32;
                log::info!("{} step {at}: loss {mean:.3e}", f.name);
            }
        }
        log::info!("{}: {steps} steps in {:.1} s", f.name, began.elapsed().as_secs_f32());

        let fitted = fetch(weights.gpu(), params);
        let mut layers = Vec::new();
        let mut at = 0;
        for w in sizes.windows(2) {
            let (mut m, mut b) = (Vec::new(), Vec::new());
            for r in fitted[at..at + (w[0] + 1) * w[1]].chunks_exact(w[0] + 1) {
                m.extend(r[..w[0]].iter().map(|&v| f16::from_f32(v)));
                b.push(f16::from_f32(r[w[0]]));
            }
            at += (w[0] + 1) * w[1];
            layers.push((m, b));
        }
        let mut soft: Vec<[f16; 4]> = Vec::new();
        for (l, (m, b)) in layers.iter().enumerate() {
            let k = sizes[l];
            for r in (0..sizes[l + 1]).step_by(4) {
                soft.extend((0..k).map(|c| std::array::from_fn(|i| m[(r + i) * k + c])));
                soft.push(std::array::from_fn(|i| b[r + i]));
            }
        }
        let soft = place(&soft, "soft network");
        let test = Root {
            weights: weights.gpu(),
            soft: soft.gpu().cast(),
            ..test
        };
        for how in ["plain", "soft"] {
            let p = load(&format!("{}_{how}", f.name));
            let ms = time(|l| l.dispatch_inline(&p, &test, frame));
            row(f.name, how, ms, Some(compare(&truth, &fetch(out.gpu(), pixels))));
        }
        if coop {
            let (net, w, b) = cooperative(&sizes, &layers);
            let r = nn_fit_cv::Root {
                net: net.gpu().address().0,
                out: out.gpu(),
                weights: w,
                biases: b,
                width: W,
                height: H,
                seed: test.seed,
                _pad0: 0,
            };
            let p = pipeline(&nn_fit_cv::MODULE, f.name);
            let ms = time(|l| l.dispatch_inline(&p, &r, frame));
            row(f.name, "cv", ms, Some(compare(&truth, &fetch(out.gpu(), pixels))));
        }
    }

    if "cache".contains(&only) {
        let cells = 1usize << 22;
        let checks = place(&vec![0u32; cells], "checks");
        let resolved = place(&vec![[0u32; 2]; cells], "resolved");
        let counters = place(&[0u32; 16], "counters");
        let cache = upload(
            &[WorldCacheGpu {
                checks: checks.gpu(),
                resolved: resolved.gpu(),
                counters: counters.gpu(),
                lod_scale: 3.75,
                capacity_mask: cells as u32 - 1,
                base_cell_log2: -5,
                ..WorldCacheGpu::zeroed()
            }],
            "cache",
        );
        let cache = place(cache.as_slice().unwrap(), "cache");
        let scene = place(
            &[SceneRoot {
                origin_cell: [0, 0, 0, 8],
                ..SceneRoot::zeroed()
            }],
            "scene",
        );
        let root = Root {
            cache: cache.gpu(),
            scene: scene.gpu(),
            ..null
        };
        let fill: ComputePipeline = load("cache_fill");
        for coherent in 0..2 {
            for seed in 0..4 {
                let mut list = render().command_list().unwrap();
                let r = Root {
                    seed,
                    coherent,
                    ..root
                };
                list.dispatch_inline(&fill, &r, frame);
                list.barrier(Stages::COMPUTE, Stages::ALL, all());
                run(list);
            }
        }
        let held = fetch(checks.gpu(), cells).iter().filter(|c| **c != 0).count();
        log::info!("{held} of {cells} cells held");
        for (coherent, name) in [(0, "scattered"), (1, "coherent")] {
            for entry in ["cache_none", "cache_look"] {
                let p = load(entry);
                let r = Root {
                    seed: 2,
                    coherent,
                    ..root
                };
                let ms = time(|l| l.dispatch_inline(&p, &r, frame));
                row(entry, name, ms, None);
                if entry == "cache_look" {
                    let v = fetch(out.gpu(), pixels);
                    let found = v.iter().filter(|v| v[3] != 0.0).count();
                    log::info!("found {:.2}%", 100.0 * found as f64 / pixels as f64);
                }
            }
        }
    }
    if let Ok(path) = std::env::var("ORR_NN_OUT") {
        std::fs::write(path, csv).unwrap();
    }
}
