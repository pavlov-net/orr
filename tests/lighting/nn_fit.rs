//! Fits small networks to orr's own shader functions, then times each network against the function
//! and measures how far off it is. `ORR_NN_OUT` names the CSV it writes, `ORR_NN_STEPS` the steps a
//! fit takes, `ORR_NN_NETS` a folder for the networks and `ORR_NN_ONLY` a part of the names to run.

use std::fmt::Write as _;
use std::time::Instant;

use bytemuck::Zeroable as _;
use orr_gpu::{Allocation, ComputePipeline, GpuPtr, Hazards, MemoryKind, Stages};
use orr_lighting::nn::{Loss, Network, NetworkBuffer, Trainer};
use orr_lighting::{BsdfTables, SubsurfaceTable, WorldCacheGpu};
use orr_scene::SceneRoot;
use tests::lighting::shaders::nn_fit::{self, Root};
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

#[test]
fn networks_for_lookups() {
    let d = device();
    log::info!("{}", d.caps().device_name);
    let how = if cfg!(target_vendor = "apple") {
        "matrix unit from 32 wide"
    } else if d.caps().cooperative_vector.is_empty() {
        "plain"
    } else {
        "cooperative vectors"
    };
    let nets = std::env::var("ORR_NN_NETS").ok();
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
        net: GpuPtr::NULL,
        inputs: GpuPtr::NULL,
        targets: GpuPtr::NULL,
        out: out.gpu(),
        cache: GpuPtr::NULL,
        scene: GpuPtr::NULL,
        count,
        seed: 0,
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
        fit("energy", "energy_32x2", 4, 32, 2),
        fit("film", "film_32x2", 16, 32, 2),
        fit("film", "film_64x2", 16, 64, 2),
        fit("walk_albedo", "walk_albedo_32x2", 8, 32, 2),
        fit("walk_albedo", "walk_albedo_64x2", 8, 64, 2),
        fit("walk_share", "walk_share_32x2", 12, 32, 2),
        fit("walk_share", "walk_share_64x2", 12, 64, 2),
        fit("albedo", "albedo_32x2", 12, 32, 2),
        fit("albedo", "albedo_64x2", 12, 64, 2),
        fit("eval", "eval_64x2", 24, 64, 2),
        fit("eval", "eval_64x3", 24, 64, 3),
        fit("eval", "eval_128x3", 24, 128, 3),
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
        let path = nets.as_ref().map(|d| format!("{d}/{}.net", f.name));
        let mut list = render().command_list().unwrap();
        let start = Network::new(&f.sizes(), 3);
        let mut trainer = Trainer::new(d, &mut list, &start, count as usize).unwrap();
        run(list);
        let fill = load(&format!("{}_fill", f.target));
        let began = Instant::now();
        let mut at = 0;
        while at < steps {
            let mut list = render().command_list().unwrap();
            for _ in 0..50.min(steps - at) {
                at += 1;
                let x = at as f32 / steps as f32;
                let r = Root {
                    seed: at,
                    inputs: trainer.inputs(),
                    targets: trainer.targets(),
                    ..null
                };
                list.dispatch_inline(&fill, &r, [count.div_ceil(32), 1, 1]);
                let rate = 1e-5 + 3e-3 * 0.5 * (1.0 + (x * std::f32::consts::PI).cos());
                trainer.step(&mut list, rate, Loss::Squares, GpuPtr::NULL);
            }
            run(list);
            if at % (steps / 5).max(1) == 0 || at == steps {
                let l = fetch(trainer.losses(), count as usize);
                let mean = l.iter().sum::<f32>() / l.len() as f32;
                log::info!("{} step {at}: loss {mean:.3e}", f.name);
            }
        }
        let seconds = began.elapsed().as_secs_f32();
        log::info!("{}: {steps} steps in {seconds:.1} s", f.name);
        let fitted = trainer
            .network(render().command_list().unwrap(), |l| {
                run(l);
            })
            .unwrap();
        if let Some(path) = path {
            std::fs::write(path, fitted.to_bytes()).unwrap();
        }
        let mut list = render().command_list().unwrap();
        let net = NetworkBuffer::new(d, &mut list, &fitted).unwrap();
        run(list);
        let r = Root {
            net: net.gpu(),
            ..test
        };
        let p = load(f.name);
        let ms = time(|l| l.dispatch_inline(&p, &r, frame));
        row(f.name, how, ms, Some(compare(&truth, &fetch(out.gpu(), pixels))));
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
