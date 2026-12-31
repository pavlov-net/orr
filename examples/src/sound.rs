//! A trial of what sound rays cost: the `sound_paths` kernels at several sizes, each its own
//! timed pass after a view's render, and the echoes they measure.

use std::collections::BTreeMap;

use orr::Renderer;
use orr::gpu::{Allocation, Hazards, MemoryKind, SpecData, Stages};
use orr::scene::{PipelineId, RasterView};

use crate::device;
use crate::shaders::sound_paths::{
    BIN_VALUES, BINS, FIXED_ONE, FLAG_CUTOUTS, FLAG_NO_WRITES, Root, SOURCES, Vertex,
};

const SLOTS: u64 = 4;
const MAX_VERTICES: u64 = 16384 * 64;

struct Case {
    name: &'static str,
    paths: u32,
    bounces: u32,
    sources: u32,
    picks: u32,
    flags: u32,
    /// Paths and connections in dispatches of their own.
    split: bool,
}

fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let mut add = |paths: u32, bounces: u32, sources: u32, picks: u32, flags: u32, split: bool| {
        let name = format!(
            "{} {paths:5}x{bounces} s{sources} p{picks} f{flags}",
            if split { "split" } else { "whole" }
        );
        out.push(Case {
            name: name.leak(),
            paths,
            bounces,
            sources,
            picks,
            flags,
            split,
        });
    };
    for split in [false, true] {
        for paths in [128, 512, 1024, 4096, 16384] {
            add(paths, 32, 16, 0, 0, split);
        }
        add(4096, 64, 16, 0, 0, split);
        add(4096, 32, 16, 1, 0, split);
        add(4096, 32, 16, 4, 0, split);
        add(4096, 32, 1, 0, 0, split);
        add(4096, 32, 16, 0, FLAG_CUTOUTS, split);
        add(4096, 32, 16, 0, FLAG_NO_WRITES, split);
    }
    out
}

/// One case's GPU memory: `bins` then `counters`.
struct Results {
    gpu: Allocation<i32>,
    host: Allocation<i32>,
}

pub struct SoundTrial {
    cases: Vec<Case>,
    whole: PipelineId,
    walk: PipelineId,
    connect: PipelineId,
    clear: PipelineId,
    roots: Allocation<Root>,
    sources: Allocation<[f32; 4]>,
    absorption: Allocation<[f32; 4]>,
    vertices: Allocation<Vertex>,
    results: Vec<Results>,
    frames: u32,
    seen: u64,
    first: u64,
    times: BTreeMap<&'static str, Vec<f64>>,
}

const RESULT_WORDS: u64 = (SOURCES * BINS * BIN_VALUES + 4) as u64;

fn floats(text: &str) -> Vec<f32> {
    text.split(',')
        .map(|x| x.trim().parse().expect("a number"))
        .collect()
}

impl SoundTrial {
    /// With `--sound`. `--sound-sources x,y,z;...` places the sources, in meters from the eye, and
    /// `--sound-absorption F` gives every material that absorption.
    pub fn new(renderer: &mut Renderer, options: &[String]) -> Option<Self> {
        let value = |flag: &str| {
            let at = options.iter().position(|a| a == flag)?;
            options.get(at + 1)
        };
        options.iter().find(|a| *a == "--sound")?;
        let gpu = device();
        let mut pipeline = |entry| {
            renderer
                .compute_pipeline(
                    &crate::shaders::sound_paths::MODULE,
                    entry,
                    SpecData::default(),
                )
                .expect("sound pipeline")
        };
        let cases = cases();
        let mut sources = gpu
            .gpu_malloc::<[f32; 4]>(MemoryKind::Upload, u64::from(SOURCES), "sound sources")
            .expect("sources");
        let placed: Vec<Vec<f32>> = value("--sound-sources").map_or_else(
            || {
                (0..SOURCES)
                    .map(|i| {
                        let r = 3.0 * 1.25f32.powi(i as i32);
                        let a = i as f32 * 2.4;
                        vec![r * a.cos(), 1.0 + 0.1 * r, r * a.sin()]
                    })
                    .collect()
            },
            |t| t.split(';').map(floats).collect(),
        );
        for (i, s) in sources
            .as_mut_slice()
            .expect("mapped")
            .iter_mut()
            .enumerate()
        {
            let p = &placed[i % placed.len()];
            *s = [p[0], p[1], p[2], 0.0];
        }
        let mut absorption = gpu
            .gpu_malloc::<[f32; 4]>(MemoryKind::Upload, 64, "sound absorption")
            .expect("absorption");
        let fixed = value("--sound-absorption").map(|v| v.parse::<f32>().expect("a number"));
        for (i, a) in absorption
            .as_mut_slice()
            .expect("mapped")
            .iter_mut()
            .enumerate()
        {
            let low = 0.02 + 0.1 * ((i * 7 % 11) as f32 / 10.0);
            *a = fixed.map_or([low, low * 1.5, low * 2.5, 0.0], |f| [f, f, f, 0.0]);
        }
        let results = cases
            .iter()
            .map(|_| Results {
                gpu: gpu
                    .gpu_malloc(MemoryKind::DeviceLocal, RESULT_WORDS, "sound results")
                    .expect("results"),
                host: gpu
                    .gpu_malloc(MemoryKind::Readback, RESULT_WORDS, "sound readback")
                    .expect("readback"),
            })
            .collect();
        Some(Self {
            whole: pipeline("whole"),
            walk: pipeline("walk"),
            connect: pipeline("connect"),
            clear: pipeline("clear"),
            roots: gpu
                .gpu_malloc(
                    MemoryKind::Upload,
                    SLOTS * cases.len() as u64,
                    "sound roots",
                )
                .expect("roots"),
            vertices: gpu
                .gpu_malloc(MemoryKind::DeviceLocal, MAX_VERTICES, "sound vertices")
                .expect("vertices"),
            cases,
            sources,
            absorption,
            results,
            frames: 0,
            seen: 0,
            first: 0,
            times: BTreeMap::new(),
        })
    }

    /// Takes the pass times of the last frame that completed.
    pub fn observe(&mut self, renderer: &Renderer) {
        let stats = renderer.stats();
        if self.first == 0 || stats.frame < self.first || stats.frame == self.seen {
            return;
        }
        self.seen = stats.frame;
        let mut sums: BTreeMap<&'static str, f64> = BTreeMap::new();
        for p in &stats.gpu {
            assert!(p.exact, "a pass without an exact time");
            *sums.entry(p.name).or_default() += p.gpu_ms;
        }
        for (name, ms) in sums {
            self.times.entry(name).or_default().push(ms);
        }
    }

    /// Runs every case after `view`'s render, and copies the sums over frames on the final one.
    pub fn record(&mut self, f: &mut orr::Frame<'_>, view: &RasterView, final_frame: bool) {
        let id = f.id();
        let fresh = self.frames == 0;
        if fresh {
            self.first = id;
        }
        let slot = id % SLOTS;
        let n = self.cases.len() as u64;
        let roots = self.roots.as_mut_slice().expect("roots");
        for (i, c) in self.cases.iter().enumerate() {
            let bins = self.results[i].gpu.gpu();
            roots[(slot * n) as usize + i] = Root {
                scene: view.scene,
                view: view.view,
                sources: self.sources.gpu(),
                absorption: self.absorption.gpu(),
                bins,
                counters: bins.offset(RESULT_WORDS - 4).cast(),
                vertices: self.vertices.gpu(),
                paths: c.paths,
                bounces: c.bounces,
                source_count: c.sources,
                picks: c.picks,
                flags: c.flags,
                seed: self.frames,
            };
        }
        self.frames += 1;
        let [whole, walk, connect, clear] =
            [self.whole, self.walk, self.connect, self.clear].map(|p| f.pipeline(p));
        let list = f.list().expect("frame list");
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        let root = |i: usize| self.roots.gpu().offset(slot * n + i as u64);
        if fresh {
            let words = u32::try_from(RESULT_WORDS).expect("few words");
            for i in 0..self.cases.len() {
                list.dispatch(clear, root(i), [words.div_ceil(64), 1, 1]);
            }
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        for (i, c) in self.cases.iter().enumerate() {
            list.begin_pass(c.name, false);
            if c.split {
                list.dispatch(walk, root(i), [c.paths.div_ceil(64), 1, 1]);
                list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
                let connections = if c.picks == 0 { c.sources } else { c.picks };
                let groups = [(c.paths * c.bounces).div_ceil(64), connections, 1];
                list.dispatch(connect, root(i), groups);
            } else {
                list.dispatch(whole, root(i), [c.paths.div_ceil(64), 1, 1]);
            }
            list.end_pass();
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        }
        if final_frame {
            list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
            for r in &self.results {
                list.copy(r.host.gpu().cast(), r.gpu.gpu().cast(), RESULT_WORDS * 4);
            }
            list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        }
    }

    /// Prints the times and what the rays found, once the last frame's work has finished.
    pub fn report(&mut self, renderer: &Renderer) {
        self.observe(renderer);
        let at = |v: &[f64], p| crate::perf::percentile(v, p);
        let sound: Vec<&str> = self.cases.iter().map(|c| c.name).collect();
        let frame: f64 = self
            .times
            .iter()
            .filter(|(name, _)| !sound.contains(name))
            .map(|(_, ms)| at(ms, 0.5))
            .sum();
        println!(
            "SOUND the frame's other passes {frame:.3} ms, {} frames",
            self.frames
        );
        for (c, r) in self.cases.iter().zip(&self.results) {
            let words = r.host.as_slice().expect("mapped");
            let (bins, counters) = words.split_at(RESULT_WORDS as usize - 4);
            let per_frame = |i: usize| f64::from(counters[i] as u32) / f64::from(self.frames);
            let rays = per_frame(0) + per_frame(1);
            let empty = Vec::new();
            let ms = self.times.get(c.name).unwrap_or(&empty);
            let median = at(ms, 0.5);
            println!(
                "SOUND {} | {median:7.4} ms ({:.4}-{:.4}, {}) | {:9.0} path {:9.0} source rays, {:6.2} bounces a path | {:6.0} Mrays/s",
                c.name,
                at(ms, 0.1),
                at(ms, 0.9),
                ms.len(),
                per_frame(0),
                per_frame(1),
                per_frame(2) / f64::from(c.paths),
                rays / median / 1e3,
            );
            for s in 0..c.sources.min(2) as usize {
                let echo: Vec<f64> = (0..BINS as usize)
                    .map(|b| {
                        let v = bins[(s * BINS as usize + b) * BIN_VALUES as usize];
                        f64::from(v) / f64::from(FIXED_ONE) / f64::from(self.frames)
                    })
                    .collect();
                let (level, reverb, clarity) = figures(&echo);
                println!(
                    "ECHO {} source {s}: level {level:.2} dB, T20 {reverb:.3} s, C80 {clarity:.2} dB",
                    c.name
                );
            }
        }
    }
}

/// The level against the direct sound at 1 m in dB, the reverberation time from -5 to -25 dB in
/// seconds, and the energy before 80 ms over the rest in dB.
fn figures(echo: &[f64]) -> (f64, f64, f64) {
    let total: f64 = echo.iter().sum();
    let mut left = total;
    let mut points = Vec::new();
    for (i, e) in echo.iter().enumerate() {
        let db = 10.0 * (left / total).max(1e-12).log10();
        if (-25.0..=-5.0).contains(&db) {
            points.push((i as f64 * 0.01, db));
        }
        left -= e;
    }
    let n = points.len() as f64;
    let (mx, my) = points
        .iter()
        .fold((0.0, 0.0), |a, p| (a.0 + p.0 / n, a.1 + p.1 / n));
    let (xy, xx) = points.iter().fold((0.0, 0.0), |a, p| {
        (a.0 + (p.0 - mx) * (p.1 - my), a.1 + (p.0 - mx) * (p.0 - mx))
    });
    let early: f64 = echo[..8].iter().sum();
    (
        10.0 * total.log10(),
        -60.0 * xx / xy,
        10.0 * (early / (total - early)).log10(),
    )
}
