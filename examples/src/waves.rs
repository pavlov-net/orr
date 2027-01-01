//! A trial of what simulating low sounds as waves costs: boxes of air round the view's eye at
//! several sizes, their surfaces found with rays, stepped as far as a 120 Hz frame takes sound.

use std::collections::BTreeMap;

use orr::Renderer;
use orr::gpu::{Allocation, Hazards, MemoryKind, SpecData, Stages};
use orr::scene::{PipelineId, RasterView};

use crate::device;
use crate::shaders::waves::{CLOSED, OPEN, RECEIVERS, Root};

const SLOTS: u64 = 4;
const SPEED: f32 = 343.0;
const FRAME: f32 = 1.0 / 120.0;
const KEPT: u32 = 4096;

struct Case {
    name: &'static str,
    trace_name: &'static str,
    join_name: &'static str,
    cells: [u32; 3],
    size: f32,
    steps: u32,
    flags: u32,
    pressure: [Allocation<f32>; 2],
    links: Allocation<u16>,
    recorded: Allocation<f32>,
    host: Allocation<f32>,
    receivers: Allocation<[u32; 4]>,
    source: u32,
    margin: u32,
}

pub struct WaveTrial {
    cases: Vec<Case>,
    pipelines: [PipelineId; 4],
    roots: Allocation<Root>,
    roots_per_frame: u64,
    admittance: f32,
    frames: u32,
    seen: u64,
    first: u64,
    times: BTreeMap<&'static str, Vec<f64>>,
}

impl WaveTrial {
    /// With `--waves`. `--waves-admittance F` is what every surface absorbs with.
    pub fn new(renderer: &mut Renderer, options: &[String]) -> Option<Self> {
        options.iter().find(|a| *a == "--waves")?;
        let admittance = options
            .iter()
            .position(|a| a == "--waves-admittance")
            .map_or(0.05, |i| options[i + 1].parse().expect("a number"));
        let gpu = device();
        let pipelines = ["quiet", "trace", "join", "advance"].map(|entry| {
            renderer
                .compute_pipeline(&crate::shaders::waves::MODULE, entry, SpecData::default())
                .expect("wave pipeline")
        });
        // Meters along x, y and z, and the highest frequency, with 8 cells to its wavelength.
        let boxes: [([f32; 3], f32, u32); 9] = [
            ([10.0, 5.0, 10.0], 125.0, 0),
            ([20.0, 5.0, 20.0], 250.0, 0),
            ([40.0, 10.0, 40.0], 125.0, 0),
            ([40.0, 10.0, 40.0], 200.0, 0),
            ([40.0, 10.0, 40.0], 250.0, 0),
            ([20.0, 5.0, 20.0], 500.0, 0),
            ([60.0, 15.0, 60.0], 250.0, 0),
            ([20.0, 5.0, 20.0], 250.0, CLOSED),
            ([20.0, 5.0, 20.0], 250.0, OPEN),
        ];
        let cases: Vec<Case> = boxes
            .iter()
            .map(|&(extent, frequency, flags)| {
                let size = SPEED / frequency / 8.0;
                let cells = extent.map(|e| (e / size).ceil() as u32);
                let steps = (FRAME * SPEED * 3f32.sqrt() / size).ceil() as u32;
                let margin = cells[0] * cells[1];
                let words = u64::from(margin) * u64::from(cells[2] + 2);
                let at = |p: [u32; 3]| margin + p[0] + cells[0] * (p[1] + cells[1] * p[2]);
                let part = |x: [u32; 3]| at(std::array::from_fn(|i| cells[i] * x[i] / 100));
                let mut receivers = gpu
                    .gpu_malloc::<[u32; 4]>(
                        MemoryKind::Upload,
                        u64::from(RECEIVERS),
                        "wave receivers",
                    )
                    .expect("receivers");
                for (i, r) in receivers
                    .as_mut_slice()
                    .expect("mapped")
                    .iter_mut()
                    .enumerate()
                {
                    *r = [part([12 + 11 * i as u32, 50, 30 + 5 * i as u32]), 0, 0, 0];
                }
                let label = |what: &str| -> &'static str {
                    format!(
                        "{what} {}x{}x{} m {frequency} Hz{}",
                        extent[0],
                        extent[2],
                        extent[1],
                        ["", " closed", " open"][flags as usize]
                    )
                    .leak()
                };
                let memory = |name| {
                    gpu.gpu_malloc::<f32>(MemoryKind::DeviceLocal, words, name)
                        .expect("pressure")
                };
                let kept = u64::from(KEPT * RECEIVERS);
                Case {
                    name: label("steps"),
                    trace_name: label("trace"),
                    join_name: label("join"),
                    cells,
                    size,
                    steps,
                    flags,
                    pressure: [memory("wave pressure"), memory("wave pressure before")],
                    links: gpu
                        .gpu_malloc(MemoryKind::DeviceLocal, words, "wave links")
                        .expect("links"),
                    recorded: gpu
                        .gpu_malloc(MemoryKind::DeviceLocal, kept, "wave records")
                        .expect("records"),
                    host: gpu
                        .gpu_malloc(MemoryKind::Readback, kept, "wave readback")
                        .expect("readback"),
                    receivers,
                    source: part([30, 50, 50]),
                    margin,
                }
            })
            .collect();
        let roots_per_frame = cases.iter().map(|c| u64::from(c.steps) + 1).sum();
        Some(Self {
            roots: gpu
                .gpu_malloc(MemoryKind::Upload, SLOTS * roots_per_frame, "wave roots")
                .expect("roots"),
            cases,
            pipelines,
            roots_per_frame,
            admittance,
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
        for p in &stats.gpu {
            assert!(p.exact, "a pass without an exact time");
            self.times.entry(p.name).or_default().push(p.gpu_ms);
        }
    }

    /// Steps every box after `view`'s render, and copies what the receivers heard on the last frame.
    pub fn record(&mut self, f: &mut orr::Frame<'_>, view: &RasterView, final_frame: bool) {
        let id = f.id();
        let fresh = self.frames == 0;
        if fresh {
            self.first = id;
        }
        let base = (id % SLOTS) * self.roots_per_frame;
        let [quiet, trace, join, advance] = self.pipelines.map(|p| f.pipeline(p));
        let roots = self.roots.as_mut_slice().expect("roots");
        let mut at = base as usize;
        for c in &self.cases {
            for s in 0..=c.steps {
                let step = self.frames * c.steps + s;
                let turn = (step % 2) as usize;
                let t = (step as f32 - 12.0) / 3.0;
                roots[at] = Root {
                    scene: view.scene,
                    view: view.view,
                    now: c.pressure[turn].gpu(),
                    next: c.pressure[1 - turn].gpu(),
                    links: c.links.gpu(),
                    recorded: c.recorded.gpu(),
                    receivers: c.receivers.gpu(),
                    cells: [c.cells[0], c.cells[1], c.cells[2], c.source],
                    corner: {
                        let [x, y, z] = c.cells.map(|n| -0.5 * n as f32 * c.size + 0.0123);
                        [x, y, z, c.size]
                    },
                    courant2: 1.0 / 3.0,
                    drive: if step < 100 {
                        (-0.5 * t * t).exp()
                    } else {
                        0.0
                    },
                    admittance: if c.flags & CLOSED != 0 {
                        0.0
                    } else {
                        self.admittance
                    },
                    step: step.min(KEPT - 1),
                    flags: c.flags,
                    margin: c.margin,
                };
                at += 1;
            }
        }
        let list = f.list().expect("frame list");
        let between = |list: &mut orr::gpu::CommandList<'_>| {
            list.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        let mut at = base;
        for c in &self.cases {
            let root = |s: u32| self.roots.gpu().offset(at + u64::from(s));
            let groups = [c.cells[0].div_ceil(64), c.cells[1], c.cells[2]];
            if fresh {
                let words = c.margin * (c.cells[2] + 2);
                list.dispatch(quiet, root(0), [1024, words.div_ceil(1 << 16), 1]);
                between(list);
            }
            list.begin_pass(c.trace_name, false);
            list.dispatch(trace, root(0), groups);
            list.end_pass();
            between(list);
            list.begin_pass(c.join_name, false);
            list.dispatch(join, root(0), groups);
            list.end_pass();
            between(list);
            list.begin_pass(c.name, false);
            for s in 0..c.steps {
                list.dispatch(advance, root(s), groups);
                between(list);
            }
            list.end_pass();
            at += u64::from(c.steps) + 1;
        }
        self.frames += 1;
        if final_frame {
            list.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
            for c in &self.cases {
                let bytes = u64::from(KEPT * RECEIVERS) * 4;
                list.copy(c.host.gpu().cast(), c.recorded.gpu().cast(), bytes);
            }
            list.barrier(Stages::TRANSFER, Stages::HOST, Hazards::empty());
        }
    }

    /// Prints the times and writes what the receivers heard into `ORR_WAVES`, once the last
    /// frame's work has finished.
    pub fn report(&mut self, renderer: &Renderer) {
        self.observe(renderer);
        for (i, c) in self.cases.iter().enumerate() {
            let cells = c.cells.iter().map(|&n| f64::from(n)).product::<f64>();
            let empty = Vec::new();
            let time = |name| {
                let v = self.times.get(name).unwrap_or(&empty);
                [0.1, 0.5, 0.9].map(|p| crate::perf::percentile(v, p))
            };
            let [low, median, high] = time(c.name);
            println!(
                "WAVES {} | {:?} {:.2} M cells, {} steps | {median:.4} ms ({low:.4}-{high:.4}) {:.1} G cells/s | trace {:.4} ms, join {:.4} ms",
                c.name,
                c.cells,
                cells / 1e6,
                c.steps,
                cells * f64::from(c.steps) / median / 1e6,
                time(c.trace_name)[1],
                time(c.join_name)[1],
            );
            if let Ok(dir) = std::env::var("ORR_WAVES") {
                let heard = c.host.as_slice().expect("mapped");
                let steps = (self.frames * c.steps).min(KEPT - 1);
                let mut text = String::new();
                for row in heard.chunks(RECEIVERS as usize).take(steps as usize) {
                    for v in row {
                        text += &format!("{v:.6e} ");
                    }
                    text.push('\n');
                }
                std::fs::write(format!("{dir}/{i}.txt"), text).expect("write");
            }
        }
    }
}
