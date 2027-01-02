//! The airflow over the ground: its state on the GPU and the passes that step it.

use std::ops::Range;

use orr::Result;
use orr::gpu::{
    Allocation, CommandList, ComputePipeline, Device, Format, GpuPtr, Hazards, MemoryKind,
    PipelineJobs, Recorded, SpecData, Stages, TextureDesc, TextureKind, TextureRegion,
    TextureUsage,
};
use orr::math::{DVec3, Vec3};
use orr_shaders::bytemuck::{Zeroable, bytes_of, cast_slice};

use super::state::{Image, carried_back};
use crate::shaders::clouds::{FLOW_BLOCK, FLOW_CELLS, FLOW_LEVELS, FLOW_MERGES};
use crate::shaders::flow::{MODULE, Root, SOUND};
use crate::shaders::weather;
use crate::{CloudsGpu, Ground, Wind};

/// The time one step covers, s.
const STEP: f64 = 10.0;
/// Steps from air that meets the ground's relief all at once to a flow that has forgotten it.
const SPIN_UP: i64 = 1080;
/// Steps after clock 0 up to which a flow starts from the same moment, so that one clock takes the same
/// steps whether an earlier or a later one came before it. Air that already runs at clock 0 runs on.
const SAME_START: i64 = 1440;
/// Sweeps over the pressure in a step, which starts from the last step's.
const SWEEPS: usize = 10;
/// Steps in one list at most, so that none holds the GPU for long.
const AT_ONCE: usize = 64;
/// The part of the ground map's width over which its relief grows from none, along each side.
const RISES: f64 = 0.12;
/// The standard deviation of the relief's smoothing, cells: a flow does not resolve what is narrower
/// than several of them (Davies and Brown 2001, Q. J. R. Meteorol. Soc. 127).
const SMOOTHED: f64 = 1.5;
/// The planet's turn, 1/s, over the length of its day.
const TURN: f64 = 7.292e-5;
/// Changes with what the steps come to other than by their kernels and what [`Flow::key`] hashes, and
/// with the layout of [`Flow::save`].
const VERSION: u32 = 1;
/// The bytes of a flow's state between two steps: its air, its wind and its pressure.
pub(crate) const STATE_BYTES: u64 =
    (FLOW_CELLS * FLOW_CELLS * FLOW_LEVELS) as u64 * (AIR + WIND + size_of::<f32>() as u64);
/// The bytes of a cell's air and wind.
const AIR: u64 = 16;
const WIND: u64 = 8;

struct Kernels {
    levels: ComputePipeline,
    openings: ComputePipeline,
    stir: ComputePipeline,
    advect: ComputePipeline,
    divergence: ComputePipeline,
    relax: [ComputePipeline; 2],
    project: ComputePipeline,
    carry: ComputePipeline,
    show: ComputePipeline,
    bounds: ComputePipeline,
    merge: ComputePipeline,
}

/// The airflow over one ground map.
pub(crate) struct Flow {
    kernels: Kernels,
    /// The ground's mean height in each column, m, and where it waits to be copied from.
    ground: Allocation<f32>,
    staged: Allocation<f32>,
    levels: Allocation<[f32; 4]>,
    pressure: Allocation<f32>,
    demand: Allocation<f32>,
    open: Allocation<u32>,
    stirred: Allocation<[f32; 4]>,
    most: Allocation<[f32; 2]>,
    /// The wind between steps, and within one.
    winds: [Image; 2],
    /// The air's displacement and buoyancy after the last two steps.
    airs: [Image; 2],
    pub(crate) shown: Image,
    /// The hash of `staged`.
    heights: blake3::Hash,
    /// The height of the cells' top and the planet's radius, m, which place the cells.
    grid: Option<(f32, f64)>,
    /// The hash of everything the steps depend on.
    inputs: Option<blake3::Hash>,
    at: Recorded<At>,
    axes: [Vec3; 3],
    width: f64,
    land_drag: f32,
}

/// What the flow's memory holds.
#[derive(Clone, Copy, Default)]
struct At {
    started: bool,
    /// The steps' count from clock 0 that the last one led to, and which of `airs` holds it.
    step: Option<i64>,
    now: usize,
}

/// What a step needs to know of the planet.
#[derive(Clone, Copy)]
pub(crate) struct Planet {
    pub(crate) wind: Wind,
    pub(crate) pole: Vec3,
    pub(crate) radius: f64,
}

/// The drag coefficient of ground of a roughness length, m, on wind at the lowest cells' height, by the
/// logarithmic profile of the wind over it.
fn drag(roughness: f32) -> f32 {
    const HEIGHT: f32 = 50.0;
    (0.4 / (HEIGHT / roughness).ln()).powi(2)
}

/// The steps from `last`, the last one taken, to those on both sides of `clock`, and whether the first
/// of them starts from rest because the last one is no use.
fn steps(last: Option<i64>, clock: f64) -> (bool, Range<i64>) {
    let to = (clock / STEP).floor() as i64 + 1;
    let same = (1..=SAME_START).contains(&to);
    let from = if same { 0 } else { to } - SPIN_UP;
    match last {
        Some(at) if (from..=to).contains(&at) => (false, at..to),
        _ => (true, from..to),
    }
}

/// Averages each value of a square of `n` a side with its neighbors along the rows, by a normal
/// distribution [`SMOOTHED`] cells wide, and turns the square over its diagonal.
fn smoothed_across(values: &[f64], n: usize) -> Vec<f64> {
    let reach = (3.0 * SMOOTHED).ceil() as i64;
    let weights: Vec<f64> = (-reach..=reach)
        .map(|d| (-0.5 * (d as f64 / SMOOTHED).powi(2)).exp())
        .collect();
    let total: f64 = weights.iter().sum();
    (0..n * n)
        .map(|i| {
            let (y, x) = ((i % n) * n, (i / n) as i64);
            let sum: f64 = (-reach..=reach)
                .zip(&weights)
                .map(|(d, w)| w * values[y + (x + d).clamp(0, n as i64 - 1) as usize])
                .sum();
            sum / total
        })
        .collect()
}

/// The ground's mean around each cell, m, down to the sea, fading to it at the map's sides.
fn columns(ground: &Ground<'_>) -> Vec<f32> {
    let (n, size) = (FLOW_CELLS as usize, ground.size as usize);
    let texels = |i: usize| {
        let first = i * size / n;
        first..((i + 1) * size).div_ceil(n).max(first + 1)
    };
    let fade = |i: usize| {
        let edge = (i.min(n - 1 - i) as f64) / (RISES * n as f64);
        let t = edge.min(1.0);
        t * t * (3.0 - 2.0 * t)
    };
    let means: Vec<f64> = (0..n * n)
        .map(|i| {
            let (x, y) = (i % n, i / n);
            let (across, along) = (texels(x), texels(y));
            let count = across.len() * along.len();
            let sum: f64 = along
                .flat_map(|row| across.clone().map(move |c| row * size + c))
                .map(|t| f64::from(ground.heights[t].max(0.0)))
                .sum();
            sum / count as f64
        })
        .collect();
    let smooth = smoothed_across(&smoothed_across(&means, n), n);
    let faded = |(i, h): (usize, &f64)| (h * fade(i % n) * fade(i / n)) as f32;
    smooth.iter().enumerate().map(faded).collect()
}

impl Flow {
    pub(crate) fn new(jobs: &PipelineJobs, ground: &Ground<'_>) -> Result<Self> {
        let device = jobs.device();
        let n = FLOW_CELLS;
        let cells = u64::from(n * n * FLOW_LEVELS);
        let volume = |format, name| {
            Image::new(
                device,
                &TextureDesc {
                    kind: TextureKind::D3,
                    format,
                    extent: [n, n, FLOW_LEVELS],
                    mips: 1,
                    layers: 1,
                    usage: TextureUsage::SAMPLED | TextureUsage::STORAGE,
                },
                name,
            )
        };
        let kernel = |entry| jobs.compute(&MODULE, entry, SpecData::default(), entry);
        let heights = columns(ground);
        let mut columns =
            device.gpu_malloc::<f32>(MemoryKind::Upload, heights.len() as u64, "airflow ground")?;
        columns
            .as_mut_slice()
            .expect("upload memory")
            .copy_from_slice(&heights);
        let side = n / FLOW_BLOCK;
        let blocks = (0..=FLOW_MERGES).map(|i| u64::from(side >> i).pow(2)).sum();
        Ok(Self {
            kernels: Kernels {
                levels: kernel("levels")?,
                openings: kernel("openings")?,
                stir: kernel("stir")?,
                advect: kernel("advect")?,
                divergence: kernel("divergence")?,
                relax: [kernel("relax_red")?, kernel("relax_black")?],
                project: kernel("project")?,
                carry: kernel("carry")?,
                show: kernel("show")?,
                bounds: kernel("bounds")?,
                merge: kernel("merge")?,
            },
            ground: device.gpu_malloc(
                MemoryKind::DeviceLocal,
                u64::from(n * n),
                "airflow ground",
            )?,
            staged: columns,
            levels: device.gpu_malloc(
                MemoryKind::DeviceLocal,
                u64::from(FLOW_LEVELS + 1),
                "airflow levels",
            )?,
            pressure: device.gpu_malloc(MemoryKind::DeviceLocal, cells, "airflow pressure")?,
            demand: device.gpu_malloc(MemoryKind::DeviceLocal, cells, "airflow divergence")?,
            stirred: device.gpu_malloc(MemoryKind::DeviceLocal, cells, "airflow eddies")?,
            open: device.gpu_malloc(MemoryKind::DeviceLocal, cells, "airflow openings")?,
            most: device.gpu_malloc(MemoryKind::DeviceLocal, blocks, "airflow bounds")?,
            winds: [
                volume(Format::Rgba16Float, "airflow wind")?,
                volume(Format::Rgba16Float, "airflow wind")?,
            ],
            airs: [
                volume(Format::Rgba32Float, "airflow air")?,
                volume(Format::Rgba32Float, "airflow air")?,
            ],
            shown: volume(Format::Rgba16Float, "airflow displacement")?,
            heights: blake3::hash(cast_slice(&heights)),
            grid: None,
            inputs: None,
            at: Recorded::default(),
            axes: ground.axes(),
            width: f64::from(ground.width),
            land_drag: drag(ground.roughness),
        })
    }

    pub(crate) fn most(&self) -> GpuPtr<[f32; 2]> {
        self.most.gpu()
    }

    /// Whether the clock is more steps away than one [`record`](Self::record) takes.
    pub(crate) fn behind(&self, clock: f64) -> bool {
        steps(self.step(), clock).1.count() > AT_ONCE
    }

    /// The steps the next [`record`](Self::record) takes.
    fn next(&self, clock: f64) -> (bool, Range<i64>) {
        let (rest, Range { start, end }) = steps(self.step(), clock);
        (rest, start..end.min(start + AT_ONCE as i64))
    }

    /// The roots the next [`record`](Self::record) for `clock` takes, each to be stored where a
    /// dispatch can take it: that of the kernels before the first step, that of those within every
    /// step, one per step, and that of those after the last.
    pub(crate) fn roots(
        &self,
        clouds: GpuPtr<CloudsGpu>,
        planet: &Planet,
        clock: f64,
    ) -> Vec<Root> {
        let Planet { wind, pole, radius } = *planet;
        let [across, along, up] = self.axes;
        let over = |v: Vec3| [v.dot(across), v.dot(along)];
        let cell = self.width / f64::from(FLOW_CELLS);
        // Over-relaxation's best factor for sweeps whose slowest error is as wide as sound goes in a
        // step (Young 1954, Trans. Am. Math. Soc. 76).
        let reach = f64::from(SOUND) * STEP;
        let spread = 4.0 / (4.0 + (cell / reach).powi(2));
        let (_, steps) = self.next(clock);
        let now = self.at.get().now;
        let count = steps.clone().count();
        let [[a, b], [c, d]] = wind.at(up).map(over);
        let root = |step: i64, now: usize| Root {
            clouds,
            pressure: self.pressure.gpu(),
            demand: self.demand.gpu(),
            open: self.open.gpu(),
            stirred: self.stirred.gpu(),
            ground: self.ground.gpu(),
            levels: self.levels.gpu(),
            most: self.most.gpu(),
            wind: self.winds[0].sampled,
            wind_store: self.winds[1].storage,
            air: self.airs[now].sampled,
            air_store: self.airs[1 - now].storage,
            air_before: self.airs[1 - now].sampled,
            shown: self.shown.storage,
            shown_read: self.shown.sampled,
            share: (clock / STEP).rem_euclid(1.0) as f32,
            cell: cell as f32,
            dt: STEP as f32,
            coriolis: (2.0 * TURN * f64::from(up.dot(pole.normalize()))) as f32,
            omega: (2.0 / (1.0 + (1.0 - spread * spread).sqrt())) as f32,
            winds: [a, b, c, d],
            land_drag: self.land_drag,
            carried: carried_back(wind.low, step as f64 * STEP, radius),
            ..Zeroable::zeroed()
        };
        // Between `advect` and `carry` the wind goes back the other way.
        let within = Root {
            wind: self.winds[1].sampled,
            wind_store: self.winds[0].storage,
            ..root(steps.start, now)
        };
        let rest = Root {
            air_store: self.airs[now].storage,
            ..within
        };
        [rest, within]
            .into_iter()
            .chain(steps.zip(0..).map(|(step, i)| root(step, now ^ (i & 1))))
            .chain([root(0, now ^ (count & 1))])
            .collect()
    }

    /// Where the air for `clock` would start from rest, and the steps that a frame could take it on
    /// from; `None` for air that already moves.
    pub(crate) fn start(&self, clock: f64) -> Option<(i64, Range<i64>)> {
        let (rest, Range { start, end }) = steps(self.step(), clock);
        rest.then_some((start, start..end))
    }

    /// The step the air has come to.
    pub(crate) fn step(&self) -> Option<i64> {
        self.at.get().step
    }

    /// Takes what the next steps read. Air whose cells stay where they are flows on into new weather;
    /// other cells start from rest.
    pub(crate) fn update(&mut self, clouds: &CloudsGpu, seed: u32, planet: &Planet) {
        let Planet { wind, pole, radius } = *planet;
        let grid = (clouds.flow_top, radius);
        if self.grid.replace(grid) != Some(grid) {
            self.at.set(|at| at.step = None);
        }
        let mut h = blake3::Hasher::new();
        h.update(&VERSION.to_le_bytes())
            .update(self.heights.as_bytes())
            .update(bytes_of(&clouds.ground_axes))
            .update(&clouds.flow_top.to_le_bytes())
            .update(bytes_of(&self.axes.map(|a| a.to_array())))
            .update(bytes_of(&[radius, self.width]))
            .update(&seed.to_le_bytes())
            .update(bytes_of(&clouds.scales))
            .update(bytes_of(&clouds.weather_axes));
        for v in [
            clouds.bottom,
            clouds.top,
            clouds.cover,
            clouds.convection,
            self.land_drag,
        ] {
            h.update(&v.to_le_bytes());
        }
        for v in [wind.low, wind.high, pole] {
            h.update(bytes_of(&v.to_array()));
        }
        self.inputs = Some(h.finalize());
    }

    /// Identifies the simulation, its first step and the kernels and device that run it.
    pub(crate) fn key(&self, start: i64, device: &Device) -> Result<blake3::Hash> {
        let caps = device.caps();
        let mut h = blake3::Hasher::new();
        h.update(self.inputs.expect("flow inputs").as_bytes())
            .update(&start.to_le_bytes());
        for module in [&MODULE, &weather::MODULE] {
            h.update(
                &module
                    .variant_key(caps.kernels)
                    .map_err(orr::gpu::Error::from)?,
            );
        }
        for text in [&caps.device_name, &caps.driver] {
            h.update(text.as_bytes()).update(&[0]);
        }
        Ok(h.finalize())
    }

    /// Records copies of the air between two steps, all that the next one reads, to `to`, which holds
    /// [`STATE_BYTES`].
    pub(crate) fn save(&self, cmd: &mut CommandList<'_>, to: GpuPtr<u8>) {
        let cells = u64::from(FLOW_CELLS * FLOW_CELLS * FLOW_LEVELS);
        let [air, wind] = [&self.airs[self.at.get().now], &self.winds[0]].map(|i| &i.texture);
        cmd.copy_from_texture(to, air, &TextureRegion::whole_mip(air.desc(), 0));
        let to = to.offset(cells * AIR);
        cmd.copy_from_texture(to, wind, &TextureRegion::whole_mip(wind.desc(), 0));
        let bytes = cells * size_of::<f32>() as u64;
        cmd.copy(to.offset(cells * WIND), self.pressure.gpu().cast(), bytes);
    }

    /// Records what puts the flow at `step` from what [`save`](Self::save) copied there. `rest` is
    /// where the first of [`roots`](Self::roots) now lies.
    pub(crate) fn restore(
        &mut self,
        cmd: &mut CommandList<'_>,
        step: i64,
        rest: GpuPtr<Root>,
        from: GpuPtr<u8>,
    ) {
        self.begin(cmd);
        self.rest(cmd, rest);
        cmd.barrier(Stages::COMPUTE, Stages::TRANSFER, Hazards::empty());
        let cells = u64::from(FLOW_CELLS * FLOW_CELLS * FLOW_LEVELS);
        let [air, wind] = [&self.airs[self.at.get().now], &self.winds[0]].map(|i| &i.texture);
        cmd.copy_to_texture(air, &TextureRegion::whole_mip(air.desc(), 0), from);
        let from = from.offset(cells * AIR);
        cmd.copy_to_texture(wind, &TextureRegion::whole_mip(wind.desc(), 0), from);
        let bytes = cells * size_of::<f32>() as u64;
        cmd.copy(self.pressure.gpu().cast(), from.offset(cells * WIND), bytes);
        cmd.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
        let at = self.at.record(cmd);
        (at.started, at.step) = (true, Some(step));
    }

    /// Records the first contents of the flow's memory, once.
    fn begin(&self, cmd: &mut CommandList<'_>) {
        if self.at.get().started {
            return;
        }
        for i in self.winds.iter().chain(&self.airs).chain([&self.shown]) {
            cmd.discard(&i.texture);
        }
        let bytes = u64::from(FLOW_CELLS * FLOW_CELLS) * size_of::<f32>() as u64;
        cmd.copy(self.ground.gpu().cast(), self.staged.gpu().cast(), bytes);
        cmd.barrier(Stages::TRANSFER, Stages::COMPUTE, Hazards::empty());
    }

    /// Records air at rest around the ground.
    fn rest(&self, cmd: &mut CommandList<'_>, root: GpuPtr<Root>) {
        cmd.dispatch(&self.kernels.levels, root, [1, 1, 1]);
        cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        cmd.dispatch(
            &self.kernels.openings,
            root,
            [FLOW_CELLS / 8, FLOW_CELLS / 8, 1],
        );
        cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    }

    /// Records the steps toward `clock`, up to [`AT_ONCE`], and what the clouds see of the flow then.
    /// `roots` are where [`roots`](Self::roots) for the same clock now lie.
    pub(crate) fn record(&mut self, cmd: &mut CommandList<'_>, clock: f64, roots: &[GpuPtr<Root>]) {
        let n = FLOW_CELLS;
        let columns = [n / 8, n / 8, 1];
        let cells = [n / 4, n / 4, FLOW_LEVELS / 4];
        let wait = |cmd: &mut CommandList<'_>| {
            cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
        };
        let (from_rest, steps) = self.next(clock);
        let [rest, within, each @ .., after] = roots else {
            unreachable!("roots for the kernels around the steps");
        };
        self.begin(cmd);
        if from_rest {
            self.rest(cmd, *rest);
        }
        let k = &self.kernels;
        for root in each {
            cmd.dispatch(&k.stir, *root, cells);
            wait(cmd);
            cmd.dispatch(&k.advect, *root, cells);
            wait(cmd);
            cmd.dispatch(&k.divergence, *within, cells);
            for _ in 0..SWEEPS {
                for color in &k.relax {
                    wait(cmd);
                    cmd.dispatch(color, *within, [n / 16, n / 8, 1]);
                }
            }
            wait(cmd);
            cmd.dispatch(&k.project, *within, columns);
            wait(cmd);
            cmd.dispatch(&k.carry, *root, cells);
            wait(cmd);
        }
        let at = self.at.record(cmd);
        at.now ^= each.len() & 1;
        (at.started, at.step) = (true, Some(steps.end));
        cmd.dispatch(&k.show, *after, cells);
        wait(cmd);
        let blocks = (n / FLOW_BLOCK).div_ceil(8);
        cmd.dispatch(&k.bounds, *after, [blocks, blocks, 1]);
        wait(cmd);
        cmd.dispatch(&k.merge, *after, [1, 1, 1]);
        wait(cmd);
    }
}

/// `axes` as the rows of [`CloudsGpu::ground_axes`] on a planet of `radius` m.
pub(crate) fn ground_axes(axes: [Vec3; 3], width: f64, radius: f64) -> [[f32; 4]; 3] {
    let [across, along, up] = axes;
    [
        across.extend((radius / width) as f32).to_array(),
        along.extend((1.0 / radius) as f32).to_array(),
        up.extend(0.0).to_array(),
    ]
}

impl Ground<'_> {
    /// Along the rows, along the columns, and the zenith of the middle.
    pub(crate) fn axes(&self) -> [Vec3; 3] {
        let up = self.up.as_dvec3().normalize();
        let across = self.across.as_dvec3();
        let across: DVec3 = (across - up * across.dot(up)).normalize();
        [across, across.cross(up), up].map(DVec3::as_vec3)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Air that starts to move at another moment has other eddies.
    #[test]
    fn a_clock_takes_the_same_steps_after_any_other() {
        let end = SAME_START as f64 * STEP;
        let clocks = [0.0, 9.9, 10.0, 1234.5, 5000.0, end - 0.1];
        for before in clocks.into_iter().chain([-3e4, end, end + 5.0, 1e6]) {
            for clock in clocks {
                let (mut last, mut began) = (None, 0);
                for c in [before, clock] {
                    let (rest, taken) = steps(last, c);
                    if rest {
                        began = taken.start;
                    }
                    last = Some(taken.end);
                }
                let (rest, alone) = steps(None, clock);
                assert!(rest);
                assert_eq!((began..last.unwrap()), alone, "{clock} s after {before} s");
            }
        }
    }
}
