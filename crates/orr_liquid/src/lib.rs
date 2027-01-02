//! Liquids on orr, simulated on the GPU: water that pours into a glass, sloshes in it and fizzes.
//!
//! A [`Liquid`] is particles that a grid keeps incompressible (PIC/FLIP), in the space of its glass
//! ([`Cavity`]). Each frame [`Liquid::advance`] moves it, and [`Liquid::emit`] and
//! [`Liquid::emit_bubbles`] write its surface and its bubbles into two producers, which
//! [`Liquid::desc`] and [`Liquid::bubble_desc`] describe. All of them record into the
//! [`SceneCompute`] that [`orr::Frame::update_scenes`] hands out.
//!
//! The liquid and its glass meet in one surface: give the glass's material a higher
//! [`priority`](orr::pack::material::Material::priority) than the liquid's, and the bubbles' gas one
//! in between, so that each holds where it overlaps the next. A moving glass is the caller's to
//! place. The liquid feels it by the gravity it is given, less the glass's acceleration.
//!
//! Only thin liquids flow right: viscosity slows a liquid along its glass, but not yet within itself,
//! so honey would splash like water.

use orr::Renderer;
use orr::gpu::{Allocation, GpuPtr, Hazards, MemoryKind, SpecData, Stages};
use orr::math::Vec3;
use orr::scene::{
    ClusterTopology, MaterialId, Opacity, PipelineId, ProducerDesc, ProducerId, ProducerUpdate,
    SceneCompute, TransformGroupId,
};
use orr_shaders::ShaderModule;

use crate::shaders::grid::{
    MAX_LEVELS, SOLVE_COUNT, SPACING, SPHERE_RINGS, SPHERE_SEGMENTS, SPHERE_VERTICES,
};
use crate::shaders::particles::SUMS_LOW;
use crate::shaders::pressure::{BOTTOM, DOT_CELLS, STAGE_ALPHA, STAGE_BETA, STAGE_START};
use crate::shaders::types::{Bubble, Liquid as Record, LiquidLevel};
use crate::shaders::{bubbles, mesh, particles, pressure, surface};

/// Generated kernel modules and the Rust types of the crate's Slang structs.
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}

/// Cells that each grid's sides are a multiple of, at least, so that it halves often.
const SIDE: u32 = 16;
/// The pressure's iterations each step, and sweeps before and after each coarser level.
const ITERATIONS: u32 = 5;
const SWEEPS: u32 = 2;
/// The longest step is the time in which liquid at this speed crosses a cell, m/s.
const STEP_SPEED: f32 = 0.9;
/// Frames whose triangles are kept, as more than one may be in flight.
const FRAMES: u32 = 4;

/// The inside of a glass: a cylinder of `radius` m, `rim` m high from its floor, which meets the
/// wall in a round of `floor_radius` m.
#[derive(Clone, Copy, Debug)]
pub struct Cavity {
    /// Of the cylinder, m.
    pub radius: f32,
    /// Of the round between the wall and the floor, m.
    pub floor_radius: f32,
    /// How high the wall ends over the floor, m.
    pub rim: f32,
    /// How thick the glass is where it is thinnest, m. The liquid's surface reaches into it by up to
    /// half of that.
    pub wall: f32,
}

/// What a liquid is made of.
#[derive(Clone, Copy, Debug)]
pub struct Fluid {
    /// kg/m³.
    pub density: f32,
    /// Dynamic, Pa s. It slows the liquid along the glass, and not yet within itself.
    pub viscosity: f32,
    /// Of its surface against air, N/m.
    pub surface_tension: f32,
}

impl Fluid {
    /// Water at 20 °C.
    pub const WATER: Self = Self {
        density: 998.0,
        viscosity: 1.0e-3,
        surface_tension: 0.0728,
    };
}

/// A liquid and the room it gets.
#[derive(Clone, Copy, Debug)]
pub struct LiquidDesc {
    /// The liquid itself.
    pub fluid: Fluid,
    /// The glass that holds it.
    pub cavity: Cavity,
    /// How high over the glass's floor it may splash, m. Above the rim it stays over the glass.
    pub height: f32,
    /// The most liquid there can be, m³.
    pub volume: f32,
    /// How wide the grid's cells are, m. A step's time grows as they shrink, by their count.
    pub cell: f32,
    /// The most bubbles at once.
    pub bubbles: u32,
}

/// What moves the liquid at a moment.
#[derive(Clone, Copy, Debug)]
pub struct Forces {
    /// Gravity less the glass's acceleration, m/s².
    pub gravity: Vec3,
    /// What pours in.
    pub stream: Option<Stream>,
}

/// Liquid that falls into the glass: round, from `from`, `radius` m thick, at `velocity` m/s.
#[derive(Clone, Copy, Debug)]
pub struct Stream {
    /// The middle of its end, in the glass's space, m. One above [`LiquidDesc::height`] comes in
    /// where its straight way meets the top of the grid.
    pub from: Vec3,
    /// How thick it is there, m.
    pub radius: f32,
    /// How fast it falls there, m/s.
    pub velocity: Vec3,
}

struct Kernels {
    measure_glass: PipelineId,
    close_glass: PipelineId,
    pour: PipelineId,
    /// The particles' order by cell, pass by pass.
    sort: [PipelineId; 8],
    to_grid: PipelineId,
    average: PipelineId,
    extend: PipelineId,
    pull: PipelineId,
    move_: PipelineId,
    find: PipelineId,
    distance: PipelineId,
    wall: PipelineId,
    curve: PipelineId,
    build: PipelineId,
    coarsen: PipelineId,
    relax: PipelineId,
    restrict: PipelineId,
    prolong: PipelineId,
    bottom: PipelineId,
    multiply: PipelineId,
    multiply_sum: PipelineId,
    combine: PipelineId,
    advance: PipelineId,
    turn: PipelineId,
    push: PipelineId,
    begin: PipelineId,
    refine: PipelineId,
    mesh_smooth: PipelineId,
    mesh_wall: PipelineId,
    emit: PipelineId,
    live: PipelineId,
    emit_bubbles: PipelineId,
}

impl Kernels {
    fn new(renderer: &mut Renderer) -> orr::Result<Self> {
        let mut of = |module: &'static ShaderModule, entry| {
            renderer.compute_pipeline(module, entry, SpecData::default())
        };
        let p = &particles::MODULE;
        let s = &surface::MODULE;
        let q = &pressure::MODULE;
        let m = &mesh::MODULE;
        let b = &bubbles::MODULE;
        Ok(Self {
            measure_glass: of(p, "measure_glass")?,
            close_glass: of(p, "close_glass")?,
            pour: of(p, "pour")?,
            sort: [
                of(p, "clear")?,
                of(p, "count")?,
                of(p, "sum_low")?,
                of(p, "sum_high")?,
                of(p, "scan_high")?,
                of(p, "scan_low")?,
                of(p, "scan_cells")?,
                of(p, "sort")?,
            ],
            to_grid: of(p, "to_grid")?,
            average: of(p, "average")?,
            extend: of(p, "extend")?,
            pull: of(p, "pull")?,
            move_: of(p, "move")?,
            find: of(s, "find")?,
            distance: of(s, "distance")?,
            wall: of(s, "wall")?,
            curve: of(s, "curve")?,
            build: of(q, "build")?,
            coarsen: of(q, "coarsen")?,
            relax: of(q, "relax")?,
            restrict: of(q, "restrict")?,
            prolong: of(q, "prolong")?,
            bottom: of(q, "bottom")?,
            multiply: of(q, "multiply")?,
            multiply_sum: of(q, "multiply_sum")?,
            combine: of(q, "combine")?,
            advance: of(q, "advance")?,
            turn: of(q, "turn")?,
            push: of(q, "push")?,
            begin: of(m, "begin")?,
            refine: of(m, "refine")?,
            mesh_smooth: of(m, "smooth")?,
            mesh_wall: of(m, "wall")?,
            emit: of(m, "emit")?,
            live: of(b, "live")?,
            emit_bubbles: of(b, "emit")?,
        })
    }
}

/// Workgroups of 4 x 4 x 4 threads over `cells`.
fn cubes(cells: [u32; 3]) -> [u32; 3] {
    cells.map(|n| n.div_ceil(4))
}

/// Workgroups of 256 threads over `n` items, in rows of 64.
fn rows(n: u32) -> [u32; 3] {
    let groups = n.div_ceil(256);
    [groups.min(64), groups.div_ceil(64), 1]
}

/// The most triangles of `clusters` blocks of samples.
fn max_triangles(clusters: u32) -> u32 {
    48 * clusters
}

/// A liquid, in the space of its glass: y up from the middle of its floor.
pub struct Liquid {
    kernels: Kernels,
    fluid: Fluid,
    record: Record,
    level_count: usize,
    capacity: u32,
    max_clusters: u32,
    triangles: Allocation<u8>,
    triangle_count: Allocation<u32>,
    _memory: Allocation<u8>,
    measured: bool,
    /// Particles that the stream owes, below 1.
    owed: f32,
    frame: u32,
}

impl Liquid {
    /// An empty glass.
    pub fn new(renderer: &mut Renderer, desc: &LiquidDesc) -> orr::Result<Self> {
        let LiquidDesc {
            fluid,
            cavity,
            height,
            volume,
            cell,
            bubbles,
        } = *desc;
        let counts = [2.0 * (cavity.radius + 2.5 * cell), height + 3.0 * cell]
            .map(|length| (length / cell - 0.01).ceil() as u32);
        let [wide, high] = counts;
        // Twice the blocks of samples that the surface of a full glass meets, for splashes.
        let max_clusters = wide * (wide + 2 * high);
        // Of sides that halve evenly down to a level small enough for `bottom`.
        let mut side = SIDE;
        let (cells, cell_count) = loop {
            let [across, up] = counts.map(|n| n.next_multiple_of(side));
            let count = across * up * across;
            if count / side.pow(3) <= BOTTOM {
                break ([across, up, across], count);
            }
            side *= 2;
        };
        let across = cells[0];
        let count_of = |v: LiquidLevel| v.cells.iter().product::<u32>();
        let mut levels = [LiquidLevel { cells, first: 0 }; MAX_LEVELS as usize];
        let mut last = 0;
        while count_of(levels[last]) > BOTTOM {
            let above = levels[last];
            last += 1;
            levels[last] = LiquidLevel {
                cells: above.cells.map(|n| n / 2),
                first: above.first + count_of(above),
            };
        }
        let level_cells = levels[last].first + count_of(levels[last]);
        let capacity = (volume / (SPACING * cell).powi(3)).ceil() as u32;

        // The arrays, one after another.
        let mut bytes = 0u64;
        let mut room = |count: u32, size: u64| {
            let at = bytes;
            bytes = (at + u64::from(count) * size).next_multiple_of(256);
            at
        };
        let (cell_n, n) = (cell_count, capacity);
        let [
            positions,
            velocities,
            sorted_positions,
            sorted_velocities,
            ranks,
            counts,
            starts,
            sums,
            momenta,
            faces,
            old_faces,
            open,
            surface,
            scratch,
            near,
            links,
            x,
            b,
            search,
            dots,
            solve,
            fine,
            gas,
        ] = [
            room(n, 12),
            room(n, 12),
            room(n, 12),
            room(n, 12),
            room(n, 4),
            room(cell_n, 4),
            room(cell_n + 1, 4),
            room(SUMS_LOW + cell_n / 64 + 1, 4),
            room(cell_n, 24),
            room(cell_n, 16),
            room(cell_n, 16),
            room(cell_n, 16),
            room(cell_n, 4),
            room(cell_n, 16),
            room(cell_n, 4),
            room(level_cells, 16),
            room(level_cells, 4),
            room(level_cells, 4),
            room(cell_n, 16),
            room(cell_n / DOT_CELLS + 1, 8),
            room(SOLVE_COUNT, 4),
            room(cell_n, 64),
            room(bubbles, size_of::<Bubble>() as u64),
        ];
        let kernels = Kernels::new(renderer)?;
        let gpu = renderer.device();
        let memory = gpu.gpu_malloc::<u8>(MemoryKind::DeviceLocal, bytes, "liquid")?;
        let base = memory.gpu();
        fn place<T>(base: GpuPtr<u8>, at: u64) -> GpuPtr<T> {
            base.offset(at).cast()
        }
        // That of Stokes's layer, in which the liquid by a wall lags, at the pace of the first slosh.
        let pace = (1.8412 * 9.81 / cavity.radius).sqrt();
        let drag = (fluid.viscosity / fluid.density * pace).sqrt();
        let record = Record {
            positions: place(base, positions),
            velocities: place(base, velocities),
            sorted_positions: place(base, sorted_positions),
            sorted_velocities: place(base, sorted_velocities),
            ranks: place(base, ranks),
            counts: place(base, counts),
            starts: place(base, starts),
            sums: place(base, sums),
            momenta: place(base, momenta),
            faces: place(base, faces),
            old_faces: place(base, old_faces),
            open: place(base, open),
            surface: place(base, surface),
            scratch: place(base, scratch),
            near: place(base, near),
            links: place(base, links),
            x: place(base, x),
            b: place(base, b),
            search: place(base, search),
            dots: place(base, dots),
            solve: place(base, solve),
            fine: place(base, fine),
            bubbles: place(base, gas),
            cells,
            cell_count,
            origin: [
                -0.5 * across as f32 * cell,
                -3.0 * cell,
                -0.5 * across as f32 * cell,
            ],
            cell,
            particles: 0,
            wall: cavity.wall,
            step: 0.0,
            gravity: [0.0; 3],
            drag,
            radius: cavity.radius,
            floor_radius: cavity.floor_radius,
            rim: cavity.rim,
            bubble_count: bubbles,
            time: 0.0,
            levels,
        };
        Ok(Self {
            kernels,
            fluid,
            record,
            level_count: last + 1,
            capacity,
            max_clusters,
            triangles: gpu.gpu_malloc(
                MemoryKind::DeviceLocal,
                u64::from(FRAMES * max_triangles(max_clusters) * 3),
                "liquid triangles",
            )?,
            triangle_count: gpu.gpu_malloc(MemoryKind::DeviceLocal, 1, "liquid triangle count")?,
            _memory: memory,
            measured: false,
            owed: 0.0,
            frame: 0,
        })
    }

    /// Particles in the glass.
    pub fn particles(&self) -> u32 {
        self.record.particles
    }

    /// Where they are in the glass's space, m, after the last step.
    pub fn positions(&self) -> GpuPtr<[f32; 3]> {
        self.record.positions
    }

    /// Emits the bubbles into producer `id`.
    pub fn emit_bubbles(&self, c: &mut SceneCompute<'_, '_>, id: ProducerId) -> orr::Result<()> {
        if self.record.particles == 0 {
            return Ok(());
        }
        let liquid = c.put(&self.record)?;
        let producer = c.producer_entry(id).expect("the bubbles' producer is set");
        let root = bubbles::Root {
            liquid,
            scene: c.root,
            producer,
            frame: c.time.delta,
            _pad0: 0,
        };
        let groups = [self.record.bubble_count.div_ceil(64), 1, 1];
        Passes(c).pass(self.kernels.emit_bubbles, &root, groups);
        Ok(())
    }

    /// Takes all liquid out.
    pub fn empty(&mut self) {
        self.record.particles = 0;
        self.record.time = 0.0;
        self.owed = 0.0;
        self.measured = false;
    }

    /// How far over the floor the grid ends, in m.
    fn top(&self) -> f32 {
        self.record.origin[1] + self.record.cells[1] as f32 * self.record.cell
    }

    /// The entry that draws the liquid in `materials`' first.
    pub fn desc<'a>(
        &self,
        materials: &'a [MaterialId],
        transform: (TransformGroupId, u32),
    ) -> ProducerDesc<'a> {
        ProducerDesc {
            max_clusters: self.max_clusters,
            max_direct_clusters: self.max_clusters,
            max_vertices: 40 * self.max_clusters,
            update: ProducerUpdate::EveryFrame,
            materials,
            transform,
            opacity: Opacity::Dielectric,
            previous_positions: true,
            ..ProducerDesc::default()
        }
    }

    /// The entry that draws the bubbles in `materials`' first, whose priority is above the liquid's.
    pub fn bubble_desc<'a>(
        &self,
        materials: &'a [MaterialId],
        transform: (TransformGroupId, u32),
    ) -> ProducerDesc<'a> {
        ProducerDesc {
            max_clusters: self.record.bubble_count,
            max_vertices: SPHERE_VERTICES * self.record.bubble_count,
            max_direct_clusters: 0,
            topologies: &SPHERE,
            ..self.desc(materials, transform)
        }
    }

    /// Moves the liquid on by `seconds`, in as many steps as it takes, each under what `forces` gives
    /// for its start, in s from now.
    pub fn advance(
        &mut self,
        c: &mut SceneCompute<'_, '_>,
        seconds: f32,
        forces: &mut dyn FnMut(f32) -> Forces,
    ) -> orr::Result<()> {
        let steps = (seconds * STEP_SPEED / self.record.cell).ceil();
        let step = seconds / steps.max(1.0);
        for i in 0..steps as u32 {
            self.step(c, step, forces(i as f32 * step))?;
        }
        Ok(())
    }

    fn step(&mut self, c: &mut SceneCompute<'_, '_>, step: f32, forces: Forces) -> orr::Result<()> {
        let Forces { gravity, stream } = forces;
        let first = self.record.particles;
        let mut poured = 0;
        if let Some(s) = stream {
            let volume = std::f32::consts::PI * s.radius * s.radius * s.velocity.length() * step;
            self.owed += volume / (SPACING * self.record.cell).powi(3);
            poured = (self.owed as u32).min(self.capacity - first);
            self.owed = self.owed.fract();
        }
        self.record.particles += poured;
        if self.record.particles == 0 {
            return Ok(());
        }
        self.record.step = step;
        self.record.time += step;
        self.record.gravity = gravity.to_array();
        let liquid = c.put(&self.record)?;
        let k = &self.kernels;
        let record = &self.record;
        let cells = cubes(record.cells);
        let (all_cells, all) = (rows(record.cell_count), rows(record.particles));
        let base = particles::Root {
            liquid,
            first,
            count: poured,
            from: [0.0; 4],
            velocity: [0.0; 4],
        };
        let mut run = Passes(c);
        if !self.measured {
            self.measured = true;
            run.pass(k.measure_glass, &base, cells);
            run.pass(k.close_glass, &base, cells);
        }
        if let Some(s) = stream.filter(|_| poured > 0) {
            // Particles keep to the grid's inner cells.
            let above = s.from.y - (self.top() - 1.5 * record.cell);
            let from = if above > 0.0 && s.velocity.y < 0.0 {
                s.from - s.velocity * (above / s.velocity.y)
            } else {
                s.from
            };
            let root = particles::Root {
                from: from.extend(s.radius).to_array(),
                velocity: s.velocity.extend(0.0).to_array(),
                ..base
            };
            run.pass(k.pour, &root, rows(poured));
        }
        // By cell, by 64 cells and by 4096, and back.
        let blocks = |each: u32| [record.cell_count.div_ceil(64 * each), 1, 1];
        let (low, high) = (blocks(64), blocks(4096));
        let over = [all_cells, all, low, high, [1; 3], high, low, all];
        for (kernel, groups) in k.sort.into_iter().zip(over) {
            run.pass(kernel, &base, groups);
        }
        run.pass(k.to_grid, &base, all);
        run.pass(k.average, &base, cells);
        // Out to `scratch`, and back.
        let extend = |run: &mut Passes<'_, '_, '_>| {
            for first in 0..2 {
                run.pass(k.extend, &particles::Root { first, ..base }, cells);
            }
        };
        extend(&mut run);
        run.pass(k.pull, &base, cells);

        for kernel in [k.find, k.distance, k.wall, k.curve] {
            run.pass(kernel, &surface::Root { liquid, _pad0: 0 }, cells);
        }

        self.solve(&mut run, liquid);
        extend(&mut run);
        extend(&mut run);
        run.pass(k.move_, &base, all);
        let root = bubbles::Root {
            liquid,
            scene: GpuPtr::NULL,
            producer: 0,
            frame: 0.0,
            _pad0: 0,
        };
        run.pass(k.live, &root, rows(record.bubble_count));
        Ok(())
    }

    /// Finds the pressure, from that of the last step, and lets it push.
    fn solve(&self, run: &mut Passes<'_, '_, '_>, liquid: GpuPtr<Record>) {
        let k = &self.kernels;
        let Record { step, cell, .. } = self.record;
        let base = pressure::Root {
            liquid,
            level: 0,
            color: 0,
            start: 0,
            stage: 0,
            scale: step / (self.fluid.density * cell * cell),
            surface_tension: self.fluid.surface_tension,
        };
        let cells = cubes(self.record.cells);
        let sums = [self.record.cell_count.div_ceil(DOT_CELLS), 1, 1];
        run.pass(k.build, &base, cells);
        for (level, above) in (0..).zip(&self.levels()[1..]) {
            let root = pressure::Root { level, ..base };
            run.pass(k.coarsen, &root, cubes(above.cells));
        }
        let [start, alpha, beta] =
            [STAGE_START, STAGE_ALPHA, STAGE_BETA].map(|stage| pressure::Root { stage, ..base });
        run.pass(k.multiply, &start, cells);
        for i in 0..ITERATIONS {
            self.cycle(run, &base);
            run.pass(k.multiply_sum, &base, sums);
            run.pass(k.combine, if i == 0 { &start } else { &beta }, [1; 3]);
            run.pass(k.turn, &base, cells);
            run.pass(k.multiply, &alpha, cells);
            run.pass(k.multiply_sum, &base, sums);
            run.pass(k.combine, &alpha, [1; 3]);
            run.pass(k.advance, &base, cells);
        }
        run.pass(k.push, &base, cells);
    }

    /// One multigrid cycle, which takes the same way up as down, as conjugate gradients need.
    fn cycle(&self, run: &mut Passes<'_, '_, '_>, base: &pressure::Root) {
        let k = &self.kernels;
        let levels = self.levels();
        let last = levels.len() - 1;
        let halves = |v: &LiquidLevel| cubes([v.cells[0].div_ceil(2), v.cells[1], v.cells[2]]);
        for (i, v) in levels[..last].iter().enumerate() {
            let root = pressure::Root {
                level: i as u32,
                ..*base
            };
            for sweep in 0..SWEEPS {
                let start = u32::from(sweep == 0);
                run.pass(k.relax, &pressure::Root { start, ..root }, halves(v));
                run.pass(k.relax, &pressure::Root { color: 1, ..root }, halves(v));
            }
            run.pass(k.restrict, &root, cubes(levels[i + 1].cells));
        }
        let root = pressure::Root {
            level: last as u32,
            ..*base
        };
        run.pass(k.bottom, &root, [1; 3]);
        for (i, v) in levels[..last].iter().enumerate().rev() {
            let root = pressure::Root {
                level: i as u32,
                ..*base
            };
            run.pass(k.prolong, &root, cubes(v.cells));
            for _ in 0..SWEEPS {
                run.pass(k.relax, &pressure::Root { color: 1, ..root }, halves(v));
                run.pass(k.relax, &root, halves(v));
            }
        }
    }

    fn levels(&self) -> &[LiquidLevel] {
        &self.record.levels[..self.level_count]
    }

    /// Emits the liquid's surface into producer `id`.
    pub fn emit(&mut self, c: &mut SceneCompute<'_, '_>, id: ProducerId) -> orr::Result<()> {
        if self.record.particles == 0 {
            return Ok(());
        }
        let liquid = c.put(&self.record)?;
        let producer = c.producer_entry(id).expect("the liquid's producer is set");
        self.frame = (self.frame + 1) % FRAMES;
        let max_triangles = max_triangles(self.max_clusters);
        let triangles = u64::from(self.frame * max_triangles * 3);
        let root = mesh::Root {
            liquid,
            scene: c.root,
            triangles: self.triangles.gpu().offset(triangles),
            triangle_count: self.triangle_count.gpu(),
            producer,
            max_triangles,
            back: 0,
            frame: c.time.delta,
        };
        let k = &self.kernels;
        let samples = self.record.cells.map(|n| 2 * n);
        let blocks: u32 = samples.iter().map(|n| n / 4).product();
        let mut run = Passes(c);
        run.pass(k.begin, &root, [1; 3]);
        run.pass(k.refine, &root, cubes(samples));
        for (kernel, back) in [
            (k.mesh_wall, 0),
            (k.mesh_smooth, 1),
            (k.mesh_smooth, 0),
            (k.mesh_wall, 1),
        ] {
            run.pass(kernel, &mesh::Root { back, ..root }, cubes(samples));
        }
        let groups = blocks.div_ceil(64);
        run.pass(k.emit, &root, [groups.min(256), groups.div_ceil(256), 1]);
        Ok(())
    }
}

/// The mesh of every bubble, whose vertices `bubbles.slang` places.
static SPHERE: [ClusterTopology<'static>; 1] = [ClusterTopology {
    vertex_count: SPHERE_VERTICES,
    triangles: &sphere(),
}];

const fn sphere() -> [[u8; 3]; (2 * (SPHERE_RINGS - 1) * SPHERE_SEGMENTS) as usize] {
    let (rings, n) = (SPHERE_RINGS as u8 - 1, SPHERE_SEGMENTS as u8);
    let (top, bottom) = (SPHERE_VERTICES as u8 - 2, SPHERE_VERTICES as u8 - 1);
    let mut triangles = [[0; 3]; (2 * (SPHERE_RINGS - 1) * SPHERE_SEGMENTS) as usize];
    let (mut s, mut at) = (0, 0);
    while s < n {
        let next = (s + 1) % n;
        let last = (rings - 1) * n;
        triangles[at] = [top, next, s];
        triangles[at + 1] = [last + s, last + next, bottom];
        at += 2;
        let mut low = 0;
        while low < last {
            triangles[at] = [low + s, low + next, low + n + s];
            triangles[at + 1] = [low + next, low + n + next, low + n + s];
            at += 2;
            low += n;
        }
        s += 1;
    }
    triangles
}

/// Dispatches that each see what the ones before wrote.
struct Passes<'a, 'b, 'q>(&'a mut SceneCompute<'b, 'q>);

impl Passes<'_, '_, '_> {
    fn pass<R: bytemuck::Pod>(&mut self, kernel: PipelineId, root: &R, groups: [u32; 3]) {
        let pipeline = self.0.pipeline(kernel);
        let cmd = &mut self.0.cmd;
        cmd.dispatch_inline(pipeline, root, groups);
        cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, Hazards::empty());
    }
}
