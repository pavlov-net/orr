//! The air over a scene ([`Wind`]), which all that moves in it reads by `air.slang`'s `air_at`.
//!
//! The gusts are one pattern that the wind carries along at its own speed, as Taylor has it for
//! turbulence in a mean flow ("The Spectrum of Turbulence", 1938). Where the wind differs by place it
//! would tear the pattern ever further apart, so there two drifts of each wave take turns, each setting
//! out anew while only the other shows, as Max and Becker have it for textures ("Flow Visualization
//! Using Moving Textures", 1995). How far each has gone by then adds up per cell of the wind's field
//! (`gusts.slang`), so the gusts go on from where they are as the wind changes.

use std::f64::consts::TAU;

use bytemuck::Zeroable;
use orr_gpu::{Allocation, Device, GpuPtr, MemoryKind};
use orr_math::{DVec2, DVec3, UVec2, Vec2, Vec3Swizzles};

use crate::Result;
use crate::shaders::air::TREES_LAG;
use crate::shaders::gusts;
use crate::shaders::types::{AirCellGpu, AirGpu};

/// The wind over a scene ([`SceneWriter::set_wind`](crate::SceneWriter::set_wind)).
///
/// Everything in the scene that moves in the air reads this one wind: copies whose joints sway
/// ([`SceneCompute::sway`](crate::SceneCompute::sway)), and whatever kernels move by
/// `SceneRoot.air`. The default is still air.
#[derive(Clone, Copy, Debug)]
pub struct Wind {
    /// m/s along world x and z, 10 m above the ground, as weather reports give it: 5 m/s is a
    /// gentle breeze, 15 m/s a near gale. Trees take up a new wind over a second or two and all else
    /// at once, so change it over seconds, as weather does.
    pub velocity: Vec2,
    /// How far gusts swell and slacken the wind at the most, as a share of it, 0 to 1. They travel
    /// with the wind.
    pub gustiness: f32,
    /// The wind by place, which stands in for `velocity`. The gusts keep their shape best where
    /// `velocity` is near this wind's mean.
    pub field: Option<WindField>,
}

impl Default for Wind {
    fn default() -> Self {
        Self {
            velocity: Vec2::ZERO,
            gustiness: 0.5,
            field: None,
        }
    }
}

/// The wind over a rectangle of the ground, a velocity per cell. Between the centers of cells it
/// goes from one to the other, and past the rectangle it is as at the edge.
#[derive(Clone, Copy, Debug)]
pub struct WindField {
    /// m/s along world x and z, 10 m above the ground, cell rows along x one after another along z.
    /// They hold the wind before [`Frame::update_scenes`](crate::Frame::update_scenes), so a kernel
    /// that runs in it writes those of a later frame. Read until the scene's next update after the
    /// last with this field completes: motion vectors take the wind of the update before.
    pub cells: GpuPtr<[f32; 2]>,
    /// Cells along x and z, each at least 1.
    pub size: UVec2,
    /// The world position of the corner of cell (0, 0) with the least x and z; its height is
    /// ignored.
    pub corner: DVec3,
    /// The edge of a cell, m.
    pub cell: f32,
    /// The shortest gusts the cells hold themselves, m from crest to crest: only shorter ones swell
    /// and slacken this wind. `f32::INFINITY` where the cells hold none.
    pub gusts: f32,
}

/// Per wave of the gusts, m from crest to crest and the radians its direction turns from x to z.
/// No two lengths are in a simple ratio and the directions fan out by the golden angle, so the
/// pattern does not visibly repeat.
const WAVES: [(f64, f64); 4] = [(97.0, 0.0), (53.0, 2.4), (29.0, 4.8), (16.0, 7.2)];

/// s a drift of the gusts lasts: a longer one tears them further where the wind differs by place, and
/// a shorter one shows them fade.
const DRIFT: f64 = 16.0;

/// What a field's wind has done by place (`AirCellGpu`).
#[derive(Clone, Copy, Debug)]
struct Cells {
    cells: GpuPtr<AirCellGpu>,
    /// Which of the scene's [`HeldCells`] these are.
    slot: usize,
    /// The field they lie as.
    field: WindField,
    /// s until every drift has set out anew since the wind last had a field.
    left: f32,
}

/// What holds an update's [`Cells`] and those of the one before, by turns.
pub(crate) type HeldCells = [Option<Allocation<AirCellGpu>>; 2];

/// A scene's air at its last update, and the wind since.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Air {
    pub(crate) wind: Wind,
    /// m the wind has carried the gusts along x and z.
    carried: DVec2,
    /// s since the first wave's first drift set out, below [`DRIFT`].
    drifted: f64,
    /// s since that update.
    since: f32,
    /// The wind as trees take it up where it has no field, m/s, and its change, m/s per s; none before
    /// the first update.
    trees: Option<[Vec2; 2]>,
    cells: Option<Cells>,
}

impl Air {
    /// The air as kernels read it, in a space about the world point `origin`.
    pub(crate) fn about(&self, origin: DVec3) -> AirGpu {
        let wind = &self.wind;
        // The velocities of eddies go with the cube root of their sizes (Kolmogorov 1941).
        let total: f64 = WAVES.iter().map(|w| w.0.cbrt()).sum();
        let held = f64::from(wind.field.map_or(f32::INFINITY, |f| f.gusts));
        let across = WAVES.map(|(length, heading)| DVec2::from_angle(heading) * (TAU / length));
        let [trees, change] = self.trees.unwrap_or([wind.velocity, Vec2::ZERO]);
        let mut air = AirGpu {
            across_x: across.map(|a| a.x as f32),
            across_z: across.map(|a| a.y as f32),
            phase: across.map(|a| a.dot(origin.xz() - self.carried).rem_euclid(TAU) as f32),
            swing: WAVES.map(|(length, _)| {
                let gustiness = if length < held { wind.gustiness } else { 0.0 };
                (f64::from(gustiness) * length.cbrt() / total) as f32
            }),
            second: self
                .drifts()
                .map(|since| (2.0 * since / DRIFT as f32 - 1.0).abs()),
            velocity: wind.velocity.to_array(),
            trees: trees.to_array(),
            change: change.to_array(),
            ..AirGpu::zeroed()
        };
        if let Some(field) = wind.field.or_else(|| self.cells.map(|l| l.field)) {
            air.corner = (field.corner - origin).xz().as_vec2().to_array();
            air.size = field.size.to_array();
            air.cell = field.cell;
        }
        air.field = wind.field.map_or(GpuPtr::NULL, |f| f.cells);
        air.cells = self.cells.map_or(GpuPtr::NULL, |l| l.cells);
        air
    }

    /// Per wave, s since its first drift set out. They set out one after another, so that the waves
    /// don't all fade at once.
    fn drifts(&self) -> [f32; 4] {
        [0.0, 0.25, 0.5, 0.75].map(|turn| ((self.drifted + 0.5 * turn * DRIFT) % DRIFT) as f32)
    }

    /// The air at an update of the scene now, which `held` has cells for. `gusts.slang` fills them.
    pub(crate) fn updated(&self, device: &Device, held: &mut HeldCells) -> Result<Self> {
        let (field, left) = match (self.wind.field, self.cells) {
            (Some(field), _) => (field, DRIFT as f32),
            (None, Some(last)) if last.left > 0.0 => (last.field, last.left - self.since),
            (None, last) => {
                // The motion vectors of this update still read the last one's.
                if last.is_none() {
                    *held = HeldCells::default();
                }
                return Ok(self.passed());
            }
        };
        let count = u64::from(field.size.element_product());
        let slot = self.cells.map_or(0, |last| 1 - last.slot);
        let cells = match &held[slot] {
            Some(cells) if cells.len() >= count => cells.gpu(),
            _ => held[slot]
                .insert(device.gpu_malloc(MemoryKind::DeviceLocal, count, "air cells")?)
                .gpu(),
        };
        Ok(Self {
            cells: Some(Cells {
                cells,
                slot,
                field,
                left,
            }),
            ..self.passed()
        })
    }

    /// The air at an update of the scene now, where only `velocity` carries the gusts.
    fn passed(&self) -> Self {
        let since = f64::from(self.since);
        // As `gusts.slang` steps the springs of the cells.
        let push = self.wind.velocity;
        let trees = self.trees.map_or([push, Vec2::ZERO], |[at, change]| {
            let t = self.since / TREES_LAG;
            let off = at - push;
            let drift = change * TREES_LAG + off;
            let decay = (-t).exp();
            [
                push + (off + drift * t) * decay,
                (change - drift * (t / TREES_LAG)) * decay,
            ]
        });
        Self {
            carried: self.carried + self.wind.velocity.as_dvec2() * since,
            drifted: (self.drifted + since).rem_euclid(DRIFT),
            since: 0.0,
            trees: Some(trees),
            cells: None,
            ..*self
        }
    }

    /// How `gusts.slang` fills the cells of this update, whose air is at `air`, from the last one,
    /// `last`, whose air is at `before`.
    pub(crate) fn carry(
        &self,
        air: GpuPtr<AirGpu>,
        last: &Self,
        before: Option<GpuPtr<AirGpu>>,
    ) -> gusts::Root {
        gusts::Root {
            air,
            before: before.unwrap_or(GpuPtr::NULL),
            since: self.drifts(),
            elapsed: last.since,
            drift: DRIFT as f32,
            _pad0: 0,
            _pad1: 0,
        }
    }

    /// How many cells there are; 0: none.
    pub(crate) fn cell_count(&self) -> u32 {
        self.cells.map_or(0, |l| l.field.size.element_product())
    }

    /// The air goes on for `delta` s.
    pub(crate) fn wait(&mut self, delta: f32) {
        self.since += delta;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Radians from one phase to another, around the circle.
    fn apart(a: f64, b: f64) -> f64 {
        let d = (a - b).rem_euclid(TAU);
        d.min(TAU - d)
    }

    /// The phases of the gusts of `air` at the world point `at`, read about `origin`.
    fn phases(air: &AirGpu, origin: DVec3, at: DVec3) -> [f64; 4] {
        let p = (at - origin).xz();
        std::array::from_fn(|i| {
            let [x, z, phase] = [air.across_x, air.across_z, air.phase].map(|a| f64::from(a[i]));
            phase + p.x * x + p.y * z
        })
    }

    /// Far from the world's zero the gusts are the same from any origin, travel at the wind's
    /// velocity and stay where they are as the wind turns.
    #[test]
    fn gusts_travel_with_the_wind() {
        let point = DVec3::new(2.0e7 + 3.0, 80.0, -1.5e7 + 40.0);
        let [here, there] = [point + DVec3::X * 60.0, point - DVec3::Z * 45.0];
        let mut air = Air::default();
        air.wind.velocity = Vec2::new(6.0, 8.0);
        air.wait(1.0e6);
        air = air.passed();
        let first = phases(&air.about(here), here, point);
        let same = |found: [f64; 4]| {
            for (a, b) in first.into_iter().zip(found) {
                assert!(apart(a, b) < 1e-4, "{first:?} {found:?}");
            }
        };
        same(phases(&air.about(there), there, point));
        air.wind.velocity = Vec2::new(-5.0, 0.5);
        same(phases(&air.about(here), here, point));
        air.wait(2.0);
        air = air.passed();
        let along = point + DVec3::new(-10.0, 0.0, 1.0);
        same(phases(&air.about(here), here, along));
    }
}
