//! The air over a scene ([`Wind`]), which all that moves in it reads by `air.slang`'s `air_at`.
//!
//! The gusts are one pattern that the wind carries along at its own speed, as Taylor has it for
//! turbulence in a mean flow ("The Spectrum of Turbulence", 1938). Where the wind differs by place it
//! would tear the pattern ever further apart, so there two drifts of each wave take turns, each setting
//! out anew while only the other shows, as Max and Becker have it for textures ("Flow Visualization
//! Using Moving Textures", 1995). How far each has gone by then adds up per cell of the wind's field
//! (`gusts.slang`), so the gusts go on from where they are as the wind changes.

use std::f64::consts::TAU;
use std::ops::{Add, Mul, Sub};

use bytemuck::Zeroable;
use orr_gpu::{Allocation, Device, GpuPtr, MemoryKind};
use orr_math::{DVec2, DVec3, UVec2, Vec2, Vec3Swizzles, Vec4};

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
    /// gentle breeze, 15 m/s a near gale. Trees take up a new wind over a second or two and all
    /// else at once, so change it over seconds, as weather does.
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
    /// ignored. Move a field by whole cells, so that what trees have taken up of its wind stays
    /// exact.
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

/// What a field's wind has done by place (`AirCellGpu`), in as many cells as the field's.
#[derive(Clone, Copy, Debug)]
struct Cells {
    cells: GpuPtr<AirCellGpu>,
    /// Which of the scene's [`HeldCells`] these are.
    slot: usize,
    /// As the field's, but at whole numbers of cells from that of the last update: what they hold
    /// would blur if each update took it from between them.
    corner: DVec3,
    size: UVec2,
    cell: f32,
    /// s since the wind last had a field.
    gone: f32,
    /// Trees there have long stood in this wind.
    settled: bool,
}

impl Cells {
    /// Whether `field` lies over some of them.
    fn meet(&self, field: &WindField) -> bool {
        let extent = |size: UVec2, cell: f32| size.as_dvec2() * f64::from(cell);
        let apart = (field.corner - self.corner).xz();
        apart.cmplt(extent(self.size, self.cell)).all()
            && (-apart).cmplt(extent(field.size, field.cell)).all()
    }
}

/// What holds an update's [`Cells`] and those of the one before, by turns.
pub(crate) type HeldCells = [Option<Allocation<AirCellGpu>>; 2];

/// What trees take up of the wind: each a value and its change per s.
#[derive(Clone, Copy, Debug)]
struct Trees {
    /// The wind where it has no field, m/s.
    velocity: [Vec2; 2],
    /// `AirGpu::trees_swing`.
    swing: [Vec4; 2],
}

/// `at`, which changes by `change` per s, after `since` s as a critically damped spring that `push`
/// has pushed all along, as `gusts.slang` steps those of the cells.
fn sprung<V>([at, change]: [V; 2], push: V, since: f32) -> [V; 2]
where
    V: Copy + Add<Output = V> + Sub<Output = V> + Mul<f32, Output = V>,
{
    let t = since / TREES_LAG;
    let off = at - push;
    let drift = change * TREES_LAG + off;
    let decay = (-t).exp();
    [
        push + (off + drift * t) * decay,
        (change - drift * (t / TREES_LAG)) * decay,
    ]
}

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
    /// None before the first update.
    trees: Option<Trees>,
    cells: Option<Cells>,
}

impl Air {
    /// The air as kernels read it, in a space about the world point `origin`.
    pub(crate) fn about(&self, origin: DVec3) -> AirGpu {
        let wind = &self.wind;
        let across = WAVES.map(|(length, heading)| DVec2::from_angle(heading) * (TAU / length));
        let trees = self.trees.expect("kernels read the air of an update");
        let mut air = AirGpu {
            across_x: across.map(|a| a.x as f32),
            across_z: across.map(|a| a.y as f32),
            phase: across.map(|a| a.dot(origin.xz() - self.carried).rem_euclid(TAU) as f32),
            swing: self.swing().to_array(),
            trees_swing: trees.swing[0].to_array(),
            second: self
                .drifts()
                .map(|since| (2.0 * since / DRIFT as f32 - 1.0).abs()),
            velocity: wind.velocity.to_array(),
            trees: trees.velocity[0].to_array(),
            change: trees.velocity[1].to_array(),
            ..AirGpu::zeroed()
        };
        let about = |corner: DVec3| (corner - origin).xz().as_vec2().to_array();
        if let Some(cells) = self.cells {
            air.cells = cells.cells;
            air.cells_corner = about(cells.corner);
            air.size = cells.size.to_array();
            air.cell = cells.cell;
        }
        if let Some(field) = wind.field {
            air.field = field.cells;
            air.field_corner = about(field.corner);
        }
        air
    }

    /// `AirGpu::swing`.
    fn swing(&self) -> Vec4 {
        // The velocities of eddies go with the cube root of their sizes (Kolmogorov 1941).
        let total: f64 = WAVES.iter().map(|w| w.0.cbrt()).sum();
        let held = f64::from(self.wind.field.map_or(f32::INFINITY, |f| f.gusts));
        Vec4::from_array(WAVES.map(|(length, _)| {
            let gustiness = if length < held {
                self.wind.gustiness
            } else {
                0.0
            };
            (f64::from(gustiness) * length.cbrt() / total) as f32
        }))
    }

    /// Per wave, s since its first drift set out. They set out one after another, so that the waves
    /// don't all fade at once.
    fn drifts(&self) -> [f32; 4] {
        [0.0, 0.25, 0.5, 0.75].map(|turn| ((self.drifted + 0.5 * turn * DRIFT) % DRIFT) as f32)
    }

    /// The air at an update of the scene now, which `held` has cells for. `gusts.slang` fills them.
    pub(crate) fn updated(&self, device: &Device, held: &mut HeldCells) -> Result<Self> {
        let slot = self.cells.map_or(0, |last| 1 - last.slot);
        let mut hold = |size: UVec2| -> Result<GpuPtr<AirCellGpu>> {
            let count = u64::from(size.element_product());
            Ok(match &held[slot] {
                Some(cells) if cells.len() >= count => cells.gpu(),
                _ => held[slot]
                    .insert(device.gpu_malloc(MemoryKind::DeviceLocal, count, "air cells")?)
                    .gpu(),
            })
        };
        let cells = match (self.wind.field, self.cells) {
            (Some(field), last) => {
                let near = last.filter(|l| l.meet(&field));
                let cell = f64::from(field.cell);
                Cells {
                    cells: hold(field.size)?,
                    slot,
                    corner: near
                        .filter(|l| l.cell == field.cell)
                        .map_or(field.corner, |l| {
                            l.corner + ((field.corner - l.corner) / cell).round() * cell
                        }),
                    size: field.size,
                    cell: field.cell,
                    gone: 0.0,
                    // Trees outside the last field felt the wind at its edge, which says nothing of
                    // the wind that blew there.
                    settled: self.trees.is_none()
                        || last.is_some_and(|l| l.gone == 0.0 && near.is_none()),
                }
            }
            (None, Some(last)) if last.gone < DRIFT as f32 => Cells {
                cells: hold(last.size)?,
                slot,
                gone: last.gone + self.since,
                settled: false,
                ..last
            },
            (None, last) => {
                // The motion vectors of this update still read the last one's.
                if last.is_none() {
                    *held = HeldCells::default();
                }
                return Ok(self.passed());
            }
        };
        Ok(Self {
            cells: Some(cells),
            ..self.passed()
        })
    }

    /// The air at an update of the scene now, where only `velocity` carries the gusts.
    fn passed(&self) -> Self {
        let since = f64::from(self.since);
        let (velocity, swing) = (self.wind.velocity, self.swing());
        let trees = self.trees.map_or(
            Trees {
                velocity: [velocity, Vec2::ZERO],
                swing: [swing, Vec4::ZERO],
            },
            |trees| Trees {
                velocity: sprung(trees.velocity, velocity, self.since),
                swing: sprung(trees.swing, swing, self.since),
            },
        );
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
            settled: u32::from(self.cells.is_some_and(|c| c.settled)),
            _pad0: 0,
        }
    }

    /// How many cells there are; 0: none.
    pub(crate) fn cell_count(&self) -> u32 {
        self.cells.map_or(0, |c| c.size.element_product())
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
