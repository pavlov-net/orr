//! The air over a scene ([`Wind`]), which all that moves in it reads by `air.slang`'s `air_at`.
//!
//! The gusts are one pattern that the wind carries along at its own speed, as Taylor has it for
//! turbulence in a mean flow ("The Spectrum of Turbulence", 1938).

use std::f64::consts::TAU;

use bytemuck::Zeroable;
use orr_gpu::GpuPtr;
use orr_math::{DVec2, DVec3, UVec2, Vec2, Vec3Swizzles};

use crate::shaders::air::{AIR_CYCLE, GUST_WAVES};
use crate::shaders::types::{AirGpu, GustGpu};
use crate::time::FrameTime;

/// The wind over a scene ([`SceneWriter::set_wind`](crate::SceneWriter::set_wind)).
///
/// Everything in the scene that moves in the air reads this one wind: copies whose joints sway
/// ([`SceneCompute::sway`](crate::SceneCompute::sway)), and whatever kernels move by
/// `SceneRoot.air`. The default is still air.
#[derive(Clone, Copy, Debug)]
pub struct Wind {
    /// m/s along world x and z: 5 m/s is a gentle breeze, 15 m/s a near gale. What moves in the
    /// wind takes a new one at once, so change it over seconds, as weather does.
    pub velocity: Vec2,
    /// How far gusts swell and slacken the wind at the most, as a share of it, 0 to 1. They travel
    /// at `velocity`.
    pub gustiness: f32,
    /// The wind by place, which stands in for `velocity`. `velocity` still carries the gusts, which
    /// swell and slacken this wind too.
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
    /// m/s along world x and z, cell rows along x one after another along z. Read until the frame
    /// after the last that had this field completes: motion vectors take the frame before's wind.
    pub cells: GpuPtr<[f32; 2]>,
    /// Cells along x and z, each at least 1.
    pub size: UVec2,
    /// The world position of the corner of cell (0, 0) with the least x and z; its height is
    /// ignored.
    pub corner: DVec3,
    /// The edge of a cell, m.
    pub cell: f32,
}

/// Per wave of the gusts, m from crest to crest and the radians its direction turns from x to z.
/// No two lengths are in a simple ratio and the directions fan out by the golden angle, so the
/// pattern does not visibly repeat.
const WAVES: [(f64, f64); GUST_WAVES as usize] =
    [(97.0, 0.0), (53.0, 2.4), (29.0, 4.8), (16.0, 7.2)];

/// rad/s: how fast trees swing by themselves. Gusts that pass a place quicker move them less.
const TREES_SWING: f64 = 2.0;

/// A scene's air in one frame.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Air {
    pub(crate) wind: Wind,
    /// m the wind has carried the gusts along x and z.
    carried: DVec2,
    time: FrameTime,
}

impl Air {
    /// The air as kernels read it, in a space about the world point `origin`.
    pub(crate) fn about(&self, origin: DVec3) -> AirGpu {
        self.felt(origin, |_| (1.0, 0.0))
    }

    /// The air as trees follow it, each a critically damped spring that the gusts push.
    pub(crate) fn followed(&self, origin: DVec3) -> AirGpu {
        self.felt(origin, |rate| {
            let r = rate / TREES_SWING;
            (1.0 / (1.0 + r * r), 2.0 * r.atan())
        })
    }

    /// The air about `origin` as something feels it that answers a gust passing at some rad/s by a
    /// share of its swing and a lag, `answer`'s.
    fn felt(&self, origin: DVec3, answer: impl Fn(f64) -> (f64, f64)) -> AirGpu {
        let wind = &self.wind;
        // The velocities of eddies go with the cube root of their sizes (Kolmogorov 1941).
        let total: f64 = WAVES.iter().map(|w| w.0.cbrt()).sum();
        let mut air = AirGpu {
            gusts: WAVES.map(|(length, heading)| {
                let across = DVec2::from_angle(heading) * (TAU / length);
                let (share, lag) = answer(across.dot(wind.velocity.as_dvec2()));
                let phase = across.dot(origin.xz() - self.carried) + lag;
                GustGpu {
                    across: across.as_vec2().to_array(),
                    phase: phase.rem_euclid(TAU) as f32,
                    swing: (f64::from(wind.gustiness) * share * length.cbrt() / total) as f32,
                }
            }),
            velocity: wind.velocity.to_array(),
            clock: self.time.phase(f64::from(AIR_CYCLE)),
            ..AirGpu::zeroed()
        };
        if let Some(field) = &wind.field {
            air.field = field.cells;
            air.corner = (field.corner - origin).xz().as_vec2().to_array();
            air.size = field.size.to_array();
            air.cell = field.cell;
        }
        air
    }

    /// The air of the frame at `time`, after this one's.
    pub(crate) fn after(mut self, time: FrameTime) -> Self {
        self.carried += self.wind.velocity.as_dvec2() * f64::from(time.delta);
        self.time = time;
        self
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
    fn phases(air: &AirGpu, origin: DVec3, at: DVec3) -> [f64; GUST_WAVES as usize] {
        let p = (at - origin).xz();
        air.gusts
            .map(|g| f64::from(g.phase) + p.dot(Vec2::from(g.across).as_dvec2()))
    }

    fn frame(delta: f32) -> FrameTime {
        FrameTime {
            absolute: 0.0,
            delta,
        }
    }

    /// Far from the world's zero the gusts are the same from any origin, travel at the wind's
    /// velocity and stay where they are as the wind turns.
    #[test]
    fn gusts_travel_with_the_wind() {
        let point = DVec3::new(2.0e7 + 3.0, 80.0, -1.5e7 + 40.0);
        let [here, there] = [point + DVec3::X * 60.0, point - DVec3::Z * 45.0];
        let mut air = Air::default();
        air.wind.velocity = Vec2::new(6.0, 8.0);
        air = air.after(frame(1.0e6));
        let first = phases(&air.about(here), here, point);
        let same = |found: [f64; GUST_WAVES as usize]| {
            for (a, b) in first.into_iter().zip(found) {
                assert!(apart(a, b) < 1e-4, "{first:?} {found:?}");
            }
        };
        same(phases(&air.about(there), there, point));
        air.wind.velocity = Vec2::new(-5.0, 0.5);
        same(phases(&air.about(here), here, point));
        air = air.after(frame(2.0));
        let along = point + DVec3::new(-10.0, 0.0, 1.0);
        same(phases(&air.about(here), here, along));
    }

    /// Trees follow each wave as a critically damped spring stepped through it does.
    #[test]
    fn trees_follow_gusts_as_a_spring() {
        let mut air = Air::default();
        air.wind.velocity = Vec2::new(4.0, 3.0);
        air.wind.gustiness = 1.0;
        let wave = |air: AirGpu, i: usize| {
            f64::from(air.gusts[i].swing) * f64::from(air.gusts[i].phase).sin()
        };
        let mut spring = [[0.0f64; 2]; GUST_WAVES as usize];
        let delta = 1.0 / 512.0;
        for _ in 0..512 * 12 {
            air = air.after(frame(delta));
            let pushed = air.about(DVec3::ZERO);
            for (i, [x, v]) in spring.iter_mut().enumerate() {
                let pull = TREES_SWING * TREES_SWING * (wave(pushed, i) - *x);
                *v += (pull - 2.0 * TREES_SWING * *v) * f64::from(delta);
                *x += *v * f64::from(delta);
            }
        }
        let followed = air.followed(DVec3::ZERO);
        for (i, [x, _]) in spring.into_iter().enumerate() {
            let swing = f64::from(air.about(DVec3::ZERO).gusts[i].swing);
            let off = (wave(followed, i) - x).abs();
            assert!(off < 0.01 * swing, "wave {i} is {off} off of {swing}");
        }
    }
}
