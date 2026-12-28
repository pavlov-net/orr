//! The air over a scene ([`Wind`]), which all that moves in it reads by `air.slang`'s `air_at`.
//!
//! The gusts are one pattern that the wind carries along at its own speed, as Taylor has it for
//! turbulence in a mean flow ("The Spectrum of Turbulence", 1938). Where the wind differs by place it
//! would tear the pattern ever further apart, so there two drifts of it take turns, each setting out
//! anew while only the other shows, as Max and Becker have it for textures ("Flow Visualization Using
//! Moving Textures", 1995).

use std::f64::consts::TAU;

use bytemuck::Zeroable;
use orr_gpu::GpuPtr;
use orr_math::{DVec2, DVec3, UVec2, Vec2, Vec3Swizzles};

use crate::shaders::air::GUST_WAVES;
use crate::shaders::types::{AirGpu, GustGpu};

/// The wind over a scene ([`SceneWriter::set_wind`](crate::SceneWriter::set_wind)).
///
/// Everything in the scene that moves in the air reads this one wind: copies whose joints sway
/// ([`SceneCompute::sway`](crate::SceneCompute::sway)), and whatever kernels move by
/// `SceneRoot.air`. The default is still air.
#[derive(Clone, Copy, Debug)]
pub struct Wind {
    /// m/s along world x and z, 10 m above the ground, as weather reports give it: 5 m/s is a
    /// gentle breeze, 15 m/s a near gale. What moves in the wind takes a new one at once, so change
    /// it over seconds, as weather does.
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
    /// Read until the scene's next update after the last with this field completes: motion vectors
    /// take the wind of the update before.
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
const WAVES: [(f64, f64); GUST_WAVES as usize] =
    [(97.0, 0.0), (53.0, 2.4), (29.0, 4.8), (16.0, 7.2)];

/// s a drift of the gusts lasts: a longer one tears them further where the wind differs by place, and
/// a shorter one shows them fade.
const DRIFT: f64 = 16.0;

/// s by which trees trail the wind (`AirGpu::lag`).
const TREES_LAG: f32 = 0.5;

/// A scene's air in one frame.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Air {
    pub(crate) wind: Wind,
    /// m the wind has carried the gusts along x and z.
    carried: DVec2,
    /// s since the first drift of the gusts set out, below [`DRIFT`].
    drifted: f64,
}

impl Air {
    /// The air as kernels read it, in a space about the world point `origin`.
    pub(crate) fn about(&self, origin: DVec3) -> AirGpu {
        let wind = &self.wind;
        // The velocities of eddies go with the cube root of their sizes (Kolmogorov 1941).
        let total: f64 = WAVES.iter().map(|w| w.0.cbrt()).sum();
        let held = f64::from(wind.field.map_or(f32::INFINITY, |f| f.gusts));
        let second = (self.drifted + 0.5 * DRIFT) % DRIFT;
        let mut air = AirGpu {
            gusts: WAVES.map(|(length, heading)| {
                let across = DVec2::from_angle(heading) * (TAU / length);
                let phase = across.dot(origin.xz() - self.carried);
                let gustiness = if length < held { wind.gustiness } else { 0.0 };
                GustGpu {
                    across: across.as_vec2().to_array(),
                    phase: phase.rem_euclid(TAU) as f32,
                    swing: (f64::from(gustiness) * length.cbrt() / total) as f32,
                }
            }),
            velocity: wind.velocity.to_array(),
            drifts: [self.drifted as f32, second as f32],
            second: (2.0 * self.drifted / DRIFT - 1.0).abs() as f32,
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

    /// [`Self::about`] as trees follow it.
    pub(crate) fn followed(&self, origin: DVec3) -> AirGpu {
        AirGpu {
            lag: TREES_LAG,
            ..self.about(origin)
        }
    }

    /// The air goes on for `delta` s.
    pub(crate) fn step(&mut self, delta: f32) {
        self.carried += self.wind.velocity.as_dvec2() * f64::from(delta);
        self.drifted = (self.drifted + f64::from(delta)).rem_euclid(DRIFT);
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

    /// Far from the world's zero the gusts are the same from any origin, travel at the wind's
    /// velocity and stay where they are as the wind turns.
    #[test]
    fn gusts_travel_with_the_wind() {
        let point = DVec3::new(2.0e7 + 3.0, 80.0, -1.5e7 + 40.0);
        let [here, there] = [point + DVec3::X * 60.0, point - DVec3::Z * 45.0];
        let mut air = Air::default();
        air.wind.velocity = Vec2::new(6.0, 8.0);
        air.step(1.0e6);
        let first = phases(&air.about(here), here, point);
        let same = |found: [f64; GUST_WAVES as usize]| {
            for (a, b) in first.into_iter().zip(found) {
                assert!(apart(a, b) < 1e-4, "{first:?} {found:?}");
            }
        };
        same(phases(&air.about(there), there, point));
        air.wind.velocity = Vec2::new(-5.0, 0.5);
        same(phases(&air.about(here), here, point));
        air.step(2.0);
        let along = point + DVec3::new(-10.0, 0.0, 1.0);
        same(phases(&air.about(here), here, along));
    }
}
