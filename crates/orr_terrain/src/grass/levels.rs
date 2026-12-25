//! The sizes patches come in, and which of them stand where.
//!
//! A patch of the next level is twice as wide. Levels go up with the distance from the eye, and
//! down where the ground bends more than the plane of a patch can follow. Each level's patches
//! cover the ground evenly by themselves, so where one hands over to the next, each stands with a
//! share of its blades and the shares add up to 1.

use orr_math::Vec2;

use crate::shaders::grass::bends::BEND_LEVELS;

/// The levels: patches 1, 2, 4, 8 and 16 m apart along a row.
pub(crate) const LEVELS: u32 = BEND_LEVELS + 1;
/// The level of the patches about the eye on level ground.
const NEAR: f32 = 1.0;
/// How far in m the ground may stand off a patch's plane near the eye: about as far as a blade's
/// skirt reaches below it.
const OFF: f32 = 0.03;
/// And farther off as a share of the distance over [`Look::near`](super::Look::near), in m:
/// about a pixel.
const OFF_FAR: f32 = 0.05;
/// The part of the way to the range at which grass starts to thin out toward it.
const THINNING: f32 = 0.85;

/// How many times wider than the 2 m patches the ones of `level` are.
pub(crate) fn size(level: u32) -> f32 {
    2.0_f32.powi(level as i32) / 2.0
}

fn smooth(lo: f32, hi: f32, v: f32) -> f32 {
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far the ground bends, as the level whose patches it stands 1 m off.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Bend(f32);

impl Bend {
    /// Ground every patch can follow, wherever it stands.
    pub(crate) const NONE: Self = Self(16.0);

    /// Ground that stands `off[i]` m off the planes of the patches of level `i + 1`.
    pub(crate) fn new(off: [f32; BEND_LEVELS as usize]) -> Self {
        // Twice the width bends four times as far off, so level `k` stands off by `d` where
        // level `k + 0.5 * log2(m / d)` stands off by `m`.
        let ask = |(i, d): (usize, &f32)| (i + 1) as f32 - 0.5 * d.log2();
        Self(off.iter().enumerate().map(ask).fold(Self::NONE.0, f32::min))
    }

    /// The bend at `t` of the way across a cell whose corners have `at`, by z and then x.
    pub(crate) fn across(at: [Self; 4], t: Vec2) -> Self {
        let row = |k: usize| at[k].0 + (at[k + 1].0 - at[k].0) * t.x;
        Self(row(0) + (row(2) - row(0)) * t.y)
    }

    /// The most and the least bend of `at`.
    pub(crate) fn span(at: [Self; 4]) -> [Self; 2] {
        let [a, b, c, d] = at.map(|b| b.0);
        [Self(a.min(b).min(c.min(d))), Self(a.max(b).max(c.max(d)))]
    }
}

/// Which levels stand how far from the eye.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Reach {
    /// How far the 2 m patches stand, m.
    pub(crate) near: f32,
    /// How far any stand, m.
    pub(crate) range: f32,
}

impl Reach {
    /// The level at `distance` m from the eye over ground of `bend`: whole where one level stands
    /// alone, and between two as far as the upper one has taken over.
    pub(crate) fn level(&self, distance: f32, bend: Bend) -> f32 {
        let far = distance / self.near;
        let by_distance = NEAR + 1.0 + far.log2();
        let by_bend = bend.0 + 0.5 * OFF.max(OFF_FAR * far).log2();
        let level = by_distance
            .max(NEAR)
            .min(by_bend)
            .clamp(0.0, (LEVELS - 1) as f32);
        level.floor() + smooth(0.6, 1.0, level.fract())
    }

    /// The share of the blades that stands at `distance` in all levels.
    pub(crate) fn standing(&self, distance: f32) -> f32 {
        1.0 - smooth(THINNING * self.range, self.range, distance)
    }

    /// The share of the blades that patches of `level` have where the level is `at`.
    pub(crate) fn share(at: f32, level: u32) -> f32 {
        (1.0 - (at - level as f32).abs()).max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The levels' shares add up to 1 wherever they hand over, bigger patches stand farther
    /// off, and none stands on ground that bends too far for it.
    #[test]
    fn levels_share_the_ground_and_follow_it() {
        let reach = Reach {
            near: 64.0,
            range: 1000.0,
        };
        // A paraboloid that rises by `x * x / (2 * radius)`.
        let bowl = |radius: f32| {
            Bend::new(std::array::from_fn(|i| {
                let arm = size(i as u32 + 1);
                arm * arm / radius
            }))
        };
        for bend in [Bend::NONE, bowl(500.0), bowl(20.0), bowl(3.0)] {
            let mut last = 0.0;
            for i in 0..2000 {
                let d = 0.5 * i as f32;
                let at = reach.level(d, bend);
                let shares: f32 = (0..LEVELS).map(|k| Reach::share(at, k)).sum();
                assert!((shares - 1.0).abs() < 1e-5, "{shares} at {d} m");
                assert!(at >= last, "level {at} at {d} m, after {last}");
                last = at;
            }
        }
        assert_eq!(reach.level(0.0, Bend::NONE), 1.0);
        assert_eq!(reach.level(64.0, Bend::NONE), 2.0);
        assert_eq!(reach.level(900.0, Bend::NONE), 4.0);
        // 2 m patches stand 5 cm off a bowl of 20 m, and 4 m ones 20 cm.
        assert!(reach.level(5.0, bowl(20.0)) < 1.0);
        assert!(reach.level(300.0, bowl(20.0)) < 3.0);
        assert_eq!(reach.level(5.0, bowl(500.0)), 1.0);
    }
}
