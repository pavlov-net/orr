//! Where the ground's patches lie: rings of square patches about the eye.

use orr_math::{DVec2, DVec3, IVec2, Vec3Swizzles};
use orr_shaders::bytemuck::Zeroable;

use crate::gpu::GroundRing;
use crate::shaders::ground::layers::GROUND_RINGS;
use crate::shaders::ground::patches::RING_SIDE;

/// The squares a ground of `rings` rings has at most: the first ring whole, and of each farther one
/// what the one inside it leaves.
pub(super) const fn squares(rings: u32) -> u32 {
    let ring = RING_SIDE * RING_SIDE;
    ring + (rings - 1) * (ring - ring / 4)
}

/// The rings that reach `range` m from the eye on every side, of patches from `patch` m wide.
pub(super) fn count(range: f32, patch: f32) -> u32 {
    (1..=GROUND_RINGS)
        .find(|&n| reach(patch, n - 1) >= f64::from(range))
        .unwrap_or(GROUND_RINGS)
}

/// How far ring `ring` reaches from the eye on every side at least, in m: its middle lies up to two
/// of its patches from the eye.
pub(super) fn reach(patch: f32, ring: u32) -> f64 {
    f64::from(RING_SIDE / 2 - 2) * wide(patch, ring)
}

/// m: how wide a patch of ring `ring` is.
fn wide(patch: f32, ring: u32) -> f64 {
    f64::from(patch) * (1_u64 << ring) as f64
}

/// The world's x and z of ring `ring`'s corner for an eye at `eye`: on a multiple of four of its
/// patches from the world's zero, so that the ring inside covers whole blocks of it.
pub(super) fn corner(patch: f32, ring: u32, eye: DVec2) -> DVec2 {
    let wide = wide(patch, ring);
    let grid = 4.0 * wide;
    (eye / grid).round() * grid - f64::from(RING_SIDE / 2) * wide
}

/// Ring `ring` about `eye`, in the space of a ground at `origin`.
pub(super) fn ring(patch: f32, ring: u32, eye: DVec3, origin: DVec3) -> GroundRing {
    let at = corner(patch, ring, eye.xz());
    let from = (at - origin.xz()).as_vec2();
    let wide = wide(patch, ring);
    let hole = if ring == 0 {
        IVec2::ZERO
    } else {
        ((corner(patch, ring - 1, eye.xz()) - at) / wide).as_ivec2()
    };
    GroundRing {
        at_x: from.x,
        at_z: from.y,
        wide: wide as f32,
        hole_x: hole.x,
        hole_z: hole.y,
        ..GroundRing::zeroed()
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use orr_math::Vec2;

    use super::*;

    /// About any eye, the rings' squares cover the ground once out to their reach, a ring's hole
    /// being whole squares of it.
    #[test]
    fn rings_cover_the_ground_once() {
        const PATCH: f32 = 1.0;
        const RINGS: u32 = 5;
        for eye in [
            DVec3::new(0.0, 2.0, 0.0),
            DVec3::new(1234.6, 9.0, -77.3),
            DVec3::new(-2.01, 0.0, 6.0),
            DVec3::new(1.0e6 + 13.9, 0.0, -3.0e6 + 1.1),
        ] {
            let origin = (eye / 64.0).round() * 64.0;
            let side = RING_SIDE as i32;
            let mut covered = HashSet::new();
            for k in 0..RINGS {
                let r = ring(PATCH, k, eye, origin);
                let hole = IVec2::new(r.hole_x, r.hole_z);
                let at = Vec2::new(r.at_x, r.at_z) / PATCH;
                assert_eq!(at, at.round(), "corners lie on the lattice");
                for (z, x) in (0..side).flat_map(|z| (0..side).map(move |x| (z, x))) {
                    let square = IVec2::new(x, z);
                    let within = square.cmpge(hole) & square.cmplt(hole + side / 2);
                    if k > 0 && within.all() {
                        continue;
                    }
                    let wide = 1 << k;
                    let first = at.as_ivec2() + square * wide;
                    for i in 0..wide * wide {
                        let unit = first + IVec2::new(i % wide, i / wide);
                        assert!(covered.insert(unit.to_array()), "{unit} twice at {eye}");
                    }
                }
            }
            let across = 2.0 * reach(PATCH, RINGS - 1) + 4.0 * wide(PATCH, RINGS - 1);
            assert_eq!(covered.len() as f64, across * across, "at {eye}");
        }
    }
}
