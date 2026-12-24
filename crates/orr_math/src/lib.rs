//! Vector, matrix and quaternion types for orr's CPU-side code: the [`glam`] prelude,
//! re-exported alongside [`camera`] view/projection helpers and sub-pixel [`jitter`] sequences
//! ([`jitter::jitter`], [`jitter::jitter_phases`], [`jitter::pixel_jitter`]) for temporal
//! reconstruction and path sampling.
//!
//! Re-exported as `orr::math`. Import math from here so the `glam` version and features are
//! chosen in one place. GPU-facing and on-disk structs use plain arrays such as `[f32; 3]`, not
//! these types; convert with [`From`] or the `to_array` methods, such as [`Vec3::to_array`].

pub mod jitter;

pub use glam::prelude::*;

/// Projection and view matrices per handedness and graphics API.
pub use glam::camera;

/// `l` as a rotation times an upper triangular stretch (Gram-Schmidt in column order): the
/// rotation, the stretch's diagonal, and what lies above it as xy, xz and yz. Every `l` has one. A
/// mirror is a negative x scale, and a column with nothing past those before it takes the
/// direction that completes the frame.
pub fn stretch_rotation(l: DMat3) -> (DVec3, DQuat, DVec3) {
    let cols = [l.x_axis, l.y_axis, l.z_axis];
    let mut frame: [Option<DVec3>; 3] = [None; 3];
    let mut scale = DVec3::ZERO;
    let mut above = [0.0; 3];
    for k in 0..3 {
        let mut rest = cols[k];
        // Twice: what one pass leaves of a nearly dependent column is rounding as much as
        // direction, and the rotation needs the frame orthonormal.
        for _ in 0..2 {
            for i in 0..k {
                if let Some(q) = frame[i] {
                    let d = q.dot(rest);
                    rest -= q * d;
                    above[i + k - 1] += d;
                }
            }
        }
        scale[k] = rest.length();
        if scale[k] > 1e-14 * cols[k].length() {
            frame[k] = Some(rest / scale[k]);
        } else {
            scale[k] = 0.0;
        }
    }
    // In cyclic order, so that a filled axis leaves the frame right-handed: only a mirror may
    // turn x over, or a key that flattens y would spin half a turn from its neighbors.
    while let Some(k) = frame.iter().position(Option::is_none) {
        frame[k] = Some(match (frame[(k + 1) % 3], frame[(k + 2) % 3]) {
            (Some(a), Some(b)) => a.cross(b).normalize(),
            (Some(a), None) | (None, Some(a)) => a.any_orthonormal_vector(),
            (None, None) => DVec3::X,
        });
    }
    let [mut x, y, z] = frame.map(|q| q.expect("every axis is filled"));
    if x.cross(y).dot(z) < 0.0 {
        x = -x;
        scale.x = -scale.x;
        above[0] = -above[0];
        above[1] = -above[1];
    }
    (
        scale,
        DQuat::from_mat3(&DMat3::from_cols(x, y, z)),
        DVec3::from(above),
    )
}
