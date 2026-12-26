//! The blades of a field's patches, and their meshes for a cook.

use orr_math::{IVec2, UVec2, Vec2, Vec3};

use super::levels::size;
use super::patches::{MIDDLE, Piece, SOFT, far, shares};
use super::settings::{GrassSettings, ROW, SPACING};
use crate::shaders::grass::blades::{ROOT_BLOCK, ROOT_CELLS, ROOT_SPAN};

/// How far a blade reaches below its ground, as a share of its height: a patch lies flat where
/// the ground under it bends.
const SKIRT: f32 = 0.15;
/// A blade's length along its arc over its height, which the straightest reach.
const LENGTH: f32 = 1.03;
/// The tangent of the tilt of a blade's normals toward its edges: it reads as folded a little
/// along its midrib, so its two halves catch the light differently.
const ROUNDING: f32 = 0.6;
/// Quads along a blade below its tip, of the patches near the eye and far from it.
const SEGMENTS: u32 = 4;
const FAR_SEGMENTS: u32 = 2;

/// A hash of 32 bits (PCG's output function).
fn hash(v: u32) -> u32 {
    let s = v.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277_803_737);
    (w >> 22) ^ w
}

/// A hash as a uniform in 0 to 1.
fn unit(v: u32) -> f32 {
    (hash(v) >> 8) as f32 / (1 << 24) as f32
}

/// One blade of a patch.
#[derive(Clone, Copy, Debug)]
struct Blade {
    /// The cell its root is the center of, on the lattice of [`ROOT_CELLS`] a side over
    /// [`ROOT_SPAN`] m about the patch's middle. Its place in its block of [`ROOT_BLOCK`] cells a
    /// side is its survival threshold where the cover is partial.
    cell: UVec2,
    yaw: f32,
    height: f32,
    /// m: half the root's.
    width: f32,
    /// How far it is bent, 0 to 1.
    bend: f32,
    /// How far it stands off upright at its root, 0 to 1.
    lean: f32,
}

/// A tuft of a variant: the blades nearest its middle gather toward it.
struct Tuft {
    /// Its middle from the patch's, x and z.
    at: Vec2,
    /// How far its blades are rooted toward its middle, 0 to 1.
    gather: f32,
    /// How tall it stands among the tufts, 0 to 1.
    tall: f32,
}

impl Tuft {
    /// The tuft of the variant seeded with `start` that is nearest `p`, of tufts `tuft_size` m
    /// wide.
    fn nearest(s: &GrassSettings, tuft_size: f32, start: u32, p: Vec2) -> Self {
        let cell = (p / tuft_size).floor().as_ivec2();
        let near = (-1..=1).flat_map(|z| (-1..=1).map(move |x| cell + IVec2::new(x, z)));
        near.map(|c| {
            let h = hash(hash(start ^ c.x as u32).wrapping_add(c.y as u32));
            let r = |k: u32| unit(h.wrapping_add(k));
            Self {
                at: (c.as_vec2() + Vec2::new(r(0), r(1))) * tuft_size,
                gather: s.tuftedness * r(2),
                tall: r(3),
            }
        })
        .min_by(|a, b| a.at.distance(p).total_cmp(&b.at.distance(p)))
        .expect("nine tufts are near")
    }
}

impl Blade {
    /// Its root over the lattice, 0 to 1.
    fn uv(&self) -> Vec2 {
        (self.cell.as_vec2() + 0.5) / ROOT_CELLS as f32
    }

    /// Its root from the patch's middle, x and z.
    fn root(&self) -> Vec2 {
        (self.uv() - 0.5) * ROOT_SPAN as f32
    }

    /// Its threshold in the kernels' steps, below the cells of a block.
    fn threshold(&self) -> u32 {
        let at = self.cell % ROOT_BLOCK;
        at.y * ROOT_BLOCK + at.x
    }
}

/// The point of a disc of radius 1 at `r`, uniform over it for `r` uniform in 0 to 1.
fn disc(r: Vec2) -> Vec2 {
    Vec2::from_angle(std::f32::consts::TAU * r.x) * r.y.sqrt()
}

/// The blades of variant `variant` of the patches of `level` where stands are thickest, as they are
/// cooked: over the size.
/// Their places and thresholds follow a three-dimensional Kronecker sequence, which is spread
/// evenly over the patch's middle and over the thresholds. Then they are blurred, and gather in
/// tufts, whose blades lean out from their middles.
fn blades(s: &GrassSettings, level: u32, variant: u32) -> impl Iterator<Item = Blade> {
    const STEP: Vec3 = Vec3::new(0.819_172_5, 0.671_043_6, 0.549_700_5);
    let s = *s;
    let size = size(level);
    // One blade in so many stands, so many times as wide.
    let stands_for = size.max(1.0);
    let count = (s.density[1] * SPACING * ROW * size * size / stands_for)
        .round()
        .max(1.0) as u32;
    let start = hash((level << 16 | variant) ^ 0x9e37_79b9);
    let shift = Vec3::new(unit(start), unit(start + 1), unit(start + 2));
    (0..count).map(move |i| {
        let seed = hash(start.wrapping_add(i.wrapping_mul(0x9e37_79b9)));
        let r = |k: u32| unit(seed.wrapping_add(k));
        let p = (shift + STEP * i as f32).fract();
        let place = MIDDLE * disc(Vec2::new(p.x, p.y)) + SOFT * disc(Vec2::new(r(0), r(1)));
        let tuft = Tuft::nearest(&s, s.tuft_size / size, start, place);
        let out = place - tuft.at;
        let root = place - tuft.gather * out;
        let blocks = (ROOT_CELLS / ROOT_BLOCK) as f32;
        let block = ((root / ROOT_SPAN as f32 + 0.5) * blocks).as_uvec2();
        let threshold = (p.z * (ROOT_BLOCK * ROOT_BLOCK) as f32) as u32;
        // Where it faces: out from its tuft's middle, the more the tighter the tuft.
        let any = std::f32::consts::TAU * r(4);
        let facing = Vec2::new(-any.sin(), any.cos()) + 2.0 * tuft.gather * out.normalize_or_zero();
        Blade {
            cell: block * ROOT_BLOCK + UVec2::new(threshold % ROOT_BLOCK, threshold / ROOT_BLOCK),
            yaw: (-facing.x).atan2(facing.y),
            height: (s.height[0] + (s.height[1] - s.height[0]) * (0.6 * tuft.tall + 0.4 * r(5)))
                / size,
            width: 0.5 * (s.width[0] + (s.width[1] - s.width[0]) * r(6)) * stands_for / size,
            bend: r(7),
            lean: r(8),
        }
    })
}

/// A mesh of blades, as arrays a cook takes.
#[derive(Clone, Debug, Default)]
pub(crate) struct PatchMesh {
    pub(crate) positions: Vec<Vec3>,
    pub(crate) normals: Vec<Vec3>,
    /// Where the blade is rooted ([`Blade::uv`]), alike at all its vertices.
    pub(crate) uvs: Vec<Vec2>,
    pub(crate) indices: Vec<u32>,
}

impl PatchMesh {
    fn push(&mut self, b: &Blade, segments: u32) {
        let across = Vec3::new(b.yaw.cos(), 0.0, b.yaw.sin());
        let forward = Vec3::new(-across.z, 0.0, across.x);
        // Most blades stand with a soft bend; about one in five lies well over.
        let root_angle = 0.08 + 0.32 * b.lean;
        let turn = 0.3 + 0.6 * b.bend + 0.9 * b.bend.powi(4);
        let reach = LENGTH * b.height / turn;
        let arc = |t: f32| {
            let a = root_angle + turn * t;
            Vec3::Y * (reach * (a.sin() - root_angle.sin()))
                + forward * (reach * (root_angle.cos() - a.cos()))
        };
        let root = b.root();
        let root = Vec3::new(root.x, 0.0, root.y);
        let first = self.positions.len() as u32;
        let vertex = |m: &mut Self, side: f32, t: f32| {
            let a = root_angle + turn * t;
            let along = Vec3::Y * a.cos() + forward * a.sin();
            let below = if t == 0.0 { SKIRT * b.height } else { 0.0 };
            let width = b.width * (1.0 - t) * (1.0 + 0.6 * t);
            m.positions
                .push(root + arc(t) - along * below + across * (side * width));
            m.normals
                .push((across.cross(along) + across * (side * ROUNDING)).normalize());
            m.uvs.push(b.uv());
        };
        for row in 0..segments {
            let t = row as f32 / (segments + 1) as f32;
            vertex(self, -1.0, t);
            vertex(self, 1.0, t);
        }
        vertex(self, 0.0, 1.0);
        for row in 0..segments - 1 {
            let k = first + 2 * row;
            self.indices.extend([k, k + 1, k + 3, k, k + 3, k + 2]);
        }
        let k = first + 2 * (segments - 1);
        self.indices.extend([k, k + 1, k + 2]);
    }
}

/// The mesh of the piece `piece` of variant `variant` of the patches of `level`.
pub(crate) fn mesh(s: &GrassSettings, level: u32, variant: u32, piece: Piece) -> PatchMesh {
    let below = match piece {
        Piece::Share(k) => k * ROOT_BLOCK * ROOT_BLOCK / shares(level),
        Piece::Tested => ROOT_BLOCK * ROOT_BLOCK,
    };
    let segments = if far(level) { FAR_SEGMENTS } else { SEGMENTS };
    let mut mesh = PatchMesh::default();
    for b in blades(s, level, variant) {
        if b.threshold() < below {
            mesh.push(&b, segments);
        }
    }
    mesh
}

#[cfg(test)]
mod tests {
    use super::super::levels::LEVELS;
    use super::super::patches::{reach, variants};
    use super::super::settings::TUFT_MAX;
    use super::*;

    /// Few blades, of every shape.
    const FEW: [f32; 2] = [60.0; 2];

    /// A blade's normals stand on the side its triangles face, which decides its front.
    #[test]
    fn normals_agree_with_their_triangles() {
        let s = GrassSettings {
            density: FEW,
            ..GrassSettings::default()
        };
        for level in 0..LEVELS {
            let m = mesh(&s, level, 0, Piece::Tested);
            for t in m.indices.as_chunks::<3>().0 {
                let [a, b, c] = t.map(|i| m.positions[i as usize]);
                let face = (b - a).cross(c - a).normalize();
                for &i in t {
                    let n = m.normals[i as usize];
                    assert!(n.dot(face) > 0.7, "{n} on a face toward {face}");
                }
            }
        }
    }

    /// Every blade is rooted within the reach the kernels allow for, and stands no taller than its
    /// height.
    #[test]
    fn blades_stand_within_reach() {
        let s = GrassSettings {
            tuftedness: 1.0,
            tuft_size: TUFT_MAX,
            density: FEW,
            ..GrassSettings::default()
        };
        for level in 0..LEVELS {
            let reach = reach(&s, level) + 0.01 * size(level);
            for b in (0..variants(level)).flat_map(|v| blades(&s, level, v)) {
                assert!(size(level) * b.root().length() <= reach, "{b:?}");
                let mut m = PatchMesh::default();
                m.push(&b, SEGMENTS);
                let top = m.positions.iter().fold(0.0, |y: f32, p| y.max(p.y));
                assert!(top <= b.height, "{b:?} stands {top} tall");
            }
        }
    }

    /// Patches of every size, turned as they stand, hide the ground evenly and as much as the near
    /// ones', with all their blades and with the ones below any threshold, but for the tufts.
    #[test]
    fn blades_cover_the_ground_evenly() {
        for level in 0..LEVELS {
            let size = size(level);
            let density = 1200.0 / (size * size).min(1.0);
            let s = GrassSettings {
                density: [density; 2],
                width: [0.01; 2],
                tuftedness: 0.0,
                ..GrassSettings::default()
            };
            let patches: Vec<Vec<_>> = (0..variants(level))
                .map(|v| blades(&s, level, v).collect())
                .collect();
            // Squares of half a spacing over ground that patches surround on every side.
            const SIDE: usize = 8;
            let square = 0.5 * SPACING * size;
            const SHARES: [f32; 2] = [0.25, 1.0];
            // Of the blades' widths in m, by share.
            let mut widths = [[[0.0_f32; SIDE]; SIDE]; 2];
            for z in -1..6 {
                for x in -1..5 {
                    let along = x as f32 + 0.5 * (z & 1) as f32;
                    let at = size * Vec2::new(along * SPACING, z as f32 * ROW);
                    let h = hash(hash(x as u32).wrapping_add(z as u32));
                    let turn = Vec2::from_angle(std::f32::consts::TAU * unit(h));
                    for b in &patches[(h % variants(level)) as usize] {
                        let p = (at + size * turn.rotate(b.root())) / square;
                        if p.min_element() < 0.0 || p.max_element() >= SIDE as f32 {
                            continue;
                        }
                        let threshold = b.threshold() as f32 / (ROOT_BLOCK * ROOT_BLOCK) as f32;
                        for (widths, share) in widths.iter_mut().zip(SHARES) {
                            if threshold < share {
                                widths[p.y as usize][p.x as usize] += 2.0 * size * b.width;
                            }
                        }
                    }
                }
            }
            for (widths, share) in widths.into_iter().zip(SHARES) {
                let mean = share * density * s.width[0] * square * square;
                for w in widths.into_iter().flatten() {
                    assert!(
                        (w / mean - 1.0).abs() < 0.25,
                        "{level} {share}: {w} of {mean}"
                    );
                }
            }
        }
    }
}
