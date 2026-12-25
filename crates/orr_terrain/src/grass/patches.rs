//! The patches a field is made of: round stands of blades about the eye.
//!
//! A patch is one of a few stands, turned to any angle. Its blades thin out toward its rim so that
//! it and the ones about it cover the ground evenly however each is turned, with no border between
//! them. Which one stands at a place in the world, and how it is turned, is a hash, so nothing of
//! it is stored.
//!
//! Far off patches are larger ([`levels`](super::levels)), of fewer and wider blades that hide as
//! much as the ones they stand for: a blade there is narrower than a pixel either way. All sizes
//! are cooked at the size of the 2 m ones, so that their far forms suit them alike.

use orr_math::{DVec2, IVec2, UVec2, Vec2, Vec3};

use super::levels::size;
use super::settings::{GrassSettings, ROW, SPACING, TUFT_MAX};
use crate::shaders::grass::blades::{PIECES, ROOT_BLOCK, ROOT_CELLS, ROOT_SPAN};

/// How far it is in m from a thin stand to a thick one.
const DRIFT: f64 = 8.0;
/// How much of a patch's thickness is its own and not its drift's.
const OWN_THICKNESS: f32 = 0.4;
/// A patch is a disc of the first radius blurred by a disc of the second, m. The first cancels the
/// lowest frequency of the patches' lattice, so blades cover the ground within 5% of evenly.
const MIDDLE: f32 = 1.05;
const SOFT: f32 = 0.6;
/// How far from its patch's middle in m a blade may be rooted: a tuft's middle is no farther from
/// its blades than its cell's diagonal, and blades gather toward it.
pub(crate) fn reach(s: &GrassSettings, level: u32) -> f32 {
    size(level) * reach_of(s.tuftedness * s.tuft_size / size(level))
}

const fn reach_of(gathered: f32) -> f32 {
    MIDDLE + SOFT + gathered * std::f32::consts::SQRT_2
}

// The smallest patches are half the size, and their tufts twice as wide in it.
const _: () = assert!(2.0 * reach_of(2.0 * TUFT_MAX) < ROOT_SPAN as f32);
/// How far a blade reaches below its ground, as a share of its height: a patch lies flat where
/// the ground under it bends.
const SKIRT: f32 = 0.15;
/// A blade's length along its arc over its height.
const LENGTH: f32 = 1.1;
/// The tangent of the tilt of a blade's normals toward its edges: it reads as folded a little
/// along its midrib, so its two halves catch the light differently.
const ROUNDING: f32 = 0.6;
/// Quads along a blade below its tip, of the patches near the eye and far from it.
const SEGMENTS: u32 = 4;
const FAR_SEGMENTS: u32 = 2;

/// Whether the patches of `level` stand only far from the eye.
fn far(level: u32) -> bool {
    size(level) > 1.0
}

/// The patches of `level` a field picks from, from the thinnest to the thickest.
pub(crate) fn variants(level: u32) -> u32 {
    if far(level) { 4 } else { 16 }
}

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

/// What a copy of a patch holds of it.
pub(crate) struct Piece {
    name: &'static str,
    /// Whether rays test its blades one by one.
    pub(crate) tested: bool,
    /// The eighths of the thresholds whose blades it holds.
    eighths: std::ops::Range<u32>,
}

/// The pieces of a patch, in the order of `blades.slang`'s `PIECE_*`.
pub(crate) const PIECE: [Piece; PIECES as usize] = {
    const fn piece(name: &'static str, tested: bool, first: u32, end: u32) -> Piece {
        Piece {
            name,
            tested,
            eighths: first..end,
        }
    }
    [
        piece("whole", false, 0, 8),
        piece("tested", true, 0, 8),
        piece("half", false, 0, 4),
        piece("quarter", false, 4, 6),
        piece("eighth", false, 6, 7),
    ]
};

/// How thick the stands about the world point `at` are, 0 to 1: smooth over [`DRIFT`].
fn drift(at: DVec2) -> f32 {
    let cell = (at / DRIFT).floor();
    let t = (at / DRIFT - cell).as_vec2();
    let t = t * t * (3.0 - 2.0 * t);
    let cell = cell.as_ivec2();
    let at = |x: i32, z: i32| {
        unit(hash((cell.x + x) as u32 ^ 0x2545_f491).wrapping_add((cell.y + z) as u32))
    };
    let row = |z: i32| at(0, z) + (at(1, z) - at(0, z)) * t.x;
    row(0) + (row(1) - row(0)) * t.y
}

/// A patch as it stands: its variant and its turn in radians.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Patch {
    pub(crate) variant: u32,
    pub(crate) turn: f32,
}

impl Patch {
    /// The patch of `level` whose middle is the world point `at`.
    pub(crate) fn at(level: u32, at: DVec2) -> Self {
        // Middles lie on a grid of eighths of a m.
        let place = (at * 8.0).as_ivec2();
        let h = hash(hash(place.x as u32 ^ level).wrapping_add(place.y as u32));
        let thick = OWN_THICKNESS * unit(h) + (1.0 - OWN_THICKNESS) * drift(at);
        Self {
            variant: (thick * variants(level) as f32) as u32,
            turn: std::f32::consts::TAU * unit(h ^ 0x5bd1_e995),
        }
    }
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

/// The blades of variant `variant` of the patches of `level`, as they are cooked: over the size.
/// Their places and thresholds follow a three-dimensional Kronecker sequence, which is spread
/// evenly over the patch's middle and over the thresholds. Then they are blurred, and gather in
/// tufts, whose blades lean out from their middles.
fn blades(s: &GrassSettings, level: u32, variant: u32) -> impl Iterator<Item = Blade> {
    const STEP: Vec3 = Vec3::new(0.819_172_5, 0.671_043_6, 0.549_700_5);
    let s = *s;
    let size = size(level);
    // One blade in so many stands, so many times as wide.
    let stands_for = size.max(1.0);
    let thick = s.thickness(variant as f32 / (variants(level) - 1) as f32);
    let count = (thick * SPACING * ROW * size * size / stands_for)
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
pub(crate) fn mesh(s: &GrassSettings, level: u32, variant: u32, piece: &Piece) -> PatchMesh {
    const EIGHTH: u32 = ROOT_BLOCK * ROOT_BLOCK / 8;
    let segments = if far(level) { FAR_SEGMENTS } else { SEGMENTS };
    let mut mesh = PatchMesh::default();
    for b in blades(s, level, variant) {
        if piece.eighths.contains(&(b.threshold() / EIGHTH)) {
            mesh.push(&b, segments);
        }
    }
    mesh
}

/// The name of the model of the piece `piece` of variant `variant` of the patches of `level`.
pub(crate) fn name(level: u32, variant: u32, piece: &Piece) -> String {
    format!("orr_terrain/grass/{level}/{variant}/{}", piece.name)
}

#[cfg(test)]
mod tests {
    use super::super::levels::LEVELS;
    use super::super::tiles::middle;
    use super::*;

    /// A blade's normals stand on the side its triangles face, which decides its front.
    #[test]
    fn normals_agree_with_their_triangles() {
        for level in 0..LEVELS {
            let m = mesh(&GrassSettings::default(), level, 0, &PIECE[0]);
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

    /// Every blade is rooted within the reach the kernels allow for, and patches of every size,
    /// turned as they stand, hide the ground evenly and as much as the near ones', with all their
    /// blades and with the ones below any threshold.
    #[test]
    fn blades_cover_the_ground_evenly() {
        const DENSITY: f32 = 2000.0;
        let s = GrassSettings {
            density: [DENSITY; 2],
            width: [0.01; 2],
            ..GrassSettings::default()
        };
        for level in 0..LEVELS {
            let size = size(level);
            let patches: Vec<Vec<_>> = (0..variants(level))
                .map(|v| blades(&s, level, v).collect())
                .collect();
            for b in patches.iter().flatten() {
                assert!(
                    size * b.root().length() <= reach(&s, level) + 0.01 * size,
                    "{b:?}"
                );
            }
            // Squares of half a spacing over ground that patches surround on every side.
            const SIDE: usize = 24;
            let square = 0.5 * SPACING * size;
            for share in [0.25, 1.0] {
                let most = (share * (ROOT_BLOCK * ROOT_BLOCK) as f32) as u32;
                // Of the blades' widths in m.
                let mut widths = [[0.0_f32; SIDE]; SIDE];
                for z in -3..20 {
                    for x in -3..17 {
                        let at = middle(level, IVec2::new(x, z));
                        let patch = Patch::at(level, at);
                        let turn = Vec2::from_angle(patch.turn);
                        for b in &patches[patch.variant as usize] {
                            let p = (at.as_vec2() + size * turn.rotate(b.root())) / square;
                            let inside = p.min_element() >= 0.0 && p.max_element() < SIDE as f32;
                            if inside && b.threshold() < most {
                                widths[p.y as usize][p.x as usize] += 2.0 * size * b.width;
                            }
                        }
                    }
                }
                let mean = share * DENSITY * s.width[0] * square * square;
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
