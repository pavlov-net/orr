//! What physics shapes collide with, from the geometry a source states: triangles as they are or
//! simplified, their convex hull or those of their parts, the least ball and box around them, and
//! the mass each holds.
//!
//! The points of an entry ([`CollisionGeometry`]) are `f32`, so a [`Surface`] rounds to them
//! first, and what is made of it holds the rounded points. All of it is arithmetic on `f64` in a
//! fixed order, which every CPU does alike.

mod decompose;
mod fit;
mod hull;
mod shape;
mod solid;

use meshopt::{SimplifyOptions, SimplifyVertex, VertexDataAdapter};
use orr_math::{DVec3, Vec3};
use orr_pack::collision::CollisionGeometry;
use rustc_hash::FxHashMap;

use crate::mesh::union_root;
use fit::{ball, fitting_box};
use hull::Hull;
pub(crate) use shape::{Form, MeshForm, Piece, Rigid, Stretch, decomposed};
pub(crate) use solid::{Solid, offset};

/// Triangles with a material slot each.
#[derive(Clone, Debug, Default, PartialEq)]
struct Surface {
    points: Vec<[f32; 3]>,
    /// Counter-clockwise from outside.
    triangles: Vec<[u32; 3]>,
    slots: Vec<u16>,
    /// Triangles without extent, whose edges may close the others.
    slivers: Vec<[u32; 3]>,
    /// The points they alone name, which follow `points`.
    others: Vec<[f32; 3]>,
}

fn wide(p: [f32; 3]) -> DVec3 {
    Vec3::from(p).as_dvec3()
}

impl Surface {
    /// `triangles` of `points` and their slots, clockwise from outside where `flip`. Points at
    /// one place are one, points no triangle with extent names are left out, and what is left
    /// stands in the order the triangles name it.
    fn new(points: &[DVec3], triangles: impl Iterator<Item = ([u32; 3], u16)>, flip: bool) -> Self {
        let mut out = Self::default();
        let mut at: FxHashMap<[u32; 3], u32> = FxHashMap::default();
        let mut index: Vec<Option<u32>> = vec![None; points.len()];
        let wound = |[a, b, c]: [u32; 3]| if flip { [a, c, b] } else { [a, b, c] };
        // Adding zero turns -0.0 into 0.0.
        let point = |i: u32| (points[i as usize].as_vec3() + Vec3::ZERO).to_array();
        for (t, slot) in triangles {
            let [a, b, c] = t.map(|i| wide(point(i)));
            if (b - a).cross(c - a) == DVec3::ZERO {
                out.slivers.push(wound(t));
                continue;
            }
            let t = t.map(|i| {
                *index[i as usize].get_or_insert_with(|| {
                    let p = point(i);
                    *at.entry(p.map(f32::to_bits)).or_insert_with(|| {
                        out.points.push(p);
                        out.points.len() as u32 - 1
                    })
                })
            });
            out.triangles.push(wound(t));
            out.slots.push(slot);
        }
        for i in out.slivers.as_flattened_mut() {
            let next = at.len() as u32;
            let p = point(*i);
            *i = *at.entry(p.map(f32::to_bits)).or_insert_with(|| {
                out.others.push(p);
                next
            });
        }
        out
    }

    fn is_empty(&self) -> bool {
        self.triangles.is_empty()
    }

    fn points(&self) -> Vec<DVec3> {
        self.points.iter().copied().map(wide).collect()
    }

    /// Its triangles.
    fn placed(&self) -> impl Iterator<Item = [DVec3; 3]> + Clone {
        let at = |i: u32| wide(self.points[i as usize]);
        self.triangles.iter().map(move |t| t.map(at))
    }

    /// Whether it closes with the triangles without extent: each edge of them runs as often one
    /// way as the other.
    fn closes(&self) -> bool {
        let mut edges: FxHashMap<[u32; 2], i64> = FxHashMap::default();
        for t in self.triangles.iter().chain(&self.slivers) {
            for [a, b] in [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]] {
                let way = i64::from(a < b) - i64::from(a > b);
                *edges.entry([a.min(b), a.max(b)]).or_default() += way;
            }
        }
        edges.values().all(|&n| n == 0)
    }

    /// All its points and triangles, if it closes.
    fn closed(&self) -> Option<(Vec<DVec3>, Vec<[u32; 3]>)> {
        self.closes().then(|| {
            let points = self.points.iter().chain(&self.others).copied();
            let triangles = self.triangles.iter().chain(&self.slivers).copied();
            (points.map(wide).collect(), triangles.collect())
        })
    }

    /// What it holds, if it closes.
    fn solid(&self) -> Option<Solid> {
        self.closes().then(|| Solid::of_surface(self.placed()))
    }

    /// Whether it closes around something: a piece of it, of triangles joined by their points,
    /// holds something, whichever way it winds.
    fn holds(&self) -> bool {
        let mut parent: Vec<u32> = (0..(self.points.len() + self.others.len()) as u32).collect();
        for &[a, b, c] in self.triangles.iter().chain(&self.slivers) {
            let a = union_root(&mut parent, a);
            for i in [b, c] {
                let i = union_root(&mut parent, i);
                parent[i as usize] = a;
            }
        }
        let mut pieces: FxHashMap<u32, Vec<[DVec3; 3]>> = FxHashMap::default();
        for (t, placed) in self.triangles.iter().zip(self.placed()) {
            let piece = pieces.entry(union_root(&mut parent, t[0])).or_default();
            piece.push(placed);
        }
        let holds = |t: &Vec<_>| Solid::of_surface(t.iter().copied()).mass > 0.0;
        self.closes() && pieces.values().any(holds)
    }

    /// It with fewer triangles, no point farther than `error` times its longest side from where
    /// it was, as meshopt measures it. Triangles of different slots keep the edges between them.
    fn simplified(&self, error: f32) -> Self {
        let slots = usize::from(self.slots.iter().copied().max().unwrap_or(0)) + 1;
        let mut of = vec![None; self.points.len()];
        let mut locks = vec![SimplifyVertex::empty(); self.points.len()];
        let mut pieces: Vec<Vec<u32>> = vec![Vec::new(); slots];
        for (t, &slot) in self.triangles.iter().zip(&self.slots) {
            for &i in t {
                let i = i as usize;
                if of[i].is_some_and(|s| s != slot) {
                    locks[i] = SimplifyVertex::Lock;
                }
                of[i] = Some(slot);
            }
            pieces[usize::from(slot)].extend(t);
        }
        let adapter = VertexDataAdapter::new(bytemuck::cast_slice(&self.points), 12, 0)
            .expect("points are 12 bytes");
        let size = meshopt::simplify_scale(&adapter);
        let points = self.points();
        let pieces = pieces.iter().zip(0..).flat_map(|(piece, slot)| {
            let kept = meshopt::simplify_with_locks(
                piece,
                &adapter,
                &locks,
                0,
                error * size,
                SimplifyOptions::ErrorAbsolute,
                None,
            );
            let (triangles, _) = kept.as_chunks::<3>();
            triangles.iter().map(|&t| (t, slot)).collect::<Vec<_>>()
        });
        Self::new(&points, pieces, false)
    }

    fn into_geometry(self) -> CollisionGeometry {
        CollisionGeometry::Triangles {
            points: self.points,
            triangles: self.triangles,
            slots: self.slots,
        }
    }
}

#[cfg(test)]
mod tests {
    use orr_math::{DMat3, DQuat};

    use super::*;

    /// A cube of side 2 around the origin, each side a grid of `n` by `n` squares.
    fn grid(n: usize) -> Surface {
        let (mut points, mut triangles) = (Vec::new(), Vec::new());
        for side in 0..6 {
            let axis = side % 3;
            let sign = if side < 3 { 1.0 } else { -1.0 };
            let first = points.len();
            for i in 0..=n {
                for j in 0..=n {
                    let mut p = DVec3::splat(sign);
                    p[(axis + 1) % 3] = 2.0 * i as f64 / n as f64 - 1.0;
                    p[(axis + 2) % 3] = 2.0 * j as f64 / n as f64 - 1.0;
                    points.push(p);
                }
            }
            for i in 0..n {
                for j in 0..n {
                    let at = |i, j| (first + i * (n + 1) + j) as u32;
                    let quad = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
                    let [a, b, c, d] = quad;
                    let slot = side as u16 % 2;
                    match sign > 0.0 {
                        true => triangles.extend([([a, b, c], slot), ([a, c, d], slot)]),
                        false => triangles.extend([([a, c, b], slot), ([a, d, c], slot)]),
                    }
                }
            }
        }
        Surface::new(&points, triangles.into_iter(), false)
    }

    /// Points spread over the ball of radius 1, in a fixed order.
    fn scattered(n: usize) -> Vec<DVec3> {
        let golden = std::f64::consts::PI * (3.0 - 5.0_f64.sqrt());
        let at = |i: usize| {
            let y = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
            let turn = DVec3::new((golden * i as f64).cos(), 0.0, (golden * i as f64).sin());
            turn * (1.0 - y * y).sqrt() + DVec3::Y * y
        };
        (0..n).map(at).collect()
    }

    fn near(a: Solid, b: Solid, within: f64) {
        let off = (a.mass - b.mass).abs().max((a.center - b.center).length());
        let off = off.max(
            (a.inertia - b.inertia)
                .to_cols_array()
                .into_iter()
                .fold(0.0, |m, v| v.abs().max(m)),
        );
        assert!(off <= within, "{a:?} is {off} from {b:?}");
    }

    #[test]
    fn a_hull_holds_the_corners_alone() {
        let cube = grid(8);
        let hull = Hull::new(&cube.points(), 255).unwrap();
        assert_eq!(hull.points.len(), 8);
        near(hull.solid(), Solid::of_box(DVec3::ONE), 1e-12);
        near(cube.solid().unwrap(), Solid::of_box(DVec3::ONE), 1e-12);

        let ball = scattered(1000);
        let hull = Hull::new(&ball, 1000).unwrap();
        assert_eq!(hull.points.len(), 1000);
        // No point lies outside, and the surface closes.
        for [a, b, c] in &hull.triangles {
            let n = (b - a).cross(c - a);
            assert!(ball.iter().all(|p| n.dot(p - a) <= 1e-15));
        }
        assert_eq!(hull.triangles.len(), 2 * 1000 - 4);
        near(hull.solid(), Solid::of_ball(1.0), 0.04);
        // The order the points come in changes nothing, and a limit keeps to it.
        let turned: Vec<DVec3> = ball.iter().rev().copied().collect();
        let few = Hull::new(&ball, 64).unwrap();
        assert_eq!(few, Hull::new(&turned, 64).unwrap());
        assert_eq!(few.points.len(), 64);
        assert!(few.solid().mass > 0.85 * hull.solid().mass);
    }

    #[test]
    fn a_hull_of_flat_points_is_their_outline() {
        let turn = DMat3::from_quat(DQuat::from_rotation_x(0.5));
        let at = |i: usize| DVec3::new((i % 5) as f64, 0.0, (i / 5) as f64);
        let flat: Vec<DVec3> = (0..25).map(at).collect();
        let hull = Hull::new(&flat, 255).unwrap();
        assert_eq!(hull.points, [at(0), at(20), at(4), at(24)]);
        assert!(hull.triangles.is_empty());
        let sheet = Solid::of_box(DVec3::new(2.0, 0.0, 2.0));
        let placed = sheet.placed(DQuat::IDENTITY, DVec3::new(2.0, 0.0, 2.0));
        assert_eq!((hull.solid().mass, hull.solid().area), (0.0, 16.0));
        near(hull.solid(), placed, 1e-12);
        let round: Vec<DVec3> = (0..64)
            .map(|i| f64::from(i) / 10.0)
            .map(|a| DVec3::new(a.cos(), 0.0, a.sin()))
            .collect();
        assert_eq!(Hull::new(&round, 12).unwrap().points.len(), 12);
        let line: Vec<DVec3> = (0..9).map(|i| turn * (DVec3::X * f64::from(i))).collect();
        assert_eq!(Hull::new(&line, 255), None);
    }

    #[test]
    fn a_surface_with_a_hole_holds_nothing() {
        let mut cube = grid(2);
        let mirrored = Surface::new(
            &cube.points().iter().map(|p| p * -1.0).collect::<Vec<_>>(),
            cube.triangles.iter().map(|&t| (t, 0)),
            false,
        );
        near(mirrored.solid().unwrap(), Solid::of_box(DVec3::ONE), 1e-12);
        cube.triangles.pop();
        assert_eq!(cube.solid(), None);
    }

    /// Both sides of a tilted card, split along different diagonals, enclose the rounding of their
    /// points.
    #[test]
    fn a_card_of_two_sides_is_a_sheet() {
        let turn = DQuat::from_euler(orr_math::EulerRot::XYZ, 0.3, -0.7, 1.1);
        let n = 4;
        let at = |i: u32, j: u32| i * (n + 1) + j;
        let points = (0..=n).flat_map(|i| (0..=n).map(move |j| (i, j)));
        let points: Vec<DVec3> = points
            .map(|(i, j)| turn * DVec3::new(f64::from(i) / 2.0, 0.0, f64::from(j) / 2.0))
            .collect();
        let squares = (0..n).flat_map(|i| (0..n).map(move |j| (i, j)));
        let triangles = squares.flat_map(|(i, j)| {
            let [a, b, c, d] = [at(i, j), at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)];
            [[a, b, c], [a, c, d], [a, d, b], [b, d, c]]
        });
        let card = Surface::new(&points, triangles.map(|t| (t, 0)), false);
        let solid = card.solid().unwrap();
        assert_eq!(solid.mass, 0.0);
        assert!(!card.holds());
        let sheet = Solid::of_box(DVec3::new(1.0, 0.0, 1.0));
        near(
            solid,
            sheet.placed(turn, turn * DVec3::new(1.0, 0.0, 1.0)),
            1e-6,
        );
    }

    #[test]
    fn a_triangle_without_extent_closes_the_others() {
        let cube = grid(1);
        let mut points = cube.points();
        let m = points.len() as u32;
        let [a, b, c] = cube.triangles[0];
        points.push((points[a as usize] + points[b as usize]) / 2.0);
        let mut triangles = cube.triangles;
        triangles[0] = [a, m, c];
        triangles.push([m, b, c]);
        let solid = |triangles: &[[u32; 3]], flip| {
            Surface::new(&points, triangles.iter().map(|&t| (t, 0)), flip).solid()
        };
        assert_eq!(solid(&triangles, false), None);
        triangles.push([a, b, m]);
        for flip in [false, true] {
            near(
                solid(&triangles, flip).unwrap(),
                Solid::of_box(DVec3::ONE),
                1e-12,
            );
        }
    }

    /// Thinner than the error of simplification, a plate and a rod still weigh what they hold and
    /// collide with something.
    #[test]
    fn a_simplified_mesh_weighs_what_it_was() {
        let cube = grid(4);
        for half in [DVec3::new(1.0, 1.0, 0.001), DVec3::new(1.0, 0.001, 0.001)] {
            let form = Form::Mesh(MeshForm {
                points: cube.points().iter().map(|&p| p * half).collect(),
                triangles: cube.triangles.iter().map(|&t| (t, 0)).collect(),
                left_handed: false,
                double_sided: false,
                approximation: openusd_schemas::physics::CollisionApprox::MeshSimplification,
            });
            let still = Stretch::split(orr_math::DMat4::IDENTITY).1;
            let made = form.pieces(still, true, &Vec::new(), &Default::default());
            assert_eq!(made.warnings, [""; 0]);
            near(made.held[0].solid, Solid::of_box(half), 1e-9);
            let CollisionGeometry::Triangles { triangles, .. } =
                CollisionGeometry::parse(&made.entry.unwrap().1).unwrap()
            else {
                panic!("not triangles");
            };
            assert!(!triangles.is_empty());
        }
    }

    /// Two boxes, one of them inside out, and a floor and a wall without thickness.
    #[test]
    fn a_mesh_of_parts_weighs_what_they_hold_or_its_hull() {
        let cube = grid(1);
        let apart = DVec3::X * 4.0;
        let points = cube.points();
        let other = points.iter().map(|&p| p + apart);
        let n = points.len() as u32;
        let inside_out = cube
            .triangles
            .iter()
            .map(|&[a, b, c]| [a + n, c + n, b + n]);
        let boxes = MeshForm {
            points: points.iter().copied().chain(other).collect(),
            triangles: cube
                .triangles
                .iter()
                .copied()
                .chain(inside_out)
                .map(|t| (t, 0))
                .collect(),
            left_handed: false,
            double_sided: false,
            approximation: openusd_schemas::physics::CollisionApprox::ConvexDecomposition,
        };
        let corners = [
            [0, 0, 0],
            [0, 0, 1],
            [1, 0, 1],
            [1, 0, 0],
            [0, 1, 0],
            [0, 1, 1],
        ];
        let sheets = MeshForm {
            points: corners.map(|p| DVec3::from(p.map(f64::from))).to_vec(),
            triangles: [[0, 1, 2], [0, 2, 3], [0, 4, 1], [1, 4, 5]]
                .map(|t| (t, 0))
                .to_vec(),
            ..boxes
        };
        let still = Stretch::split(orr_math::DMat4::IDENTITY).1;
        let settings = Default::default();
        let wedge = Hull::new(&sheets.points, 255).unwrap().solid();
        // The parts of sheets hold nothing.
        let sheets = Form::Mesh(sheets).pieces(still, true, &Vec::new(), &settings);
        near(sheets.held[0].solid, wedge, 1e-12);
        let cube = Solid::of_box(DVec3::ONE);
        let both = [cube, cube.placed(DQuat::IDENTITY, apart)];
        let of = |n: usize| {
            boxes.points[8 * n..][..8]
                .iter()
                .map(|p| p.as_vec3().to_array())
        };
        let parts = vec![of(0).collect(), of(1).collect()];
        let boxes = Form::Mesh(boxes).pieces(still, true, &parts, &settings);
        near(boxes.held[0].solid, Solid::sum(&both), 1e-6);
    }

    #[test]
    fn simplified_surfaces_keep_their_slots() {
        let cube = grid(8);
        let few = cube.simplified(0.01);
        assert!(few.triangles.len() < cube.triangles.len() / 2);
        near(few.solid().unwrap(), Solid::of_box(DVec3::ONE), 1e-6);
        for (t, slot) in few.triangles.iter().zip(&few.slots) {
            let [a, b, c] = t.map(|i| wide(few.points[i as usize]));
            let n = (b - a).cross(c - a).normalize();
            let side = (0..6)
                .find(|&s| n[s % 3] * (if s < 3 { 1.0 } else { -1.0 }) > 0.999)
                .unwrap();
            assert_eq!(*slot, side as u16 % 2);
        }
    }

    #[test]
    fn a_ball_and_a_box_fit_closely() {
        let turn = DQuat::from_euler(orr_math::EulerRot::XYZ, 0.3, -0.7, 1.1);
        let center = DVec3::new(3.0, -2.0, 0.5);
        let half = DVec3::new(0.25, 1.0, 2.0);
        let corners: Vec<DVec3> = (0..8)
            .map(|i| {
                let s = DVec3::new(
                    f64::from(i & 1) * 2.0 - 1.0,
                    f64::from(i >> 1 & 1) * 2.0 - 1.0,
                    f64::from(i >> 2) * 2.0 - 1.0,
                );
                turn * (half * s) + center
            })
            .collect();
        let (c, r) = ball(&corners);
        assert!(c.distance(center) < 1e-12 && (r - half.length()).abs() < 1e-12);
        let hull = Hull::new(&corners, 255).unwrap();
        let fitted = fitting_box(&corners, &hull);
        assert!(fitted.center.distance(center) < 1e-12);
        let mut edges = fitted.half.to_array();
        edges.sort_by(f64::total_cmp);
        assert!(DVec3::from(edges).distance(half) < 1e-12);
        // Two far points hold a ball that the others lie in.
        let (c, r) = ball(&[DVec3::X, DVec3::Y * 0.5, -DVec3::X, DVec3::Z * 0.9]);
        assert_eq!((c, r), (DVec3::ZERO, 1.0));
    }

    #[test]
    fn round_solids_hold_what_their_surfaces_do() {
        // A surface of rings of `radius` at its heights, closed at both ends.
        let turned = |low: f64, high: f64, radius: &dyn Fn(f64) -> f64| {
            let (rings, around) = (400, 400);
            let mut points = vec![DVec3::Y * low];
            for i in 0..=rings {
                // Closer together near the ends.
                let t = (1.0 - (std::f64::consts::PI * i as f64 / rings as f64).cos()) / 2.0;
                let y = low + (high - low) * t;
                let r = radius(y);
                for j in 0..around {
                    let a = std::f64::consts::TAU * j as f64 / around as f64;
                    let (s, c) = a.sin_cos();
                    points.push(DVec3::new(r * s, y, r * c));
                }
            }
            points.push(DVec3::Y * high);
            let last = points.len() - 1;
            let at = |i: usize, j: usize| 1 + i * around + j % around;
            let mut out = Vec::new();
            for j in 0..around {
                out.push([0, at(0, j + 1), at(0, j)]);
                out.push([last, at(rings, j), at(rings, j + 1)]);
                for i in 0..rings {
                    out.push([at(i, j), at(i, j + 1), at(i + 1, j + 1)]);
                    out.push([at(i, j), at(i + 1, j + 1), at(i + 1, j)]);
                }
            }
            Solid::of_surface(out.iter().map(|t| t.map(|i| points[i])))
        };
        near(
            Solid::of_cylinder(1.5, 0.5, 1.0),
            turned(-1.5, 1.5, &|y| 0.5 + (y + 1.5) / 6.0),
            1e-3,
        );
        // The hull of two balls: at each height, the widest of the balls between them.
        let (half, bottom, top) = (1.0_f64, 0.75_f64, 0.25_f64);
        let widest = |y: f64| {
            let at = |t: f64| {
                let (c, r) = (-half + 2.0 * half * t, bottom + (top - bottom) * t);
                (r * r - (y - c) * (y - c)).max(0.0)
            };
            (0..=2000)
                .map(|i| at(f64::from(i) / 2000.0))
                .fold(0.0, f64::max)
                .sqrt()
        };
        near(
            Solid::of_capsule(half, bottom, top),
            turned(-half - bottom, half + top, &widest),
            2e-3,
        );
    }
}
