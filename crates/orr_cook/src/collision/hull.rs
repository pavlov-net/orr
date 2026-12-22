//! Convex hulls by Quickhull: points join the farthest first, and `robust`'s exact predicates
//! decide what sees what, so a hull depends on its set of points alone.

use std::collections::{BinaryHeap, HashMap};

use orr_math::DVec3;
use robust::{Coord, Coord3D, orient2d, orient3d};

use super::Solid;

/// The hull of a set of points.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Hull {
    /// Its corners, ascending by x, then y, then z.
    pub(crate) points: Vec<DVec3>,
    /// Its surface, counter-clockwise from outside; none for points of one plane.
    pub(crate) triangles: Vec<[DVec3; 3]>,
}

/// A triangle of the hull so far.
struct Facet {
    corners: [u32; 3],
    /// The facet across each edge, from `corners[i]` to the next.
    across: [usize; 3],
    normal: DVec3,
    /// The points outside it that no earlier facet took.
    outside: Vec<u32>,
    gone: bool,
}

/// The farthest point outside a facet, ordered by its distance.
#[derive(PartialEq)]
struct Farthest {
    distance: f64,
    point: u32,
    facet: usize,
}

impl Eq for Farthest {}

impl Ord for Farthest {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        let by = self.distance.total_cmp(&o.distance);
        by.then((self.point, self.facet).cmp(&(o.point, o.facet)))
    }
}

impl PartialOrd for Farthest {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// `p` without axis `k`.
fn flat(p: DVec3, k: usize) -> Coord<f64> {
    Coord {
        x: p[(k + 1) % 3],
        y: p[(k + 2) % 3],
    }
}

/// Above 0 where `p` lies in front of the triangle `a`, `b`, `c`, the side it winds
/// counter-clockwise on, and 0 on its plane.
fn side(a: DVec3, b: DVec3, c: DVec3, p: DVec3) -> f64 {
    let at = |p: DVec3| Coord3D {
        x: p.x,
        y: p.y,
        z: p.z,
    };
    -orient3d(at(a), at(b), at(c), at(p))
}

fn collinear(a: DVec3, b: DVec3, c: DVec3) -> bool {
    (0..3).all(|k| orient2d(flat(a, k), flat(b, k), flat(c, k)) == 0.0)
}

impl Hull {
    /// The hull of `points`, or with more corners than `most` that of the `most` that reach
    /// farthest out. `None` for points on one line.
    pub(crate) fn new(points: &[DVec3], most: usize) -> Option<Self> {
        // Adding zero turns -0.0 into 0.0.
        let mut all: Vec<DVec3> = points.iter().map(|&p| p + DVec3::ZERO).collect();
        let by = |a: &DVec3, b: &DVec3| {
            let axes = a.to_array().into_iter().zip(b.to_array());
            axes.map(|(a, b)| a.total_cmp(&b))
                .fold(std::cmp::Ordering::Equal, std::cmp::Ordering::then)
        };
        all.sort_unstable_by(by);
        all.dedup();
        let far = |measure: &dyn Fn(DVec3) -> f64, held: &dyn Fn(DVec3) -> bool| {
            let measured = all.iter().enumerate().filter(|(_, p)| held(**p));
            measured
                .max_by(|a, b| measure(*a.1).total_cmp(&measure(*b.1)).then(a.0.cmp(&b.0)))
                .map(|(i, _)| i)
        };
        let a = *all.first()?;
        let b = all[far(&|p| p.distance_squared(a), &|p| p != a)?];
        let line = |p: DVec3| (b - a).cross(p - a);
        let c = all[far(&|p| line(p).length_squared(), &|p| !collinear(a, b, p))?];
        let normal = line(c);
        let Some(d) = far(&|p| normal.dot(p - a).abs(), &|p| side(a, b, c, p) != 0.0) else {
            return Some(Self::of_plane(&all, normal, most));
        };
        let at = |p: DVec3| all.binary_search_by(|q| by(q, &p)).expect("a held point") as u32;
        let first = match side(a, b, c, all[d]) > 0.0 {
            true => [at(a), at(c), at(b), d as u32],
            false => [at(a), at(b), at(c), d as u32],
        };
        Some(Growing::new(&all, first).grown(most))
    }

    /// The hull of `points` on the plane across `normal`.
    fn of_plane(points: &[DVec3], normal: DVec3, most: usize) -> Self {
        let mut ring = outline(points, normal);
        // The corner whose loss takes the least of it goes first.
        while ring.len() > most.max(3) {
            let area = |i: usize| {
                let [a, b, c] = [i, i + 1, i + 2].map(|k| points[ring[k % ring.len()]]);
                (b - a).cross(c - a).length_squared()
            };
            let least = (0..ring.len()).min_by(|&a, &b| area(a).total_cmp(&area(b)));
            let at = (least.expect("corners") + 1) % ring.len();
            ring.remove(at);
        }
        ring.sort_unstable();
        Self {
            points: ring.into_iter().map(|i| points[i]).collect(),
            triangles: Vec::new(),
        }
    }

    /// What it holds.
    pub(crate) fn solid(&self) -> Solid {
        if !self.triangles.is_empty() {
            return Solid::of_surface(self.triangles.iter().copied());
        }
        let p = &self.points;
        let ring = outline(p, (p[1] - p[0]).cross(p[2] - p[0]));
        Solid::of_surface(ring[1..].windows(2).map(|w| [p[ring[0]], p[w[0]], p[w[1]]]))
    }
}

/// The corners of the hull of `points` on the plane across `normal`, around it, by index.
fn outline(points: &[DVec3], normal: DVec3) -> Vec<usize> {
    let n = normal.abs();
    let axis = (0..3)
        .max_by(|&a, &b| n[a].total_cmp(&n[b]))
        .expect("three axes");
    ring(points, |&p| flat(p, axis))
}

/// The corners of the hull of `points` as `at` puts them on a plane, counter-clockwise, by index.
pub(super) fn ring<T>(points: &[T], at: impl Fn(&T) -> Coord<f64>) -> Vec<usize> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    let key = |i: usize| {
        let c = at(&points[i]);
        (c.x, c.y)
    };
    order.sort_by(|&a, &b| {
        let ((ax, ay), (bx, by)) = (key(a), key(b));
        ax.total_cmp(&bx).then(ay.total_cmp(&by))
    });
    order.dedup_by(|a, b| key(*a) == key(*b));
    if order.len() < 3 {
        return order;
    }
    let mut out: Vec<usize> = Vec::new();
    let half = |out: &mut Vec<usize>, i: usize, from: usize| {
        while let [.., a, b] = out[from..]
            && orient2d(at(&points[a]), at(&points[b]), at(&points[i])) <= 0.0
        {
            out.pop();
        }
        out.push(i);
    };
    order.iter().for_each(|&i| half(&mut out, i, 0));
    let from = out.len() - 1;
    let back = order.iter().rev().skip(1);
    back.for_each(|&i| half(&mut out, i, from));
    out.pop();
    out
}

/// A hull that takes the points outside it.
struct Growing<'a> {
    points: &'a [DVec3],
    facets: Vec<Facet>,
    farthest: BinaryHeap<Farthest>,
    /// Per point, how many facets it is a corner of.
    uses: Vec<u32>,
    corners: usize,
}

impl<'a> Growing<'a> {
    /// The tetrahedron `corners`, the last behind the triangle of the others.
    fn new(points: &'a [DVec3], [a, b, c, d]: [u32; 4]) -> Self {
        let mut hull = Self {
            points,
            facets: Vec::new(),
            farthest: BinaryHeap::new(),
            uses: vec![0; points.len()],
            corners: 0,
        };
        hull.add([a, b, c], [2, 3, 1]);
        hull.add([a, c, d], [0, 3, 2]);
        hull.add([a, d, b], [1, 3, 0]);
        hull.add([b, d, c], [2, 1, 0]);
        hull.share((0..points.len() as u32).collect(), 0);
        hull
    }

    fn add(&mut self, corners: [u32; 3], across: [usize; 3]) {
        let [a, b, c] = corners.map(|i| self.points[i as usize]);
        for i in corners {
            self.corners += usize::from(self.uses[i as usize] == 0);
            self.uses[i as usize] += 1;
        }
        self.facets.push(Facet {
            corners,
            across,
            normal: (b - a).cross(c - a).normalize_or_zero(),
            outside: Vec::new(),
            gone: false,
        });
    }

    /// Whether point `p` lies outside facet `f`.
    fn sees(&self, p: u32, f: usize) -> bool {
        let [a, b, c] = self.facets[f].corners.map(|i| self.points[i as usize]);
        side(a, b, c, self.points[p as usize]) > 0.0
    }

    /// Gives each of `points` to the first facet from `from` on that it lies outside of.
    fn share(&mut self, points: Vec<u32>, from: usize) {
        for p in points {
            if let Some(f) = (from..self.facets.len()).find(|&f| self.sees(p, f)) {
                self.facets[f].outside.push(p);
            }
        }
        for (k, f) in self.facets[from..].iter().enumerate() {
            let a = self.points[f.corners[0] as usize];
            let to = |p: u32| f.normal.dot(self.points[p as usize] - a);
            let held = f.outside.iter().map(|&p| Farthest {
                distance: to(p),
                point: p,
                facet: from + k,
            });
            self.farthest.extend(held.max());
        }
    }

    /// Takes in point `p`, outside facet `f`.
    fn take(&mut self, p: u32, f: usize) {
        self.facets[f].gone = true;
        let mut seen = vec![f];
        // The edges between what `p` sees and what it doesn't, by where they start.
        let mut horizon: Vec<([u32; 2], usize)> = Vec::new();
        let mut at = 0;
        while let Some(&f) = seen.get(at) {
            at += 1;
            for k in 0..3 {
                let next = self.facets[f].across[k];
                if self.facets[next].gone {
                    continue;
                }
                if self.sees(p, next) {
                    self.facets[next].gone = true;
                    seen.push(next);
                } else {
                    let c = self.facets[f].corners;
                    horizon.push(([c[k], c[(k + 1) % 3]], next));
                }
            }
        }
        let mut left = Vec::new();
        for &f in &seen {
            left.append(&mut self.facets[f].outside);
            for i in self.facets[f].corners {
                self.uses[i as usize] -= 1;
                self.corners -= usize::from(self.uses[i as usize] == 0);
            }
        }
        left.sort_unstable();
        let first = self.facets.len();
        let starting: HashMap<u32, usize> = horizon
            .iter()
            .enumerate()
            .map(|(k, h)| (h.0[0], first + k))
            .collect();
        let ending: HashMap<u32, usize> = horizon
            .iter()
            .enumerate()
            .map(|(k, h)| (h.0[1], first + k))
            .collect();
        for (k, &([a, b], next)) in horizon.iter().enumerate() {
            self.add([a, b, p], [next, starting[&b], ending[&a]]);
            let n = &mut self.facets[next];
            let edge = (0..3).find(|&e| n.corners[e] == b && n.corners[(e + 1) % 3] == a);
            n.across[edge.expect("neighbors share the edge")] = first + k;
        }
        self.share(left, first);
    }

    fn grown(mut self, most: usize) -> Hull {
        while let Some(Farthest { point, facet, .. }) = self.farthest.pop() {
            if self.corners >= most {
                break;
            }
            if !self.facets[facet].gone {
                self.take(point, facet);
            }
        }
        // A point inside a flat side, or along an edge, is no corner: fewer than three planes
        // meet there.
        let mut planes: Vec<Vec<usize>> = vec![Vec::new(); self.points.len()];
        let kept: Vec<usize> = (0..self.facets.len())
            .filter(|&f| !self.facets[f].gone)
            .collect();
        for &f in &kept {
            for i in self.facets[f].corners {
                let held = &mut planes[i as usize];
                let on = |&g: &usize| {
                    let [a, b, c] = self.facets[g].corners.map(|i| self.points[i as usize]);
                    let here = self.facets[f].corners.map(|i| self.points[i as usize]);
                    here.iter().all(|&p| side(a, b, c, p) == 0.0)
                };
                if held.len() < 3 && !held.iter().any(on) {
                    held.push(f);
                }
            }
        }
        let corner = planes
            .iter()
            .zip(self.points)
            .filter(|(held, _)| held.len() == 3);
        let at = |i: u32| self.points[i as usize];
        Hull {
            points: corner.map(|(_, &p)| p).collect(),
            triangles: kept
                .iter()
                .map(|&f| self.facets[f].corners.map(at))
                .collect(),
        }
    }
}
