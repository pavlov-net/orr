//! What an axis-aligned box holds of a closed surface, and cutting it by a plane across an axis.
//!
//! A cut leaves the surface open, so it lays a fan of triangles over each opening, from one point
//! of its edge. Where the opening isn't convex the fan's triangles overlap, wound against each
//! other, and sum to it, which is all that volumes and the exact test for what the opening covers
//! need. The corners of a part's hull are points of the surface, points where a side of the box
//! cuts it, and corners of the box inside it, and never those of a fan alone.

use orr_math::DVec3;
use robust::{Coord, orient2d};
use rustc_hash::FxHashMap;

use crate::foliage::math::bounds;

/// Polygons, by index into the points of a part.
#[derive(Default)]
struct Polygons {
    corners: Vec<u32>,
    /// Where each ends in `corners`.
    ends: Vec<u32>,
}

impl Polygons {
    fn push(&mut self, polygon: &[u32]) {
        self.corners.extend_from_slice(polygon);
        self.ends.push(self.corners.len() as u32);
    }

    fn iter(&self) -> impl Iterator<Item = &[u32]> + Clone {
        let starts = std::iter::once(&0).chain(&self.ends);
        let spans = starts.zip(&self.ends);
        spans.map(|(&a, &b)| &self.corners[a as usize..b as usize])
    }

    fn triangles(&self) -> impl Iterator<Item = [u32; 3]> + Clone {
        let fan = |p: &[u32], k: usize| [p[0], p[k], p[k + 1]];
        let fans = self.iter();
        fans.flat_map(move |p| (1..p.len() - 1).map(move |k| fan(p, k)))
    }
}

/// What a box holds of a closed surface.
#[derive(Default)]
pub(super) struct Part {
    /// The box's corners, infinite where nothing cut the surface.
    pub(super) lo: DVec3,
    pub(super) hi: DVec3,
    /// Those of the surface, then those of `caps` alone.
    points: Vec<DVec3>,
    of_surface: usize,
    surface: Polygons,
    /// Over the opening at the lower and the upper side of the box, for each axis.
    caps: [[Polygons; 2]; 3],
    /// The corners of the box inside the surface.
    pub(super) corners: Vec<DVec3>,
}

/// One side of a cut on its way.
struct Half {
    part: Part,
    /// Where it has the points of the whole.
    index: Vec<u32>,
    /// The edges the cut gives its polygons.
    edges: Vec<[u32; 2]>,
}

struct Cut<'a> {
    whole: &'a Part,
    axis: usize,
    at: f64,
    /// Where each half has the point an edge crosses the plane at, by the ends of the edge.
    crossings: FxHashMap<[u32; 2], [u32; 2]>,
    /// Below the plane and above it.
    halves: [Half; 2],
}

/// The volume the closed surface `triangles` holds, below 0 where it is inside out.
pub(super) fn volume(points: &[DVec3], triangles: impl Iterator<Item = [u32; 3]>) -> f64 {
    let six = triangles.map(|t| {
        let [a, b, c] = t.map(|i| points[i as usize] - points[0]);
        a.dot(b.cross(c))
    });
    six.sum::<f64>() / 6.0
}

/// Which way `a`, `b`, `c` turn seen down `axis`: above 0 counter-clockwise. For a `c` on their
/// line, the way they turn with a point next to it, toward `inward`.
pub(super) fn turn(axis: usize, [a, b, c]: [DVec3; 3], inward: DVec3) -> f64 {
    let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
    let at = |p: DVec3| Coord { x: p[u], y: p[v] };
    match orient2d(at(a), at(b), at(c)) {
        0.0 if a[v] != b[v] => (a[v] - b[v]) * inward[u],
        0.0 => (b[u] - a[u]) * inward[v],
        by => by,
    }
}

impl Part {
    /// All of the closed surface `triangles`, counter-clockwise from outside.
    pub(super) fn new(points: Vec<DVec3>, triangles: &[[u32; 3]]) -> Self {
        let mut surface = Polygons::default();
        triangles.iter().for_each(|t| surface.push(t));
        Self {
            lo: DVec3::NEG_INFINITY,
            hi: DVec3::INFINITY,
            of_surface: points.len(),
            points,
            surface,
            ..Self::default()
        }
    }

    /// Its points of the surface.
    pub(super) fn surface_points(&self) -> &[DVec3] {
        &self.points[..self.of_surface]
    }

    /// Points its hull is that of.
    pub(super) fn outer(&self) -> impl Iterator<Item = DVec3> {
        self.surface_points().iter().chain(&self.corners).copied()
    }

    /// The triangles of the surface in it.
    pub(super) fn triangles(&self) -> impl Iterator<Item = [DVec3; 3]> + Clone {
        self.surface.triangles().map(|t| self.placed(t))
    }

    fn placed(&self, t: [u32; 3]) -> [DVec3; 3] {
        t.map(|i| self.points[i as usize])
    }

    pub(super) fn volume(&self) -> f64 {
        let all = std::iter::once(&self.surface).chain(self.caps.iter().flatten());
        volume(&self.points, all.flat_map(Polygons::triangles))
    }

    /// Whether `p`, on the lower or the upper side of the box across `axis`, is inside the
    /// surface. A `p` on an edge of that side counts as the points next to it on the side do.
    pub(super) fn covers(&self, axis: usize, upper: bool, p: DVec3) -> bool {
        let inward = DVec3::select(p.cmpeq(self.hi), DVec3::NEG_ONE, DVec3::ONE);
        let mut around = 0;
        for t in self.caps[axis][usize::from(upper)].triangles() {
            let [a, b, c] = self.placed(t);
            let beside =
                |k: usize| p[k] < a[k].min(b[k]).min(c[k]) || p[k] > a[k].max(b[k]).max(c[k]);
            if beside((axis + 1) % 3) || beside((axis + 2) % 3) {
                continue;
            }
            let by = [[a, b], [b, c], [c, a]].map(|[a, b]| turn(axis, [a, b, p], inward));
            around += i32::from(by.iter().all(|&s| s > 0.0));
            around -= i32::from(by.iter().all(|&s| s < 0.0));
        }
        // Caps are counter-clockwise from outside.
        if upper { around > 0 } else { around < 0 }
    }

    /// What is below `at` on `axis` and what is above, `None` where one of them is nothing. What
    /// lies on the plane is part of the openings.
    pub(super) fn cut(&self, axis: usize, at: f64) -> Option<[Self; 2]> {
        let (lo, hi) = bounds(self.outer());
        if lo[axis] >= at || hi[axis] <= at {
            return None;
        }
        let half = |upper: bool| {
            let mut part = Self {
                lo: self.lo,
                hi: self.hi,
                ..Self::default()
            };
            match upper {
                false => part.hi[axis] = at,
                true => part.lo[axis] = at,
            }
            Half {
                part,
                index: vec![u32::MAX; self.points.len()],
                edges: Vec::new(),
            }
        };
        let mut cut = Cut {
            whole: self,
            axis,
            at,
            crossings: FxHashMap::default(),
            halves: [half(false), half(true)],
        };
        cut.share(&self.surface, |part| &mut part.surface);
        for h in &mut cut.halves {
            h.part.of_surface = h.part.points.len();
        }
        for (k, caps) in self.caps.iter().enumerate() {
            for (s, cap) in caps.iter().enumerate() {
                cut.share(cap, |part| &mut part.caps[k][s]);
            }
        }
        let [below, above] = cut.halves;
        Some([
            below.closed(self, axis, true),
            above.closed(self, axis, false),
        ])
    }
}

impl Half {
    /// Where it has point `i` of `whole`.
    fn at(&mut self, whole: &Part, i: u32) -> u32 {
        let at = &mut self.index[i as usize];
        if *at == u32::MAX {
            *at = self.part.points.len() as u32;
            self.part.points.push(whole.points[i as usize]);
        }
        *at
    }

    /// It with a cap over the opening the cut makes at its `upper` side or its lower one.
    fn closed(self, whole: &Part, axis: usize, upper: bool) -> Part {
        let mut part = self.part;
        let cap = &mut part.caps[axis][usize::from(upper)];
        for &[a, b] in &self.edges {
            let from = self.edges[0][0];
            if a != from && b != from {
                cap.push(&[from, b, a]);
            }
        }
        let at = if upper { part.hi[axis] } else { part.lo[axis] };
        let held = whole.corners.iter().filter(|p| (p[axis] < at) == upper);
        part.corners = held.copied().collect();
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for (a, b) in [
            (part.lo[u], part.lo[v]),
            (part.hi[u], part.lo[v]),
            (part.lo[u], part.hi[v]),
            (part.hi[u], part.hi[v]),
        ] {
            let mut p = DVec3::splat(at);
            (p[u], p[v]) = (a, b);
            if p.is_finite() && part.covers(axis, upper, p) {
                part.corners.push(p);
            }
        }
        part
    }
}

impl Cut<'_> {
    /// Gives each half what it has of `polygons`, as its `of`.
    fn share(&mut self, polygons: &Polygons, of: impl Fn(&mut Part) -> &mut Polygons) {
        let whole = self.whole;
        let (axis, at) = (self.axis, self.at);
        let mut share = Vec::new();
        for polygon in polygons.iter() {
            for (s, sign) in [(0, -1.0), (1, 1.0)] {
                let in_it = |i: u32| (whole.points[i as usize][axis] - at) * sign;
                if polygon.iter().all(|&i| in_it(i) <= 0.0) {
                    continue;
                }
                share.clear();
                let next = polygon.iter().cycle().skip(1);
                for (&a, &b) in polygon.iter().zip(next) {
                    if in_it(a) >= 0.0 {
                        share.push(self.halves[s].at(whole, a));
                    }
                    if in_it(a) * in_it(b) < 0.0 {
                        share.push(self.crossing(a.min(b), a.max(b))[s]);
                    }
                }
                let half = &mut self.halves[s];
                let on = |&i: &u32| half.part.points[i as usize][axis] == at;
                let next = share.iter().cycle().skip(1);
                let edges = share.iter().zip(next).filter(|(a, b)| on(a) && on(b));
                half.edges.extend(edges.map(|(&a, &b)| [a, b]));
                of(&mut half.part).push(&share);
            }
        }
    }

    /// Where each half has the point where the edge from `a` to `b` of the whole crosses the
    /// plane.
    fn crossing(&mut self, a: u32, b: u32) -> [u32; 2] {
        *self.crossings.entry([a, b]).or_insert_with(|| {
            let [p, q] = [a, b].map(|i| self.whole.points[i as usize]);
            let mut c = p + (q - p) * ((self.at - p[self.axis]) / (q[self.axis] - p[self.axis]));
            c[self.axis] = self.at;
            self.halves.each_mut().map(|h| {
                h.part.points.push(c);
                h.part.points.len() as u32 - 1
            })
        })
    }
}
