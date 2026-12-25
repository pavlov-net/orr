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

use crate::collision::hull::{Hull, flat};
use crate::foliage::math::bounds;
use crate::par::prelude::*;

/// The share of the radius of the volume a hull adds that counts, k of the paper.
const SHARE: f64 = 0.3;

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
        let polygons = self.iter();
        polygons.flat_map(|p| p[1..].windows(2).map(|w| [p[0], w[0], w[1]]))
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
    pub(super) volume: f64,
    /// How concave it is by the volume its hull adds alone ([`by_volume`]).
    pub(super) added: f64,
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

/// How concave the volume `added` by a hull makes what it is of: k Rv of the paper.
pub(super) fn by_volume(added: f64) -> f64 {
    match added > 0.0 {
        true => SHARE * libm::cbrt(3.0 * added / (4.0 * std::f64::consts::PI)),
        false => 0.0,
    }
}

/// Which way `a`, `b`, `c` turn: above 0 counter-clockwise. For a `c` on their line, the way they
/// turn with a point next to it, toward `inward`.
fn turn(a: Coord<f64>, b: Coord<f64>, c: Coord<f64>, inward: Coord<f64>) -> f64 {
    match orient2d(a, b, c) {
        0.0 if a.y != b.y => (a.y - b.y) * inward.x,
        0.0 => (b.x - a.x) * inward.y,
        by => by,
    }
}

/// Which way the triangle `a`, `b`, `c` runs around `p` seen down `axis`: 1 counter-clockwise, -1
/// clockwise, and 0 where it doesn't hold it. A `p` on an edge counts as a point next to it,
/// toward `inward`, does.
pub(super) fn around(axis: usize, [a, b, c]: [DVec3; 3], p: DVec3, inward: DVec3) -> i32 {
    let (a, b, c) = (flat(a, axis), flat(b, axis), flat(c, axis));
    let (p, inward) = (flat(p, axis), flat(inward, axis));
    let first = turn(a, b, p, inward);
    let along = |t: f64| t != 0.0 && (t > 0.0) == (first > 0.0);
    let holds = along(first) && along(turn(b, c, p, inward)) && along(turn(c, a, p, inward));
    match first > 0.0 {
        _ if !holds => 0,
        true => 1,
        false => -1,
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
        .weighed()
    }

    fn weighed(mut self) -> Self {
        let all = std::iter::once(&self.surface).chain(self.caps.iter().flatten());
        self.volume = volume(&self.points, all.flat_map(Polygons::triangles));
        self.added = by_volume(Hull::volume_of(self.outer()) - self.volume);
        self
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

    /// Whether `p`, on the lower or the upper side of the box across `axis`, is inside the
    /// surface. A `p` on an edge of that side counts as the points next to it on the side do.
    pub(super) fn covers(&self, axis: usize, upper: bool, p: DVec3) -> bool {
        let inward = DVec3::select(p.cmpeq(self.hi), DVec3::NEG_ONE, DVec3::ONE);
        let mut sum = 0;
        for t in self.caps[axis][usize::from(upper)].triangles() {
            let [a, b, c] = self.placed(t);
            let beside =
                |k: usize| p[k] < a[k].min(b[k]).min(c[k]) || p[k] > a[k].max(b[k]).max(c[k]);
            if !beside((axis + 1) % 3) && !beside((axis + 2) % 3) {
                sum += around(axis, [a, b, c], p, inward);
            }
        }
        // Caps are counter-clockwise from outside.
        if upper { sum > 0 } else { sum < 0 }
    }

    /// What is below `at` on `axis` and what is above, `None` where one of them is nothing. What
    /// lies on the plane is part of the openings.
    pub(super) fn cut(&self, axis: usize, at: f64) -> Option<[Self; 2]> {
        let (lo, hi) = bounds(self.outer());
        if lo[axis] >= at || hi[axis] <= at {
            return None;
        }
        // The cut is the upper side of the half below it.
        let half = |upper: bool| {
            let mut part = Self {
                lo: self.lo,
                hi: self.hi,
                ..Self::default()
            };
            match upper {
                true => part.hi[axis] = at,
                false => part.lo[axis] = at,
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
            halves: [half(true), half(false)],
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
        let halves: Vec<_> = cut.halves.into_iter().zip([true, false]).collect();
        // Waking a thread takes longer than a small half does.
        let least = if self.points.len() < 256 { 2 } else { 1 };
        let halves = halves.into_par_iter().with_min_len(least);
        let made = halves.map(|(half, upper)| half.closed(self, axis, upper).weighed());
        made.collect::<Vec<_>>().try_into().ok()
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
            let along = polygon.iter().map(|&i| whole.points[i as usize][axis]);
            let (low, high) = along.fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| {
                (low.min(p), high.max(p))
            });
            if high < at || low > at {
                let half = &mut self.halves[usize::from(low > at)];
                share.clear();
                share.extend(polygon.iter().map(|&i| half.at(whole, i)));
                of(&mut half.part).push(&share);
                continue;
            }
            for (s, sign) in [(0, -1.0), (1, 1.0)] {
                let depth = |i: u32| (whole.points[i as usize][axis] - at) * sign;
                if polygon.iter().all(|&i| depth(i) <= 0.0) {
                    continue;
                }
                share.clear();
                let next = polygon.iter().cycle().skip(1);
                for (&a, &b) in polygon.iter().zip(next) {
                    if depth(a) >= 0.0 {
                        share.push(self.halves[s].at(whole, a));
                    }
                    if depth(a) * depth(b) < 0.0 {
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
