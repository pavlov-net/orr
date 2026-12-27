//! A cage's limit surface as triangles ([`dice`]).
//!
//! Each cage face starts as one cell, or as one per corner where it has more than four, and a cell
//! splits until it stands within the error of the surface, so a tight curve takes more triangles
//! than what is nearly flat. Where the cells across an edge are finer, a cell takes the point that
//! halves its side, so triangles share whole edges and the surface has no cracks; it splits too
//! where they are finer by more than that.

use orr_math::DVec3;
use orr_pack::subd::ISOLATION_MAX;
use rustc_hash::{FxHashMap, FxHashSet};

use super::osd::{ALWAYS, Basis, ENDLESS, Field, Place, Stencils, Surface, Topology};
use super::{
    CageInput, CageValues, FaceVarying, Scheme, SubdSettings, face_starts, linear_weights,
};
use crate::bvh::closest_on_triangle;
use crate::mesh::union_root;
use crate::par::prelude::*;

/// Grid steps along an edge of a cage face.
const FULL: u32 = 1 << 16;
/// Grid steps along the side of a quad that a face without four corners splits into.
const HALF: u32 = FULL / 2;
/// The shortest side of a cell, a multiple of the four steps between its samples.
const LEAST: u32 = FULL >> 12;
/// How many cells a surface stops splitting at.
const MOST_CELLS: usize = 1 << 23;

/// A value over a cage, as a reader takes it: up to four numbers.
pub(crate) type Value = [f64; 4];

/// A cage's limit surface as triangles ([`dice`]).
pub(crate) struct Diced {
    /// The cage face each triangle is part of.
    pub(crate) faces: Vec<u32>,
    /// The point of each triangle corner, wound as the cage's faces.
    pub(crate) corners: Vec<u32>,
    /// On the surface.
    pub(crate) points: Vec<DVec3>,
    /// Unit normals of the surface, on the side its faces wind counterclockwise from. The corners
    /// at a point share one, except across a crease and where the surface comes to a tip, or where
    /// it rounds one off within less than the triangles there are wide. Zero where every triangle
    /// at a point lies on one line.
    pub(crate) normals: FaceVarying<DVec3>,
    /// The cage's values here: those per cage point are per point, the others per triangle corner.
    pub(crate) values: Vec<CageValues<Value>>,
    /// The points in terms of the cage's.
    pub(crate) stencils: Option<Stencils>,
    /// How far the limit may be from them where that is over the tolerance.
    pub(crate) over: Option<f64>,
}

/// Cuts the limit surface that `scheme` gives `cage`, without its holes, into triangles that lie
/// within `tolerance` of it. [`MOST_CELLS`], [`LEAST`] and [`ISOLATION_MAX`] can end that early,
/// and then [`Diced::over`] says so. A crease or corner that a small part of the tolerance would
/// round off is a sharp one. `points` are the cage's positions in full precision; `stencils` asks
/// for [`Diced::stencils`].
pub(crate) fn dice(
    mut cage: CageInput,
    scheme: Scheme,
    points: &[DVec3],
    values: &[CageValues<Value>],
    tolerance: f64,
    stencils: bool,
) -> Result<Diced, String> {
    let slack = tolerance / 4.0;
    let levels = levels(&cage, points, slack);
    let depth = levels.clamp(1.0, f64::from(ISOLATION_MAX)) as u8;
    let creases = cage.creases.iter_mut().map(|c| &mut c.sharpness);
    for sharpness in creases.chain(cage.corners.iter_mut().map(|c| &mut c.sharpness)) {
        if *sharpness > f32::from(depth) {
            *sharpness = ENDLESS;
        }
    }
    let settings = SubdSettings {
        isolation: depth,
        smooth_isolation: depth,
    };
    let surface = Surface::new(&cage, scheme, values, &settings)?;
    let form = Form::new(&cage, scheme, surface.topology());
    let held: Vec<[f64; 3]> = points.iter().map(DVec3::to_array).collect();
    let positions = surface.field(Basis::Vertex, &held)?;
    // How far the surface may be from the limit, which the triangles take the rest of the
    // tolerance after.
    let left = match levels > f64::from(depth) {
        true => form.bent_ends(&positions, depth),
        false => slack,
    };
    let (cells, used) = form.cells(&positions, tolerance - left.min(tolerance / 2.0));

    let breaks = form.breaks(&cells, &used);
    let sectors = form.sectors(&breaks);
    let (mut at_points, mut at_normals) = (Numbers::default(), Numbers::default());
    let mut at_values = vec![(Numbers::default(), Vec::new()); values.len()];
    let (mut corners, mut normals) = (Vec::new(), Vec::new());
    // The triangles, by the corners of the cells.
    let (mut faces, mut fans) = (Vec::new(), Vec::new());
    let mut off = 0.0f64;
    for cell in &cells {
        let first = corners.len();
        // The triangles fan out from `from`: the middle of a side where one is used, as a fan from
        // an end of that side would have a sliver along it, or else an end of the better diagonal.
        let mut from = usize::from(cell.off[1] < cell.off[0]);
        for (k, quarters) in form.sides(cell).flat_map(|k| [(k, 0), (k, 2)]) {
            let at = form.rim(cell, k, quarters);
            let (spot, ends) = form.find(at);
            if quarters != 0 {
                if !used.contains(&spot) {
                    continue;
                }
                from = corners.len() - first;
            }
            corners.push(at_points.of((spot, [0; 2]), at));
            // The corners of a smooth sector share a normal, and so do both sides of an edge where
            // it does not break.
            let side = match spot {
                Spot::Point(_) => ends.map(|c| sectors[c]),
                Spot::Edge(edge, _) if breaks.edges.contains(&(spot, edge)) => {
                    ends.map(|c| c as u32)
                }
                Spot::Edge(..) | Spot::Inside(_) => [0; 2],
            };
            normals.push(at_normals.of((spot, side), at));
            for (values, (numbers, out)) in values.iter().zip(&mut at_values) {
                // Along an edge, values join where both ends' do.
                if let CageValues::FaceVarying(v) | CageValues::Linear(v) = values {
                    out.push(numbers.of((spot, ends.map(|c| v.indices[c])), at));
                }
            }
        }
        let count = corners.len() - first;
        off = off.max(match count > form.sides(cell).len() {
            true => cell.off[0] + cell.off[1],
            false => cell.near(),
        });
        let corner = |k: usize| (first + (from + k) % count) as u32;
        fans.extend((2..count).flat_map(|k| [corner(0), corner(k - 1), corner(k)]));
        faces.extend((2..count).map(|_| cell.at.face));
    }
    let fanned = |ids: &[u32]| -> Vec<u32> { fans.iter().map(|&c| ids[c as usize]).collect() };
    let corners = fanned(&corners);

    let places = form.places(&at_points.at);
    let made = evaluate(&places, |p| positions.at(p));
    let made: Vec<DVec3> = made.into_iter().map(DVec3::from_array).collect();
    let mut slopes = evaluate(&form.places(&at_normals.at), |p| positions.slopes(p));
    if let Some((sharp, spots)) = form.sharpened(&breaks) {
        let surface = Surface::new::<Value>(&sharp, scheme, &[], &settings)?;
        let positions = surface.field(Basis::Vertex, &held)?;
        let at = at_normals.at.iter().zip(&mut slopes);
        let at: Vec<_> = at
            .filter(|(g, _)| spots.contains(&form.find(**g).0))
            .collect();
        let places: Vec<Place> = at.iter().map(|(g, _)| form.place(**g)).collect();
        for ((_, slope), sharp) in at
            .into_iter()
            .zip(evaluate(&places, |p| positions.slopes(p)))
        {
            *slope = sharp;
        }
    }
    let noise = slope_noise(&cage, points, depth);
    let normal = |[_, u, v]: [[f64; 3]; 3]| {
        let (u, v) = (DVec3::from_array(u), DVec3::from_array(v));
        let n = u.cross(v);
        match n.length() <= noise * u.length().max(v.length()) {
            true => DVec3::ZERO,
            false => n.normalize(),
        }
    };
    let mut normals = FaceVarying {
        values: slopes.into_iter().map(normal).collect(),
        indices: fanned(&normals),
    };
    lean_on_triangles(&mut normals, &corners, &made);

    let mut channels = 0..;
    let values = values
        .iter()
        .zip(at_values)
        .map(|(values, (numbers, out))| {
            let on_surface = |basis, held: &[Value], places: &[Place]| {
                let field = surface.field(basis, held)?;
                Ok::<_, String>(evaluate(places, |p| field.at(p)))
            };
            let on_corners = |values| FaceVarying {
                values,
                indices: fanned(&out),
            };
            Ok(match values {
                CageValues::Vertex(held) => {
                    CageValues::Vertex(on_surface(Basis::Vertex, held, &places)?)
                }
                CageValues::FaceVarying(v) => {
                    let basis = Basis::FaceVarying(channels.next().expect("no last channel"));
                    let made = on_surface(basis, &v.values, &form.places(&numbers.at))?;
                    CageValues::FaceVarying(on_corners(made))
                }
                CageValues::Linear(v) => {
                    let made = numbers.at.iter().map(|&g| form.linear(g, v));
                    CageValues::Linear(on_corners(made.collect()))
                }
            })
        })
        .collect::<Result<_, String>>()?;
    let stencils = stencils.then(|| surface.stencils(&places)).transpose()?;
    Ok(Diced {
        faces,
        corners,
        points: made,
        normals,
        values,
        stencils,
        over: (off > tolerance - left).then_some(off + left),
    })
}

/// How many levels a cage at `points` takes to refine, where it is not regular, to a surface no
/// farther than `slack` from the limit. A smooth rule moves a point by less than the edges at it,
/// where a sharp one keeps it, and each level halves those: once they are shorter than that, a
/// crease may as well stay sharp. Around a point with many faces the edges shrink by only a third,
/// but the patches there start out far nearer to the limit than the edges are long.
fn levels(cage: &CageInput, points: &[DVec3], slack: f64) -> f64 {
    let mut longest = 0.0f64;
    let mut first = 0;
    for &count in &cage.face_counts {
        let ring = &cage.face_indices[first..first + count as usize];
        first += count as usize;
        let last = ring[ring.len() - 1];
        let edges = std::iter::once(&last).chain(ring).zip(ring);
        let long = edges.map(|(&a, &b)| points[a as usize].distance(points[b as usize]));
        longest = long.fold(longest, f64::max);
    }
    (longest / slack).log2().ceil()
}

/// A point of the grid over a quad of a cage face: the only one of a face of four corners, or the
/// one at corner `quad` of another, between the middles of the edges there and the face's center.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct Grid {
    face: u32,
    quad: u32,
    x: u32,
    y: u32,
}

/// Where a grid point is on the cage, alike for every face it is on.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum Spot {
    /// At a cage point.
    Point(u32),
    /// So many steps along an edge from the end of lesser index.
    Edge(u32, u32),
    /// Inside a face, by one of its quads there.
    Inside(Grid),
}

/// A square of the grid from its corner `at`, or all of a triangle.
#[derive(Copy, Clone, Debug)]
struct Cell {
    at: Grid,
    /// Grid steps along its sides; [`FULL`] for a triangle.
    size: u32,
    /// The farthest a sample of the surface is from it, cut along the diagonal from its first
    /// corner and along the other.
    off: [f64; 2],
}

impl Cell {
    fn new(at: Grid, size: u32) -> Self {
        let off = [0.0; 2];
        Self { at, size, off }
    }

    /// How far off it is along the better diagonal.
    fn near(&self) -> f64 {
        self.off[0].min(self.off[1])
    }
}

/// Spots numbered as they are met, with where each was first. Two numbers with a spot tell the
/// sides of it apart.
#[derive(Clone, Default)]
struct Numbers {
    ids: FxHashMap<(Spot, [u32; 2]), u32>,
    at: Vec<Grid>,
}

impl Numbers {
    fn of(&mut self, key: (Spot, [u32; 2]), at: Grid) -> u32 {
        *self.ids.entry(key).or_insert_with(|| {
            self.at.push(at);
            self.at.len() as u32 - 1
        })
    }
}

/// Where the triangles of a surface have an edge between them: at its creases, and where it rounds
/// one off within less than their width, which a normal shared across it would spread over all of
/// them.
#[derive(Default)]
struct Breaks {
    /// The spots of each edge that breaks there, its ends among them.
    edges: FxHashSet<(Spot, u32)>,
    /// The points that every face at them has a normal of its own at.
    tips: FxHashSet<u32>,
}

/// A cage's faces under the grid.
struct Form<'a> {
    cage: &'a CageInput,
    scheme: Scheme,
    topology: Topology<'a>,
    /// [`face_starts`].
    starts: Vec<[u32; 2]>,
}

impl<'a> Form<'a> {
    fn new(cage: &'a CageInput, scheme: Scheme, topology: Topology<'a>) -> Self {
        Self {
            starts: face_starts(&cage.face_counts),
            cage,
            scheme,
            topology,
        }
    }

    /// Corner `k` of `face`, counted on around it, among the cage's.
    fn corner(&self, face: u32, k: u32) -> usize {
        let k = k % self.cage.face_counts[face as usize];
        (self.starts[face as usize][0] + k) as usize
    }

    /// The corners at the ends of each side of each face, among the cage's.
    fn face_sides(&self) -> impl Iterator<Item = [usize; 2]> {
        let faces = (0..).zip(&self.cage.face_counts);
        faces.flat_map(move |(face, &count)| {
            (0..count).map(move |k| [self.corner(face, k), self.corner(face, k + 1)])
        })
    }

    /// Where `g` is on its quad, from 0 to 1.
    fn uv(&self, g: Grid) -> [f64; 2] {
        let side = match self.cage.face_counts[g.face as usize] {
            4 => FULL,
            _ => HALF,
        };
        [g.x, g.y].map(|c| f64::from(c) / f64::from(side))
    }

    fn place(&self, g: Grid) -> Place {
        let uv = self.uv(g);
        match self.scheme {
            Scheme::CatmullClark => Place::new(self.starts[g.face as usize][1] + g.quad, uv),
            // A ptex face is a whole triangle, over which its second and third corners' weights
            // are u and v.
            Scheme::Loop => {
                let mut at = [0.0; 3];
                linear_weights(3, g.quad, uv, |k, w| at[k as usize] += w);
                Place::new(g.face, [at[1], at[2]])
            }
        }
    }

    fn places(&self, at: &[Grid]) -> Vec<Place> {
        at.iter().map(|&g| self.place(g)).collect()
    }

    /// The spot of `g`, and the face corners, among the cage's, that tell its sides apart: the
    /// corner it is at, twice, or those of the edge it is on, that of the lesser point first. Inside
    /// a face they are alike for all of it.
    fn find(&self, g: Grid) -> (Spot, [usize; 2]) {
        let Grid { face, quad, x, y } = g;
        let count = self.cage.face_counts[face as usize];
        // The side of the face it is on and how far along.
        let side = match count {
            4 if y == 0 => Some((0, x)),
            4 if x == FULL => Some((1, y)),
            4 if y == FULL => Some((2, FULL - x)),
            4 if x == 0 => Some((3, FULL - y)),
            4 => None,
            _ if y == 0 => Some((quad, x)),
            _ if x == 0 => Some((quad + count - 1, FULL - y)),
            _ => None,
        };
        let Some((k, along)) = side else {
            let (quad, x, y) = match count {
                4 => (0, x, y),
                // The quads of the face share its center, and each a side with the next.
                _ if x == HALF && y == HALF => (0, x, y),
                _ if y == HALF => ((quad + count - 1) % count, HALF, x),
                _ => (quad, x, y),
            };
            let inside = Grid { face, quad, x, y };
            return (Spot::Inside(inside), [self.corner(face, 0); 2]);
        };
        let [a, b] = [self.corner(face, k), self.corner(face, k + 1)];
        let (from, to) = (self.cage.face_indices[a], self.cage.face_indices[b]);
        let edge = self.topology.edges[a];
        match along {
            0 => (Spot::Point(from), [a; 2]),
            FULL => (Spot::Point(to), [b; 2]),
            _ if from > to => (Spot::Edge(edge, FULL - along), [b, a]),
            _ => (Spot::Edge(edge, along), [a, b]),
        }
    }

    /// Where `cells`, which use the spots `used`, break ([`Breaks`]). What stays sharp for some
    /// levels rounds off over an edge of the next, by the patches of a uniform spline.
    fn breaks(&self, cells: &[Cell], used: &FxHashSet<Spot>) -> Breaks {
        let mut breaks = Breaks::default();
        // A crease between two holes is on no cell and still counts at its ends.
        for ends in self.face_sides() {
            let edge = self.topology.edges[ends[0]];
            if self.topology.sharp_edges[edge as usize] == ALWAYS {
                let ends = ends.map(|c| Spot::Point(self.cage.face_indices[c]));
                breaks.edges.extend(ends.map(|s| (s, edge)));
            }
        }
        for cell in cells {
            let wide = |levels: u32| levels != 0 && cell.size > FULL >> levels;
            for k in self.sides(cell) {
                let (corner, _) = self.find(self.rim(cell, k, 0));
                if let Spot::Point(p) = corner
                    && wide(self.topology.sharp_points[p as usize])
                {
                    breaks.tips.insert(p);
                }
                let (middle, _) = self.find(self.rim(cell, k, 2));
                if let Spot::Edge(edge, _) = middle
                    && wide(self.topology.sharp_edges[edge as usize])
                {
                    let (end, _) = self.find(self.rim(cell, k, 4));
                    let middle = Some(middle).filter(|m| used.contains(m));
                    let spots = [corner, end].into_iter().chain(middle);
                    breaks.edges.extend(spots.map(|s| (s, edge)));
                }
            }
        }
        // With a third edge a point takes the rule of a tip.
        let points = breaks.edges.iter().filter_map(|(spot, _)| match *spot {
            Spot::Point(p) => Some(p),
            _ => None,
        });
        let mut points: Vec<u32> = points.collect();
        points.sort_unstable();
        let many = points.windows(3).filter(|w| w[0] == w[2]);
        breaks.tips.extend(many.map(|w| w[0]));
        breaks
    }

    /// The cage with what breaks sharp for good, for the normals on each side, and the spots that
    /// take them from there. None where all of it is sharp already.
    fn sharpened(&self, breaks: &Breaks) -> Option<(CageInput, FxHashSet<Spot>)> {
        let Topology {
            edges,
            sharp_edges,
            sharp_points,
            ..
        } = self.topology;
        let rounds = |levels: u32| levels != 0 && levels != ALWAYS;
        let broken = breaks.edges.iter();
        let broken = broken.filter(|(_, edge)| rounds(sharp_edges[*edge as usize]));
        let tips = breaks.tips.iter();
        let tips = tips.filter(|&&p| rounds(sharp_points[p as usize]));
        let mut spots: FxHashSet<Spot> = broken.clone().map(|(spot, _)| *spot).collect();
        spots.extend(tips.clone().map(|&p| Spot::Point(p)));
        if spots.is_empty() {
            return None;
        }
        let broken: FxHashSet<u32> = broken.map(|(_, edge)| *edge).collect();
        let sorted = |[a, b]: [u32; 2]| [a.min(b), a.max(b)];
        let sides = self.face_sides();
        let pairs = sides.filter(|ends| broken.contains(&edges[ends[0]]));
        let pairs: FxHashSet<[u32; 2]> = pairs
            .map(|ends| sorted(ends.map(|c| self.cage.face_indices[c])))
            .collect();
        let mut cage = self.cage.clone();
        let creases = cage.creases.iter_mut();
        for crease in creases.filter(|c| pairs.contains(&sorted(c.edge))) {
            crease.sharpness = ENDLESS;
        }
        let tips: FxHashSet<u32> = tips.copied().collect();
        for corner in cage.corners.iter_mut().filter(|c| tips.contains(&c.point)) {
            corner.sharpness = ENDLESS;
        }
        Some((cage, spots))
    }

    /// How far the surface may be from the limit where the cage refines to no more than `depth`
    /// levels. The last patches at a point that is not regular have its position and are near its
    /// tangents, so they stand no farther off than those of the last two levels bend.
    fn bent_ends(&self, positions: &Field<'_, 3>, depth: u8) -> f64 {
        let size = FULL >> (depth - 1);
        let mut ends = Vec::new();
        for (face, &count) in (0..).zip(&self.cage.face_counts) {
            if self.topology.holes[face as usize] != 0 {
                continue;
            }
            let (quads, side) = if count == 4 { (1, FULL) } else { (count, HALF) };
            let far = side - size;
            // A face of no four corners has a point of its own in its middle, where its quads meet.
            let corners: &[_] = match count {
                4 => &[(0, 0), (far, 0), (0, far), (far, far)],
                _ => &[(0, 0), (far, far)],
            };
            let quads = (0..quads).flat_map(|quad| corners.iter().map(move |&c| (quad, c)));
            ends.extend(quads.map(|(quad, (x, y))| Cell::new(Grid { face, quad, x, y }, size)));
        }
        let bent = ends.par_iter().map(|c| {
            let off = self.off(c, positions);
            off[0].min(off[1])
        });
        bent.reduce(|| 0.0, f64::max)
    }

    /// The smooth sector of the surface around a cage point that each face corner is in, by one
    /// corner in it, where the triangles have these `breaks`.
    fn sectors(&self, breaks: &Breaks) -> Vec<u32> {
        let points = &self.cage.face_indices;
        let mut up: Vec<u32> = (0..points.len() as u32).collect();
        let mut met: Vec<Option<[usize; 2]>> = vec![None; self.topology.sharp_edges.len()];
        for ends in self.face_sides() {
            let edge = self.topology.edges[ends[0]];
            let across = &mut met[edge as usize];
            let Some(across) = *across else {
                *across = Some(ends);
                continue;
            };
            for (c, d) in ends.into_iter().flat_map(|c| across.map(|d| (c, d))) {
                let point = points[c];
                let whole = !breaks.tips.contains(&point)
                    && !breaks.edges.contains(&(Spot::Point(point), edge));
                if point == points[d] && whole {
                    let [c, d] = [c, d].map(|c| union_root(&mut up, c as u32));
                    up[c.max(d) as usize] = c.min(d);
                }
            }
        }
        (0..points.len() as u32)
            .map(|c| union_root(&mut up, c))
            .collect()
    }

    /// `values` at `g`, linear over its face.
    fn linear(&self, g: Grid, values: &FaceVarying<Value>) -> Value {
        let mut sum = [0.0; 4];
        let count = self.cage.face_counts[g.face as usize];
        linear_weights(count, g.quad, self.uv(g), |k, w| {
            let value = values.values[values.indices[self.corner(g.face, k)] as usize];
            sum.iter_mut().zip(value).for_each(|(s, v)| *s += w * v);
        });
        sum
    }

    /// The cells of the surface at `positions`, and the corners they use.
    fn cells(&self, positions: &Field<'_, 3>, tolerance: f64) -> (Vec<Cell>, FxHashSet<Spot>) {
        let mut made = Vec::new();
        for (face, &n) in (0..).zip(&self.cage.face_counts) {
            if self.topology.holes[face as usize] != 0 {
                continue;
            }
            let (quads, size) = if n > 4 { (n, HALF) } else { (1, FULL) };
            let (x, y) = (0, 0);
            made.extend((0..quads).map(|quad| Cell::new(Grid { face, quad, x, y }, size)));
        }
        let mut done: Vec<Cell> = Vec::new();
        let mut used: FxHashSet<Spot> = FxHashSet::default();
        while !made.is_empty() {
            made.par_iter_mut()
                .for_each(|c| c.off = self.off(c, positions));
            for c in &made {
                used.extend(self.sides(c).map(|k| self.find(self.rim(c, k, 0)).0));
            }
            done.append(&mut made);
            let far = |c: &Cell| c.near() > tolerance && c.size > LEAST;
            let room = done.len() + 3 * done.iter().filter(|c| far(c)).count() <= MOST_CELLS;
            // Triangles from the middle of a side lie between the two ways to cut the cell, but for
            // how far that point is off its side, which can be away from the surface.
            let uneven = |c: &Cell| {
                self.sides(c).any(|k| {
                    let uses = |quarters| used.contains(&self.find(self.rim(c, k, quarters)).0);
                    uses(1) || uses(3) || (c.off[0] + c.off[1] > tolerance && uses(2))
                })
            };
            let splits = done.par_iter().map(|c| room && far(c) || uneven(c));
            let mut splits = splits.collect::<Vec<bool>>().into_iter();
            done.retain(|c| {
                let splits = splits.next() == Some(true);
                if splits {
                    made.extend(self.split(c));
                }
                !splits
            });
        }
        done.sort_unstable_by_key(|c| (c.at.face, c.at.quad, c.at.y, c.at.x));
        (done, used)
    }

    fn triangle(&self, cell: &Cell) -> bool {
        cell.size == FULL && self.cage.face_counts[cell.at.face as usize] == 3
    }

    fn sides(&self, cell: &Cell) -> std::ops::Range<u32> {
        0..if self.triangle(cell) { 3 } else { 4 }
    }

    /// The point `quarters` of the way along side `k` of `cell`.
    fn rim(&self, cell: &Cell, k: u32, quarters: u32) -> Grid {
        let Cell { at, size, .. } = *cell;
        let step = size / 4 * quarters;
        if self.triangle(cell) {
            // Half of a side is on the quad at each of its ends.
            let (quad, x, y) = match step > HALF {
                true => ((k + 1) % 3, 0, FULL - step),
                false => (k, step, 0),
            };
            return Grid { quad, x, y, ..at };
        }
        let (x, y) = match k {
            0 => (step, 0),
            1 => (size, step),
            2 => (size - step, size),
            _ => (0, size - step),
        };
        Grid {
            x: at.x + x,
            y: at.y + y,
            ..at
        }
    }

    fn split(&self, cell: &Cell) -> Vec<Cell> {
        let Cell { at, size, .. } = *cell;
        let half = size / 2;
        if self.triangle(cell) {
            let quads = (0..3).map(|quad| Cell::new(Grid { quad, ..at }, half));
            return quads.collect();
        }
        let quarters = [(0, 0), (half, 0), (0, half), (half, half)];
        let quarters = quarters.map(|(x, y)| {
            let (x, y) = (at.x + x, at.y + y);
            Cell::new(Grid { x, y, ..at }, half)
        });
        quarters.to_vec()
    }

    /// The farthest `cell` is from the surface at samples a quarter of its sides apart
    /// ([`Cell::off`]). Along a line across it the surface is near a cubic, which
    /// can meet the cell halfway and still leave it on both sides.
    fn off(&self, cell: &Cell, positions: &Field<'_, 3>) -> [f64; 2] {
        let square = |at: Grid, steps: u32| {
            let step = if self.triangle(cell) { HALF } else { cell.size } / steps;
            let grid = (0..=steps).flat_map(move |j| (0..=steps).map(move |i| (i, j)));
            grid.map(move |(i, j)| Grid {
                x: at.x + i * step,
                y: at.y + j * step,
                ..at
            })
        };
        let sample = |at: &[Grid]| -> Vec<DVec3> {
            let points = positions.at(&self.places(at)).into_iter();
            points.map(DVec3::from_array).collect()
        };
        // The farthest of `points` from the nearer of `triangles`.
        let farthest = |points: &[DVec3], triangles: &[[DVec3; 3]]| {
            let off = points.iter().map(|&p| {
                let to = triangles.iter().map(|&t| {
                    let [a, b, c] = closest_on_triangle(p, t);
                    p.distance(a * t[0] + b * t[1] + c * t[2])
                });
                to.fold(f64::INFINITY, f64::min)
            });
            off.fold(0.0, f64::max)
        };
        if self.triangle(cell) {
            let quads = (0..3).map(|quad| Grid { quad, ..cell.at });
            let points = sample(&quads.flat_map(|g| square(g, 2)).collect::<Vec<_>>());
            // Each of the quads starts at its corner.
            let flat = [0, 9, 18].map(|i| points[i]);
            return [farthest(&points, &[flat]); 2];
        }
        let points = sample(&square(cell.at, 4).collect::<Vec<_>>());
        let [a, b, c, d] = [0, 4, 24, 20].map(|i| points[i]);
        let cuts = [[[a, b, c], [a, c, d]], [[a, b, d], [b, c, d]]];
        cuts.map(|cut| farthest(&points, &cut))
    }
}

/// How far off a derivative of the surface of `cage`, at `points`, can be by rounding. Its terms
/// are the positions a patch combines, at most twenty, refined over a few levels, times weights
/// whose sizes sum to at most 8 per patch side, and each level halves a patch.
fn slope_noise(cage: &CageInput, points: &[DVec3], depth: u8) -> f64 {
    let held = cage.face_indices.iter().map(|&p| points[p as usize]);
    let most = held.fold(0.0, |a: f64, p| a.max(p.abs().max_element()));
    512.0 * f64::from(1u32 << depth) * f64::EPSILON * most
}

/// Gives the normals that are zero, where points of the cage coincide and leave the surface without
/// two directions, those of the triangles that take them.
fn lean_on_triangles(normals: &mut FaceVarying<DVec3>, corners: &[u32], points: &[DVec3]) {
    let zero: Vec<bool> = normals.values.iter().map(|&n| n == DVec3::ZERO).collect();
    if !zero.contains(&true) {
        return;
    }
    let of = normals.indices.as_chunks::<3>().0;
    for (of, corners) in of.iter().zip(corners.as_chunks::<3>().0) {
        let [a, b, c] = corners.map(|p| points[p as usize]);
        for &n in of.iter().filter(|&&n| zero[n as usize]) {
            normals.values[n as usize] += (b - a).cross(c - a);
        }
    }
    for (n, _) in normals.values.iter_mut().zip(zero).filter(|(_, z)| *z) {
        *n = n.normalize_or_zero();
    }
}

/// What `at` gives for `places`, in order.
fn evaluate<T: Send>(places: &[Place], at: impl Fn(&[Place]) -> Vec<T> + Send + Sync) -> Vec<T> {
    places.par_chunks(1024).flat_map_iter(at).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use orr_math::{Vec2, Vec3};

    use super::super::build::tests::{cube, test_cage};
    use super::super::{CageUv, Crease, UvLinear, osd, ptex_count};
    use super::*;

    fn diced(cage: &CageInput, values: &[CageValues<Value>], tolerance: f64) -> Diced {
        let points: Vec<DVec3> = cage.positions.iter().map(|p| p.as_dvec3()).collect();
        let cage = cage.clone();
        dice(cage, Scheme::CatmullClark, &points, values, tolerance, true).unwrap()
    }

    /// The points and normals of each triangle.
    fn triangles(d: &Diced) -> impl Iterator<Item = [[DVec3; 3]; 2]> {
        let points = d.corners.as_chunks::<3>().0.iter();
        let normals = d.normals.indices.as_chunks::<3>().0.iter();
        points.zip(normals).map(|(p, n)| {
            let normals = n.map(|n| d.normals.values[n as usize]);
            [p.map(|p| d.points[p as usize]), normals]
        })
    }

    fn area([a, b, c]: [DVec3; 3]) -> DVec3 {
        (b - a).cross(c - a) / 2.0
    }

    /// Every side of a triangle is a side of another, wound the other way, but for those of faces
    /// that aren't `closed`, and the triangles turn about as the surface does.
    fn check_whole(d: &Diced, closed: impl Fn(u32) -> bool) {
        assert_eq!(d.over, None);
        let mut sides = HashSet::new();
        let ring = |t: &[u32; 3]| [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])];
        let corners = d.corners.as_chunks::<3>().0;
        for side in corners.iter().flat_map(ring) {
            assert!(sides.insert(side), "side {side:?} is met twice");
        }
        for (t, &face) in corners.iter().zip(&d.faces) {
            for (a, b) in ring(t).into_iter().filter(|_| closed(face)) {
                assert!(sides.contains(&(b, a)), "a crack at {a} {b} of face {face}");
            }
        }
        for [points, normals] in triangles(d) {
            let flat = area(points).normalize();
            for n in normals {
                assert!(n.dot(flat) > 0.5, "{n} on a triangle facing {flat}");
            }
        }
    }

    /// Adds an octahedron at `at`.
    fn octahedron(c: &mut CageInput, at: Vec3) {
        let base = c.positions.len() as u32;
        let axes = [Vec3::X, Vec3::Y, Vec3::Z];
        c.positions
            .extend(axes.iter().flat_map(|&a| [at + a, at - a]));
        for corner in 0..8u32 {
            let ends = [0, 1, 2].map(|k| base + 2 * k + (corner >> k & 1));
            let [x, y, z] = ends;
            let odd = corner.count_ones() % 2 == 1;
            c.face_counts.push(3);
            c.face_indices
                .extend(if odd { [x, z, y] } else { [x, y, z] });
        }
    }

    /// The triangles share whole edges, and are as near to OpenSubdiv's limit as asked.
    #[test]
    fn triangles_meet_and_stand_within_the_tolerance() {
        let mut cage = CageInput {
            uvs: Vec::new(),
            colors: Vec::new(),
            ..test_cage()
        };
        // The octahedron and the cube have no edges of the surface.
        let own = cage.face_counts.len();
        octahedron(&mut cage, Vec3::new(0.0, -6.0, 0.0));
        let top = cage.positions.len() as u32 - 1;
        cage.creases.push(Crease {
            edge: [top, top - 2],
            sharpness: 3.0,
        });
        let stars = own - 7;
        let closed =
            |face: u32| face as usize >= own || (stars..stars + 6).contains(&(face as usize));
        let ptex: u32 = cage.face_counts.iter().map(|&c| ptex_count(c)).sum();
        let holes = cage.holes.iter().map(|&h| {
            let before = &cage.face_counts[..h as usize];
            before.iter().map(|&c| ptex_count(c)).sum::<u32>()
        });
        let holes: Vec<u32> = holes.collect();
        let at: Vec<(u32, f32, f32)> = (0..600u32)
            .map(|i| {
                let part = |k: f32| (i as f32 * k).fract();
                (i * 7 % ptex, part(0.618_034), part(0.754_877_7))
            })
            .filter(|a| !holes.contains(&a.0))
            .collect();
        let deep = SubdSettings {
            isolation: ISOLATION_MAX,
            smooth_isolation: ISOLATION_MAX,
        };
        let limit = osd::limit(&cage, &deep, &at).points;
        for tolerance in [0.05, 0.004] {
            let d = diced(&cage, &[], tolerance);
            check_whole(&d, closed);
            let bvh = crate::bvh::Bvh::new(triangles(&d).map(|t| t[0]).collect());
            for (p, at) in limit.iter().zip(&at) {
                let p = Vec3::from(*p).as_dvec3();
                let off = bvh.nearest(p, f64::INFINITY);
                assert!(off <= tolerance, "{at:?} is {off} off");
            }
        }
    }

    /// Loop's surface has a point of valence 6 at half of it and a twelfth of those around, and one
    /// of valence 4 at $1/(1 + 32\beta/3)$ of it, its $\beta$ being
    /// $(5/8 - (3/8 + \cos(\pi/2)/4)^2)/4$.
    #[test]
    fn a_loop_surface_goes_through_its_limit_points() {
        // A net of triangles in the plane but for one point.
        const N: u32 = 6;
        let point = |i: u32, j: u32| j * (N + 1) + i;
        let mut net = CageInput::default();
        for (j, i) in (0..=N).flat_map(|j| (0..=N).map(move |i| (j, i))) {
            let height = if (i, j) == (3, 3) { 1.0 } else { 0.0 };
            net.positions.push(Vec3::new(i as f32, j as f32, height));
        }
        for (j, i) in (0..N).flat_map(|j| (0..N).map(move |i| (j, i))) {
            let [a, b] = [point(i, j), point(i + 1, j)];
            let [c, d] = [point(i, j + 1), point(i + 1, j + 1)];
            net.face_counts.extend([3; 2]);
            net.face_indices.extend([a, b, d, a, d, c]);
        }
        let mut round = CageInput::default();
        octahedron(&mut round, Vec3::ZERO);
        let beta = (5.0 / 8.0 - 9.0 / 64.0) / 4.0;
        let tip = 1.0 / (1.0 + 32.0 * beta / 3.0);
        for (cage, top, closed) in [
            (net, DVec3::new(3.0, 3.0, 0.5), false),
            (round, DVec3::new(0.0, 0.0, tip), true),
        ] {
            let points: Vec<DVec3> = cage.positions.iter().map(|p| p.as_dvec3()).collect();
            let corners = CageValues::Linear(FaceVarying {
                values: points.iter().map(|p| p.extend(1.0).to_array()).collect(),
                indices: cage.face_indices.clone(),
            });
            let make = |tolerance| {
                let values = std::slice::from_ref(&corners);
                dice(cage.clone(), Scheme::Loop, &points, values, tolerance, true).unwrap()
            };
            let d = make(0.004);
            check_whole(&d, |_| closed);
            let off = |p: &DVec3| p.distance(top);
            let nearest = d.points.iter().map(off).fold(f64::INFINITY, f64::min);
            assert!(nearest < 1e-9, "{nearest} off {top}");
            // A finer cut of the surface lies on this one.
            let bvh = crate::bvh::Bvh::new(triangles(&d).map(|t| t[0]).collect());
            for p in make(0.0005).points {
                assert!(bvh.nearest(p, f64::INFINITY) < 0.0045, "{p}");
            }
            // What is linear over a face is on it.
            let CageValues::Linear(linear) = &d.values[0] else {
                panic!("values change how they interpolate")
            };
            for (face, corners) in d.faces.iter().zip(linear.indices.as_chunks::<3>().0) {
                let ring = &cage.face_indices[3 * *face as usize..][..3];
                let ring = [0, 1, 2].map(|k| points[ring[k] as usize]);
                for [x, y, z, w] in corners.map(|c| linear.values[c as usize]) {
                    let p = DVec3::new(x, y, z);
                    let [a, b, c] = closest_on_triangle(p, ring);
                    let on = a * ring[0] + b * ring[1] + c * ring[2];
                    assert!(p.distance(on) < 1e-9 && (w - 1.0).abs() < 1e-9, "{p}");
                }
            }
        }
    }

    /// A cube of side 2 whose edges are this sharp.
    fn sharp_cube(sharpness: f32) -> CageInput {
        let mut c = CageInput::default();
        cube(&mut c, Vec3::ZERO);
        let faces = c.face_indices.as_chunks::<4>().0.iter();
        let edges = faces.flat_map(|f| [0, 1, 2, 3].map(|k| [f[k], f[(k + 1) % 4]]));
        let edges = edges.filter(|e| e[0] < e[1]);
        c.creases = edges.map(|edge| Crease { edge, sharpness }).collect();
        c
    }

    /// Normals part where the surface has a crease and nowhere else.
    #[test]
    fn normals_part_at_creases_alone() {
        let round = diced(&sharp_cube(0.0), &[], 0.001);
        assert_eq!(round.normals.values.len(), round.points.len());
        for (p, &n) in round.corners.iter().zip(&round.normals.indices) {
            let out = round.points[*p as usize].normalize();
            assert!(round.normals.values[n as usize].dot(out) > 0.9);
        }
        // An edge that rounds off within the tolerance breaks as a crease does.
        for (sharpness, tolerance) in [(10.0, 0.001), (7.0, 0.1), (4.0, 0.1)] {
            let sharp = diced(&sharp_cube(sharpness), &[], tolerance);
            assert_eq!((sharp.faces.len(), sharp.points.len()), (12, 8));
            for [points, normals] in triangles(&sharp) {
                let flat = area(points).normalize();
                assert!(normals.iter().all(|n| n.distance(flat) < 1e-9));
            }
        }
    }

    /// Two faces between a crease and the boundary, at a point of the boundary, meet in a tip: each
    /// has a normal of its own there. The last patches there are off by a part of their size,
    /// however deep they are.
    #[test]
    fn faces_at_a_tip_have_their_own_normals() {
        // Four faces around point 0, whose sides are the points 1 to 5.
        let mut fan = CageInput::default();
        let turn = |k: f32| Vec2::from_angle(k * std::f32::consts::FRAC_PI_3);
        fan.positions.push(Vec3::ZERO);
        let sides = [0.0, 0.5, -0.3, 0.4, 0.0];
        fan.positions.extend(
            (0u8..)
                .zip(sides)
                .map(|(k, z)| turn(f32::from(k)).extend(z)),
        );
        fan.positions
            .extend((0u8..4).map(|k| (1.7 * turn(f32::from(k) + 0.5)).extend(0.1)));
        for k in 1..5 {
            fan.face_counts.push(4);
            fan.face_indices.extend([0, k, k + 5, k + 1]);
        }
        fan.creases.push(Crease {
            edge: [0, 3],
            sharpness: 10.0,
        });
        let made = diced(&fan, &[], 0.002);
        assert_eq!(made.over, None);
        let mut tips = 0;
        for [points, normals] in triangles(&made) {
            if let Some(k) = points.iter().position(|p| p.length() < 1e-9) {
                let turned = normals[k].angle_between(area(points)).to_degrees();
                assert!(turned < 10.0, "{turned} degrees");
                tips += 1;
            }
        }
        assert!(tips >= 4);
        let over = |tolerance| diced(&fan, &[], tolerance).over;
        assert_eq!(over(1e-4), None);
        assert!(over(4e-5).is_some_and(|off| (4e-5..8e-5).contains(&off)));
    }

    /// An edge that is sharp for `s` levels takes the smooth rule after them. In the middle of a
    /// cube's edge the crossing curve is then the uniform B-spline over points at the edge and
    /// `2^-s` of the half side in from it, whose middle point has a sixth of each of those. An
    /// edge that rounds off less than the tolerance is sharp.
    #[test]
    fn a_crease_rounds_over_as_its_sharpness_says() {
        for sharpness in [1, 3, 6] {
            let half = 1.0 - (1.0 / 3.0) * 0.5f64.powi(sharpness);
            let round = diced(&sharp_cube(sharpness as f32), &[], 3e-3);
            let off = |p: &DVec3| p.distance(DVec3::new(-half, 0.0, -half));
            let nearest = round.points.iter().map(off).fold(f64::INFINITY, f64::min);
            assert!(nearest < 3e-3, "{nearest} off with sharpness {sharpness}");
            assert_eq!(round.normals.values.len(), round.points.len());
        }
    }

    /// Values land where the cage's interpolation puts them: a face-varying channel that is linear
    /// everywhere is the linear one, and positions given as values are the points.
    #[test]
    fn values_follow_their_interpolation() {
        let mut cage = test_cage();
        cage.uv_linear = UvLinear::All;
        octahedron(&mut cage, Vec3::new(0.0, -6.0, 0.0));
        cage.uvs = vec![CageUv {
            values: CageValues::Linear(FaceVarying::<Vec2>::default()),
            set: 0,
            faces: Vec::new(),
        }];
        let at_points: Vec<Value> = cage
            .positions
            .iter()
            .map(|p| p.as_dvec3().extend(1.0).to_array())
            .collect();
        let on_corners = FaceVarying {
            values: at_points.clone(),
            indices: cage.face_indices.clone(),
        };
        let values = [
            CageValues::Vertex(at_points),
            CageValues::FaceVarying(on_corners.clone()),
            CageValues::Linear(on_corners),
        ];
        let d = diced(&cage, &values, 0.02);
        let [
            CageValues::Vertex(points),
            CageValues::FaceVarying(varying),
            CageValues::Linear(linear),
        ] = &d.values[..]
        else {
            panic!("values change how they interpolate")
        };
        let near = |a: Value, b: Value| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-5);
        for (v, p) in points.iter().zip(&d.points) {
            assert!(near(*v, p.extend(1.0).to_array()));
        }
        for (&a, &b) in varying.indices.iter().zip(&linear.indices) {
            let (a, b) = (varying.values[a as usize], linear.values[b as usize]);
            assert!(near(a, b), "{a:?} smooth, {b:?} linear");
        }
        let stencils = d.stencils.as_ref().unwrap();
        for (i, p) in d.points.iter().enumerate() {
            let made = stencils.of(i);
            let made: DVec3 = made.map(|(k, w)| w * cage.positions[k].as_dvec3()).sum();
            assert!(made.distance(*p) < 1e-4);
        }
    }

    /// A face whose side has shrunk to a point leaves the surface no tangent along it.
    #[test]
    fn a_collapsed_side_takes_the_triangles_normal() {
        let c = CageInput {
            positions: [[0.0, 0.0], [1.0, 0.0], [0.5, 1.0], [0.5, 1.0]]
                .map(|[x, y]| Vec3::new(x, y, 0.0))
                .to_vec(),
            face_counts: vec![4],
            face_indices: vec![0, 1, 2, 3],
            ..CageInput::default()
        };
        let d = diced(&c, &[], 0.001);
        let mut sum = 0.0;
        for [points, normals] in triangles(&d) {
            let own = area(points).length();
            sum += own;
            for n in normals {
                assert!(own < 1e-9 || n.distance(DVec3::Z) < 1e-6, "{n}");
            }
        }
        assert!((sum - 0.5).abs() < 1e-6, "{sum}");
    }
}
