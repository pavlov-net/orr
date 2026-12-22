//! Turns a canvas into solids: its cells side by side in one slab, with beveled edges.

use std::collections::hash_map::Entry;
use std::f64::consts::{FRAC_PI_2, TAU};

use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay::{Overlay, ShapeType};
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::i_float::int::angle::Angle;
use i_overlay::i_float::int::point::IntPoint;
use i_overlay::mesh::int::arc::ArcOptions;
use i_overlay::mesh::int::outline::offset::IntOutlineOffset;
use i_overlay::mesh::int::style::{IntLineJoin, IntOutlineStyle};
use orr::math::{DVec2, DVec3};
use rustc_hash::{FxHashMap, FxHashSet};
use spade::handles::{FixedFaceHandle, InnerTag};
use spade::{ConstrainedDelaunayTriangulation, Point2, Triangulation};

use crate::arrange::{Arrangement, Near, WELD};
use crate::blend::Rgba;
use crate::canvas::{Canvas, Cell, Grid, Region, Shapes};

/// How outlines become solids. Lengths are in composition units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Solid {
    /// Front to back.
    pub depth: f64,
    /// The radius of the rounded edges, at most half the depth; 0 leaves them sharp.
    pub bevel: f64,
    /// How far a chord may be from the curve it stands for. Gaps no wider than this close.
    pub tolerance: f64,
}

/// The turn between faces of a corner that shades as an edge.
const CREASE: f64 = 40.0;

/// Triangles with their own corners, y up, in composition units from the frame's middle.
#[derive(Debug, Default)]
pub(crate) struct Mesh {
    pub(crate) positions: Vec<DVec3>,
    pub(crate) previous: Vec<DVec3>,
    pub(crate) normals: Vec<DVec3>,
    /// Over the frame, from its top left.
    pub(crate) uvs: Vec<DVec2>,
    /// sRGB encoded, not premultiplied.
    pub(crate) colors: Vec<Rgba>,
    pub(crate) indices: Vec<u32>,
}

/// What the cells of a body are made of, which says where they need walls of their own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Matter {
    /// Seen from outside only: closed towards all that shows it.
    Opaque,
    /// A veil without an inside: closed at the silhouette alone.
    Translucent,
    /// Light bends into it and out of it: closed towards all that light passes.
    Glass,
}

/// A cell's body, by the look of its layer and its paint.
pub(crate) type Bodies<'a> = &'a dyn Fn(&Cell) -> usize;

type Cdt = ConstrainedDelaunayTriangulation<Point2<f64>>;

fn points(contour: &[IntPoint<i32>]) -> Vec<DVec2> {
    let point = |p: &IntPoint<i32>| DVec2::new(p.x.into(), p.y.into());
    contour.iter().map(point).collect()
}

fn turn(radians: f64) -> Angle {
    Angle::from_bits((radians / TAU * f64::from(u32::MAX)) as u32)
}

/// `shapes` grown by `by` grid units, or shrunk where it is negative.
fn offset(shapes: &Shapes, by: f64, join: IntLineJoin) -> Shapes {
    // At a turn this small a bevel is within a grid unit of the miter, whose sides are too close
    // to parallel for grid points to say where they meet.
    let straight = (8.0 / by.abs()).sqrt();
    let style = IntOutlineStyle::new(by.round() as i32)
        .line_join(join)
        .miter_min_turn(turn(straight));
    shapes
        .outline(&style)
        .expect("the grid leaves room for a bevel around the frame")
}

/// Leaves out the points of `contour` that are within `tolerance` of the line between those it
/// keeps.
fn simplify(contour: &mut Vec<IntPoint<i32>>, tolerance: f64) {
    let all = points(contour);
    let mut kept = vec![0];
    for next in 2..=all.len() {
        let from = kept[kept.len() - 1];
        let line = [all[from], all[next % all.len()]];
        let near = |i: usize| {
            let [a, b] = line;
            let t = (all[i] - a).dot(b - a) / (b - a).length_squared();
            all[i].distance(a.lerp(b, t.clamp(0.0, 1.0))) <= tolerance
        };
        if !(from + 1..next).all(near) {
            kept.push(next - 1);
        }
    }
    if kept.len() >= 3 {
        *contour = kept.into_iter().map(|i| contour[i]).collect();
    }
}

/// A flat triangulation of the slab's front and the cell of each triangle.
struct Front {
    points: Vec<DVec2>,
    triangles: Vec<([u32; 3], u32)>,
}

impl Front {
    /// Triangulates the plane along the outlines of `cells`, `whole` and `rings`, so that
    /// neighbors share their edges, and keeps what is in a cell or in `whole`.
    fn new(cells: &[Cell], whole: &Region, rings: &[Shapes]) -> Self {
        let outlines: Vec<Vec<DVec2>> = std::iter::once(&whole.shapes)
            .chain(cells.iter().map(|c| &c.region.shapes))
            .chain(rings)
            .flatten()
            .flatten()
            .map(|c| points(c))
            .collect();
        let cut = Arrangement::new(outlines.iter().map(Vec::as_slice));
        let cdt = Cdt::bulk_load_cdt(
            cut.points.iter().map(|p| Point2::new(p.x, p.y)).collect(),
            cut.lines.iter().map(|l| l.map(|i| i as usize)).collect(),
        )
        .expect("grid coordinates are finite, and none is too small to compute with");
        // Faces that no outline parts are in one cell.
        let mut cell_of: Vec<Option<u32>> = vec![None; cdt.num_all_faces()];
        let mut seen = vec![false; cdt.num_all_faces()];
        let mut unowned: Vec<FixedFaceHandle<InnerTag>> = Vec::new();
        for start in cdt.inner_faces() {
            if seen[start.index()] {
                continue;
            }
            seen[start.index()] = true;
            let mut part = vec![start.fix()];
            let mut next = 0;
            while next < part.len() {
                for e in cdt.face(part[next]).adjacent_edges() {
                    if let Some(f) = e.rev().face().as_inner()
                        && !e.is_constraint_edge()
                        && !seen[f.index()]
                    {
                        seen[f.index()] = true;
                        part.push(f.fix());
                    }
                }
                next += 1;
            }
            let area = |f: &FixedFaceHandle<InnerTag>| cdt.face(*f).area();
            let largest = part.iter().max_by(|a, b| area(a).total_cmp(&area(b)));
            let Some(middle) = largest.map(|&f| cdt.face(f).center()) else {
                continue;
            };
            if let Some(i) = cells
                .iter()
                .position(|c| c.region.contains(middle.x, middle.y))
            {
                for f in part {
                    cell_of[f.index()] = Some(i as u32);
                }
            } else if whole.contains(middle.x, middle.y) {
                unowned.extend(part);
            }
        }
        // A closed gap goes to the cells beside it.
        while !unowned.is_empty() {
            let before = unowned.len();
            let mut found = Vec::new();
            unowned.retain(|&f| {
                let owner = cdt
                    .face(f)
                    .adjacent_edges()
                    .into_iter()
                    .filter_map(|e| Some((e.length_2(), cell_of[e.rev().face().index()]?)))
                    .max_by(|a, b| a.0.total_cmp(&b.0));
                found.extend(owner.map(|(_, cell)| (f, cell)));
                owner.is_none()
            });
            for (f, cell) in found {
                cell_of[f.index()] = Some(cell);
            }
            if unowned.len() == before {
                break;
            }
        }
        Self {
            points: cdt
                .vertices()
                .map(|v| DVec2::new(v.position().x, v.position().y))
                .collect(),
            triangles: cdt
                .inner_faces()
                .filter_map(|f| {
                    let cell = cell_of[f.index()]?;
                    Some((f.vertices().map(|v| v.index() as u32), cell))
                })
                .collect(),
        }
    }

    /// Halves edges until the colors between their ends are as close to the paint as 8 bits
    /// tell. A halved edge is halved for both its triangles.
    fn refine(&mut self, cells: &[Cell], grid: &Grid) {
        let color = |p: DVec2, cell: u32| cells[cell as usize].paint.at(grid.point(p.x, p.y));
        let key = |a: u32, b: u32| (a.min(b), a.max(b));
        loop {
            let mut halves: FxHashMap<(u32, u32), Option<u32>> = FxHashMap::default();
            for &(corners, cell) in &self.triangles {
                if cells[cell as usize].paint.is_flat() {
                    continue;
                }
                for i in 0..3 {
                    let (a, b) = key(corners[i], corners[(i + 1) % 3]);
                    let [p, q] = [a, b].map(|i| self.points[i as usize]);
                    let middle = color(p.midpoint(q), cell);
                    if differs(mix(color(p, cell), color(q, cell)), middle) {
                        halves.insert((a, b), None);
                    }
                }
            }
            if halves.is_empty() {
                return;
            }
            for (&(a, b), half) in &mut halves {
                *half = Some(self.points.len() as u32);
                let middle = self.points[a as usize].midpoint(self.points[b as usize]);
                self.points.push(middle);
            }
            let mut triangles = Vec::with_capacity(2 * self.triangles.len());
            for &([a, b, c], cell) in &self.triangles {
                let half = |a, b| halves.get(&key(a, b)).copied().flatten();
                let mut push = |t: [u32; 3]| triangles.push((t, cell));
                // Turned so that the first edge is halved, and the last isn't where one isn't.
                let turned = [[a, b, c], [b, c, a], [c, a, b]]
                    .into_iter()
                    .map(|[a, b, c]| ([a, b, c], [half(a, b), half(b, c), half(c, a)]))
                    .find(|(_, h)| matches!(h, [Some(_), _, None] | [Some(_), Some(_), Some(_)]));
                match turned {
                    None => push([a, b, c]),
                    Some(([a, b, c], [Some(ab), Some(bc), Some(ca)])) => {
                        push([a, ab, ca]);
                        push([ab, b, bc]);
                        push([ca, bc, c]);
                        push([ab, bc, ca]);
                    }
                    Some(([a, b, c], [Some(ab), Some(bc), _])) => {
                        push([ab, b, bc]);
                        push([a, ab, bc]);
                        push([a, bc, c]);
                    }
                    Some(([a, b, c], [ab, ..])) => {
                        let ab = ab.unwrap_or(a);
                        push([a, ab, c]);
                        push([ab, b, c]);
                    }
                }
            }
            self.triangles = triangles;
        }
    }
}

/// The mean of two colors in linear light, which is what a triangle shows between them.
fn mix(a: Rgba, b: Rgba) -> Rgba {
    let linear = orr_color::srgb_decode;
    std::array::from_fn(|i| {
        if i == 3 {
            0.5 * (a[i] + b[i])
        } else {
            orr_color::srgb_encode(0.5 * (linear(a[i]) + linear(b[i])))
        }
    })
}

fn differs(a: Rgba, b: Rgba) -> bool {
    a.iter().zip(b).any(|(a, b)| (a - b).abs() > 1.0 / 255.0)
}

/// Rings a bevel is made of.
const RINGS: u32 = 6;

impl Solid {
    /// The mesh of each body, of the cells `body` puts in it.
    pub(crate) fn build(
        &self,
        canvas: &Canvas,
        grid: &Grid,
        matters: &[Matter],
        body: Bodies<'_>,
    ) -> Vec<Mesh> {
        let solid = self;
        let cells = &canvas.cells;
        if cells.is_empty() {
            return matters.iter().map(|_| Mesh::default()).collect();
        }
        let bevel = solid.bevel * grid.scale;
        let tolerance = solid.tolerance * grid.scale;
        let mut all = Overlay::new(cells.len());
        for c in cells {
            all.add_source(&c.region.shapes, ShapeType::Subject);
        }
        let united = all.overlay(OverlayRule::Subject, FillRule::NonZero);
        // Two curves along each other can leave gaps between their chords. Miters give the
        // corners back as they were.
        let miter = IntLineJoin::Miter(Angle::from_bits(0));
        let grown = offset(&united, tolerance, miter);
        let whole = Region::new(offset(&grown, -tolerance, miter));
        let rings: Vec<Shapes> = if bevel > 0.0 {
            (1..=RINGS)
                .map(|k| {
                    let angle = FRAC_PI_2 * f64::from(k) / f64::from(RINGS);
                    let by = bevel * (1.0 - angle.cos());
                    let step = 2.0 * (1.0 - (tolerance / by).min(1.0)).acos();
                    let join = IntLineJoin::Round(ArcOptions {
                        max_step: turn(step),
                        rotation_precision: 32,
                    });
                    let mut ring = offset(&whole.shapes, -by, join);
                    for contour in ring.iter_mut().flatten() {
                        simplify(contour, 0.5 * tolerance);
                    }
                    ring
                })
                .collect()
        } else {
            Vec::new()
        };
        let mut front = Front::new(cells, &whole, &rings);
        front.refine(cells, grid);
        let half = 0.5 * solid.depth;
        // How far the front rises at each point from the slab's middle.
        let heights: Vec<f64> = if bevel > 0.0 {
            let edges = whole.shapes.iter().flatten().flat_map(|c| {
                let points = points(c);
                (0..points.len()).map(move |i| [points[i], points[(i + 1) % points.len()]])
            });
            let edge = Near::new(edges.collect(), bevel);
            front
                .points
                .iter()
                .map(|&p| {
                    let d = edge.distance(p);
                    if d >= bevel - WELD {
                        half
                    } else if d <= WELD {
                        half - solid.bevel
                    } else {
                        let r = 1.0 - d / bevel;
                        half - solid.bevel + solid.bevel * (1.0 - r * r).sqrt()
                    }
                })
                .collect()
        } else {
            vec![half; front.points.len()]
        };
        let builder = Builder {
            cells,
            grid,
            front: &front,
            heights: &heights,
            half,
            matters,
            bodies: &cells.iter().map(body).collect::<Vec<_>>(),
        };
        (0..matters.len()).map(|own| builder.mesh(own)).collect()
    }
}

/// A point of the front, or its counterpart on the back.
type Corner = (u32, bool);

struct Builder<'a> {
    cells: &'a [Cell],
    grid: &'a Grid,
    front: &'a Front,
    heights: &'a [f64],
    half: f64,
    matters: &'a [Matter],
    /// Each cell's.
    bodies: &'a [usize],
}

impl Builder<'_> {
    fn position(&self, (point, back): Corner) -> DVec3 {
        let z = self.heights[point as usize];
        let p = self.front.points[point as usize] / self.grid.scale;
        p.extend(if back { -z } else { z })
    }

    /// The solid of body `own`'s cells, with walls where its matter asks for them.
    fn mesh(&self, own: usize) -> Mesh {
        let matter = self.matters[own];
        let joins = |body: usize| match matter {
            Matter::Translucent => true,
            Matter::Opaque => self.matters[body] == Matter::Opaque,
            Matter::Glass => body == own || self.matters[body] == Matter::Opaque,
        };
        let mut faces: Vec<([Corner; 3], u32)> = Vec::new();
        let mut edges: FxHashSet<(u32, u32)> = FxHashSet::default();
        for &(t, cell) in &self.front.triangles {
            if joins(self.bodies[cell as usize]) {
                edges.extend((0..3).map(|i| (t[i], t[(i + 1) % 3])));
            }
        }
        for &([a, b, c], cell) in &self.front.triangles {
            if self.bodies[cell as usize] != own {
                continue;
            }
            faces.push(([(a, false), (b, false), (c, false)], cell));
            faces.push(([(a, true), (c, true), (b, true)], cell));
            for (a, b) in [(a, b), (b, c), (c, a)] {
                if !edges.contains(&(b, a)) {
                    faces.push(([(a, true), (b, true), (b, false)], cell));
                    faces.push(([(a, true), (b, false), (a, false)], cell));
                }
            }
        }
        // Scaled by area. A wall between rims that meet has none.
        let areas: Vec<DVec3> = faces
            .iter()
            .map(|(t, _)| {
                let [a, b, c] = t.map(|c| self.position(c));
                (b - a).cross(c - a)
            })
            .collect();
        let mut around: FxHashMap<Corner, Vec<u32>> = FxHashMap::default();
        for (i, (t, _)) in faces.iter().enumerate() {
            if areas[i] != DVec3::ZERO {
                for &c in t {
                    around.entry(c).or_default().push(i as u32);
                }
            }
        }
        let level = |t: &[Corner; 3]| {
            let on = |side| {
                t.iter()
                    .all(|c| c.1 == side && self.heights[c.0 as usize] == self.half)
            };
            on(false) || on(true)
        };
        let crease = CREASE.to_radians().cos();
        let mut mesh = Mesh::default();
        let mut made: FxHashMap<(Corner, u32, [i32; 3]), u32> = FxHashMap::default();
        for (i, (t, cell)) in faces.iter().enumerate() {
            if areas[i] == DVec3::ZERO {
                continue;
            }
            let face = areas[i].normalize();
            for &corner in t {
                let mut sum = DVec3::ZERO;
                let mut flat = None;
                for &j in &around[&corner] {
                    let other = areas[j as usize];
                    if other.normalize().dot(face) < crease {
                        continue;
                    }
                    sum += other;
                    if level(&faces[j as usize].0) {
                        flat = Some(DVec3::Z * other.z.signum());
                    }
                }
                let normal = flat.unwrap_or_else(|| sum.normalize());
                let key = (normal * 32767.0).round().to_array().map(|v| v as i32);
                let index = match made.entry((corner, *cell, key)) {
                    Entry::Occupied(e) => *e.get(),
                    Entry::Vacant(e) => {
                        let index = mesh.positions.len() as u32;
                        self.vertex(&mut mesh, corner, *cell, normal, matter);
                        *e.insert(index)
                    }
                };
                mesh.indices.push(index);
            }
        }
        mesh
    }

    fn vertex(&self, mesh: &mut Mesh, corner: Corner, cell: u32, normal: DVec3, matter: Matter) {
        let cell = &self.cells[cell as usize];
        let position = self.position(corner);
        let p = self.front.points[corner.0 as usize];
        let p = self.grid.point(p.x, p.y);
        let then = cell.motion.before(p) - p;
        let frame = self.grid.frame;
        let mut color = cell.paint.at(p);
        if matter == Matter::Translucent {
            // Rays cross its front and its back, which together have the paint's opacity.
            color[3] = 1.0 - (1.0 - color[3]).sqrt();
        }
        mesh.positions.push(position);
        mesh.previous
            .push(position + DVec3::new(then.x, -then.y, 0.0));
        mesh.normals.push(normal);
        mesh.uvs
            .push(DVec2::new(p.x / frame.width(), p.y / frame.height()));
        mesh.colors.push(color);
    }
}
