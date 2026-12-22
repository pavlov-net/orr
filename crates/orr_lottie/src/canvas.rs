//! What a frame shows, as disjoint regions that each have one paint. Compositing cuts regions
//! instead of blending pixels, so it is exact at any scale and leaves outlines to build solids
//! from.

use std::sync::Arc;

use i_overlay::core::extract::BooleanExtractionBuffer;
use i_overlay::core::fill_rule::FillRule;
use i_overlay::core::overlay::Overlay;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::i_float::int::point::IntPoint;
use i_overlay::i_shape::int::shape::IntShapes;
use kurbo::{Affine, Point, Rect, Vec2};

use crate::blend::BlendMode;
use crate::paint::{Coverage, Paint};

/// The integer grid a frame's outlines are cut on. Integers make every cut land on a point that
/// the regions on both sides of it share. It is centered on the frame, with y up.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    middle: Point,
    /// Grid units in a composition unit.
    pub(crate) scale: f64,
    /// The frame: nothing outside it shows.
    pub(crate) frame: Rect,
}

/// Grid units along the frame's longer side. The overlay takes coordinates within 2^30 of 0,
/// which leaves room for outlines offset beyond the frame.
const EXTENT: f64 = (1u32 << 29) as f64;

impl Grid {
    pub(crate) fn new(size: Vec2) -> Self {
        Self {
            middle: (size / 2.0).to_point(),
            scale: EXTENT / size.x.max(size.y),
            frame: Rect::from_origin_size(Point::ORIGIN, size.to_size()),
        }
    }

    fn snap(&self, p: Point) -> IntPoint<i32> {
        let d = (p - self.middle) * self.scale;
        IntPoint::new(d.x.round() as i32, (-d.y).round() as i32)
    }

    /// The point of the frame at a position on the grid.
    pub(crate) fn point(&self, x: f64, y: f64) -> Point {
        self.middle + Vec2::new(x, -y) / self.scale
    }
}

pub(crate) type Shapes = IntShapes<i32>;

/// An area of the grid.
#[derive(Clone, Debug, Default)]
pub(crate) struct Region {
    /// Outer contours counterclockwise, each followed by its holes, clockwise.
    pub(crate) shapes: Shapes,
    /// Its bounds, `[x, y]` each.
    low: [i32; 2],
    high: [i32; 2],
}

impl Region {
    pub(crate) fn new(shapes: Shapes) -> Self {
        let (mut low, mut high) = ([i32::MAX; 2], [i32::MIN; 2]);
        for p in shapes.iter().flat_map(|s| &s[0]) {
            low = [low[0].min(p.x), low[1].min(p.y)];
            high = [high[0].max(p.x), high[1].max(p.y)];
        }
        Self { shapes, low, high }
    }

    /// The part of the frame `contours` fill.
    pub(crate) fn fill(contours: &[Vec<Point>], rule: FillRule, grid: &Grid) -> Self {
        let contours: Vec<Vec<IntPoint<i32>>> = contours
            .iter()
            .map(|c| {
                clip(c, grid.frame)
                    .into_iter()
                    .map(|p| grid.snap(p))
                    .collect()
            })
            .collect();
        Self::new(Overlay::from_subj(&contours).overlay(OverlayRule::Subject, rule))
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.shapes.is_empty()
    }

    fn meets(&self, other: &Self) -> bool {
        (0..2).all(|i| self.low[i] < other.high[i] && other.low[i] < self.high[i])
    }

    /// The parts of `self` and `other` that `rules` name, cut along the same points.
    fn cut<const N: usize>(&self, other: &Self, rules: [OverlayRule; N]) -> [Self; N] {
        let mut overlay = Overlay::from_subj_and_clip(&self.shapes, &other.shapes);
        let mut buffer = BooleanExtractionBuffer::default();
        let graph = overlay.build_graph_view(FillRule::NonZero);
        rules.map(|rule| {
            graph.as_ref().map_or_else(Self::default, |g| {
                Self::new(g.extract_shapes(rule, &mut buffer))
            })
        })
    }

    pub(crate) fn intersection(&self, other: &Self) -> Self {
        if !self.meets(other) {
            return Self::default();
        }
        let [both] = self.cut(other, [OverlayRule::Intersect]);
        both
    }

    pub(crate) fn difference(&self, other: &Self) -> Self {
        if !self.meets(other) {
            return self.clone();
        }
        let [rest] = self.cut(other, [OverlayRule::Difference]);
        rest
    }

    /// Whether the point at `x`, `y` is in it.
    pub(crate) fn contains(&self, x: f64, y: f64) -> bool {
        if self.is_empty()
            || x < f64::from(self.low[0])
            || x > f64::from(self.high[0])
            || y < f64::from(self.low[1])
            || y > f64::from(self.high[1])
        {
            return false;
        }
        let mut inside = false;
        for contour in self.shapes.iter().flatten() {
            let mut a = contour[contour.len() - 1];
            for &b in contour {
                let [ay, by] = [a.y, b.y].map(f64::from);
                if (ay > y) != (by > y) {
                    let [ax, bx] = [a.x, b.x].map(f64::from);
                    inside ^= x < ax + (y - ay) * (bx - ax) / (by - ay);
                }
                a = b;
            }
        }
        inside
    }
}

/// `contour` cut to `frame` by Sutherland and Hodgman's method: where it leaves the frame it
/// follows the edge, which keeps every point's winding inside.
fn clip(contour: &[Point], frame: Rect) -> Vec<Point> {
    let sides = [
        (0, 1.0, frame.x0),
        (0, -1.0, frame.x1),
        (1, 1.0, frame.y0),
        (1, -1.0, frame.y1),
    ];
    let mut points = contour.to_vec();
    for (axis, sign, edge) in sides {
        let axis = |p: Point| [p.x, p.y][axis];
        let inside = |p: Point| sign * (axis(p) - edge) >= 0.0;
        if points.iter().all(|&p| inside(p)) {
            continue;
        }
        let mut kept = Vec::with_capacity(points.len() + 4);
        let Some(&(mut a)) = points.last() else {
            break;
        };
        for &b in &points {
            if inside(a) != inside(b) {
                kept.push(a.lerp(b, (edge - axis(a)) / (axis(b) - axis(a))));
            }
            if inside(b) {
                kept.push(b);
            }
            a = b;
        }
        points = kept;
    }
    points
}

/// Where the content of a cell was a frame earlier.
#[derive(Debug)]
pub(crate) struct Motion {
    /// From now to then.
    pub(crate) affine: Affine,
    /// Points of an outline that changed its shape, now and then.
    pub(crate) outline: Vec<[Point; 2]>,
}

impl Motion {
    pub(crate) fn before(&self, p: Point) -> Point {
        let moved = self.affine * p;
        // Inside, a changed outline moves its content as it moves its nearest point.
        let nearest = self.outline.iter().min_by(|a, b| {
            a[0].distance_squared(p)
                .total_cmp(&b[0].distance_squared(p))
        });
        nearest.map_or(moved, |[now, then]| moved + (*then - self.affine * *now))
    }
}

/// An area of one paint.
#[derive(Clone, Debug)]
pub(crate) struct Cell {
    pub(crate) region: Region,
    pub(crate) paint: Paint,
    /// The topmost content's.
    pub(crate) motion: Arc<Motion>,
    /// The layer of the outermost composition that has the topmost content.
    pub(crate) layer: usize,
}

/// Disjoint cells.
#[derive(Clone, Debug, Default)]
pub(crate) struct Canvas {
    pub(crate) cells: Vec<Cell>,
}

impl Canvas {
    /// Adds content that no composition has taken in yet.
    pub(crate) fn push(&mut self, region: Region, paint: Paint, motion: &Arc<Motion>) {
        self.put(region, paint, motion, 0);
    }

    fn put(&mut self, region: Region, paint: Paint, motion: &Arc<Motion>, layer: usize) {
        if !region.is_empty() && !paint.is_clear() {
            self.cells.push(Cell {
                region,
                paint,
                motion: Arc::clone(motion),
                layer,
            });
        }
    }

    /// Composites `front` over it.
    pub(crate) fn over(&mut self, front: Self, mode: BlendMode) {
        let mut out = Self::default();
        for f in front.cells {
            let covers = mode == BlendMode::Normal && f.paint.is_opaque();
            let mut rest = f.region;
            for b in &mut self.cells {
                if !b.region.meets(&rest) {
                    continue;
                }
                if covers {
                    b.region = b.region.difference(&rest);
                    continue;
                }
                let both;
                [both, b.region, rest] = b.region.cut(
                    &rest,
                    [
                        OverlayRule::Intersect,
                        OverlayRule::Difference,
                        OverlayRule::InverseDifference,
                    ],
                );
                out.put(both, f.paint.over(&b.paint, mode), &f.motion, f.layer);
            }
            self.cells.retain(|b| !b.region.is_empty());
            out.put(rest, f.paint, &f.motion, f.layer);
        }
        self.cells.append(&mut out.cells);
    }

    /// Multiplies its opacity.
    pub(crate) fn fade(&mut self, opacity: f64) {
        for c in &mut self.cells {
            c.paint = c.paint.fade(&Coverage::Flat(opacity));
        }
        self.cells.retain(|c| !c.paint.is_clear());
    }

    /// Multiplies its opacity by that of `matte`, or by its luma, or by what they leave.
    pub(crate) fn matte(&mut self, matte: &Self, luma: bool, inverted: bool) {
        let mut out = Self::default();
        for c in &self.cells {
            let mut rest = c.region.clone();
            for m in &matte.cells {
                if !rest.meets(&m.region) {
                    continue;
                }
                let both;
                [both, rest] =
                    rest.cut(&m.region, [OverlayRule::Intersect, OverlayRule::Difference]);
                let paint = c.paint.fade(&m.paint.coverage(luma, inverted));
                out.put(both, paint, &c.motion, c.layer);
            }
            if inverted {
                out.put(rest, c.paint.clone(), &c.motion, c.layer);
            }
        }
        *self = out;
    }

    /// Cuts it to `region`.
    pub(crate) fn clip(&mut self, region: &Region) {
        for c in &mut self.cells {
            c.region = c.region.intersection(region);
        }
        self.cells.retain(|c| !c.region.is_empty());
    }
}
