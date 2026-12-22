//! Evaluates a document at a frame into a canvas.

use std::f64::consts::PI;
use std::sync::Arc;

use i_overlay::core::fill_rule::FillRule;
use kurbo::{Affine, BezPath, ParamCurve, PathEl, Point, Rect, Shape as _, StrokeOpts, Vec2};

use crate::blend::BlendMode;
use crate::canvas::{Canvas, Grid, Motion, Region};
use crate::document::{
    Color, Comp, Content, Coverage, Document, Gradient, GradientKind, Layer, MaskMode, Stroke,
};
use crate::paint::{Band, Paint, Ramp, Stops};
use crate::property::Path;
use crate::shape::{Draw, Shapes, percent};

/// One value now and one at the frame shown before.
#[derive(Clone, Copy)]
struct Pair<T> {
    now: T,
    then: T,
}

type Placed = Pair<Affine>;

impl Placed {
    fn times(self, inner: Self) -> Self {
        Self {
            now: self.now * inner.now,
            then: self.then * inner.then,
        }
    }

    /// The motion of what it places; none where it flattens it to nothing.
    fn motion(self) -> Option<Motion> {
        (self.now.determinant() != 0.0).then(|| Motion {
            affine: self.then * self.now.inverse(),
            outline: Vec::new(),
        })
    }
}

type Time = Pair<f64>;

struct Frame<'a> {
    grid: &'a Grid,
    /// How far a chord may be from its curve, in composition units.
    tolerance: f64,
    frame_rate: f64,
}

impl Document {
    /// What shows at `now`, with its motion since `then`.
    pub(crate) fn frame(&self, now: f64, then: f64, grid: &Grid, tolerance: f64) -> Canvas {
        let frame = Frame {
            grid,
            tolerance,
            frame_rate: self.frame_rate,
        };
        let still = Pair {
            now: Affine::IDENTITY,
            then: Affine::IDENTITY,
        };
        frame.comp(&self.comp, Pair { now, then }, still)
    }
}

impl Frame<'_> {
    fn comp(&self, comp: &Comp, time: Time, placed: Placed) -> Canvas {
        let mut canvas = Canvas::default();
        for (i, layer) in comp.layers.iter().enumerate().rev() {
            if layer.drawn {
                let mut front = self.layer(comp, i, time, placed);
                for cell in &mut front.cells {
                    cell.layer = i;
                }
                canvas.over(front, layer.blend);
            }
        }
        canvas
    }

    fn layer(&self, comp: &Comp, index: usize, time: Time, placed: Placed) -> Canvas {
        let layer = &comp.layers[index];
        if !(layer.first <= time.now && time.now < layer.end) {
            return Canvas::default();
        }
        // A layer takes its parents' transforms and not their opacities.
        let mut local = Pair {
            now: Affine::IDENTITY,
            then: Affine::IDENTITY,
        };
        let mut at = Some(layer);
        while let Some(l) = at {
            local = Pair {
                now: l.transform.matrix(time.now),
                then: l.transform.matrix(time.then),
            }
            .times(local);
            at = l.parent.map(|p| &comp.layers[p]);
        }
        let own = placed.times(local);
        let mut canvas = self.content(layer, time, own);
        if !layer.masks.is_empty() {
            canvas.matte(&self.masks(layer, time.now, own.now), false, false);
        }
        canvas.fade(percent(&layer.transform.opacity, time.now));
        if let Some(m) = layer.matte
            && !canvas.cells.is_empty()
        {
            canvas.matte(
                &self.layer(comp, m.source, time, placed),
                m.luma,
                m.inverted,
            );
        }
        canvas
    }

    fn content(&self, layer: &Layer, time: Time, placed: Placed) -> Canvas {
        let mut canvas = Canvas::default();
        match &layer.content {
            Content::Nothing => {}
            Content::Solid { size, color } => {
                if let Some(motion) = placed.motion() {
                    let [r, g, b] = *color;
                    let paint = Paint::Flat([r, g, b, 1.0]);
                    canvas.push(self.rect(*size, placed.now), paint, &Arc::new(motion));
                }
            }
            Content::Shapes(items) => {
                let shapes = Shapes::at(items, time.now);
                let then = (time.then != time.now).then(|| Shapes::at(items, time.then));
                canvas = self.draws(&shapes, then.as_ref(), &shapes.draws, placed);
            }
            Content::Comp { comp, size, remap } => {
                let inner = |t: f64| match remap {
                    Some(seconds) => seconds.at(t) * self.frame_rate,
                    None => (t - layer.start) / layer.stretch,
                };
                let time = Pair {
                    now: inner(time.now),
                    then: inner(time.then),
                };
                canvas = self.comp(comp, time, placed);
                canvas.clip(&self.rect(*size, placed.now));
            }
        }
        canvas
    }

    fn rect(&self, size: Vec2, m: Affine) -> Region {
        let rect = Rect::from_origin_size(Point::ORIGIN, size.to_size());
        self.region(&(m * rect.to_path(self.tolerance)), FillRule::NonZero)
    }

    /// The part of the frame a path in the frame's space fills.
    fn region(&self, path: &BezPath, rule: FillRule) -> Region {
        let mut contours: Vec<Vec<Point>> = Vec::new();
        kurbo::flatten(path, self.tolerance, |el| match el {
            PathEl::MoveTo(p) => contours.push(vec![p]),
            PathEl::LineTo(p) => {
                if let Some(c) = contours.last_mut() {
                    c.push(p);
                }
            }
            _ => {}
        });
        Region::fill(&contours, rule, self.grid)
    }

    fn masks(&self, layer: &Layer, frame: f64, m: Affine) -> Canvas {
        let still = Arc::new(Motion {
            affine: Affine::IDENTITY,
            outline: Vec::new(),
        });
        let white = |region: Region, alpha: f64| {
            let mut canvas = Canvas::default();
            canvas.push(region, Paint::Flat([1.0, 1.0, 1.0, alpha]), &still);
            canvas
        };
        let everything = || {
            let path = self.grid.frame.to_path(self.tolerance);
            self.region(&path, FillRule::NonZero)
        };
        // What the first mask changes: nothing for one that adds, all for one that takes away.
        let mut shown = match layer.masks[0].mode {
            MaskMode::Add => Canvas::default(),
            MaskMode::Subtract | MaskMode::Intersect => white(everything(), 1.0),
        };
        for mask in &layer.masks {
            let mut path = BezPath::new();
            mask.path.at(frame).draw(&mut path);
            let mut region = self.region(&(m * path), FillRule::NonZero);
            if mask.inverted {
                region = everything().difference(&region);
            }
            let mask_shape = white(region, percent(&mask.opacity, frame));
            match mask.mode {
                MaskMode::Add => shown.over(mask_shape, BlendMode::Normal),
                MaskMode::Subtract => shown.matte(&mask_shape, false, true),
                MaskMode::Intersect => shown.matte(&mask_shape, false, false),
            }
        }
        shown
    }

    fn draws(
        &self,
        shapes: &Shapes<'_>,
        then: Option<&Shapes<'_>>,
        draws: &[Draw<'_>],
        placed: Placed,
    ) -> Canvas {
        let mut canvas = Canvas::default();
        for draw in draws.iter().rev() {
            match draw {
                Draw::Group { draws, opacity } => {
                    let mut group = self.draws(shapes, then, draws, placed);
                    group.fade(*opacity);
                    canvas.over(group, BlendMode::Normal);
                }
                Draw::Style {
                    style,
                    group,
                    leaves,
                } => {
                    let mut path = BezPath::new();
                    let mut moved = Vec::new();
                    for i in leaves.clone() {
                        let leaf = &shapes.leaves[i];
                        let m = shapes.between(leaf.group, *group);
                        for (j, p) in leaf.paths.iter().enumerate() {
                            let start = path.elements().len();
                            p.draw(&mut path);
                            for el in &mut path.elements_mut()[start..] {
                                *el = m * *el;
                            }
                            // A modifier can leave another number of paths or vertices, whose
                            // points then have no counterpart.
                            let Some((then, before)) = then
                                .and_then(|t| Some((t, t.leaves[i].paths.get(j)?)))
                                .filter(|(_, b)| b.vertices.len() == p.vertices.len())
                            else {
                                continue;
                            };
                            let m_then = then.between(leaf.group, *group);
                            if m_then != m || before != p {
                                moved.extend(p.curves().zip(before.curves()).flat_map(|(a, b)| {
                                    /// Points compared along each curve.
                                    const POINTS: usize = 8;
                                    (0..POINTS).map(move |k| {
                                        let t = k as f64 / POINTS as f64;
                                        [m * a.eval(t), m_then * b.eval(t)]
                                    })
                                }));
                            }
                        }
                    }
                    if path.is_empty() {
                        continue;
                    }
                    let placed = placed.times(Pair {
                        now: shapes.between(*group, 0),
                        then: then.unwrap_or(shapes).between(*group, 0),
                    });
                    let Some(mut motion) = placed.motion() else {
                        continue;
                    };
                    motion.outline = moved
                        .into_iter()
                        .map(|[now, then]| [placed.now * now, placed.then * then])
                        .collect();
                    let motion = Arc::new(motion);
                    let region = match &style.coverage {
                        Coverage::Fill { even_odd } => {
                            let rule = if *even_odd {
                                FillRule::EvenOdd
                            } else {
                                FillRule::NonZero
                            };
                            self.region(&(placed.now * path), rule)
                        }
                        Coverage::Stroke(stroke) => self.region(
                            &(placed.now * self.stroke(stroke, &path, shapes.frame, placed.now)),
                            FillRule::NonZero,
                        ),
                    };
                    let mut drawn = Canvas::default();
                    match &style.color {
                        Color::Flat(color) => {
                            let c = color.at(shapes.frame);
                            let c = [c[0], c[1], c[2]].map(|v| v.clamp(0.0, 1.0));
                            drawn.push(region, Paint::Flat([c[0], c[1], c[2], 1.0]), &motion);
                        }
                        Color::Gradient(g) => {
                            for (part, paint) in self.gradient(g, shapes.frame, placed.now) {
                                let part = region.intersection(&part);
                                drawn.push(part, paint, &motion);
                            }
                        }
                    }
                    drawn.fade(percent(&style.opacity, shapes.frame));
                    canvas.over(drawn, style.blend);
                }
            }
        }
        canvas
    }

    /// The outline of a stroke along `path`, in its space, which `m` takes to the frame's.
    fn stroke(&self, stroke: &Stroke, path: &BezPath, frame: f64, m: Affine) -> BezPath {
        let width = stroke.width.at(frame);
        if width <= 0.0 {
            return BezPath::new();
        }
        let mut style = kurbo::Stroke::new(width)
            .with_caps(stroke.cap)
            .with_join(stroke.join)
            .with_miter_limit(stroke.miter.at(frame));
        let dashes: Vec<f64> = stroke.dashes.iter().map(|d| d.at(frame).max(0.0)).collect();
        let total: f64 = dashes.iter().sum();
        // As in SVG: an odd number of lengths repeats, and lengths of nothing dash nothing.
        if total > 0.0 {
            let repeats = 1 + dashes.len() % 2;
            let offset = stroke
                .dash_offset
                .at(frame)
                .rem_euclid(total * repeats as f64);
            style = style.with_dashes(offset, dashes.repeat(repeats));
        }
        kurbo::stroke(
            path,
            &style,
            &StrokeOpts::default(),
            self.tolerance / largest_scale(m),
        )
    }

    /// The parts of the frame between a gradient's stops, with their paints.
    fn gradient(&self, g: &Gradient, frame: f64, m: Affine) -> Vec<(Region, Paint)> {
        let everything = self.region(&self.grid.frame.to_path(self.tolerance), FillRule::NonZero);
        let stops = Stops::new(&g.stops.at(frame), g.colors);
        let offsets = stops.offsets();
        let (from, to) = (g.from.position(frame), g.to.position(frame));
        let axis = to - from;
        let last = *offsets.last().unwrap_or(&0.0);
        let flat = |t: f64, near: f64| Paint::Flat(stops.color(t, near));
        if axis == Vec2::ZERO && g.kind != GradientKind::Conic {
            // As in SVG: the last stop's color.
            return vec![(everything, flat(last, last))];
        }
        // A focus on the outer circle has no circles between; lottie-web stops short of it too.
        let highlight = (g.highlight.at(frame) / 100.0).clamp(-0.99, 0.99);
        let angle = g.angle.at(frame) * PI / 180.0;
        let ramp = Ramp {
            kind: g.kind,
            from: from.to_point(),
            to: to.to_point(),
            focus: from.to_point()
                + Vec2::from_angle(axis.atan2() + angle) * (axis.hypot() * highlight),
            angle,
        };
        let local = m.inverse();
        let far = [
            (self.grid.frame.x0, self.grid.frame.y0),
            (self.grid.frame.x1, self.grid.frame.y0),
            (self.grid.frame.x0, self.grid.frame.y1),
            (self.grid.frame.x1, self.grid.frame.y1),
        ]
        .into_iter()
        .map(|p| (local * Point::from(p)).distance(ramp.from))
        .fold(0.0, f64::max)
            + axis.hypot();
        let tolerance = self.tolerance / largest_scale(m);
        let before = |t: f64| {
            if t <= 0.0 && g.kind != GradientKind::Linear {
                return Region::default();
            }
            let outline = ramp.before(t, far, tolerance);
            let outline: Vec<Point> = outline.into_iter().map(|p| m * p).collect();
            Region::fill(&[outline], FillRule::NonZero, self.grid)
        };
        let mut done = before(offsets[0]);
        let mut parts = vec![(done.clone(), flat(offsets[0], -1.0))];
        for w in offsets.windows(2) {
            let [a, b] = [w[0], w[1]];
            let next = before(b);
            let middle = 0.5 * (a + b);
            let band = Band {
                ramp,
                local,
                span: [a, b],
                ends: [stops.color(a, middle), stops.color(b, middle)],
            };
            parts.push((next.difference(&done), Paint::Band(Arc::new(band))));
            done = next;
        }
        parts.push((everything.difference(&done), flat(last, last)));
        parts
    }
}

/// The most `m` stretches a length: its larger singular value.
fn largest_scale(m: Affine) -> f64 {
    let [a, b, c, d, ..] = m.as_coeffs();
    0.5 * ((a + d).hypot(b - c) + (a - d).hypot(b + c))
}

impl Path {
    /// Adds it to `out`.
    fn draw(&self, out: &mut BezPath) {
        let mut started = false;
        for c in self.curves() {
            if !started {
                out.move_to(c.p0);
                started = true;
            }
            if c.p1 == c.p0 && c.p2 == c.p3 {
                out.line_to(c.p3);
            } else {
                out.curve_to(c.p1, c.p2, c.p3);
            }
        }
        if started && self.closed {
            out.close_path();
        }
    }
}
