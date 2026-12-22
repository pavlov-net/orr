//! Shape lists: the contours a frame of them holds, after their modifiers.

use std::f64::consts::{PI, TAU};
use std::ops::Range;

use kurbo::{Affine, CubicBez, ParamCurve, ParamCurveArclen, Vec2};

use crate::document::{Item, Position, Shape, Style, Transform};
use crate::property::{ARC_ACCURACY, Path, Property, Vertex};

/// The tangent of a quarter circle, as a share of its radius. After Effects' value, which the
/// Lottie specification names.
const QUARTER: f64 = 0.551_915_024_493_510_5;

/// The contours of one shape, in its group's space.
pub(crate) struct Leaf {
    pub(crate) paths: Vec<Path>,
    pub(crate) group: usize,
}

pub(crate) struct Group {
    parent: Option<usize>,
    transform: Affine,
}

pub(crate) enum Draw<'a> {
    Style {
        style: &'a Style,
        group: usize,
        /// The shapes it covers.
        leaves: Range<usize>,
    },
    Group {
        /// First on top.
        draws: Vec<Self>,
        opacity: f64,
    },
}

/// A shape list at one frame.
pub(crate) struct Shapes<'a> {
    pub(crate) frame: f64,
    pub(crate) leaves: Vec<Leaf>,
    groups: Vec<Group>,
    /// First on top.
    pub(crate) draws: Vec<Draw<'a>>,
}

impl<'a> Shapes<'a> {
    pub(crate) fn at(items: &'a [Item], frame: f64) -> Self {
        let mut shapes = Self {
            frame,
            leaves: Vec::new(),
            groups: vec![Group {
                parent: None,
                transform: Affine::IDENTITY,
            }],
            draws: Vec::new(),
        };
        shapes.draws = shapes.list(items, 0);
        shapes
    }

    /// The transform from `group`'s space to that of the group `outer`, which it is in.
    pub(crate) fn between(&self, mut group: usize, outer: usize) -> Affine {
        let mut m = Affine::IDENTITY;
        while group != outer {
            let g = &self.groups[group];
            m = g.transform * m;
            match g.parent {
                Some(parent) => group = parent,
                None => break,
            }
        }
        m
    }

    /// Adds the shapes of `items` and gives what they draw. A modifier changes every shape
    /// before it in its list, for the styles before it too.
    fn list(&mut self, items: &'a [Item], group: usize) -> Vec<Draw<'a>> {
        let (first, frame) = (self.leaves.len(), self.frame);
        let mut draws = Vec::new();
        for item in items {
            match item {
                Item::Group { items, transform } => {
                    self.groups.push(Group {
                        parent: Some(group),
                        transform: transform
                            .as_ref()
                            .map_or(Affine::IDENTITY, |t| t.matrix(frame)),
                    });
                    let opacity = transform
                        .as_ref()
                        .map_or(1.0, |t| percent(&t.opacity, frame));
                    let draws_inside = self.list(items, self.groups.len() - 1);
                    draws.push(Draw::Group {
                        draws: draws_inside,
                        opacity,
                    });
                }
                Item::Shape { shape, reversed } => {
                    let mut path = shape.at(frame);
                    if *reversed {
                        path.reverse();
                    }
                    self.leaves.push(Leaf {
                        paths: vec![path],
                        group,
                    });
                }
                Item::Style(style) => draws.push(Draw::Style {
                    style,
                    group,
                    leaves: first..self.leaves.len(),
                }),
                Item::Trim {
                    start,
                    end,
                    offset,
                    sequential,
                } => trim(
                    &mut self.leaves[first..],
                    [percent(start, frame), percent(end, frame)],
                    offset.at(frame) / 360.0,
                    *sequential,
                ),
                Item::Round(radius) => {
                    let radius = radius.at(frame);
                    if radius > 0.0 {
                        self.modify(first, |p| p.rounded(radius));
                    }
                }
                Item::Pucker(amount) => {
                    let amount = amount.at(frame) / 100.0;
                    self.modify(first, |p| p.puckered(amount));
                }
            }
        }
        draws
    }

    fn modify(&mut self, first: usize, change: impl Fn(&Path) -> Path) {
        for path in self.leaves[first..].iter_mut().flat_map(|l| &mut l.paths) {
            *path = change(path);
        }
    }
}

/// A percentage as a share, held to 0..1.
pub(crate) fn percent(p: &Property<f64>, frame: f64) -> f64 {
    (p.at(frame) / 100.0).clamp(0.0, 1.0)
}

impl Position {
    fn at(&self, frame: f64) -> Vec2 {
        match self {
            Self::Joined(p) => p.position(frame),
            Self::Split([x, y]) => Vec2::new(x.at(frame), y.at(frame)),
        }
    }

    /// The first and last keyframes' frames; none for a position that never moves.
    fn span(&self) -> Option<[f64; 2]> {
        match self {
            Self::Joined(p) => p.span(),
            Self::Split([x, y]) => match (x.span(), y.span()) {
                (Some(x), Some(y)) => Some([x[0].min(y[0]), x[1].max(y[1])]),
                (x, y) => x.or(y),
            },
        }
    }

    /// Radians from the x axis to where it is headed.
    fn heading(&self, frame: f64) -> f64 {
        /// Frames between the positions compared, lottie-web's.
        const STEP: f64 = 0.01;
        let Some([first, last]) = self.span() else {
            return 0.0;
        };
        let to = frame.clamp((first + STEP).min(last), last);
        let d = self.at(to) - self.at(to - STEP);
        d.y.atan2(d.x)
    }
}

impl Transform {
    pub(crate) fn matrix(&self, frame: f64) -> Affine {
        let scale = self.scale.at(frame) / 100.0;
        let axis = self.skew_axis.at(frame).to_radians();
        let skew = self.skew.at(frame).to_radians().tan();
        let mut turn = self.rotation.at(frame).to_radians();
        if self.oriented {
            turn += self.position.heading(frame);
        }
        Affine::translate(self.position.at(frame))
            * Affine::rotate(turn - axis)
            * Affine::skew(-skew, 0.0)
            * Affine::rotate(axis)
            * Affine::scale_non_uniform(scale.x, scale.y)
            * Affine::translate(-self.anchor.position(frame))
    }
}

impl Shape {
    fn at(&self, frame: f64) -> Path {
        let closed = |vertices| Path {
            vertices,
            closed: true,
        };
        match self {
            Self::Path(p) => p.at(frame),
            Self::Ellipse { center, size } => {
                let (c, r) = (center.position(frame), size.at(frame) / 2.0);
                let vertex = |x: f64, y: f64| {
                    let leave = Vec2::new(-y * r.x, x * r.y) * QUARTER;
                    Vertex {
                        at: c + Vec2::new(x * r.x, y * r.y),
                        enter: -leave,
                        leave,
                    }
                };
                closed(vec![
                    vertex(0.0, -1.0),
                    vertex(1.0, 0.0),
                    vertex(0.0, 1.0),
                    vertex(-1.0, 0.0),
                ])
            }
            Self::Rectangle {
                center,
                size,
                radius,
            } => {
                let (c, half) = (center.position(frame), size.at(frame) / 2.0);
                let r = radius
                    .at(frame)
                    .min(half.x.abs())
                    .min(half.y.abs())
                    .max(0.0);
                let corners = [(1.0, -1.0), (1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0)]
                    .map(|(x, y)| c + Vec2::new(x * half.x, y * half.y));
                if r == 0.0 {
                    return closed(corners.map(Vertex::corner).to_vec());
                }
                // From below the top right corner clockwise, as the specification has it.
                let mut vertices = Vec::with_capacity(8);
                for i in 0..4 {
                    let (from, to) = (corners[i], corners[(i + 1) % 4]);
                    let along = (to - from) * (r / (to - from).hypot());
                    vertices.push(Vertex {
                        at: from + along,
                        enter: along * -QUARTER,
                        leave: Vec2::ZERO,
                    });
                    vertices.push(Vertex {
                        at: to - along,
                        enter: Vec2::ZERO,
                        leave: along * QUARTER,
                    });
                }
                closed(vertices)
            }
            Self::Star {
                center,
                points,
                rotation,
                outer,
                inner,
            } => {
                let c = center.position(frame);
                let n = points.at(frame).floor().max(0.0);
                let radius = |[r, roundness]: &[Property<f64>; 2]| {
                    let r = r.at(frame);
                    (r, TAU * r / (4.0 * n) * roundness.at(frame) / 100.0)
                };
                let rings = match inner {
                    Some(inner) => vec![radius(outer), radius(inner)],
                    None => vec![radius(outer)],
                };
                let count = n as usize * rings.len();
                let start = rotation.at(frame).to_radians() - PI / 2.0;
                closed(
                    (0..count)
                        .map(|i| {
                            let (r, tangent) = rings[i % rings.len()];
                            let (sin, cos) = (start + TAU * i as f64 / count as f64).sin_cos();
                            let leave = Vec2::new(-sin, cos) * tangent;
                            Vertex {
                                at: c + Vec2::new(cos, sin) * r,
                                enter: -leave,
                                leave,
                            }
                        })
                        .collect(),
                )
            }
        }
    }
}

impl Path {
    /// Runs it the other way, a closed one from the same vertex.
    fn reverse(&mut self) {
        self.vertices.reverse();
        if self.closed {
            self.vertices.rotate_right(1);
        }
        for v in &mut self.vertices {
            std::mem::swap(&mut v.enter, &mut v.leave);
        }
    }

    /// Rounds the corners between straight sides.
    fn rounded(&self, radius: f64) -> Self {
        let v = &self.vertices;
        let n = v.len();
        let mut vertices = Vec::with_capacity(2 * n);
        for (i, &vertex) in v.iter().enumerate() {
            let end = !self.closed && (i == 0 || i + 1 == n);
            if end || vertex.enter != Vec2::ZERO || vertex.leave != Vec2::ZERO {
                vertices.push(vertex);
                continue;
            }
            // From the corner towards a neighbor, no further than halfway.
            let towards = |other: Vec2| {
                let d = other - vertex.at;
                let length = d.hypot();
                if length == 0.0 {
                    Vec2::ZERO
                } else {
                    d * (radius.min(length / 2.0) / length)
                }
            };
            let before = towards(v[(i + n - 1) % n].at);
            let after = towards(v[(i + 1) % n].at);
            vertices.push(Vertex {
                at: vertex.at + before,
                enter: Vec2::ZERO,
                leave: before * -QUARTER,
            });
            vertices.push(Vertex {
                at: vertex.at + after,
                enter: after * -QUARTER,
                leave: Vec2::ZERO,
            });
        }
        Self {
            vertices,
            closed: self.closed,
        }
    }

    /// Pulls its vertices towards their middle by `amount` and its tangents' ends away from it.
    fn puckered(&self, amount: f64) -> Self {
        let sum = self.vertices.iter().fold(Vec2::ZERO, |s, v| s + v.at);
        let middle = sum / self.vertices.len() as f64;
        Self {
            vertices: self
                .vertices
                .iter()
                .map(|v| {
                    let at = v.at.lerp(middle, amount);
                    let end = |tangent: Vec2| (v.at + tangent).lerp(middle, -amount) - at;
                    Vertex {
                        at,
                        enter: end(v.enter),
                        leave: end(v.leave),
                    }
                })
                .collect(),
            closed: self.closed,
        }
    }
}

/// Keeps the share `[start, end]` of the contours' length, moved along by `offset` turns: of
/// each shape's, or of all shapes' one after the other.
fn trim(leaves: &mut [Leaf], [start, end]: [f64; 2], offset: f64, sequential: bool) {
    let (start, end) = (start.min(end), start.max(end));
    if start == 0.0 && end == 1.0 {
        return;
    }
    let from = (start + offset).rem_euclid(1.0);
    let to = from + (end - start);
    // Past the end it goes on from the start.
    let kept: &[[f64; 2]] = if start == end {
        &[]
    } else if to <= 1.0 {
        &[[from, to]]
    } else {
        &[[from, 1.0], [0.0, to - 1.0]]
    };
    let together = if sequential { leaves.len() } else { 1 };
    for leaves in leaves.chunks_mut(together.max(1)) {
        let length: f64 = leaves.iter().flat_map(|l| &l.paths).map(Path::length).sum();
        let mut covered = 0.0;
        for leaf in leaves {
            leaf.paths = leaf
                .paths
                .iter()
                .flat_map(|path| {
                    let own = path.length();
                    let spans: Vec<[f64; 2]> = kept
                        .iter()
                        .map(|s| s.map(|t| (t * length - covered).clamp(0.0, own)))
                        .filter(|[a, b]| a < b)
                        .collect();
                    covered += own;
                    path.pieces(&spans, own)
                })
                .collect();
        }
    }
}

impl Path {
    fn length(&self) -> f64 {
        self.curves().map(|c| c.arclen(ARC_ACCURACY)).sum()
    }

    /// The pieces of it between two lengths each, of its whole `length`. Two that meet where a
    /// closed path starts are one.
    fn pieces(&self, spans: &[[f64; 2]], length: f64) -> Vec<Self> {
        if spans == [[0.0, length]] {
            return vec![self.clone()];
        }
        let piece = |[from, to]: [f64; 2]| -> Vec<CubicBez> {
            let mut start = 0.0;
            let mut kept = Vec::new();
            for c in self.curves() {
                let own = c.arclen(ARC_ACCURACY);
                let [a, b] = [from, to].map(|t| (t - start).clamp(0.0, own));
                if a < b {
                    let [a, b] = [a, b].map(|t| c.inv_arclen(t, ARC_ACCURACY));
                    kept.push(c.subsegment(a..b));
                }
                start += own;
            }
            kept
        };
        match spans {
            [last @ [_, end], first @ [start, _]]
                if self.closed && *end == length && *start == 0.0 =>
            {
                let mut curves = piece(*last);
                curves.extend(piece(*first));
                vec![Self::from_curves(&curves)]
            }
            _ => spans
                .iter()
                .map(|&s| Self::from_curves(&piece(s)))
                .collect(),
        }
    }
}
