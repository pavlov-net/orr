//! The shapes a collider collides as, from what it is and how it is stretched.

use std::sync::Arc;

use openusd_schemas::physics::CollisionApprox as Approximation;
use orr_math::{DMat3, DMat4, DQuat, DVec3, stretch_rotation};
use orr_pack::collision::CollisionGeometry;
use orr_pack::physics::{Geometry, Pose};
use orr_pack::{AssetId, Class, Hash32, names};
use rustc_hash::{FxHashMap, FxHashSet};

use super::decompose::decompose;
use super::{Hull, Solid, Surface, ball, fitting_box, wide};
use crate::cache::Cache;
use crate::import::column_lengths;
use crate::key::{self, Key};
use crate::par::prelude::*;
use crate::{PhysicsSettings, Result};

/// How far a scale may differ across a round shape, or a transform shear, before a shape no
/// longer fits: past what single precision composes.
const UNEVEN: f64 = 1e-5;

/// A turn and a place.
#[derive(Clone, Copy)]
pub(crate) struct Rigid {
    pub(crate) position: DVec3,
    pub(crate) rotation: DQuat,
}

impl Rigid {
    const IDENTITY: Self = Self {
        position: DVec3::ZERO,
        rotation: DQuat::IDENTITY,
    };

    pub(crate) fn turn(rotation: DQuat) -> Self {
        Self {
            rotation,
            ..Self::IDENTITY
        }
    }

    pub(crate) fn matrix(self) -> DMat4 {
        DMat4::from_rotation_translation(self.rotation, self.position)
    }

    /// Its inverse as a matrix.
    pub(crate) fn inverse(self) -> DMat4 {
        let back = self.rotation.conjugate();
        DMat4::from_rotation_translation(back, back * -self.position)
    }

    /// `inner`, then this.
    pub(crate) fn after(self, inner: Self) -> Self {
        Self {
            position: self.position + self.rotation * inner.position,
            rotation: (self.rotation * inner.rotation).normalize(),
        }
    }

    pub(crate) fn pose(self) -> Pose {
        Pose {
            position: self.position + DVec3::ZERO,
            rotation: self.rotation.normalize().as_quat(),
        }
    }
}

/// What a transform does before it turns and moves: the bits of an upper triangular matrix, its
/// diagonal and what lies above it ([`stretch_rotation`]), a mirror a negative x scale. They lie
/// on a grid of 2⁻⁴⁰ of the largest, so transforms that differ by the rounding of what they are
/// composed of share them.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct Stretch([u64; 6]);

impl Stretch {
    /// The rigid part of `m` and what is left.
    pub(crate) fn split(m: DMat4) -> (Rigid, Self) {
        let (scale, rotation, above) = stretch_rotation(DMat3::from_mat4(m));
        let parts = [scale.x, scale.y, scale.z, above.x, above.y, above.z];
        let largest = parts.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        // The power of two at or below it.
        let step = f64::from_bits(largest.to_bits() & (0x7ff << 52)) * 2f64.powi(-40);
        let snapped = parts.map(|v| ((v / step).round() * step + 0.0).to_bits());
        let rigid = Rigid {
            position: m.w_axis.truncate(),
            rotation: rotation.normalize(),
        };
        (rigid, Self(snapped))
    }

    pub(crate) fn matrix(self) -> DMat3 {
        let [x, y, z, xy, xz, yz] = self.0.map(f64::from_bits);
        DMat3::from_cols(
            DVec3::new(x, 0.0, 0.0),
            DVec3::new(xy, y, 0.0),
            DVec3::new(xz, yz, z),
        )
    }

    /// How large it makes the prim, and it without that: with its largest entry 1.
    fn sized(self) -> (f64, Self) {
        let parts = self.0.map(f64::from_bits);
        let size = parts.iter().fold(0.0_f64, |a, v| a.max(v.abs()));
        (size, Self(parts.map(|v| (v / size).to_bits())))
    }

    /// It turns the prim inside out.
    pub(crate) fn mirrors(self) -> bool {
        f64::from_bits(self.0[0]) < 0.0
    }

    fn shears(self) -> bool {
        let [x, y, z, above @ ..] = self.0.map(|b| f64::from_bits(b).abs());
        above.into_iter().any(|v| v > UNEVEN * x.max(y).max(z))
    }

    /// The turn that a turn or an axis of rotation in the prim's space takes. A mirror is a half
    /// turn about x and a point reflection, which changes neither, so `UsdGeom`'s rotation of the
    /// transform is this one after the rigid part's.
    pub(crate) fn turn(self) -> DQuat {
        match self.mirrors() {
            true => DQuat::from_xyzw(1.0, 0.0, 0.0, 0.0),
            false => DQuat::IDENTITY,
        }
    }
}

/// What a collider is, in its own space.
pub(crate) enum Form {
    Sphere {
        radius: f64,
    },
    Cube {
        half: f64,
    },
    /// Around an axis of the collider.
    Round {
        axis: usize,
        half: f64,
        /// At the axis's low end.
        bottom: f64,
        top: f64,
        capped: bool,
    },
    Plane {
        axis: usize,
    },
    /// Centers and radii.
    Points(Vec<(DVec3, f64)>),
    Mesh(MeshForm),
}

pub(crate) struct MeshForm {
    pub(crate) points: Vec<DVec3>,
    /// With a material slot each.
    pub(crate) triangles: Vec<([u32; 3], u16)>,
    /// They wind clockwise from outside.
    pub(crate) left_handed: bool,
    pub(crate) double_sided: bool,
    pub(crate) approximation: Approximation,
}

/// A shape of a collider at one [`Stretch`].
pub(crate) struct Piece {
    pub(crate) geometry: Geometry,
    /// The collider's space, without its stretch, from the shape's.
    pub(crate) pose: Rigid,
    /// What it holds, in the shape's space.
    pub(crate) solid: Solid,
    /// How far it reaches from the shape's origin.
    pub(crate) radius: f64,
}

/// A collision entry: its name and bytes.
type Entry = (String, Vec<u8>);

/// The shapes of a collider at one [`Stretch`].
#[derive(Default)]
pub(crate) struct Pieces {
    pub(crate) held: Vec<Piece>,
    /// What they name, if they name any.
    pub(crate) entry: Option<Entry>,
    /// What is wrong with them, said of the collider.
    pub(crate) warnings: Vec<&'static str>,
}

/// A round shape's turn from +Y to `axis`, X, Y or Z.
fn from_y(axis: usize) -> DQuat {
    let half = std::f64::consts::FRAC_1_SQRT_2;
    match axis {
        0 => DQuat::from_xyzw(0.0, 0.0, -half, half),
        1 => DQuat::IDENTITY,
        _ => DQuat::from_xyzw(half, 0.0, 0.0, half),
    }
}

/// The points of convex hulls.
type Points = Vec<Vec<[f32; 3]>>;

fn corners(hulls: &[Hull]) -> Points {
    let corners = |h: &Hull| h.points.iter().map(|p| p.as_vec3().to_array()).collect();
    hulls.iter().map(corners).collect()
}

/// The hulls of the parts of each of `forms` at its stretch, none where it doesn't collide as
/// them. They are at the size [`Stretch::sized`] leaves out, so that meshes that differ by it
/// alone share them, and `cache` has those made before.
pub(crate) fn decomposed(
    forms: &[(&Form, Stretch)],
    settings: &PhysicsSettings,
    cache: Option<&Cache>,
) -> Result<Vec<Arc<Points>>> {
    let surface = |&(form, stretch): &(&Form, Stretch)| match form {
        Form::Mesh(mesh) if mesh.approximation == Approximation::ConvexDecomposition => {
            Some(mesh.surface(stretch.sized().1)).filter(|s| !s.is_empty())
        }
        _ => None,
    };
    let keys = forms.par_iter().map(|of| {
        let s = surface(of)?;
        let key = Key::new(Class::Collision, "parts")
            .bytes(bytemuck::cast_slice(&s.points))
            .bytes(bytemuck::cast_slice(&s.triangles))
            .bytes(bytemuck::cast_slice(&s.others))
            .bytes(bytemuck::cast_slice(&s.slivers));
        Some(
            key.debug(&(settings.concavity, settings.hull_points))
                .finish(),
        )
    });
    let keys: Vec<Option<Hash32>> = keys.collect();
    let mut met = FxHashSet::default();
    let first = keys
        .iter()
        .zip(forms)
        .filter_map(|(&key, of)| Some((key?, of)));
    let first: Vec<_> = first.filter(|&(key, _)| met.insert(key)).collect();
    let made = first.par_iter().map(|&(key, of)| {
        let kept = cache.and_then(|c| CollisionGeometry::parse(&c.kept(key)?).ok());
        if let Some(CollisionGeometry::Hulls(hulls)) = kept {
            return Ok((key, Arc::new(hulls)));
        }
        let surface = surface(of).expect("it has a key");
        let concavity = f64::from(settings.concavity);
        let hulls = corners(&decompose(&surface, concavity, settings.hull_points));
        let made = CollisionGeometry::Hulls(hulls.clone());
        cache.map_or(Ok(()), |c| c.keep(key, Class::Collision, &made.to_bytes()))?;
        Ok((key, Arc::new(hulls)))
    });
    let made: FxHashMap<Hash32, Arc<Points>> =
        made.collect::<Result<Vec<_>>>()?.into_iter().collect();
    let of = |key: &Option<Hash32>| key.map_or_else(Default::default, |k| Arc::clone(&made[&k]));
    Ok(keys.iter().map(of).collect())
}

impl Form {
    /// It collides with its triangles, not with what stands in for them.
    pub(crate) fn of_triangles(&self) -> bool {
        use Approximation::{MeshSimplification, None};
        matches!(self, Self::Mesh(m) if matches!(m.approximation, None | MeshSimplification))
    }

    /// Its shapes at `stretch`, where the hulls of its parts are `hulls` ([`decomposed`]). What
    /// triangles hold is known only where they are `weighed`.
    pub(crate) fn pieces(
        &self,
        stretch: Stretch,
        weighed: bool,
        hulls: &Points,
        settings: &PhysicsSettings,
    ) -> Pieces {
        let m = stretch.matrix();
        let lengths = column_lengths(m);
        let largest = lengths.max_element();
        let across = |axis: usize| (lengths[(axis + 1) % 3], lengths[(axis + 2) % 3]);
        let uneven = |a: f64, b: f64| (a - b).abs() > UNEVEN * a.max(b);
        let mut out = Pieces::default();
        if stretch.shears() && !matches!(self, Self::Mesh(_) | Self::Plane { .. }) {
            out.warnings
                .push("is sheared, which its collision shape is not");
        }
        if match *self {
            Self::Sphere { .. } | Self::Points(_) => uneven(lengths.min_element(), largest),
            Self::Round { axis, .. } => {
                let (a, b) = across(axis);
                uneven(a, b)
            }
            _ => false,
        } {
            out.warnings
                .push("is scaled unevenly across its round shape, which takes the larger scale");
        }
        match self {
            Self::Sphere { radius } => {
                out.held.extend(sphere(radius.abs() * largest, DVec3::ZERO));
            }
            Self::Points(points) => {
                let each = points.iter();
                let each = each.filter_map(|&(p, r)| sphere(r * largest, m * p));
                out.held.extend(each);
            }
            Self::Cube { half } => {
                let half = lengths * *half;
                if half.min_element() > 0.0 {
                    out.held.push(cuboid(half, Rigid::IDENTITY));
                }
            }
            &Self::Round {
                axis,
                half,
                bottom,
                top,
                capped,
            } => {
                let (a, b) = across(axis);
                let mut ends = [bottom.abs() * a.max(b), top.abs() * a.max(b)];
                // The rigid part keeps x where the mirror turned it.
                if axis == 0 && stretch.mirrors() {
                    ends.reverse();
                }
                let half = half.abs() * lengths[axis];
                out.held.extend(round(half, ends, capped, from_y(axis)));
            }
            &Self::Plane { axis } => {
                // Across the two axes it spans, on the side its own goes to.
                let up = m.col((axis + 1) % 3).cross(m.col((axis + 2) % 3));
                let up = up.normalize() * if stretch.mirrors() { -1.0 } else { 1.0 };
                out.held.push(Piece {
                    geometry: Geometry::Plane,
                    pose: Rigid::turn(DQuat::from_rotation_arc(DVec3::Y, up)),
                    solid: Solid::EMPTY,
                    radius: 0.0,
                });
            }
            Self::Mesh(mesh) => {
                let made = mesh.piece(stretch, weighed, hulls, settings);
                (out.held, out.entry) = made.map_or_else(Default::default, |(p, e)| (vec![p], e));
            }
        }
        if out.held.is_empty() {
            out.warnings
                .push("has no extent, so it collides with nothing");
        }
        out
    }
}

impl MeshForm {
    fn surface(&self, stretch: Stretch) -> Surface {
        let m = stretch.matrix();
        let points: Vec<DVec3> = self.points.iter().map(|&p| m * p).collect();
        let flip = self.left_handed != stretch.mirrors();
        Surface::new(&points, self.triangles.iter().copied(), flip)
    }

    /// Its shape at `stretch` and the entry that names, `None` where it has no extent.
    fn piece(
        &self,
        stretch: Stretch,
        weighed: bool,
        hulls: &Points,
        settings: &PhysicsSettings,
    ) -> Option<(Piece, Option<Entry>)> {
        let surface = self.surface(stretch);
        if surface.is_empty() {
            return None;
        }
        let points = surface.points();
        let hull = || Hull::new(&points, settings.hull_points);
        let still = |geometry: CollisionGeometry, solid, double_sided| {
            let bytes = geometry.to_bytes();
            let name = names::collision(&key::hex(Hash32::of(&bytes)));
            let piece = Piece {
                geometry: Geometry::Mesh {
                    geometry: AssetId::from_name(&name),
                    double_sided,
                },
                pose: Rigid::IDENTITY,
                solid,
                radius: points.iter().map(|p| p.length()).fold(0.0, f64::max),
            };
            (piece, Some((name, bytes)))
        };
        Some(match self.approximation {
            Approximation::None | Approximation::MeshSimplification => {
                let solid = weighed
                    .then(|| surface.solid().or_else(|| Some(hull()?.solid())))
                    .flatten();
                let surface = match self.approximation {
                    Approximation::None => surface,
                    _ => Some(surface.simplified(settings.error))
                        .filter(|few| !few.is_empty())
                        .unwrap_or(surface),
                };
                still(
                    surface.into_geometry(),
                    solid.unwrap_or(Solid::EMPTY),
                    self.double_sided,
                )
            }
            Approximation::ConvexHull => {
                let hull = hull()?;
                let solid = hull.solid();
                still(CollisionGeometry::Hulls(corners(&[hull])), solid, false)
            }
            Approximation::ConvexDecomposition => {
                let (size, _) = stretch.sized();
                let at_size = |points: &Vec<[f32; 3]>| {
                    let points: Vec<DVec3> = points.iter().map(|&p| wide(p) * size).collect();
                    Hull::new(&points, usize::MAX)
                };
                let hulls: Vec<Hull> = hulls.iter().filter_map(at_size).collect();
                // What the parts of an open or a flat surface hold depends on where it was cut.
                let solid = match surface.solid().is_some_and(|s| s.mass > 0.0) {
                    true => Solid::sum(&hulls.iter().map(Hull::solid).collect::<Vec<_>>()),
                    false => hull()?.solid(),
                };
                still(CollisionGeometry::Hulls(corners(&hulls)), solid, false)
            }
            Approximation::BoundingSphere => {
                let (center, radius) = ball(&points);
                (sphere(radius, center)?, None)
            }
            Approximation::BoundingCube => {
                let fitted = fitting_box(&points, &hull()?);
                let pose = Rigid {
                    position: fitted.center,
                    rotation: fitted.rotation,
                };
                (cuboid(fitted.half, pose), None)
            }
        })
    }
}

fn cuboid(half: DVec3, pose: Rigid) -> Piece {
    Piece {
        geometry: Geometry::Box {
            half_extents: half.as_vec3(),
        },
        pose,
        solid: Solid::of_box(half),
        radius: half.length(),
    }
}

fn sphere(radius: f64, position: DVec3) -> Option<Piece> {
    (radius > 0.0).then(|| Piece {
        geometry: Geometry::Sphere {
            radius: radius as f32,
        },
        pose: Rigid {
            position,
            ..Rigid::IDENTITY
        },
        solid: Solid::of_ball(radius),
        radius,
    })
}

/// A capsule or cylinder `half` up and down +Y, which `turn` takes to its axis, with the radii
/// of its low and high ends.
fn round(half: f64, [bottom, top]: [f64; 2], capped: bool, turn: DQuat) -> Option<Piece> {
    let widest = bottom.max(top);
    if widest <= 0.0 || (!capped && half <= 0.0) {
        return None;
    }
    if half <= 0.0 {
        return sphere(widest, DVec3::ZERO);
    }
    let (half_height, low, high) = (half as f32, bottom as f32, top as f32);
    let (geometry, solid, radius) = match capped {
        true => (
            Geometry::Capsule {
                half_height,
                bottom: low,
                top: high,
            },
            Solid::of_capsule(half, bottom, top),
            half + widest,
        ),
        false => (
            Geometry::Cylinder {
                half_height,
                bottom: low,
                top: high,
            },
            Solid::of_cylinder(half, bottom, top),
            half.hypot(widest),
        ),
    };
    Some(Piece {
        geometry,
        pose: Rigid::turn(turn),
        solid,
        radius,
    })
}
