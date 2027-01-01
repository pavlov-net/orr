//! Cooked physics, its shapes built for Jolt.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use jolt::{CompoundPart, DEFAULT_CONVEX_RADIUS, GroupFilter, MAX_MESH_MATERIALS, Shape};
use orr::math::Vec3;
use orr::pack::collision::CollisionGeometry;
use orr::pack::physics::{self, Collider, Follow, Geometry, PhysicsInfo, Pose};
use orr::pack::{Aabb, Archive, AssetId, Class};

use crate::contacts::Surface;
use crate::{Error, Result, joints};

/// The material number of shapes that name no material.
pub(crate) const NO_MATERIAL: u32 = u32::MAX;

/// The thinnest that a box gets. Boxes around flat meshes have no thickness, and Jolt needs some.
/// This is well below the overlap that it leaves between touching shapes, 0.02 m.
const THINNEST: f32 = 1e-3;

/// The length in meters that shorter convex hulls have while Jolt builds them. It builds to within
/// 1 mm, and refuses a hull without a triangle of 1 mm².
const HULL_LENGTH: f32 = 0.05;

/// Jolt leaves a triangle out of a mesh if two of its edges span less than this, in m². Meshes with
/// such triangles are [`ENLARGED`] while Jolt builds them.
const SMALLEST_TRIANGLE: f32 = 1e-6;
const ENLARGED: f32 = 1000.0;

/// How far from its origin a mesh can reach, in meters. Jolt keeps the bounds of its triangles as
/// half floats.
const FARTHEST: f32 = 6e4;

/// Jolt clips contacts with a plane against a square of this half size around the plane's origin,
/// and nothing collides outside of it. `f32` has steps of 0.25 mm here.
const PLANE_SIZE: f32 = 4096.0;

/// What a cooked source or model collides with and how it moves, with its shapes built. Spawn any
/// number of copies of it with [`Simulation::spawn`](crate::Simulation::spawn).
#[derive(Debug)]
pub struct PhysicsAsset {
    info: PhysicsInfo,
    pub(crate) pieces: Vec<Piece>,
    surfaces: Vec<Surface>,
    /// The joints of skeletons with the pieces that follow them, in order.
    followers: Vec<(AssetId, u32, u32)>,
    /// The joints with motors between two bodies that follow joints of the same skeleton, in the
    /// order of the skeletons.
    driven: Vec<(AssetId, u32)>,
    /// Pairs of pieces that always pass through each other, in order, lower index first.
    apart: Vec<Pair>,
    /// More of them, which only do until the joints between them have broken.
    apart_while_held: Vec<Pair>,
    /// Keeps the pieces of `apart` from colliding.
    filter: Option<GroupFilter>,
    /// Pairs of shapes to keep apart that only make up a part of their pieces, in both orders.
    pub(crate) shapes_apart: Vec<[u32; 2]>,
    /// Tells tables of collision groups apart. The entries of a source share one, so that a shape
    /// of one entry can be compared with one of another.
    pub(crate) filters: u64,
}

/// What becomes one body in Jolt: a cooked body, or a cooked shape that has none. The pieces of the
/// bodies come first, in order.
#[derive(Debug)]
pub(crate) struct Piece {
    /// In the space of the entry.
    pub pose: Pose,
    pub shape: Shape,
    /// The cooked shape that each part of `shape` comes from.
    pub parts: Vec<u32>,
    /// It is in a pair of pieces that pass through each other.
    pub paired: bool,
    /// Some of its shapes pass through others.
    pub passes: bool,
}

/// Two pieces.
pub(crate) type Pair = (u32, u32);

impl PhysicsAsset {
    /// Reads the physics entry `id` of `archive` and builds its shapes. `id` is that of
    /// [`names::physics`](orr::pack::names::physics), for a source or for one of its models.
    ///
    /// Large meshes take a while, so run this on a thread that you lend to orr's loading side:
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use orr::pack::{Archive, AssetId, names};
    /// # use orr_jolt::PhysicsAsset;
    /// # fn load(renderer: &orr::Renderer, archive: Arc<Archive>) {
    /// let id = AssetId::from_name(&names::physics("crate"));
    /// let job = renderer
    ///     .loading()
    ///     .spawn_result(move || PhysicsAsset::load(&archive, id));
    /// # }
    /// ```
    pub fn load(archive: &Archive, id: AssetId) -> Result<Self> {
        let info = PhysicsInfo::parse(&read(archive, id, Class::Physics)?)?;
        Self::new(info, |id| {
            Ok(CollisionGeometry::parse(&read(
                archive,
                id,
                Class::Collision,
            )?)?)
        })
    }

    /// Builds the shapes of `info`. `geometry` reads the collision geometry that they name.
    pub fn new(
        info: PhysicsInfo,
        mut geometry: impl FnMut(AssetId) -> Result<CollisionGeometry>,
    ) -> Result<Self> {
        let mut built = HashMap::new();
        let mut build = |index: u32, pose: Pose| -> Result<Vec<Part>> {
            let shape = &info.shapes[index as usize];
            let shapes = build_shape(shape, &mut built, &mut geometry).map_err(|e| match e {
                Error::Jolt(jolt::Error::Shape(error)) => Error::Shape {
                    name: shape.name.clone(),
                    error,
                },
                other => other,
            })?;
            let part = |shape| Part { index, pose, shape };
            Ok(shapes.into_iter().map(part).collect())
        };

        let mut parts_of = vec![Vec::new(); info.bodies.len()];
        let mut standing = Vec::new();
        for (shape, index) in info.shapes.iter().zip(0..) {
            match shape.body {
                Some(body) => parts_of[body as usize].extend(build(index, shape.pose)?),
                None => {
                    let parts = build(index, Pose::IDENTITY)?;
                    standing.push(Piece::new(shape.pose, compound(&parts)?, &parts));
                }
            }
        }
        let mut pieces = Vec::with_capacity(info.bodies.len() + standing.len());
        for (body, parts) in info.bodies.iter().zip(&parts_of) {
            let mut shape = compound(parts)?;
            let offset = body.center_of_mass - shape.center_of_mass();
            if offset != Vec3::ZERO {
                shape = shape.offset_center_of_mass(offset)?;
            }
            pieces.push(Piece::new(body.pose, shape, parts));
        }
        pieces.append(&mut standing);

        let surfaces = info.materials.iter().map(|material| Surface {
            static_friction: material.static_friction,
            dynamic_friction: material.dynamic_friction,
            restitution: material.restitution,
        });
        let mut hasher = DefaultHasher::new();
        info.groups.hash(&mut hasher);
        for filter in &info.filters {
            (&filter.groups, &filter.ignores).hash(&mut hasher);
        }
        let mut asset = Self {
            surfaces: surfaces.collect(),
            pieces,
            followers: Vec::new(),
            driven: Vec::new(),
            apart: Vec::new(),
            apart_while_held: Vec::new(),
            filter: None,
            shapes_apart: Vec::new(),
            filters: hasher.finish(),
            info,
        };
        let followers = (0..asset.pieces.len() as u32).filter_map(|piece| {
            let follow = asset.follow(piece)?;
            Some((follow.skeleton, follow.joint, piece))
        });
        asset.followers = followers.collect();
        asset.followers.sort_unstable();
        let joints = (0..).zip(&asset.info.joints);
        let driven = joints.filter_map(|(index, joint)| {
            let of = |body: Option<u32>| Some(asset.follow(body?)?.skeleton);
            let [a, b] = joint.bodies.map(of);
            (a? == b? && joints::motors(&joint.kind).next().is_some()).then_some((a?, index))
        });
        asset.driven = driven.collect();
        asset.driven.sort_unstable();
        asset.keep_apart()?;
        Ok(asset)
    }

    /// The records it was built from. Indices of bodies, joints and shapes are the same everywhere.
    pub fn info(&self) -> &PhysicsInfo {
        &self.info
    }

    /// The piece of a cooked shape.
    pub(crate) fn piece_of(&self, shape: u32) -> usize {
        let bodies = self.info.bodies.len();
        match self.info.shapes[shape as usize].body {
            Some(body) => body as usize,
            None => {
                let standing = &self.pieces[bodies..];
                bodies + standing.partition_point(|piece| piece.parts[0] < shape)
            }
        }
    }

    /// What moves a piece that follows a skeleton.
    pub(crate) fn follow(&self, piece: u32) -> Option<&Follow> {
        match self.info.bodies.get(piece as usize) {
            Some(body) => body.follow.as_ref(),
            None => {
                let shape = self.pieces[piece as usize].parts[0];
                self.info.shapes[shape as usize].follow.as_ref()
            }
        }
    }

    /// The joints of `skeleton`, in order, with the pieces that follow them.
    pub(crate) fn followers(&self, skeleton: AssetId) -> impl Iterator<Item = (u32, u32)> {
        let first = self.followers.partition_point(|&(id, ..)| id < skeleton);
        let of_it = self.followers[first..].iter();
        of_it
            .take_while(move |&&(id, ..)| id == skeleton)
            .map(|&(_, joint, piece)| (joint, piece))
    }

    /// The joints with motors between two bodies that follow joints of `skeleton`.
    pub(crate) fn driven(&self, skeleton: AssetId) -> impl Iterator<Item = u32> {
        let first = self.driven.partition_point(|&(id, _)| id < skeleton);
        let of_it = self.driven[first..].iter();
        of_it
            .take_while(move |&&(id, _)| id == skeleton)
            .map(|&(_, index)| index)
    }

    /// How a material of the source rubs and bounces, which Jolt knows by its number.
    pub(crate) fn surface(&self, material: Option<u32>) -> Option<Surface> {
        self.surfaces.get(material? as usize).copied()
    }

    /// The surfaces of a piece. Repeats them.
    pub(crate) fn surfaces(&self, piece: &Piece) -> impl Iterator<Item = Option<Surface>> {
        let shapes = piece.parts.iter();
        shapes
            .flat_map(|&shape| &self.info.shapes[shape as usize].materials)
            .map(|&material| self.surface(material))
    }

    /// Keeps a copy's pieces apart, which are its members. None if they all collide.
    pub(crate) fn filter(&self) -> Result<Option<GroupFilter>> {
        if self.apart_while_held.is_empty() {
            return Ok(self.filter.clone());
        }
        // The joints of each copy break on their own.
        let pairs = [&self.apart[..], &self.apart_while_held].concat();
        let filter = GroupFilter::new(self.pieces.len() as u32, &pairs)?;
        Ok(Some(filter))
    }

    /// The pairs of pieces that `joint` keeps from colliding.
    fn joined(&self, joint: &physics::Joint) -> Vec<Pair> {
        if joint.collides {
            return Vec::new();
        }
        let held_to = joint.held_to.iter();
        let held_to = held_to.map(|&shape| self.piece_of(shape) as u32);
        let mut pieces = joint.bodies.into_iter().flatten().chain(held_to);
        let body = pieces.next().expect("a joint holds a body");
        pieces.filter_map(|other| pair(body, other)).collect()
    }

    /// Those of [`Self::joined`] that collide once the joints between them have broken.
    pub(crate) fn held_apart(&self, joint: &physics::Joint) -> Vec<Pair> {
        let mut pairs = self.joined(joint);
        pairs.retain(|pair| self.apart_while_held.binary_search(pair).is_ok());
        pairs
    }

    /// Sorts what the source keeps from colliding into pairs of pieces and pairs of shapes.
    fn keep_apart(&mut self) -> Result<()> {
        for &[a, b] in &self.info.excluded {
            let whole = |collider| match collider {
                Collider::Body(body) => Some(body),
                Collider::Shape(shape) => {
                    let piece = self.piece_of(shape);
                    let alone = self.pieces[piece].parts.iter().all(|&part| part == shape);
                    alone.then_some(piece as u32)
                }
            };
            if let (Some(a), Some(b)) = (whole(a), whole(b)) {
                self.apart.extend(pair(a, b));
                continue;
            }
            let shapes = |collider| match collider {
                Collider::Body(body) => self.pieces[body as usize].parts.clone(),
                Collider::Shape(shape) => vec![shape],
            };
            let b = shapes(b);
            for a in shapes(a) {
                let both = b.iter().flat_map(|&b| [[a, b], [b, a]]);
                self.shapes_apart.extend(both);
            }
        }
        for joint in &self.info.joints {
            let pairs = self.joined(joint);
            match breaks(joint) {
                true => self.apart_while_held.extend(pairs),
                false => self.apart.extend(pairs),
            }
        }
        self.shapes_apart.sort_unstable();
        self.shapes_apart.dedup();
        self.apart.sort_unstable();
        self.apart.dedup();
        let always = &self.apart;
        self.apart_while_held
            .retain(|pair| always.binary_search(pair).is_err());
        self.apart_while_held.sort_unstable();
        self.apart_while_held.dedup();

        for &(a, b) in self.apart.iter().chain(&self.apart_while_held) {
            for piece in [a, b] {
                self.pieces[piece as usize].paired = true;
            }
        }
        for piece in &mut self.pieces {
            piece.passes = piece.parts.iter().any(|&shape| {
                let filter = self.info.shapes[shape as usize].filter;
                let apart = &self.shapes_apart;
                !self.info.filters[filter as usize].ignores.is_empty()
                    || apart.binary_search_by_key(&shape, |pair| pair[0]).is_ok()
            });
        }
        if !self.apart.is_empty() {
            let members = self.pieces.len() as u32;
            self.filter = Some(GroupFilter::new(members, &self.apart)?);
        }
        Ok(())
    }
}

fn pair(a: u32, b: u32) -> Option<Pair> {
    (a != b).then_some((a.min(b), a.max(b)))
}

/// Whether a joint gives way to some force or torque.
pub(crate) fn breaks(joint: &physics::Joint) -> bool {
    joint.break_force.is_finite() || joint.break_torque.is_finite()
}

impl Piece {
    fn new(pose: Pose, shape: Shape, parts: &[Part]) -> Self {
        Self {
            pose,
            shape,
            parts: parts.iter().map(|part| part.index).collect(),
            paired: false,
            passes: false,
        }
    }
}

/// The first blob of entry `id`, which must be of `class`.
fn read(archive: &Archive, id: AssetId, class: Class) -> Result<Vec<u8>> {
    Ok(read_all(archive, id, class)?.swap_remove(0))
}

/// The blobs of an entry of `archive`.
pub(crate) fn read_all(archive: &Archive, id: AssetId, class: Class) -> Result<Vec<Vec<u8>>> {
    let schema = class.schema().expect("a class of orr_pack");
    let entry = archive.expect(id, class.into(), schema)?;
    let blobs = archive.blobs(entry).iter().map(|blob| {
        let mut bytes = vec![0; blob.raw_len as usize];
        archive.read(blob, &mut bytes)?;
        Ok(bytes)
    });
    blobs.collect()
}

/// One of the Jolt shapes that make up a piece.
#[derive(Clone)]
struct Part {
    /// The cooked shape it comes from.
    index: u32,
    /// In the space of the piece.
    pose: Pose,
    shape: Shape,
}

/// The same geometry with the same materials, on both sides or not, builds to the same shapes.
type Built = HashMap<(AssetId, bool, Vec<Option<u32>>), Vec<Shape>>;

/// The Jolt shapes that make up a cooked one.
fn build_shape(
    shape: &physics::Shape,
    built: &mut Built,
    read: &mut impl FnMut(AssetId) -> Result<CollisionGeometry>,
) -> Result<Vec<Shape>> {
    let id = |slot: usize| shape.materials[slot].unwrap_or(NO_MATERIAL);
    let made = match shape.geometry {
        Geometry::Sphere { radius } => Shape::sphere(radius),
        Geometry::Box { half_extents } => {
            let half = half_extents.max(Vec3::splat(THINNEST / 2.0));
            Shape::cuboid_with_convex_radius(half, rounding(half.min_element()))
        }
        Geometry::Capsule {
            half_height,
            bottom,
            top,
        } => {
            let [top, bottom] = [top, bottom].map(|radius| radius.max(THINNEST / 2.0));
            Shape::tapered_capsule(half_height, top, bottom)
        }
        Geometry::Cylinder {
            half_height,
            bottom,
            top,
        } => {
            let rounding = rounding(half_height.min(top.max(bottom)));
            Shape::tapered_cylinder_with_convex_radius(half_height, top, bottom, rounding)
        }
        Geometry::Plane => Shape::plane(Vec3::Y, 0.0, PLANE_SIZE),
        Geometry::Mesh {
            geometry,
            double_sided,
        } => {
            let key = (geometry, double_sided, shape.materials.clone());
            if let Some(shapes) = built.get(&key) {
                return Ok(shapes.clone());
            }
            let mut shapes = match read(geometry)? {
                CollisionGeometry::Hulls(hulls) => hulls
                    .iter()
                    .map(|points| Ok(build_hull(points)?.with_material(id(0))?))
                    .collect::<Result<_>>()?,
                CollisionGeometry::Triangles {
                    points,
                    triangles,
                    slots,
                } => {
                    let materials = slots.iter().map(|&slot| id(usize::from(slot))).collect();
                    build_mesh(points, triangles, materials, double_sided)?
                }
            };
            if shapes.is_empty() {
                shapes.push(Shape::empty(Vec3::ZERO)?);
            }
            built.insert(key, shapes.clone());
            return Ok(shapes);
        }
    };
    Ok(vec![made?.with_material(id(0))?])
}

fn build_hull(points: &[[f32; 3]]) -> Result<Shape, jolt::ShapeError> {
    let mut bounds = Aabb::EMPTY;
    points.iter().for_each(|&point| bounds.extend(point));
    let size = Vec3::from(bounds.max) - Vec3::from(bounds.min);
    let scale = (HULL_LENGTH / size.max_element()).max(1.0);
    let points: Vec<_> = points.iter().map(|p| p.map(|x| x * scale)).collect();
    reduced(Shape::convex_hull(&points)?, scale)
}

/// A shape that was built `scale` times as large, at its own size.
fn reduced(shape: Shape, scale: f32) -> Result<Shape, jolt::ShapeError> {
    match scale > 1.0 {
        true => shape.scaled([scale.recip(); 3]),
        false => Ok(shape),
    }
}

/// Jolt's meshes have one side and at most [`MAX_MESH_MATERIALS`] materials.
fn build_mesh(
    mut points: Vec<[f32; 3]>,
    mut triangles: Vec<[u32; 3]>,
    materials: Vec<u32>,
    double_sided: bool,
) -> Result<Vec<Shape>> {
    let small = triangles.iter().any(|triangle| {
        let [a, b, c] = triangle.map(|corner| Vec3::from(points[corner as usize]));
        (b - a).cross(c - a).length() < SMALLEST_TRIANGLE
    });
    let mut scale = 1.0;
    if small {
        let coordinates = points.as_flattened_mut();
        let reach = coordinates.iter().fold(0.0_f32, |far, x| x.abs().max(far));
        scale = (FARTHEST / reach).clamp(1.0, ENLARGED);
        coordinates.iter_mut().for_each(|x| *x *= scale);
    }
    let mut distinct = materials.clone();
    distinct.sort_unstable();
    distinct.dedup();
    let mut shapes = Vec::new();
    for _ in 0..1 + u32::from(double_sided) {
        for held in distinct.chunks(MAX_MESH_MATERIALS) {
            let (triangles, materials): (Vec<_>, Vec<_>) = triangles
                .iter()
                .zip(&materials)
                .filter(|(_, material)| held.binary_search(material).is_ok())
                .unzip();
            let shape = Shape::mesh_with_materials(&points, &triangles, &materials)?;
            shapes.push(reduced(shape, scale)?);
        }
        for triangle in &mut triangles {
            triangle.swap(1, 2);
        }
    }
    Ok(shapes)
}

/// How far to round the edges of a shape whose shortest distance from its center to a side is
/// `reach`, which speeds up collisions: at most a tenth of it, so that small shapes keep their form.
fn rounding(reach: f32) -> f32 {
    DEFAULT_CONVEX_RADIUS.min(0.1 * reach)
}

/// The shapes at their poses in one, or nothing around the origin without any.
fn compound(parts: &[Part]) -> Result<Shape> {
    if parts.is_empty() {
        return Ok(Shape::empty(Vec3::ZERO)?);
    }
    let parts: Vec<_> = parts
        .iter()
        .map(|part| {
            let Pose { position, rotation } = part.pose;
            CompoundPart::new(&part.shape, position.as_vec3(), rotation)
        })
        .collect();
    Ok(Shape::compound(&parts)?)
}
