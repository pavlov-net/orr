//! What a scene importer (glTF, USD) hands the planner: models with their meshes, the
//! materials and images they use, skeletons with their clips, instanced models and their
//! placements, and the files it read.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use orr_math::{DMat3, DMat4, DVec3, Mat3, Mat4, Quat, Vec3};
use orr_pack::Aabb;
use orr_pack::instance::{POSITION_BITS, morton};
use orr_pack::material::{Material, slot};
use orr_pack::names::{MaterialBase, MaterialName, ModelName};
use orr_pack::physics::PhysicsInfo;
use orr_pack::skeleton::SkeletonInfo;
use orr_pack::sound::SoundMaterial;
use serde::Deserialize;

use crate::groom::GroomData;
use crate::instances::InstanceMotion;
use crate::mesh::{self, MeshSettings, MeshSource};
use crate::recording::Recordings;
use crate::shading_model::ShadingModel;
use crate::skin::{ClipSettings, ClipSource, Reach, RigSpace, spectral_norm};
use crate::sound::Said;
use crate::splats::SceneSplats;
use crate::state::Input;
use crate::subd::{CageData, SubdSettings};
use crate::texture::color::ImageColor;
use crate::texture::material::{ImageFile, MaterialTextures};

/// Selects nodes of a scene (glTF nodes, USD prims) as models.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NodeSelect {
    /// A node whose name contains this becomes a model named after it, unless an ancestor
    /// already did.
    pub node: String,
}

/// Rigid parts from a per-vertex attribute.
#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PartAttribute {
    /// Custom vertex attribute name, such as `_ID`: integer, or float scalar rounded to the
    /// nearest integer. A triangle whose corners carry several values belongs to each of their
    /// parts.
    pub name: String,
    /// Declared value count; every value is below it, and values without triangles stay as
    /// empty parts.
    pub parts: u16,
    /// One part per (value, section):
    /// $\mathit{part} = \mathit{value} \times \mathit{sections} + \mathit{section}$.
    pub by_section: bool,
    /// Custom per-vertex vec3 pivot attribute, read without a skin.
    pub pivot: Option<String>,
}

/// Collision geometry blobs ([`orr_pack::collision`]) by entry name.
pub(crate) type Collision = BTreeMap<String, Vec<u8>>;

pub(crate) struct Scene {
    pub(crate) models: Vec<SceneModel>,
    pub(crate) materials: Vec<SceneMaterial>,
    pub(crate) images: Vec<ImageFile>,
    pub(crate) skeletons: Vec<SceneSkeleton>,
    /// How the skeletons' clips are resampled.
    pub(crate) clips: ClipSettings,
    pub(crate) instances: Vec<PlacedModel>,
    /// The source's groups and partitions: the layout ([`orr_pack::layout`]) a scene source
    /// cooks. No partitions: the source cooks no layout.
    pub(crate) groups: Vec<orr_pack::layout::Group>,
    pub(crate) partitions: Vec<ScenePartition>,
    /// Its fields of Gaussian splats, which the partitions place.
    pub(crate) splats: Vec<SceneSplats>,
    /// The sound files the partitions' sounds play, by entry name.
    pub(crate) sounds: Recordings,
    /// The physics of the source and of its models.
    pub(crate) physics: Vec<ScenePhysics>,
    /// The collision geometry `physics` names.
    pub(crate) collision: Collision,
    /// Every file read.
    pub(crate) files: Vec<Input>,
    pub(crate) warnings: Vec<String>,
}

/// A partition of a scene source: the groups that hold it, ascending, and its lights, cameras,
/// domes, splats and sounds in scene space.
#[derive(Clone, Debug, Default)]
pub(crate) struct ScenePartition {
    pub(crate) groups: Vec<u32>,
    pub(crate) lights: Vec<orr_pack::layout::NamedLight>,
    pub(crate) cameras: Vec<orr_pack::layout::CameraSource>,
    pub(crate) domes: Vec<SceneDome>,
    /// Copies of the source's splat fields, each with its index in [`Scene::splats`].
    pub(crate) splats: Vec<(usize, Placed)>,
    pub(crate) sounds: Vec<orr_pack::layout::PlacedSound>,
}

/// Light from a distant environment, as [`orr_pack::layout::EnvironmentSource`] states it, of
/// an image among the scene's images, read as its rules say, or of `color` alone without one.
#[derive(Clone, Debug)]
pub(crate) struct SceneDome {
    pub(crate) image: Option<(usize, ImageColor)>,
    pub(crate) rotation: Quat,
    pub(crate) color: Vec3,
}

impl Scene {
    /// Per skeleton, each joint's reach: the farthest, in the joint's own space (its inverse
    /// bind of skeleton space), from its origin of anything it moves. That is the vertices and
    /// cage points weighted to it and the parts it poses, in their bind pose, and the copies that
    /// hang from it: their model's points as placed, or as their rows move them while the
    /// skeleton's clips run, in model space, where the skeleton's origin places its space. Each
    /// point stands off by as much as its model's displacement can move it, which the joint may
    /// carry along or which may follow the posed normal ([`Reach`]).
    pub(crate) fn reaches(&self) -> Vec<Vec<Reach>> {
        let mut out: Vec<Vec<Reach>> = self
            .skeletons
            .iter()
            .map(|s| vec![Reach::default(); s.info.joint_count()])
            .collect();
        let binds: Vec<Vec<DMat4>> = self
            .skeletons
            .iter()
            .map(|s| {
                let ib = s.info.inverse_binds.iter();
                ib.map(|&b| Mat4::from(b).as_dmat4()).collect()
            })
            .collect();
        let stretches: Vec<Vec<f64>> = binds
            .iter()
            .map(|b| {
                b.iter()
                    .map(|&ib| spectral_norm(DMat3::from_mat4(ib)))
                    .collect()
            })
            .collect();
        for m in &self.models {
            let Some(s) = m.skeleton else { continue };
            let (reach, binds, stretches) = (&mut out[s], &binds[s], &stretches[s]);
            let lift = self.lift(m);
            let mut moves = |j: usize, p: DVec3| {
                let far = binds[j].transform_point3(p).length() + stretches[j] * lift;
                reach[j].carried = reach[j].carried.max(far);
                reach[j].lift = reach[j].lift.max(lift);
            };
            let mesh = m.mesh.data();
            for (i, &p) in mesh.positions.iter().enumerate() {
                let p = Vec3::from(p).as_dvec3();
                if let Some(skin) = &mesh.skin {
                    for k in (0..4).filter(|&k| skin.weights[i][k] > 0) {
                        moves(usize::from(skin.joints[i][k]), p);
                    }
                }
                // A part's joint poses it.
                if let Some(parts) = &mesh.parts {
                    let v = parts.values[i];
                    let j = parts.joints.as_ref().map_or(v, |j| j[usize::from(v)]);
                    moves(usize::from(j), p);
                }
            }
            if let Some(cage) = &m.subd
                && let Some(skin) = &cage.cage.skin
            {
                for (p, influence) in cage.cage.cage.positions.iter().zip(skin) {
                    for k in (0..4).filter(|&k| influence.weights[k] > 0) {
                        moves(usize::from(influence.joints[k]), p.as_dvec3());
                    }
                }
            }
            for strands in m
                .groom
                .iter()
                .flat_map(|g| [&g.groom.strands, &g.groom.guides])
            {
                for (v, influence) in strands.vertices.iter().zip(strands.skin.iter().flatten()) {
                    let p = Vec3::from(v.position).as_dvec3();
                    for k in (0..4).filter(|&k| influence.weights[k] > 0) {
                        moves(usize::from(influence.joints[k]), p);
                    }
                }
            }
        }
        for copies in &self.instances {
            let Some((s, joint)) = copies.frame else {
                continue;
            };
            let model = self.models.iter().find(|m| m.name == copies.model);
            let model = model.expect("copies place a model of the scene");
            let ib = binds[s][usize::from(joint)] * self.skeletons[s].space.to_bind_space();
            // A model with a skeleton stands at its origin.
            let own = model
                .skeleton
                .map_or(DVec3::ZERO, |k| self.skeletons[k].info.origin);
            let reach = &mut out[s][usize::from(joint)];
            let points: Vec<DVec3> = model.points().collect();
            let lift = self.lift(model);
            reach.lift = reach.lift.max(lift);
            let carried = &mut reach.carried;
            match &copies.motion {
                None => {
                    let (center, radius) = sphere(&points);
                    let (center, radius) = (center + own, radius + lift);
                    for p in &copies.placed {
                        let linear = DMat3::from_mat4(ib) * p.linear.as_dmat3();
                        let at = ib.transform_point3(p.position + p.linear.as_dmat3() * center);
                        *carried = carried.max(at.length() + spectral_norm(linear) * radius);
                    }
                }
                Some(motion) => {
                    let spans = self.skeletons[s].clips.iter().map(|c| c.1.span);
                    let (lo, hi) = spans.fold((f64::MAX, f64::MIN), |(lo, hi), (start, length)| {
                        (lo.min(start), hi.max(start + length))
                    });
                    let right = motion.right * DMat4::from_translation(own);
                    let placed = points.iter().map(|&p| right.transform_point3(p));
                    let radius = placed.map(DVec3::length).fold(0.0, f64::max);
                    let radius = radius + spectral_norm(DMat3::from_mat4(right)) * lift;
                    *carried = carried.max(moving_reach(ib, motion, (lo, hi), radius));
                }
            }
        }
        let followed = self
            .physics
            .iter()
            .flat_map(|p| p.body_follows.iter().chain(&p.shape_follows));
        for f in followed.flatten() {
            let carried = &mut out[f.skeleton][usize::from(f.joint)].carried;
            *carried = carried.max(f.reach);
        }
        out
    }

    /// Puts each skeleton's bind space on the grid of the meshes it holds, which may be coarser
    /// than the meter its origin stands on, so that their vertices and the copies that place
    /// them sit on it: a joined model's grid holds every placement of it.
    pub(crate) fn snap_rigs(&mut self) {
        for s in 0..self.skeletons.len() {
            let grids: Vec<(Aabb, i8, i8)> = self
                .models
                .iter()
                .filter(|m| m.skeleton == Some(s))
                .filter_map(|m| match &m.mesh {
                    MeshSource::Data(d) if !d.positions.is_empty() => {
                        let mut b = mesh::position_bounds(&d.positions);
                        // Static displacement baked into the mesh moves its points by up to
                        // the lift, and the mesh's grid then holds the moved box.
                        if m.settings.displace_static.is_some() {
                            b = grown(&b, self.lift(m));
                        }
                        Some((
                            b,
                            m.settings.position_step_log2,
                            d.min_exponent.unwrap_or(i8::MIN),
                        ))
                    }
                    _ => None,
                })
                .collect();
            // A mesh's grid follows the size of its coordinates, which a move can raise: snap
            // the origin again until the grid of the moved meshes holds it, then move them once,
            // so each coordinate rounds once.
            let from = self.skeletons[s].space.bind_origin;
            let mut to = from;
            while let Some(k) = rig_exponent(&grids, to - from) {
                let next = RigSpace::snapped(to, k);
                if next == to {
                    break;
                }
                to = next;
            }
            let delta = to - from;
            if delta == DVec3::ZERO {
                continue;
            }
            let sk = &mut self.skeletons[s];
            sk.space.shift(&mut sk.info, delta);
            let moved = |p: &mut [f32; 3]| *p = moved_by(*p, delta);
            for m in self.models.iter_mut().filter(|m| m.skeleton == Some(s)) {
                if let MeshSource::Data(d) = &mut m.mesh {
                    let d = Arc::make_mut(d);
                    d.positions.iter_mut().for_each(moved);
                    if let Some(parts) = &mut d.parts {
                        match &mut parts.pivots {
                            mesh::Pivots::PerValue(p) | mesh::Pivots::PerVertex(p) => {
                                p.iter_mut().for_each(moved);
                            }
                            mesh::Pivots::Origin => {}
                        }
                        if let Some(e) = &mut parts.elements {
                            let by = orr_math::DAffine3::from_translation(delta);
                            e.placements.iter_mut().for_each(|a| *a = by * *a);
                        }
                    }
                }
                if let Some(cage) = &mut m.subd {
                    for p in &mut cage.cage.cage.positions {
                        *p = Vec3::from(moved_by(p.to_array(), delta));
                    }
                }
                if let Some(SceneGroom { groom, .. }) = &mut m.groom {
                    for strands in [&mut groom.strands, &mut groom.guides] {
                        let vertices = strands.vertices.iter_mut();
                        vertices.for_each(|v| moved(&mut v.position));
                    }
                }
            }
        }
    }

    /// The farthest displacement can move a point of model `m`, in its space: the most any of
    /// its mesh's and cage's sections declares, through the section's frame.
    fn lift(&self, m: &SceneModel) -> f64 {
        let reach = |i: usize, stretch: [f32; 2]| {
            f64::from(self.materials[i].material.displacement_reach() * stretch[1])
        };
        let sections = m.mesh.sections().iter().zip(&m.materials);
        let mesh = sections.map(|(s, &i)| reach(i, s.stretch()));
        let cage = m.subd.iter().flat_map(|c| {
            let sections = c.materials.iter().enumerate();
            sections.map(|(s, &i)| reach(i, c.cage.stretch(s)))
        });
        mesh.chain(cage).fold(0.0, f64::max)
    }
}

/// Box `b` grown by `by` m on every side, its corners rounded outward.
pub(crate) fn grown(b: &Aabb, by: f64) -> Aabb {
    let out = |x: f32, by: f64| {
        let want = f64::from(x) + by;
        let y = want as f32;
        match f64::from(y).partial_cmp(&want) {
            Some(std::cmp::Ordering::Less) if by > 0.0 => y.next_up(),
            Some(std::cmp::Ordering::Greater) if by < 0.0 => y.next_down(),
            _ => y,
        }
    };
    Aabb {
        min: b.min.map(|x| out(x, -by)),
        max: b.max.map(|x| out(x, by)),
    }
}

/// Point `p` of a rig's bind space once the space moves by `delta`.
fn moved_by(p: [f32; 3], delta: DVec3) -> [f32; 3] {
    (Vec3::from(p).as_dvec3() - delta).as_vec3().to_array()
}

/// The exponent of the coarsest grid of a rig's meshes, each the box its cooked positions stay
/// in, the step it asks for and the least exponent it takes, once bind space moves by `delta`;
/// `None` for a rig of no meshes. [`moved_by`] rises with each coordinate, so it moves a box to
/// the box of the moved positions.
fn rig_exponent(grids: &[(Aabb, i8, i8)], delta: DVec3) -> Option<i8> {
    grids
        .iter()
        .map(|&(b, step_log2, least)| {
            let moved = Aabb {
                min: moved_by(b.min, delta),
                max: moved_by(b.max, delta),
            };
            mesh::bounds_exponent(&moved, step_log2).max(least)
        })
        .max()
}

/// The farthest a copy of `motion`'s rows comes from the origin of the space `ib` takes theirs to,
/// while the clock runs over `clock` (s), for a model whose points `right` takes within `radius` of
/// its origin. A row at `dt` into its interval stands at
/// $p + \mathit{dt}\,(v + a\,\mathit{dt} / 2)$ from its anchor, turned, and scaled by at most the
/// largest of $s + g\,\mathit{dt}$ on an axis.
fn moving_reach(ib: DMat4, motion: &InstanceMotion, clock: (f64, f64), radius: f64) -> f64 {
    let to = ib * motion.left;
    let stretch = spectral_norm(DMat3::from_mat4(to));
    let records = motion.anchors.len();
    let mut reach: f64 = 0.0;
    for (k, &start) in motion.times.iter().enumerate() {
        // The first interval runs back without end, and the last on.
        let from = if k == 0 { f64::MIN } else { start };
        let to_time = motion.times.get(k + 1).copied().unwrap_or(f64::MAX);
        let (a, b) = (from.max(clock.0), to_time.min(clock.1));
        if a > b {
            continue;
        }
        let (da, db) = (a - start, b - start);
        let far = da.abs().max(db.abs());
        for (i, anchor) in motion.anchors.iter().enumerate() {
            let row = &motion.rows[k * records + i];
            if row.rotation == [0.0; 4] {
                continue;
            }
            let v = |x: [f32; 3]| Vec3::from(x).as_dvec3();
            let at = DVec3::from_array(*anchor) + v(row.position);
            let path =
                v(row.velocity).length() * far + v(row.acceleration).length() * far * far / 2.0;
            let scale = |dt: f64| (v(row.scale) + v(row.growth) * dt).abs().max_element();
            let size = scale(da).max(scale(db)) * radius;
            reach = reach.max(to.transform_point3(at).length() + stretch * (path + size));
        }
    }
    reach
}

/// A sphere around `points`: the center of their box, and the farthest of them from it.
fn sphere(points: &[DVec3]) -> (DVec3, f64) {
    let (lo, hi) = crate::foliage::math::bounds(points.iter().copied());
    let center = (lo + hi) / 2.0;
    let radius = points
        .iter()
        .map(|&p| p.distance(center))
        .fold(0.0, f64::max);
    (center, radius)
}

impl SceneModel {
    /// The points of its mesh, cage and strands, in its space.
    fn points(&self) -> impl Iterator<Item = DVec3> {
        let mesh = self
            .mesh
            .data()
            .positions
            .iter()
            .map(|&p| Vec3::from(p).as_dvec3());
        let cage = self.subd.iter().flat_map(|c| &c.cage.cage.positions);
        let strands = self.groom.iter().flat_map(|g| g.groom.vertices());
        mesh.chain(cage.map(|p| p.as_dvec3()))
            .chain(strands.map(|v| Vec3::from(v.position).as_dvec3()))
    }
}

/// A physics entry ([`orr_pack::physics`]) of the source, or of one of its models.
#[derive(Default)]
pub(crate) struct ScenePhysics {
    /// The model whose copies it is the physics of; without one it is the source's.
    pub(crate) model: Option<ModelName>,
    /// Its records but for what names other entries: the models bodies carry, the joints that
    /// bodies and shapes follow and the rest sources.
    pub(crate) info: PhysicsInfo,
    /// What tells how each of its materials sounds.
    pub(crate) sounds: Vec<PhysicsSound>,
    /// Per body the models it carries, and its space from theirs.
    pub(crate) carries: Vec<Vec<(ModelName, DMat4)>>,
    /// Per body and per shape the joint it follows.
    pub(crate) body_follows: Vec<Option<SceneFollow>>,
    pub(crate) shape_follows: Vec<Option<SceneFollow>>,
}

/// What tells how a physics material sounds: its own tag, else how the shape looks, else its name.
#[derive(Clone)]
pub(crate) struct PhysicsSound {
    pub(crate) own: Said,
    /// The material that shades the shape, which the source may not draw.
    pub(crate) look: Option<(MaterialBase, Said)>,
}

impl PhysicsSound {
    /// The type, where the materials that the source draws are of the types `drawn`.
    pub(crate) fn settle(&self, drawn: &HashMap<MaterialBase, SoundMaterial>) -> SoundMaterial {
        if let Some(stated) = self.own.stated {
            return stated;
        }
        let named = |said: &Said| said.settle(&Material::default(), None);
        let look = self.look.as_ref();
        look.map(|(base, said)| drawn.get(base).copied().unwrap_or_else(|| named(said)))
            .filter(|&look| look != SoundMaterial::Unknown)
            .unwrap_or_else(|| named(&self.own))
    }
}

impl ScenePhysics {
    /// Nothing in it moves or collides.
    pub(crate) fn is_empty(&self) -> bool {
        self.info.bodies.is_empty() && self.info.shapes.is_empty()
    }
}

/// How a skeleton moves a body or shape ([`orr_pack::physics::Follow`]).
#[derive(Clone, Copy, Debug)]
pub(crate) struct SceneFollow {
    /// Index into [`Scene::skeletons`], and the joint.
    pub(crate) skeleton: usize,
    pub(crate) joint: u16,
    /// The joint's space from that of what follows it.
    pub(crate) offset: DMat4,
    /// The entry's space from that of the skeleton's model.
    pub(crate) placement: DMat4,
    /// The farthest it reaches from the joint, in the joint's space.
    pub(crate) reach: f64,
}

/// The placements of one model that share pages.
pub(crate) struct PlacedModel {
    pub(crate) model: ModelName,
    /// Of the model's space, which pages take its skeleton's origin into: in scene space, or the
    /// bind space of `frame`'s joint where its skeleton's origin places it in model space.
    pub(crate) placed: Vec<Placed>,
    /// Index into [`Scene::skeletons`] and the joint the placements hang from.
    pub(crate) frame: Option<(usize, u16)>,
    /// On pages of its own, whose records are its copies alone: for the palettes of a model with
    /// a skeleton, and for a frame or motion, which are a page's.
    pub(crate) alone: bool,
    /// How the placements move over time, in their order.
    pub(crate) motion: Option<Arc<InstanceMotion>>,
    /// Bodies carry them, whose consumer places them itself, from where they stand here.
    pub(crate) carried: bool,
    /// Index into [`Scene::partitions`].
    pub(crate) partition: usize,
}

/// One placement: position and a linear transform that [`collapses`] passes.
#[derive(Copy, Clone, Debug)]
pub(crate) struct Placed {
    pub(crate) position: DVec3,
    pub(crate) linear: Mat3,
}

pub(crate) struct SceneSkeleton {
    /// The model whose skeleton and clips it is.
    pub(crate) model: ModelName,
    pub(crate) info: SkeletonInfo,
    /// Where its spaces stand in its models'.
    pub(crate) space: RigSpace,
    /// Clips by name, which the planner resamples once it knows what each joint moves.
    pub(crate) clips: Vec<(String, ClipSource)>,
}

pub(crate) struct SceneModel {
    pub(crate) name: ModelName,
    /// A mesh without sections cooks no mesh entry.
    pub(crate) mesh: MeshSource,
    pub(crate) subd: Option<SceneSubd>,
    pub(crate) groom: Option<SceneGroom>,
    /// Index into [`Scene::skeletons`] of a skinned mesh.
    pub(crate) skeleton: Option<usize>,
    pub(crate) settings: MeshSettings,
    /// Index into [`Scene::materials`] per mesh section.
    pub(crate) materials: Vec<usize>,
    /// Index into [`Scene::partitions`] of the partition that holds a model in scene space that
    /// no instancer places: that of the prim or node that roots it. None for a model that
    /// [`Scene::instances`] place, a selected one among them.
    pub(crate) partition: Option<usize>,
}

/// A model's subdivision cage.
pub(crate) struct SceneSubd {
    pub(crate) cage: CageData,
    /// Index into [`Scene::materials`] per cage section.
    pub(crate) materials: Vec<usize>,
    pub(crate) settings: SubdSettings,
}

/// A model's strands.
pub(crate) struct SceneGroom {
    pub(crate) groom: GroomData,
    /// Index into [`Scene::materials`] per section.
    pub(crate) materials: Vec<usize>,
}

#[derive(Clone)]
pub(crate) struct SceneMaterial {
    pub(crate) name: MaterialName,
    /// What sound takes it to be made of.
    pub(crate) sound: Said,
    pub(crate) material: Material,
    pub(crate) textures: MaterialTextures,
    /// What the source states `material` and `textures` in, which the cook converts to OpenPBR
    /// once the textures' facts are known.
    pub(crate) model: ShadingModel,
    /// The index among the scene's materials of its back.
    pub(crate) back: Option<usize>,
}

impl SceneMaterial {
    /// The uv set a surface with this material takes its tangents from; `None` when it reads
    /// none. Without a normal map the shaders read set 0.
    pub(crate) fn tangent_set(&self) -> Option<usize> {
        let m = &self.material;
        let normal = self.textures.normal.as_ref();
        let normal = normal.filter(|_| !m.object_normal(slot::NORMAL));
        let coat = self.textures.coat_normal.as_ref();
        let coat = coat.filter(|_| !m.object_normal(slot::COAT_NORMAL));
        match normal.or(coat) {
            Some((r, _)) => Some(usize::from(r.uv_set)),
            None => mesh::reads_tangent(m).then_some(0),
        }
    }
}

/// Copies whose linear transform collapses: the transform, for the importer to bake into a
/// model of its own, and the copies of that model, placed by translation alone.
pub(crate) type Baked = (DMat4, Vec<Placed>);

pub(crate) fn largest(m: DMat3) -> f64 {
    m.to_cols_array()
        .into_iter()
        .fold(0.0, |a, x| a.max(x.abs()))
}

pub(crate) fn column_lengths(l: DMat3) -> DVec3 {
    DVec3::new(l.x_axis.length(), l.y_axis.length(), l.z_axis.length())
}

/// The root mean square of the scale of `l` over all directions, and whether it scales every
/// direction by that: to `tolerance` of its square.
pub(crate) fn mean_scale(l: DMat3, tolerance: f64) -> (f64, bool) {
    let g = l.transpose() * l;
    let square = (g.x_axis.x + g.y_axis.y + g.z_axis.z) / 3.0;
    let off = g - DMat3::from_diagonal(DVec3::splat(square));
    (square.sqrt(), largest(off) <= tolerance * square)
}

/// Whether finite `l` does not invert in f32, the arithmetic of ray tracing instances and the
/// shaders' `linear_inverse`, which is the one rule for what cannot be an instance. Scale, on
/// either side, costs nothing there, so $\operatorname{diag}(1, 10^{-12}, 1)$ inverts in any
/// orientation it can be stored in. Inverting needs a determinant: at unit size a normal f32, and
/// above the rounding of the six products it sums, which is all that is left of a product of
/// transforms that flattens. It needs an inverse that fits an f32, which small entries that nearly
/// cancel do not leave. Shader arithmetic need not keep subnormal entries.
pub(crate) fn collapses(l: DMat3) -> bool {
    let floor = f64::from(f32::MIN_POSITIVE);
    let [x, y, z] = l
        .to_cols_array_2d()
        .map(|c| c.map(|v| if v.abs() < floor { 0.0 } else { v }));
    let products = [
        x[0] * y[1] * z[2],
        x[1] * y[2] * z[0],
        x[2] * y[0] * z[1],
        -x[2] * y[1] * z[0],
        -x[1] * y[0] * z[2],
        -x[0] * y[2] * z[1],
    ];
    let kept = DMat3::from_cols_array_2d(&[x, y, z]);
    let rounding = products.iter().map(|p| p.abs()).sum::<f64>() * 1e-5;
    products.iter().sum::<f64>().abs() <= rounding.max(floor * largest(kept).powi(3))
        || largest(kept.inverse()) > f64::from(f32::MAX)
}

/// Whether finite `l` does not invert in f64, the arithmetic of the cook's own transforms, which
/// inverts what [`collapses`] keeps from an instance: the determinant is lost only to the rounding
/// of the six products it sums.
pub(crate) fn singular(l: DMat3) -> bool {
    let [x, y, z] = l.to_cols_array_2d();
    let products = [
        x[0] * y[1] * z[2],
        x[1] * y[2] * z[0],
        x[2] * y[0] * z[1],
        -x[2] * y[1] * z[0],
        -x[1] * y[0] * z[2],
        -x[0] * y[2] * z[1],
    ];
    let rounding = products.iter().map(|p| p.abs()).sum::<f64>() * 1e-14;
    products.iter().sum::<f64>().abs() <= rounding || !l.inverse().is_finite()
}

/// The inverse transpose of `l` up to a positive scale, which exists where `l` collapses. Its
/// largest entry is 1, so it fits an f32 whatever the size of `l`.
pub(crate) fn normal_matrix(l: DMat3) -> DMat3 {
    let [x, y, z] = [l.x_axis, l.y_axis, l.z_axis];
    let m = DMat3::from_cols(y.cross(z), z.cross(x), x.cross(y));
    let sign = if l.determinant() < 0.0 { -1.0 } else { 1.0 };
    m * (sign / largest(m).max(f64::MIN_POSITIVE))
}

/// The code of a point of `bounds` along a Morton curve through a grid of its longest side.
pub(crate) fn curve(bounds: &Aabb) -> impl Fn([f32; 3]) -> u64 + Sync + use<> {
    let min = bounds.min.map(f64::from);
    let max = bounds.max.map(f64::from);
    let across = (0..3).map(|a| max[a] - min[a]);
    let across = across.fold(f64::MIN_POSITIVE, f64::max);
    let cells = f64::from((1u32 << POSITION_BITS) - 1);
    move |p| morton([0, 1, 2].map(|a| ((f64::from(p[a]) - min[a]) / across * cells) as u32))
}

/// The copy `m` places; none where its linear transform [`collapses`]. Fails where `m` is not
/// finite.
pub(crate) fn placement(m: &DMat4) -> Result<Option<Placed>, String> {
    if !m.as_mat4().is_finite() {
        return Err("a transform that is not finite".into());
    }
    let linear = DMat3::from_mat4(*m).as_mat3();
    Ok((!collapses(linear.as_dmat3())).then(|| Placed {
        position: m.w_axis.truncate(),
        linear,
    }))
}

/// The copies `transforms` place: those an instance can hold, then the rest by linear
/// transform.
pub(crate) fn placements(transforms: &[DMat4]) -> Result<(Vec<Placed>, Vec<Baked>), String> {
    let mut placed = Vec::new();
    let mut baked: Vec<Baked> = Vec::new();
    let mut baked_of: HashMap<[u32; 9], usize> = HashMap::new();
    for (i, m) in transforms.iter().enumerate() {
        if let Some(p) = placement(m).map_err(|e| format!("copy {i}: {e}"))? {
            placed.push(p);
            continue;
        }
        let exact = DMat3::from_mat4(*m);
        let l = exact.as_mat3();
        // Adding zero turns -0.0 into 0.0: copies scaled to zero differ only in such signs.
        let k = *baked_of
            .entry(l.to_cols_array().map(|x| (x + 0.0).to_bits()))
            .or_insert_with(|| {
                baked.push((DMat4::from_mat3(exact), Vec::new()));
                baked.len() - 1
            });
        baked[k].1.push(Placed {
            position: m.w_axis.truncate(),
            linear: Mat3::IDENTITY,
        });
    }
    Ok((placed, baked))
}
