//! The far planes of a scene's cameras. A view has none, so what a source's camera would clip
//! past its own is seen: such a camera warns, unless bounds of everything the source places
//! show that none of it, wherever the source's own clips and motion take it, lies past the plane.

use std::collections::{HashMap, HashSet};

use orr_math::{DAffine3, DMat3, DMat4, DQuat, DVec3, Vec3};
use orr_pack::instance::MotionRow;
use orr_pack::names::ModelName;

use crate::foliage::math::bounds;
use crate::import::{PlacedModel, Scene, SceneModel, moving_reach};
use crate::instances::InstanceMotion;
use crate::mesh::{self, MeshSource};
use crate::par::prelude::*;
use crate::skin::{Reach, rig_reach, spectral_norm};

/// The far plane of a camera in scene space.
#[derive(Clone, Debug)]
pub(crate) struct FarPlane {
    eye: DVec3,
    /// The camera's unit axis.
    forward: DVec3,
    /// How far along the axis the plane stands, m.
    distance: f64,
    /// The warning where the scene can reach past it.
    warning: String,
}

/// A box, widened by a ball, around what a model draws, in the space its placements take.
#[derive(Clone, Copy, Debug)]
struct Extent {
    center: DVec3,
    half: DVec3,
    ball: f64,
}

impl FarPlane {
    /// Of a camera that `to_scene` takes to scene space and `rotation` turns there.
    pub(crate) fn new(to_scene: DMat4, rotation: DQuat, distance: f64, warning: String) -> Self {
        Self {
            eye: to_scene.w_axis.truncate(),
            forward: rotation * DVec3::NEG_Z,
            distance,
            warning,
        }
    }
}

impl Extent {
    /// Of a model that draws nothing: past no plane.
    const NOTHING: Self = Self {
        center: DVec3::ZERO,
        half: DVec3::ZERO,
        ball: f64::NEG_INFINITY,
    };

    /// How far past `plane` it reaches, once `placed`: at most 0 where all of it is short of it.
    fn past(&self, placed: DAffine3, plane: &FarPlane) -> f64 {
        let axis = placed.matrix3.transpose() * plane.forward;
        plane.forward.dot(placed.translation - plane.eye)
            + axis.dot(self.center)
            + axis.abs().dot(self.half)
            + axis.length() * self.ball
            - plane.distance
    }

    /// Around every copy of it that `motion` moves, over the times that is given at, in the space
    /// the motion stands in.
    fn moving(&self, motion: &InstanceMotion) -> Self {
        let Some(&anchor) = motion.anchors.first() else {
            return Self::NOTHING;
        };
        let radius = self.center.length() + self.half.length() + self.ball;
        let radius = motion.right.w_axis.truncate().length()
            + spectral_norm(DMat3::from_mat4(motion.right)) * radius;
        let times = motion.times.iter().copied().chain([motion.start]);
        let clock = times.fold((f64::MAX, f64::MIN), |(lo, hi), t| (lo.min(t), hi.max(t)));
        let center = motion.left.transform_point3(anchor.into());
        Self {
            center,
            half: DVec3::ZERO,
            ball: moving_reach(DMat4::from_translation(-center), motion, clock, radius),
        }
    }
}

/// Whether copies of `motion` move on without end before its first interval ends or once its last
/// starts, as those of an instancer with velocities do.
fn drifts(motion: &InstanceMotion) -> bool {
    let n = motion.anchors.len();
    let (first, last) = (motion.rows.iter().take(n), motion.rows.iter().rev().take(n));
    let rates = |r: &MotionRow| [r.velocity, r.acceleration, r.growth];
    let mut ends = first.chain(last).filter(|r| r.rotation != [0.0; 4]);
    ends.any(|r| rates(r) != [[0.0; 3]; 3])
}

impl Scene {
    /// The warnings of the cameras whose far planes the scene can reach past; `reaches` is
    /// [`Scene::reaches`].
    pub(crate) fn far_warnings(&self, reaches: &[Vec<Reach>]) -> Vec<String> {
        // The planes nothing is known to reach past.
        let mut clear: Vec<usize> = (0..self.far_planes.len()).collect();
        if clear.is_empty() {
            return Vec::new();
        }
        if self.clear_reached(reaches, &mut clear).is_none() {
            clear.clear();
        }
        let planes = self.far_planes.iter().enumerate();
        let reached = planes.filter(|(k, _)| !clear.contains(k));
        reached.map(|(_, p)| p.warning.clone()).collect()
    }

    /// Takes each far plane that something the scene places reaches past out of `clear`; `None`
    /// where something has no known bounds.
    fn clear_reached(&self, reaches: &[Vec<Reach>], clear: &mut Vec<usize>) -> Option<()> {
        let rigged = self.models.iter().filter(|m| m.skeleton.is_some());
        let rigged: HashSet<&ModelName> = rigged.map(|m| &m.name).collect();
        // A rig's reach holds the copies that hang from it as they stand, not as their own rig
        // moves.
        let unknown = |c: &PlacedModel| {
            c.motion.as_deref().is_some_and(drifts)
                || c.frame.is_some() && rigged.contains(&c.model)
        };
        if self.instances.iter().any(unknown) {
            return None;
        }
        // A plane of NaN is past nothing and stays out.
        let mut place = |extent: &Extent, at: DAffine3| {
            clear.retain(|&k| extent.past(at, &self.far_planes[k]) <= 0.0);
        };
        let rigs = self.skeletons.iter().zip(reaches);
        let rigs: Vec<Extent> = rigs
            .map(|(s, reach)| Extent {
                center: s.info.origin,
                half: DVec3::ZERO,
                ball: rig_reach(&s.info, s.clips.iter().map(|c| &c.1), reach),
            })
            .collect();
        let models: HashMap<&ModelName, Option<Extent>> = self
            .models
            .par_iter()
            .map(|m| (&m.name, self.extent(m, &rigs)))
            .collect();
        let mut placed = vec![false; rigs.len()];
        for m in &self.models {
            if let Some(s) = m.skeleton {
                placed[s] = true;
            }
            if m.partition.is_some() {
                place(&models[&m.name]?, DAffine3::IDENTITY);
            }
        }
        // A rig that moves copies alone has no model to place it.
        for (rig, _) in rigs.iter().zip(&placed).filter(|(_, placed)| !**placed) {
            place(rig, DAffine3::IDENTITY);
        }
        for copies in self.instances.iter().filter(|c| c.frame.is_none()) {
            let extent = models[&copies.model]?;
            match &copies.motion {
                None => copies.placed.iter().for_each(|p| {
                    let linear = p.linear.as_dmat3();
                    place(&extent, DAffine3::from_mat3_translation(linear, p.position));
                }),
                Some(motion) => place(&extent.moving(motion), DAffine3::IDENTITY),
            }
        }
        Some(())
    }

    /// The extent of model `m`, of a rig among those of `rigs`; `None` for a mesh read when its
    /// cook starts whose source states no bounds. A subdivision surface stays in the convex hull
    /// of its cage.
    fn extent(&self, m: &SceneModel, rigs: &[Extent]) -> Option<Extent> {
        let strands = m.groom.iter().flat_map(|g| g.groom.vertices());
        let strand = strands.map(|v| f64::from(v.radius)).fold(0.0, f64::max);
        if let Some(s) = m.skeleton {
            return Some(Extent {
                ball: rigs[s].ball + strand,
                ..rigs[s]
            });
        }
        let mesh = match &m.mesh {
            MeshSource::Lazy(l) => l.bounds?,
            MeshSource::Data(d) => mesh::position_bounds(&d.positions),
        };
        let corner = |c: [f32; 3]| Vec3::from(c).as_dvec3();
        let (lo, hi) = bounds(m.points_beside_mesh());
        let (lo, hi) = (lo.min(corner(mesh.min)), hi.max(corner(mesh.max)));
        if lo.x > hi.x {
            return Some(Extent::NOTHING);
        }
        Some(Extent {
            center: (lo + hi) / 2.0,
            half: (hi - lo) / 2.0,
            ball: self.lift(m) + strand,
        })
    }
}
