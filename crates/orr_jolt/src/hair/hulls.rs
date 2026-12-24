//! What hair collides with, when Jolt needs it.

use std::mem::MaybeUninit;

use jolt::sys::{self, EActivation};
use jolt::{Activation, BodyId, BodySettings, Motion, ObjectLayer, Shape, World, WorldSettings};
use orr::math::{DAffine3, DMat3, Vec3};
use orr::pack::Aabb;

use crate::{Result, pose};

/// The only layer of [`Hulls::world`].
pub(super) const LAYER: ObjectLayer = 0;

/// Copies of the rigid bodies near some hair, in a world of their own. Jolt takes the bodies of a
/// world to be where they are at the start of a step of hair, and those of a simulation are already
/// at its end.
pub(crate) struct Hulls {
    world: World,
    /// What a copy is made of until it has the shape of its body.
    blank: Shape,
    /// The bodies of the simulation and their copies.
    copies: Vec<(BodyId, BodyId)>,
}

impl Hulls {
    /// Has room for all bodies of `world`.
    pub(super) fn new(world: &World) -> Result<Self> {
        // SAFETY: The world is live.
        let max_bodies = unsafe { sys::PhysicsSystem_GetMaxBodies(world.as_raw()) };
        let settings = WorldSettings {
            max_bodies,
            max_body_pairs: 1,
            max_contact_constraints: 1,
            broad_phase_layers: vec![0],
            collision_pairs: vec![(LAYER, LAYER)],
            ..WorldSettings::default()
        };
        Ok(Self {
            world: World::with_settings(settings)?,
            blank: Shape::sphere(1.0)?,
            copies: Vec::new(),
        })
    }

    /// Copies the rigid bodies of `world` that `layer` collides with and that are near `bounds`,
    /// which are in the space at `at`.
    pub(super) fn gather(
        &mut self,
        world: &World,
        bounds: &Aabb,
        at: &DAffine3,
        layer: ObjectLayer,
    ) -> Result<()> {
        for (_, copy) in self.copies.drain(..) {
            self.world.remove(&copy);
        }
        self.world.set_gravity(world.gravity())?;
        for body in near(world, bounds, at, layer) {
            if world.is_soft_body(&body) || world.is_sensor(&body) {
                continue;
            }
            let (position, rotation) = world.pose(&body);
            let motion = match world.motion(&body) {
                Motion::Static => Motion::Static,
                _ => Motion::Kinematic,
            };
            let settings = BodySettings {
                rotation,
                layer: LAYER,
                activation: Activation::DontActivate,
                linear_velocity: world.linear_velocity(&body),
                angular_velocity: world.angular_velocity(&body),
                max_linear_velocity: f32::MAX,
                max_angular_velocity: f32::MAX,
                ..BodySettings::new(position, motion)
            };
            let copy = self.world.add_body(&self.blank, settings)?;
            // SAFETY: Both bodies are live, and the copy keeps the shape alive. One that can't move
            // is on a static body, whose copy is static too.
            unsafe {
                let from = sys::PhysicsSystem_GetBodyInterface_const(world.as_raw());
                let shape = sys::BodyInterface_GetShape(from, body.bits());
                sys::BodyInterface_SetShape(
                    sys::PhysicsSystem_GetBodyInterface(self.world.as_raw()),
                    copy.bits(),
                    sys::RefConst_Shape_GetPtr(shape.as_ptr()),
                    false,
                    EActivation::DontActivate,
                );
            }
            self.copies.push((body, copy));
        }
        // Jolt would leave the nodes of the removed ones in its tree otherwise.
        self.world.optimize_broad_phase();
        Ok(())
    }

    /// The copies, where the bodies were `seconds` ago. Hair still finds those that came from
    /// further away than its bounds reach, because the broad phase only widens the bounds of a body
    /// that is moved.
    pub(super) fn ago(&mut self, world: &World, seconds: f32) -> Result<&World> {
        for (body, copy) in &self.copies {
            let pose = pose::ahead(world, body, -seconds);
            let position = pose::to_jolt(pose.position);
            let activation = Activation::DontActivate;
            self.world
                .set_pose(copy, position, pose.rotation, activation)?;
        }
        Ok(&self.world)
    }
}

/// The bodies of `world` that `layer` collides with and whose own bounds touch `bounds`, which are in
/// the space at `at`.
fn near(world: &World, bounds: &Aabb, at: &DAffine3, layer: ObjectLayer) -> Vec<BodyId> {
    let [min, max] = [bounds.min, bounds.max].map(|corner| Vec3::from(corner).as_dvec3());
    let center = at.transform_point3((min + max) * 0.5);
    let turned = at.matrix3.to_cols_array().map(f64::abs);
    let reach = DMat3::from_cols_array(&turned) * ((max - min) * 0.5);
    let [min, max] = [center - reach, center + reach].map(|corner| corner.to_array());
    let mut bounds = MaybeUninit::uninit();
    // SAFETY: The world is live, and nothing steps it meanwhile. Jolt fills in the bounds and the
    // hits, each of which is the ID of a body, a number.
    let hits = unsafe {
        let system = world.as_raw();
        let rounded = sys::AABox_new_DVec3_DVec3(&raw const min, &raw const max);
        sys::AABox_read(rounded.as_ptr(), bounds.as_mut_ptr());
        let trees = sys::PhysicsSystem_GetDefaultBroadPhaseLayerFilter(system, layer);
        let layers = sys::PhysicsSystem_GetDefaultLayerFilter(system, layer);
        let hits = sys::AllHitCollideShapeBodyCollector_new();
        sys::BroadPhaseQuery_CollideAABox(
            sys::PhysicsSystem_GetBroadPhaseQuery(system),
            bounds.as_ptr(),
            sys::AllHitCollideShapeBodyCollector_as_CollideShapeBodyCollector(hits.as_ptr()).cast(),
            sys::DefaultBroadPhaseLayerFilter_as_BroadPhaseLayerFilter(trees.as_ptr()),
            sys::DefaultObjectLayerFilter_as_ObjectLayerFilter(layers.as_ptr()),
        );
        let count = sys::AllHitCollideShapeBodyCollector_len(hits.as_ptr());
        let hit = |at| *sys::AllHitCollideShapeBodyCollector_index(hits.as_ptr(), at).cast::<u32>();
        (0..count).map(hit).collect::<Vec<_>>()
    };
    let bodies = hits
        .iter()
        .filter_map(|&bits| world.body_id_from_bits(bits));
    bodies.collect()
}

#[cfg(test)]
mod tests {
    use orr::math::{DVec3, Quat};

    use super::*;

    const STEP: f32 = 1.0 / 60.0;

    #[test]
    fn copies_are_where_the_bodies_near_hair_were() {
        let mut world = World::with_settings(WorldSettings {
            broad_phase_layers: vec![0; 3],
            collision_pairs: vec![(0, 1), (1, 1)],
            ..WorldSettings::default()
        })
        .unwrap();
        let corners = [Vec3::ZERO, Vec3::X, Vec3::Y, Vec3::Z].map(|corner| corner.to_array());
        let hull = Shape::convex_hull(&corners).unwrap();
        let moving = BodySettings {
            linear_velocity: Vec3::new(3.0, 1.0, -2.0),
            angular_velocity: Vec3::new(5.0, -7.0, 3.0),
            rotation: Quat::from_rotation_z(1.0),
            layer: 1,
            ..BodySettings::new([0.5, 2.0, 0.0], Motion::Dynamic)
        };
        let still = BodySettings {
            layer: 0,
            ..BodySettings::new([0.0; 3], Motion::Static)
        };
        let add = |settings: BodySettings| world.add_body(&hull, settings).unwrap();
        let near = [add(moving), add(still)];
        add(BodySettings { layer: 2, ..moving });
        add(BodySettings {
            sensor: true,
            ..moving
        });
        add(BodySettings::new([9.0, 2.0, 0.0], Motion::Dynamic));

        let before = near.each_ref().map(|body| pose::of(&world, body));
        world.step(STEP).unwrap();
        let mut hulls = Hulls::new(&world).unwrap();
        // Two meters around a point that is off the origin of its space.
        let bounds = Aabb {
            min: [-1.0, 0.0, -2.0],
            max: [3.0, 4.0, 2.0],
        };
        let turn = Quat::from_rotation_y(2.0);
        let center = turn * Vec3::new(1.0, 2.0, 0.0);
        let at = DVec3::new(0.0, 1.0, 0.0) - center.as_dvec3();
        let at = DAffine3::from_rotation_translation(turn.as_dquat(), at);
        // The second time it has no more copies than the first.
        for _ in 0..2 {
            hulls.gather(&world, &bounds, &at, 1).unwrap();
        }
        assert_eq!(hulls.world.body_count(), 2);
        let was = hulls.ago(&world, STEP).unwrap();
        assert_eq!(was.gravity(), world.gravity());
        for (body, before) in near.iter().zip(before) {
            let mut copies = hulls.copies.iter().filter(|(of, _)| of == body);
            let (_, copy) = copies.next().unwrap();
            let pose = pose::of(&hulls.world, copy);
            let off = pose.position.distance(before.position);
            assert!(off < 1e-6, "{pose:?}, not {before:?}");
            assert!(pose.rotation.dot(before.rotation).abs() > 1.0 - 1e-6);
            let velocities = [(&hulls.world, copy), (&world, body)]
                .map(|(world, body)| [world.linear_velocity(body), world.angular_velocity(body)]);
            assert_eq!(velocities[0], velocities[1]);
        }
    }
}
