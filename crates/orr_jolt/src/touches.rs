//! What touched in each step, how hard, and how fast the surfaces slid.

use std::sync::Mutex;
use std::{iter, mem};

use jolt::{BodyId, Contact, MotionQuality, World, sys};
use orr::math::{DVec3, Vec3};
use orr::pack::physics::Material;
use rustc_hash::FxHashMap;

use crate::asset::NO_MATERIAL;
use crate::impulses::{self, Key};
use crate::soft::{self, SoftBodies};
use crate::{Simulation, pose, soft_touches};

/// Two surfaces that pushed each other during a step, from [`Simulation::touches`].
///
/// Bodies that touch in several places have a touch for each: one for each pair of convex shapes or
/// of triangles that are at an angle to each other, and for each pair of materials with different
/// friction or restitution. A soft body is the first side of its touches, and has one for each way
/// that it pushes a body.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Touch {
    /// What touched.
    pub sides: [Side; 2],
    /// The middle of where they touched, in the world.
    pub position: DVec3,
    /// Points from the first side to the second. It has unit length.
    pub normal: Vec3,
    /// How hard they pushed each other apart along `normal` during the step, in kg m/s. Divide it by
    /// the seconds of a step for the mean force in N.
    pub impulse: f32,
    /// How fast the surfaces came closer to each other when the step began, in m/s. This is the
    /// speed of an impact, and about 0 for what already lay still, slid or rolled. Never negative.
    pub approach: f32,
    /// How fast the second surface moved past the first one when the step began, along the surfaces,
    /// in m/s. It is about 0 for a wheel that rolls.
    pub slide: Vec3,
    /// How fast the second side turned relative to the first when the step began, in rad/s around
    /// this axis. What rolls turns around an axis along the surfaces.
    pub turning: Vec3,
}

/// One side of a [`Touch`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Side {
    /// Its [`BodyId::bits`]. [`World::body_id_from_bits`] has the rest of the ID, if the body wasn't
    /// removed since.
    pub body: u32,
    /// The material of the shape that touched, as an index into
    /// [`PhysicsInfo::materials`](orr::pack::physics::PhysicsInfo::materials) for a cooked body, or as
    /// given to [`Shape::with_material`](jolt::Shape::with_material) for another one. None if the
    /// shape has none, and for soft bodies. [`Simulation::material`] looks it up.
    pub material: Option<u32>,
}

/// How a rigid body moved when a step began.
#[derive(Clone, Copy, Default)]
pub(crate) struct Velocity {
    pub center: DVec3,
    pub linear: Vec3,
    pub angular: Vec3,
}

impl Velocity {
    /// That of a live body of `world`, by its [`BodyId::bits`].
    pub(crate) fn of(world: &World, body: u32) -> Self {
        Bodies::of(world).velocity(body)
    }

    pub(crate) fn at(&self, point: DVec3) -> Vec3 {
        self.linear + self.angular.cross((point - self.center).as_vec3())
    }
}

/// How everything that moves did when a step began, by [`BodyId::bits`].
#[derive(Default)]
pub(crate) struct Velocities {
    rigid: FxHashMap<u32, Velocity>,
    /// Of each vertex of the soft bodies, in their own space.
    soft: FxHashMap<u32, Vec<Vec3>>,
}

impl Velocities {
    pub(crate) fn read_rigid(&mut self, world: &World) {
        self.rigid.clear();
        let moving = world.active_bodies().map(BodyId::bits);
        let moving = moving.map(|body| (body, Velocity::of(world, body)));
        self.rigid.extend(moving);
    }

    pub(crate) fn read_soft(&mut self, world: &mut World, soft_bodies: &SoftBodies) {
        self.soft.clear();
        let worn = soft_bodies
            .worn
            .values()
            .map(|garment| garment.body.clone());
        let bodies = soft::awake(world).chain(worn).collect::<Vec<_>>();
        for body in bodies {
            let vertices = soft::vertices(world, &body).iter();
            let velocities = vertices.map(|vertex| Vec3::from(vertex.velocity));
            self.soft.insert(body.bits(), velocities.collect());
        }
    }

    /// That of a body, which is at rest if nothing moved it.
    pub(crate) fn rigid(&self, body: u32) -> Velocity {
        self.rigid.get(&body).copied().unwrap_or_default()
    }

    /// Those of the vertices of a soft body, unless it slept.
    pub(crate) fn soft(&self, body: u32) -> Option<&[Vec3]> {
        self.soft.get(&body).map(Vec::as_slice)
    }

    /// How the surfaces of `contact` met, without what they are made of and how hard they pushed.
    pub(crate) fn touch(&self, contact: &Contact<'_>) -> Touch {
        let bodies = [contact.body1, contact.body2];
        let sides = bodies.map(|body| Side {
            body,
            material: None,
        });
        let points = contact.points().map(|(on, _)| pose::from_jolt(on));
        let velocities = bodies.map(|body| self.rigid(body));
        meet(sides, velocities, contact.normal, points)
    }
}

/// How two surfaces that move at `velocities` meet at `points`.
fn meet(
    sides: [Side; 2],
    [a, b]: [Velocity; 2],
    normal: Vec3,
    points: impl ExactSizeIterator<Item = DVec3>,
) -> Touch {
    let count = points.len() as f64;
    let mut approach = 0.0_f32;
    let mut sum = DVec3::ZERO;
    for point in points {
        approach = approach.max((a.at(point) - b.at(point)).dot(normal));
        sum += point;
    }
    let position = sum / count;
    Touch {
        sides,
        position,
        normal,
        impulse: 0.0,
        approach,
        slide: (b.at(position) - a.at(position)).reject_from_normalized(normal),
        turning: b.angular - a.angular,
    }
}

/// A material number that Jolt has for a shape, unless it stands for none.
pub(crate) fn known(material: Option<u32>) -> Option<u32> {
    material.filter(|&material| material != NO_MATERIAL)
}

/// Reads the bodies of a world, also while it steps.
pub(crate) struct Bodies(*const sys::BodyLockInterface);

// SAFETY: Threads only read bodies with it, and only in contact callbacks, during which no thread
// changes those that touch.
unsafe impl Sync for Bodies {}

impl Bodies {
    pub(crate) fn of(world: &World) -> Self {
        // SAFETY: The system is live.
        unsafe {
            let locks = sys::PhysicsSystem_GetBodyLockInterfaceNoLock(world.as_raw());
            Self(sys::BodyLockInterfaceNoLock_as_const_BodyLockInterface(
                locks,
            ))
        }
    }

    /// How a live body moves now.
    pub(crate) fn velocity(&self, body: u32) -> Velocity {
        let mut center = [0.0; 3];
        let [mut linear, mut angular] = [[0.0; 3]; 2];
        // SAFETY: The body is live, and nothing changes it during this.
        unsafe {
            let body = sys::BodyLockInterface_TryGetBody(self.0, body);
            sys::Body_GetCenterOfMassPosition_into(body, &raw mut center);
            sys::Body_GetLinearVelocity_into(body, &raw mut linear);
            sys::Body_GetAngularVelocity_into(body, &raw mut angular);
        }
        Velocity {
            center: pose::from_jolt(center.into()),
            linear: linear.into(),
            angular: angular.into(),
        }
    }
}

/// A contact that Jolt reported.
struct Found {
    key: Key,
    touch: Touch,
    /// The linear velocity of both bodies at that time.
    before: [Vec3; 2],
}

/// The touches of the steps of one [`Simulation::advance`].
#[derive(Default)]
pub(crate) struct Touches {
    all: Vec<Touch>,
    /// Where those of each step start, and the end of the last one.
    bounds: Vec<usize>,
    /// The contacts of the current step, in the order that threads find them.
    found: Mutex<Vec<Found>>,
    /// What the solver did to each of them.
    impulses: FxHashMap<Key, f32>,
    /// How much the linear velocity of each body changed when Jolt swept it into another rigid body, or
    /// one into it.
    swept: FxHashMap<u32, Vec3>,
    saved: Vec<u8>,
}

impl Touches {
    /// Forgets all of them, before the first step.
    pub(crate) fn clear(&mut self) {
        self.all.clear();
        self.bounds.clear();
        self.bounds.push(0);
        // A step leaves some if the app's listener panics.
        self.found.get_mut().expect("no callback panics").clear();
    }

    /// Takes a contact that Jolt reports while it steps.
    pub(crate) fn find(&self, contact: &Contact<'_>, velocities: &Velocities, bodies: &Bodies) {
        let mut touch = velocities.touch(contact);
        for (side, material) in touch.sides.iter_mut().zip(contact.materials()) {
            side.material = known(material);
        }
        let found = Found {
            key: [
                [contact.body1, contact.sub_shape1],
                [contact.body2, contact.sub_shape2],
            ],
            touch,
            before: [contact.body1, contact.body2].map(|body| bodies.velocity(body).linear),
        };
        self.found.lock().expect("no callback panics").push(found);
    }

    /// Adds the contacts that pushed in the step that `world` just took, which began at `velocities`.
    /// Those of the bodies that soft ones then pushed were `softly` before that.
    pub(crate) fn add_contacts(
        &mut self,
        world: &mut World,
        velocities: &Velocities,
        softly: &FxHashMap<u32, Vec3>,
    ) {
        impulses::save(world, &mut self.saved);
        impulses::read(&self.saved, &mut self.impulses);
        self.swept.clear();
        let mut found = mem::take(self.found.get_mut().expect("no callback panics"));
        // Jolt reports the contacts of a pair one after another, so this stable order is the same
        // with any number of threads.
        found.sort_by_cached_key(|found| found.key);
        for same in found.chunk_by(|a, b| a.key == b.key) {
            let solved = self.impulses.get(&same[0].key).copied();
            let mut touch = same[0].touch;
            // Jolt solves what it sweeps bodies into after the other contacts, and reports it then,
            // maybe once more.
            if let Some(last) = same.last()
                && (solved.is_none() || same.len() > 1)
            {
                touch = sweep(world, velocities, softly, last, &mut self.swept);
            }
            touch.impulse += solved.unwrap_or(0.0);
            if touch.impulse > 0.0 {
                self.all.push(touch);
            }
        }
        found.clear();
        self.found = Mutex::new(found);
    }

    /// Adds what soft bodies touched in the step of `seconds` that `world` just took.
    pub(crate) fn add_soft(
        &mut self,
        world: &mut World,
        found: Vec<soft_touches::Found>,
        seconds: f32,
    ) {
        let touches = soft_touches::touches(world, found, seconds, &self.swept);
        self.all.extend(touches);
    }

    /// Ends a step.
    pub(crate) fn end_step(&mut self) {
        self.bounds.push(self.all.len());
    }
}

/// The touch of a body that Jolt swept into something, or without an impulse if it didn't. Jolt doesn't
/// keep the impulse, but nothing else changes the velocity of the body after the report until soft
/// bodies push it, before which it is in `softly`. Adds what it did to each body to `swept`.
fn sweep(
    world: &mut World,
    velocities: &Velocities,
    softly: &FxHashMap<u32, Vec3>,
    found: &Found,
    swept: &mut FxHashMap<u32, Vec3>,
) -> Touch {
    let Touch {
        sides,
        position,
        normal,
        ..
    } = found.touch;
    let bodies = sides.map(|side| world.body_id_from_bits(side.body));
    let sweeps = bodies.each_ref().map(|body| {
        let body = body.as_ref();
        body.is_some_and(|body| world.motion_quality(body) == MotionQuality::LinearCast)
    });
    let masses = bodies.map(|body| body.and_then(|body| world.mass(&body).ok()));
    let mut started = sides.map(|side| velocities.rigid(side.body));
    let along = [-normal, normal];
    let mut impulse = f32::INFINITY;
    for at in 0..2 {
        let body = sides[at].body;
        let now = Velocity::of(world, body);
        if sweeps[at] {
            // It was stopped there.
            started[at].center = now.center;
        }
        let Some(mass) = masses[at] else {
            continue;
        };
        let after = softly.get(&body).copied().unwrap_or(now.linear);
        let change = mass * (after - found.before[at]).dot(along[at]);
        // If more than one thing hit a body, the other one says how hard this did. But a swept body
        // only hits one, so this wasn't it.
        if change > 0.0 || sweeps[at] {
            impulse = impulse.min(change.max(0.0));
        }
    }
    // Without a swept body, it is a contact that Jolt had no room for.
    if !impulse.is_finite() || sweeps == [false; 2] {
        impulse = 0.0;
    }
    for at in 0..2 {
        if let Some(mass) = masses[at] {
            *swept.entry(sides[at].body).or_default() += along[at] * (impulse / mass);
        }
    }
    Touch {
        impulse,
        ..meet(sides, started, normal, iter::once(position))
    }
}

impl Simulation {
    /// What touched in each step of the last [`Self::advance`], from the first step to the last, for
    /// the sounds, sparks and damage that come from it. Panics unless
    /// [`SimulationDesc::touches`](crate::SimulationDesc::touches) asked for it.
    ///
    /// Each step has every contact that Jolt's solver pushed apart, in the same order for the same
    /// simulation, and after them what soft bodies and clothes lie on. What touches for longer is in
    /// every step. Bodies that came to rest and sleep don't touch anything, and neither do sensors.
    /// Characters ([`World::add_character`]) and the wheels of vehicles aren't bodies, so they don't
    /// either.
    ///
    /// ```no_run
    /// # fn hits(simulation: &orr_jolt::Simulation, mut spark: impl FnMut(orr::math::DVec3, f32)) {
    /// for touch in simulation.touches().flatten() {
    ///     if touch.approach > 1.0 {
    ///         spark(touch.position, touch.impulse);
    ///     }
    /// }
    /// # }
    /// ```
    ///
    /// The impulse is what Jolt applied. That of a soft body comes from how its momentum and that of
    /// what it touches changed. If some of its vertices are held, such as those of a flag or of
    /// clothes, what it does to a body that isn't dynamic is a guess from the vertices that touch.
    pub fn touches(&self) -> impl ExactSizeIterator<Item = &[Touch]> {
        let touches = self.contacts.touches.as_ref();
        let Touches { all, bounds, .. } = touches.expect("`SimulationDesc::touches` asks for them");
        bounds.windows(2).map(|step| &all[step[0]..step[1]])
    }

    /// The cooked material of a side of a [`Touch`]. None if it has none, and for bodies that aren't
    /// cooked.
    pub fn material(&self, side: &Side) -> Option<&Material> {
        let asset = self.contacts.assets.get(&side.body)?;
        asset.info().materials.get(side.material? as usize)
    }
}
