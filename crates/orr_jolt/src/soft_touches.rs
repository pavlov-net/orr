//! What soft bodies touch, which Jolt reports apart from the contacts of rigid bodies.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_void};
use std::sync::Mutex;
use std::{ptr, slice};

use jolt::sys::{self, SoftBodyVertexView};
use jolt::{RayHit, World};
use orr::math::{DVec3, Quat, Vec3};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::touches::{Bodies, Side, Touch, Velocities, Velocity, known};
use crate::{pose, soft};

/// How far the plane that Jolt has a vertex collide with may be from the surface that it stands for, in
/// m, even if the vertex doesn't move along it.
const SURFACE: f32 = 0.01;

/// The cosine of the largest angle between the normals of vertices that push the same way.
const SAME_WAY: f32 = 0.5;

/// Runs `step`, which steps `world` by `seconds`, and returns what its soft bodies touched. Their
/// velocities before that are `velocities`.
pub(crate) fn watch<R>(
    world: &mut World,
    velocities: &Velocities,
    seconds: f32,
    step: impl FnOnce(&mut World) -> R,
) -> (R, Vec<Found>) {
    let system = world.as_raw();
    // SAFETY: The system is live.
    let app = unsafe { sys::PhysicsSystem_GetSoftBodyContactListener(system) };
    let watcher = Watcher {
        velocities,
        seconds,
        gravity: world.gravity(),
        bodies: Bodies::of(world),
        met: Mutex::default(),
        found: Mutex::default(),
        app,
    };
    let callbacks = sys::SoftBodyContactListenerCallbacks {
        OnSoftBodyContactValidate: Some(validate),
        OnSoftBodyContactAdded: Some(added),
    };
    let result = {
        // SAFETY: The watcher outlives the listener, which only shares it, and the listener outlives
        // its place in the system: they are dropped in reverse order, also if a step panics.
        let _listening = unsafe {
            let data = ptr::from_ref(&watcher).cast_mut().cast();
            let listener = sys::SoftBodyContactListener_from_callbacks(data, &raw const callbacks);
            sys::PhysicsSystem_SetSoftBodyContactListener(system, listener.as_ptr());
            Listening {
                system,
                app,
                _listener: listener,
            }
        };
        step(world)
    };
    let mut found = watcher.found.into_inner().expect("no callback panics");
    found.sort_by_key(|found| found.body);
    (result, found)
}

/// The linear velocity of each rigid body before `found` pushed it.
pub(crate) fn before(found: &[Found]) -> FxHashMap<u32, Vec3> {
    let pushes = found.iter().flat_map(|found| &found.pushes);
    pushes
        .map(|push| (push.touch.sides[1].body, push.before))
        .collect()
}

/// What `found` touched in a step of `seconds`. `swept` is how much the linear velocity of rigid bodies
/// changed when Jolt swept them into each other.
pub(crate) fn touches(
    world: &mut World,
    mut found: Vec<Found>,
    seconds: f32,
    swept: &FxHashMap<u32, Vec3>,
) -> Vec<Touch> {
    for push in found.iter_mut().flat_map(|found| &mut found.pushes) {
        if push.met != push.before {
            // Jolt swept it, and the rest of what that did to it is from soft bodies too.
            let swept = swept.get(&push.touch.sides[1].body);
            push.before = push.met + swept.copied().unwrap_or_default();
        }
    }
    balance(world, &mut found);
    let pushes = found.iter().flat_map(|found| &found.pushes);
    let pushes = pushes.filter(|push| push.touch.impulse > 0.0);
    let touches = pushes.map(|push| {
        let mut touch = push.touch;
        // Jolt found the surface where the vertex was before it moved.
        let way = SURFACE + (touch.approach + touch.slide.length()) * seconds;
        let side = &mut touch.sides[1];
        side.material = known(material(world, side.body, push.there, way));
        touch
    });
    touches.collect()
}

/// Corrects the impulses of soft bodies, which are only what each vertex did by itself. They also have
/// to add up to how the momentum of the soft bodies and of what they touch changed.
fn balance(world: &mut World, found: &mut [Found]) {
    let pushes = || found.iter().flat_map(|found| &found.pushes);
    let pushed = pushes().map(|push| (push.touch.sides[1].body, push.before));
    // Clothes step one after another, in this order. The first one sees a body before any pushes it.
    let pushed = pushed.rev().collect::<BTreeMap<_, _>>();
    let mut dynamic = FxHashSet::default();
    for (body, before) in pushed {
        let id = world.body_id_from_bits(body);
        let mass = id.and_then(|id| world.mass(&id).ok());
        // It is infinite if the body can only turn.
        let Some(mass) = mass.filter(|mass| mass.is_finite()) else {
            continue;
        };
        dynamic.insert(body);
        let given = mass * (Velocity::of(world, body).linear - before);
        let all = found.iter_mut().flat_map(|found| &mut found.pushes);
        let on_it = all.filter(|push| push.touch.sides[1].body == body);
        fit(&mut on_it.collect::<Vec<_>>(), given);
    }
    for found in found {
        if found.held {
            continue;
        }
        let (taken, mut rest) = found
            .pushes
            .iter_mut()
            .partition::<Vec<_>, _>(|push| dynamic.contains(&push.touch.sides[1].body));
        let taken = taken.iter().map(|push| push.impulse()).sum::<Vec3>();
        fit(&mut rest, found.given - taken);
    }
}

/// Changes the impulses of `pushes` as little as it takes for them to add up to `total`, as far as
/// they can. Bodies only push.
fn fit(pushes: &mut [&mut Push], total: Vec3) {
    // One is enough unless they push in several ways at an angle.
    for _ in 0..8 {
        for at in 0..pushes.len() {
            let sum = pushes.iter().map(|push| push.impulse()).sum::<Vec3>();
            let Touch {
                impulse, normal, ..
            } = &mut pushes[at].touch;
            *impulse = (*impulse + (total - sum).dot(*normal)).max(0.0);
        }
    }
}

/// Gives the system back the listener of the app when it is dropped.
struct Listening {
    system: *mut sys::PhysicsSystem,
    app: *mut sys::SoftBodyContactListener,
    _listener: sys::Owned<sys::SoftBodyContactListener>,
}

impl Drop for Listening {
    fn drop(&mut self) {
        // SAFETY: The system is that of a world that `watch` borrows, and the app's listener was its
        // own before.
        unsafe { sys::PhysicsSystem_SetSoftBodyContactListener(self.system, self.app) };
    }
}

struct Watcher<'a> {
    velocities: &'a Velocities,
    seconds: f32,
    gravity: Vec3,
    bodies: Bodies,
    /// The linear velocity of each body when Jolt first had it meet a soft body, before it solves what
    /// it sweeps bodies into.
    met: Mutex<FxHashMap<u32, Vec3>>,
    found: Mutex<Vec<Found>>,
    /// What the app has listen, or null.
    app: *mut sys::SoftBodyContactListener,
}

/// What a soft body touched.
pub(crate) struct Found {
    body: u32,
    /// The impulse on everything else that explains how its vertices moved.
    given: Vec3,
    /// Something else also moves its vertices.
    held: bool,
    pushes: Vec<Push>,
}

/// Vertices of a soft body that push a body about the same way.
struct Push {
    touch: Touch,
    /// Where one of them is, and which way it pushes.
    there: (DVec3, Vec3),
    /// The linear velocity of the other body before soft bodies push it.
    before: Vec3,
    /// That velocity before Jolt solved what it swept the body into.
    met: Vec3,
}

impl Push {
    fn impulse(&self) -> Vec3 {
        self.touch.impulse * self.touch.normal
    }
}

/// Sums over the vertices of a [`Push`], by their mass.
struct Sums {
    body: u32,
    there: (DVec3, Vec3),
    mass: f32,
    normal: Vec3,
    /// Relative to the center of the soft body.
    at: Vec3,
    past: Vec3,
    approach: f32,
    impulse: f32,
}

impl Watcher<'_> {
    /// Adds what `body` touches.
    ///
    /// # Safety
    /// Pass what Jolt passes to a listener.
    unsafe fn add(&self, body: *const sys::Body, manifold: *const sys::SoftBodyManifold) {
        let mut center = [0.0; 3];
        let mut rotation = [0.0; 4];
        let mut force = [0.0; 3];
        // SAFETY: Jolt keeps both alive during the callback, and no other thread changes the body.
        // joltphysics-sys checks the layout of the view.
        let (bits, falls, slows, mut held, all) = unsafe {
            sys::Body_GetCenterOfMassPosition_into(body, &raw mut center);
            sys::Body_GetRotation_into(body, &raw mut rotation);
            let motion = sys::Body_GetMotionPropertiesUnchecked_const(body);
            let vertices = sys::SoftBodyManifold_GetVertices(manifold);
            let all = slice::from_raw_parts(
                sys::Array_SoftBodyVertex_data_const(vertices).cast::<SoftBodyVertexView>(),
                sys::Array_SoftBodyVertex_len(vertices),
            );
            sys::MotionProperties_GetAccumulatedForce_into(motion, &raw mut force);
            let falls = sys::MotionProperties_GetGravityFactor(motion);
            let slows = sys::MotionProperties_GetLinearDamping(motion);
            let mesh = sys::SoftBodyMotionProperties_GetSettings(sys::Body_soft_motion_const(body));
            let skinned = sys::SoftBodySharedSettings_mSkinnedConstraints_const(mesh);
            let skinned = sys::Array_SoftBodySharedSettings_Skinned_len(skinned) > 0;
            (sys::Body_GetID(body), falls, slows, skinned, all)
        };
        let center = pose::from_jolt(center.into());
        let rotation = Quat::from_array(rotation);
        // What changes each vertex without anything that touches it, as Jolt adds it.
        let fall = self.gravity * falls * self.seconds;
        let blown = rotation * Vec3::from(force) * self.seconds / all.len() as f32;
        let kept = (1.0 - slows * self.seconds).max(0.0);
        // One that something woke during the step was at rest.
        let before = self.velocities.soft(bits);
        let mut given = Vec3::ZERO;
        let mut groups = Vec::<Sums>::new();
        for (index, vertex) in all.iter().enumerate() {
            if vertex.inverse_mass == 0.0 {
                held = true;
                continue;
            }
            let mass = vertex.inverse_mass.recip();
            let start = rotation * before.map_or(Vec3::ZERO, |before| before[index]);
            let end = rotation * Vec3::from(vertex.velocity);
            let gives = mass * (start * kept + fall - end) + blown;
            given += gives;
            let native = ptr::from_ref(vertex).cast::<sys::SoftBodyVertex>();
            let mut local = [0.0; 3];
            let mut normal = [0.0; 3];
            // SAFETY: The vertex is one of the manifold's. Only those with a contact have a normal.
            let other = unsafe {
                if !sys::SoftBodyManifold_HasContact(manifold, native) {
                    continue;
                }
                sys::SoftBodyManifold_GetLocalContactPoint_into(manifold, native, &raw mut local);
                sys::SoftBodyManifold_GetContactNormal_into(manifold, native, &raw mut normal);
                sys::SoftBodyManifold_GetContactBodyID(manifold, native)
            };
            let arm = rotation * Vec3::from(local);
            let point = center + arm.as_dvec3();
            let normal = rotation * Vec3::from(normal);
            let at = groups
                .iter()
                .position(|group| group.body == other && group.there.1.dot(normal) > SAME_WAY);
            let at = at.unwrap_or_else(|| {
                groups.push(Sums {
                    body: other,
                    there: (point, normal),
                    mass: 0.0,
                    normal: Vec3::ZERO,
                    at: Vec3::ZERO,
                    past: Vec3::ZERO,
                    approach: 0.0,
                    impulse: 0.0,
                });
                groups.len() - 1
            });
            let group = &mut groups[at];
            let past = self.started(other).at(point) - start;
            group.mass += mass;
            group.normal += mass * normal;
            group.at += mass * arm;
            group.past += mass * past;
            group.approach = group.approach.max(-past.dot(normal));
            group.impulse += gives.dot(normal).max(0.0);
        }
        let met = self.met.lock().expect("no callback panics");
        let pushes = groups.into_iter().map(|group| {
            let before = self.bodies.velocity(group.body).linear;
            let normal = group.normal.normalize();
            let side = |body| Side {
                body,
                material: None,
            };
            Push {
                touch: Touch {
                    sides: [side(bits), side(group.body)],
                    position: center + (group.at / group.mass).as_dvec3(),
                    normal,
                    impulse: group.impulse,
                    approach: group.approach,
                    slide: (group.past / group.mass).reject_from_normalized(normal),
                    turning: self.velocities.rigid(group.body).angular,
                },
                there: group.there,
                before,
                met: met.get(&group.body).copied().unwrap_or(before),
            }
        });
        let found = Found {
            body: bits,
            given,
            held,
            pushes: pushes.collect(),
        };
        self.found.lock().expect("no callback panics").push(found);
    }

    /// How a rigid body moved when the step began. It is already where the step leads it.
    fn started(&self, body: u32) -> Velocity {
        Velocity {
            center: self.bodies.velocity(body).center,
            ..self.velocities.rigid(body)
        }
    }
}

unsafe extern "C" fn added(
    data: *mut c_void,
    body: *const sys::Body,
    manifold: *const sys::SoftBodyManifold,
) {
    // SAFETY: `watch` passes a watcher that outlives the listener. Jolt passes the rest.
    unsafe {
        let watcher = &*data.cast::<Watcher<'_>>();
        watcher.add(body, manifold);
        if !watcher.app.is_null() {
            sys::SoftBodyContactListener_OnSoftBodyContactAdded(watcher.app, body, manifold);
        }
    }
}

unsafe extern "C" fn validate(
    data: *mut c_void,
    body: *const sys::Body,
    other: *const sys::Body,
    settings: *mut sys::SoftBodyContactSettings,
) -> sys::SoftBodyValidateResult {
    // SAFETY: As for `added`.
    unsafe {
        let watcher = &*data.cast::<Watcher<'_>>();
        let other_body = sys::Body_GetID(other);
        let mut met = watcher.met.lock().expect("no callback panics");
        met.entry(other_body)
            .or_insert_with(|| watcher.bodies.velocity(other_body).linear);
        drop(met);
        if watcher.app.is_null() {
            return sys::SoftBodyValidateResult::AcceptContact;
        }
        sys::SoftBodyContactListener_OnSoftBodyContactValidate(watcher.app, body, other, settings)
    }
}

/// The material of `body` where a soft body pushed it at `point` along `normal`. The surface is at
/// most `way` from there.
fn material(world: &World, body: u32, (point, normal): (DVec3, Vec3), way: f32) -> Option<u32> {
    let from = pose::to_jolt(point - (normal * way).as_dvec3());
    let query = world.query().collide_with_back_faces(true);
    let hits = query.cast_ray_all(from, normal * 2.0 * way);
    // The surface may not be the first along the way.
    let off = |hit: &RayHit| (hit.fraction - 0.5).abs();
    let on_it = hits.filter(|hit| hit.body.bits() == body);
    let hit = on_it.min_by(|a, b| off(a).total_cmp(&off(b)))?;
    // SAFETY: The body is live, and the query found this sub-shape. Names end with a zero.
    // joltphysics-rs gives its materials this name and keeps their number in place of a pointer,
    // and Jolt's own have another.
    unsafe {
        let shape = sys::Body_GetShape(soft::native_body(world, body));
        let material = sys::Shape_GetMaterial(shape, hit.sub_shape);
        let name = CStr::from_ptr(sys::PhysicsMaterial_GetDebugName(material));
        let number = || sys::PhysicsMaterial_callback_data(material).addr() as u32;
        (name == c"material").then(number)
    }
}
