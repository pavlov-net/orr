//! Soft bodies that follow the joints of a skeleton, such as clothes.

use std::iter;
use std::mem::MaybeUninit;

use jolt::sys::{self, SoftBodySharedSettings_SkinnedData as SkinnedData};
use jolt::{BodyId, SoftBodyConstraints, SoftBodyMesh, SoftBodyVertex, World};
use orr::math::{Affine3, DAffine3, Mat4, Vec3};
use orr::pack::AssetId;
use orr::pack::skeleton::SkeletonInfo;

use crate::soft::{self, SoftBodies};
use crate::tracks::Tracks;
use crate::{Assembly, Simulation, Step, pose};

/// How a vertex of a soft body follows the joints of a skeleton, for [`skinned_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SkinnedVertex {
    /// Up to four joints, and how much it follows each. The weights add up to 1, and those after the
    /// first 0 don't count.
    pub joints: [(u32, f32); 4],
    /// How far from where the joints have it the vertex can get, in m. It can go anywhere with
    /// [`f32::INFINITY`], and nothing but the joints moves it with 0.
    pub max_distance: f32,
    /// How far it can get behind the surface where the joints have it, in m. Something loose then
    /// stays out of the body beneath it. The front is where the triangles around the vertex wind
    /// counterclockwise.
    pub backstop: Option<f32>,
}

/// As [`SoftBodyMesh::new`], for something that follows a skeleton. [`Step::skin`] moves its bodies.
///
/// `vertices` are where they are in the bind pose of the skeleton, and `inverse_binds` has the
/// inverse of that pose for each joint ([`SkeletonInfo::inverse_binds`]). `skin` says how each vertex
/// follows the skeleton. The distances between vertices don't change with the scale of the joints.
///
/// Panics unless there is a `skin` for each vertex, or if one has a joint that doesn't exist or a
/// negative distance.
///
/// [`SkeletonInfo::inverse_binds`]: orr::pack::skeleton::SkeletonInfo::inverse_binds
pub fn skinned_mesh(
    vertices: &[SoftBodyVertex],
    triangles: &[[u32; 3]],
    constraints: SoftBodyConstraints<'_>,
    inverse_binds: &[Affine3],
    skin: &[SkinnedVertex],
) -> Result<SoftBodyMesh, jolt::Error> {
    assert_eq!(skin.len(), vertices.len(), "one skin for each vertex");
    let mut vertices = vertices.to_vec();
    // SAFETY: It only fills in Jolt's constants.
    let defaults = unsafe { SkinnedData::defaults() };
    let skinned = (0..).zip(&mut vertices).zip(skin);
    let skinned = skinned.map(|((index, vertex), skinned)| {
        let joints = skinned
            .joints
            .iter()
            .take_while(|(_, weight)| *weight != 0.0);
        let mut joints = joints.map(|&(joint, _)| joint as usize);
        assert!(
            joints.all(|joint| joint < inverse_binds.len()) && skinned.max_distance >= 0.0,
            "{skinned:?} is of {} joints",
            inverse_binds.len()
        );
        if skinned.max_distance == 0.0 {
            // So that its neighbors don't pull it away.
            vertex.inverse_mass = 0.0;
        }
        let weight = |(joint, weight)| sys::SoftBodySharedSettings_SkinWeightData {
            mInvBindIndex: joint,
            mWeight: weight,
        };
        SkinnedData {
            mVertex: index,
            mWeights: skinned.joints.map(weight),
            mMaxDistance: skinned.max_distance.min(f32::MAX),
            mBackStopDistance: skinned.backstop.unwrap_or(f32::MAX),
            ..defaults
        }
    });
    let skinned = skinned.collect::<Vec<_>>();
    let mesh = SoftBodyMesh::new(&vertices, triangles, constraints)?;
    let settings = mesh.as_raw().cast_mut();
    // SAFETY: Nothing else has the new mesh yet, so its settings can still change. Jolt copies the
    // arrays, whose joints were checked above.
    unsafe {
        let binds = sys::SoftBodySharedSettings_mInvBindMatrices(settings);
        for (joint, bind) in inverse_binds.iter().enumerate() {
            let bind = Mat4::from(*bind).to_cols_array();
            sys::Array_SoftBodySharedSettings_InvBind_emplace_u32_Mat44(
                binds,
                joint as u32,
                &raw const bind,
            );
        }
        sys::Array_SoftBodySharedSettings_Skinned_write(
            sys::SoftBodySharedSettings_mSkinnedConstraints(settings),
            skinned.as_ptr(),
            skinned.len(),
        );
        sys::SoftBodySharedSettings_CalculateSkinnedConstraintNormals(settings);
        sys::SoftBodySharedSettings_Optimize(settings);
    }
    Ok(mesh)
}

impl Step<'_> {
    /// Has `soft_body`, which is made of a [`skinned_mesh`], follow a skeleton during this step. Call
    /// it before each step, from the function that [`Simulation::advance`] takes. The first time
    /// it does what [`Self::place_skinned`] does, and again if the world was restored to before that.
    ///
    /// `joints` has the transform of each joint in skeleton space at the end of the step, as
    /// [`SkeletonInfo::model_pose`] writes it. If bodies stand for the joints,
    /// [`Assembly::next_skeleton_pose`] has them. `placement` is where skeleton space is in the
    /// world, which is where the model stands times a translation by [`SkeletonInfo::origin`].
    ///
    /// The step may lead a body elsewhere than expected, such as when it hits something. Clothes go
    /// along if [`Simulation::wear`] said whose they are.
    ///
    /// The soft body can sleep as long as the joints stay where they are.
    ///
    /// Panics if the mesh has another number of joints.
    ///
    /// [`SkeletonInfo::model_pose`]: orr::pack::skeleton::SkeletonInfo::model_pose
    /// [`SkeletonInfo::origin`]: orr::pack::skeleton::SkeletonInfo::origin
    pub fn skin(
        &mut self,
        soft_body: &BodyId,
        placement: DAffine3,
        joints: &[Affine3],
    ) -> Result<(), jolt::Error> {
        let last = self.soft_bodies.skins.get(soft_body);
        let worn = self.soft_bodies.worn.contains_key(&soft_body.bits());
        let placed = match worn {
            true => last.is_some(),
            false => is_skinned(self.world, soft_body),
        };
        if !placed {
            return self.place_skinned(soft_body, placement, joints);
        }
        let now = in_world(placement, joints);
        if worn {
            // `SoftBodies::step_worn` moves it once the step has led its wearer somewhere.
            self.expect(soft_body, now);
            return Ok(());
        }
        if last != Some(&now) {
            self.world.activate(soft_body);
        }
        if self.world.is_active(soft_body) {
            skin_vertices(self.world, soft_body, &now, false);
            self.expect(soft_body, now);
        }
        Ok(())
    }

    /// As [`Self::skin`], but every vertex gets to exactly where the joints have it at once, and
    /// shows no motion. Call it instead where a character appears, along with [`Assembly::place`].
    pub fn place_skinned(
        &mut self,
        soft_body: &BodyId,
        placement: DAffine3,
        joints: &[Affine3],
    ) -> Result<(), jolt::Error> {
        let (_, turned) = self.world.pose(soft_body);
        self.teleport(soft_body, placement.translation, turned)?;
        let joints = in_world(placement, joints);
        skin_vertices(self.world, soft_body, &joints, true);
        self.soft_bodies.jump(self.world, soft_body);
        soft::wake(&mut self.soft_bodies.worn, self.world, soft_body);
        self.expect(soft_body, joints);
        Ok(())
    }

    /// Remembers that `joints`, which are in the world, are where `soft_body` follows them to in this
    /// step.
    fn expect(&mut self, soft_body: &BodyId, joints: Vec<DAffine3>) {
        let garment = self.soft_bodies.worn.get_mut(&soft_body.bits());
        let rides = garment
            .into_iter()
            .flat_map(|garment| &mut garment.on.rides);
        for (ride, joint) in rides.zip(&joints) {
            if let Some((body, at)) = ride {
                let body = pose::ahead(self.world, body, self.seconds);
                *at = pose::to_affine(body).inverse() * *joint;
            }
        }
        let skins = &mut self.soft_bodies.skins;
        skins.insert(soft_body.clone(), joints);
    }
}

/// How a soft body or hair follows its wearer.
#[derive(Default)]
pub(crate) struct Worn {
    /// The parent of each joint, or past every joint.
    parents: Vec<u16>,
    /// The body that stands for each joint, if there is one, and where that has the joint in its own
    /// space.
    pub(crate) rides: Vec<Option<(BodyId, DAffine3)>>,
}

impl Worn {
    /// On the bodies of `wearer` that stand for joints of `skeleton`, which follow them.
    pub(crate) fn new(
        world: &World,
        wearer: &Assembly,
        skeleton: AssetId,
        skeleton_info: &SkeletonInfo,
    ) -> Self {
        let parents = skeleton_info.parents.clone();
        let mut rides = vec![None; parents.len()];
        for (joint, piece, body) in wearer.bodies_on(skeleton) {
            if world.contains(body) {
                let follow = wearer.asset().follow(piece).expect("a follower");
                let at = follow.offset.inverse().as_daffine3();
                rides[joint as usize] = Some((body.clone(), at));
            }
        }
        Self { parents, rides }
    }

    /// `joint` or the closest joint above it that a body stands for.
    pub(crate) fn above(&self, joint: usize) -> Option<usize> {
        let parent = |&joint: &usize| Some(usize::from(*self.parents.get(joint)?));
        let mut above = iter::successors(Some(joint), parent);
        above.find(|&joint| self.rides.get(joint).is_some_and(Option::is_some))
    }

    /// `body` is about to leave the world.
    pub(crate) fn remove(&mut self, body: &BodyId) {
        for ride in &mut self.rides {
            ride.take_if(|(on, _)| on == body);
        }
    }

    /// Where a step led the joints that were `expected` elsewhere. Those without a body go along with
    /// their parents.
    pub(crate) fn joints(&self, world: &World, expected: &[DAffine3]) -> Vec<DAffine3> {
        // What took each joint there from where it was expected.
        let mut moves = Vec::<DAffine3>::with_capacity(expected.len());
        let rides = self.rides.iter().zip(&self.parents);
        let joints = rides.zip(expected).map(|((ride, &parent), &expected)| {
            let along = moves.get(usize::from(parent)).copied();
            let along = along.unwrap_or(DAffine3::IDENTITY);
            let Some((body, at)) = ride else {
                moves.push(along);
                return along * expected;
            };
            let joint = pose::to_affine(pose::of(world, body)) * *at;
            let by = joint * expected.inverse();
            // One that is scaled to nothing, to hide what is on it, doesn't tell.
            moves.push(if by.is_finite() { by } else { along });
            joint
        });
        joints.collect()
    }
}

/// A soft body that is worn. Jolt has it but doesn't step it: that would happen along with its wearer,
/// before anything can say where the step leads that.
pub(crate) struct Garment {
    pub(crate) body: BodyId,
    pub(crate) on: Worn,
    /// Where the last step had the joints, in the world.
    joints: Vec<DAffine3>,
    /// The seconds since it last moved.
    pub(crate) still: f32,
}

impl SoftBodies {
    /// Steps the clothes, after `world` stepped what they are worn by.
    pub(crate) fn step_worn(&mut self, world: &mut World, seconds: f32, tracks: &mut Tracks) {
        // SAFETY: The world has settings for as long as it lives.
        let (slow, sleep_after) = unsafe {
            let settings = sys::PhysicsSystem_GetPhysicsSettings(world.as_raw());
            let slow = sys::PhysicsSettings_mPointVelocitySleepThreshold(settings);
            (slow, sys::PhysicsSettings_mTimeBeforeSleep(settings))
        };
        for garment in self.worn.values_mut() {
            let soft_body = &garment.body;
            let Some(expected) = self.skins.get(soft_body) else {
                continue;
            };
            let joints = garment.on.joints(world, expected);
            if joints != garment.joints {
                garment.joints = joints;
                garment.still = 0.0;
            } else if garment.still >= sleep_after {
                if !near_awake(world, soft_body) {
                    continue;
                }
                garment.still = 0.0;
            }
            skin_vertices(world, soft_body, &garment.joints, false);
            // SAFETY: `soft::native` returns a live soft body, and the world is borrowed exclusively
            // and isn't in a step.
            let may_sleep = unsafe {
                let (body, motion) = soft::native(world, soft_body);
                sys::SoftBodyMotionProperties_CustomUpdate(motion, seconds, body, world.as_raw());
                sys::Body_GetAllowSleeping(body)
            };
            // As Jolt decides it for the others.
            let mut vertices = soft::vertices(world, soft_body).iter();
            let rests = vertices.all(|v| Vec3::from(v.velocity).length_squared() <= slow);
            let still = may_sleep && rests;
            garment.still = if still { garment.still + seconds } else { 0.0 };
            tracks.moved(world, soft_body);
        }
    }
}

/// Whether something that moves may touch `soft_body`.
fn near_awake(world: &mut World, soft_body: &BodyId) -> bool {
    // SAFETY: The bodies are live, and nothing moves them while the world is borrowed.
    unsafe {
        let (soft_body, _) = soft::native(world, soft_body);
        let mut around = MaybeUninit::uninit();
        sys::AABox_read(
            sys::Body_GetWorldSpaceBounds(soft_body),
            around.as_mut_ptr(),
        );
        let locks = sys::PhysicsSystem_GetBodyLockInterfaceNoLock(world.as_raw());
        let locks = sys::BodyLockInterfaceNoLock_as_const_BodyLockInterface(locks);
        world.active_bodies().any(|body| {
            let body = sys::BodyLockInterface_TryGetBody(locks, body.bits());
            sys::AABox_Overlaps_AABox_const(sys::Body_GetWorldSpaceBounds(body), around.as_ptr())
        })
    }
}

impl Simulation {
    /// As [`Step::place_skinned`], but between steps.
    pub fn place_skinned(
        &mut self,
        soft_body: &BodyId,
        placement: DAffine3,
        joints: &[Affine3],
    ) -> Result<(), jolt::Error> {
        let mut step = self.between_steps();
        step.place_skinned(soft_body, placement, joints)
    }

    /// Makes `soft_body`, which follows the joints of `skeleton`, something that `wearer` wears. It
    /// then moves with the bodies that stand for the joints, also when they hit something. It passes
    /// through the bodies of `wearer`, whose shapes are rarely as slim as what its clothes have to
    /// fit, and [`SkinnedVertex::backstop`] keeps it out of them instead.
    ///
    /// Each step moves it after everything else, once it is known where its wearer is. That is why
    /// queries, [`World::is_active`] and [`World::save_state`] leave it out. It sleeps and wakes by
    /// itself, so don't activate it. [`Self::resync`] brings it to where a restored world has its
    /// wearer.
    ///
    /// `skeleton_info` has the joints of `skeleton`.
    pub fn wear(
        &mut self,
        soft_body: &BodyId,
        wearer: &Assembly,
        skeleton: AssetId,
        skeleton_info: &SkeletonInfo,
    ) {
        self.pass_through(soft_body, wearer.bodies());
        let garment = Garment {
            body: soft_body.clone(),
            on: Worn::new(&self.world, wearer, skeleton, skeleton_info),
            joints: Vec::new(),
            still: 0.0,
        };
        self.soft_bodies.worn.insert(soft_body.bits(), garment);
        // SAFETY: The body is live, and the world is borrowed exclusively. Jolt does nothing if the
        // body is out already.
        unsafe {
            let bodies = sys::PhysicsSystem_GetBodyInterface(self.world.as_raw());
            sys::BodyInterface_RemoveBody(bodies, soft_body.bits());
        }
    }
}

/// `joints`, which are in the space at `placement`, in the world.
fn in_world(placement: DAffine3, joints: &[Affine3]) -> Vec<DAffine3> {
    let joints = joints.iter().map(|joint| placement * joint.as_daffine3());
    joints.collect()
}

/// Tells Jolt where `joints`, which are in the world, have the vertices of `soft_body`.
pub(crate) fn skin_vertices(
    world: &mut World,
    soft_body: &BodyId,
    joints: &[DAffine3],
    at_once: bool,
) {
    let to_center = pose::to_affine(pose::of(world, soft_body)).inverse();
    let joints = joints.iter().map(|joint| {
        let joint = to_center * *joint;
        Mat4::from(joint.as_affine3())
    });
    let joints = joints.collect::<Vec<_>>();
    const { assert!(size_of::<Mat4>() == 64 && align_of::<Mat4>() == 16) };
    let mut center = MaybeUninit::uninit();
    // SAFETY: `soft::native` returns a live soft body, and the world is borrowed exclusively. The
    // matrices have the layout of a `JPH::Mat44`, there is one for each joint of the mesh, and Jolt
    // only reads them during the call.
    unsafe {
        let (body, motion) = soft::native(world, soft_body);
        let settings = sys::SoftBodyMotionProperties_GetSettings(motion);
        let binds = sys::SoftBodySharedSettings_mInvBindMatrices_const(settings);
        let count = sys::Array_SoftBodySharedSettings_InvBind_len(binds);
        assert_eq!(joints.len(), count, "the joints of the skinned mesh");
        sys::Body_GetCenterOfMassTransform_into(body, center.as_mut_ptr());
        let scratch = sys::TempAllocatorMalloc_new();
        sys::SoftBodyMotionProperties_SkinVertices(
            motion,
            center.as_ptr(),
            joints.as_ptr().cast(),
            joints.len() as u32,
            at_once,
            sys::TempAllocatorMalloc_as_TempAllocator(scratch.as_ptr()),
        );
    }
}

/// Whether Jolt has been told where the joints of `soft_body` are.
fn is_skinned(world: &mut World, soft_body: &BodyId) -> bool {
    // SAFETY: `soft::native` returns a live soft body, and the world is borrowed exclusively. A soft
    // body has at least a vertex, and a `JPH::Vec3` starts with its three floats, which aren't
    // numbers at first.
    let at = unsafe {
        let (_, motion) = soft::native(world, soft_body);
        let at = sys::SoftBodyMotionProperties_GetSkinnedVertexPositions(motion);
        let at = sys::StridedPtr_const_Vec3_index(at.as_ptr(), 0);
        Vec3::from(*at.cast::<[f32; 3]>())
    };
    at.is_finite()
}
