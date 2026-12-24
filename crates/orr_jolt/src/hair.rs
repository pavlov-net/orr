//! Hair that Jolt's compute shaders simulate, in a scene.

mod asset;
mod device;
mod hulls;

use std::collections::VecDeque;
use std::sync::Arc;
use std::{array, mem};

use jolt::{BodyId, Dispatch, GpuHair, HairShaders, StepError, World};
use orr::Renderer;
use orr::gpu::{Allocation, Hazards, MemoryKind, SpecData, Stages};
use orr::math::{Affine3, DAffine3, DVec3, Mat4, Vec3, stretch_rotation};
use orr::pack::AssetId;
use orr::pack::physics::Pose;
use orr::pack::skeleton::SkeletonInfo;
use orr::scene::{
    GroomDesc, GroomPose, InstanceFlags, ModelId, PipelineId, ProducerId, SceneCompute,
    SceneWriter, TransformGroupId,
};

pub use asset::{HairAsset, HairDesc};
use device::{Allocator, Buffer, Compiler, Shader};
pub(crate) use hulls::Hulls;

use crate::shaders::hair::{self, Root};
use crate::skinned::Worn;
use crate::tracks::Tracks;
use crate::{Assembly, Follower, Result, Simulation, Step, pose};

/// How far off [`HairDesc::scale`] can be from the size that hair is shown at, as a share of it.
const SCALE_ERROR: f64 = 1e-3;

/// About how much time Jolt simulates at once, in s. During that it takes the wearer to be at the
/// end of its way, and each vertex to have the same closest hull. Fast moves stretch the strands and
/// make them flicker if it is longer.
const PART_SECONDS: f32 = 1.0 / 120.0;

/// The pipelines that [`Simulation::record_hair`] runs, for every simulation of a renderer.
#[derive(Clone, Debug)]
pub struct HairKernels {
    shaders: HairShaders<Shader>,
    blend: PipelineId,
}

impl HairKernels {
    /// Compiles them for the renderer whose scenes show the hair.
    pub fn new(renderer: &mut Renderer) -> orr::Result<Self> {
        Ok(Self {
            shaders: HairShaders::new(&mut Compiler(renderer))?,
            blend: renderer.compute_pipeline(&hair::MODULE, "main", SpecData::default())?,
        })
    }
}

/// What hair grows on.
#[derive(Clone)]
pub enum Wearer<'a> {
    /// A body that the groom's model follows. A model with a skeleton stands in its bind pose.
    Body(Follower),
    /// A character with bodies that stand for joints of its skeleton. The hair moves with the bodies
    /// of the joints that it grows on, or of the closest joints above them.
    Character {
        /// Its bodies.
        assembly: &'a Assembly,
        /// The skeleton of the groom's model.
        skeleton: AssetId,
        /// The joints of `skeleton`.
        skeleton_info: &'a SkeletonInfo,
    },
}

/// How [`Simulation::show_hair`] draws it.
#[derive(Clone)]
pub struct ShowHairDesc<'a> {
    /// Producers that the scene doesn't have yet, one for each section of the groom
    /// ([`Renderer::groom_sections`]).
    pub producers: &'a [ProducerId],
    /// The mounted model that has the groom.
    pub model: ModelId,
    /// The groom as Jolt simulates it. All copies of the model can share it.
    pub hair: &'a Arc<HairAsset>,
    /// What it grows on.
    pub wearer: Wearer<'a>,
    /// What the transform is stored relative to. It loses precision far from it. See
    /// [`Simulation::move_anchor`].
    pub anchor: DVec3,
    /// Whether it is rasterized and whether rays hit it.
    pub flags: InstanceFlags,
    /// As [`GroomDesc::user_tag`].
    pub user_tag: u32,
}

/// Hair in a scene, until [`Simulation::hide_hair`].
#[must_use = "hiding it is the only way to take it out of the scene"]
#[derive(Debug)]
pub struct ShownHair {
    /// What draws it.
    pub producers: Vec<ProducerId>,
    /// Its transform, which follows the wearer.
    pub group: TransformGroupId,
}

/// What moves some hair by a step. The last dispatch only writes the vertices that are drawn, all of
/// them.
type Moves = Vec<Dispatch<Shader, Buffer>>;

/// Adds `next`, which draws the hair later, so `moves` don't have to write its vertices.
fn append(moves: &mut Moves, next: Moves) {
    if !next.is_empty() {
        moves.pop();
        moves.extend(next);
    }
}

/// Hair that is simulated and drawn. Its own space follows a body.
pub(crate) struct Hair {
    asset: Arc<HairAsset>,
    group: TransformGroupId,
    native: GpuHair<Shader, Buffer>,
    blend: PipelineId,
    body: BodyId,
    /// Where the space of the hair is in that of the body.
    space: Pose,
    /// What moves the roots, and the joint that `body` stands for. A wearer that is a single body
    /// has no joints.
    worn: Worn,
    on: usize,
    /// The skeleton in the space of `body`, for joints that no bodies stand for.
    pose: Vec<DAffine3>,
    /// The space of each joint that hair grows on from that of the hair, both in the bind pose.
    binds: Vec<Affine3>,
    /// From the space of the hair in the bind pose to that now, for each of those joints.
    joints: Vec<[f32; 16]>,
    /// What moved `native` in steps that weren't recorded yet.
    waiting: VecDeque<Result<Moves>>,
    /// How much time was too short for Jolt so far. It adds that to the next step.
    short: f32,
    /// The vertices that `native` had before its last step.
    before: Allocation<[f32; 3]>,
    /// The vertices in the scene, now and last frame.
    shown: Allocation<[f32; 3]>,
    previous: Allocation<[f32; 3]>,
    /// The steps of the simulation that led to `before` and to what `native` has. `before` has
    /// nothing yet if they are the same.
    led: [u64; 2],
    /// [`Tracks::jumps`] of the body when `native` last started at rest. None if it has to start
    /// over.
    jumps: Option<u32>,
}

impl Hair {
    /// Poses the joints as in `pose`, which is in the space of the skeleton.
    fn pose(&mut self, pose: &[Affine3]) {
        // Nothing shows it once its body is gone.
        if let Some(Some((_, at))) = self.worn.rides.get(self.on) {
            let to_body = *at * pose[self.on].as_daffine3().inverse();
            // One that is scaled to nothing, to hide what is on it, doesn't tell.
            if to_body.is_finite() {
                let joints = pose.iter().map(|joint| to_body * joint.as_daffine3());
                self.pose = joints.collect();
            }
        }
    }

    /// `body` is about to leave the world.
    pub(crate) fn remove(&mut self, body: &BodyId) {
        self.worn.remove(body);
    }

    /// Goes along with step `steps` of the simulation, which `world` just took and which was `seconds`
    /// long. What moves it waits to be recorded, for the last `most` steps.
    pub(crate) fn follow(
        &mut self,
        world: &World,
        hulls: &mut Hulls,
        tracks: &Tracks,
        steps: u64,
        seconds: f32,
        most: u32,
    ) {
        // The others are gone or start over once they are drawn.
        if self.jumps.is_some() && self.jumps == tracks.jumps(&self.body) {
            if self.waiting.len() == most as usize {
                self.waiting.pop_front();
            }
            let moves = self.step(world, hulls, steps, seconds, false);
            self.waiting.push_back(moves);
        }
    }

    /// What moves `native` by the last step of `world`, as [`Self::follow`]. It starts over at rest
    /// if it is `still`.
    fn step(
        &mut self,
        world: &World,
        hulls: &mut Hulls,
        steps: u64,
        seconds: f32,
        still: bool,
    ) -> Result<Moves> {
        let asset = &*self.asset;
        let on = pose::of(world, &self.body);
        let at = pose::to_affine(pose::place(on, self.space));
        hulls.gather(world, &asset.bounds, &at, asset.layer)?;
        let to_hair = at.inverse();
        let on = pose::to_affine(on);
        let expected = self.pose.iter().map(|joint| on * *joint);
        let led = self.worn.joints(world, &expected.collect::<Vec<_>>());
        let mut before = self.joints.clone();
        let joints = asset.joints.iter().zip(&self.binds);
        for (joint, (&of, bind)) in self.joints.iter_mut().zip(joints) {
            let now = to_hair * led[of as usize] * bind.as_daffine3();
            *joint = Mat4::from(now.as_affine3()).to_cols_array();
        }
        if still {
            self.native.reset();
            before.clone_from(&self.joints);
        }
        let parts = (seconds / PART_SECONDS).round().max(1.0);
        let part = seconds / parts;
        let gpu = &mut Allocator(&asset.gpu);
        let mut moves = Vec::new();
        for done in 1..=parts as u32 {
            let t = done as f32 / parts;
            let left = seconds * (1.0 - t);
            let at = pose::place(pose::ahead(world, &self.body, -left), self.space);
            let position = pose::to_jolt(at.position);
            self.native.set_transform(position, at.rotation)?;
            let ways = before.iter().zip(&self.joints);
            let joints = ways.map(|(a, b)| array::from_fn(|i| a[i] + (b[i] - a[i]) * t));
            self.native.set_joints(&joints.collect::<Vec<_>>())?;
            self.short += part;
            let hulls = hulls.ago(world, left + self.short)?;
            let stepped = self.native.step(gpu, hulls, part);
            let stepped = stepped.map_err(|error| match error {
                StepError::Hair(error) => crate::Error::from(error),
                StepError::Device(error) => error.into(),
            })?;
            if !stepped.is_empty() {
                self.short = 0.0;
            }
            append(&mut moves, stepped);
        }
        if !moves.is_empty() {
            self.led = [if still { steps } else { self.led[1] }, steps];
        }
        Ok(moves)
    }

    /// Records what shows it `t` of the way through step `steps`. It has no motion if it is `still`.
    fn show(
        &self,
        c: &mut SceneCompute<'_, '_>,
        steps: u64,
        t: f32,
        still: bool,
    ) -> orr::Result<()> {
        let [before, after] = self.led;
        let last = self.native.positions().gpu().cast();
        let (before, t) = match after - before {
            0 => (last, 1.0),
            took => {
                // Less than a step before the last one, if that was too short for Jolt.
                let since = (steps - before) as f32 - 1.0 + t;
                (self.before.gpu(), (since / took as f32).min(1.0))
            }
        };
        let root = c.put_root(&Root {
            before,
            after: last,
            shown: self.shown.gpu(),
            previous: self.previous.gpu(),
            to_model: self.asset.scale.recip(),
            t,
            vertex_count: self.asset.vertices,
            moved: u32::from(!still),
        })?;
        let groups = [self.asset.vertices.div_ceil(64), 1, 1];
        c.cmd.dispatch(c.pipeline(self.blend), root, groups);
        Ok(())
    }
}

impl Simulation {
    /// Draws the hair of a wearer in the scene `w` writes. [`Self::write`] and
    /// [`Self::record_hair`] keep it up to date.
    ///
    /// It collides with the convex hulls of rigid bodies, such as that of a head.
    ///
    /// The scene draws memory of the simulation, so call [`Self::hide_hair`] before you drop that.
    ///
    /// Panics unless there is a producer for each section of the groom, if the hair is shown at
    /// another size than [`HairDesc::scale`], or if no body stands for the joint of a character that
    /// most of it grows on, nor for one above that.
    pub fn show_hair(
        &mut self,
        w: &mut SceneWriter<'_>,
        kernels: &HairKernels,
        desc: &ShowHairDesc<'_>,
    ) -> Result<ShownHair> {
        let asset = desc.hair;
        assert_eq!(
            desc.producers.len(),
            asset.sections,
            "a producer for each section of the groom"
        );
        let mut worn = Worn::default();
        let mut on = 0;
        let mut binds = Vec::new();
        let mut rest = Vec::new();
        let follower = match &desc.wearer {
            Wearer::Body(follower) => follower.clone(),
            Wearer::Character {
                assembly,
                skeleton,
                skeleton_info,
            } => {
                worn = Worn::new(&self.world, assembly, *skeleton, skeleton_info);
                let most = *asset
                    .joints
                    .first()
                    .expect("a groom that follows a skeleton");
                let above = worn.above(most as usize);
                on = above.unwrap_or_else(|| {
                    panic!(
                        "no body stands for joint {most}, where hair grows, nor for one above it"
                    )
                });
                let (body, at) = worn.rides[on].as_ref().expect("a joint with a body");
                let follower = Follower {
                    body: body.clone(),
                    local: at.as_affine3() * skeleton_info.inverse_binds[on],
                };
                let to_model = Affine3::from_scale(Vec3::splat(asset.scale.recip()));
                let inverse_binds = asset
                    .joints
                    .iter()
                    .map(|&joint| skeleton_info.inverse_binds[joint as usize] * to_model);
                binds = inverse_binds.collect();
                rest = vec![Affine3::IDENTITY; skeleton_info.joint_count()];
                skeleton_info.model_pose(&skeleton_info.rest, &mut rest);
                follower
            }
        };
        let (scale, rotation, above) = stretch_rotation(follower.local.matrix3.as_dmat3());
        let size = f64::from(asset.scale);
        let off = (scale - size).abs().max(above.abs()).max_element();
        assert!(
            off <= size * SCALE_ERROR,
            "the hair is simulated at a scale of {size}, not {scale}"
        );

        if self.hulls.is_none() {
            self.hulls = Some(Hulls::new(&self.world)?);
        }
        let gpu = &asset.gpu;
        let vertices = || gpu.gpu_malloc(MemoryKind::DeviceLocal, asset.vertices.into(), "hair");
        let mut hair = Hair {
            native: GpuHair::new(&mut Allocator(gpu), &kernels.shaders, &asset.groom)?,
            asset: Arc::clone(asset),
            blend: kernels.blend,
            body: follower.body.clone(),
            space: Pose {
                position: follower.local.translation.as_dvec3(),
                rotation: rotation.as_quat(),
            },
            worn,
            on,
            pose: Vec::new(),
            binds,
            joints: vec![Mat4::IDENTITY.to_cols_array(); asset.joints.len()],
            waiting: VecDeque::new(),
            short: 0.0,
            before: vertices()?,
            shown: vertices()?,
            previous: vertices()?,
            group: self.follow(w, desc.anchor, &[follower])?,
            led: [self.steps; 2],
            jumps: None,
        };
        hair.pose(&rest);
        let mut shown = ShownHair {
            producers: Vec::new(),
            group: hair.group,
        };
        let pose = GroomPose::Points {
            now: hair.shown.gpu(),
            previous: hair.previous.gpu(),
        };
        self.hairs.push(hair);
        for (&producer, section) in desc.producers.iter().zip(0..) {
            let groom = GroomDesc {
                model: desc.model,
                section,
                transform: (shown.group, 0),
                pose,
                flags: desc.flags,
                user_tag: desc.user_tag,
                ..GroomDesc::default()
            };
            if let Err(error) = w.set_groom(producer, Some(&groom)) {
                self.hide_hair(w, shown)?;
                return Err(error.into());
            }
            shown.producers.push(producer);
        }
        Ok(shown)
    }

    /// Takes hair that [`Self::show_hair`] drew out of the scene.
    pub fn hide_hair(&mut self, w: &mut SceneWriter<'_>, shown: ShownHair) -> orr::Result<()> {
        for producer in shown.producers {
            w.set_groom(producer, None)?;
        }
        self.hairs.retain(|hair| hair.group != shown.group);
        self.unfollow(w, shown.group);
        Ok(())
    }

    /// As [`Step::pose_hair`], but between steps.
    pub fn pose_hair(&mut self, shown: &ShownHair, pose: &[Affine3]) {
        self.between_steps().pose_hair(shown, pose);
    }

    /// Records the simulation of all hair, blended between the last two steps like everything else.
    /// Call it in every [`orr::Frame::update_scenes`], for the scene that shows the hair, after
    /// [`Self::write`].
    ///
    /// The hair moves by the steps since the last call, but only by the last of them if there were
    /// more than one [`Self::advance`] takes.
    pub fn record_hair(&mut self, c: &mut SceneCompute<'_, '_>) -> Result<()> {
        c.cmd.begin_pass("hair", false);
        let recorded = self.record_hairs(c);
        c.cmd.end_pass();
        if recorded.is_err() {
            // What moved it may not have been recorded.
            self.hairs.iter_mut().for_each(|hair| hair.jumps = None);
        }
        recorded
    }

    fn record_hairs(&mut self, c: &mut SceneCompute<'_, '_>) -> Result<()> {
        let t = self.shown();
        let (steps, seconds) = (self.steps, self.desc.step_seconds);
        let Some(hulls) = &mut self.hulls else {
            return Ok(());
        };
        let mut earlier = Vec::new();
        let mut last = Vec::new();
        let mut moved = Vec::new();
        let mut shown = Vec::new();
        for hair in &mut self.hairs {
            // It is hidden once its body is gone.
            let Some(jumps) = self.tracks.jumps(&hair.body) else {
                continue;
            };
            let still = hair.jumps != Some(jumps);
            if still {
                hair.waiting.clear();
                let moves = hair.step(&self.world, hulls, steps, seconds, true)?;
                // Jolt starts over once there are some.
                hair.jumps = (!moves.is_empty()).then_some(jumps);
                hair.waiting.push_back(Ok(moves));
            }
            let mut waiting = mem::take(&mut hair.waiting)
                .into_iter()
                .collect::<Result<Vec<_>>>()?;
            waiting.retain(|moves| !moves.is_empty());
            let hair = &*hair;
            if let Some(moves) = waiting.pop() {
                let mut before = Moves::new();
                for next in waiting {
                    append(&mut before, next);
                }
                earlier.push(before);
                last.push(moves);
                moved.push(hair);
            }
            shown.push((hair, still));
        }
        let none = Hazards::empty();
        c.cmd.barrier(Stages::COMPUTE, Stages::COMPUTE, none);
        if !last.is_empty() {
            device::record(c, &earlier)?;
            c.cmd.barrier(Stages::COMPUTE, Stages::TRANSFER, none);
            for hair in moved {
                let (before, now) = (&hair.before, hair.native.positions());
                c.cmd.copy(before.gpu().cast(), now.gpu(), before.size());
            }
            c.cmd.barrier(Stages::TRANSFER, Stages::COMPUTE, none);
            device::record(c, &last)?;
        }
        for (hair, still) in shown {
            hair.show(c, steps, t, still)?;
        }
        Ok(())
    }
}

impl Step<'_> {
    /// Moves the joints of a [`Wearer::Character`] that no bodies stand for, for hair such as a
    /// beard on an animated jaw. They have the pose of the skeleton at rest before the first call.
    ///
    /// `pose` has the transform of each joint in skeleton space at the end of the step, as
    /// [`SkeletonInfo::model_pose`] writes it. Call this from the function that
    /// [`Simulation::advance`] takes, before each step in which some of them move.
    pub fn pose_hair(&mut self, shown: &ShownHair, pose: &[Affine3]) {
        let mut hairs = self.hairs.iter_mut();
        if let Some(hair) = hairs.find(|hair| hair.group == shown.group) {
            hair.pose(pose);
        }
    }
}
