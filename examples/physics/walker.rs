//! The character that walks through the physics example, `examples/usd/walker.usda`: its animation,
//! its bodies, its clothes and its hair.

use std::sync::Arc;

use orr::Renderer;
use orr::gpu::Device;
use orr::math::{DAffine3, DVec3, Mat3, Quat, Vec3};
use orr::pack::names::ModelName;
use orr::pack::{Archive, AssetId};
use orr::scene::{InstanceFlags, ModelId, MountId, ProducerId, SceneCompute, SceneId, SceneWriter};
use orr_animation::{
    ClipSource, PieceDesc, Playback, PoolDesc, PoseArrays, PoseKernels, Rig, Sample, SkinnedPool,
    SlotId,
};
use orr_jolt::jolt::{BodyId, GroomSettings, HairGradient, HairMaterial, Shape, ShapeHit, World};
use orr_jolt::{
    Assembly, HairAsset, HairDesc, HairKernels, PhysicsAsset, ShowHairDesc, ShownHair, Simulation,
    SpawnDesc, Step, Wearer,
};

use super::clothes::{self, Clothes};

/// The name of the stage in the pack.
pub(super) const STAGE: &str = "walker";
/// The producers that draw its hair, one for each section of its groom.
const HAIR: [ProducerId; 2] = [ProducerId(clothes::FREE), ProducerId(clothes::FREE + 1)];
/// The first producer after those.
pub(super) const FREE: u32 = clothes::FREE + HAIR.len() as u32;
/// The skeletal root of the stage, and its clip.
const ROOT: &str = "Walker";
const WALK: &str = "Walk";
/// The middle of the circle that the walker walks, and its radius in m.
const CIRCLE: DVec3 = DVec3::new(-0.9, 0.0, 3.4);
const CIRCLE_RADIUS: f32 = 1.2;
/// m/s, at which the feet of its clip move back while they are on the ground.
const STROLL_SPEED: f32 = 0.925;
/// m/s from which on what hits the walker knocks it over.
const KNOCK_SPEED: f32 = 3.0;
/// m around the middle of such a thing that it touches: what a ball does, and some more because the
/// walker moves too.
const KNOCK_RADIUS: f32 = super::BALL_RADIUS + 0.05;
/// s until its limbs no longer pull toward the pose of the clip.
const LIMP_SECONDS: f32 = 0.7;
/// 1/s, for how much its joints slow down limbs that turn. With less, an arm can roll to and fro
/// without an end.
const LIMP_DAMPING: f32 = 1.0;

/// What the renderer has of the walker.
pub(super) struct WalkerRig {
    rig: Rig,
    playback: Playback,
    skeleton: AssetId,
    piece: PieceDesc<'static>,
}

/// Reads its hair, which is a section of its groom. The other one has the brows and lashes.
pub(super) fn load_hair(gpu: &Device, archive: &Archive) -> Result<HairAsset, orr_jolt::Error> {
    // It grows the way that it hangs, so it needs less than its weight. Where it parts, it would fall
    // to all sides if nothing kept its style.
    let hair = HairMaterial {
        gravity_factor: HairGradient {
            root: 0.0,
            tip: 0.15,
            start: 0.2,
            end: 0.8,
        },
        rest_pose: HairGradient {
            root: 0.05,
            tip: 0.0005,
            start: 0.0,
            end: 0.5,
        },
        ..HairMaterial::default()
    };
    let still = HairMaterial {
        collision: false,
        rest_pose: 1.0.into(),
        rest_pose_follows_scalp: 1.0.into(),
        ..HairMaterial::default()
    };
    let desc = HairDesc {
        settings: GroomSettings {
            materials: vec![hair, still],
            ..GroomSettings::default()
        },
        ..HairDesc::default()
    };
    let groom = AssetId::from_name(&ModelName::source(ROOT).groom(STAGE));
    HairAsset::load(gpu, archive, groom, &desc)
}

impl WalkerRig {
    pub(super) fn load(renderer: &Renderer, mount: MountId) -> Self {
        let name = ModelName::source(ROOT);
        let model = AssetId::from_name(&name.entry(STAGE));
        let model = renderer.model(mount, model).expect("the walker");
        let skeleton = renderer.model_skeleton(model).expect("the walker");
        let skeleton = skeleton.expect("the walker's skeleton");
        let info = renderer.skeleton_info(mount, skeleton);
        let mut rig = Rig::new(info.expect("the walker's skeleton"));
        let walk = AssetId::from_name(&name.clip(STAGE, WALK));
        let walk = renderer.decode_clip(mount, walk).expect("the walk");
        let walk = rig.add_clip(ClipSource {
            cpu: Some(walk),
            gpu: None,
        });
        Self {
            rig,
            playback: Playback::looping(walk),
            skeleton,
            piece: PieceDesc {
                model,
                skeleton: renderer.skeleton(mount, skeleton).expect("on the GPU"),
                remap: None,
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: f32::INFINITY,
            },
        }
    }
}

/// A character that walks in a circle until something knocks it over.
pub(super) struct Walker {
    asset: Arc<PhysicsAsset>,
    skeleton: AssetId,
    rig: Rig,
    playback: Playback,
    poses: PoseArrays,
    pool: SkinnedPool,
    slot: SlotId,
    clothes: Clothes,
    model: ModelId,
    hair: Arc<HairAsset>,
    hair_kernels: HairKernels,
    /// Its bodies and hair, once it is in the world.
    assembly: Option<Assembly>,
    shown_hair: Option<ShownHair>,
    /// Radians around the circle.
    angle: f32,
    /// How hard its limbs still pull toward the pose of the clip, once it falls.
    falling: Option<f32>,
}

impl Walker {
    pub(super) fn new(
        gpu: &Device,
        w: &mut SceneWriter<'_>,
        scene: SceneId,
        loaded: WalkerRig,
        asset: Arc<PhysicsAsset>,
        clothes: Clothes,
        (hair, hair_kernels): (Arc<HairAsset>, HairKernels),
    ) -> Self {
        let desc = PoolDesc {
            scene,
            rig: &loaded.rig,
            skeleton: loaded.piece.skeleton,
            pieces: &[loaded.piece],
            capacity: 1,
            anchor: DVec3::ZERO,
        };
        let mut pool = SkinnedPool::new(gpu, w, &desc).expect("the walker's pool");
        let slot = pool.alloc().expect("a slot");
        Self {
            asset,
            skeleton: loaded.skeleton,
            playback: loaded.playback,
            poses: PoseArrays::new(loaded.rig.joint_count(), 1),
            rig: loaded.rig,
            slot,
            pool,
            clothes,
            model: loaded.piece.model,
            hair,
            hair_kernels,
            assembly: None,
            shown_hair: None,
            angle: 0.0,
            falling: None,
        }
    }

    /// Where it is on its circle, facing the way it walks.
    fn place(&self) -> (DVec3, Quat) {
        let turn = Quat::from_rotation_y(-self.angle);
        let out = turn * Vec3::X * CIRCLE_RADIUS;
        (CIRCLE + out.as_dvec3(), turn)
    }

    /// The space of its skeleton in the world.
    fn placement(&self) -> DAffine3 {
        let (position, rotation) = self.place();
        let model = DAffine3::from_rotation_translation(rotation.as_dquat(), position);
        model * DAffine3::from_translation(self.rig.skeleton().origin)
    }

    fn assembly(&self) -> &Assembly {
        self.assembly.as_ref().expect("the walker's bodies")
    }

    /// Puts it back on its feet.
    pub(super) fn start_over(&mut self, w: &mut SceneWriter<'_>, simulation: &mut Simulation) {
        if let Some(hair) = self.shown_hair.take() {
            simulation.hide_hair(w, hair).expect("the walker's hair");
        }
        if let Some(assembly) = self.assembly.take() {
            simulation.despawn(assembly);
        }
        self.playback.time = 0.0;
        self.angle = 0.0;
        self.falling = None;
        let (position, rotation) = self.place();
        let desc = SpawnDesc {
            position,
            rotation,
            ..SpawnDesc::default()
        };
        let assembly = simulation.spawn(&self.asset, &desc).expect("bodies");
        let world = simulation.world_mut();
        let walks = assembly.set_ragdoll(world, self.skeleton, false);
        walks.expect("the walker's bodies");
        self.sample();
        let placement = self.placement();
        let pose = self.poses.pose_mut(0);
        let placed = simulation.place(&assembly, self.skeleton, pose.model());
        placed.expect("the walker's bodies");
        let clothes = &mut self.clothes;
        let wearer = (&assembly, self.skeleton, self.rig.skeleton());
        clothes.put_on(w, simulation, wearer, placement, pose.model());
        let hair = ShowHairDesc {
            producers: &HAIR,
            model: self.model,
            hair: &self.hair,
            wearer: Wearer::Character {
                assembly: &assembly,
                skeleton: self.skeleton,
                skeleton_info: self.rig.skeleton(),
            },
            anchor: DVec3::ZERO,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            user_tag: 0,
        };
        let hair = simulation.show_hair(w, &self.hair_kernels, &hair);
        self.shown_hair = Some(hair.expect("the walker's hair"));
        self.assembly = Some(assembly);
        let linear = Mat3::from_quat(rotation);
        self.pool.teleport(self.slot, position, linear);
    }

    /// Takes the pose of the clip now.
    fn sample(&mut self) {
        let sample = Sample {
            clip: self.playback.clip,
            time: self.playback.time,
            weight: 1.0,
        };
        self.poses.sample(&self.rig, 0, &[sample]);
        self.poses.pose_mut(0).update_model(&self.rig);
    }

    /// The middle of its chest.
    pub(super) fn middle(&self, simulation: &Simulation) -> DVec3 {
        let body = self.assembly().body(1).expect("the walker's chest");
        simulation.pose(body).0
    }

    pub(super) fn has(&self, body: &BodyId) -> bool {
        let mut bodies = self.assembly().skeleton_bodies(self.skeleton);
        bodies.any(|(_, own)| own == body)
    }

    /// Whether something knocks it over in the next `seconds`. It has to fall before that, since
    /// nothing moves it while it walks.
    pub(super) fn is_hit(&self, world: &World, seconds: f32) -> bool {
        if self.falling.is_some() {
            return false;
        }
        let shape = Shape::sphere(KNOCK_RADIUS).expect("a sphere");
        let hits = |hit: &ShapeHit| self.has(&hit.body);
        world.active_bodies().any(|body| {
            let velocity = world.linear_velocity(body);
            velocity.length() > KNOCK_SPEED
                && !self.has(body)
                && (world.query())
                    .cast_shape_where(&shape, world.position(body), velocity * seconds, hits)
                    .is_some()
        })
    }

    /// Leaves it to the simulation from now on.
    pub(super) fn fall(&mut self, world: &mut World) {
        if self.falling.is_none() {
            self.falling = Some(1.0);
            let falls = self.assembly().set_ragdoll(world, self.skeleton, true);
            falls.expect("the walker's bodies");
            for (_, body) in self.assembly().skeleton_bodies(self.skeleton) {
                let slowed = world.set_damping(body, 0.05, LIMP_DAMPING);
                slowed.expect("the walker's bodies");
            }
        }
    }

    /// Moves it and its clothes in `step`.
    pub(super) fn step(&mut self, step: &mut Step<'_>) {
        if self.falling != Some(0.0) {
            self.animate(step);
        }
        let placement = self.placement();
        let mut pose = self.poses.pose_mut(0);
        let (locals, model) = pose.local_and_model_mut();
        let (skeleton, info) = (self.skeleton, self.rig.skeleton());
        let assembly = self.assembly.as_ref().expect("the walker's bodies");
        assembly.next_skeleton_pose(step, skeleton, info, locals, model);
        let followed = self.clothes.step(step, placement, model);
        followed.expect("the walker's clothes");
    }

    /// Has its bodies follow the clip, or its limbs pull toward it.
    fn animate(&mut self, step: &mut Step<'_>) {
        self.playback.advance(&self.rig, step.seconds);
        if self.falling.is_none() {
            self.angle += STROLL_SPEED / CIRCLE_RADIUS * step.seconds;
        }
        let (position, rotation) = self.place();
        self.sample();
        let pose = self.poses.pose_mut(0);
        let assembly = self.assembly.as_mut().expect("the walker's bodies");
        let moved = if let Some(strength) = &mut self.falling {
            *strength = (*strength - step.seconds / LIMP_SECONDS).max(0.0);
            let pulls = assembly.set_drive_strength(step.world, self.skeleton, *strength);
            pulls.and_then(|()| assembly.drive(step, self.skeleton, pose.model()))
        } else {
            assembly.move_to(position, rotation);
            assembly.animate(step, self.skeleton, pose.model())
        };
        moved.expect("the walker's bodies");
    }

    /// Shows it where its bodies are.
    pub(super) fn write(&mut self, w: &mut SceneWriter<'_>, simulation: &Simulation) {
        let mut pose = self.poses.pose_mut(0);
        let (locals, model) = pose.local_and_model_mut();
        let (skeleton, info) = (self.skeleton, self.rig.skeleton());
        let assembly = self.assembly.as_ref().expect("the walker's bodies");
        assembly.skeleton_pose(simulation, skeleton, info, locals, model);
        self.pool.pose_cpu(self.slot, pose.model());
        let (position, rotation) = self.place();
        let linear = Mat3::from_quat(rotation);
        self.pool.set_transform(self.slot, position, linear);
        self.pool.write(w).expect("the walker's place");
    }

    /// Records the kernels that pose its skin.
    pub(super) fn record(&mut self, c: &mut SceneCompute<'_, '_>, kernels: &PoseKernels) {
        self.pool.record(c, kernels).expect("the walker's pose");
    }
}
