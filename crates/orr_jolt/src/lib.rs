//! Physics on orr with [Jolt](https://github.com/jrouwe/JoltPhysics): loads the rigid bodies,
//! collision shapes, joints and materials that `orr_cook` finds in a USD source, steps them at a
//! fixed rate, and moves orr's models with them. It also draws cloth and other soft bodies, and
//! simulates hair on the GPU.
//!
//! Jolt itself stays in reach. [`Simulation::world_mut`] gives the [`jolt::World`], for queries,
//! forces, bodies of your own and everything else in [`jolt`], which is
//! [joltphysics-rs](https://crates.io/crates/joltphysics-rs) reexported.
//!
//! # Core types
//!
//! - [`PhysicsAsset`] is cooked physics with its shapes built. Load one per entry
//!   ([`PhysicsAsset::load`]), on a loading thread if you like.
//! - [`Simulation`] owns a [`jolt::World`], steps it, and writes the transforms that follow its
//!   bodies.
//! - [`Assembly`] is one copy of an asset in the world, from [`Simulation::spawn`] until
//!   [`Simulation::despawn`].
//! - [`Shown`] is the models that follow the bodies of assemblies, from [`Simulation::show`] until
//!   [`Simulation::hide`]. [`Simulation::follow`] makes only the transforms, for instances of your
//!   own.
//! - [`Touch`] is two surfaces that pushed each other during a step: how hard, how fast they met and
//!   slid, and what they are made of. [`Simulation::touches`] has those of the last frame.
//! - [`SoftBodySurface`] is the triangles that show a soft body, from [`Simulation::show_soft_body`]
//!   until [`Simulation::hide_soft_body`].
//! - [`HairAsset`] is the cooked hair of a model as Jolt simulates it, from
//!   [`Simulation::show_hair`] until [`Simulation::hide_hair`].
#![cfg_attr(
    feature = "debug-draw",
    doc = "- [`DebugPainter`] draws collision shapes, joints and contacts over a view."
)]
//!
//! # Loading a source
//!
//! `orr_cook` writes one physics entry for a whole source and one for each of its models that has
//! physics of its own, named by [`names::physics`](orr::pack::names::physics). A source's layout
//! also places the models of its bodies where they start. Take those out with
//! [`PhysicsAsset::leave_out_models`] and place the ones that move with [`Simulation::show`]:
//!
//! ```no_run
//! # use std::sync::Arc;
//! # use orr::pack::{Archive, AssetId, names};
//! # use orr::scene::{InstanceFlags, MountId, SceneWriter};
//! # use orr::math::DVec3;
//! use orr_jolt::jolt::World;
//! use orr_jolt::{PhysicsAsset, ShowDesc, Simulation, SimulationDesc, SpawnDesc};
//!
//! # fn load(
//! #     renderer: &orr::Renderer,
//! #     w: &mut SceneWriter<'_>,
//! #     mount: MountId,
//! #     archive: &Archive,
//! # ) -> orr_jolt::Result<()> {
//! let id = AssetId::from_name(&names::physics("playground"));
//! let asset = Arc::new(PhysicsAsset::load(archive, id)?);
//! let mut layout = renderer.layout(mount, AssetId::from_name(&names::layout("playground")))?;
//! asset.leave_out_models(renderer, &mut layout);
//! // Add the partitions of the layout as usual.
//!
//! let mut world = World::new();
//! world.set_gravity(asset.info().worlds[0].gravity)?;
//! let mut simulation = Simulation::new(world, SimulationDesc::default());
//! let playground = simulation.spawn(&asset, &SpawnDesc::default())?;
//! let shown = simulation.show(
//!     w,
//!     [&playground],
//!     &ShowDesc {
//!         mount,
//!         anchor: DVec3::ZERO,
//!         flags: InstanceFlags::RASTER | InstanceFlags::RAY,
//!         rt_range: 100.0,
//!         user_tag: 0,
//!     },
//! )?;
//! # simulation.hide(w, shown);
//! # simulation.despawn(playground);
//! # Ok(())
//! # }
//! ```
//!
//! # Characters and ragdolls
//!
//! A body stands for a joint of a skeleton if the source binds its collider to that joint alone
//! ([`Body::follow`](orr::pack::physics::Body::follow)). These bodies are a ragdoll in the rest pose
//! when they are spawned. [`Assembly::set_ragdoll`], [`Simulation::place`] and
//! [`Assembly::animate`] have them follow an animation instead. Either way,
//! [`Assembly::skeleton_pose`] takes the pose of the model from the bodies, so that nothing jumps
//! when one takes over from the other:
//!
//! ```no_run
//! # use orr::math::Affine3;
//! # use orr::pack::AssetId;
//! # use orr::pack::skeleton::{SkeletonInfo, Trs};
//! # use orr_jolt::{Assembly, Simulation, jolt};
//! # fn frame(
//! #     simulation: &mut Simulation,
//! #     character: &Assembly,
//! #     skeleton: AssetId,
//! #     info: &SkeletonInfo,
//! #     locals: &mut [Trs],
//! #     pose: &mut [Affine3],
//! #     (falls, seconds): (bool, f32),
//! #     mut sample: impl FnMut(f32, &mut [Trs]),
//! # ) -> Result<(), jolt::Error> {
//! character.set_ragdoll(simulation.world_mut(), skeleton, falls)?;
//! simulation.advance(seconds, |step| {
//!     if !falls {
//!         // The animation where the step ends, from `orr_animation` or anything else.
//!         sample(step.seconds, locals);
//!         info.model_pose(locals, pose);
//!         let moved = character.animate(step, skeleton, pose);
//!         moved.expect("the character's bodies");
//!     }
//! })?;
//! character.skeleton_pose(simulation, skeleton, info, locals, pose);
//! // Skin the model with `pose`, such as with `SkinnedPool::pose_cpu` of `orr_animation`.
//! # Ok(())
//! # }
//! ```
//!
//! Call [`Assembly::drive`] before each step to have a ragdoll pull itself toward an animated pose
//! while it falls. For a character that is a ragdoll in part, such as below the waist, change the
//! motion of [`Assembly::skeleton_bodies`] yourself.
//!
//! orr picks how detailed a skinned model is by where it stands, not by its pose. If a ragdoll gets
//! far from there, bring that place along with [`Assembly::move_to`].
//!
//! # Cloth and other soft bodies
//!
//! Soft bodies aren't cooked. Add them to the world, and give [`Simulation::show_soft_body`] the
//! triangles to draw. [`Simulation::attach`] hangs them from other bodies:
//!
//! ```no_run
//! # use std::sync::Arc;
//! # use orr::math::{DVec3, Vec2, Vec3};
//! # use orr::scene::{InstanceFlags, MaterialId, Opacity, ProducerId, SceneWriter};
//! use orr_jolt::jolt::{BodyId, SoftBodyVertex};
//! use orr_jolt::{ShowSoftBodyDesc, ShownSoftBody, Simulation, SoftBodySurface, SurfaceVertex};
//!
//! # fn hang(
//! #     gpu: &orr::gpu::Device,
//! #     w: &mut SceneWriter<'_>,
//! #     simulation: &mut Simulation,
//! #     pole: &BodyId,
//! #     material: MaterialId,
//! # ) -> orr_jolt::Result<ShownSoftBody> {
//! // A square of two triangles. Real cloth takes more.
//! let uvs = [Vec2::ZERO, Vec2::X, Vec2::Y, Vec2::ONE];
//! let body = uvs.map(|uv| SoftBodyVertex::new(Vec3::new(uv.x, -uv.y, 0.0), 10.0));
//! let triangles = [[0, 2, 1], [1, 2, 3]];
//! let at = [0.0, 3.0, 0.0];
//! let flag = simulation.world_mut().add_cloth(at, &body, &triangles)?;
//! simulation.attach(&flag, &[0, 2], pole);
//!
//! let vertices = [0, 1, 2, 3].map(|vertex| SurfaceVertex {
//!     vertex,
//!     uv: uvs[vertex as usize],
//! });
//! let surface = Arc::new(SoftBodySurface::new(gpu, &body, &vertices, &triangles)?);
//! let shown = simulation.show_soft_body(
//!     w,
//!     &flag,
//!     &ShowSoftBodyDesc {
//!         producer: ProducerId(0),
//!         surface: &surface,
//!         material,
//!         opacity: Opacity::Opaque,
//!         anchor: DVec3::ZERO,
//!         flags: InstanceFlags::RASTER | InstanceFlags::RAY,
//!         user_tag: 0,
//!     },
//! )?;
//! # Ok(shown)
//! # }
//! ```
//!
//! # Clothes
//!
//! Cloth can also follow a skeleton. [`skinned_mesh`] makes it from a garment around the bind pose,
//! where [`SkinnedVertex`] says how far each vertex can get from where the joints have it. Vertices
//! that can't move hold a collar or a waistband, and a [`backstop`](SkinnedVertex::backstop) keeps
//! the others out of the body beneath them. That is all that does if the character has bodies of its
//! own, since [`Simulation::wear`] lets the cloth pass through them, and has it move with them when
//! they hit something. Clothes don't collide with each other either. Show them like other soft
//! bodies, and move them in each step:
//!
//! ```no_run
//! # use orr::math::{Affine3, DAffine3};
//! # use orr::pack::AssetId;
//! # use orr::pack::skeleton::{SkeletonInfo, Trs};
//! # use orr_jolt::jolt::{self, BodyId};
//! # use orr_jolt::{Assembly, Simulation};
//! # fn frame(
//! #     simulation: &mut Simulation,
//! #     character: &Assembly,
//! #     shirt: &BodyId,
//! #     model: DAffine3,
//! #     skeleton: AssetId,
//! #     info: &SkeletonInfo,
//! #     locals: &[Trs],
//! #     pose: &mut [Affine3],
//! #     seconds: f32,
//! # ) -> Result<(), jolt::Error> {
//! // Joints are in skeleton space, which stands apart from where the model does.
//! let placement = model * DAffine3::from_translation(info.origin);
//! simulation.advance(seconds, |step| {
//!     // After `character.animate`, if it isn't a ragdoll.
//!     character.next_skeleton_pose(step, skeleton, info, locals, pose);
//!     let followed = step.skin(shirt, placement, pose);
//!     followed.expect("the shirt");
//! })?;
//! # Ok(())
//! # }
//! ```
//!
//! # Hair
//!
//! A groom that `orr_cook` finds in a USD source moves with a character, or with any other body, once
//! it is a [`HairAsset`]. Jolt's compute shaders simulate its guides, and all strands follow those.
//! What a hair does is up to the [`HairMaterial`](jolt::HairMaterial) of its section, whose
//! gradients go from the root to the tip:
//!
//! ```no_run
//! # use std::sync::Arc;
//! # use orr::math::DVec3;
//! # use orr::pack::names::ModelName;
//! # use orr::pack::{Archive, AssetId};
//! # use orr::scene::{InstanceFlags, ModelId, ProducerId, SceneWriter};
//! # use orr_jolt::{Simulation, Wearer};
//! use orr_jolt::jolt::{GroomSettings, HairGradient, HairMaterial};
//! use orr_jolt::{HairAsset, HairDesc, HairKernels, ShowHairDesc, ShownHair};
//!
//! # fn grow(
//! #     gpu: &orr::gpu::Device,
//! #     renderer: &mut orr::Renderer,
//! #     w: &mut SceneWriter<'_>,
//! #     simulation: &mut Simulation,
//! #     archive: &Archive,
//! #     model: ModelId,
//! #     wearer: Wearer<'_>,
//! # ) -> orr_jolt::Result<ShownHair> {
//! let id = AssetId::from_name(&ModelName::source("person").groom("playground"));
//! let desc = HairDesc {
//!     settings: GroomSettings {
//!         materials: vec![HairMaterial {
//!             // Keeps its style near the scalp, and hangs free at the tips.
//!             rest_pose: HairGradient {
//!                 root: 0.05,
//!                 tip: 0.0,
//!                 start: 0.0,
//!                 end: 0.5,
//!             },
//!             ..HairMaterial::default()
//!         }],
//!         ..GroomSettings::default()
//!     },
//!     ..HairDesc::default()
//! };
//! let hair = Arc::new(HairAsset::load(gpu, archive, id, &desc)?);
//! let kernels = HairKernels::new(renderer)?;
//! let shown = simulation.show_hair(
//!     w,
//!     &kernels,
//!     &ShowHairDesc {
//!         producers: &[ProducerId(0)],
//!         model,
//!         hair: &hair,
//!         wearer,
//!         anchor: DVec3::ZERO,
//!         flags: InstanceFlags::RASTER | InstanceFlags::RAY,
//!         user_tag: 0,
//!     },
//! )?;
//! # Ok(shown)
//! # }
//! ```
//!
//! Hair lies on the convex hulls of rigid bodies and falls through every other shape, so give the
//! head one, and the ground too if a character can lie on it.
//!
//! # Frame order
//!
//! Between [`orr::Renderer::begin_frame`] and [`orr::Frame::update_scenes`]:
//!
//! 1. Call [`Simulation::advance`] with the seconds since the last frame. It takes as many whole
//!    steps as fit, and calls back before each one, where forces, kinematic bodies and
//!    [`Assembly::animate`] belong.
//! 2. Look at what happened: [`Simulation::broken_joints`], the world's sleeping bodies, or how
//!    hard things hit and scrape in [`Simulation::touches`], if [`SimulationDesc::touches`] is set.
//! 3. Call [`Simulation::write`] with the scene's [`orr::SceneWriter`].
//!
//! With soft bodies, call [`Simulation::record`] in [`orr::Frame::update_scenes`] too, and
//! [`Simulation::record_hair`] with hair. Start in the frame that first shows them, also if nothing
//! is rendered in it.
//!
//! Poses are blended between the last two steps, so they are up to a step behind the world. The
//! renderer gets the motion of what moved from the transforms of the frame before. Spawned and
//! teleported bodies start without motion.
//!
//! # Threads
//!
//! This crate starts no threads, and Jolt runs on the thread that calls [`Simulation::advance`]
//! unless the world gets [`Workers`](jolt::Workers) in its [`WorldSettings`](jolt::WorldSettings).
//! `Workers::Pool` hands its tasks to the application's thread pool. Steps give the same results
//! with any number of threads.
//!
//! The threads that run orr's loading jobs can help too:
//!
//! ```no_run
//! # use orr_jolt::jolt;
//! # fn world(renderer: &orr::Renderer) -> Result<jolt::World, jolt::Error> {
//! use orr::scene::Urgency;
//! use orr_jolt::jolt::{Spawner, Workers, World, WorldSettings};
//!
//! let loading = renderer.loading();
//! let spawner = Spawner::new(move |task| loading.spawn_joining(Urgency::Needed, task));
//! World::with_settings(WorldSettings {
//!     workers: Workers::Pool {
//!         spawner,
//!         max_tasks: 4,
//!     },
//!     ..Default::default()
//! })
//! # }
//! ```
//!
//! A step runs what no thread has started by itself, so long loading jobs don't hold it up. It does
//! wait for the tasks that have started, so threads with a low priority are better left out. Help
//! pays off with hundreds of moving bodies. With fewer, waking the threads takes longer than it
//! saves.
//!
//! # Feature flags
//!
//! - `double-precision` keeps the positions of bodies in `f64`, for worlds larger than a few
//!   kilometers. It makes [`jolt::Position`] a `DVec3`. This crate's own positions are `f64`
//!   without it too.
//! - `debug-draw` compiles Jolt's debug drawing and the painter that shows it.

mod assembly;
mod asset;
mod contacts;
#[cfg(feature = "debug-draw")]
mod debug;
mod hair;
mod impulses;
mod joints;
mod models;
mod pose;
mod ragdoll;
mod shaders {
    include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs"));
}
mod simulation;
mod skinned;
mod soft;
mod soft_touches;
mod surface;
mod touches;
mod tracks;

pub use assembly::{Assembly, SpawnDesc};
pub use asset::PhysicsAsset;
#[cfg(feature = "debug-draw")]
pub use debug::DebugPainter;
pub use hair::{HairAsset, HairDesc, HairKernels, ShowHairDesc, ShownHair, Wearer};
pub use jolt;
pub use models::{ShowDesc, Shown};
pub use simulation::{Simulation, SimulationDesc, Step};
pub use skinned::{SkinnedVertex, skinned_mesh};
pub use soft::{ShowSoftBodyDesc, ShownSoftBody, SoftBodyKernel};
pub use surface::{SoftBodySurface, SurfaceVertex};
pub use touches::{Side, Touch};
pub use tracks::Follower;

/// Why cooked physics couldn't be loaded, spawned or shown.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// The pack couldn't be read.
    #[error(transparent)]
    Pack(#[from] orr::pack::Error),
    /// Jolt couldn't build a cooked shape.
    #[error("the collision shape {name}: {error}")]
    Shape {
        /// The shape's name in the source.
        name: String,
        /// What Jolt refused.
        #[source]
        error: jolt::ShapeError,
    },
    /// Jolt couldn't simulate a groom.
    #[error(transparent)]
    Hair(#[from] jolt::HairError),
    /// Jolt refused something else, such as another body in a full world.
    #[error(transparent)]
    Jolt(#[from] jolt::Error),
    /// orr couldn't show it.
    #[error(transparent)]
    Scene(#[from] orr::Error),
}

impl From<jolt::ShapeError> for Error {
    fn from(error: jolt::ShapeError) -> Self {
        Self::Jolt(error.into())
    }
}

impl From<orr::scene::Error> for Error {
    fn from(error: orr::scene::Error) -> Self {
        Self::Scene(error.into())
    }
}

impl From<orr::gpu::Error> for Error {
    fn from(error: orr::gpu::Error) -> Self {
        Self::Scene(error.into())
    }
}

/// A result with this crate's [`enum@Error`].
pub type Result<T, E = Error> = std::result::Result<T, E>;
