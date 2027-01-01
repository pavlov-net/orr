//! Soft bodies in a scene, and what they hang from.

use std::collections::BTreeMap;
use std::slice;
use std::sync::Arc;

use jolt::sys::{self, EBodyType, SoftBodyVertexView};
use jolt::{BodyId, World};
use orr::Renderer;
use orr::gpu::SpecData;
use orr::math::{Affine3, DAffine3, DVec3, Vec3};
use orr::pack::physics::Pose;
use orr::scene::{
    InstanceFlags, MaterialId, Opacity, PipelineId, ProducerDesc, ProducerId, SceneCompute,
    SceneWriter, TransformGroupId,
};
use rustc_hash::FxHashMap;

use crate::shaders::soft_body::{self, Root};
use crate::skinned::{self, Garment};
use crate::touches::Velocity;
use crate::tracks::Tracks;
use crate::{Follower, Simulation, SoftBodySurface, pose};

/// The pipeline that [`Simulation::record`] runs, for every simulation of a renderer.
#[derive(Clone, Copy, Debug)]
pub struct SoftBodyKernel(PipelineId);

impl SoftBodyKernel {
    /// Compiles it for the renderer whose scenes show the soft bodies.
    pub fn new(renderer: &mut Renderer) -> orr::Result<Self> {
        let pipeline =
            renderer.compute_pipeline(&soft_body::MODULE, "main", SpecData::default())?;
        Ok(Self(pipeline))
    }
}

/// How [`Simulation::show_soft_body`] draws one.
#[derive(Clone, Copy)]
pub struct ShowSoftBodyDesc<'a> {
    /// A producer that the scene doesn't have yet.
    pub producer: ProducerId,
    /// The triangles. Bodies made of the same mesh can share them.
    pub surface: &'a Arc<SoftBodySurface>,
    /// What it is made of. The back of cloth shows if this is
    /// [double-sided](orr::pack::material::Material::double_sided).
    pub material: MaterialId,
    /// What light passes through.
    pub opacity: Opacity,
    /// What the transform is stored relative to. It loses precision far from it. See
    /// [`Simulation::move_anchor`].
    pub anchor: DVec3,
    /// Whether it is rasterized and whether rays hit it.
    pub flags: InstanceFlags,
    /// As [`ProducerDesc::user_tag`].
    pub user_tag: u32,
}

/// A soft body in a scene, until [`Simulation::hide_soft_body`].
#[must_use = "hiding it is the only way to take it out of the scene"]
#[derive(Debug)]
pub struct ShownSoftBody {
    /// What draws it.
    pub producer: ProducerId,
    /// Its transform, which follows its center.
    pub group: TransformGroupId,
}

/// A soft body that is drawn. Its vertices are relative to its center.
struct Drawn {
    body: BodyId,
    producer: ProducerId,
    surface: Arc<SoftBodySurface>,
    /// After the last two steps.
    previous: Vec<[f32; 3]>,
    current: Vec<[f32; 3]>,
    /// As the last frame drew them. Empty if there is no motion from there.
    drawn: Vec<[f32; 3]>,
}

/// Vertices of a soft body that move with another body.
struct Hold {
    soft_body: BodyId,
    to: BodyId,
    /// Where `to` was expected after the last step. The soft body can sleep while that stays the
    /// same.
    target: Pose,
    vertices: Vec<Held>,
}

struct Held {
    vertex: u32,
    /// Where, in the space of the other body.
    at: Vec3,
    /// What it had before it was held.
    inverse_mass: f32,
}

impl Hold {
    /// Hands `write` each held vertex and where it is, relative to the center of the soft body, if
    /// the other body is at `pose`.
    fn place(
        &self,
        world: &mut World,
        pose: Pose,
        mut write: impl FnMut(&mut SoftBodyVertexView, Vec3),
    ) {
        let soft_body = pose::of(world, &self.soft_body);
        let vertices = vertices(world, &self.soft_body);
        for held in &self.vertices {
            let at = pose::to_local(soft_body, pose::to_world(pose, held.at));
            write(&mut vertices[held.vertex as usize], at);
        }
    }
}

#[derive(Default)]
pub(crate) struct SoftBodies {
    drawn: Vec<Drawn>,
    holds: Vec<Hold>,
    /// Where the joints of each body that follows some were expected after the last step, in the
    /// world.
    pub(crate) skins: FxHashMap<BodyId, Vec<DAffine3>>,
    /// By [`BodyId::bits`], the order they step in.
    pub(crate) worn: BTreeMap<u32, Garment>,
}

/// Wakes `soft_body`. Jolt doesn't step the `worn` ones, and mustn't have them awake.
pub(crate) fn wake(worn: &mut BTreeMap<u32, Garment>, world: &mut World, soft_body: &BodyId) {
    match worn.get_mut(&soft_body.bits()) {
        Some(garment) => garment.still = 0.0,
        None => {
            world.activate(soft_body);
        }
    }
}

impl SoftBodies {
    /// Sends the held vertices to where the bodies they are attached to will be after a step.
    pub(crate) fn pull(&mut self, world: &mut World, seconds: f32) {
        for garment in self.worn.values_mut() {
            // A force has woken it, or it was restored from before it was worn.
            if world.is_active(&garment.body) {
                world.deactivate(&garment.body);
                garment.still = 0.0;
            }
        }
        for hold in &mut self.holds {
            let target = pose::ahead(world, &hold.to, seconds);
            if target != hold.target {
                wake(&mut self.worn, world, &hold.soft_body);
                hold.target = target;
            }
            hold.place(world, target, |vertex, to| {
                vertex.velocity = ((to - Vec3::from(vertex.position)) / seconds).to_array();
            });
        }
    }

    /// Steps what `world` left, and takes the vertices that the step led to.
    pub(crate) fn step(&mut self, world: &mut World, seconds: f32, tracks: &mut Tracks) {
        self.step_worn(world, seconds, tracks);
        for hold in &self.holds {
            // The body went elsewhere than expected if it hit something. Held vertices don't collide,
            // so they can be moved.
            let there = pose::of(world, &hold.to);
            hold.place(world, there, |vertex, to| vertex.position = to.to_array());
        }
        for drawn in &mut self.drawn {
            std::mem::swap(&mut drawn.previous, &mut drawn.current);
            read(world, &drawn.body, &mut drawn.current);
        }
    }

    /// Shows what `world` has now, without motion from what it had before.
    pub(crate) fn jump_all(&mut self, world: &mut World) {
        let Self { skins, worn, .. } = self;
        skins.retain(|body, expected| match worn.get(&body.bits()) {
            // The next `Step::skin` places it, and until then it is about right.
            Some(garment) => {
                let joints = garment.on.joints(world, expected);
                skinned::skin_vertices(world, body, &joints, true);
                false
            }
            // They may be away from their joints now.
            None => {
                world.activate(body);
                true
            }
        });
        for drawn in &mut self.drawn {
            drawn.jump(world);
        }
    }

    /// [`Self::jump_all`] for one.
    pub(crate) fn jump(&mut self, world: &mut World, body: &BodyId) {
        for drawn in self.drawn.iter_mut().filter(|drawn| drawn.body == *body) {
            drawn.jump(world);
        }
    }

    /// `body` is about to leave `world`.
    pub(crate) fn remove(&mut self, world: &mut World, body: &BodyId) {
        self.let_go(world, |hold| hold.to == *body || hold.soft_body == *body);
        self.drawn.retain(|drawn| drawn.body != *body);
        self.skins.remove(body);
        // Jolt would leave it among the bodies that are awake, since it is out of its broad phase.
        if self.worn.remove(&body.bits()).is_some() && world.is_active(body) {
            world.deactivate(body);
        }
        for garment in self.worn.values_mut() {
            garment.on.remove(body);
        }
    }

    /// Ends the holds that `ended` picks. The vertices keep the velocity of the body that held them.
    fn let_go(&mut self, world: &mut World, ended: impl Fn(&Hold) -> bool) {
        for hold in self.holds.extract_if(.., |hold| ended(hold)) {
            let [soft_body, to] = [&hold.soft_body, &hold.to].map(|body| pose::of(world, body));
            let moving = Velocity::of(world, hold.to.bits());
            let vertices = vertices(world, &hold.soft_body);
            for held in hold.vertices {
                let velocity = moving.at(pose::to_world(to, held.at));
                let velocity = soft_body.rotation.inverse() * velocity;
                // Nothing would stop a pinned vertex.
                let pinned = held.inverse_mass == 0.0;
                let vertex = &mut vertices[held.vertex as usize];
                vertex.velocity = if pinned { Vec3::ZERO } else { velocity }.to_array();
                vertex.inverse_mass = held.inverse_mass;
            }
            wake(&mut self.worn, world, &hold.soft_body);
        }
    }
}

impl Drawn {
    fn jump(&mut self, world: &mut World) {
        read(world, &self.body, &mut self.current);
        self.previous.clone_from(&self.current);
        self.drawn.clear();
    }

    /// Records the draw at `t` of the way through the last step.
    fn record(
        &mut self,
        c: &mut SceneCompute<'_, '_>,
        kernel: SoftBodyKernel,
        t: f32,
    ) -> orr::Result<()> {
        let previous = match self.drawn.is_empty() {
            true => None,
            false => Some(c.put_slice(&self.drawn)?),
        };
        let steps = self.previous.iter().zip(&self.current);
        let blended = steps.map(|(&a, &b)| Vec3::from(a).lerp(Vec3::from(b), t).to_array());
        self.drawn.clear();
        self.drawn.extend(blended);
        let positions = c.put_slice(&self.drawn)?;
        let surface = &self.surface;
        let vertex_count = surface.vertices.len() as u32;
        let root = c.put_root(&Root {
            scene: c.root,
            positions,
            previous: previous.unwrap_or(positions),
            vertices: surface.vertices.gpu(),
            clusters: surface.clusters.gpu(),
            triangles: surface.triangles.gpu(),
            first_face: surface.first_face.gpu(),
            faces: surface.faces.gpu(),
            producer: c.producer_entry(self.producer).expect("the scene shows it"),
            vertex_count,
            cluster_count: surface.clusters.len() as u32,
            _pad: 0,
        })?;
        let groups = [vertex_count.div_ceil(64), 1, 1];
        c.cmd.dispatch(c.pipeline(kernel.0), root, groups);
        Ok(())
    }
}

impl Simulation {
    /// Has `vertices` of `soft_body` move with the body `to`, from where they are now, until
    /// [`Self::detach`]. So a cape hangs from its wearer, or a flag from its pole.
    ///
    /// Vertices that already move with a body change over to `to`.
    ///
    /// The other vertices still collide with `to`, so cloth that is thrown over it can stay there,
    /// unless they [pass through](Self::pass_through) it.
    ///
    /// The soft body doesn't pull `to` back. If only `to` is teleported, its vertices go along and
    /// drag the rest after them, so [`Self::teleport`] the soft body too.
    pub fn attach(&mut self, soft_body: &BodyId, vertices: &[u32], to: &BodyId) {
        let [from, on] = [soft_body, to].map(|body| pose::of(&self.world, body));
        let all = self::vertices(&mut self.world, soft_body);
        let mut hold = Hold {
            soft_body: soft_body.clone(),
            to: to.clone(),
            target: on,
            vertices: Vec::with_capacity(vertices.len()),
        };
        let others = &mut self.soft_bodies.holds;
        for &vertex in vertices {
            let on_body = &mut all[vertex as usize];
            let mut inverse_mass = std::mem::take(&mut on_body.inverse_mass);
            let others = others
                .iter_mut()
                .filter(|other| other.soft_body == *soft_body);
            for other in others.chain([&mut hold]) {
                if let Some(at) = other.vertices.iter().position(|held| held.vertex == vertex) {
                    inverse_mass = other.vertices.swap_remove(at).inverse_mass;
                }
            }
            let at = pose::to_world(from, Vec3::from(on_body.position));
            hold.vertices.push(Held {
                vertex,
                at: pose::to_local(on, at),
                inverse_mass,
            });
        }
        others.push(hold);
        others.retain(|hold| !hold.vertices.is_empty());
    }

    /// Has `soft_body` never collide with any of `bodies`. It still collides with everything else.
    pub fn pass_through<'a>(
        &mut self,
        soft_body: &BodyId,
        bodies: impl IntoIterator<Item = &'a BodyId>,
    ) {
        self.contacts.add_passed(soft_body, bodies);
        wake(&mut self.soft_bodies.worn, &mut self.world, soft_body);
    }

    /// Lets go of the vertices of `soft_body` that [`Self::attach`] had move with `to`. Removing
    /// either body does this too.
    pub fn detach(&mut self, soft_body: &BodyId, to: &BodyId) {
        let ended = |hold: &Hold| hold.soft_body == *soft_body && hold.to == *to;
        self.soft_bodies.let_go(&mut self.world, ended);
    }

    /// Draws `body`, a soft body of this world, in the scene `w` writes. [`Self::write`] and
    /// [`Self::record`] keep it up to date.
    ///
    /// Panics if the surface is for a body with another number of vertices.
    pub fn show_soft_body(
        &mut self,
        w: &mut SceneWriter<'_>,
        body: &BodyId,
        desc: &ShowSoftBodyDesc<'_>,
    ) -> orr::Result<ShownSoftBody> {
        let mut current = Vec::new();
        read(&mut self.world, body, &mut current);
        assert_eq!(
            current.len(),
            desc.surface.body_vertices,
            "the surface is of another soft body"
        );
        let follower = Follower {
            body: body.clone(),
            local: Affine3::IDENTITY,
        };
        let group = self.follow(w, desc.anchor, &[follower])?;
        let clusters = desc.surface.clusters.len() as u32;
        let producer = ProducerDesc {
            max_clusters: clusters,
            max_direct_clusters: clusters,
            max_vertices: desc.surface.vertices.len() as u32,
            opacity: desc.opacity,
            materials: &[desc.material],
            transform: (group, 0),
            previous_positions: true,
            flags: desc.flags,
            user_tag: desc.user_tag,
            ..ProducerDesc::default()
        };
        if let Err(error) = w.set_producer(desc.producer, Some(&producer)) {
            self.unfollow(w, group);
            return Err(error.into());
        }
        self.soft_bodies.drawn.push(Drawn {
            body: body.clone(),
            producer: desc.producer,
            surface: Arc::clone(desc.surface),
            previous: current.clone(),
            current,
            drawn: Vec::new(),
        });
        Ok(ShownSoftBody {
            producer: desc.producer,
            group,
        })
    }

    /// Takes a soft body that [`Self::show_soft_body`] drew out of the scene. The body stays in the
    /// world.
    pub fn hide_soft_body(
        &mut self,
        w: &mut SceneWriter<'_>,
        shown: ShownSoftBody,
    ) -> orr::Result<()> {
        let drawn = &mut self.soft_bodies.drawn;
        drawn.retain(|drawn| drawn.producer != shown.producer);
        w.set_producer(shown.producer, None)?;
        self.unfollow(w, shown.group);
        Ok(())
    }

    /// Records the kernels that draw the soft bodies, blended between the last two steps like
    /// everything else. Call it in every [`orr::Frame::update_scenes`], for the scene that shows
    /// them, after [`Self::write`].
    pub fn record(
        &mut self,
        c: &mut SceneCompute<'_, '_>,
        kernel: SoftBodyKernel,
    ) -> orr::Result<()> {
        let t = self.shown();
        for drawn in &mut self.soft_bodies.drawn {
            drawn.record(c, kernel, t)?;
        }
        Ok(())
    }
}

fn read(world: &mut World, body: &BodyId, out: &mut Vec<[f32; 3]>) {
    out.clear();
    let read = world.with_soft_body_vertices(body, |vertices| {
        out.extend(vertices.iter().map(|vertex| vertex.position));
    });
    read.expect("a soft body");
}

/// The soft bodies that are awake. [`World::active_bodies`] has the rigid ones.
pub(crate) fn awake(world: &World) -> impl Iterator<Item = BodyId> {
    // SAFETY: The list has room for every body and stays where it is as long as the world. Only a
    // `&mut World` takes bodies off it, and a shared one adds them at its end. joltphysics-sys
    // checks that a `BodyID` is a `u32`.
    let awake = unsafe {
        let count = sys::PhysicsSystem_GetNumActiveBodies(world.as_raw(), EBodyType::SoftBody);
        let first = sys::PhysicsSystem_GetActiveBodiesUnsafe(world.as_raw(), EBodyType::SoftBody);
        slice::from_raw_parts(first.cast::<u32>(), count as usize)
    };
    awake
        .iter()
        .filter_map(|&bits| world.body_id_from_bits(bits))
}

/// The vertices of a soft body. Jolt lets their velocity and inverse mass change between steps, and
/// joltphysics-rs only has a way to read them.
pub(crate) fn vertices<'a>(world: &'a mut World, body: &BodyId) -> &'a mut [SoftBodyVertexView] {
    // SAFETY: The world stays borrowed for as long as the vertices are, so nothing else reaches
    // them. joltphysics-sys checks the layout of the view.
    unsafe {
        let (_, motion) = native(world, body);
        let vertices = sys::SoftBodyMotionProperties_GetVertices(motion);
        slice::from_raw_parts_mut(
            sys::Array_SoftBodyVertex_data(vertices).cast(),
            sys::Array_SoftBodyVertex_len(vertices),
        )
    }
}

/// A soft body as Jolt has it, and its motion. They stay in place as long as it is in the world.
pub(crate) fn native(
    world: &mut World,
    body: &BodyId,
) -> (*mut sys::Body, *mut sys::SoftBodyMotionProperties) {
    assert!(world.is_soft_body(body), "{body:?} is a soft body");
    let body = native_body(world, body.bits());
    // SAFETY: The assertion checked that the body is live and soft, so it has such motion properties.
    (body, unsafe { sys::Body_soft_motion(body) })
}

/// A body as Jolt has it, or null if `world` has none with these [`BodyId::bits`].
pub(crate) fn native_body(world: &World, bits: u32) -> *mut sys::Body {
    // SAFETY: The system is live, and the lookup refuses IDs that it doesn't have.
    unsafe {
        let locks = sys::PhysicsSystem_GetBodyLockInterfaceNoLock(world.as_raw());
        let locks = sys::BodyLockInterfaceNoLock_as_const_BodyLockInterface(locks);
        sys::BodyLockInterface_TryGetBody(locks, bits)
    }
}
