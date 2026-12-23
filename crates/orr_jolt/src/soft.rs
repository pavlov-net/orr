//! Soft bodies in a scene, and what they hang from.

use std::slice;
use std::sync::Arc;

use jolt::sys::{self, SoftBodyVertexView};
use jolt::{BodyId, World};
use orr::Renderer;
use orr::gpu::SpecData;
use orr::math::{Affine3, DVec3, Vec3};
use orr::scene::{
    InstanceFlags, MaterialId, Opacity, PipelineId, ProducerDesc, ProducerId, SceneCompute,
    SceneWriter, TransformGroupId,
};

use crate::shaders::soft_body::{self, Root};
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
    last_drawn: Vec<[f32; 3]>,
    /// Kept for its memory.
    next: Vec<[f32; 3]>,
}

/// Vertices of a soft body that move with another body.
struct Hold {
    soft_body: BodyId,
    to: BodyId,
    vertices: Vec<Held>,
}

struct Held {
    vertex: u32,
    /// Where, in the space of the other body.
    at: Vec3,
    /// What it had before it was held.
    inverse_mass: f32,
}

#[derive(Default)]
pub(crate) struct SoftBodies {
    drawn: Vec<Drawn>,
    holds: Vec<Hold>,
}

impl SoftBodies {
    /// Sends the held vertices to where the bodies they are attached to will be after a step.
    pub(crate) fn pull(&self, world: &mut World, seconds: f32) {
        for hold in &self.holds {
            if world.is_active(&hold.to) && !world.is_active(&hold.soft_body) {
                world.activate(&hold.soft_body);
            }
            let ahead = pose::ahead(world, &hold.to, seconds);
            let soft_body = pose::of(world, &hold.soft_body);
            let turn = soft_body.rotation.inverse();
            let vertices = vertices(world, &hold.soft_body);
            for held in &hold.vertices {
                let to = ahead.position + (ahead.rotation * held.at).as_dvec3();
                let to = turn * (to - soft_body.position).as_vec3();
                let vertex = &mut vertices[held.vertex as usize];
                vertex.velocity = ((to - Vec3::from(vertex.position)) / seconds).to_array();
            }
        }
    }

    /// Takes the vertices that a step led to.
    pub(crate) fn step(&mut self, world: &mut World, tracks: &mut Tracks) {
        for drawn in &mut self.drawn {
            std::mem::swap(&mut drawn.previous, &mut drawn.current);
            read(world, &drawn.body, &mut drawn.current);
            tracks.update(world, &drawn.body);
        }
    }

    /// Shows what `world` has now, without motion from what it had before.
    pub(crate) fn jump_all(&mut self, world: &mut World) {
        for drawn in &mut self.drawn {
            read(world, &drawn.body, &mut drawn.current);
            drawn.previous.clone_from(&drawn.current);
            drawn.last_drawn.clear();
        }
    }

    /// `body` is about to leave `world`.
    pub(crate) fn remove(&mut self, world: &mut World, body: &BodyId) {
        self.drawn.retain(|drawn| drawn.body != *body);
        self.holds.retain(|hold| {
            if hold.to == *body && hold.soft_body != *body {
                let vertices = vertices(world, &hold.soft_body);
                for held in &hold.vertices {
                    vertices[held.vertex as usize].inverse_mass = held.inverse_mass;
                }
                world.activate(&hold.soft_body);
            }
            hold.to != *body && hold.soft_body != *body
        });
    }
}

impl Drawn {
    /// Records the draw at `t` of the way through the last step.
    fn record(
        &mut self,
        c: &mut SceneCompute<'_, '_>,
        kernel: SoftBodyKernel,
        t: f32,
    ) -> orr::Result<()> {
        let steps = self.previous.iter().zip(&self.current);
        let blended = steps.map(|(&a, &b)| Vec3::from(a).lerp(Vec3::from(b), t).to_array());
        self.next.clear();
        self.next.extend(blended);
        let positions = c.put_slice(&self.next)?;
        let previous = match self.last_drawn.is_empty() {
            true => positions,
            false => c.put_slice(&self.last_drawn)?,
        };
        let surface = &self.surface;
        let vertex_count = surface.vertices.len() as u32;
        let root = c.put_root(&Root {
            scene: c.root,
            positions,
            previous,
            vertices: surface.vertices.gpu(),
            clusters: surface.clusters.gpu(),
            triangles: surface.triangles.gpu().cast(),
            first_face: surface.first_face.gpu(),
            faces: surface.faces.gpu(),
            producer: c.producer_entry(self.producer).expect("the scene shows it"),
            vertex_count,
            cluster_count: surface.clusters.len() as u32,
            _pad: 0,
        })?;
        let groups = [vertex_count.div_ceil(64), 1, 1];
        c.cmd.dispatch(c.pipeline(kernel.0), root, groups);
        std::mem::swap(&mut self.last_drawn, &mut self.next);
        Ok(())
    }
}

impl Simulation {
    /// Has `vertices` of `soft_body` move with the body `to`, from where they are now, until either
    /// body is removed. So a cape hangs from its wearer, or a flag from its pole.
    ///
    /// The soft body doesn't pull `to` back. If only `to` is teleported, the vertices race after it,
    /// so [`Self::teleport`] the soft body too.
    pub fn attach(&mut self, soft_body: &BodyId, vertices: &[u32], to: &BodyId) {
        let soft_pose = pose::of(&self.world, soft_body);
        let pose = pose::of(&self.world, to);
        let turn = pose.rotation.inverse();
        let on_body = self::vertices(&mut self.world, soft_body);
        let held = vertices.iter().map(|&vertex| {
            let on_body = &mut on_body[vertex as usize];
            let position = soft_pose.rotation * Vec3::from(on_body.position);
            let position = soft_pose.position + position.as_dvec3();
            Held {
                vertex,
                at: turn * (position - pose.position).as_vec3(),
                inverse_mass: std::mem::take(&mut on_body.inverse_mass),
            }
        });
        self.soft_bodies.holds.push(Hold {
            soft_body: soft_body.clone(),
            to: to.clone(),
            vertices: held.collect(),
        });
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
            last_drawn: Vec::new(),
            next: Vec::new(),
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
    out.extend(vertices(world, body).iter().map(|vertex| vertex.position));
}

/// The vertices of a soft body. Jolt lets their velocity and inverse mass change between steps, and
/// joltphysics-rs only has a way to read them.
fn vertices<'a>(world: &'a mut World, body: &BodyId) -> &'a mut [SoftBodyVertexView] {
    assert!(world.is_soft_body(body), "{body:?} is a soft body");
    // SAFETY: The assertion checked that the body is live, so the lookup finds it, and that it is a
    // soft body, so it has such motion properties. The world stays borrowed for as long as the
    // vertices are, so nothing else reaches them. joltphysics-sys checks the layout of the view.
    unsafe {
        let locks = sys::PhysicsSystem_GetBodyLockInterfaceNoLock(world.as_raw());
        let locks = sys::BodyLockInterfaceNoLock_as_const_BodyLockInterface(locks);
        let body = sys::BodyLockInterface_TryGetBody(locks, body.bits());
        let vertices = sys::SoftBodyMotionProperties_GetVertices(sys::Body_soft_motion(body));
        slice::from_raw_parts_mut(
            sys::Array_SoftBodyVertex_data(vertices).cast(),
            sys::Array_SoftBodyVertex_len(vertices),
        )
    }
}
