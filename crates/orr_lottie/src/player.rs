//! Shows an animation in a scene: a producer of solid clusters, rebuilt for each frame.

use std::sync::Arc;

use meshopt::VertexDataAdapter;
use orr::gpu::SpecData;
use orr::math::DVec3;
use orr::pack::material::{Material, slot};
use orr::pack::mesh::SurfaceClass;
use orr::scene::{
    BoundTexture, MaterialGpu, MaterialId, MaterialWriter, Opacity, PipelineId, ProducerDesc,
    ProducerId, ProducerUpdate, SceneCompute, SceneWriter, TransformGroupId,
};
use orr::{Renderer, Result};

use crate::Animation;
use crate::canvas::{Cell, Grid};
use crate::shaders::emit::{self, ClusterGpu, Root, VertexGpu};
use crate::solid::{Matter, Mesh, Solid};

/// The compute pipeline every [`Player`] records with, made once per renderer.
#[derive(Clone, Copy, Debug)]
pub struct PlayerKernel(PipelineId);

impl PlayerKernel {
    /// Makes the pipeline.
    pub fn new(renderer: &mut Renderer) -> Result<Self> {
        Ok(Self(renderer.compute_pipeline(
            &emit::MODULE,
            "main",
            SpecData::default(),
        )?))
    }
}

/// What layers are made of: a material that takes its color and opacity from the animation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Look(Made);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Made {
    Solid {
        opaque: MaterialId,
        translucent: MaterialId,
    },
    Glass(MaterialId),
}

impl Look {
    /// A look like `like`.
    ///
    /// The animation's color and opacity multiply its base color and opacity. One that transmits
    /// light ([`Material::transmission_weight`]) is glass: the animation's color multiplies its
    /// transmission color, as the color white light has after crossing the solid, and its opacity
    /// the specular weight, so that glass fading out stops bending light. The medium inside, where
    /// [`Material::transmission_depth`] is above 0, keeps `like`'s color alone.
    pub fn new(materials: &mut MaterialWriter<'_>, like: &Material) -> Result<Self> {
        let mut create = |m: &Material| {
            materials.create(&MaterialGpu::new(m, &[BoundTexture::NONE; slot::COUNT]))
        };
        let mut m = *like;
        if m.class() == SurfaceClass::Dielectric {
            m.textures[slot::TRANSMISSION_COLOR].vertex = 1;
            m.textures[slot::SPECULAR_WEIGHT].vertex = 4;
            return Ok(Self(Made::Glass(create(&m)?)));
        }
        m.textures[slot::BASE_COLOR].vertex = 1;
        let opaque = create(&m)?;
        m.textures[slot::OPACITY].vertex = 4;
        m.alpha_mode = Material::BLEND;
        let translucent = create(&m)?;
        Ok(Self(Made::Solid {
            opaque,
            translucent,
        }))
    }
}

/// Layers of one look.
#[derive(Clone, Debug)]
pub struct Part {
    /// The names of the animation's own layers it draws, not of those inside a precomposition;
    /// empty for those no other part names.
    pub layers: Vec<String>,
    /// What they are made of.
    pub look: Look,
    /// Two producers of the scene that nothing else sets: one for what is opaque and one for what
    /// isn't. Glass uses the first alone.
    pub producers: [ProducerId; 2],
}

/// What a [`Player`] draws and with what.
#[derive(Clone, Debug)]
pub struct PlayerDesc {
    /// Every layer that shows needs one. Where layers overlap, the topmost says what an area is
    /// made of.
    pub parts: Vec<Part>,
    /// Group and index of the transform that places the animation. Its middle is at the
    /// origin, x runs to its right, y up and z to its front.
    pub transform: (TransformGroupId, u32),
    /// From [`PlayerKernel::new`].
    pub kernel: PlayerKernel,
    /// Meters in one of the animation's units.
    pub scale: f64,
    /// How its outlines become solids.
    pub solid: Solid,
}

/// Most vertices and triangles of a cluster.
const CLUSTER: usize = 128;

/// One producer's clusters, and what it holds room for.
struct Body {
    producer: ProducerId,
    material: MaterialId,
    matter: Matter,
    vertices: Vec<VertexGpu>,
    /// Of `CLUSTER` corners or fewer, each with its cluster's own indices.
    triangles: Vec<u8>,
    /// Their `triangles` null, and the byte each starts at.
    clusters: Vec<(ClusterGpu, u64)>,
    max_vertices: u32,
    max_clusters: u32,
}

/// Plays an [`Animation`] in a scene as solid geometry.
///
/// In each frame that updates the scene, call [`Self::write`] before
/// [`orr::Frame::update_scenes`] and [`Self::record`] inside it.
pub struct Player {
    animation: Arc<Animation>,
    desc: PlayerDesc,
    grid: Grid,
    /// The animation's frame of the last write.
    shown: Option<f64>,
    /// Whether the bodies hold `shown` without motion.
    still: bool,
    bodies: Vec<Body>,
    /// Each layer's first body. A solid look's second holds what isn't opaque.
    first: Vec<usize>,
}

impl Player {
    /// A player that shows nothing yet. Panics if the solid's lengths aren't as
    /// [`Solid`] asks, a part names a layer the animation doesn't have, or a layer has no part.
    pub fn new(animation: Arc<Animation>, desc: PlayerDesc) -> Self {
        let Solid {
            depth,
            bevel,
            tolerance,
        } = desc.solid;
        let [w, h] = animation.size();
        assert!(
            depth > 0.0 && depth.is_finite() && tolerance > 0.0,
            "a solid needs a depth and a tolerance above 0"
        );
        assert!(
            (0.0..=0.5 * depth).contains(&bevel) && bevel.max(tolerance) <= w.max(h),
            "a bevel is at most half the depth and no larger than the animation"
        );
        let layers = &animation.document.comp.layers;
        let mut bodies = Vec::new();
        let mut starts = Vec::new();
        for part in &desc.parts {
            for name in &part.layers {
                assert!(
                    layers.iter().any(|l| l.name == *name),
                    "no layer is named {name:?}"
                );
            }
            starts.push(bodies.len());
            let made: &[_] = match part.look.0 {
                Made::Solid {
                    opaque,
                    translucent,
                } => &[(Matter::Opaque, opaque), (Matter::Translucent, translucent)],
                Made::Glass(material) => &[(Matter::Glass, material)],
            };
            let made = made.iter().zip(part.producers);
            bodies.extend(
                made.map(|(&(matter, material), producer)| Body::new(producer, material, matter)),
            );
        }
        let first = layers
            .iter()
            .map(|l| {
                let named = desc.parts.iter().position(|p| p.layers.contains(&l.name));
                let part = named.or_else(|| desc.parts.iter().position(|p| p.layers.is_empty()));
                starts[part.unwrap_or_else(|| panic!("layer {:?} has no part", l.name))]
            })
            .collect();
        let grid = Grid::new(animation.document.size);
        Self {
            animation,
            desc,
            grid,
            shown: None,
            still: false,
            bodies,
            first,
        }
    }

    /// The animation it plays.
    pub fn animation(&self) -> &Arc<Animation> {
        &self.animation
    }

    /// Makes the next [`Self::write`] show its frame without motion from the one before, as a
    /// jump in the animation does.
    pub fn cut(&mut self) {
        self.shown = None;
    }

    /// Builds the solids of the animation's `frame`, which may be between two whole ones, with
    /// their motion since the last write.
    pub fn write(&mut self, w: &mut SceneWriter<'_>, frame: f64) -> Result<()> {
        let then = self.shown.unwrap_or(frame);
        if !(self.still && self.shown == Some(frame)) {
            let canvas =
                self.animation
                    .document
                    .frame(frame, then, &self.grid, self.desc.solid.tolerance);
            let matters: Vec<Matter> = self.bodies.iter().map(|b| b.matter).collect();
            let body = |c: &Cell| {
                let first = self.first[c.layer];
                first + usize::from(matters[first] == Matter::Opaque && !c.paint.is_opaque())
            };
            let meshes = self.desc.solid.build(&canvas, &self.grid, &matters, &body);
            for (body, mesh) in self.bodies.iter_mut().zip(&meshes) {
                body.fill(mesh, self.desc.scale);
            }
            self.still = then == frame;
        }
        self.shown = Some(frame);
        for body in &mut self.bodies {
            let (vertices, clusters) = (body.vertices.len() as u32, body.clusters.len() as u32);
            if vertices <= body.max_vertices && clusters <= body.max_clusters {
                continue;
            }
            let max_vertices = vertices.next_power_of_two();
            let max_clusters = clusters.next_power_of_two();
            w.set_producer(
                body.producer,
                Some(&ProducerDesc {
                    max_clusters,
                    max_vertices,
                    max_direct_clusters: max_clusters,
                    update: ProducerUpdate::EveryFrame,
                    opacity: match body.matter {
                        Matter::Opaque => Opacity::Opaque,
                        Matter::Translucent => Opacity::Presence,
                        Matter::Glass => Opacity::Dielectric,
                    },
                    materials: &[body.material],
                    transform: self.desc.transform,
                    previous_positions: true,
                    vertex_colors: true,
                    ..ProducerDesc::default()
                }),
            )?;
            (body.max_vertices, body.max_clusters) = (max_vertices, max_clusters);
        }
        Ok(())
    }

    /// Records the kernel that hands the scene the solids of the last [`Self::write`].
    pub fn record(&self, c: &mut SceneCompute<'_, '_>) -> Result<()> {
        for body in &self.bodies {
            if body.clusters.is_empty() {
                continue;
            }
            let producer = c
                .producer_entry(body.producer)
                .expect("`write` sets the producers before the scene updates");
            let triangles = c.put_slice(&body.triangles)?;
            let clusters: Vec<ClusterGpu> = body
                .clusters
                .iter()
                .map(|&(cluster, first)| ClusterGpu {
                    triangles: triangles.offset(first),
                    ..cluster
                })
                .collect();
            let root = c.put_root(&Root {
                scene: c.root,
                vertices: c.put_slice(&body.vertices)?,
                clusters: c.put_slice(&clusters)?,
                producer,
                cluster_count: clusters.len() as u32,
            })?;
            let groups = (clusters.len() as u32).div_ceil(32);
            c.cmd
                .dispatch(c.pipeline(self.desc.kernel.0), root, [groups, 1, 1]);
        }
        Ok(())
    }

    /// Takes its producers out of the scene `w` writes.
    pub fn remove(self, w: &mut SceneWriter<'_>) -> Result<()> {
        for body in &self.bodies {
            if body.max_clusters > 0 {
                w.set_producer(body.producer, None)?;
            }
        }
        Ok(())
    }
}

impl Body {
    fn new(producer: ProducerId, material: MaterialId, matter: Matter) -> Self {
        Self {
            producer,
            material,
            matter,
            vertices: Vec::new(),
            triangles: Vec::new(),
            clusters: Vec::new(),
            max_vertices: 0,
            max_clusters: 0,
        }
    }

    /// Splits `mesh` into clusters, in meters.
    fn fill(&mut self, mesh: &Mesh, scale: f64) {
        self.vertices.clear();
        self.triangles.clear();
        self.clusters.clear();
        if mesh.indices.is_empty() {
            return;
        }
        let meters = |p: DVec3| (p * scale).as_vec3().to_array();
        let positions: Vec<[f32; 3]> = mesh.positions.iter().map(|&p| meters(p)).collect();
        let bytes = bytemuck::cast_slice(&positions);
        let adapter = VertexDataAdapter::new(bytes, size_of::<[f32; 3]>(), 0)
            .expect("a vertex is its position");
        let clusters = meshopt::build_meshlets(&mesh.indices, &adapter, CLUSTER, CLUSTER, 0.0);
        for c in clusters.iter() {
            let first_vertex = self.vertices.len() as u32;
            self.vertices.extend(c.vertices.iter().map(|&v| {
                let v = v as usize;
                let [r, g, b, a] = mesh.colors[v];
                let glass = self.matter == Matter::Glass;
                let linear = |signal| {
                    let color = orr_color::srgb_decode(signal);
                    // Light takes the tint at the face it enters by and again at the one it
                    // leaves by.
                    let v = if glass {
                        (1.0 - a + a * color).sqrt()
                    } else {
                        color
                    };
                    v as f32
                };
                let uv = mesh.uvs[v].as_vec2();
                VertexGpu {
                    position: positions[v],
                    u: uv.x,
                    previous: meters(mesh.previous[v]),
                    v: uv.y,
                    normal: mesh.normals[v].as_vec3().to_array(),
                    _pad0: 0,
                    color: [linear(r), linear(g), linear(b), a as f32],
                }
            }));
            let cluster = ClusterGpu {
                triangles: orr::gpu::GpuPtr::NULL,
                first_vertex,
                vertex_count: c.vertices.len() as u16,
                tri_count: (c.triangles.len() / 3) as u16,
            };
            self.clusters.push((cluster, self.triangles.len() as u64));
            self.triangles.extend_from_slice(c.triangles);
        }
    }
}
