//! Smoke and sparks around the walker. A kernel moves both, as clusters of small octahedra. The
//! smoke dims and scatters light as part of the air, and the sparks are drawn over the traced view.

use bytemuck::Zeroable;
use orr::Renderer;
use orr::gpu::{Device, GpuPtr, Hazards, SpecData, Stages};
use orr::lighting::{ParticleDraw, ParticleLighting};
use orr::math::{Affine3, DVec3};
use orr::pack::material::{Material, slot};
use orr::scene::{
    BoundTexture, ClusterTopology, GroupKind, GroupWriter, MaterialGpu, MaterialId, MaterialWriter,
    Opacity, PipelineId, ProducerDesc, ProducerId, ProducerUpdate, SceneCompute, SceneWriter,
    TransformGroupDesc, TransparencyPass,
};
use orr_examples::field::Heights;
use orr_examples::linked::KERNELS;
use orr_examples::rec2020;
use orr_examples::shaders::fireflies;
use orr_examples::shaders::types::Meadow;
use orr_examples::vegetation::{PARTICLES_PER_CLUSTER, octahedra_triangles};

/// The middle of both on the ground, in x and z.
const CENTER: [f32; 2] = [0.3, 3.4];
/// The producers that draw them, after those of the cloth, the clothes and the hair.
const FIRST: u32 = super::clothes::FREE + 2;

/// Particles of one kind.
struct Swarm {
    clusters: u32,
    /// m around the middle that their paths start in.
    radius: f32,
    /// m from the center of each to its tips.
    size: f32,
    opacity: Opacity,
}

const SWARMS: [Swarm; 2] = [
    Swarm {
        clusters: 24,
        radius: 1.6,
        size: 0.16,
        opacity: Opacity::Smoke,
    },
    Swarm {
        clusters: 16,
        radius: 2.5,
        size: 0.012,
        opacity: Opacity::Particle,
    },
];

/// What each of them is made of.
fn materials() -> [Material; SWARMS.len()] {
    let smoke = Material {
        base_color: [0.8; 3],
        alpha_mode: Material::BLEND,
        geometry_opacity: 0.12,
        ..Material::default()
    };
    let spark = Material {
        base_color: [0.1; 3],
        emission_color: rec2020([1.0, 0.8, 0.35]).to_array(),
        emission_luminance: 4000.0,
        ..Material::default()
    };
    [smoke, spark]
}

pub(super) struct Smoke {
    kernel: PipelineId,
    draw: ParticleDraw,
    /// What the particles float over.
    ground: Heights,
    /// The time of the last frame in s.
    previous: f32,
}

impl Smoke {
    pub(super) fn new(gpu: &Device, renderer: &mut Renderer) -> Self {
        let kernel = renderer.compute_pipeline(&fireflies::MODULE, "main", SpecData::default());
        let ground = Heights::new(gpu, 2, 100.0, [-50.0; 2], |_, _| 0.0);
        Self {
            kernel: kernel.expect("the particles' kernel"),
            draw: ParticleDraw::new(gpu, &KERNELS).expect("the particles' draw"),
            ground: ground.expect("flat ground"),
            previous: 0.0,
        }
    }

    pub(super) fn materials(writer: &mut MaterialWriter<'_>) -> [MaterialId; SWARMS.len()] {
        materials().map(|material| {
            let material = MaterialGpu::new(&material, &[BoundTexture::NONE; slot::COUNT]);
            writer.create(&material).expect("a material")
        })
    }

    /// Adds the particles to the scene.
    pub(super) fn show(w: &mut SceneWriter<'_>, materials: [MaterialId; SWARMS.len()]) {
        let world = w.create_transform_group(&TransformGroupDesc {
            count: 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        });
        let world = world.expect("a transform group");
        w.transforms(world, 0, 1).expect("transforms")[0] = Affine3::IDENTITY.into();
        let triangles = octahedra_triangles();
        let topology = ClusterTopology {
            vertex_count: 6 * PARTICLES_PER_CLUSTER,
            triangles: &triangles,
        };
        for ((swarm, material), producer) in SWARMS.iter().zip(materials).zip(FIRST..) {
            let desc = ProducerDesc {
                max_clusters: swarm.clusters,
                max_vertices: swarm.clusters * topology.vertex_count,
                update: ProducerUpdate::EveryFrame,
                topologies: &[topology],
                materials: &[material],
                transform: (world, 0),
                opacity: swarm.opacity,
                previous_positions: true,
                ..ProducerDesc::default()
            };
            w.set_producer(ProducerId(producer), Some(&desc))
                .expect("particles");
        }
    }

    /// Records the kernel that puts the particles where they are `time` s after the start.
    pub(super) fn record(&mut self, c: &mut SceneCompute<'_, '_>, time: f32) {
        let ground = Meadow {
            ground: self.ground.raster(),
            ..Zeroable::zeroed()
        };
        let meadow = c.put(&ground).expect("the particles' ground");
        for (swarm, producer) in SWARMS.iter().zip(FIRST..) {
            let producer = c.producer_entry(ProducerId(producer));
            let root = c.put_root(&fireflies::Root {
                scene: c.root,
                meadow,
                producer: producer.expect("particles"),
                clusters: swarm.clusters,
                center_x: CENTER[0],
                center_z: CENTER[1],
                radius: swarm.radius,
                size: swarm.size,
                time,
                previous_time: self.previous,
            });
            let groups = [swarm.clusters.div_ceil(64), 1, 1];
            let pipeline = c.pipeline(self.kernel);
            c.cmd
                .dispatch(pipeline, root.expect("the particles' root"), groups);
        }
        c.cmd
            .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        self.previous = time;
    }

    /// Draws the sparks, which aren't part of the air.
    pub(super) fn draw(
        &self,
        pass: &mut TransparencyPass<'_, '_>,
        lighting: GpuPtr<ParticleLighting>,
    ) {
        self.draw.record(pass, lighting).expect("particles");
    }
}
