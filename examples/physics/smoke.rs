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
    Opacity, PipelineId, ProducerId, SceneCompute, SceneWriter, TransformGroupDesc,
    TransparencyPass,
};
use orr_examples::field::{Heights, PARTICLE_VERTICES, Swarm, particle_triangles};
use orr_examples::linked::KERNELS;
use orr_examples::rec2020;
use orr_examples::shaders::fireflies;
use orr_examples::shaders::types::Meadow;

/// The producers that draw the smoke and the sparks.
const PRODUCERS: [ProducerId; 2] = [
    ProducerId(super::walker::FREE),
    ProducerId(super::walker::FREE + 1),
];
/// The middle of both on the ground, in x and z.
const CENTER: [f32; 2] = [0.3, 3.4];
const SWARMS: [Swarm; 2] = [
    Swarm {
        clusters: 24,
        center: CENTER,
        radius: 1.6,
        size: 0.16,
        opacity: Opacity::Smoke,
    },
    Swarm {
        clusters: 16,
        center: CENTER,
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
        emission_color: rec2020([1.0, 0.5, 0.15]).to_array(),
        // Brighter than the sunlit yard, as it takes to glow by day.
        emission_luminance: 100_000.0,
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
        let topology = [ClusterTopology {
            vertex_count: PARTICLE_VERTICES,
            triangles: &particle_triangles(),
        }];
        for ((swarm, material), id) in SWARMS.iter().zip(materials).zip(PRODUCERS) {
            let materials = [material];
            let desc = swarm.desc(&topology, &materials, (world, 0));
            w.set_producer(id, Some(&desc)).expect("particles");
        }
    }

    /// Records the kernel that puts the particles where they are `time` s after the start.
    pub(super) fn record(&mut self, c: &mut SceneCompute<'_, '_>, time: f32) {
        let ground = Meadow {
            ground: self.ground.raster(),
            ..Zeroable::zeroed()
        };
        let meadow = c.put(&ground).expect("the particles' ground");
        for (swarm, id) in SWARMS.iter().zip(PRODUCERS) {
            swarm.record(c, id, self.kernel, meadow, time, self.previous);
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
