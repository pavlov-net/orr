//! What the walker wears: cages from `examples/usd/clothes.usda` that Jolt simulates as cloth. The
//! cloth follows the skeleton loosely, and nothing but the numbers here says how loosely.

use orr::Renderer;
use orr::gpu::Device;
use orr::math::{Affine3, DAffine3, Vec2, Vec3};
use orr::pack::model::ModelInfo;
use orr::pack::names::ModelName;
use orr::pack::skeleton::SkeletonInfo;
use orr::pack::subd::SubdInfo;
use orr::pack::{Archive, AssetId, mesh};
use orr::scene::{MaterialId, MountId, ProducerId, SceneWriter};
use orr_examples::entry_head;
use orr_jolt::jolt::{self, Bend, SoftBodyConstraints, SoftBodySettings, SoftBodyVertex};
use orr_jolt::{Assembly, Simulation, SkinnedVertex, Step, skinned_mesh};

use super::{Cloth, Hung};

/// The name of the stage in the pack.
pub(super) const STAGE: &str = "clothes";

/// How far cloth can get from where the skeleton has it, in m: inward, toward the body, and in any
/// direction. Goes linearly from one height to the next.
struct Play {
    height: f32,
    inward: f32,
    any: f32,
}

const fn play(height: f32, inward: f32, any: f32) -> Play {
    Play {
        height,
        inward,
        any,
    }
}

/// The models of the stage, each with its play from the top down. The first row of each stays where
/// it is, at the collar and the waistband.
const GARMENTS: [(&str, &[Play]); 2] = [
    (
        "Trousers",
        &[
            play(1.0, 0.0, 0.0),
            play(0.95, 0.004, 0.004),
            play(0.84, 0.008, 0.012),
            play(0.7, 0.012, 0.03),
            play(0.45, 0.018, 0.07),
            play(0.1, 0.015, 0.1),
        ],
    ),
    (
        "Shirt",
        &[
            play(1.45, 0.0, 0.0),
            play(1.4, 0.004, 0.01),
            play(1.25, 0.01, 0.06),
            play(1.1, 0.025, 0.12),
            play(0.98, 0.012, 0.16),
            play(0.86, 0.004, 0.2),
        ],
    ),
];

/// The first of the producers that draw them.
const FIRST: u32 = 1;
/// The first producer after those.
pub(super) const FREE: u32 = FIRST + GARMENTS.len() as u32;
/// kg/m2
const WEIGHT: f32 = 0.2;
/// Solver iterations.
const ITERATIONS: u32 = 12;
/// 1/s, for the drag of the air.
const DAMPING: f32 = 1.0;

/// The clothes of one character.
pub(super) struct Clothes {
    garments: [Cloth; GARMENTS.len()],
    worn: Vec<Hung>,
}

/// What `plays` give inward and in any direction at `height`.
fn at_height(plays: &[Play], height: f32) -> [f32; 2] {
    let of = |play: &Play| Vec2::new(play.inward, play.any);
    let at = plays.array_windows().fold(of(&plays[0]), |at, [a, b]| {
        let t = (a.height - height) / (a.height - b.height);
        at.lerp(of(b), t.clamp(0.0, 1.0))
    });
    at.to_array()
}

/// The triangles of the faces of `cage`, whose points are at `points`.
fn triangles(cage: &SubdInfo, points: &[Vec3]) -> Vec<[u32; 3]> {
    let faces = 0..cage.cage_faces.len() as u32 - 1;
    let triangles = faces.map(|face| cage.face_points(face)).flat_map(|face| {
        let apart = |a: usize, b: usize| {
            points[face[a] as usize].distance_squared(points[face[b] as usize])
        };
        // Quads are split along the shorter diagonal.
        let start = usize::from(face.len() == 4 && apart(1, 3) < apart(0, 2));
        let corner = move |i: usize| face[(start + i) % face.len()];
        (1..face.len() - 1).map(move |i| [corner(0), corner(i), corner(i + 1)])
    });
    triangles.collect()
}

impl Clothes {
    pub(super) fn new(
        gpu: &Device,
        renderer: &Renderer,
        mount: MountId,
        archive: &Archive,
    ) -> Self {
        let garments = GARMENTS.map(|(garment, plays)| {
            let name = ModelName::source(garment);
            let read = |id| entry_head(archive, id).expect("a cooked garment");
            let model = read(AssetId::from_name(&name.entry(STAGE)));
            let model = ModelInfo::parse(&model).expect("a garment");
            let cage = SubdInfo::parse(&read(model.header.subd)).expect("a garment's cage");
            let skeleton = renderer.skeleton_info(mount, model.header.skeleton);
            let skeleton = skeleton.expect("a garment's skeleton");

            let points = cage.points.iter().map(|&at| Vec3::from(at));
            let points = points.collect::<Vec<_>>();
            let triangles = triangles(&cage, &points);
            let area = triangles.iter().map(|t| {
                let [a, b, c] = t.map(|corner| points[corner as usize]);
                0.5 * (b - a).cross(c - a).length()
            });
            let inverse_mass = points.len() as f32 / (WEIGHT * area.sum::<f32>());
            let vertices = points.iter();
            let vertices = vertices.map(|&at| SoftBodyVertex::new(at, inverse_mass));
            let vertices = vertices.collect::<Vec<_>>();
            let skin = points.iter().zip(&cage.skin);
            let skin = skin.map(|(at, influence)| {
                let [inward, any] = at_height(plays, at.y + skeleton.origin.y as f32);
                SkinnedVertex {
                    joints: std::array::from_fn(|i| {
                        let weight = mesh::unorm16(influence.weights[i]);
                        (influence.joints[i].into(), weight)
                    }),
                    max_distance: any,
                    backstop: Some(inward),
                }
            });
            // Stiffer cloth can't fold as far as a bent limb needs it to, and trembles there.
            let constraints = SoftBodyConstraints {
                stretch_compliance: 0.01,
                shear_compliance: 0.1,
                bend: Bend::Distance(1.0),
                volumes: &[],
            };
            let mesh = skinned_mesh(
                &vertices,
                &triangles,
                constraints,
                &skeleton.inverse_binds,
                &skin.collect::<Vec<_>>(),
            );

            let mesh = mesh.expect("a garment");
            // The first values of the cage are its uvs, which the stage has at the points.
            let uvs = cage.values.iter().map(|&[u, v, ..]| Vec2::new(u, v));
            let uvs = uvs.take(points.len()).collect::<Vec<_>>();
            let material = renderer.material(mount, model.materials[0]);
            let material = material.expect("a garment's material");
            Cloth::new(gpu, mesh, &vertices, &uvs, &triangles, material)
        });
        Self {
            garments,
            worn: Vec::new(),
        }
    }

    /// What the trousers are made of.
    pub(super) fn material(&self) -> MaterialId {
        self.garments[0].material
    }

    /// Takes them off and puts new ones on `wearer`, given with its skeleton, whose joints are at
    /// `pose` in the space at `placement`.
    pub(super) fn put_on(
        &mut self,
        w: &mut SceneWriter<'_>,
        simulation: &mut Simulation,
        (wearer, skeleton, skeleton_info): (&Assembly, AssetId, &SkeletonInfo),
        placement: DAffine3,
        pose: &[Affine3],
    ) {
        for garment in self.worn.drain(..) {
            garment.take_down(w, simulation);
        }
        for (garment, producer) in self.garments.iter().zip(FIRST..) {
            let settings = SoftBodySettings {
                iterations: ITERATIONS,
                linear_damping: DAMPING,
                ..SoftBodySettings::new([0.0; 3])
            };
            let body = simulation.world().add_soft_body(&garment.mesh, settings);
            let body = body.expect("a garment's body");
            simulation.wear(&body, wearer, skeleton, skeleton_info);
            let placed = simulation.place_skinned(&body, placement, pose);
            placed.expect("a garment's body");
            let shown = garment.show(w, simulation, body, ProducerId(producer));
            self.worn.push(shown);
        }
    }

    /// Has them follow the wearer, whose joints get to `pose` during `step`.
    pub(super) fn step(
        &self,
        step: &mut Step<'_>,
        placement: DAffine3,
        pose: &[Affine3],
    ) -> Result<(), jolt::Error> {
        let mut worn = self.worn.iter();
        worn.try_for_each(|garment| step.skin(&garment.body, placement, pose))
    }
}
