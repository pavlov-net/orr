//! The people who walk through the places: the character of the physics example,
//! `examples/usd/walker.usda`, in clothes of several colors that follow its skin.

use std::f32::consts::PI;

use orr::Renderer;
use orr::gpu::Device;
use orr::math::{Affine3, DVec3, Quat, Vec3};
use orr::pack::AssetId;
use orr::pack::names::ModelName;
use orr::scene::{
    GroomDesc, GroomPose, InstanceFlags, ModelId, MountId, ProducerId, SceneCompute, SceneId,
    SceneWriter, SkeletonRef,
};
use orr_animation::{
    ClipId, ClipSource, PieceDesc, PoolDesc, PoseArrays, PoseKernels, PoseMut, Rig, Sample,
    SkinnedPool, SlotId, joint_remap, solve_two_bone,
};
use orr_cook::{AssetSpec, MaterialPatch, Source, UsdSettings};
use orr_examples::rec2020;

/// m/s, at which the feet of the clip move back while they are on the ground.
const STROLL_SPEED: f32 = 0.925;
/// The stage with the body and hair, its skeletal root and its clip.
const BODY: &str = "walker";
const ROOT: &str = "Walker";
const WALK: &str = "Walk";
/// The skeletal roots of `examples/usd/clothes.usda`.
const GARMENTS: [&str; 2] = ["Shirt", "Trousers"];
/// Linear Rec.709 colors of each outfit's [`GARMENTS`].
pub(super) const OUTFITS: [[[f32; 3]; 2]; 5] = [
    [[0.56, 0.174, 0.067], [0.067, 0.134, 0.295]],
    [[0.08, 0.13, 0.17], [0.09, 0.08, 0.07]],
    [[0.62, 0.55, 0.42], [0.12, 0.07, 0.04]],
    [[0.05, 0.22, 0.13], [0.3, 0.26, 0.2]],
    [[0.5, 0.33, 0.05], [0.03, 0.035, 0.05]],
];
/// m from the elbow along the lower arm to the middle of the hand.
const HAND: f32 = 0.33;

/// A walk around and around: along a straight line, half a circle, and back beside it.
#[derive(Clone, Copy)]
pub(super) struct Stroll {
    pub(super) middle: Vec3,
    /// m, half the length of its straight parts.
    pub(super) half: f32,
    /// m, of its half circles.
    pub(super) radius: f32,
    /// m along it at first, from where it starts toward -z.
    pub(super) start: f32,
    /// Radians that the whole walk is turned by from +z toward +x.
    pub(super) turn: f32,
}

impl Stroll {
    /// Where who walks it is at `t` s, facing ahead: at the origin they face +z.
    pub(super) fn place(&self, t: f32) -> Affine3 {
        let (straight, r) = (2.0 * self.half, self.radius);
        let bend = PI * r;
        let along = (self.start + STROLL_SPEED * t).rem_euclid(2.0 * (straight + bend));
        // The way back is the way there, turned by half a circle.
        let (back, along) = if along < straight + bend {
            (0.0, along)
        } else {
            (PI, along - straight - bend)
        };
        let angle = (along - straight).max(0.0) / r;
        let z = self.half - along.min(straight) - r * angle.sin();
        let place = Affine3::from_rotation_translation(
            Quat::from_rotation_y(PI + angle),
            Vec3::new(r * angle.cos(), 0.0, z),
        );
        Affine3::from_translation(self.middle) * Affine3::from_rotation_y(self.turn + back) * place
    }
}

/// Somebody who walks.
pub(super) struct Person {
    /// Which of the [`OUTFITS`] they wear.
    pub(super) outfit: usize,
    pub(super) stroll: Stroll,
    /// Where they hold their right hand, from where they stand and facing +z.
    pub(super) hand: Option<Vec3>,
}

/// The assets of `people`.
pub(super) fn assets(people: &[Person]) -> Vec<AssetSpec> {
    // Bazel's CARGO_MANIFEST_DIR is relative.
    let root = test_util::dirs::workspace().unwrap_or_default();
    let folder = root.join(env!("CARGO_MANIFEST_DIR")).join("usd");
    let stage = |name: String, file: &str, material_overrides| AssetSpec {
        name,
        source: Source::Usd {
            path: folder.join(file),
            settings: UsdSettings {
                material_overrides,
                ..UsdSettings::default()
            },
        },
    };
    let worn = (0..OUTFITS.len()).filter(|&k| people.iter().any(|p| p.outfit == k));
    let clothes = worn.map(|k| {
        let dyes = GARMENTS.iter().zip(OUTFITS[k]).map(|(garment, color)| {
            let patch = MaterialPatch {
                base_color: Some(rec2020(color).to_array()),
                fuzz_color: Some(rec2020(color.map(f32::sqrt)).to_array()),
                ..MaterialPatch::default()
            };
            ((*garment).to_owned(), patch)
        });
        stage(clothes(k), "clothes.usda", dyes.collect())
    });
    let body = stage(BODY.to_owned(), "walker.usda", Vec::new());
    std::iter::once(body).chain(clothes).collect()
}

/// The name of outfit `k` in the pack.
fn clothes(k: usize) -> String {
    format!("clothes-{k}")
}

/// What the renderer has of a character.
pub(super) struct Cast {
    rig: Rig,
    walk: ClipId,
    body: PieceDesc<'static>,
    /// Sections of its groom.
    grooms: u32,
    /// The models and skeletons of each outfit that somebody wears.
    outfits: [Option<[(ModelId, SkeletonRef); 2]>; OUTFITS.len()],
    /// Which joint of the rig poses each joint of the clothes.
    remap: Vec<u16>,
    kernels: PoseKernels,
}

impl Cast {
    pub(super) fn load(renderer: &mut Renderer, mount: MountId, people: &[Person]) -> Self {
        let kernels = PoseKernels::new(renderer).expect("pose kernels");
        let find = |root: &str, stage: &str| {
            let model = AssetId::from_name(&ModelName::source(root).entry(stage));
            let model = renderer.model(mount, model).expect("a character's model");
            let skeleton = renderer.model_skeleton(model).expect("a character's model");
            let skeleton = skeleton.expect("a character's skeleton");
            let info = renderer.skeleton_info(mount, skeleton);
            let skeleton = renderer.skeleton(mount, skeleton).expect("on the GPU");
            (model, skeleton, info.expect("a character's skeleton"))
        };
        let (model, skeleton, info) = find(ROOT, BODY);
        let walk = AssetId::from_name(&ModelName::source(ROOT).clip(BODY, WALK));
        let mut remap = Vec::new();
        let outfits = std::array::from_fn(|k| {
            people.iter().any(|p| p.outfit == k).then(|| {
                GARMENTS.map(|garment| {
                    let (model, skeleton, joints) = find(garment, &clothes(k));
                    remap = joint_remap(&info, &joints).expect("the character's joints");
                    (model, skeleton)
                })
            })
        });
        let mut rig = Rig::new(info);
        let walk = rig.add_clip(ClipSource {
            cpu: Some(renderer.decode_clip(mount, walk).expect("the walk")),
            gpu: None,
        });
        let grooms = renderer.groom_sections(model).expect("its hair").len() as u32;
        Self {
            rig,
            walk,
            body: piece(model, skeleton, None),
            grooms,
            outfits,
            remap,
            kernels,
        }
    }
}

fn piece(model: ModelId, skeleton: SkeletonRef, remap: Option<&[u16]>) -> PieceDesc<'_> {
    PieceDesc {
        model,
        skeleton,
        remap,
        material_set: None,
        flags: InstanceFlags::RASTER | InstanceFlags::RAY,
        rt_range: f32::INFINITY,
    }
}

/// One of the people in the scene.
struct Walker {
    person: Person,
    pool: SkinnedPool,
    slot: SlotId,
}

/// Everybody in the scene.
pub(super) struct Crowd {
    cast: Cast,
    poses: PoseArrays,
    walkers: Vec<Walker>,
}

impl Crowd {
    /// Puts `people` in the scene that `w` writes, with their hair in its producers from the first
    /// on.
    pub(super) fn new(
        gpu: &Device,
        w: &mut SceneWriter<'_>,
        scene: SceneId,
        cast: Cast,
        people: Vec<Person>,
    ) -> Self {
        let mut hair = (0..).map(ProducerId);
        let walkers = people.into_iter().map(|person| {
            let worn = cast.outfits[person.outfit].expect("clothes");
            let [shirt, trousers] =
                worn.map(|(model, skeleton)| piece(model, skeleton, Some(&cast.remap)));
            let desc = PoolDesc {
                scene,
                rig: &cast.rig,
                skeleton: cast.body.skeleton,
                pieces: &[cast.body, shirt, trousers],
                capacity: 1,
                anchor: DVec3::ZERO,
            };
            let mut pool = SkinnedPool::new(gpu, w, &desc).expect("a character's pool");
            let slot = pool.alloc().expect("a free pool");
            for (section, id) in (0..cast.grooms).zip(&mut hair) {
                let strands = GroomDesc {
                    model: cast.body.model,
                    section,
                    transform: (pool.placements(), 0),
                    // The body is the first piece.
                    pose: GroomPose::Palette(pool.palette(), 0),
                    ..GroomDesc::default()
                };
                w.set_groom(id, Some(&strands)).expect("a character's hair");
            }
            Walker { person, pool, slot }
        });
        let walkers = walkers.collect();
        Self {
            poses: PoseArrays::new(cast.rig.joint_count(), 1),
            cast,
            walkers,
        }
    }

    /// Takes everybody to where they are at `t` s.
    pub(super) fn write(&mut self, w: &mut SceneWriter<'_>, t: f32) {
        let rig = &self.cast.rig;
        for Walker { person, pool, slot } in &mut self.walkers {
            let steps = person.stroll.start / STROLL_SPEED + t;
            let sample = Sample {
                clip: self.cast.walk,
                time: steps.rem_euclid(rig.duration(self.cast.walk)),
                weight: 1.0,
            };
            self.poses.sample(rig, 0, &[sample]);
            let mut pose = self.poses.pose_mut(0);
            pose.update_model(rig);
            if let Some(hand) = person.hand {
                reach(&mut pose, rig, hand - rig.origin());
            }
            pool.pose_cpu(*slot, pose.model());
            let place = person.stroll.place(t);
            let position = place.translation.as_dvec3();
            pool.set_transform(*slot, position, place.matrix3);
            pool.write(w).expect("a character's place");
        }
    }

    /// Records the kernels that pose them.
    pub(super) fn record(&mut self, c: &mut SceneCompute<'_, '_>) {
        for walker in &mut self.walkers {
            let posed = walker.pool.record(c, &self.cast.kernels);
            posed.expect("a character's pose");
        }
    }
}

/// Bends the right arm of `pose` until its hand is at `target`.
fn reach(pose: &mut PoseMut<'_>, rig: &Rig, target: Vec3) {
    let [shoulder, elbow] = ["RightUpperArm", "RightForearm"].map(|joint| {
        let joint = rig.skeleton().find(joint);
        joint.expect("an arm")
    });
    // The arm runs along -x of its joints.
    let hand = pose.model()[elbow].transform_point3(-HAND * Vec3::X);
    let arm = [pose.position(shoulder), pose.position(elbow), hand];
    // The elbow stays low and a little out.
    let out = Vec3::new(-0.4, -1.0, -0.2);
    if let Some(bent) = solve_two_bone(arm, target, out, 0.02) {
        pose.rotate_joint(rig, shoulder, bent.root);
        pose.rotate_joint(rig, elbow, bent.middle);
    }
}
