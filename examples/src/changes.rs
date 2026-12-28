//! What a recorded run changes while it runs (`orr::record`): lights by how bright they are, the
//! sun by where it stands, and things that move through a scene: a white, a mirror and a glass ball,
//! and a box with a pair of lamps.

use orr::Renderer;
use orr::math::{Affine3, DVec3, Quat, Vec3};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::record::moment;
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, LightId, ModelId, PackSource,
    SceneWriter, Shaping, TransformGroupDesc, TransformGroupId,
};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};

use crate::mesh::MeshBuilder;
use crate::mount_at;

const NAMES: [&str; 4] = ["mover-white", "mover-mirror", "mover-glass", "mover-box"];

/// `light` with `scale` times its light.
pub fn scaled(light: &Light, scale: f32) -> Light {
    let mut light = *light;
    match &mut light {
        Light::Directional(l) => l.illuminance *= scale,
        Light::Sphere { intensity, .. } => *intensity *= scale,
        Light::Rect { luminance, .. } => *luminance *= scale,
        #[allow(unreachable_patterns)]
        _ => panic!("no scale for {light:?}"),
    }
    light
}

/// What the lights that `what` names are multiplied by now; 1 without a script.
pub fn level(what: &str) -> f32 {
    moment().filter(|m| m.what == what).map_or(1.0, |m| m.light)
}

/// Seconds at which things that `carried` moves stop and go on, as in someone's hands.
const STANDS: [f64; 2] = [0.5, 2.0];

/// How long the things that `what` names have moved, of which `objects` are all; none without a
/// script, which leaves the program its own clock, unless `ORR_REC_TIME` holds that of the waves.
pub fn seconds(what: &str) -> Option<f64> {
    let all = |m: &str| m == what || m == "objects" && matches!(what, "glass" | "waves");
    moment()
        .map(|m| match m.what {
            "carried" if what == "glass" => {
                m.seconds.min(STANDS[0]) + (m.seconds - STANDS[1]).max(0.0)
            }
            "small" if what == "glass" => m.seconds,
            asked if all(asked) => m.seconds,
            _ => 0.0,
        })
        .or_else(|| {
            let held = (what == "waves").then(|| std::env::var("ORR_REC_TIME").ok())??;
            Some(held.parse().expect("seconds"))
        })
}

/// How one thing moves: from where, how fast, and its size.
#[derive(Clone, Copy, Debug)]
pub struct Path {
    pub from: Vec3,
    /// Meters per second.
    pub velocity: Vec3,
    /// Radius of a ball, half the length of the box.
    pub size: f32,
}

/// Things that move while a script moves `objects`, `glass`, `carried` or, a third as large,
/// `small`; there in every run of such a script,
/// still or not.
pub struct Movers {
    models: Vec<(ModelId, Path)>,
    group: Option<TransformGroupId>,
    /// The box's lamps, and candela of each.
    lamps: Vec<LightId>,
    candela: f32,
}

impl Movers {
    /// The white, the mirror and the glass ball and the box, each where given. Before the scene's
    /// own pack mounts. The box's lamps have `candela`.
    pub fn load(renderer: &mut Renderer, paths: [Option<Path>; 4], candela: f32) -> Self {
        let mut models = Vec::new();
        if moment().is_some_and(|m| matches!(m.what, "objects" | "glass" | "carried" | "small")) {
            let (mount, _) = mount_at(renderer, PackSource::Memory(cook()), 0);
            for (name, path) in NAMES.iter().zip(paths) {
                let model = renderer
                    .model(mount, AssetId::from_name(name))
                    .expect("a mover");
                models.extend(path.map(|p| {
                    let small = moment().is_some_and(|m| m.what == "small");
                    let size = if small { p.size / 3.0 } else { p.size };
                    // It stays on the floor, at a height of 0.
                    let from = p.from - Vec3::Y * (p.size - size);
                    (model, Path { from, size, ..p })
                }));
            }
        }
        let lamps = if paths[3].is_some() { candela } else { 0.0 };
        Self {
            models,
            group: None,
            lamps: Vec::new(),
            candela: lamps,
        }
    }

    /// Puts everything where it is now; the first call adds it to the scene.
    pub fn update(&mut self, w: &mut SceneWriter<'_>) {
        if self.models.is_empty() {
            return;
        }
        let count = self.models.len() as u32;
        let new = self.group.is_none();
        let group = *self.group.get_or_insert_with(|| {
            w.create_transform_group(&TransformGroupDesc {
                count,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("movers")
        });
        let t = seconds("glass").unwrap_or(0.0) as f32;
        let places: Vec<Affine3> = self
            .models
            .iter()
            .map(|(_, p)| {
                let turn =
                    Quat::from_rotation_arc(Vec3::X, p.velocity.try_normalize().unwrap_or(Vec3::X));
                Affine3::from_scale_rotation_translation(
                    Vec3::splat(p.size),
                    turn,
                    p.from + p.velocity * t,
                )
            })
            .collect();
        let out = w.transforms(group, 0, count).expect("movers");
        for (to, place) in out.iter_mut().zip(&places) {
            *to = (*place).into();
        }
        if new {
            for (i, &(model, _)) in self.models.iter().enumerate() {
                w.add_instances(&InstancesDesc {
                    model,
                    copies: 1,
                    transforms: group,
                    first: i as u32,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: 1000.0,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .expect("movers");
            }
        }
        if self.candela == 0.0 {
            return;
        }
        let place = places.last().expect("the box");
        let size = self.models.last().expect("the box").1.size;
        for (i, side) in [-0.3, 0.3].into_iter().enumerate() {
            let light = Light::Sphere {
                position: place
                    .transform_point3(Vec3::new(1.04, 0.35, side))
                    .as_dvec3(),
                radius: 0.03 * size,
                intensity: crate::rec2020([1.0, 0.95, 0.85]) * self.candela,
                shaping: Some(Shaping {
                    axis: place
                        .transform_vector3(Vec3::new(1.0, -0.08, 0.0))
                        .normalize(),
                    cone_angle: 0.45,
                    cone_softness: 0.4,
                    focus: 0.0,
                    focus_tint: Vec3::ZERO,
                }),
                shadows: true,
            };
            match self.lamps.get(i) {
                Some(&id) => w.set_light(id, &light).expect("a lamp"),
                None => self.lamps.push(w.add_light(&light).expect("a lamp")),
            }
        }
    }
}

fn cook() -> std::sync::Arc<[u8]> {
    let white = Material {
        base_color: [0.7; 3],
        specular_roughness: 0.5,
        ..Material::default()
    };
    let mirror = Material {
        base_color: [0.95; 3],
        metalness: 1.0,
        specular_roughness: 0.05,
        ..Material::default()
    };
    let glass = Material {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Material::default()
    };
    let paint = Material {
        base_color: crate::rec2020([0.6, 0.05, 0.04]).to_array(),
        specular_roughness: 0.25,
        ..Material::default()
    };
    let ball = || {
        let mut m = MeshBuilder::default();
        m.sphere(0, Vec3::ZERO, 1.0, 64);
        m.finish()
    };
    let mut body = MeshBuilder::default();
    body.cuboid(0, Vec3::new(-1.0, 0.1, -0.45), Vec3::new(1.0, 0.5, 0.45), 4);
    body.cuboid(0, Vec3::new(-0.6, 0.5, -0.4), Vec3::new(0.4, 0.8, 0.4), 4);
    let meshes = [ball(), ball(), ball(), body.finish()];
    let assets = NAMES
        .iter()
        .zip(meshes)
        .zip([white, mirror, glass, paint])
        .map(|((name, mesh), material)| AssetSpec {
            name: (*name).into(),
            source: Source::Mesh {
                mesh,
                materials: vec![material],
                settings: MeshSettings::default(),
            },
        });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets.collect())],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}
