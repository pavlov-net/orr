//! What moves through a [`region`](crate::region): models that follow a recorded motion, and smoke
//! played from a sequence of cooked volumes, which may travel with one of the models.
//!
//! A motion is a JSON file with its origin, its rate and its instances, which names a file of
//! little-endian `f64`s: for each instance, for each sample, its placement as three rows of four numbers, from the
//! model's space to the motion's. The motion's space has x east, y up and z south about its origin
//! on the region's map.

use std::path::{Path, PathBuf};

use orr::Renderer;
use orr::math::{Affine3, DAffine3, DMat3, DQuat, DVec3, Vec3};
use orr::pack::{AssetId, names};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, LightId, MediumProxy,
    MediumProxyId, ModelId, MountId, PackSource, SceneWriter, Shaping, TransformGroupDesc,
    TransformGroupId, VolumeRef,
};
use serde::Deserialize;

use crate::region::Region;
use crate::remote;

/// Models of a pack that move, as a region's description gives them.
#[derive(Clone, Deserialize)]
pub struct Description {
    /// Their pack, in the region's directory or at a URL.
    pub pack: String,
    /// Their motion's file there.
    pub motion: PathBuf,
    /// Lamps that travel with them.
    #[serde(default)]
    pub lamps: Vec<Lamp>,
}

/// A lamp on a moving model, which shines ahead in a cone.
#[derive(Clone, Deserialize)]
pub struct Lamp {
    /// The instance whose space the lamp is in.
    pub on: String,
    pub position: [f64; 3],
    /// The way it shines there.
    pub toward: [f64; 3],
    /// Along its axis, cd, linear Rec.2020.
    pub intensity: [f32; 3],
    /// Degrees off the axis past which it is dark.
    pub cone: f32,
    /// How narrow its beam is, as [`Shaping::focus`].
    pub focus: f32,
}

/// A sequence of volumes, as a region's description gives it. Its volumes are the pack's assets
/// `prefix` followed by the frame's number, from 1, in four digits.
#[derive(Clone, Deserialize)]
pub struct Smoke {
    /// Their pack, in the region's directory or at a URL.
    pub pack: String,
    pub prefix: String,
    /// The grid that holds its density.
    pub grid: String,
    pub frames: u32,
    /// Frames a second.
    pub rate: f64,
    /// The motion, by its place in the description, and the instance there whose space the volumes
    /// are in.
    pub follows: (usize, String),
    /// The air's velocity in that space, m/s, which carries a frame along until the next.
    #[serde(default)]
    pub air: [f64; 3],
    /// Extinction for each unit of density, 1/m.
    pub extinction: f32,
    /// Scattering over extinction, linear Rec.2020.
    pub albedo: [f32; 3],
    /// Henyey-Greenstein anisotropy.
    pub anisotropy: f32,
}

#[derive(Deserialize)]
struct Header {
    /// The origin's easting, northing and height above the sea, m.
    origin: [f64; 3],
    /// Samples a second.
    rate: f64,
    samples: usize,
    /// The model each instance shows, by its asset's name.
    models: Vec<String>,
    /// The instances' names.
    instances: Vec<String>,
    data: PathBuf,
}

/// A recorded motion.
struct Motion {
    header: Header,
    placements: Vec<DAffine3>,
}

impl Motion {
    fn read(dir: &Path, file: &Path) -> Self {
        let path = dir.join(file);
        let text = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let header: Header =
            serde_json::from_slice(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        assert_eq!(header.models.len(), header.instances.len(), "a model each");
        let path = path.with_file_name(&header.data);
        let bytes = std::fs::read(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        let (values, rest) = bytes.as_chunks::<8>();
        assert!(rest.is_empty(), "{}: whole numbers", path.display());
        let values: Vec<f64> = values.iter().map(|b| f64::from_le_bytes(*b)).collect();
        let (rows, rest) = values.as_chunks::<12>();
        assert!(rest.is_empty(), "{}: whole placements", path.display());
        assert_eq!(
            rows.len(),
            header.instances.len() * header.samples,
            "{}: a placement for each sample",
            path.display()
        );
        let placements = rows.iter().map(|m| {
            let column = |c: usize| DVec3::new(m[c], m[4 + c], m[8 + c]);
            DAffine3 {
                matrix3: DMat3::from_cols(column(0), column(1), column(2)),
                translation: column(3),
            }
        });
        Self {
            placements: placements.collect(),
            header,
        }
    }

    /// Instance `i`'s placement at `seconds`, held at the motion's ends.
    fn at(&self, i: usize, seconds: f64) -> DAffine3 {
        let samples = &self.placements[i * self.header.samples..][..self.header.samples];
        let at = (seconds * self.header.rate).clamp(0.0, (samples.len() - 1) as f64);
        let k = at as usize;
        let (a, b) = (samples[k], samples[(k + 1).min(samples.len() - 1)]);
        let u = at - k as f64;
        let turn = |m: &DAffine3| DQuat::from_mat3(&m.matrix3);
        DAffine3::from_rotation_translation(
            turn(&a).slerp(turn(&b), u),
            a.translation.lerp(b.translation, u),
        )
    }

    /// The same in the region's frame, which bends with the planet.
    fn placed(&self, region: &Region, i: usize, seconds: f64) -> DAffine3 {
        let local = self.at(i, seconds);
        let [east, north, height] = self.header.origin;
        let t = local.translation;
        let map = [east + t.x, north - t.z, height + t.y];
        let point = |x: f64, y: f64, z: f64| region.point([map[0] + x, map[1] - z, map[2] + y]);
        let at = point(0.0, 0.0, 0.0);
        // The directions of the map's axes there, made square again.
        let up = (point(0.0, 1.0, 0.0) - at).normalize();
        let south = (point(1.0, 0.0, 0.0) - at).cross(up).normalize();
        let frame = DMat3::from_cols(up.cross(south), up, south);
        DAffine3 {
            matrix3: frame * local.matrix3,
            translation: at,
        }
    }
}

impl Lamp {
    fn light(&self, body: &DAffine3) -> Light {
        Light::Point {
            position: body.transform_point3(DVec3::from(self.position)),
            intensity: Vec3::from(self.intensity),
            shaping: Some(Shaping {
                axis: body
                    .transform_vector3(DVec3::from(self.toward))
                    .normalize()
                    .as_vec3(),
                cone_angle: self.cone.to_radians(),
                cone_softness: 0.5,
                focus: self.focus,
                focus_tint: Vec3::ZERO,
            }),
            shadows: true,
        }
    }
}

/// A motion's models in the scene.
struct Mover {
    motion: Motion,
    /// The lamps, each with the instance it is on, and their lights once placed.
    lamps: Vec<(usize, Lamp)>,
    lights: Vec<LightId>,
    /// The model of each instance.
    models: Vec<ModelId>,
    /// Where they stand, once [`Movers::place`] has placed them.
    group: Option<TransformGroupId>,
}

/// A smoke's volumes.
struct Puffs {
    smoke: Smoke,
    /// The instance it follows.
    instance: usize,
    volumes: Vec<VolumeRef>,
    grid: u32,
}

/// Everything of a region that moves.
#[derive(Default)]
pub struct Movers {
    movers: Vec<Mover>,
    puffs: Vec<Puffs>,
}

impl Movers {
    /// The packs that `region`, of directory `dir`, takes from [`Self::load`]: its movers', then its
    /// smokes'.
    pub fn packs(dir: &Path, region: &Region) -> Vec<PackSource> {
        let d = &region.description;
        let movers = d.movers.iter().map(|m| &m.pack);
        let smokes = d.smokes.iter().map(|s| &s.pack);
        (movers.chain(smokes).map(|p| remote::source(dir, p))).collect()
    }

    /// What moves through `region`, whose [`Self::packs`] are mounted as `mounts`.
    pub fn load(dir: &Path, region: &Region, renderer: &Renderer, mounts: &[MountId]) -> Self {
        let d = &region.description;
        let (of_movers, of_smokes) = mounts.split_at(d.movers.len());
        let movers: Vec<Mover> = (d.movers.iter().zip(of_movers))
            .map(|(description, &mount)| {
                let motion = Motion::read(dir, &description.motion);
                let model = |name: &String| {
                    let id = AssetId::from_name(&names::ModelName::WHOLE.entry(name));
                    renderer.model(mount, id).expect("a mover's model")
                };
                let on = |lamp: &Lamp| {
                    let names = &motion.header.instances;
                    let i = names.iter().position(|i| *i == lamp.on);
                    (i.expect("the instance a lamp is on"), lamp.clone())
                };
                Mover {
                    lamps: description.lamps.iter().map(on).collect(),
                    lights: Vec::new(),
                    models: motion.header.models.iter().map(model).collect(),
                    motion,
                    group: None,
                }
            })
            .collect();
        let puffs = (d.smokes.iter().zip(of_smokes)).map(|(smoke, &mount)| {
            let volume = |n: u32| {
                let id = AssetId::from_name(&format!("{}{n:04}", smoke.prefix));
                renderer.volume(mount, id).expect("a frame of the smoke")
            };
            let volumes: Vec<VolumeRef> = (1..=smoke.frames).map(volume).collect();
            let (mover, name) = &smoke.follows;
            let instances = &movers[*mover].motion.header.instances;
            Puffs {
                instance: (instances.iter().position(|i| i == name))
                    .expect("the instance a smoke follows"),
                grid: volumes[0].grid(&smoke.grid).expect("the smoke's grid"),
                volumes,
                smoke: smoke.clone(),
            }
        });
        let puffs = puffs.collect();
        Self { movers, puffs }
    }

    /// Adds the models to the scene, for [`Self::update`] to move.
    pub fn place(&mut self, region: &Region, w: &mut SceneWriter<'_>) {
        for m in &mut self.movers {
            let group = w
                .create_transform_group(&TransformGroupDesc {
                    count: m.models.len() as u32,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: region.point(m.motion.header.origin).round(),
                })
                .expect("the movers' transforms");
            for (first, &model) in (0..).zip(&m.models) {
                w.add_instances(&InstancesDesc {
                    model,
                    copies: 1,
                    transforms: group,
                    first,
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: f32::INFINITY,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .expect("a mover");
            }
            m.group = Some(group);
            m.lights = (m.lamps.iter())
                .map(|(i, lamp)| {
                    let light = lamp.light(&m.motion.placed(region, *i, 0.0));
                    w.add_light(&light).expect("a lamp")
                })
                .collect();
        }
    }

    /// Moves everything to where it is at `seconds`; what came before the first frame, where `first`,
    /// moved nothing.
    pub fn update(&self, region: &Region, w: &mut SceneWriter<'_>, seconds: f64, first: bool) {
        for m in &self.movers {
            let anchor = region.point(m.motion.header.origin).round();
            let count = m.models.len() as u32;
            let group = m.group.expect("the movers are placed");
            let to = if first {
                w.transforms_without_motion(group, 0, count)
            } else {
                w.transforms(group, 0, count)
            }
            .expect("the movers' transforms");
            for (i, to) in to.iter_mut().enumerate() {
                let mut at = m.motion.placed(region, i, seconds);
                at.translation -= anchor;
                *to = Affine3::from(at.as_affine3a()).into();
            }
            for ((i, lamp), &light) in m.lamps.iter().zip(&m.lights) {
                let light_now = lamp.light(&m.motion.placed(region, *i, seconds));
                w.set_light(light, &light_now).expect("move a lamp");
            }
        }
        for (id, p) in (0..).zip(&self.puffs) {
            let s = &p.smoke;
            // A time that frames fall on may come out just short of theirs.
            let frame = (seconds.max(0.0) * s.rate + 1e-6).floor();
            let n = frame as usize % p.volumes.len();
            let since = (seconds.max(0.0) - frame / s.rate).max(0.0);
            let at = self.movers[s.follows.0]
                .motion
                .placed(region, p.instance, seconds);
            let albedo = Vec3::from(s.albedo);
            w.set_medium_proxy(
                MediumProxyId(id),
                Some(&MediumProxy {
                    position: at.transform_point3(DVec3::from(s.air) * since),
                    rotation: DQuat::from_mat3(&at.matrix3).as_quat(),
                    scale: 1.0,
                    density: p.volumes[n].density(p.grid),
                    extinction: Vec3::splat(s.extinction),
                    albedo,
                    anisotropy: s.anisotropy,
                }),
            )
            .expect("the smoke");
        }
    }
}
