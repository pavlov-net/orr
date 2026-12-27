//! A square at night: buildings with glowing signs along streets, under 304 local lights (160
//! lamps, 32 spotlights on the buildings and 112 lit windows), a moon and two faint colored skies.

use std::sync::Arc;

use orr::lighting::SceneLightingSettings;
use orr::math::{Affine3, DVec3, Vec3};
use orr::pack::material::Material;
use orr::pack::{AssetId, Target};
use orr::scene::{
    DirectionalLight, DiscProfile, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Light, LightId,
    PackSource, SceneDesc, SceneId, Shaping, TransformGroupDesc,
};
use orr::{FrameDesc, Renderer};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshSettings, Source};

use crate::mesh::MeshBuilder;
use crate::{Options, fixed_time, mount_at};

const TOWN: &str = "town";

/// The frame id the scene is created in, after the pack has mounted.
const FIRST_FRAME: u64 = 500;
pub const FOV_Y: f32 = 0.9;
/// What the camera looks at.
pub const TARGET: Vec3 = Vec3::new(0.0, 1.5, 0.0);
/// Meters. At 16:9 all the buildings stay in the frame at every angle.
const ORBIT_RADIUS: f32 = 36.0;
/// Where a still camera stands on the orbit, radians.
pub const STILL_ANGLE: f64 = 0.7;

/// Buildings per side of the square, their spacing and footprint, m.
const BLOCKS: i32 = 4;
const BLOCK_SPACING: f32 = 9.0;
const BLOCK_SIZE: f32 = 5.0;
/// Street lamps per side of each street.
const LAMPS: i32 = 16;
const LAMP_HEIGHT: f32 = 3.2;
/// Candela.
const LAMP_INTENSITY: f32 = 220.0;
/// Glowing sign materials, cycled across the blocks: each block has one sign on one face.
const SIGNS: usize = 4;

/// The square loaded into a renderer.
pub struct Town {
    pub scene: SceneId,
    /// The last frame id `load` used.
    pub frame: u64,
    /// The lamps, spotlights and windows.
    pub lights: Vec<(LightId, Light)>,
}

impl Town {
    /// Cooks and mounts the pack, renders empty frames until it has mounted and the frame id
    /// reaches a fixed value, as light sampling's random sequence follows it, then creates the
    /// scene in one more frame. `bulbs` small colored lights hang over the
    /// streets, together as strong as the lamps, which then burn a tenth as bright.
    pub fn load(renderer: &mut Renderer, lighting: &SceneLightingSettings, bulbs: u32) -> Self {
        let (mount, mut frame) = mount_at(renderer, PackSource::Memory(cook()), FIRST_FRAME);
        let scene = renderer
            .create_scene(
                &SceneDesc {
                    global_instances: 4,
                    ..SceneDesc::default()
                },
                lighting,
            )
            .expect("scene");
        let model = renderer
            .model(mount, AssetId::from_name(TOWN))
            .expect("town model");

        frame += 1;
        let listed = [scene];
        let f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let mut w = f.scene(scene).expect("scene writer");
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("transform group");
        w.transforms(group, 0, 1).expect("transforms")[0] = Affine3::IDENTITY.into();
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .expect("instances");
        for light in directional_lights().map(Light::Directional) {
            w.add_light(&light).expect("light");
        }
        let mut added = Vec::new();
        for light in lights(if bulbs > 0 { 0.1 } else { 1.0 })
            .into_iter()
            .chain(string_lights(bulbs))
        {
            added.push((w.add_light(&light).expect("light"), light));
        }
        drop(w);
        f.end().expect("end frame");
        Self {
            scene,
            frame,
            lights: added,
        }
    }
}

/// `--bulbs`'s value: how many string lights [`Town::load`] hangs.
pub fn bulbs(options: &Options) -> u32 {
    options
        .value("--bulbs")
        .map_or(0, |n| n.parse().expect("--bulbs N"))
}

/// The camera on its orbit around [`TARGET`] at `angle` radians.
pub fn orbit_eye(angle: f64) -> Vec3 {
    TARGET
        + Vec3::new(
            angle.sin() as f32 * ORBIT_RADIUS,
            4.5,
            angle.cos() as f32 * ORBIT_RADIUS,
        )
}

/// The center of building `(i, j)` on the ground.
fn block(i: i32, j: i32) -> Vec3 {
    let offset = (BLOCKS - 1) as f32 * 0.5;
    Vec3::new(
        (i as f32 - offset) * BLOCK_SPACING,
        0.0,
        (j as f32 - offset) * BLOCK_SPACING,
    )
}

/// The height of building `(i, j)`, m.
fn block_height(i: i32, j: i32) -> f32 {
    4.0 + ((i * 7 + j * 3) % 5) as f32 * 1.5
}

/// A lamp color from a warm to a cool white by `t` in [0, 1].
fn lamp_color(t: f32) -> Vec3 {
    crate::rec2020(Vec3::new(1.0, 0.72, 0.42).lerp(Vec3::new(0.8, 0.9, 1.0), t))
}

/// The square's local lights but for its string lights: sphere lamps along the streets and
/// spotlights on the buildings, `lamps` times as bright, and rect windows.
fn lights(lamps: f32) -> Vec<Light> {
    let mut lights = Vec::new();
    let half = BLOCKS as f32 * BLOCK_SPACING * 0.5;
    for street in 0..=BLOCKS {
        let at = (street as f32 - BLOCKS as f32 * 0.5) * BLOCK_SPACING;
        for k in 0..LAMPS {
            let along = -half + (k as f32 + 0.5) * 2.0 * half / LAMPS as f32;
            let t = ((street * 5 + k * 3) % 7) as f32 / 6.0;
            for p in [
                Vec3::new(at, LAMP_HEIGHT, along),
                Vec3::new(along, LAMP_HEIGHT, at),
            ] {
                lights.push(Light::Sphere {
                    position: p.as_dvec3(),
                    radius: 0.12,
                    intensity: lamp_color(t) * LAMP_INTENSITY * lamps,
                    shaping: None,
                    shadows: true,
                });
            }
        }
    }
    for i in 0..BLOCKS {
        for j in 0..BLOCKS {
            let c = block(i, j);
            let h = block_height(i, j);
            let s = BLOCK_SIZE * 0.5 + 0.6;
            for (k, d) in [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z]
                .into_iter()
                .enumerate()
            {
                if (i + j + k as i32) % 2 == 0 {
                    lights.push(Light::Sphere {
                        position: (c + d * s + Vec3::Y * 0.3).as_dvec3(),
                        radius: 0.08,
                        intensity: lamp_color(0.3) * 900.0 * lamps,
                        shaping: Some(Shaping {
                            axis: (Vec3::Y * 2.0 - d).normalize(),
                            cone_angle: 0.4,
                            cone_softness: 0.375,
                            focus: 0.0,
                            focus_tint: Vec3::ZERO,
                        }),
                        shadows: true,
                    });
                }
                let up = Vec3::Y;
                let across = up.cross(d);
                let face = c + d * (BLOCK_SIZE * 0.5 + 0.02);
                for floor in 1..=((h / 2.5) as i32).min(2) {
                    lights.push(Light::Rect {
                        center: (face + up * (floor as f32 * 2.3)).as_dvec3(),
                        edge_x: across * 1.4,
                        edge_y: up * 0.9,
                        luminance: lamp_color(((i + 2 * j + floor) % 3) as f32 / 2.0) * 35.0,
                        shaping: None,
                        shadows: true,
                    });
                }
            }
        }
    }
    lights
}

/// `count` colored point lights spread evenly over the streets from knee height to above the
/// lamps, together as strong as the street lamps.
fn string_lights(count: u32) -> impl Iterator<Item = Light> {
    const HUES: [[f32; 3]; 4] = [
        [1.0, 0.25, 0.2],
        [0.25, 1.0, 0.3],
        [0.3, 0.4, 1.0],
        [1.0, 0.75, 0.4],
    ];
    let half = BLOCKS as f32 * BLOCK_SPACING * 0.5 + 2.0;
    let lamps = (2 * LAMPS * (BLOCKS + 1)) as f32;
    let intensity = lamps * LAMP_INTENSITY / count as f32;
    // The R3 low-discrepancy sequence, without its points in a building.
    (1u32..)
        .map(move |k| {
            let r = |a: f64| (f64::from(k) * a).fract() as f32;
            let p = Vec3::new(
                (r(0.819_172_513_4) * 2.0 - 1.0) * half,
                0.4 + 3.6 * r(0.549_700_477_9),
                (r(0.671_043_606_7) * 2.0 - 1.0) * half,
            );
            (p, HUES[k as usize % HUES.len()])
        })
        .filter(|(p, _)| {
            !(0..BLOCKS * BLOCKS).any(|b| {
                let d = (block(b % BLOCKS, b / BLOCKS) - *p).abs();
                d.x.max(d.z) < BLOCK_SIZE * 0.5 + 0.1
            })
        })
        .take(count as usize)
        .map(move |(p, hue)| Light::Point {
            position: p.as_dvec3(),
            intensity: crate::rec2020(hue) * intensity,
            shaping: None,
            shadows: true,
        })
}

/// The moon and two faint skies of colored light.
fn directional_lights() -> [DirectionalLight; 3] {
    [
        DirectionalLight {
            direction_to_light: Vec3::new(0.3, 0.6, -0.74).normalize(),
            illuminance: crate::rec2020([0.25, 0.26, 0.3]),
            angular_radius: 0.0045,
            disc: DiscProfile::Uniform,
        },
        DirectionalLight {
            direction_to_light: Vec3::new(-0.5, 0.3, 0.8).normalize(),
            illuminance: crate::rec2020([0.02, 0.03, 0.08]),
            angular_radius: 0.3,
            disc: DiscProfile::Uniform,
        },
        DirectionalLight {
            direction_to_light: Vec3::new(0.8, 0.2, 0.4).normalize(),
            illuminance: crate::rec2020([0.06, 0.03, 0.02]),
            angular_radius: 0.3,
            disc: DiscProfile::Uniform,
        },
    ]
}

/// The ground, the buildings, the lamp posts and the signs, cooked into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let ground = Material {
        base_color: crate::rec2020([0.35, 0.34, 0.32]).to_array(),
        specular_roughness: 0.55,
        ..Material::default()
    };
    let wall = Material {
        base_color: crate::rec2020([0.6, 0.55, 0.5]).to_array(),
        specular_roughness: 0.8,
        ..Material::default()
    };
    let post = Material {
        base_color: crate::rec2020([0.1, 0.1, 0.11]).to_array(),
        metalness: 1.0,
        specular_roughness: 0.35,
        ..Material::default()
    };
    let sign = |color: [f32; 3]| Material {
        base_color: [0.05, 0.05, 0.05],
        emission_color: crate::rec2020(color).to_array(),
        emission_luminance: 60.0,
        ..Material::default()
    };
    let signs = [
        sign([1.0, 0.2, 0.3]),
        sign([0.2, 0.6, 1.0]),
        sign([0.3, 1.0, 0.4]),
        sign([1.0, 0.7, 0.1]),
    ];

    let mut town = MeshBuilder::default();
    let h = 60.0;
    town.quad(
        0,
        [
            Vec3::new(-h, 0.0, h),
            Vec3::new(h, 0.0, h),
            Vec3::new(h, 0.0, -h),
            Vec3::new(-h, 0.0, -h),
        ],
        32,
    );
    for i in 0..BLOCKS {
        for j in 0..BLOCKS {
            let c = block(i, j);
            let s = Vec3::new(BLOCK_SIZE * 0.5, 0.0, BLOCK_SIZE * 0.5);
            town.cuboid(1, c - s, c + s + Vec3::Y * block_height(i, j), 4);
            let d = [Vec3::X, Vec3::Z, Vec3::NEG_X, Vec3::NEG_Z][((i + j) % 4) as usize];
            let across = Vec3::Y.cross(d) * 0.9;
            let face = c + d * (BLOCK_SIZE * 0.5 + 0.03) + Vec3::Y * 1.2;
            town.quad(
                3 + ((i * BLOCKS + j) as usize % SIGNS),
                [
                    face - across,
                    face + across,
                    face + across + Vec3::Y * 0.5,
                    face - across + Vec3::Y * 0.5,
                ],
                1,
            );
        }
    }
    for light in lights(1.0) {
        if let Light::Sphere {
            position,
            shaping: None,
            ..
        } = light
        {
            let p = position.as_vec3();
            town.cuboid(
                2,
                Vec3::new(p.x - 0.05, 0.0, p.z - 0.05),
                Vec3::new(p.x + 0.05, p.y - 0.15, p.z + 0.05),
                1,
            );
        }
    }
    // Experiment: walls across the streets every other lamp, a doorway in each, so that most lamps
    // near a surface are hidden from it.
    if std::env::var_os("ORR_TOWN_WALLS").is_some() {
        let half = BLOCKS as f32 * BLOCK_SPACING * 0.5;
        for street in 0..=BLOCKS {
            let at = (street as f32 - BLOCKS as f32 * 0.5) * BLOCK_SPACING;
            for k in 0..=LAMPS / 2 {
                let along = -half + k as f32 * 4.0 * half / LAMPS as f32;
                let door = if (street + k) % 2 == 0 { -0.8 } else { 0.8 };
                for (a, b) in [(-2.0, door - 0.45), (door + 0.45, 2.0)] {
                    town.cuboid(
                        1,
                        Vec3::new(at + a, 0.0, along - 0.05),
                        Vec3::new(at + b, 3.8, along + 0.05),
                        2,
                    );
                    town.cuboid(
                        1,
                        Vec3::new(along - 0.05, 0.0, at + a),
                        Vec3::new(along + 0.05, 3.8, at + b),
                        2,
                    );
                }
            }
        }
    }
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![AssetSpec {
                name: TOWN.into(),
                source: Source::Mesh {
                    mesh: town.finish(),
                    materials: [vec![ground, wall, post], signs.to_vec()].concat(),
                    settings: MeshSettings::default(),
                },
            }],
        )],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}
