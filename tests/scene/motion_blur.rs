//! Motion blur of a turning wheel through `orr::Renderer`, against the mean of renders at moments
//! spread over the open shutter. Everything only emits, so no render has noise.

use std::sync::Arc;
use std::time::Instant;

use orr::lighting::ViewLighting;
use orr::output::{Exposure, OutputDebug, PostQuality, ViewOutput};
use orr::scene::{
    GroupKind, GroupWriter, InstanceFlags, InstancesDesc, Lens, ModelId, Projection, SceneDesc,
    SceneId, TransformGroupDesc, TransformGroupId, ViewHistoryId,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks};
use orr_cook::MeshInput;
use orr_gpu::{Format, Texture, TextureDesc, TextureMemory, TextureUsage};
use orr_math::{Affine3, DVec3, Mat3, Quat, Vec2, Vec3};
use orr_pack::AssetId;
use orr_pack::material::Material;
use test_util::images::{Image, Pixels, flip, flip_mean_where};
use tests::gpu::{assert_clean, device, wait};
use tests::renderer::{Workers, renderer_desc, time};
use tests::scene::mount_pack;

use super::renderer::{linear_rgb, pack_of, quad, view_of};

const EXTENT: [u32; 2] = [320, 200];
const SHUTTER: f32 = 0.5;
const EV100: f32 = 10.0;
const FOV_Y: f32 = 0.5;
const EYE_DISTANCE: f32 = 1.6;
const RADIUS: f32 = 0.312;
/// Where the wheel's axle lies in its mesh, which places no origin on it.
const AXLE: Vec3 = Vec3::new(0.9, -0.4, 0.2);
/// Renders the reference averages.
const MOMENTS: u32 = 48;

/// A box from `lo` to `hi`, turned about z by `angle` and moved to [`AXLE`].
fn block(m: &mut MeshInput, lo: Vec3, hi: Vec3, angle: f32) {
    let turn = Mat3::from_rotation_z(angle);
    let (center, half) = (0.5 * (lo + hi), 0.5 * (hi - lo));
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let n = Vec3::AXES[axis] * sign;
            let (u, v) = (Vec3::AXES[(axis + 1) % 3], Vec3::AXES[(axis + 2) % 3]);
            let corner = |a: f32, b: f32| AXLE + turn * (center + (n + a * u + b * v) * half);
            let corners = [
                corner(-1.0, -1.0),
                corner(1.0, -1.0),
                corner(1.0, 1.0),
                corner(-1.0, 1.0),
            ];
            quad(m, corners, turn * n);
        }
    }
}

/// A material that shows `color` alone, 1 being white at [`EV100`].
fn glow(color: [f32; 3]) -> Material {
    Material {
        base_color: [0.0; 3],
        specular_weight: 0.0,
        emission_color: color,
        emission_luminance: 1.0 / orr_output::exposure_from_ev100(EV100),
        ..Material::default()
    }
}

/// Five spokes and a rim, the tire around them with a see-through mark on it, and a checkered wall 1 m behind.
fn wheel_pack() -> Arc<[u8]> {
    let mut spokes = MeshInput::default();
    let mut tire = MeshInput::default();
    let mut mark = MeshInput::default();
    let mut wall = MeshInput::default();
    let r = RADIUS;
    let turn = std::f32::consts::TAU;
    for i in 0..5 {
        let lo = Vec3::new(0.0, -0.07 * r, -0.02);
        block(
            &mut spokes,
            lo,
            Vec3::new(0.7 * r, 0.07 * r, 0.02),
            turn * i as f32 / 5.0,
        );
    }
    let segments = 48;
    let reach = (0.5 * turn / segments as f32).tan() * r;
    for i in 0..segments {
        let angle = turn * i as f32 / segments as f32;
        let ring = |m, a: f32, b: f32, z: f32| {
            block(
                m,
                Vec3::new(a * r, -reach, -z),
                Vec3::new(b * r, reach, z),
                angle,
            );
        };
        ring(&mut spokes, 0.68, 0.76, 0.03);
        ring(&mut tire, 0.76, 1.0, 0.05);
        if i < 2 {
            ring(&mut mark, 0.8, 0.95, 0.055);
        }
    }
    for x in -16..16i32 {
        for y in -10..10i32 {
            if (x + y) & 1 == 0 {
                let lo = Vec3::new(x as f32, y as f32, 0.0) * 0.15 - AXLE - Vec3::Z;
                block(&mut wall, lo, lo + Vec3::new(0.15, 0.15, 0.01), 0.0);
            }
        }
    }
    pack_of([
        ("spokes", spokes, glow([0.75, 0.77, 0.8])),
        ("tire", tire, glow([0.04, 0.04, 0.05])),
        (
            "mark",
            mark,
            // A layer that rays find, not the raster.
            Material {
                geometry_opacity: 0.8,
                ..glow([0.9, 0.5, 0.1])
            },
        ),
        ("wall", wall, glow([0.35, 0.4, 0.5])),
    ])
}

/// How the wheel and the camera move: the wheel's turn about `axis`, rad per frame, what its axle
/// moves by per frame and whether the camera goes with it, and the camera's own turn about its view
/// axis, rad per frame.
#[derive(Clone, Copy)]
struct Motion {
    axis: Vec3,
    turn: f32,
    drift: Vec3,
    tracked: bool,
    roll: f32,
}

const STILL: Motion = Motion {
    axis: Vec3::Z,
    turn: 0.0,
    drift: Vec3::ZERO,
    tracked: false,
    roll: 0.0,
};

impl Motion {
    /// Where the wheel's mesh is at `t` frames.
    fn wheel(self, t: f32) -> Affine3 {
        // It starts facing the axis.
        let faces = Quat::from_rotation_arc(Vec3::Z, self.axis);
        Affine3::from_translation(self.drift * t)
            * Affine3::from_quat(Quat::from_axis_angle(self.axis, self.turn * t) * faces)
            * Affine3::from_translation(-AXLE)
    }

    fn eye(self, t: f32) -> DVec3 {
        let at = if self.tracked {
            self.drift * t
        } else {
            Vec3::ZERO
        };
        (at + Vec3::Z * EYE_DISTANCE).as_dvec3()
    }
}

struct Bed {
    _workers: Workers,
    r: Renderer,
    scene: SceneId,
    group: TransformGroupId,
    image: Texture,
    frame: u32,
    post: PostQuality,
}

impl Bed {
    fn new() -> Self {
        let d = device();
        let mut r = Renderer::new(d, renderer_desc()).unwrap();
        let workers = Workers::with_loading(r.loading(), 1);
        let mut frame = 0;
        let mount = mount_pack(&mut r, &wheel_pack(), &mut frame);
        let models: [ModelId; 4] = ["wall", "spokes", "tire", "mark"]
            .map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
        let scene = r
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        r.wait_paths().unwrap();
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let image = d
            .create_texture(
                &TextureDesc::d2(Format::Rgba16Float, EXTENT[0], EXTENT[1], usage),
                TextureMemory::Dedicated,
                "view image",
            )
            .unwrap();
        frame += 1;
        let listed = [scene];
        let f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        let group = {
            let mut s = f.scene(scene).unwrap();
            let group = s
                .create_transform_group(&TransformGroupDesc {
                    count: 2,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            s.transforms(group, 0, 2)
                .unwrap()
                .fill(Affine3::IDENTITY.into());
            for (i, model) in models.into_iter().enumerate() {
                s.add_instances(&InstancesDesc {
                    model,
                    copies: 1,
                    transforms: group,
                    first: u32::from(i > 0),
                    pose: None,
                    material_set: None,
                    flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                    rt_range: f32::INFINITY,
                    animation_range: 0.0,
                    user_tag: 0,
                })
                .unwrap();
            }
            group
        };
        wait(f.end().unwrap());
        let mut bed = Self {
            _workers: workers,
            r,
            scene,
            group,
            image,
            frame,
            post: PostQuality::default(),
        };
        // The view asks for its path pipelines when it first renders.
        let history = bed.r.create_view_history().unwrap();
        let deadline = Instant::now() + tests::gpu::load_patience();
        while bed.render(history, STILL, 0.0, 0.0, false) {
            assert!(Instant::now() < deadline, "the path pipelines compile");
            bed.r.wait_paths().unwrap();
        }
        bed
    }

    /// The wheel at `t` frames, blurred over `shutter`, with its spin told where `told`. Returns
    /// whether the path pipelines were still compiling.
    fn render(
        &mut self,
        history: ViewHistoryId,
        m: Motion,
        t: f32,
        shutter: f32,
        told: bool,
    ) -> bool {
        self.render_or_drop(history, m, t, shutter, told, false)
    }

    /// `render`, in a frame that is dropped once it has recorded all where `dropped`.
    fn render_or_drop(
        &mut self,
        history: ViewHistoryId,
        m: Motion,
        t: f32,
        shutter: f32,
        told: bool,
        dropped: bool,
    ) -> bool {
        self.frame += 1;
        let listed = [self.scene];
        let time = time(self.frame);
        let mut f = self
            .r
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: None,
            })
            .unwrap();
        {
            let mut s = f.scene(self.scene).unwrap();
            s.transforms(self.group, 1, 1).unwrap()[0] = m.wheel(t).into();
            let rate = if told {
                m.axis * m.turn / time.delta
            } else {
                Vec3::ZERO
            };
            s.spins(self.group, 1, 1).unwrap()[0] = orr::scene::SpinGpu {
                pivot: AXLE.to_array(),
                rate: rate.to_array(),
            };
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let view = LitView {
            rotation: Quat::from_rotation_z(m.roll * t),
            projection: Projection::Centered {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens: Lens {
                glare: None,
                shutter,
                ..Lens::default()
            },
            ..view_of(self.scene, history, m.eye(t), &self.image)
        };
        let output = ViewOutput {
            exposure: Exposure::Manual { ev100: EV100 },
            debug: OutputDebug::Linear,
            post: self.post,
            ..ViewOutput::default()
        };
        let rendered = f
            .render_view(
                &view,
                &ViewLighting::default(),
                &output,
                &mut ViewHooks::default(),
            )
            .unwrap();
        let compiling = rendered.compiling;
        if !dropped {
            wait(f.end().unwrap());
        }
        compiling
    }

    /// The mean of renders at moments of the open shutter.
    fn reference(&mut self, m: Motion) -> Vec<[f64; 3]> {
        let history = self.r.create_view_history().unwrap();
        let mut sum = vec![[0.0; 3]; (EXTENT[0] * EXTENT[1]) as usize];
        for k in 0..MOMENTS {
            let t = SHUTTER * ((k as f32 + 0.5) / MOMENTS as f32 - 0.5);
            assert!(!self.render(history, m, t, 0.0, false));
            for (s, v) in sum.iter_mut().zip(linear_rgb(&self.image)) {
                for c in 0..3 {
                    s[c] += v[c] / f64::from(MOMENTS);
                }
            }
        }
        sum
    }

    /// The frame at time 0 of a wheel that has moved like this for a while, drawn again after each
    /// frame that was `dropped`.
    fn blurred(&mut self, m: Motion, shutter: f32, told: bool, dropped: &[f32]) -> Vec<[f64; 3]> {
        let history = self.r.create_view_history().unwrap();
        for t in [-4.0, -3.0, -2.0, -1.0, 0.0] {
            if dropped.contains(&t) {
                self.render_or_drop(history, m, t, shutter, told, true);
            }
            assert!(!self.render(history, m, t, shutter, told));
        }
        linear_rgb(&self.image)
    }
}

fn srgb8(linear: &[[f64; 3]]) -> Image {
    let byte = |v: f64| orr_color::srgb8_encode(v as f32);
    let pixels = linear
        .iter()
        .flat_map(|p| [byte(p[0]), byte(p[1]), byte(p[2]), 255])
        .collect();
    Image {
        width: EXTENT[0],
        height: EXTENT[1],
        pixels: Pixels::Rgba8(pixels),
    }
}

/// The pixels on the wheel or within a fifth of its radius around it at time 0.
fn by_wheel() -> Vec<bool> {
    let radius = 1.2 * RADIUS / EYE_DISTANCE * 0.5 * EXTENT[1] as f32 / (0.5 * FOV_Y).tan();
    let center = 0.5 * Vec2::new(EXTENT[0] as f32, EXTENT[1] as f32);
    (0..EXTENT[0] * EXTENT[1])
        .map(|i| {
            let at = Vec2::new((i % EXTENT[0]) as f32, (i / EXTENT[0]) as f32) + 0.5;
            at.distance(center) < radius
        })
        .collect()
}

/// Turning wheels whose mesh has its origin off the axle, and a still scene under a rolling camera,
/// blur as the open shutter's moments do together. Unblurred frames are at least 1.6 times as far off.
#[test]
fn turning_wheels_match_the_mean_of_the_open_shutter() {
    let mut bed = Bed::new();
    let wheel = by_wheel();
    let turning = Motion {
        turn: -2.137,
        ..STILL
    };
    let along = Vec3::X * RADIUS;
    let cases = [
        ("in place", turning, false, 0.1),
        (
            "tilted",
            Motion {
                axis: Vec3::new(0.6, 0.0, 0.8),
                ..turning
            },
            false,
            0.135,
        ),
        (
            "rolling past",
            Motion {
                turn: -0.8,
                drift: along * 0.8,
                ..STILL
            },
            false,
            0.19,
        ),
        (
            "followed",
            Motion {
                drift: along * 2.137,
                tracked: true,
                ..turning
            },
            false,
            0.31,
        ),
        (
            "more than a turn",
            Motion {
                turn: -9.0,
                ..STILL
            },
            true,
            0.115,
        ),
        (
            "rolling camera",
            Motion { roll: 0.6, ..STILL },
            false,
            0.105,
        ),
    ];
    for (name, m, told, most) in cases {
        let reference = srgb8(&bed.reference(m));
        let blurred = srgb8(&bed.blurred(m, SHUTTER, told, &[]));
        let error = if m.roll != 0.0 {
            flip(&reference, &blurred).mean
        } else {
            flip_mean_where(&reference, &blurred, &wheel)
        };
        log::info!("{name}: FLIP {error:.4}");
        assert!(error <= most, "{name}: {error}");
        if name == "followed" {
            // The wall passes by some 50 pixels, which the default cuts to 19.
            let post = PostQuality {
                motion_blur_radius: 0.08,
                ..bed.post
            };
            let default = std::mem::replace(&mut bed.post, post);
            let longer = srgb8(&bed.blurred(m, SHUTTER, told, &[]));
            bed.post = default;
            let (short, long) = (
                flip(&reference, &blurred).mean,
                flip(&reference, &longer).mean,
            );
            log::info!("{name} with longer streaks: FLIP {long:.4}, not {short:.4}");
            assert!(long < 0.6 * short, "{name}: {long} against {short}");
        }
        if name == "rolling past" {
            // Its axle moves, so a pose or a camera of the wrong frame shows.
            let again = srgb8(&bed.blurred(m, SHUTTER, told, &[-1.0, 0.0]));
            let error = flip(&blurred, &again).mean;
            assert!(error < 1e-3, "{name} after dropped frames: {error}");
        }
    }
    drop(bed);
    assert_clean();
}
