//! A field of 100 skinned tentacles that sway through their cooked `wave` clip and now and
//! then crossfade to their `curl` clip and back. The creature is cooked from glTF with its
//! skeleton and clips. Each tentacle is a slot of an `orr_animation` skinned pool with an
//! animator of its own, started at its own phase; the pool's pose kernel samples each slot's
//! blend in scene compute and writes the copies' skinning matrices. orr skins each copy at one
//! cut chosen by its distance from the camera, rasters it and traces it through a cluster BLAS
//! built from the cut's cluster templates, so the tentacles cast and receive the sun's traced
//! shadows as they bend. The camera orbits the field.
//!
//! `skinned [--frames N] [--headless] [--out file.png]`: headless runs render 480 x 270 for
//! 120 frames unless told otherwise and write the last frame as a PNG.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use orr::orr_gpu::{QueueKind, TimelinePoint};
use orr::orr_pack::material::Material;
use orr::orr_pack::names::ModelName;
use orr::orr_pack::skeleton::SkeletonInfo;
use orr::orr_pack::{Archive, AssetId, Target};
use orr::{
    Display, DisplayRequest, FrameDesc, FrameTime, GroupKind, GroupWriter, InstanceFlags,
    InstancesDesc, Lens, PackSource, Projection, Renderer, RendererDesc, SceneDesc,
    SceneLightingSettings, TextureFilter, TransformGroupDesc, ViewDesc,
};
use orr_animation::{
    Animator, ClipSource, PieceDesc, Playback, PoolDesc, PoseKernels, Rig, Sample, SkinnedPool,
};
use orr_cook::{
    ArchiveSpec, AssetSpec, GltfSettings, LodMode, Manifest, MeshInput, MeshSettings, Source,
};
use orr_examples::creature;
use orr_examples::mesh::MeshBuilder;
use orr_examples::sun_shade::SunShade;
use orr_examples::window::Window;
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, entry_head, fixed_time, mount_at,
};
use orr_math::camera::rh::view;
use orr_math::{Affine3, DVec3, Mat3, UVec2, Vec2, Vec3};

const CREATURE: &str = "tentacle";
const GROUND: &str = "ground";

const HEADLESS_EXTENT: [u32; 2] = [480, 270];
const HEADLESS_FRAMES: u64 = 120;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
const FOV_Y: f32 = 0.9;
/// Unit direction to the sun.
const SUN: Vec3 = Vec3::new(-0.512_092_8, 0.716_929_9, 0.473_016_4);
/// Copies per side of the field, and the spacing between them in m.
const SIDE: u32 = 10;
const SPACING: f32 = 1.6;
/// Radians per second.
const ORBIT_RATE: f64 = 0.12;
/// s between a tentacle's changes of clip, and s each crossfade takes.
const CHANGE: f32 = 3.0;
const FADE: f32 = 0.8;

fn main() {
    let options = Options::from_args();
    if let Some(c) = run(&options) {
        let path = options.out_path("skinned");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    assert_clean();
}

/// Runs the example; headless runs return their last frame.
pub(crate) fn run(options: &Options) -> Option<Capture> {
    let gpu = device();
    let mut window = (!options.headless).then(|| Window::new("orr skinned", 1920, 1080));
    let desc = RendererDesc::default();
    let mut display = window.as_ref().map(|w| {
        Display::new(
            gpu,
            w.window_handle(),
            w.display_handle(),
            &DisplayRequest::default(),
            desc.frames_in_flight,
        )
        .expect("display")
    });
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let _workers = Workers::new(renderer.loading(), 2);
    let pack = cook();
    let (mount, mut frame) = mount_at(
        &mut renderer,
        PackSource::Memory(Arc::clone(&pack)),
        FIRST_FRAME,
    );

    let copies = SIDE * SIDE;
    let scene = renderer
        .create_scene(
            &SceneDesc {
                global_instances: 16,
                skinned_clusters: copies * 16,
                ..SceneDesc::default()
            },
            &SceneLightingSettings::default(),
        )
        .expect("scene");
    let history = renderer.create_raster_view_history().expect("view history");
    let id = AssetId::from_name;
    let [tentacle, ground] = [CREATURE, GROUND].map(|name| {
        renderer
            .model(mount, id(name))
            .unwrap_or_else(|e| panic!("model {name}: {e}"))
    });
    let skeleton_name = ModelName::WHOLE.skeleton(CREATURE);
    let skeleton = renderer
        .skeleton(mount, id(&skeleton_name))
        .expect("skeleton");
    let mut rig = Rig::new(skeleton_info(&pack, &skeleton_name));
    let clips = creature::CLIPS.map(|name| {
        let clip = renderer
            .clip(mount, id(&ModelName::WHOLE.clip(CREATURE, name)))
            .unwrap_or_else(|e| panic!("clip {name}: {e}"));
        rig.add_clip(ClipSource {
            cpu: None,
            gpu: Some(clip),
        })
    });
    let kernels = PoseKernels::new(&mut renderer).expect("pose kernels");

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
    let mut pool = SkinnedPool::new(
        gpu,
        &mut w,
        &PoolDesc {
            scene,
            rig: &rig,
            skeleton,
            pieces: &[PieceDesc {
                model: tentacle,
                skeleton,
                remap: None,
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 1000.0,
            }],
            capacity: copies,
            anchor: DVec3::ZERO,
        },
    )
    .expect("skinned pool");
    // Each tentacle starts its wave at its own phase and changes clip at its own times.
    let mut tentacles = Vec::from_fn(copies as usize, |i| {
        let slot = pool.alloc().expect("a slot per tentacle");
        let h = (i as u32).wrapping_mul(2_654_435_761);
        let jitter = |shift: u32| ((h >> shift) & 255) as f32 / 255.0 - 0.5;
        let (x, z) = ((i as u32 % SIDE) as f32, (i as u32 / SIDE) as f32);
        let at = DVec3::new(
            f64::from((x - (SIDE - 1) as f32 * 0.5 + 0.6 * jitter(0)) * SPACING),
            0.0,
            f64::from((z - (SIDE - 1) as f32 * 0.5 + 0.6 * jitter(8)) * SPACING),
        );
        let scale = 0.8 + 0.4 * (jitter(24) + 0.5);
        pool.set_transform(slot, at, Mat3::from_rotation_y(jitter(16) * 6.0) * scale);
        let mut animator = Animator::new();
        let phase = jitter(4) + 0.5;
        animator.play(
            Playback {
                time: phase * rig.duration(clips[0]),
                ..Playback::looping(clips[0])
            },
            0.0,
        );
        // The clip playing, and s to its next change.
        (slot, animator, 0, phase * CHANGE)
    });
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
        model: ground,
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
    .expect("ground");
    drop(w);
    f.end().expect("end frame");

    let mut shading = SunShade::new(
        &mut renderer,
        "skinned",
        desc.frames_in_flight,
        options.headless.then_some(HEADLESS_EXTENT),
        SUN,
    );

    let frames = options
        .frames
        .or_else(|| options.headless.then_some(HEADLESS_FRAMES));
    let started = Instant::now();
    let mut samples: Vec<Sample> = Vec::new();
    let mut previous = 0.0;
    let mut last: Option<TimelinePoint> = None;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if let Some(w) = window.as_mut()
            && !w.pump()
        {
            break;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        // Headless runs step a fixed clock, so they repeat exactly.
        let t = if options.headless {
            fixed_time(i).absolute
        } else {
            started.elapsed().as_secs_f64()
        };
        let time = FrameTime {
            absolute: fixed_time(frame + 1).absolute + t,
            delta: (t - previous) as f32,
        };
        previous = t;
        let angle = 0.6 + t * ORBIT_RATE;
        let eye = Vec3::new(angle.sin() as f32 * 9.0, 3.6, angle.cos() as f32 * 9.0);
        let target = Vec3::new(0.0, 1.0, 0.0);

        let mut f = renderer
            .begin_frame(FrameDesc {
                time,
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let extent = if options.headless {
            HEADLESS_EXTENT
        } else {
            match f.display() {
                Some((_, extent)) => extent,
                None => {
                    last = Some(f.end().expect("end frame"));
                    continue;
                }
            }
        };
        for (slot, animator, playing, change) in &mut tentacles {
            *change -= time.delta;
            if *change <= 0.0 {
                *change += CHANGE;
                *playing ^= 1;
                animator.play(Playback::looping(clips[*playing]), FADE);
            }
            animator.advance(&rig, time.delta);
            animator.samples(&mut samples);
            pool.pose_gpu(*slot, &samples);
        }
        let mut w = f.scene(scene).expect("scene writer");
        w.set_focus(eye.as_dvec3());
        pool.write(&mut w).expect("pool transforms");
        drop(w);
        let desc = ViewDesc {
            scene,
            history,
            position: eye.as_dvec3(),
            rotation: view::look_at_quat(eye, target, Vec3::Y).inverse(),
            projection: Projection {
                fov_y: FOV_Y,
                near: 0.05,
            },
            lens: Lens::default(),
            render_extent: UVec2::from(extent),
            output_extent: UVec2::from(extent),
            jitter: Vec2::ZERO,
            camera_cut: false,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: f.id() as u32,
            seed: 0,
        };
        f.prepare_raster_view(&desc).expect("prepare view");
        f.update_scenes(&mut |c| pool.record(c, &kernels).expect("pose"))
            .expect("update scenes");
        let view = f.raster_view(&desc).expect("raster view");

        shading.record(&mut f, &view, extent, 0, final_frame);
        last = Some(f.end().expect("end frame"));
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some(point) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(10))
            .expect("wait");
    }
    let captured = shading.capture().filter(|_| last.is_some());
    drop(display);
    drop(pool);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    captured
}

/// The skeleton `name` in `pack`, decoded.
fn skeleton_info(pack: &Arc<[u8]>, name: &str) -> SkeletonInfo {
    let archive = Archive::from_memory(Arc::clone(pack)).expect("archive");
    let head = entry_head(&archive, AssetId::from_name(name)).expect("skeleton entry");
    SkeletonInfo::parse(&head).expect("skeleton")
}

/// The creature, cooked from the glTF the example writes to a temp directory, and the
/// ground, into an in-memory pack.
fn cook() -> Arc<[u8]> {
    let dir = std::env::temp_dir().join(format!("orr-skinned-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("temp dir");
    let path: PathBuf = dir.join("tentacle.glb");
    creature::write_glb(&path, 36, 16, 0.22, [0.75, 0.32, 0.42]);
    let soil = Material {
        base_color: orr_examples::rec2020([0.42, 0.38, 0.3]).to_array(),
        specular_roughness: 0.9,
        ..Material::default()
    };
    let mut floor = MeshBuilder::default();
    let h = 30.0;
    floor.quad(
        0,
        [
            Vec3::new(-h, 0.0, h),
            Vec3::new(h, 0.0, h),
            Vec3::new(h, 0.0, -h),
            Vec3::new(-h, 0.0, -h),
        ],
        16,
    );
    let ground: MeshInput = floor.finish();
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            vec![
                AssetSpec {
                    name: CREATURE.into(),
                    source: Source::Gltf {
                        path,
                        settings: GltfSettings {
                            mesh: MeshSettings {
                                deformation_bound: creature::REACH,
                                ..MeshSettings::default()
                            },
                            ..GltfSettings::default()
                        },
                    },
                },
                AssetSpec {
                    name: GROUND.into(),
                    source: Source::Mesh {
                        mesh: ground,
                        materials: vec![soil],
                        settings: MeshSettings {
                            lod: LodMode::default(),
                            ..MeshSettings::default()
                        },
                    },
                },
            ],
        )],
    };
    let pack = orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0);
    let _ = std::fs::remove_dir_all(&dir);
    pack
}
