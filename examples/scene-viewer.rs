//! A viewer for scenes orr cooks: a USD stage or a glTF file, `SCENE`, cooked at startup, under
//! `orr_atmosphere`'s sky in clean air, linked into orr's kernels as their environment and
//! medium, whose suns are the scene's distant lights; a USD stage's dome lights add their own
//! light, and a scene with no lights at all, emissive surfaces aside, gets a sun. A USD stage's
//! Catmull-Clark meshes cook as subdivision cages. It renders in real time through one of the
//! scene's cameras, with its lens's depth of field where it has a film back, and denoises with
//! ray reconstruction at the output's size where the platform has it. `--reference` renders the
//! accumulation reference instead, through the same lens, and averages its frames in a
//! scene-referred hook.
//!
//! `scene-viewer SCENE [--camera NAME] [--hull] [--width W] [--fog DENSITY,FALLOFF]
//! [--no-reconstruction] [--reference] [--photons N] [--ev100 EV] [--frames N] [--headless]
//! [--out file.png]`: `.usd`, `.usda`, `.usdc` and `.usdz` files cook as USD, `.gltf` and `.glb`
//! as glTF. The camera is the scene's camera `NAME`, by its name or the end of its USD prim path,
//! or its only one; a scene with no camera is seen from one that frames what it places. `--hull`
//! cooks a stage's Catmull-Clark meshes as their control faces. The image is `W` pixels wide,
//! 1920 unless told otherwise, and as tall as the camera's aspect makes it, 16:9 where the
//! camera leaves it to the output. `--fog` adds height fog whose extinction at the ground is
//! `DENSITY` per meter, falling by e over `FALLOFF` m. `--no-reconstruction` shows real time's
//! own frames, without ray reconstruction. `--photons` sets the reference's caustic photons each
//! frame, 0 leaving caustics to BSDF rays. `--ev100` fixes the exposure, which is automatic
//! without it. Headless runs render [`HEADLESS_FRAMES`] frames, or [`REFERENCE_FRAMES`] with
//! `--reference`, unless told otherwise, and write the last as a PNG; a windowed run needs
//! `--frames` to write one. The log gives the time per frame once exposure has settled.
//!
//! The viewer places the cage of the model a stage's partitions cook into, as no partition does.
//! A stage with Catmull-Clark meshes in other models, such as instancer prototypes and rigs,
//! cooks them all as polygons instead, with a warning. Posed pages and models, such as skinned
//! meshes and rigs, are left out, with a warning, and the sky takes at most [`MAX_SKY_LIGHTS`]
//! suns.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use orr::orr_gpu::{Format, QueueKind, TextureDesc, TextureMemory, TextureUsage, TimelinePoint};
use orr::orr_pack::layout::{CameraFrame, CameraSource, LayoutInfo};
use orr::orr_pack::model::ModelInfo;
use orr::orr_pack::{Aabb, Archive, AssetId, Class, Target, names};
use orr::orr_scene::SubdDesc;
use orr::{
    AccumulatedImage, Accumulator, DepthOfField, Display, DisplayRequest, Exposure, Focus,
    FrameDesc, GroupKind, GroupWriter, HookPass, InstanceFlags, Layout, Lens, Light, LitView,
    PackSource, PartitionRef, ProducerId, Projection, Reconstruction, ReferenceSettings, Renderer,
    RendererDesc, SceneDesc, SceneLightingSettings, ScreenshotRequest, TextureFilter, ThinLens,
    TransformGroupDesc, ViewHooks, ViewLighting, ViewOutput, ViewTarget,
};
use orr_atmosphere::{Aerosol, Atmosphere, AtmosphereState, HeightFog, MAX_SKY_LIGHTS};
use orr_cook::{ArchiveSpec, AssetSpec, GltfSettings, Manifest, Source, Subdivision, UsdSettings};
use orr_examples::linked::KERNELS;
use orr_examples::scene::{FOV_Y, sun};
use orr_examples::window::Window;
use orr_examples::{
    Options, assert_clean, device, enable_reconstruction, entry_head, fixed_time, mount_at,
};
use orr_math::camera::rh::view;
use orr_math::{Affine3, DVec3, Vec3};

const HEADLESS_FRAMES: u64 = 240;
const REFERENCE_FRAMES: u64 = 1024;
const WIDTH: u32 = 1920;
/// The output's width over height where the camera leaves it to the output.
const ASPECT: f32 = 16.0 / 9.0;
/// The name of the asset the scene cooks to.
const ASSET: &str = "scene";
/// The direction from a scene without a camera to the camera that frames it: in front, to the
/// right and above.
const FRAMING_VIEW: Vec3 = Vec3::new(0.5, 0.35, 1.0);
/// The frame id the scene is created after, so that headless runs repeat.
const FIRST_FRAME: u64 = 8;
/// The reference's bounces and dielectric vertices.
const REFERENCE_DEPTH: u32 = 64;
/// Frames before the reference's mean starts and frames are timed, while auto exposure settles.
const SETTLE_FRAMES: u32 = 30;
/// The real-time depth of field's largest circle of confusion, as a share of the output width.
const MAX_COC: f32 = 0.02;
/// The clusters the tessellator may dice a stage's subdivision cages into for each 1920 by 960
/// pixels of output; the dicing rate follows the output's pixels.
const CAGE_CLUSTERS: u32 = 16_384;
/// The most vertices of a diced cluster.
const CLUSTER_VERTICES: u32 = 78;

fn main() {
    let options = Options::from_args();
    let scene_path = scene_path(&options);
    let width: u32 = options
        .value("--width")
        .map_or(WIDTH, |w| w.parse().expect("--width takes a pixel count"));
    let fog = options.value("--fog").map(|f| {
        let [density, falloff_height] = f
            .split(',')
            .map(|v| v.parse().expect("--fog takes DENSITY,FALLOFF"))
            .collect::<Vec<f32>>()
            .try_into()
            .expect("--fog takes DENSITY,FALLOFF");
        HeightFog {
            density,
            falloff_height,
            base_height: 0.0,
            albedo: Vec3::splat(0.95),
            droplet_diameter: 10.0,
        }
    });
    let reference = options.has("--reference");
    let exposure = options
        .value("--ev100")
        .map_or_else(Exposure::default, |e| Exposure::Manual {
            ev100: e.parse().expect("--ev100 takes a number"),
        });

    let gpu = device();
    let (pack, cage) = cook(&scene_path, options.has("--hull"));
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    let reconstruction =
        !reference && !options.has("--no-reconstruction") && enable_reconstruction(&mut renderer);
    log::info!(
        "ray reconstruction {}",
        if reconstruction { "on" } else { "off" }
    );
    let _workers = orr_examples::Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(
        &mut renderer,
        PackSource::Memory(Arc::clone(&pack)),
        FIRST_FRAME,
    );
    let layout = renderer
        .layout(mount, AssetId::from_name(&names::layout(ASSET)))
        .expect("the scene's layout");
    let cage = cage.then(|| {
        renderer
            .model(
                mount,
                AssetId::from_name(&names::ModelName::WHOLE.entry(ASSET)),
            )
            .expect("the stage's model")
    });
    let camera =
        pick_camera(&layout, options.value("--camera")).unwrap_or_else(|| framing_camera(&pack));
    log::info!("camera {}", camera.name);
    let aspect = camera.frame.aspect().unwrap_or(ASPECT);
    let extent = [width, (width as f32 / aspect).round() as u32];
    let cage_clusters = CAGE_CLUSTERS * (extent[0] * extent[1]).div_ceil(1920 * 960);
    // The camera's lens: a thin lens for the reference, and depth of field over the real-time
    // image.
    let (thin_lens, lens) = match camera.frame {
        CameraFrame::Film {
            focal_length,
            aperture,
            f_stop,
            focus_distance,
        } => {
            let thin_lens = (f_stop > 0.0).then_some(ThinLens {
                aperture_radius: focal_length / (2.0 * f_stop),
                focus_distance,
            });
            let lens = Lens {
                sensor_width_mm: aperture[0] * 1000.0,
                sensor_height_mm: aperture[1] * 1000.0,
                shutter: 0.0,
                depth_of_field: (f_stop > 0.0 && !reference).then_some(DepthOfField {
                    f_number: f_stop,
                    focus: Focus::Manual {
                        distance_m: focus_distance,
                    },
                    blades: 0,
                    round_at_f_number: 0.0,
                    max_coc: MAX_COC,
                }),
                ..Lens::default()
            };
            (thin_lens, lens)
        }
        CameraFrame::Fov { .. } => (
            None,
            Lens {
                shutter: 0.0,
                ..Lens::default()
            },
        ),
    };

    let mut window =
        (!options.headless).then(|| Window::new("orr scene-viewer", extent[0], extent[1]));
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
    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let mut sky = AtmosphereState::new(
        gpu,
        &Atmosphere {
            // Clean air, so the sky away from the sun stays blue at dusk.
            aerosol: Aerosol::clean_continental(),
            height_fog: fog,
            ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
        },
        0,
    )
    .expect("atmosphere");
    // The suns are in the sky from the first frame that records it.
    sky.skip_fades();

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
    let mut suns = Vec::new();
    for (partition, p) in layout.partitions.iter().enumerate() {
        let id = w
            .add_partition(&PartitionRef {
                layout: &layout,
                partition,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: f32::INFINITY,
                animation_range: 0.0,
                user_tag: 0,
            })
            .expect("partition");
        let ids = w.partition_lights(id).expect("the partition's lights");
        suns.extend(
            p.lights
                .iter()
                .zip(ids)
                .filter(|(l, _)| matches!(l.light, Light::Directional(_)))
                .map(|(_, id)| id),
        );
        if !p.posed_pages.is_empty() || !p.posed.is_empty() {
            log::warn!(
                "partition {partition}: {} posed pages and {} posed models, such as skinned \
                 meshes and rigs, are left out",
                p.posed_pages.len(),
                p.posed.len()
            );
        }
    }
    if layout
        .partitions
        .iter()
        .all(|p| p.lights.is_empty() && p.domes.is_empty())
    {
        log::info!("the scene has no lights, emissive surfaces aside, so the sky has a sun");
        suns.push(w.add_light(&sun()).expect("sun"));
    }
    if suns.len() > MAX_SKY_LIGHTS {
        log::warn!(
            "the sky takes {MAX_SKY_LIGHTS} of the scene's {} distant lights as suns",
            suns.len()
        );
        suns.truncate(MAX_SKY_LIGHTS);
    }
    if let Some(model) = cage {
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("the cage's transform");
        w.transforms(group, 0, 1).expect("the cage's transform")[0] = Affine3::IDENTITY.into();
        w.set_subd(
            ProducerId(0),
            Some(&SubdDesc {
                model,
                transform: (group, 0),
                max_clusters: cage_clusters,
                max_vertices: cage_clusters * CLUSTER_VERTICES,
                ..SubdDesc::default()
            }),
        )
        .expect("the stage's cage");
    }
    sky.set_lights(&suns);
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);
    f.end().expect("end frame");

    let headless_target = options.headless.then(|| {
        gpu.create_texture(
            &TextureDesc::d2(
                Format::Rgba8Unorm,
                extent[0],
                extent[1],
                TextureUsage::STORAGE | TextureUsage::SAMPLED,
            ),
            TextureMemory::Dedicated,
            "scene-viewer target",
        )
        .expect("headless target")
    });
    let mut average = Accumulator::new(
        gpu,
        desc.frames_in_flight,
        SETTLE_FRAMES,
        AccumulatedImage::Mean,
    )
    .expect("accumulator");
    let lighting = if reference {
        let photons = options.value("--photons").map_or_else(
            || ReferenceSettings::default().photons,
            |n| n.parse().expect("--photons takes a count"),
        );
        ViewLighting {
            max_bounces: REFERENCE_DEPTH,
            dielectric_depth: REFERENCE_DEPTH,
            reference: Some(ReferenceSettings {
                lens: thin_lens,
                photons,
                ..ReferenceSettings::default()
            }),
            ..ViewLighting::default()
        }
    } else {
        ViewLighting::default()
    };
    let output = ViewOutput {
        exposure,
        reconstruction: if reconstruction {
            Reconstruction::Dlaa
        } else {
            Reconstruction::Off
        },
        ..ViewOutput::default()
    };
    let frames = options.frames.or_else(|| {
        options.headless.then_some(if reference {
            REFERENCE_FRAMES
        } else {
            HEADLESS_FRAMES
        })
    });
    let capture = options.headless || options.out.is_some();
    let mut last: Option<(u64, TimelinePoint)> = None;
    // When the frames after the first `SETTLE_FRAMES` started, to time them.
    let mut timed = None;
    let mut rendered = 0;
    for i in 0.. {
        if frames.is_some_and(|n| i >= n) {
            break;
        }
        if i == u64::from(SETTLE_FRAMES) {
            timed = Some((i, std::time::Instant::now()));
        }
        if reference && i % 64 == 0 {
            log::info!("{} frames in the mean", average.frames());
        }
        if let Some(w) = window.as_mut()
            && !w.pump_showing_paths(&renderer)
        {
            break;
        }
        let final_frame = frames.is_some_and(|n| i + 1 == n);
        rendered = i + 1;
        frame += 1;
        let mut f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame),
                scenes: &listed,
                display: display.as_mut(),
            })
            .expect("begin frame");
        let id = f.id();
        let (view_extent, target) = match (&headless_target, f.display()) {
            (Some(t), _) => (extent, ViewTarget::Texture(t)),
            (None, Some((_, extent))) => (extent, ViewTarget::Display),
            (None, None) => {
                last = Some((id, f.end().expect("end frame")));
                continue;
            }
        };
        f.scene(scene)
            .expect("scene writer")
            .set_focus(camera.position);
        let view = LitView {
            scene,
            history,
            position: camera.position,
            rotation: camera.rotation,
            projection: Projection {
                fov_y: camera.frame.fov_y(),
                near: camera.near,
            },
            lens,
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: (capture && final_frame)
                .then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target,
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c| sky.record(c, &[]).expect("sky passes"))
            .expect("update scenes");
        let mut average = average
            .hook(id, view_extent, false)
            .expect("accumulate hook");
        let mut hooks = ViewHooks {
            scene_referred: reference
                .then_some(&mut average as &mut dyn FnMut(&mut HookPass<'_, '_>)),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        last = Some((id, f.end().expect("end frame")));
    }

    if let Some(d) = display.as_ref() {
        d.wait_idle();
    }
    if let Some((_, point)) = last {
        gpu.queue(QueueKind::Render)
            .expect("render queue")
            .wait(point, Duration::from_secs(30))
            .expect("wait");
    }
    if let Some((first, started)) = timed.filter(|&(first, _)| rendered > first) {
        let frames = rendered - first;
        log::info!(
            "{:.1} ms per frame over the last {frames} frames",
            started.elapsed().as_secs_f64() * 1000.0 / frames as f64
        );
    }
    let captured = last
        .filter(|_| capture)
        .and_then(|(id, _)| renderer.screenshots(history, id).pop())
        .map(|shot| orr_examples::Capture::from_screenshot(&shot));
    if let Some(c) = captured {
        let path = options.out_path("scene-viewer");
        c.save_png(&path);
        log::info!("wrote {}", path.display());
    }
    drop(average);
    drop(headless_target);
    drop(sky);
    drop(display);
    drop(renderer);
    drop(window);
    gpu.collect_garbage();
    assert_clean();
}

/// Cooks the scene at `path` into a pack in memory, logging what the cook warned of. A stage's
/// Catmull-Clark meshes cook as cages unless `hull`, or unless a model the viewer doesn't place
/// holds one; they then cook as polygons. Also returns whether the pack holds the cage the viewer
/// places.
fn cook(path: &Path, hull: bool) -> (Arc<[u8]>, bool) {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase);
    let usd = match ext.as_deref() {
        Some("usd" | "usda" | "usdc" | "usdz") => true,
        Some("gltf" | "glb") => false,
        _ => panic!(
            "{}: scene-viewer reads .usd, .usda, .usdc, .usdz, .gltf and .glb files",
            path.display()
        ),
    };
    // The pack and the cook's warnings.
    let cook_source = |source| {
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(
                Target::Memory,
                vec![AssetSpec {
                    name: ASSET.into(),
                    source,
                }],
            )],
        };
        orr_cook::cook(&manifest, &Default::default()).map(|mut cooked| {
            let warnings: Vec<String> = cooked
                .report
                .assets
                .iter()
                .flat_map(|a| a.warnings.iter().cloned())
                .collect();
            (
                cooked.memory.pop().expect("the cook wrote a pack"),
                warnings,
            )
        })
    };
    let cook_usd = |subdivision| {
        cook_source(Source::Usd {
            path: path.to_owned(),
            settings: UsdSettings {
                subdivision,
                ..UsdSettings::default()
            },
        })
        .unwrap_or_else(|e| {
            let hint = if subdivision == Subdivision::Cage {
                "; --hull cooks Catmull-Clark meshes as polygons"
            } else {
                ""
            };
            panic!("cooking {}: {e}{hint}", path.display())
        })
    };
    let ((pack, warnings), cage) = if !usd {
        if hull {
            log::warn!("--hull applies to USD stages only");
        }
        let source = Source::Gltf {
            path: path.to_owned(),
            settings: GltfSettings::default(),
        };
        let cooked =
            cook_source(source).unwrap_or_else(|e| panic!("cooking {}: {e}", path.display()));
        (cooked, false)
    } else if hull {
        (cook_usd(Subdivision::Hull), false)
    } else {
        let cooked = cook_usd(Subdivision::Cage);
        let (whole, others) = cages(&cooked.0);
        match others.first() {
            Some(other) => {
                log::warn!(
                    "{other}: the viewer places only the stage's own cage, so its Catmull-Clark \
                     meshes cook as polygons"
                );
                (cook_usd(Subdivision::Hull), false)
            }
            None => (cooked, whole),
        }
    };
    for warning in &warnings {
        log::warn!("{warning}");
    }
    (pack, cage)
}

/// Whether the pack holds a cage of the model the stage's partitions cook into, which the viewer
/// places as no partition does, and the other cages it holds, which nothing would place.
fn cages(pack: &Arc<[u8]>) -> (bool, Vec<String>) {
    let archive = Archive::from_memory(Arc::clone(pack)).expect("the cooked pack");
    let placed = AssetId::from_name(&names::ModelName::WHOLE.subd(ASSET));
    let mut whole = false;
    let mut others = Vec::new();
    for e in archive.entries() {
        if Class::from_u16(e.class) != Some(Class::Subd) {
            continue;
        }
        if e.id == placed {
            whole = true;
        } else {
            others.push(archive.name(e).to_owned());
        }
    }
    (whole, others)
}

/// The scene's camera `name`, by its name or the end of its USD prim path, or its only camera;
/// `None` for a scene with no camera and no `name`.
fn pick_camera(layout: &Layout, name: Option<&str>) -> Option<CameraSource> {
    let cameras: Vec<&CameraSource> = layout.partitions.iter().flat_map(|p| &p.cameras).collect();
    let names = || cameras.iter().map(|c| c.name.as_str()).collect::<Vec<_>>();
    let picked: Vec<&&CameraSource> = match name {
        Some(n) => match cameras.iter().find(|c| c.name == n) {
            Some(c) => vec![c],
            None => cameras
                .iter()
                .filter(|c| c.name.ends_with(&format!("/{n}")))
                .collect(),
        },
        None => cameras.iter().collect(),
    };
    match (picked.as_slice(), name) {
        ([c], _) => Some((**c).clone()),
        ([], None) => None,
        ([], Some(n)) => panic!("no camera {n} among {:?}", names()),
        (_, Some(n)) => panic!(
            "{n} names several cameras: {:?}",
            picked.iter().map(|c| &c.name).collect::<Vec<_>>()
        ),
        (_, None) => panic!(
            "the scene has cameras {:?}; pick one with --camera",
            names()
        ),
    }
}

/// A camera that frames the bounds of what the scene places without an instancer or a pose,
/// from [`FRAMING_VIEW`], for a scene with no camera.
fn framing_camera(pack: &Arc<[u8]>) -> CameraSource {
    let archive = Archive::from_memory(Arc::clone(pack)).expect("the cooked pack");
    let head = |name: &str| entry_head(&archive, AssetId::from_name(name));
    let layout = LayoutInfo::parse(&head(&names::layout(ASSET)).expect("the scene's layout"))
        .expect("the scene's layout");
    let posed: Vec<AssetId> = layout
        .partitions
        .iter()
        .flat_map(|p| p.posed.clone())
        .collect();
    let mut bounds = Aabb::EMPTY;
    for m in std::iter::once(names::ModelName::WHOLE).chain(
        (0..layout.partitions.len() as u32)
            .map(|p| names::ModelName::new(names::ModelBase::Partition(p))),
    ) {
        let name = m.entry(ASSET);
        if let Some(h) = head(&name).filter(|_| !posed.contains(&AssetId::from_name(&name))) {
            bounds.union(&ModelInfo::parse(&h).expect("a model").header.bounds);
        }
    }
    assert!(
        bounds != Aabb::EMPTY,
        "the scene has no camera and nothing outside instancers and rigs to frame; give it a camera"
    );
    let (lo, hi) = (Vec3::from(bounds.min), Vec3::from(bounds.max));
    let center = (lo + hi) * 0.5;
    let radius = ((hi - lo).length() * 0.5).max(0.01);
    let distance = radius / (FOV_Y * 0.5).sin();
    let eye = center + FRAMING_VIEW.normalize() * distance;
    CameraSource {
        name: "framing".into(),
        position: eye.as_dvec3(),
        rotation: view::look_at_quat(eye, center, Vec3::Y).inverse(),
        near: distance * 1e-3,
        frame: CameraFrame::Fov {
            fov_y: FOV_Y,
            aspect: None,
        },
    }
}

/// The scene's path: the first of the example's own arguments that is neither a flag nor a
/// flag's value.
fn scene_path(options: &Options) -> PathBuf {
    const TAKE_VALUES: [&str; 5] = ["--camera", "--width", "--fog", "--photons", "--ev100"];
    let mut args = options.rest.iter();
    while let Some(a) = args.next() {
        if TAKE_VALUES.contains(&a.as_str()) {
            args.next();
        } else if !a.starts_with("--") {
            return PathBuf::from(a);
        }
    }
    panic!("usage: scene-viewer SCENE [options]");
}
