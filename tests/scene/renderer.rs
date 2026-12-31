//! The frame through `orr::Renderer`: frames with no scene and no view, a scene frame with
//! a view, a consumer pipeline that hot reload replaces, views whose transient targets share
//! memory, the glare and depth of field a view's lens asks for, exposure and ray
//! reconstruction's resets across a camera cut, traced views beside the frame before, views while
//! the path kernels compile, the path mask a view asks for, the independence of a view's seeds,
//! the box filter its jitter gives a converged reference, and views that share a frame.

use std::assert_matches;
use std::cell::Cell;
use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use orr::lighting::{ReferenceSettings, SceneLightingSettings, ViewLighting, WorldCacheSettings};
use orr::output::{
    AutoExposure, AutoWhiteBalance, DofPath, Exposure, GlareMethod, GuideReads, HookPass,
    LocalExposure, OutputDebug, PostQuality, Reconstruction, ReconstructionBackend,
    ReconstructionFeature, ReconstructionInputs, ReconstructionMode, ReconstructionSupport,
    UpscaleQuality, ViewOutput,
};
use orr::scene::{
    ArenaReport, DepthOfField, DirectionalLight, DiscProfile, Focus, FrameTime, Glare, GroupKind,
    GroupWriter, InstanceFlags, InstancePageRef, InstancesDesc, Lens, Light, LightId, PageId,
    PipelineId, Projection, ReloadReport, RendererDesc, SceneDesc, SceneId, TextureFilter,
    TransformGroupDesc, TransparencyPass, ViewDesc,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{
    ArchiveSpec, AssetSpec, Instances, Linear, Manifest, MeshInput, MeshSettings, Placement,
    PrototypeSpec, SectionSpec, Source,
};
use orr_gpu::{
    Allocation, CommandList, Device, Format, GpuPtr, Hazards, MemoryKind, QueueKind, SpecData,
    Stages, TextureDesc, TextureMemory, TextureRegion, TextureUsage,
};
use orr_math::{Affine3, DVec3, Quat, UVec2, Vec2, Vec3};
use orr_pack::material::Material;
use orr_pack::{Archive, AssetId, Class, Entry, Span, Target};
use orr_scene::testing::{assert_clean, device, read_buffer, read_texture, renderer_desc, wait};
use tests::scene::hot::fill;
use tests::scene::{Workers, crop, focus, mount_pack, time};

#[test]
fn empty_frames_and_scene_frames_submit_in_order() {
    let desc = renderer_desc();
    let mut r = Renderer::new(device(), desc).unwrap();
    let mut ids = Vec::new();
    let mut last = None;
    for i in 0..4 {
        let f = r
            .begin_frame(FrameDesc {
                time: FrameTime {
                    absolute: f64::from(i) / 60.0,
                    delta: 1.0 / 60.0,
                },
                scenes: &[],
                display: None,
            })
            .unwrap();
        ids.push(f.id());
        last = Some(f.end().unwrap());
    }
    assert_eq!(ids, [1, 2, 3, 4]);

    let s = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_raster_view_history().unwrap();
    let list = [s];
    for i in 0..3 {
        let mut f = r
            .begin_frame(FrameDesc {
                time: FrameTime::default(),
                scenes: &list,
                display: None,
            })
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        f.probe(history, [1279, 719]);
        f.raster_view(&ViewDesc {
            scene: s,
            history,
            position: DVec3::new(f64::from(i) * 700.0, 2.0, 0.0),
            rotation: Quat::IDENTITY,
            projection: Projection::Centered {
                fov_y: 1.0,
                near: 0.1,
            },
            lens: Lens::default(),
            render_extent: UVec2::new(1280, 720),
            output_extent: UVec2::new(2560, 1440),
            jitter: Vec2::ZERO,
            camera_cut: false,
            mip_bias: 0.0,
            texture_filter: TextureFilter::Hardware,
            sample_index: 0,
            seed: 0,
        })
        .unwrap();
        last = Some(f.end().unwrap());
    }
    wait(last.unwrap());
    // A view only rasterized has no output, so its probe is in render pixels.
    let probe = r.probes(history, 7).pop().unwrap();
    assert_eq!(probe.output_pixel, [1279, 719]);
    assert_eq!(probe.output_extent, [1280, 720]);
    let f = r
        .begin_frame(FrameDesc {
            time: FrameTime::default(),
            scenes: &[],
            display: None,
        })
        .unwrap();
    wait(f.end().unwrap());
    let stats = r.stats();
    assert_eq!(stats.frame, 7);
    let steps: Vec<&str> = stats.cpu.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        steps,
        [
            "wait",
            "begin_frame",
            "write",
            "update_scenes",
            "raster_view",
            "end"
        ]
    );
    assert!(stats.gpu.iter().any(|p| p.name == "rebase"));
    assert_clean();
}

const FILLED: u64 = 64;

/// One frame that dispatches `fill` into `out`: what hot reload applied at its step 1 and
/// the values it wrote.
fn fill_frame(
    r: &mut Renderer,
    s: SceneId,
    pipeline: PipelineId,
    out: GpuPtr<u32>,
) -> (Vec<ReloadReport>, Vec<u32>) {
    let list = [s];
    let mut f = r
        .begin_frame(FrameDesc {
            time: FrameTime::default(),
            scenes: &list,
            display: None,
        })
        .unwrap();
    let reloads = f.reloads().to_vec();
    f.update_scenes(&mut |c| {
        let root = c
            .put_root(&fill::Root {
                out,
                count: FILLED as u32,
                pad: 0,
            })
            .unwrap();
        c.cmd.dispatch(c.pipeline(pipeline), root, [1, 1, 1]);
    })
    .unwrap();
    wait(f.end().unwrap());
    (reloads, read_buffer(out, FILLED))
}

/// Writes `text` over the kernel and runs frames until hot reload reports on it.
fn edit(
    path: &Path,
    text: &str,
    r: &mut Renderer,
    s: SceneId,
    pipeline: PipelineId,
    out: GpuPtr<u32>,
) -> (ReloadReport, Vec<u32>) {
    fs::write(path, text).unwrap();
    let deadline = Instant::now() + tests::gpu::load_patience();
    while Instant::now() < deadline {
        let (reports, values) = fill_frame(r, s, pipeline, out);
        let report = reports.into_iter().find(|rep| match rep {
            ReloadReport::Swapped { kernel, .. } | ReloadReport::Rejected { kernel, .. } => {
                *kernel == fill::MODULE.name
            }
        });
        if let Some(report) = report {
            return (report, values);
        }
    }
    panic!("no reload of {}", fill::MODULE.name);
}

#[test]
fn editing_a_kernel_body_swaps_its_pipeline_and_bad_edits_keep_the_old_one() {
    let hot = test_util::hot::Editable::new(&fill::MODULE, "fill.slang");
    let path = hot.src.join("fill.slang");
    let original = fs::read_to_string(&path).unwrap();
    let mut r = Renderer::new(device(), renderer_desc()).unwrap();
    let loading = r.loading();
    let worker = std::thread::spawn({
        let loading = Arc::clone(&loading);
        move || loading.run_worker()
    });
    let pipeline = r
        .compute_pipeline(hot.module(&fill::MODULE), "main", SpecData::default())
        .unwrap();
    let s = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let out = device()
        .gpu_malloc::<u32>(MemoryKind::DeviceLocal, FILLED, "fill")
        .unwrap();
    let (_, values) = fill_frame(&mut r, s, pipeline, out.gpu());
    assert!(values.iter().all(|&v| v == 1), "{values:?}");

    let two = original.replace("root.out[id.x] = 1;", "root.out[id.x] = 2;");
    assert_ne!(two, original);
    let (report, values) = edit(&path, &two, &mut r, s, pipeline, out.gpu());
    assert_eq!(
        report,
        ReloadReport::Swapped {
            kernel: "fill",
            pipelines: 1
        }
    );
    assert!(values.iter().all(|&v| v == 2), "{values:?}");

    let broken = two.replace("= 2;", "= 2 +;");
    let (report, values) = edit(&path, &broken, &mut r, s, pipeline, out.gpu());
    let ReloadReport::Rejected { reason, .. } = report else {
        panic!("a syntax error swapped the pipeline");
    };
    assert!(reason.contains("fill.slang:19:"), "{reason}");
    assert!(values.iter().all(|&v| v == 2), "{values:?}");

    let wider = two.replace(
        "uint pad;",
        "uint pad;
    float4 tint;",
    );
    let (report, values) = edit(&path, &wider, &mut r, s, pipeline, out.gpu());
    let ReloadReport::Rejected { reason, .. } = report else {
        panic!("a root edit swapped the pipeline");
    };
    assert!(reason.contains("rebuild required"), "{reason}");
    assert!(values.iter().all(|&v| v == 2), "{values:?}");

    loading.stop_workers();
    worker.join().unwrap();
    drop(r);
    assert_clean();
}

/// Triangles of the quad over `corners`, in order around its edge, facing `normal`.
pub(super) fn quad(m: &mut MeshInput, corners: [Vec3; 4], normal: Vec3) {
    let first = m.positions.len() as u32;
    m.positions.extend(corners);
    m.normals.extend([normal; 4]);
    let [a, b, c, _] = corners;
    let order = if (b - a).cross(c - a).dot(normal) >= 0.0 {
        [0, 1, 2, 0, 2, 3]
    } else {
        [0, 2, 1, 0, 3, 2]
    };
    m.indices.extend(order.map(|i| first + i));
}

/// A 1 m cube centered on the origin.
fn cube() -> MeshInput {
    let mut cube = MeshInput::default();
    for axis in 0..3 {
        for sign in [-1.0f32, 1.0] {
            let n = Vec3::AXES[axis] * sign;
            let (u, v) = (Vec3::AXES[(axis + 1) % 3], Vec3::AXES[(axis + 2) % 3]);
            let (c, u, v) = (0.5 * n, 0.5 * u, 0.5 * v);
            quad(&mut cube, [c - u - v, c + u - v, c + u + v, c - u + v], n);
        }
    }
    cube
}

/// A pack of `models`, each a mesh with one material.
pub(super) fn pack_of<const N: usize>(models: [(&str, MeshInput, Material); N]) -> Arc<[u8]> {
    pack_with(models, Vec::new())
}

/// An instance page of one copy of `model` at the origin that wears `material` on its section.
fn dressed_page(name: &str, model: &str, material: &str) -> AssetSpec {
    AssetSpec {
        name: name.into(),
        source: Source::Instances(Instances {
            records: vec![Placement {
                position: [0.0; 3],
                linear: Linear::Scaled {
                    rotation: [0.0, 0.0, 0.0, 1.0],
                    scale: [1.0; 3],
                },
                prototype: 0,
            }],
            prototypes: vec![PrototypeSpec {
                model: model.into(),
                sections: vec![SectionSpec {
                    material: Some(material.into()),
                    hidden: false,
                }],
                ..PrototypeSpec::default()
            }],
            ..Instances::default()
        }),
    }
}

/// A pack of `models`, each a mesh with one material, and `others`.
fn pack_with<const N: usize>(
    models: [(&str, MeshInput, Material); N],
    others: Vec<AssetSpec>,
) -> Arc<[u8]> {
    let model = |(name, mut mesh, material): (&str, MeshInput, Material)| {
        mesh.sections = vec![Span {
            first: 0,
            count: mesh.indices.len() as u32,
        }];
        AssetSpec {
            name: name.into(),
            source: Source::Mesh {
                mesh,
                materials: vec![material],
                settings: MeshSettings::default(),
            },
        }
    };
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(
            Target::Memory,
            models.into_iter().map(model).chain(others).collect(),
        )],
    };
    orr_cook::cook(&manifest, &Default::default())
        .unwrap()
        .memory
        .remove(0)
}

/// A pack of an 8 m floor and a 1 m box.
fn floor_and_box() -> Arc<[u8]> {
    floor_and_box_of(Material {
        base_color: [0.8, 0.2, 0.1],
        specular_roughness: 0.5,
        ..Material::default()
    })
}

/// A pack of an 8 m diffuse floor and a 1 m box of `material`.
fn floor_and_box_of(material: Material) -> Arc<[u8]> {
    let mut floor = MeshInput::default();
    let corners = [(-4.0, -4.0), (4.0, -4.0), (4.0, 4.0), (-4.0, 4.0)];
    quad(
        &mut floor,
        corners.map(|(x, z)| Vec3::new(x, 0.0, z)),
        Vec3::Y,
    );
    let floor_material = Material {
        base_color: [0.5; 3],
        specular_roughness: 0.5,
        ..Material::default()
    };
    pack_of([("floor", floor, floor_material), ("box", cube(), material)])
}

/// The EV100 at which [`lamp`] exposes to [`LAMP_EXPOSED`].
const LAMP_EV100: f32 = 14.0;
/// Past the display's white, so glare spreads most of it; the headless image clips it at 1.
const LAMP_EXPOSED: f32 = 8.0;

/// How far [`view_of`]'s eye sees [`lamp`] from for its near face to span `face` of 240 pixels, an
/// even count, with its edges on pixel edges, where no sample of the view's jitter falls on an
/// edge.
fn lamp_eye_distance(face: f64) -> f64 {
    // The face over its pixels, at a focal length of 120 pixels over tan(fov_y / 2).
    0.5 + 120.0 / (face * 0.5f64.tan())
}

/// A pack of a 1 m cube that only emits.
fn lamp() -> Arc<[u8]> {
    pack_of([(
        "lamp",
        cube(),
        Material {
            base_color: [0.0; 3],
            emission_color: [1.0; 3],
            emission_luminance: LAMP_EXPOSED / orr_output::exposure_from_ev100(LAMP_EV100),
            ..Material::default()
        },
    )])
}

/// Places `pack`'s floor and box, a sun and the focus in `scene`; returns the sun's id.
fn place_floor_and_box(
    f: &orr::Frame<'_>,
    scene: SceneId,
    models: [orr::scene::ModelId; 2],
) -> LightId {
    let mut s = f.scene(scene).unwrap();
    let group = s
        .create_transform_group(&TransformGroupDesc {
            count: 2,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .unwrap();
    let raised = Affine3::from_translation(Vec3::new(0.0, 0.5, 0.0));
    s.transforms(group, 0, 2)
        .unwrap()
        .copy_from_slice(&[Affine3::IDENTITY.into(), raised.into()]);
    for (first, model) in models.into_iter().enumerate() {
        s.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: first as u32,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: 1000.0,
            animation_range: 0.0,
            user_tag: 0,
        })
        .unwrap();
    }
    let sun = s.add_light(&sun()).unwrap();
    f.add_focus(scene, focus(DVec3::ZERO)).unwrap();
    sun
}

/// The light of [`place_floor_and_box`], the scene's only one.
fn sun() -> Light {
    Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(0.3, 0.8, 0.5).normalize(),
        illuminance: Vec3::splat(50_000.0),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    })
}

/// The view of `scene` from `eye`, looking at the origin, rendered into `image`.
pub(super) fn view_of<'a>(
    scene: SceneId,
    history: orr::scene::ViewHistoryId,
    eye: DVec3,
    image: &'a orr_gpu::Texture,
) -> LitView<'a> {
    LitView {
        scene,
        history,
        position: eye,
        rotation: orr_math::camera::rh::view::look_at_quat(eye.as_vec3(), Vec3::ZERO, Vec3::Y)
            .inverse(),
        projection: Projection::Centered {
            fov_y: 1.0,
            near: 0.05,
        },
        lens: Lens::default(),
        camera_cut: false,
        not_rendering_scene: false,
        screenshot: None,
        texture_filter: TextureFilter::Hardware,
        target: ViewTarget::Texture(image),
    }
}

/// Lighting whose views of up to 512 pixels a side run one update path a frame, so that two renders
/// of the same frames give the same bytes. The world cache sums its samples in floats, in whatever
/// order the threads that add them run, and only those of one path come in the same order each time.
fn one_update_path() -> SceneLightingSettings {
    SceneLightingSettings {
        world_cache: WorldCacheSettings {
            update_block: 512,
            ..WorldCacheSettings::default()
        },
        ..SceneLightingSettings::default()
    }
}

/// Four frames of `pack`'s floor and box through `render_view` into an RGBA16F texture, the
/// camera moving: the first and last without hooks, the others with every hook. Returns
/// each frame's image and the view's arena after a frame with hooks.
fn hooked_frames(pack: &Arc<[u8]>, alias: bool) -> (Vec<Vec<u8>>, ArenaReport) {
    let d = device();
    let desc = RendererDesc {
        alias_view_targets: alias,
        ..renderer_desc()
    };
    let mut r = Renderer::new(d, desc).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, pack, &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &one_update_path())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let [w, h] = [320, 240];
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, w, h, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();

    let mut images = Vec::new();
    let mut report = None;
    for i in 0..4 {
        frame += 1;
        let listed = [scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if i == 0 {
            place_floor_and_box(&f, scene, models);
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let hooked = i == 1 || i == 2;
        let mut transparency = |_: &mut TransparencyPass<'_, '_>, _| {};
        let mut scene_referred = |_: &mut HookPass<'_, '_>| {};
        let mut display_linear = |_: &mut HookPass<'_, '_>| {};
        let mut hooks = if hooked {
            ViewHooks {
                transparency: Some(&mut transparency),
                scene_referred: Some(&mut scene_referred),
                display_linear: Some(&mut display_linear),
                ui: None,
                opaque: None,
            }
        } else {
            ViewHooks::default()
        };
        let eye = DVec3::new(0.2 * f64::from(i), 2.0, 4.0);
        f.render_view(
            &view_of(scene, history, eye, &image),
            &ViewLighting::default(),
            &ViewOutput::default(),
            &mut hooks,
        )
        .unwrap();
        wait(f.end().unwrap());
        images.push(read_texture(
            &image,
            &TextureRegion::whole_mip(image.desc(), 0),
        ));
        if hooked {
            report = r.view_arena_report(history);
        }
    }
    loading.stop_workers();
    worker.join().unwrap();
    (images, report.unwrap())
}

/// Renders `pack`'s floor and box into an RGBA16F texture: `waiting` frames before the path kernels
/// have compiled, with the camera elsewhere and every hook set, then `lit` frames with the camera
/// moving. With `black`, the waiting frames render the view; without, they render nothing, which
/// any view may do. Returns the images of each kind.
fn frames_around_the_compile(
    pack: &Arc<[u8]>,
    waiting: u32,
    black: bool,
    lit: u32,
) -> (Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let d = device();
    let desc = RendererDesc {
        try_cached_paths: false,
        ..renderer_desc()
    };
    let mut r = Renderer::new(d, desc).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, pack, &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    loading.stop_workers();
    worker.join().unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &one_update_path())
        .unwrap();
    assert!(!r.kernels_ready());
    let history = r.create_view_history().unwrap();
    let kernels = r.paths_outstanding();
    assert!(kernels > 0);
    let [w, h] = [320, 240];
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, w, h, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let listed = [scene];
    let (mut before, mut after) = (Vec::new(), Vec::new());
    for i in 0..waiting + lit {
        if i == waiting {
            // A view that rendered black asked for its own path pipelines beside the kernels,
            // which the wait for the kernels leaves to the view's first lit render.
            let asked = black && waiting > 0;
            assert_eq!(r.paths_outstanding() > kernels, asked);
            r.wait_paths().unwrap();
            assert!(r.kernels_ready());
            assert_eq!(r.paths_outstanding() > 0, asked);
        }
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if i == 0 {
            place_floor_and_box(&f, scene, models);
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let waited = i < waiting;
        if !waited || black {
            let (image_hooks, display_hooks) = (Cell::new(0), Cell::new(0));
            let mut transparency =
                |_: &mut TransparencyPass<'_, '_>, _| image_hooks.set(image_hooks.get() + 1);
            let mut scene_referred =
                |_: &mut HookPass<'_, '_>| image_hooks.set(image_hooks.get() + 1);
            let mut display_linear =
                |_: &mut HookPass<'_, '_>| display_hooks.set(display_hooks.get() + 1);
            let mut hooks = if waited {
                ViewHooks {
                    transparency: Some(&mut transparency),
                    scene_referred: Some(&mut scene_referred),
                    display_linear: Some(&mut display_linear),
                    ui: None,
                    opaque: None,
                }
            } else {
                ViewHooks::default()
            };
            let eye = if waited {
                DVec3::new(-3.0, 1.0, 2.0)
            } else {
                DVec3::new(0.2 * f64::from(i - waiting), 2.0, 4.0)
            };
            let view = view_of(scene, history, eye, &image);
            let lit = f
                .view_lit(
                    &view,
                    &ViewLighting::default(),
                    hooks.transparency.is_some(),
                )
                .unwrap();
            assert_eq!(lit, !waited);
            let rendered = f
                .render_view(
                    &view,
                    &ViewLighting::default(),
                    &ViewOutput::default(),
                    &mut hooks,
                )
                .unwrap();
            assert_eq!(rendered.compiling, waited);
            if waited {
                assert_eq!(image_hooks.get(), 0);
                assert_eq!(display_hooks.get(), 1);
            }
        }
        wait(f.end().unwrap());
        if !waited || black {
            let bytes = read_texture(&image, &TextureRegion::whole_mip(image.desc(), 0));
            if waited {
                before.push(bytes);
            } else {
                after.push(bytes);
            }
        }
    }
    (before, after)
}

#[test]
fn a_view_is_black_while_the_path_kernels_compile_and_then_renders_as_if_it_never_was() {
    let pack = floor_and_box();
    let (black, lit) = frames_around_the_compile(&pack, 3, true, 3);
    let (_, unwaited) = frames_around_the_compile(&pack, 3, false, 3);
    assert_eq!(black.len(), 3);
    for image in &black {
        // RGBA16F half floats: zero color and 1.0 alpha, as compose writes it.
        assert!(
            image.chunks(8).all(|t| t == [0, 0, 0, 0, 0, 0, 0x00, 0x3c]),
            "a view is not black while its kernels compile"
        );
    }
    let texel = &lit[0][..8];
    assert!(
        lit[0].chunks(8).any(|t| t != texel),
        "the view is one color"
    );
    for (i, (a, b)) in lit.iter().zip(&unwaited).enumerate() {
        assert!(a == b, "lit frame {i} differs after black frames");
    }
    assert_clean();
}

/// A copy fading between two steps of its chain is written with every triangle a candidate of
/// the rays that meet it. A scene of opaque materials says so from the moment a model has a
/// chain, which keeps candidate handling in the path pipelines made for it.
#[test]
fn a_chain_marks_its_scenes_for_ray_candidates() {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &floor_and_box(), &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    loading.stop_workers();
    worker.join().unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let listed = [scene];
    let coverage = orr_scene::SceneFeatures::COVERAGE;
    let mut features = |r: &mut Renderer, place: bool| {
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if place {
            place_floor_and_box(&f, scene, models);
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let features = f.scene_features(scene).unwrap();
        wait(f.end().unwrap());
        features
    };
    assert!(!features(&mut r, true).contains(coverage));
    r.set_chain(models[1], &[(models[0], 10.0)]).unwrap();
    assert!(features(&mut r, false).contains(coverage));
    assert_clean();
}

/// A material set over a section cooked as glass may show a material that bounds no interior,
/// which the glass's rays then pass as a thin wall: a scene says it may hold thin dielectrics
/// from the frame a copy shows a set of the consumer's, whose materials nothing here knows, or
/// a page's set that puts such a material there, and not for a page's set of other glass.
#[test]
fn a_material_set_over_glass_marks_its_scene_for_thin_dielectrics() {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let glass = Material {
        transmission_weight: 1.0,
        specular_roughness: 0.0,
        ..Material::default()
    };
    let amber = Material {
        transmission_color: [1.0, 0.6, 0.2],
        ..glass
    };
    let pack = pack_with(
        [
            ("glass", cube(), glass),
            ("amber", cube(), amber),
            ("plaster", cube(), Material::default()),
        ],
        vec![
            dressed_page("glazed", "glass", "amber/material/0"),
            dressed_page("plastered", "glass", "plaster/material/0"),
        ],
    );
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let model = r.model(mount, AssetId::from_name("glass")).unwrap();
    let archive = Archive::from_memory(Arc::clone(&pack)).unwrap();
    let pages = ["glazed/", "plastered/"].map(|prefix| {
        let is_page = |e: &&Entry| {
            e.class == Class::InstancePage as u16 && archive.name(e).starts_with(prefix)
        };
        let entry = archive.entries().iter().find(is_page).expect("the page");
        r.instance_page(mount, entry.id).unwrap()
    });
    let plaster = r
        .material(mount, AssetId::from_name("plaster/material/0"))
        .unwrap();
    loading.stop_workers();
    worker.join().unwrap();
    let scenes = [(); 2].map(|()| {
        r.create_scene(&SceneDesc::default(), &Default::default())
            .unwrap()
    });
    let thin = orr_scene::SceneFeatures::THIN_DIELECTRICS;
    let mut placed = |r: &mut Renderer, scene: SceneId, page: PageId| {
        frame += 1;
        let listed = [scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        f.scene(scene)
            .unwrap()
            .add_instance_page(&InstancePageRef {
                page,
                frame: None,
                poses: &[],
                material_sets: &[],
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 1000.0,
                animation_range: 0.0,
                user_tag: 0,
            })
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        let features = f.scene_features(scene).unwrap();
        wait(f.end().unwrap());
        features
    };
    assert!(!placed(&mut r, scenes[1], pages[0]).contains(thin));
    assert!(placed(&mut r, scenes[1], pages[1]).contains(thin));
    let scene = scenes[0];
    let listed = [scene];
    let mut features = |r: &mut Renderer, set: Option<u32>| {
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        {
            let mut s = f.scene(scene).unwrap();
            if let Some(base) = set {
                s.material_sets(base, 1).unwrap()[0] = plaster;
            }
            let group = s
                .create_transform_group(&TransformGroupDesc {
                    count: 1,
                    writer: GroupWriter::Cpu,
                    kind: GroupKind::Placements,
                    anchor: DVec3::ZERO,
                })
                .unwrap();
            s.transforms(group, 0, 1).unwrap()[0] = Affine3::IDENTITY.into();
            s.add_instances(&InstancesDesc {
                model,
                copies: 1,
                transforms: group,
                first: 0,
                pose: None,
                material_set: set,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 1000.0,
                animation_range: 0.0,
                user_tag: 0,
            })
            .unwrap();
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let features = f.scene_features(scene).unwrap();
        wait(f.end().unwrap());
        features
    };
    assert!(!features(&mut r, None).contains(thin));
    assert!(features(&mut r, Some(0)).contains(thin));
    assert_clean();
}

/// A copy fading between two steps of its chain is written with every triangle a candidate of
/// the rays that meet it. Path pipelines made for a scene of plain materials take them too: a
/// view on them renders each frame of the box's fade as a view of the same frames on the
/// pipelines that hold everything does, and runs the pipelines it asked for.
#[test]
fn a_fading_copy_stops_rays_under_the_pipelines_made_for_its_scene() {
    let pack = floor_and_box();
    let d = device();
    let desc = renderer_desc();
    let mut r = Renderer::new(d, desc).unwrap();
    let loading = r.loading();
    let workers: Vec<_> = Vec::from_fn(8, |_| {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    });
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    // A copy takes its step at once when it is first seen, so the box has its chain from the
    // start and is seen near before its switch distance comes in past the eye.
    r.set_chain(models[1], &[(models[0], 10.0)]).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    // One view on the pipelines that hold everything and one on those made for the scene.
    let views = [false, true].map(|specialize| {
        let history = r.create_view_history().unwrap();
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let image = d
            .create_texture(
                &TextureDesc::d2(Format::Rgba16Float, 160, 120, usage),
                TextureMemory::Dedicated,
                "view image",
            )
            .unwrap();
        let lighting = ViewLighting {
            specialize,
            ..ViewLighting::default()
        };
        (history, image, lighting)
    });
    r.wait_paths().unwrap();
    let listed = [scene];
    let mut frames = Vec::new();
    for i in 0..14 {
        frame += 1;
        if i == 2 {
            r.set_chain(models[1], &[(models[0], 1.0)]).unwrap();
        }
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if i == 0 {
            place_floor_and_box(&f, scene, models);
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let eye = DVec3::new(0.0, 2.0, 4.0);
        for (history, image, lighting) in &views {
            let rendered = f
                .render_view(
                    &view_of(scene, *history, eye, image),
                    lighting,
                    &ViewOutput::default(),
                    &mut ViewHooks::default(),
                )
                .unwrap();
            assert!(
                rendered.exact_paths,
                "frame {i} ran path pipelines that hold more than its view asked for"
            );
        }
        wait(f.end().unwrap());
        frames.push(
            views.each_ref().map(|(_, image, _)| {
                read_texture(image, &TextureRegion::whole_mip(image.desc(), 0))
            }),
        );
    }
    drop(r);
    loading.stop_workers();
    for worker in workers {
        worker.join().unwrap();
    }
    // Half floats of the red channel.
    let red = |image: &[u8]| -> Vec<f32> {
        image
            .chunks(8)
            .map(|t| half::f16::from_le_bytes([t[0], t[1]]).to_f32())
            .collect()
    };
    let apart = |a: &[u8], b: &[u8]| -> f64 {
        let (a, b) = (red(a), red(b));
        let sum: f64 = a.iter().map(|&v| f64::from(v)).sum();
        let diff: f64 = a
            .iter()
            .zip(&b)
            .map(|(&x, &y)| f64::from((x - y).abs()))
            .sum();
        diff / sum
    };
    assert!(
        apart(&frames[1][0], &frames[13][0]) > 0.02,
        "the box took no farther step"
    );
    for (i, [general, exact]) in frames.iter().enumerate() {
        let d = apart(general, exact);
        assert!(d < 0.005, "frame {i} differs by {d} of its light");
    }
    assert_clean();
}

/// The path mask a view's scene and settings give, asked for without specialization before the
/// view first renders, is what the same view's render with specialization asks its pipelines to
/// hold: for a box of plain, glass and emissive material under ray reconstruction, which keeps
/// the glass's frosted-glass term, and for the plain box in the reference, which runs none. Each
/// material has a renderer of its own, since a scene may hold what any mounted material holds.
#[test]
fn the_path_mask_is_what_a_specialized_view_asks_for() {
    let reference = ViewLighting {
        reference: Some(Default::default()),
        ..ViewLighting::default()
    };
    let glass = Material {
        transmission_weight: 1.0,
        specular_roughness: 0.0,
        ..Material::default()
    };
    let emissive = Material {
        emission_color: [1.0; 3],
        emission_luminance: 1000.0,
        ..Material::default()
    };
    let mut masks = specialized_masks(floor_and_box(), &[ViewLighting::default(), reference]);
    let glass = specialized_masks(floor_and_box_of(glass), &[ViewLighting::default()]);
    let frost = u128::from(orr::lighting::path_may::MAY_FROST);
    assert_ne!(glass[0] & frost, 0, "the glass keeps no frosted-glass term");
    masks.extend(glass);
    masks.extend(specialized_masks(
        floor_and_box_of(emissive),
        &[ViewLighting::default()],
    ));
    // Each case asks for a mask of its own, so none passes by matching another's.
    for (i, mask) in masks.iter().enumerate() {
        assert!(
            !masks[..i].contains(mask),
            "case {i} asks for {mask:#x} as an earlier one does"
        );
    }
}

/// Renders `pack`'s floor and box in one frame, a view under each of `lightings` with
/// specialization, under ray reconstruction; checks that each render asked its pipelines for
/// the mask [`orr::Frame::path_mask`] gave for it without specialization before it, and ran
/// those; returns the masks.
fn specialized_masks(pack: Arc<[u8]>, lightings: &[ViewLighting]) -> Vec<u128> {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    assert!(r.set_reconstruction(Passthrough::default()));
    let loading = r.loading();
    let workers: Vec<_> = Vec::from_fn(8, |_| {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    });
    let mut frame = 0;
    let mount = mount_pack(&mut r, &pack, &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let views: Vec<_> = lightings
        .iter()
        .map(|lighting| {
            let history = r.create_view_history().unwrap();
            let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
            let image = d
                .create_texture(
                    &TextureDesc::d2(Format::Rgba16Float, 64, 64, usage),
                    TextureMemory::Dedicated,
                    "view image",
                )
                .unwrap();
            (history, image, *lighting)
        })
        .collect();
    r.wait_paths().unwrap();
    frame += 1;
    let listed = [scene];
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(frame),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    place_floor_and_box(&f, scene, models);
    f.update_scenes(&mut |_| {}).unwrap();
    let mut masks = Vec::new();
    for (history, image, lighting) in &views {
        let view = view_of(scene, *history, DVec3::new(0.0, 2.0, 4.0), image);
        let general = ViewLighting {
            specialize: false,
            ..*lighting
        };
        let mask = f
            .path_mask(&view, &general, &ViewOutput::default(), false)
            .unwrap();
        let specialized = ViewLighting {
            specialize: true,
            ..*lighting
        };
        let rendered = f
            .render_view(
                &view,
                &specialized,
                &ViewOutput::default(),
                &mut ViewHooks::default(),
            )
            .unwrap();
        let ran = rendered.paths.expect("the view's paths ran");
        assert_eq!(
            mask, ran.asked,
            "the view asked for {:#x}, the query gave {mask:#x}",
            ran.asked
        );
        assert!(
            ran.exact(),
            "the paths ran pipelines that hold more: {ran:x?}"
        );
        masks.push(mask);
    }
    wait(f.end().unwrap());
    drop(views);
    drop(r);
    loading.stop_workers();
    for worker in workers {
        worker.join().unwrap();
    }
    assert_clean();
    masks
}

/// A path pipeline that cannot compile: the device has no ray tracing pipelines. The pipelines
/// compile when a view first asks for them, so the view's render reports it, and every wait and
/// render after it.
#[test]
fn a_failed_path_compile_comes_back_from_render_view_and_wait_paths() {
    let d = Device::new(&orr_gpu::DeviceDesc {
        name: "no ray tracing pipelines",
        skip_extensions: &[c"VK_KHR_ray_tracing_pipeline"],
        ..orr_gpu::DeviceDesc::from_env().expect("device settings")
    })
    .unwrap();
    if !tests::gpu::require(
        !d.caps().ray_dispatch,
        "ray tracing pipelines that can be left off",
    ) {
        return;
    }
    let desc = renderer_desc();
    let mut r = Renderer::new(&d, desc).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    let failed = |e: orr::Error| match e {
        orr::Error::PathKernels(e) => {
            assert_matches!(
                &*e,
                orr::lighting::Error::LateCompile { kernel, .. } if *kernel == "path pipeline",
                "{e}"
            );
        }
        e => panic!("{e}"),
    };
    r.wait_paths().unwrap();
    let image = d
        .create_texture(
            &TextureDesc::d2(
                Format::Rgba16Float,
                64,
                64,
                TextureUsage::SAMPLED | TextureUsage::STORAGE,
            ),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let listed = [scene];
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(1),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    let eye = DVec3::new(0.0, 2.0, 4.0);
    let error = f
        .render_view(
            &view_of(scene, history, eye, &image),
            &ViewLighting::default(),
            &ViewOutput::default(),
            &mut ViewHooks::default(),
        )
        .err()
        .expect("render_view with a pipeline that failed");
    failed(error);
    f.end().unwrap();
    d.wait_submitted(tests::gpu::patience()).unwrap();
    failed(r.wait_paths().unwrap_err());
    assert!(!r.kernels_ready());
    assert_eq!(r.paths_outstanding(), 0);
}

/// The box is glass, whose layer guides share memory with the froxels' light, which the frames with
/// hooks light, and the paths.
#[test]
fn aliased_view_targets_render_the_same_images_in_less_memory() {
    let pack = floor_and_box_of(Material {
        transmission_weight: 1.0,
        specular_ior: 1.5,
        ..Material::default()
    });
    let (aliased, report) = hooked_frames(&pack, true);
    let (separate, unaliased) = hooked_frames(&pack, false);
    let texel = &aliased[0][..8];
    assert!(
        aliased[0].chunks(8).any(|t| t != texel),
        "the view renders one color"
    );
    for (i, (a, b)) in aliased.iter().zip(&separate).enumerate() {
        assert!(a == b, "frame {i} differs with aliasing");
    }
    assert_eq!(unaliased.bytes, unaliased.unaliased_bytes);
    assert_eq!(report.unaliased_bytes, unaliased.unaliased_bytes);
    assert!(
        report.bytes < report.unaliased_bytes,
        "aliasing saves nothing: {report:?}"
    );
    assert_clean();
}

/// Places `pack`'s lamp at the origin of `scene`, alone, with the focus on it.
fn place_lamp(f: &orr::Frame<'_>, scene: SceneId, lamp: orr::scene::ModelId) {
    let mut s = f.scene(scene).unwrap();
    let group = s
        .create_transform_group(&TransformGroupDesc {
            count: 1,
            writer: GroupWriter::Cpu,
            kind: GroupKind::Placements,
            anchor: DVec3::ZERO,
        })
        .unwrap();
    s.transforms(group, 0, 1)
        .unwrap()
        .copy_from_slice(&[Affine3::IDENTITY.into()]);
    s.add_instances(&InstancesDesc {
        model: lamp,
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
    .unwrap();
    f.add_focus(scene, focus(DVec3::ZERO)).unwrap();
}

/// A view starts, and starts over at a camera cut, lit and shown at its exposure's reference,
/// and holds that until a frame has light to meter. Its pre-exposure then waits at the
/// reference for the frame that has read that back.
#[test]
fn a_camera_cut_starts_exposure_over_at_its_reference() {
    let d = device();
    let desc = renderer_desc();
    let mut r = Renderer::new(d, desc).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &lamp(), &mut frame);
    let lamp = r.model(mount, AssetId::from_name("lamp")).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, 320, 240, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    frame += 1;
    let listed = [scene];
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(frame),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    place_lamp(&f, scene, lamp);
    f.update_scenes(&mut |_| {}).unwrap();
    wait(f.end().unwrap());

    // One frame of the view from 30 m, facing the lamp or away from it into the black, and
    // the telemetry it leaves.
    let mut render = |facing: bool, camera_cut: bool, reference_ev100: f32| {
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        let eye = DVec3::new(0.0, 0.0, 30.0);
        let toward = if facing {
            Vec3::ZERO
        } else {
            2.0 * eye.as_vec3()
        };
        f.render_view(
            &LitView {
                rotation: orr_math::camera::rh::view::look_at_quat(eye.as_vec3(), toward, Vec3::Y)
                    .inverse(),
                camera_cut,
                ..view_of(scene, history, eye, &image)
            },
            &ViewLighting::default(),
            &ViewOutput {
                exposure: Exposure::Auto(AutoExposure {
                    reference_ev100,
                    ..AutoExposure::default()
                }),
                ..ViewOutput::default()
            },
            &mut ViewHooks::default(),
        )
        .unwrap();
        wait(f.end().unwrap());
        frame += 1;
        let f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &[],
                display: None,
            })
            .unwrap();
        let telemetry = f
            .exposure_telemetry(history)
            .expect("the frame's telemetry");
        wait(f.end().unwrap());
        telemetry
    };
    let exposure = orr_output::exposure_from_ev100;
    // The view's first render, with nothing to meter.
    let unset = render(false, false, 6.0);
    assert_eq!(unset.metered_ev100, None);
    assert_eq!(
        (unset.adapted_ev100, unset.pre_exposure),
        (6.0, exposure(6.0))
    );
    let lit = render(true, false, 6.0);
    assert!(lit.metered_ev100.is_some());
    assert!(lit.adapted_ev100 > 10.0, "the lamp exposes at {lit:?}");
    assert_eq!(lit.pre_exposure, exposure(6.0));
    let held = render(false, false, 9.0);
    assert_eq!(held.adapted_ev100, lit.adapted_ev100);
    let follows = held.pre_exposure / exposure(held.adapted_ev100) - 1.0;
    assert!(
        follows.abs() < 1e-5,
        "pre-exposure {follows} from the exposure"
    );
    let cut = render(false, true, 9.0);
    assert_eq!(cut.metered_ev100, None);
    assert_eq!((cut.adapted_ev100, cut.pre_exposure), (9.0, exposure(9.0)));
    loading.stop_workers();
    worker.join().unwrap();
    assert_clean();
}

/// Ray reconstruction's stand-in at the output size: it passes the radiance through, or with
/// `shows` gives an image of its own, gray and pre-exposed, row by row, notes each evaluation's
/// reset, and fails while `fails`.
#[derive(Default)]
struct Passthrough {
    resets: Arc<Mutex<Vec<bool>>>,
    fails: Arc<AtomicBool>,
    shows: Option<Vec<f32>>,
}

struct PassthroughFeature {
    size: [u32; 2],
    texels: Allocation<[u16; 4]>,
    shows: bool,
    resets: Arc<Mutex<Vec<bool>>>,
    fails: Arc<AtomicBool>,
}

impl ReconstructionBackend for Passthrough {
    fn support(&self) -> ReconstructionSupport {
        ReconstructionSupport {
            available: true,
            dlaa: false,
            min_output: [1, 1],
            scale: None,
        }
    }

    fn reads(&self) -> GuideReads {
        GuideReads {
            depth_of_field_guide: true,
            ..GuideReads::default()
        }
    }

    fn feature(
        &self,
        output: [u32; 2],
        _: UpscaleQuality,
    ) -> orr_output::Result<Box<dyn ReconstructionFeature>> {
        self.feature_at(output, output)
    }

    fn feature_at(
        &self,
        _: [u32; 2],
        output: [u32; 2],
    ) -> orr_output::Result<Box<dyn ReconstructionFeature>> {
        let count = u64::from(output[0] * output[1]);
        let kind = match self.shows {
            Some(_) => MemoryKind::Upload,
            None => MemoryKind::DeviceLocal,
        };
        let mut texels = device().gpu_malloc::<[u16; 4]>(kind, count, "passthrough")?;
        if let Some(image) = &self.shows {
            for (texel, value) in texels.as_mut_slice().unwrap().iter_mut().zip(image) {
                *texel = [half::f16::from_f32(*value).to_bits(); 4];
            }
        }
        Ok(Box::new(PassthroughFeature {
            size: output,
            texels,
            shows: self.shows.is_some(),
            resets: Arc::clone(&self.resets),
            fails: Arc::clone(&self.fails),
        }))
    }
}

impl ReconstructionFeature for PassthroughFeature {
    fn mode(&self) -> ReconstructionMode {
        ReconstructionMode::RenderExtent
    }

    fn render_size(&self) -> [u32; 2] {
        self.size
    }

    fn output_size(&self) -> [u32; 2] {
        self.size
    }

    fn jitter(&self, _: u64) -> [f32; 2] {
        [0.0; 2]
    }

    fn mip_bias(&self) -> f32 {
        0.0
    }

    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &ReconstructionInputs<'_>,
    ) -> orr_output::Result<()> {
        self.resets.lock().unwrap().push(inputs.reset);
        if self.fails.load(Ordering::Relaxed) {
            return Err(orr_output::Error::DlaaUnavailable);
        }
        let whole = TextureRegion::whole_mip(inputs.color.desc(), 0);
        if !self.shows {
            list.copy_from_texture(self.texels.gpu().cast(), inputs.color, &whole);
            list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
        }
        list.copy_to_texture(inputs.output, &whole, self.texels.gpu().cast());
        Ok(())
    }
}

/// Faint light that ray reconstruction leaves in a black sky doesn't move the view's exposure,
/// without hooks and with hooks that draw nothing.
#[test]
fn light_ray_reconstruction_leaves_in_a_black_sky_is_not_metered() {
    const LIT: f32 = 0.25;
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let mut shown = vec![LIT; 320 * 240];
    shown[..320 * 120].fill(LIT * 1e-4);
    assert!(r.set_reconstruction(Passthrough {
        shows: Some(shown),
        ..Passthrough::default()
    }));
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &floor_and_box(), &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, 320, 240, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let start = Exposure::default().start().pre_exposure;
    let expected = orr_output::ev100_from_luminance(LIT / start);
    for hooked in [false, true] {
        frame += 1;
        let listed = [scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if !hooked {
            place_floor_and_box(&f, scene, models);
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let mut transparency = |_: &mut TransparencyPass<'_, '_>, _| {};
        let mut scene_referred = |_: &mut HookPass<'_, '_>| {};
        let mut hooks = ViewHooks::default();
        if hooked {
            hooks.transparency = Some(&mut transparency);
            hooks.scene_referred = Some(&mut scene_referred);
        }
        // Level, so the upper half shows the sky alone.
        let view = LitView {
            rotation: Quat::IDENTITY,
            camera_cut: true,
            ..view_of(scene, history, DVec3::new(0.0, 2.0, 4.0), &image)
        };
        f.render_view(
            &view,
            &ViewLighting::default(),
            &ViewOutput::default(),
            &mut hooks,
        )
        .unwrap();
        wait(f.end().unwrap());
        frame += 1;
        let f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        let metered = f.exposure_telemetry(history).unwrap().metered_ev100;
        assert!(
            metered.is_some_and(|ev100| (ev100 - expected).abs() < 0.01),
            "hooks {hooked}: {metered:?} of {expected}"
        );
        wait(f.end().unwrap());
    }
    loading.stop_workers();
    worker.join().unwrap();
    assert_clean();
}

/// One frame of a sequence: whether the scene's light is on, whether the frame is a camera
/// cut, and the manual exposure in place of auto exposure.
#[derive(Clone, Copy)]
struct Shot {
    lit: bool,
    cut: bool,
    manual: Option<f32>,
}

/// Whether a traced view's paths may run beside the output passes of the frame before.
fn overlaps_paths(d: &Device) -> bool {
    d.caps().occupancy_priority && d.queue(QueueKind::Compute).is_some()
}

/// Ray reconstruction drops its history on a camera cut's frame, on the frame lit with a step in
/// pre-exposure, and once a frame has completed whose light came or went, and on no other but the
/// frame lit with what an automatic cut's frame left, with every frame waited on and with frames left
/// in flight. Each case gives its frames, then per frame whether ray reconstruction resets (`a`: on
/// exactly one of the `a`s beside it, by when the readback lands; `s`: on at least one), then the
/// frames lit with a step when each frame's telemetry is back before the next. Where frames may
/// overlap, steps come a frame later.
#[test]
fn ray_reconstruction_resets_on_steps_in_pre_exposure_and_changes_of_light() {
    for frames_in_flight in [renderer_desc().frames_in_flight, 1] {
        resets_on_steps(frames_in_flight);
    }
}

fn resets_on_steps(frames_in_flight: u32) {
    const MANUAL_EV100: f32 = 10.0;
    let auto = |lit| Shot {
        lit,
        cut: false,
        manual: None,
    };
    let manual = Shot {
        lit: true,
        cut: false,
        manual: Some(MANUAL_EV100),
    };
    let cut = |shot: Shot| Shot { cut: true, ..shot };
    let dark = Shot {
        lit: false,
        ..manual
    };
    let cases: [(&str, Vec<Shot>, &str, &str); 7] = [
        (
            "a cut with light",
            vec![cut(auto(true)), auto(true), auto(true), auto(true)],
            "TTFF",
            "FTFF",
        ),
        (
            "a cut into black, then light",
            vec![
                cut(auto(false)),
                auto(false),
                auto(true),
                auto(true),
                auto(true),
                auto(true),
                auto(true),
            ],
            "TTFsssF",
            "FFFFTFF",
        ),
        (
            "a manual cut",
            vec![cut(manual), manual, manual],
            "TFF",
            "FFF",
        ),
        (
            "manual exposure over an unset view",
            vec![cut(auto(false)), manual, manual, manual],
            "TTss",
            "FFTF",
        ),
        (
            "manual exposure over a view whose pre-exposure waits",
            vec![cut(auto(false)), auto(true), manual, manual, manual],
            "TTssF",
            "FFFTF",
        ),
        (
            "manual exposure over an adapting view",
            vec![
                cut(auto(true)),
                auto(true),
                auto(true),
                auto(true),
                manual,
                manual,
            ],
            "TTFFFT",
            "FTFFFT",
        ),
        (
            "light that goes out and comes back under manual exposure",
            [
                vec![cut(manual)],
                vec![manual; 3],
                vec![dark; 4],
                vec![manual; 4],
            ]
            .concat(),
            "TFFFFaaFFaaF",
            "FFFFFFFFFFFF",
        ),
    ];

    let d = device();
    let desc = RendererDesc {
        frames_in_flight,
        ..renderer_desc()
    };
    let delayed = overlaps_paths(d);
    // A step comes a frame later, after the case's cut; a change of light doesn't.
    let expected = |frames: &str| match delayed && !frames.contains('a') {
        true => (frames[..1].chars())
            .chain("F".chars())
            .chain(frames[1..frames.len() - 1].chars())
            .zip(frames.chars())
            .map(|(later, now)| if now == 's' { now } else { later })
            .collect(),
        false => frames.to_owned(),
    };
    let mut r = Renderer::new(d, desc).unwrap();
    let resets = Arc::new(Mutex::new(Vec::new()));
    assert!(r.set_reconstruction(Passthrough {
        resets: Arc::clone(&resets),
        ..Passthrough::default()
    }));
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &floor_and_box(), &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, 320, 240, usage),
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
    let mut lit = Some(place_floor_and_box(&f, scene, models));
    wait(f.end().unwrap());

    let exposure = |shot: &Shot| match shot.manual {
        Some(ev100) => Exposure::Manual { ev100 },
        None => Exposure::default(),
    };
    let mut last = None;
    for waited in [true, false] {
        for (name, shots, reset, stepped) in &cases {
            let (reset, stepped) = (expected(reset), expected(stepped));
            resets.lock().unwrap().clear();
            // Each frame's id, and by frame id the pre-exposure its telemetry leaves for the
            // next.
            let mut ids = Vec::new();
            let mut next_pre_exposure = HashMap::new();
            for shot in shots {
                frame += 1;
                let mut f = r
                    .begin_frame(FrameDesc {
                        time: time(frame),
                        scenes: &listed,
                        display: None,
                    })
                    .unwrap();
                if let Some(t) = f.exposure_telemetry(history) {
                    next_pre_exposure.insert(t.frame, t.pre_exposure);
                }
                ids.push(f.id());
                {
                    let mut s = f.scene(scene).unwrap();
                    match (lit, shot.lit) {
                        (Some(id), true) => s.set_light(id, &sun()).unwrap(),
                        (None, true) => lit = Some(s.add_light(&sun()).unwrap()),
                        (Some(id), false) => {
                            s.remove_light(id).unwrap();
                            lit = None;
                        }
                        (None, false) => {}
                    }
                }
                f.update_scenes(&mut |_| {}).unwrap();
                f.render_view(
                    &LitView {
                        camera_cut: shot.cut,
                        ..view_of(scene, history, DVec3::new(3.0, 2.5, 5.0), &image)
                    },
                    &ViewLighting::default(),
                    &ViewOutput {
                        exposure: exposure(shot),
                        ..ViewOutput::default()
                    },
                    &mut ViewHooks::default(),
                )
                .unwrap();
                let point = f.end().unwrap();
                if waited {
                    wait(point);
                }
                last = Some(point);
            }
            let got: String = resets
                .lock()
                .unwrap()
                .iter()
                .map(|&r| if r { 'T' } else { 'F' })
                .collect();
            // Runs of frames that ask alike.
            let mut fits = got.len() == reset.len();
            let mut at = 0;
            for run in reset.as_bytes().chunk_by(|a, b| a == b) {
                let frames = &got[at..at + run.len()];
                let resets = frames.matches('T').count();
                fits &= match run[0] {
                    b'a' => resets == 1,
                    b's' => resets >= 1,
                    b'T' => resets == run.len(),
                    _ => resets == 0,
                };
                at += run.len();
            }
            assert!(
                fits,
                "{name}, waited {waited}, delayed {delayed}: resets {got} against {reset}"
            );
            if !waited {
                continue;
            }
            // Waited on, a frame's telemetry is back before the next, which is lit with it, or
            // the one after that; a cut's frame is lit as its exposure starts.
            let lit: Vec<f32> = Vec::from_fn(shots.len(), |i| {
                match i.checked_sub(1 + usize::from(delayed)) {
                    Some(from) => next_pre_exposure[&ids[from]],
                    None => exposure(&shots[0]).start().pre_exposure,
                }
            });
            let steps: String = (0..shots.len())
                .map(|i| i > 0 && (lit[i] / lit[i - 1]).log2().abs() > 0.5)
                .map(|step| if step { 'T' } else { 'F' })
                .collect();
            assert_eq!(steps, stepped, "{name}, delayed {delayed}: steps");
            // Every step resets, and nothing else does but a cut, the frame after it and a change of
            // light.
            for (i, shot) in shots.iter().enumerate() {
                let reset = got.as_bytes()[i] == b'T';
                let step = steps.as_bytes()[i] == b'T';
                let relit = i > 1 && shots[i - 1].lit != shots[i - 2].lit;
                assert!(!step || reset, "{name}: frame {i} steps with no reset");
                assert!(
                    step || !reset || shot.cut || i == 1 + usize::from(delayed) || relit,
                    "{name}: frame {i} resets for nothing"
                );
            }
        }
    }
    wait(last.expect("a frame"));
    loading.stop_workers();
    worker.join().unwrap();
    assert_clean();
}

/// What ray reconstruction read in one render: the radiance and the depth.
struct Read {
    radiance: Allocation<u8>,
    depth: Allocation<u8>,
}

/// Ray reconstruction's stand-in that keeps the GPU busy for a while before it keeps a copy of what
/// it reads.
struct Late(Arc<Mutex<Vec<Read>>>);

struct LateFeature {
    size: [u32; 2],
    ballast: [Allocation<u8>; 2],
    reads: Arc<Mutex<Vec<Read>>>,
}

impl ReconstructionBackend for Late {
    fn support(&self) -> ReconstructionSupport {
        ReconstructionSupport {
            available: true,
            dlaa: false,
            min_output: [1, 1],
            scale: None,
        }
    }

    fn reads(&self) -> GuideReads {
        GuideReads::default()
    }

    fn feature(
        &self,
        output: [u32; 2],
        _: UpscaleQuality,
    ) -> orr_output::Result<Box<dyn ReconstructionFeature>> {
        self.feature_at(output, output)
    }

    fn feature_at(
        &self,
        _: [u32; 2],
        output: [u32; 2],
    ) -> orr_output::Result<Box<dyn ReconstructionFeature>> {
        let ballast = || device().gpu_malloc(MemoryKind::DeviceLocal, 128 << 20, "ballast");
        Ok(Box::new(LateFeature {
            size: output,
            ballast: [ballast()?, ballast()?],
            reads: Arc::clone(&self.0),
        }))
    }
}

impl ReconstructionFeature for LateFeature {
    fn mode(&self) -> ReconstructionMode {
        ReconstructionMode::RenderExtent
    }

    fn render_size(&self) -> [u32; 2] {
        self.size
    }

    fn output_size(&self) -> [u32; 2] {
        self.size
    }

    fn jitter(&self, _: u64) -> [f32; 2] {
        [0.0; 2]
    }

    fn mip_bias(&self) -> f32 {
        0.0
    }

    fn record(
        &mut self,
        list: &mut CommandList<'_>,
        inputs: &ReconstructionInputs<'_>,
    ) -> orr_output::Result<()> {
        let [from, to] = &self.ballast;
        for _ in 0..64 {
            list.copy(to.gpu(), from.gpu(), from.size());
            list.barrier(Stages::TRANSFER, Stages::TRANSFER, Hazards::empty());
        }
        let mut keep = |texture: &orr_gpu::Texture| -> orr_output::Result<Allocation<u8>> {
            let whole = TextureRegion::whole_mip(texture.desc(), 0);
            let bytes = whole.bytes(texture.desc().format);
            let copy = device().gpu_malloc(MemoryKind::Readback, bytes, "late read")?;
            list.copy_from_texture(copy.gpu(), texture, &whole);
            Ok(copy)
        };
        let read = Read {
            radiance: keep(inputs.color)?,
            depth: keep(inputs.depth)?,
        };
        self.reads.lock().unwrap().push(read);
        Ok(())
    }
}

/// How [`late_reads`] runs its frames.
#[derive(Clone, Copy, PartialEq)]
enum Pace {
    /// Each frame completes before the next begins.
    Waited,
    InFlight,
    /// In flight, every other frame timed exactly.
    Exact,
}

/// Renders `pack`'s floor and box by traced camera rays, the camera jumping around them each
/// frame, with a slow ray reconstruction. Returns what each frame's ray reconstruction read, as
/// linear green and as depth, and whether any frame's paths (with [`Pace::Exact`] any pass of it)
/// began before the ray reconstruction of the frame before had ended.
fn late_reads(pack: &Arc<[u8]>, pace: Pace) -> (Vec<[Vec<f64>; 2]>, bool) {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let reads = Arc::new(Mutex::new(Vec::new()));
    assert!(r.set_reconstruction(Late(Arc::clone(&reads))));
    let _workers = Workers::with_loading(r.loading(), 1);
    let mut frame = 0;
    let mount = mount_pack(&mut r, pack, &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, 320, 240, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let listed = [scene];
    // By frame, when its paths began and its ray reconstruction ended.
    let mut times = HashMap::new();
    let mut last = None;
    for i in 0..10 {
        frame += 1;
        r.set_exact_timing(pace == Pace::Exact && i % 2 == 0);
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if i == 0 {
            place_floor_and_box(&f, scene, models);
        }
        f.update_scenes(&mut |_| {}).unwrap();
        let angle = 2.0 * f64::from(i);
        let eye = DVec3::new(4.0 * angle.sin(), 1.0 + f64::from(i % 3), 4.0 * angle.cos());
        f.render_view(
            &view_of(scene, history, eye, &image),
            &ViewLighting {
                traced_primary: true,
                ..ViewLighting::default()
            },
            &ViewOutput {
                exposure: Exposure::Manual { ev100: 12.0 },
                ..ViewOutput::default()
            },
            &mut ViewHooks::default(),
        )
        .unwrap();
        let end = f.end().unwrap();
        if pace == Pace::Waited {
            wait(end);
        }
        last = Some(end);
        let stats = r.stats();
        let pass = |name| {
            let pass = stats.gpu.iter().find(|p| p.name == name);
            pass.and_then(|p| p.cpu)
        };
        let began = match pace {
            Pace::Exact => stats.gpu.iter().filter_map(|p| Some(p.cpu?.0)).min(),
            _ => pass("view and update paths").map(|(began, _)| began),
        };
        if let (Some(began), Some((_, ended))) = (began, pass("ray_reconstruction")) {
            times.insert(stats.frame, (began, ended));
        }
    }
    wait(last.expect("a frame"));
    let overlapped = times
        .iter()
        .any(|(id, (_, ended))| times.get(&(id + 1)).is_some_and(|(began, _)| began < ended));
    let reads = reads.lock().unwrap();
    let green = |t: &[u16; 4]| f64::from(half::f16::from_bits(t[1]).to_f32());
    let read = |r: &Read| {
        let radiance = r.radiance.as_slice().expect("readback memory");
        let depth = r.depth.as_slice().expect("readback memory");
        let radiance = bytemuck::pod_collect_to_vec::<u8, [u16; 4]>(radiance);
        let depth = bytemuck::pod_collect_to_vec::<u8, f32>(depth);
        [
            radiance.iter().map(green).collect(),
            depth.into_iter().map(f64::from).collect(),
        ]
    };
    (reads.iter().map(read).collect(), overlapped)
}

/// A frame's paths run while the ray reconstruction of the frame before still works, and that ray
/// reconstruction reads its own frame's radiance and depth.
#[test]
fn traced_views_overlap_the_ray_reconstruction_of_the_frame_before() {
    let pack = floor_and_box();
    let (waited, _) = late_reads(&pack, Pace::Waited);
    let (overlapped, overlaps) = late_reads(&pack, Pace::InFlight);
    let d = device();
    if d.caps().calibrated_timestamps {
        assert_eq!(overlaps, overlaps_paths(d), "whether frames overlapped");
    }
    let apart = |a: &[f64], b: &[f64]| {
        let sum: f64 = a.iter().zip(b).map(|(a, b)| (a - b).abs()).sum();
        sum / a.len() as f64
    };
    assert_eq!(overlapped.len(), waited.len());
    for i in 0..waited.len() - 1 {
        for (k, what) in ["radiance", "depth"].into_iter().enumerate() {
            let own = apart(&overlapped[i][k], &waited[i][k]);
            let next = apart(&waited[i][k], &waited[i + 1][k]);
            assert!(
                own < 0.1 * next,
                "frame {i}'s ray reconstruction read a {what} {own} from its own, where the next \
                 frame's is {next} away"
            );
        }
    }
    assert_clean();
}

/// A frame timed exactly overlaps neither the frame before nor the one after, whose work on another
/// queue would stretch its passes.
#[test]
fn exactly_timed_frames_run_beside_no_other_frame() {
    let (_, overlaps) = late_reads(&floor_and_box(), Pace::Exact);
    assert!(
        !overlaps,
        "a frame began beside the ray reconstruction before it"
    );
    assert_clean();
}

#[test]
fn render_view_runs_the_glare_its_lens_asks_for() {
    let d = device();
    let desc = renderer_desc();
    let mut r = Renderer::new(d, desc).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &lamp(), &mut frame);
    let lamp = r.model(mount, AssetId::from_name("lamp")).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let [w, h] = [320u32, 240];
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, w, h, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();

    frame += 1;
    let listed = [scene];
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(frame),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    place_lamp(&f, scene, lamp);
    f.update_scenes(&mut |_| {}).unwrap();
    wait(f.end().unwrap());

    // A 1 m lamp, its near face 8 pixels across, on a black background, without GT7.
    let mut render = |lens, post, ev100| {
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        let eye = DVec3::new(0.0, 0.0, lamp_eye_distance(8.0));
        f.render_view(
            &LitView {
                lens,
                ..view_of(scene, history, eye, &image)
            },
            &ViewLighting::default(),
            &ViewOutput {
                exposure: Exposure::Manual { ev100 },
                post,
                debug: OutputDebug::Linear,
                ..ViewOutput::default()
            },
            &mut ViewHooks::default(),
        )
        .unwrap();
        f.end().unwrap()
    };
    // The image's linear green channel, row by row, once `point` has completed.
    let read = |point| -> Vec<f64> {
        wait(point);
        let texels = read_texture(&image, &TextureRegion::whole_mip(image.desc(), 0));
        bytemuck::pod_collect_to_vec::<u8, [u16; 4]>(&texels)
            .iter()
            .map(|t| orr_color::srgb_decode(f64::from(half::f16::from_bits(t[1]).to_f32())))
            .collect()
    };
    // 2.25 mm over 240 pixels is the pixel pitch glare's fit takes as its reference.
    let bare = Lens {
        sensor_height_mm: 2.25,
        glare: None,
        ..Lens::default()
    };
    let on = Lens {
        glare: Some(Glare { strength: 1.0 }),
        ..bare
    };
    let bands = PostQuality::default();
    let fft = PostQuality {
        glare: GlareMethod::Fft,
        ..bands
    };
    // The first frames settle the pre-exposure, which the radiance's rounding depends on.
    for _ in 0..3 {
        render(bare, bands, LAMP_EV100);
    }
    let off = read(render(bare, bands, LAMP_EV100));
    let glared = read(render(on, bands, LAMP_EV100));
    let double = Lens {
        glare: Some(Glare { strength: 2.0 }),
        ..on
    };
    let doubled = read(render(double, bands, LAMP_EV100));
    let coarse_lens = Lens {
        sensor_height_mm: 27.0,
        ..on
    };
    let coarse = read(render(coarse_lens, bands, LAMP_EV100));
    let convolved = read(render(on, fft, LAMP_EV100));
    // One stop darker this frame: glare must read the exposure this frame's adapt wrote.
    let darker = read(render(on, bands, LAMP_EV100 + 1.0));
    // Glare turned on and off with frames in flight: each off frame frees a chain they use.
    for i in 0..4 {
        let lens = if i % 2 == 0 { on } else { bare };
        render(lens, bands, LAMP_EV100);
    }
    let off_again = read(render(bare, bands, LAMP_EV100));
    loading.stop_workers();
    worker.join().unwrap();

    let halo = |image: &[f64]| -> f64 {
        let unlit = image.iter().zip(&off).filter(|(_, off)| **off == 0.0);
        unlit.map(|(v, _)| v).sum()
    };
    let near = |a: f64, b: f64, tolerance: f64| (a / b - 1.0).abs() < tolerance;
    let peak = off.iter().copied().fold(0.0, f64::max);
    assert!(near(peak, 1.0, 2e-3), "the lamp clips at {peak}");
    // The lamp's near face is 8 pixels across, centered on a pixel corner.
    let lit = off.iter().filter(|&&v| v > 0.0).count();
    assert_eq!(lit, 8 * 8, "light outside the lamp without glare");
    assert!(off == off_again, "turning glare off leaves it in the image");

    // The near face's area in pixels times what it exposes to.
    let energy = 8.0 * 8.0 * f64::from(LAMP_EXPOSED);
    let base = halo(&glared);
    assert!(base > 0.05 * energy, "halo of {base} from energy {energy}");
    // A stop darker the lamp gives up 2.5 of 4 instead of 6.5 of 8, through a wider F-number; on
    // the frame before's exposure the halo would grow.
    let dimmer = halo(&darker);
    assert!(dimmer < 0.8 * base, "a stop darker: {dimmer} of {base}");
    let (twice, far, fft_halo) = (halo(&doubled), halo(&coarse), halo(&convolved));
    assert!(
        near(twice, 2.0 * base, 0.01),
        "strength 2: {twice} of {base}"
    );
    assert!(far < 0.5 * base, "pixels 12 times coarser: {far} of {base}");
    assert!(near(fft_halo, base, 0.05), "FFT: {fft_halo} of {base}");
    assert_clean();
}

/// A distant lamp's blur is the disc its lens's aperture casts through the focal plane, at any
/// aspect ratio, wherever depth of field runs, and keeps the lamp's light.
#[test]
fn render_view_blurs_by_the_circle_of_confusion_of_its_lens() {
    // Pixels across the lamp's near face.
    const FACE: f64 = 4.0;
    const FOCUS: f32 = 1.0;
    // A blur at half resolution, and one of 2 pixels, too small for it: the F-number, the stops that
    // keep the lamp from clipping under it, and how far off its radius may be, more where the width
    // of the pixels it reads shows.
    const BLURS: [(f32, f32, f64); 2] = [(1.6, 0.0, 0.05), (10.0, 3.0, 0.08)];
    const SENSOR_HEIGHT_MM: f32 = 200.0;
    let pixels_per_radian = 120.0 / 0.5f64.tan();
    let distance = lamp_eye_distance(FACE) - 0.5;

    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    assert!(r.set_reconstruction(Passthrough::default()));
    let _workers = Workers::with_loading(r.loading(), 1);
    let mut frame = 0;
    let mount = mount_pack(&mut r, &lamp(), &mut frame);
    let lamp = r.model(mount, AssetId::from_name("lamp")).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let listed = [scene];
    frame += 1;
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(frame),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    place_lamp(&f, scene, lamp);
    f.update_scenes(&mut |_| {}).unwrap();
    wait(f.end().unwrap());

    // The view's linear green, once its exposure has settled.
    let mut render = |image: &orr_gpu::Texture, depth_of_field, stops, reconstruction, dof_path| {
        for _ in 0..4 {
            frame += 1;
            let mut f = r
                .begin_frame(FrameDesc {
                    time: time(frame),
                    scenes: &listed,
                    display: None,
                })
                .unwrap();
            f.update_scenes(&mut |_| {}).unwrap();
            let eye = DVec3::new(0.0, 0.0, distance + 0.5);
            f.render_view(
                &LitView {
                    lens: Lens {
                        sensor_height_mm: SENSOR_HEIGHT_MM,
                        depth_of_field,
                        glare: None,
                        ..Lens::default()
                    },
                    ..view_of(scene, history, eye, image)
                },
                &ViewLighting::default(),
                &ViewOutput {
                    exposure: Exposure::Manual {
                        ev100: LAMP_EV100 + stops,
                    },
                    reconstruction,
                    post: PostQuality {
                        dof_path,
                        ..PostQuality::default()
                    },
                    debug: OutputDebug::Linear,
                    ..ViewOutput::default()
                },
                &mut ViewHooks::default(),
            )
            .unwrap();
            wait(f.end().unwrap());
        }
        linear_green(image)
    };
    let blur = |f_number: f32| {
        let dof = DepthOfField {
            f_number,
            focus: Focus::Manual { distance_m: FOCUS },
            blades: 0,
            round_at_f_number: 0.0,
            max_coc: 0.2,
        };
        let focal = 0.5e-3 * f64::from(SENSOR_HEIGHT_MM) / 0.5f64.tan();
        let aperture_radius = focal / (2.0 * f64::from(f_number));
        let radius =
            aperture_radius * pixels_per_radian * (1.0 / f64::from(FOCUS) - 1.0 / distance);
        (dof, radius)
    };
    let energy = FACE * FACE * f64::from(LAMP_EXPOSED);

    for width in [320u32, 480] {
        // The image's sum, and its mean square distance from the center along x and y.
        let spread = |image: &[f64]| {
            let [mut sum, mut xx, mut yy] = [0.0; 3];
            for (y, row) in image.chunks_exact(width as usize).enumerate() {
                for (x, v) in row.iter().enumerate() {
                    sum += v;
                    xx += v * (x as f64 + 0.5 - f64::from(width / 2)).powi(2);
                    yy += v * (y as f64 + 0.5 - 120.0).powi(2);
                }
            }
            (sum, [xx / sum, yy / sum])
        };
        let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
        let image = d
            .create_texture(
                &TextureDesc::d2(Format::Rgba16Float, width, 240, usage),
                TextureMemory::Dedicated,
                "view image",
            )
            .unwrap();
        let (_, sharp) = spread(&render(
            &image,
            None,
            0.0,
            Reconstruction::Off,
            DofPath::AfterRr,
        ));
        let modes = [
            (Reconstruction::Off, DofPath::AfterRr),
            (Reconstruction::default(), DofPath::AfterRr),
            (Reconstruction::default(), DofPath::Guide),
        ];
        for ((f_number, stops, tolerance), (reconstruction, path)) in
            BLURS.into_iter().flat_map(|f| modes.map(|m| (f, m)))
        {
            let case = format!("{width} wide, f/{f_number}, {reconstruction:?}, {path:?}");
            let (dof, expected) = blur(f_number);
            let energy = energy / f64::from(stops.exp2());
            let (sum, blurred) = spread(&render(&image, Some(dof), stops, reconstruction, path));
            assert!(
                (sum / energy - 1.0).abs() < 0.05,
                "{case}: {sum} of the lamp's {energy}"
            );
            for (blurred, sharp) in blurred.into_iter().zip(sharp) {
                // A disc's variance along an axis is a quarter of its radius squared.
                let radius = 2.0 * (blurred - sharp).sqrt();
                assert!(
                    (radius / expected - 1.0).abs() < tolerance,
                    "{case}: a radius of {radius} pixels, not {expected}"
                );
            }
        }
    }
    assert_clean();
}

/// Reference renders of one scene that differ only in their seed have independent noise: the
/// difference of two seeds' images varies as much as their two errors from a converged render
/// add up to, Var(a - b) = 2 sigma^2. Seeds that shared samples would make it far smaller.
#[test]
fn reference_renders_of_different_seeds_have_independent_noise() {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &floor_and_box(), &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    // A fresh view history for each run, so runs differ in their seed alone. The first starts
    // the path kernels, which the wait then sees.
    let histories = [(); 3].map(|()| r.create_view_history().unwrap());
    r.wait_paths().unwrap();
    let [w, h] = [256u32, 192];
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, w, h, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let listed = [scene];
    frame += 1;
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(frame),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    place_floor_and_box(&f, scene, models);
    f.update_scenes(&mut |_| {}).unwrap();
    wait(f.end().unwrap());

    // The mean linear green of `frames` reference frames of `seed` after a lighting reset, each
    // read back as it completes.
    let mut render = |history, seed: u32, frames: u32| -> Vec<f64> {
        let lighting = ViewLighting {
            // The scene holds no caustic caster.
            reference: Some(ReferenceSettings {
                photons: 0,
                ..ReferenceSettings::default()
            }),
            seed,
            ..ViewLighting::default()
        };
        let mut sum = vec![0.0; (w * h) as usize];
        for k in 0..frames {
            frame += 1;
            let mut f = r
                .begin_frame(FrameDesc {
                    time: time(frame),
                    scenes: &listed,
                    display: None,
                })
                .unwrap();
            if k == 0 {
                f.scene(scene).unwrap().reset_lighting_history();
            }
            f.update_scenes(&mut |_| {}).unwrap();
            let rendered = f
                .render_view(
                    &view_of(scene, history, DVec3::new(2.0, 2.5, 4.0), &image),
                    &lighting,
                    &ViewOutput {
                        exposure: Exposure::Manual { ev100: 15.0 },
                        debug: OutputDebug::Linear,
                        ..ViewOutput::default()
                    },
                    &mut ViewHooks::default(),
                )
                .unwrap();
            assert!(!rendered.compiling);
            wait(f.end().unwrap());
            for (s, v) in sum.iter_mut().zip(linear_green(&image)) {
                *s += v;
            }
        }
        sum.iter().map(|s| s / f64::from(frames)).collect()
    };
    let converged = render(histories[0], 1000, 1024);
    let [a, b] = [1, 2].map(|seed| render(histories[seed as usize], seed, 16));
    loading.stop_workers();
    worker.join().unwrap();

    // Pixels below clipping that some light reaches, away from edges: a frame's jitter moves
    // every pixel by one offset, so the edges' errors come from one draw of it per run, which
    // no count of pixels averages out.
    let flat = |i: usize| {
        let (x, y) = (i % w as usize, i / w as usize);
        let row = w as usize;
        let near = [
            (x > 0).then(|| i - 1),
            (x + 1 < row).then(|| i + 1),
            (y > 0).then(|| i - row),
            (y + 1 < h as usize).then(|| i + row),
        ];
        near.iter()
            .flatten()
            .all(|&j| (converged[j] - converged[i]).abs() <= 0.1 * converged[i])
    };
    let lit: Vec<usize> = (0..converged.len())
        .filter(|&i| converged[i] > 0.02 && converged[i] < 0.9 && flat(i))
        .collect();
    assert!(lit.len() > 16_000, "{} lit pixels", lit.len());
    // Relative errors, so the noisiest pixels do not stand for the rest. The ratio is about
    // 1 - rho for errors that correlate by rho; the converged image's own error, in both,
    // lowers it by about 16 / 1024.
    let mean = |f: &dyn Fn(usize) -> f64| {
        lit.iter()
            .map(|&i| f(i) / converged[i].powi(2))
            .sum::<f64>()
            / lit.len() as f64
    };
    let (ea, eb) = (
        mean(&|i| (a[i] - converged[i]).powi(2)),
        mean(&|i| (b[i] - converged[i]).powi(2)),
    );
    assert!(ea > 0.0 && eb > 0.0, "no noise: {ea}, {eb}");
    let ratio = mean(&|i| (a[i] - b[i]).powi(2)) / (ea + eb);
    assert!(
        (0.85..1.15).contains(&ratio),
        "Var(a - b) is {ratio} of the two errors' variances"
    );
    assert_clean();
}

/// A converged reference of a hard edge is its 1-pixel box filter: each pixel shows the share
/// of it the lamp's near face covers, as the view's jitter samples every point of the pixel.
#[test]
fn a_converged_reference_shows_the_box_filtered_edge() {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &lamp(), &mut frame);
    let lamp = r.model(mount, AssetId::from_name("lamp")).unwrap();
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let history = r.create_view_history().unwrap();
    r.wait_paths().unwrap();
    let [w, h] = [320u32, 240];
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, w, h, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let listed = [scene];
    frame += 1;
    let mut f = r
        .begin_frame(FrameDesc {
            time: time(frame),
            scenes: &listed,
            display: None,
        })
        .unwrap();
    place_lamp(&f, scene, lamp);
    f.update_scenes(&mut |_| {}).unwrap();
    wait(f.end().unwrap());

    // 30 m away, so the near face's edges cut pixels: 3.72 pixels each side of a pixel corner.
    let distance = 29.5;
    let lighting = ViewLighting {
        reference: Some(ReferenceSettings {
            photons: 0,
            ..ReferenceSettings::default()
        }),
        ..ViewLighting::default()
    };
    let lens = Lens {
        glare: None,
        ..Lens::default()
    };
    // Each render overwrites the image, so the test averages the frames itself.
    let frames = 256;
    let mut green = vec![0.0; (w * h) as usize];
    for _ in 0..frames {
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        let eye = DVec3::new(0.0, 0.0, distance + 0.5);
        f.render_view(
            &LitView {
                lens,
                ..view_of(scene, history, eye, &image)
            },
            &lighting,
            &ViewOutput {
                // Four stops under the lamp's exposure, which puts it at half of white.
                exposure: Exposure::Manual {
                    ev100: LAMP_EV100 + 4.0,
                },
                debug: OutputDebug::Linear,
                ..ViewOutput::default()
            },
            &mut ViewHooks::default(),
        )
        .unwrap();
        wait(f.end().unwrap());
        for (g, v) in green.iter_mut().zip(linear_green(&image)) {
            *g += v / f64::from(frames);
        }
    }
    loading.stop_workers();
    worker.join().unwrap();

    // The face's half width in pixels at a focal length of 120 pixels over tan(fov_y / 2), and
    // the share of the pixel [x, x + 1] from the image's center that it covers.
    let half = 0.5 / distance * 120.0 / 0.5f64.tan();
    let cover = |x: f64| ((x + 1.0).min(half) - x.max(-half)).clamp(0.0, 1.0);
    let peak = green[(h / 2 * w + w / 2) as usize];
    assert!((0.4..0.6).contains(&peak), "the lamp shows {peak}");
    let mut worst = (0.0f64, 0, 0);
    for y in 0..h {
        for x in 0..w {
            let want = peak
                * cover(f64::from(x) - f64::from(w / 2))
                * cover(f64::from(y) - f64::from(h / 2));
            let e = (green[(y * w + x) as usize] - want).abs() / peak;
            if e > worst.0 {
                worst = (e, x, y);
            }
        }
    }
    assert!(
        worst.0 < 0.02,
        "pixel {:?} is {} of the lamp from its box-filtered share",
        (worst.1, worst.2),
        worst.0
    );
    assert_clean();
}

/// Views of one frame, each with its history, its image and an off-center projection, as a
/// headset's eyes have, light what they show as the wider image they are the parts of does.
#[test]
fn off_center_views_of_a_frame_are_lit_as_the_wider_one() {
    const WHOLE: [u32; 2] = [192, 128];
    const SIZE: [u32; 2] = [96, 96];
    const PARTS: [[u32; 2]; 2] = [[0, 32], [96, 0]];
    const BLOCK: u32 = 16;
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let _workers = Workers::with_loading(r.loading(), 1);
    let mut frame = 0;
    let mount = mount_pack(&mut r, &floor_and_box(), &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let scene = r
        .create_scene(&SceneDesc::default(), &Default::default())
        .unwrap();
    let histories = [(); 3].map(|()| r.create_view_history().unwrap());
    r.wait_paths().unwrap();
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let images = [WHOLE, SIZE, SIZE].map(|[w, h]| {
        d.create_texture(
            &TextureDesc::d2(Format::Rgba16Float, w, h, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap()
    });
    let (fov_y, near) = (1.0, 0.05);
    let part = |i: usize| crop(fov_y, near, WHOLE, PARTS[i], SIZE);
    let projections = [Projection::Centered { fov_y, near }, part(0), part(1)];
    let output = ViewOutput {
        exposure: Exposure::Manual { ev100: 15.0 },
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    let mut sums = [WHOLE, SIZE, SIZE].map(|[w, h]| vec![0.0; (w * h) as usize]);
    let listed = [scene];
    for i in 0..40 {
        frame += 1;
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &listed,
                display: None,
            })
            .unwrap();
        if i == 0 {
            place_floor_and_box(&f, scene, models);
        }
        let views = std::array::from_fn::<_, 3, _>(|v| LitView {
            projection: projections[v],
            lens: Lens {
                glare: None,
                ..Lens::default()
            },
            ..view_of(scene, histories[v], DVec3::new(2.0, 2.5, 4.0), &images[v])
        });
        for view in &views {
            f.prepare_view(view, &ViewLighting::default(), &output)
                .unwrap();
        }
        f.update_scenes(&mut |_| {}).unwrap();
        for view in &views {
            let rendered = f
                .render_view(
                    view,
                    &ViewLighting::default(),
                    &output,
                    &mut ViewHooks::default(),
                )
                .unwrap();
            assert!(!rendered.compiling);
        }
        wait(f.end().unwrap());
        // The histories have settled after a few.
        if i >= 8 {
            for (sum, image) in sums.iter_mut().zip(&images) {
                for (s, v) in sum.iter_mut().zip(linear_green(image)) {
                    *s += v;
                }
            }
        }
    }

    let block = |sum: &[f64], width: u32, first: [u32; 2]| -> f64 {
        (0..BLOCK * BLOCK)
            .map(|i| sum[((first[1] + i / BLOCK) * width + first[0] + i % BLOCK) as usize])
            .sum()
    };
    let [whole, parts @ ..] = &sums;
    let brightest = whole.iter().copied().fold(0.0, f64::max) * f64::from(BLOCK * BLOCK);
    for (part, at) in parts.iter().zip(PARTS) {
        let (mut least, mut most) = (f64::MAX, 0f64);
        for y in (0..SIZE[1]).step_by(BLOCK as usize) {
            for x in (0..SIZE[0]).step_by(BLOCK as usize) {
                let a = block(part, SIZE[0], [x, y]);
                let b = block(whole, WHOLE[0], [at[0] + x, at[1] + y]);
                (least, most) = (least.min(b), most.max(b));
                assert!(
                    (a - b).abs() < 0.003 * brightest,
                    "the block at {x}, {y} of the part at {at:?} is {a}, {b} in the wider image"
                );
            }
        }
        assert!(
            least < 0.5 * most,
            "the part at {at:?} shows one light level"
        );
    }
    assert_clean();
}

/// A frame dropped after it rendered a view, the view's first render or a later one, and a frame
/// that ends without a render that failed leave the next to render the view as if they never were,
/// at the exposure it had. Only ray reconstruction starts over.
#[test]
fn a_lost_render_leaves_its_view_as_it_found_it() {
    let d = device();
    let mut r = Renderer::new(d, renderer_desc()).unwrap();
    let resets = Arc::new(Mutex::new(Vec::new()));
    let fails = Arc::new(AtomicBool::new(false));
    assert!(r.set_reconstruction(Passthrough {
        resets: Arc::clone(&resets),
        fails: Arc::clone(&fails),
        shows: None,
    }));
    let loading = r.loading();
    let worker = {
        let l = Arc::clone(&loading);
        std::thread::spawn(move || l.run_worker())
    };
    let mut frame = 0;
    let mount = mount_pack(&mut r, &floor_and_box(), &mut frame);
    let models = ["floor", "box"].map(|name| r.model(mount, AssetId::from_name(name)).unwrap());
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = d
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, 320, 240, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let output = ViewOutput {
        local_exposure: Some(LocalExposure { strength: 0.5 }),
        white_balance: Some(AutoWhiteBalance::default()),
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    // Each frame's mean green and the pre-exposure it leaves, of a scene and a view of its own, with
    // frames `dropped` and renders `failed` before them.
    let mut render = |dropped: &[usize], failed: &[usize]| {
        let scene = r
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        let history = r.create_view_history().unwrap();
        r.wait_paths().unwrap();
        resets.lock().unwrap().clear();
        let mut placed = false;
        let mut shown = Vec::new();
        for i in 0..4 {
            let lost = dropped.contains(&i) || failed.contains(&i);
            for lost in [true, false].into_iter().filter(|l| lost || !l) {
                frame += 1;
                let listed = [scene];
                let mut f = r
                    .begin_frame(FrameDesc {
                        time: time(frame),
                        scenes: &listed,
                        display: None,
                    })
                    .unwrap();
                if !std::mem::replace(&mut placed, true) {
                    place_floor_and_box(&f, scene, models);
                }
                let eye = DVec3::new(3.0, 2.5, 5.0);
                let fail = lost && failed.contains(&i);
                fails.store(fail, Ordering::Relaxed);
                let rendered = f.render_view(
                    &view_of(scene, history, eye, &image),
                    &ViewLighting::default(),
                    &output,
                    &mut ViewHooks::default(),
                );
                assert_eq!(rendered.is_err(), fail);
                if lost && !fail {
                    continue;
                }
                wait(f.end().unwrap());
                if lost {
                    continue;
                }
                let green = linear_green(&image);
                let f = r
                    .begin_frame(FrameDesc {
                        time: time(frame),
                        scenes: &[],
                        display: None,
                    })
                    .unwrap();
                let exposed = f.exposure_telemetry(history).unwrap().pre_exposure;
                wait(f.end().unwrap());
                shown.push([
                    green.iter().sum::<f64>() / green.len() as f64,
                    f64::from(exposed),
                ]);
            }
        }
        (shown, std::mem::take(&mut *resets.lock().unwrap()))
    };
    let (expected, _) = render(&[], &[]);
    let (shown, resets) = render(&[0, 2], &[3]);
    // Two of each render but the second.
    assert_eq!(resets.len(), 7);
    assert!(
        resets[4] && resets[6],
        "ray reconstruction kept its history: {resets:?}"
    );
    for (i, (a, b)) in shown.iter().zip(&expected).enumerate() {
        for (a, b) in a.iter().zip(b) {
            assert!(
                (a / b - 1.0).abs() < 0.03,
                "render {i}: {shown:?} against {expected:?}"
            );
        }
    }
    loading.stop_workers();
    worker.join().unwrap();
    assert_clean();
}

/// `image`'s linear green, row by row, as an `OutputDebug::Linear` view wrote it.
fn linear_green(image: &orr_gpu::Texture) -> Vec<f64> {
    linear_rgb(image).iter().map(|p| p[1]).collect()
}

/// The linear color of an image `OutputDebug::Linear` left.
pub(super) fn linear_rgb(image: &orr_gpu::Texture) -> Vec<[f64; 3]> {
    let texels = read_texture(image, &TextureRegion::whole_mip(image.desc(), 0));
    bytemuck::pod_collect_to_vec::<u8, [u16; 4]>(&texels)
        .iter()
        .map(|t| {
            [t[0], t[1], t[2]]
                .map(|c| orr_color::srgb_decode(f64::from(half::f16::from_bits(c).to_f32())))
        })
        .collect()
}
