//! Content that is hard to denoise: a person of skin, hair and cloth who walks by a clip, dense fog
//! with the sun behind it, lit smoke and sparks, and a lens with little depth of field, in the yard
//! of `examples/usd/playground.usda`. Everything that moves is a function of the time, which a
//! recording swings to and fro ([`orr::play`]).
//!
//! `content [--view NAME] [--extent WxH] [--frames N] [--headless] [--out file.png]`: the views are
//! `walker`, `face`, `fog`, `lamp` (fog at dusk under a lamp), `smoke` (blended puffs and sparks),
//! `plume` (the puffs as smoke among the froxels), `puffs` (smoke of many small ones), `room` (large
//! ones, dense and around the eye), `specks` (thousands of clusters of a single small one), `focus`
//! and `focus-guide`, the last with the blur before the denoiser. `--stand-in FACTOR` takes the place of the denoiser with a pass that only
//! draws the particles over the traced image and dims the result, and `--bare` leaves out the yard
//! and the hair, whose kernels take long to compile in software. Headless runs render 480 x 270 for
//! 90 frames unless told otherwise.

use std::sync::Arc;
use std::time::Duration;

use bytemuck::Zeroable;
use orr::gpu::{
    Allocation, CommandList, ComputePipeline, Format, Hazards, MemoryKind, QueueKind, ShaderStage,
    SpecData, Stages, Texture, TextureDesc, TextureIndex, TextureMemory, TextureUsage,
    TimelinePoint, ViewDesc,
};
use orr::lighting::{ParticleDraw, SceneLightingSettings, ViewLighting};
use orr::math::{DVec3, Mat3, Quat, Vec3};
use orr::output::{
    DofPath, GuideReads, ReconstructionBackend, ReconstructionFeature, ReconstructionInputs,
    ReconstructionMode, ReconstructionSupport, ScreenshotRequest, UpscaleQuality, ViewOutput,
};
use orr::pack::material::{Material, slot};
use orr::pack::names::{self, ModelName};
use orr::pack::{AssetId, Target};
use orr::scene::{
    BoundTexture, ClusterTopology, DepthOfField, Focus, GroomDesc, GroomPose, GroupKind,
    GroupWriter, InstanceFlags, Lens, Light, MaterialGpu, Opacity, PackSource, PartitionRef,
    ProducerDesc, ProducerId, ProducerUpdate, Projection, RendererDesc, SceneCompute, SceneDesc,
    Shaping, TextureFilter, TransformGroupDesc, TransparencyPass,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_animation::{
    ClipSource, PieceDesc, Playback, PoolDesc, PoseArrays, PoseKernels, Rig, Sample, SkinnedPool,
    joint_remap,
};
use orr_atmosphere::presets::solar_disc;
use orr_atmosphere::{Atmosphere, AtmosphereState, HeightFog};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, Source, Subdivision, UsdSettings};
use orr_examples::field::Heights;
use orr_examples::fly::Camera;
use orr_examples::linked::KERNELS;
use orr_examples::scene::direction;
use orr_examples::shaders::types::Meadow;
use orr_examples::shaders::{fireflies, stand_in};
use orr_examples::{
    Capture, Options, Workers, assert_clean, device, enable_reconstruction, fixed_time, mount_at,
};

const YARD: &str = "playground";
const PERSON: &str = "walker";
const CLOTHES: &str = "clothes";

const EXTENT: [u32; 2] = [480, 270];
const FRAMES: u64 = 90;
/// The frame id the first rendered frame follows, so headless runs repeat exactly.
const FIRST_FRAME: u64 = 60;
const GROUND_COLOR: [f32; 3] = [0.24, 0.22, 0.12];
/// s into the clip and the particles' paths that every image shows.
const MOMENT: f32 = 0.35;
/// Where the person is then, and m/s it walks along +Z, as fast as its feet go.
const PLACE: DVec3 = DVec3::new(0.3, 0.0, 3.4);
const STROLL_SPEED: f32 = 0.925;

/// Over and a little behind the person, and its candela.
const LAMP: DVec3 = DVec3::new(0.1, 3.4, 3.0);
const LAMP_INTENSITY: f32 = 20_000.0;

const PUFFS: ProducerId = ProducerId(0);
const SPARKS: ProducerId = ProducerId(1);
const HAIR: u32 = 2;
/// nits
const SPARK: f32 = 4000.0;

/// Particles of one kind.
#[derive(Clone, Copy)]
struct Swarm {
    id: ProducerId,
    clusters: u32,
    per_cluster: u32,
    radius: f32,
    size: f32,
    opacity: f32,
}

const SMOKE: Swarm = Swarm {
    id: PUFFS,
    clusters: 24,
    per_cluster: 16,
    radius: 1.6,
    size: 0.16,
    opacity: 0.12,
};
const SPARKLE: Swarm = Swarm {
    id: SPARKS,
    clusters: 16,
    per_cluster: 16,
    radius: 2.5,
    size: 0.012,
    opacity: 1.0,
};

struct Look {
    eye: Vec3,
    target: Vec3,
    fov: f32,
    /// Elevation and azimuth in degrees.
    sun: [f32; 2],
    /// Extinction at the ground in 1/m, and m of its fall by e.
    fog: [f32; 2],
    /// The puffs' way into the image, where there are particles.
    puffs: Option<Opacity>,
    smoke: Swarm,
    /// A lamp over the person.
    lamp: bool,
    f_number: Option<f32>,
    dof_path: DofPath,
}

fn look(name: &str) -> Look {
    let walker = Look {
        eye: Vec3::new(1.2, 1.8, 7.6),
        target: Vec3::new(0.3, 1.0, 3.0),
        fov: 40.0,
        sun: [24.0, 108.0],
        fog: [5e-4, 150.0],
        puffs: None,
        smoke: SMOKE,
        lamp: false,
        f_number: None,
        dof_path: DofPath::AfterRr,
    };
    let face = Look {
        eye: Vec3::new(0.62, 1.66, 4.35),
        target: Vec3::new(0.3, 1.62, 3.4),
        fov: 32.0,
        ..walker
    };
    match name {
        "walker" => walker,
        "face" => face,
        // Toward the sun, which the trees and the crates cut into shafts.
        "fog" => Look {
            eye: Vec3::new(-4.5, 1.7, 6.5),
            target: Vec3::new(2.0, 1.6, 1.0),
            fov: 50.0,
            sun: [14.0, 60.0],
            fog: [0.05, 6.0],
            ..walker
        },
        "smoke" => Look {
            puffs: Some(Opacity::Particle),
            ..walker
        },
        "plume" => Look {
            puffs: Some(Opacity::Smoke),
            lamp: true,
            ..walker
        },
        "puffs" => Look {
            smoke: Swarm {
                clusters: 256,
                size: 0.05,
                opacity: 0.3,
                ..SMOKE
            },
            ..look("plume")
        },
        "room" => Look {
            smoke: Swarm {
                clusters: 48,
                radius: 4.0,
                size: 0.3,
                ..SMOKE
            },
            ..look("plume")
        },
        "specks" => Look {
            smoke: Swarm {
                clusters: 4096,
                per_cluster: 1,
                size: 0.03,
                opacity: 0.4,
                ..SMOKE
            },
            ..look("plume")
        },
        "lamp" => Look {
            sun: [3.0, 60.0],
            fog: [0.08, 6.0],
            lamp: true,
            ..walker
        },
        "focus" => Look {
            f_number: Some(1.4),
            ..face
        },
        "focus-guide" => Look {
            f_number: Some(1.4),
            dof_path: DofPath::Guide,
            ..face
        },
        _ => panic!("no view {name}"),
    }
}

fn main() {
    let options = Options::from_args();
    let c = run(&options);
    let path = options.out_path("content");
    c.save_png(&path);
    log::info!("wrote {}", path.display());
    assert_clean();
}

fn run(options: &Options) -> Capture {
    let gpu = device();
    let look = look(options.value("--view").unwrap_or("walker"));
    let extent = options.extent(EXTENT);
    let desc = RendererDesc {
        kernels: &KERNELS,
        ..RendererDesc::default()
    };
    let mut renderer = Renderer::new(gpu, desc).expect("renderer");
    match options.value("--stand-in") {
        Some(dim) => {
            let dim = dim.parse().expect("--stand-in takes a factor");
            assert!(renderer.set_reconstruction(StandIn { dim }));
        }
        None => drop(enable_reconstruction(&mut renderer)),
    }
    let _workers = Workers::machine(renderer.loading());
    let (mount, mut frame) = mount_at(&mut renderer, PackSource::Memory(cook()), FIRST_FRAME);
    let kernels = PoseKernels::new(&mut renderer).expect("pose kernels");
    let drift = renderer
        .compute_pipeline(&fireflies::MODULE, "main", SpecData::default())
        .expect("the particles' kernel");
    let blend = ParticleDraw::new(gpu, &KERNELS).expect("the particles' draw");

    let scene = renderer
        .create_scene(&SceneDesc::default(), &SceneLightingSettings::default())
        .expect("scene");
    let history = renderer.create_view_history().expect("view history");
    options.wait_for_paths(&mut renderer);
    let atmosphere = Atmosphere {
        ground_albedo: orr_examples::rec2020(GROUND_COLOR),
        height_fog: Some(HeightFog {
            density: look.fog[0],
            falloff_height: look.fog[1],
            base_height: 0.0,
            albedo: Vec3::splat(0.98),
            droplet_diameter: 10.0,
        }),
        ..Atmosphere::earth(DVec3::ZERO, Vec3::Y)
    };
    let mut sky = AtmosphereState::new(gpu, &atmosphere, 0).expect("atmosphere");
    sky.skip_fades();
    let layout = renderer
        .layout(mount, AssetId::from_name(&names::layout(YARD)))
        .expect("the yard");
    let ground = Heights::new(gpu, 2, 100.0, [-50.0; 2], |_, _| 0.0).expect("heights");
    let mut meadow = gpu
        .gpu_malloc::<Meadow>(MemoryKind::Upload, 1, "meadow")
        .expect("meadow");
    meadow.as_mut_slice().expect("upload is mapped")[0] = Meadow {
        ground: ground.raster(),
        ..Zeroable::zeroed()
    };

    let part = |stage: &str, name: &str| {
        let id = AssetId::from_name(&ModelName::source(name).entry(stage));
        let model = renderer.model(mount, id).expect("a part of the person");
        let skeleton = renderer.model_skeleton(model).expect("a model");
        (model, skeleton.expect("a skeleton"))
    };
    let parts = [
        part(PERSON, "Walker"),
        part(CLOTHES, "Shirt"),
        part(CLOTHES, "Trousers"),
    ];
    let info = |skeleton| renderer.skeleton_info(mount, skeleton).expect("a skeleton");
    let mut rig = Rig::new(info(parts[0].1));
    let walk = AssetId::from_name(&ModelName::source("Walker").clip(PERSON, "Walk"));
    let walk = rig.add_clip(ClipSource {
        cpu: Some(renderer.decode_clip(mount, walk).expect("the walk")),
        gpu: None,
    });
    let period = rig.duration(Playback::looping(walk).clip);
    let remaps = parts.map(|(_, s)| joint_remap(rig.skeleton(), &info(s)).expect("joints"));
    let pieces: Vec<PieceDesc<'_>> = (parts.iter().zip(&remaps))
        .map(|(&(model, skeleton), remap)| PieceDesc {
            model,
            skeleton: renderer.skeleton(mount, skeleton).expect("on the GPU"),
            remap: Some(remap),
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: f32::INFINITY,
        })
        .collect();
    let hairs = renderer.groom_sections(parts[0].0).expect("hair").len() as u32;

    frame += 1;
    let listed = [scene];
    let f = renderer
        .begin_frame(FrameDesc {
            time: fixed_time(frame),
            scenes: &listed,
            display: None,
        })
        .expect("begin frame");
    let swarms = {
        let mut materials = f.materials();
        let mut create = |m: Material| {
            let m = MaterialGpu::new(&m, &[BoundTexture::NONE; slot::COUNT]);
            materials.create(&m).expect("material")
        };
        [
            create(Material {
                base_color: [0.8; 3],
                alpha_mode: Material::BLEND,
                geometry_opacity: look.smoke.opacity,
                ..Material::default()
            }),
            create(Material {
                base_color: [0.1; 3],
                emission_color: orr_examples::rec2020([1.0, 0.8, 0.35]).to_array(),
                emission_luminance: SPARK,
                ..Material::default()
            }),
        ]
    };
    let mut w = f.scene(scene).expect("scene writer");
    // The yard and the hair take long to compile in software.
    let bare = options.has("--bare");
    for partition in 0..if bare { 0 } else { layout.partitions.len() } {
        w.add_partition(&PartitionRef {
            layout: &layout,
            partition,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: f32::INFINITY,
            animation_range: 0.0,
            user_tag: 0,
            splat_nits: 200.0,
        })
        .expect("partition");
    }
    let pool = PoolDesc {
        scene,
        rig: &rig,
        skeleton: pieces[0].skeleton,
        pieces: &pieces,
        capacity: 1,
        anchor: DVec3::ZERO,
    };
    let mut pool = SkinnedPool::new(gpu, &mut w, &pool).expect("the person");
    let person = pool.alloc().expect("a slot");
    let mut poses = PoseArrays::new(rig.joint_count(), 1);
    for section in 0..if bare { 0 } else { hairs } {
        let hair = GroomDesc {
            model: parts[0].0,
            section,
            transform: (pool.placements(), 0),
            pose: GroomPose::Palette(pool.palette(), 0),
            ..GroomDesc::default()
        };
        w.set_groom(ProducerId(HAIR + section), Some(&hair))
            .expect("hair");
    }
    if let Some(puffs) = look.puffs {
        let world = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor: DVec3::ZERO,
            })
            .expect("transform group");
        w.transforms(world, 0, 1).expect("transforms")[0] = orr::math::Affine3::IDENTITY.into();
        for (swarm, material) in [&look.smoke, &SPARKLE].into_iter().zip(swarms) {
            let triangles = octahedra(swarm.per_cluster);
            let topology = [ClusterTopology {
                vertex_count: 6 * swarm.per_cluster,
                triangles: &triangles,
            }];
            let desc = ProducerDesc {
                max_clusters: swarm.clusters,
                max_vertices: swarm.clusters * 6 * swarm.per_cluster,
                update: ProducerUpdate::EveryFrame,
                topologies: &topology,
                materials: &[material],
                transform: (world, 0),
                opacity: if swarm.id == PUFFS {
                    puffs
                } else {
                    Opacity::Particle
                },
                previous_positions: true,
                ..ProducerDesc::default()
            };
            w.set_producer(swarm.id, Some(&desc)).expect("particles");
        }
    }
    sky.set_lights(&[w
        .add_light(&Light::Directional(solar_disc(direction(look.sun))))
        .expect("sun")]);
    if look.lamp {
        w.add_light(&Light::Sphere {
            position: LAMP,
            radius: 0.05,
            intensity: orr_examples::rec2020([1.0, 0.78, 0.5]) * LAMP_INTENSITY,
            shaping: Some(Shaping {
                axis: Vec3::NEG_Y,
                cone_angle: 0.6,
                cone_softness: 0.3,
                focus: 0.0,
                focus_tint: Vec3::ZERO,
            }),
            shadows: true,
        })
        .expect("lamp");
    }
    w.set_environment(sky.data());
    w.set_medium(sky.data());
    drop(w);

    let target = {
        let usage = TextureUsage::STORAGE | TextureUsage::SAMPLED;
        let [w, h] = extent;
        gpu.create_texture(
            &TextureDesc::d2(Format::Rgba8Unorm, w, h, usage),
            TextureMemory::Dedicated,
            "content target",
        )
        .expect("target")
    };
    let eye = Camera::looking("eye", look.eye, look.target, look.fov);
    let lens = Lens {
        depth_of_field: look.f_number.map(|f_number| DepthOfField {
            f_number,
            focus: Focus::Manual {
                distance_m: (look.target - look.eye).length() - 0.1,
            },
            blades: 0,
            round_at_f_number: 0.0,
            max_coc: 0.1,
        }),
        ..Lens::default()
    };
    let mut output = ViewOutput::default();
    output.post.dof_path = look.dof_path;
    let lighting = ViewLighting::default();

    let recording = std::env::var_os("ORR_REC").is_some();
    let frames = options.frames.unwrap_or(FRAMES);
    let mut previous = MOMENT;
    let mut last: Option<(u64, TimelinePoint)> = None;
    f.end().expect("end frame");
    for i in 0.. {
        if !recording && i >= frames {
            break;
        }
        let mut f = renderer
            .begin_frame(FrameDesc {
                time: fixed_time(frame + 1 + i),
                scenes: &listed,
                display: None,
            })
            .expect("begin frame");
        let now = MOMENT + orr::play() / 60.0;
        let sample = Sample {
            clip: walk,
            time: now.rem_euclid(period),
            weight: 1.0,
        };
        poses.sample(&rig, 0, &[sample]);
        poses.pose_mut(0).update_model(&rig);
        pool.pose_cpu(person, poses.pose_mut(0).model());
        let ahead = f64::from(STROLL_SPEED * (now - MOMENT));
        let place = PLACE + DVec3::Z * ahead;
        if i == 0 {
            pool.teleport(person, place, Mat3::from_quat(Quat::IDENTITY));
        } else {
            pool.set_transform(person, place, Mat3::IDENTITY);
        }
        let mut w = f.scene(scene).expect("scene writer");
        pool.write(&mut w).expect("the person's place");
        drop(w);

        let id = f.id();
        let final_frame = !recording && i + 1 == frames;
        let view = LitView {
            scene,
            history,
            position: eye.position,
            rotation: eye.rotation(),
            projection: Projection {
                fov_y: eye.fov_y,
                near: 0.05,
            },
            lens,
            camera_cut: false,
            not_rendering_scene: false,
            screenshot: final_frame.then_some(ScreenshotRequest::Display { include_ui: false }),
            texture_filter: TextureFilter::Hardware,
            target: ViewTarget::Texture(&target),
        };
        f.prepare_view(&view, &lighting, &output)
            .expect("prepare view");
        f.update_scenes(&mut |c: &mut SceneCompute<'_, '_>| {
            sky.record(c, &[]).expect("sky passes");
            pool.record(c, &kernels).expect("the person's pose");
            for swarm in [&look.smoke, &SPARKLE]
                .into_iter()
                .filter(|_| look.puffs.is_some())
            {
                let root = c
                    .put_root(&fireflies::Root {
                        scene: c.root,
                        meadow: meadow.gpu(),
                        producer: c.producer_entry(swarm.id).expect("the particles are set"),
                        clusters: swarm.clusters,
                        center_x: PLACE.x as f32,
                        center_z: PLACE.z as f32,
                        radius: swarm.radius,
                        size: swarm.size,
                        time: now,
                        previous_time: previous,
                        per_cluster: swarm.per_cluster,
                        _pad0: 0,
                        _pad1: 0,
                        _pad2: 0,
                    })
                    .expect("the particles' root");
                let groups = [swarm.clusters.div_ceil(64), 1, 1];
                c.cmd.dispatch(c.pipeline(drift), root, groups);
            }
            c.cmd
                .barrier(Stages::COMPUTE, Stages::ALL, Hazards::empty());
        })
        .expect("update scenes");
        previous = now;
        let mut particles = |pass: &mut TransparencyPass<'_, '_>, lighting| {
            blend.record(pass, lighting).expect("particles");
        };
        let mut hooks = ViewHooks {
            transparency: look.puffs.is_some().then_some(&mut particles as _),
            ..ViewHooks::default()
        };
        f.render_view(&view, &lighting, &output, &mut hooks)
            .expect("render view");
        last = Some((id, f.end().expect("end frame")));
    }
    let (id, point) = last.expect("a frame");
    gpu.queue(QueueKind::Render)
        .expect("render queue")
        .wait(point, Duration::from_secs(60))
        .expect("wait");
    let shot = renderer.screenshots(history, id).pop();
    let captured = Capture::from_screenshot(&shot.expect("the last frame"));
    drop(pool);
    drop(target);
    drop(sky);
    drop(renderer);
    gpu.collect_garbage();
    captured
}

/// The triangles of a particle cluster: octahedra of the vertices +x, -x, +y, -y, +z and -z.
fn octahedra(count: u32) -> Vec<[u8; 3]> {
    let faces = [
        [0, 2, 4],
        [2, 1, 4],
        [1, 3, 4],
        [3, 0, 4],
        [2, 0, 5],
        [1, 2, 5],
        [3, 1, 5],
        [0, 3, 5],
    ];
    (0..count)
        .flat_map(|p| faces.map(|f| f.map(|k| (p * 6 + k) as u8)))
        .collect()
}

/// The yard, the person and the clothes, cooked into an in-memory pack.
fn cook() -> Arc<[u8]> {
    // Bazel's CARGO_MANIFEST_DIR is relative.
    let root = test_util::dirs::workspace().unwrap_or_default();
    let folder = root.join(env!("CARGO_MANIFEST_DIR")).join("usd");
    let assets = [YARD, PERSON, CLOTHES].map(|name| AssetSpec {
        name: name.into(),
        source: Source::Usd {
            path: folder.join(format!("{name}.usda")),
            settings: UsdSettings {
                subdivision: Subdivision::Hull,
                ..UsdSettings::default()
            },
        },
    });
    let manifest = Manifest {
        archives: vec![ArchiveSpec::new(Target::Memory, assets.into())],
    };
    orr_cook::cook(&manifest, &Default::default())
        .expect("cook")
        .memory
        .remove(0)
}

/// Takes the place of a denoiser.
struct StandIn {
    dim: f32,
}

struct StandInFeature {
    size: [u32; 2],
    dim: f32,
    pipeline: ComputePipeline,
    roots: Allocation<stand_in::Root>,
    frame: u64,
}

impl ReconstructionBackend for StandIn {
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
    ) -> orr::output::Result<Box<dyn ReconstructionFeature>> {
        self.feature_at(output, output)
    }

    fn feature_at(
        &self,
        _: [u32; 2],
        output: [u32; 2],
    ) -> orr::output::Result<Box<dyn ReconstructionFeature>> {
        let stage = ShaderStage::new(device(), &stand_in::MODULE, "main", SpecData::default())?;
        Ok(Box::new(StandInFeature {
            size: output,
            dim: self.dim,
            pipeline: device().create_compute_pipeline(&stage, "stand-in")?,
            roots: device().gpu_malloc(MemoryKind::Upload, STAND_IN_ROOTS, "stand-in roots")?,
            frame: 0,
        }))
    }
}

/// More than the frames in flight.
const STAND_IN_ROOTS: u64 = 8;

impl ReconstructionFeature for StandInFeature {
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
    ) -> orr::output::Result<()> {
        let slot = self.frame % STAND_IN_ROOTS;
        self.frame += 1;
        let gpu = device();
        let slot_of = || {
            let slot = gpu.alloc_image_slot()?;
            gpu.free_image_slot_after_submitted(slot);
            Ok::<_, orr::gpu::Error>(slot)
        };
        let sampled = |texture: &Texture| {
            Ok::<_, orr::gpu::Error>(gpu.write_sampled(slot_of()?, texture, &ViewDesc::default()))
        };
        let layer = inputs.transparency.map(sampled).transpose()?;
        let output = gpu.write_storage(slot_of()?, inputs.output, &ViewDesc::default());
        self.roots.as_mut_slice().expect("upload is mapped")[slot as usize] = stand_in::Root {
            color: sampled(inputs.color)?,
            transparency: layer.unwrap_or(TextureIndex::NONE),
            output,
            dim: self.dim,
            width: self.size[0],
            height: self.size[1],
            _pad0: 0,
            _pad1: 0,
        };
        let groups = [self.size[0].div_ceil(8), self.size[1].div_ceil(8), 1];
        list.dispatch(&self.pipeline, self.roots.gpu().offset(slot), groups);
        Ok(())
    }
}
