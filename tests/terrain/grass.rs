//! orr_terrain's field of grass on the GPU: how bright the grass it leaves undrawn looks beside the
//! blades themselves, where blades stand as the eye moves, how wind bends them, how much a frame
//! lists, and what clearings leave.

use std::f32::consts::{PI, TAU};

use bytemuck::Zeroable;
use orr::lighting::{ReferenceSettings, ViewLighting};
use orr::output::{Exposure, OutputDebug, ViewOutput, exposure_from_ev100};
use orr::scene::{
    DirectionalLight, DiscProfile, DomeGpu, GroupKind, GroupWriter, InstanceFlags, InstancesDesc,
    Lens, Light, LightId, OpaquePass, ProducerId, Projection, RendererDesc, SceneDesc, SceneId,
    TextureFilter, TransformGroupDesc, ViewHistoryId,
};
use orr::{FrameDesc, LitView, Renderer, ViewHooks, ViewTarget};
use orr_cook::{ArchiveSpec, AssetSpec, Manifest, MeshInput, MeshSettings, Source};
use orr_gpu::{
    Allocation, Format, GpuPtr, MemoryKind, ShaderModule, Texture, TextureDesc, TextureMemory,
    TextureRegion, TextureUsage,
};
use orr_math::{Affine3, DVec2, DVec3, IVec2, Mat4, Quat, UVec2, Vec2, Vec3};
use orr_pack::material::Material;
use orr_pack::{AssetId, Span, Target};
use orr_terrain::gpu::Field;
use orr_terrain::grass::{
    Clearing, ClearingProfile, FrameInput, Grass, GrassDesc, GrassSettings, Look as Sways, Palette,
    Pipelines, SiteData, Sun, TILE_SIZE, tile_of,
};
use tests::gpu::{assert_clean, device, dispatch, read_texture, upload, wait};
use tests::renderer::{Workers, renderer_desc, time};
use tests::scene::{focus, mount_pack};
use tests::terrain::linked_grass as linked;
use tests::terrain::shaders::{clearings, drawn, kept, slid, tile};

/// m to each side of z = 0 that the ground's path takes (`site/site.slang`).
const PATH: f64 = 1.5;

/// The render size of a view.
const EXTENT: UVec2 = UVec2::new(192, 64);
const PROJECTION: Projection = Projection::Centered {
    fov_y: 0.12,
    near: 0.05,
};

/// Where a view looks from, and the sun it looks by.
#[derive(Clone, Copy)]
struct Look {
    eye: DVec3,
    forward: Vec3,
    sun: Sun,
}

impl Look {
    /// From 1.7 m over `at`, along `forward`.
    fn from(at: DVec2, forward: Vec3) -> Self {
        Self {
            eye: DVec3::new(at.x, 1.7, at.y),
            forward,
            sun: Sun::default(),
        }
    }

    /// The world to the view.
    fn rotation(&self) -> Quat {
        let up = if self.forward.y.abs() > 0.99 {
            Vec3::X
        } else {
            Vec3::Y
        };
        orr_math::camera::rh::view::look_at_quat(Vec3::ZERO, self.forward, up)
    }
}

/// The record that `PathSite` reads, a `float4`.
struct PathData;

impl SiteData for PathData {
    const TYPE: &'static str = "PathSite";
}

/// A renderer whose scene holds the level half of the ground, for fields of grass to grow on.
struct Bed {
    _workers: Workers,
    r: Renderer,
    scene: SceneId,
    pipelines: Pipelines,
    /// The ground's data, for each frame in flight and one more.
    grounds: Allocation<[f32; 4]>,
    _sky: Allocation<DomeGpu>,
    sun: LightId,
    /// m: how far the ground is raised.
    raised: f32,
    /// Whether frames are dropped once their scene is updated, so that the GPU never runs them.
    dropping: bool,
    /// The frames begun.
    frame: u32,
}

impl Bed {
    /// Ground of `soil` under a sky as bright as `sky` from every side.
    fn new(soil: [f32; 3], sky: f32) -> Self {
        let desc = RendererDesc {
            kernels: &linked::KERNELS,
            ..renderer_desc()
        };
        let slots = desc.frames_in_flight + 1;
        let mut r = Renderer::new(device(), desc).unwrap();
        let workers = Workers::with_loading(r.loading(), 1);
        let corners = [(-60.0, -40.0), (0.0, -40.0), (0.0, 40.0), (-60.0, 40.0)];
        let mesh = MeshInput {
            positions: corners.map(|(x, z)| Vec3::new(x, 0.0, z)).to_vec(),
            normals: vec![Vec3::Y; 4],
            indices: vec![0, 2, 1, 0, 3, 2],
            sections: vec![Span { first: 0, count: 6 }],
            ..MeshInput::default()
        };
        let asset = AssetSpec {
            name: "ground".into(),
            source: Source::Mesh {
                mesh,
                materials: vec![Material {
                    base_color: soil,
                    specular_weight: 0.0,
                    surface: linked::surface::GROUND,
                    ..Material::default()
                }],
                settings: MeshSettings::default(),
            },
        };
        let manifest = Manifest {
            archives: vec![ArchiveSpec::new(Target::Memory, vec![asset])],
        };
        let pack = orr_cook::cook(&manifest, &Default::default())
            .unwrap()
            .memory
            .remove(0);
        let mut frame = 0;
        let mount = mount_pack(&mut r, &pack, &mut frame);
        let model = r.model(mount, AssetId::from_name("ground")).unwrap();
        let pipelines = Pipelines::new(&mut r).unwrap();
        let scene = r
            .create_scene(&SceneDesc::default(), &Default::default())
            .unwrap();
        let sky = upload(
            &[DomeGpu {
                color: [sky; 3],
                from_world: orr_pack::AffineRows::from(Affine3::IDENTITY).rows,
                primaries: orr_color::Primaries::Rec2020.id().into(),
                ..DomeGpu::zeroed()
            }],
            "sky",
        );

        frame += 1;
        let list = [scene];
        let mut f = r
            .begin_frame(FrameDesc {
                time: time(frame),
                scenes: &list,
                display: None,
            })
            .unwrap();
        let sun = {
            let mut s = f.scene(scene).unwrap();
            s.set_environment(sky.gpu());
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
                material_set: None,
                flags: InstanceFlags::RASTER | InstanceFlags::RAY,
                rt_range: 1000.0,
                animation_range: 0.0,
                user_tag: 0,
            })
            .unwrap();
            f.add_focus(scene, focus(DVec3::ZERO)).unwrap();
            s.add_light(&light(Sun::default(), 0.0)).unwrap()
        };
        f.update_scenes(&mut |_| {}).unwrap();
        wait(f.end().unwrap());
        Self {
            _workers: workers,
            r,
            scene,
            pipelines,
            grounds: device()
                .gpu_malloc(MemoryKind::Upload, slots.into(), "grounds")
                .unwrap(),
            _sky: sky,
            sun,
            raised: 0.0,
            dropping: false,
            frame,
        }
    }

    fn desc(&self, settings: GrassSettings) -> GrassDesc {
        GrassDesc {
            scene: self.scene,
            producer: ProducerId(0),
            surface: linked::surface::GRASS,
            traced_surface: Some(linked::surface::TRACED_GRASS),
            drawn: linked::drawn::GRASS,
            pipelines: self.pipelines,
            settings,
            frames_in_flight: self.grounds.len() as u32 - 1,
            profile_capacity: 0,
        }
    }

    /// Runs a frame of `field` in still air for `look`, and renders `view`. Returns the frame's field
    /// and its id.
    fn frame(
        &mut self,
        field: &mut Grass,
        look: Look,
        view: Option<&Shot<'_>>,
    ) -> (GpuPtr<Field>, u64) {
        self.frame += 1;
        let time = time(self.frame);
        let list = [self.scene];
        let desc = FrameDesc {
            time,
            scenes: &list,
            display: None,
        };
        let mut f = self.r.begin_frame(desc).unwrap();
        let id = f.id();
        let slot = id % self.grounds.len();
        self.grounds.as_mut_slice().unwrap()[slot as usize] = field
            .origin(look.eye)
            .as_vec3()
            .extend(self.raised)
            .to_array();
        let rotation = look.rotation();
        let written = {
            let mut s = f.scene(self.scene).unwrap();
            if let Some(view) = view {
                s.set_light(self.sun, &light(look.sun, view.sunlight))
                    .unwrap();
            }
            let input = FrameInput {
                frame: id,
                eye: look.eye,
                forward: look.forward,
                clip_from_eye: PROJECTION.clip_from_view(EXTENT) * Mat4::from_quat(rotation),
                sun: look.sun,
                site: self.grounds.gpu().offset(slot).cast::<PathData>(),
                site_version: self.raised.to_bits().into(),
            };
            let written = field.write(&mut f.materials(), &mut s, &input).unwrap();
            s.set_surface_data(written.address());
            written
        };
        f.update_scenes(&mut |c| field.record(c).unwrap()).unwrap();
        if self.dropping {
            return (written, id);
        }
        if let Some(view) = view {
            let draw = f.mesh_pipeline(field.pipeline());
            let mut blades =
                |pass: &mut OpaquePass<'_, '_>| field.draw(pass, draw).expect("grass draw");
            // A reference view sees only what rays trace.
            let mut hooks = ViewHooks::default();
            if !view.reference {
                hooks.opaque = Some(&mut blades);
            }
            f.render_view(
                &LitView {
                    scene: self.scene,
                    history: view.history,
                    position: look.eye,
                    rotation: rotation.inverse(),
                    projection: PROJECTION,
                    lens: Lens {
                        glare: None,
                        ..Lens::default()
                    },
                    camera_cut: false,
                    not_rendering_scene: false,
                    screenshot: None,
                    texture_filter: TextureFilter::Hardware,
                    target: ViewTarget::Texture(view.image),
                },
                &ViewLighting {
                    max_bounces: 12,
                    reference: view.reference.then(|| ReferenceSettings {
                        photons: 0,
                        ..ReferenceSettings::default()
                    }),
                    ..ViewLighting::default()
                },
                &ViewOutput {
                    exposure: Exposure::Manual { ev100: EV100 },
                    debug: OutputDebug::Linear,
                    ..ViewOutput::default()
                },
                &mut hooks,
            )
            .unwrap();
        }
        field.read_counts(f.list().unwrap(), id);
        wait(f.end().unwrap());
        (written, id)
    }

    /// Ends the scene's use of `field`.
    fn remove(&mut self, mut field: Grass) {
        self.frame += 1;
        let list = [self.scene];
        let mut f = self
            .r
            .begin_frame(FrameDesc {
                time: time(self.frame),
                scenes: &list,
                display: None,
            })
            .unwrap();
        field
            .remove(&mut f.materials(), &mut f.scene(self.scene).unwrap())
            .unwrap();
        f.update_scenes(&mut |_| {}).unwrap();
        wait(f.end().unwrap());
    }
}

/// A view to render.
struct Shot<'a> {
    history: ViewHistoryId,
    image: &'a Texture,
    /// lux: what the sun does to a surface across its beam.
    sunlight: f32,
    /// Whether it is rendered as a reference, which shows the blades that rays trace, or in real time,
    /// which shows those the field draws.
    reference: bool,
}

/// The exposure the views are rendered at.
const EV100: f32 = 15.0;

/// `sun` as a light that does `lux` to a surface across its beam.
fn light(sun: Sun, lux: f32) -> Light {
    Light::Directional(DirectionalLight {
        direction_to_light: sun.direction.try_normalize().unwrap_or(Vec3::Y),
        illuminance: Vec3::splat(lux),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    })
}

/// The unit direction `up` degrees over the ground and `about` degrees around from x.
fn toward(up: f32, about: f32) -> Vec3 {
    let (y, along) = up.to_radians().sin_cos();
    let (z, x) = about.to_radians().sin_cos();
    Vec3::new(along * x, y, along * z)
}

/// Blades too far off for rays to trace, and the ground past the last of them, are as bright and as
/// green as the same blades are where every one is drawn and traced: from low and from high, with the
/// sun behind the eye, beside it and before it, whether they are pale and waxy or dark and matte.
#[test]
fn grass_far_off_looks_as_its_blades_do() {
    const SKY: f32 = 3000.0;
    const OVER_SKY: f32 = 5.0;
    const SOIL: [f32; 3] = [0.2, 0.15, 0.1];
    const FRAMES: u32 = 16;
    // Every blade a view sees drawn and traced as it stands, and few that it doesn't.
    let near = GrassSettings {
        full: 20.0,
        tuft_start: 20.0,
        tuft_full: 20.0,
        height_fade: 20.0,
        range: 24.0,
        exact_blades: 1 << 19,
        chords: 0,
        cast_fade: 17.0,
        cast_range: 18.0,
        cast_cone: 0.4,
        cast_stretch: 8.0,
        ..GrassSettings::default()
    };
    // None as far off as a view looks.
    let bare = GrassSettings {
        full: 0.5,
        tuft_start: 0.5,
        tuft_full: 0.5,
        height_fade: 0.5,
        range: 1.0,
        exact_blades: 0,
        chords: 0,
        cast_fade: 0.0,
        cast_range: 0.0,
        ..GrassSettings::default()
    };
    let waxy = Palette {
        live: [0.222, 0.343, 0.106],
        dry: [0.414, 0.435, 0.171],
        dead_share: 0.25,
        color_jitter: 0.15,
        height_variance: 0.3,
        dead_patch_size: 1.0,
        root: [0.333, 0.409, 0.185],
        tip_dryness: 0.8,
        roughness: [0.55, 0.85],
    };
    let matte = Palette {
        live: [0.05, 0.06, 0.025],
        dry: [0.08, 0.07, 0.03],
        root: [0.06, 0.07, 0.03],
        roughness: [1.0, 1.0],
        ..waxy
    };

    let mut bed = Bed::new(SOIL, SKY);
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = device()
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, EXTENT.x, EXTENT.y, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let at = DVec3::new(-20.0, 0.1, 12.0);
    let ups = [15.0, 35.0, 70.0];
    let suns = [("behind", 180.0), ("beside", 90.0), ("before", 0.0)];
    let mut looks = Vec::new();
    for up in ups {
        for (side, about) in suns {
            let from = toward(up, 180.0);
            let look = Look {
                eye: at + 12.0 * from.as_dvec3(),
                forward: -from,
                sun: Sun {
                    direction: toward(35.0, about),
                    over_sky: OVER_SKY,
                },
            };
            looks.push((format!("{up} degrees up, sun {side}"), look));
        }
    }
    type Kind = (Palette, f32);
    let mut seen = |kind: Kind, settings: GrassSettings, traced: bool, reference: bool| {
        let mut desc = bed.desc(settings);
        if reference {
            desc.traced_surface = None;
        }
        let mut field = Grass::new(device(), &desc).unwrap();
        field.look.traced = traced;
        field.look.soil = SOIL;
        field.look.translucency = kind.1;
        field.set_palettes(&[kind.0]).unwrap();
        let means = looks.iter().map(|(_, look)| {
            let history = bed.r.create_view_history().unwrap();
            bed.r.wait_paths().unwrap();
            let view = Shot {
                history,
                image: &image,
                sunlight: PI * SKY * OVER_SKY,
                reference,
            };
            let view = Some(&view);
            // The first lists the blades that the next ones trace.
            bed.frame(&mut field, *look, view);
            let mut sum = Vec3::ZERO;
            for _ in 0..FRAMES {
                bed.frame(&mut field, *look, view);
                sum += mean(&image);
            }
            bed.r.destroy_view_history(history);
            sum / FRAMES as f32
        });
        let means: Vec<Vec3> = means.collect();
        bed.remove(field);
        means
    };
    let mut off = Vec::new();
    for (kind, of) in [("waxy", (waxy, 0.6)), ("matte", (matte, 1.0))] {
        let blades = seen(of, near, true, true);
        let worn = seen(of, near, false, false);
        let ground = seen(of, bare, true, true);
        for (k, (what, _)) in looks.iter().enumerate() {
            for (far, is) in [("blades", worn[k]), ("ground", ground[k])] {
                let ratio = is / blades[k];
                if !(ratio - 1.0).abs().cmple(Vec3::splat(0.15)).all() {
                    off.push(format!("{kind}, {what}: far {far} are {ratio} as bright"));
                }
            }
        }
    }
    drop(bed);
    assert!(off.is_empty(), "{}", off.join("\n"));
    assert_clean();
}

/// The mean of `image`'s pixels, which a view wrote as `OutputDebug::Linear`, in nits over the
/// exposure's.
fn mean(image: &Texture) -> Vec3 {
    let texels = read_texture(image, &TextureRegion::whole_mip(image.desc(), 0));
    let texels = bytemuck::pod_collect_to_vec::<u8, [u16; 4]>(&texels);
    let sum: Vec3 = texels
        .iter()
        .map(|t| {
            Vec3::from_array([t[0], t[1], t[2]].map(|c| {
                let c = f64::from(half::f16::from_bits(c).to_f32());
                assert!(c < 1.0, "a pixel past white");
                orr_color::srgb_decode(c) as f32
            }))
        })
        .sum();
    sum / texels.len() as f32 / exposure_from_ev100(EV100)
}

/// A tile grows the same blades wherever the eye comes to it from, also once the field's origin has
/// stepped after the eye: as many as the density asks for, and none on the path.
#[test]
fn a_tile_grows_the_same_blades_for_every_eye() {
    let settings = GrassSettings::default();
    let mut bed = Bed::new([0.2; 3], 0.0);
    let mut field = Grass::new(device(), &bed.desc(settings)).unwrap();
    let candidates = (f64::from(settings.density) * TILE_SIZE * TILE_SIZE).round() as u32;
    let level = IVec2::new(-3, 2);
    let hill = IVec2::new(4, -3);
    let path = IVec2::new(-2, 0);
    let mut first: Option<Vec<Vec<[f64; 4]>>> = None;
    let mut origins = Vec::new();
    for eye in [
        DVec2::new(1.0, 2.0),
        DVec2::new(-39.0, 17.3),
        DVec2::new(101.0, -3.0),
    ] {
        let look = Look::from(eye, Vec3::NEG_Z);
        let (written, _) = bed.frame(&mut field, look, None);
        let origin = field.origin(look.eye);
        origins.push(origin);
        let tiles: Vec<_> = [level, hill, path]
            .into_iter()
            .map(|t| standing(written, t, candidates, origin))
            .collect();
        for t in &tiles[..2] {
            let share = t.len() as f64 / f64::from(candidates);
            assert!(share > 0.99, "{share} of a grown tile's blades stand");
        }
        let share = tiles[2].len() as f64 / f64::from(candidates);
        let grown = 1.0 - PATH / TILE_SIZE;
        assert!(
            (share - grown).abs() < 0.03,
            "{share} of the blades by the path stand, not {grown}"
        );
        assert!(tiles[2].iter().all(|b| b[2].abs() >= PATH));
        let Some(first) = &first else {
            first = Some(tiles);
            continue;
        };
        for (now, before) in tiles.iter().zip(first) {
            assert_eq!(now.len(), before.len());
            for (now, before) in now.iter().zip(before) {
                let moved = (0..4).map(|k| (now[k] - before[k]).abs());
                let moved = moved.fold(0.0, f64::max);
                assert!(moved < 1e-4, "{before:?} is now {now:?}");
            }
        }
    }
    assert_ne!(origins[0], origins[2], "the origin never stepped");
    bed.remove(field);
    drop(bed);
    assert_clean();
}

/// The blades that stand on tile `at` of `field`, whose origin is `origin`: each one's root in the
/// world and its height, in the order of its candidates.
fn standing(field: GpuPtr<Field>, at: IVec2, count: u32, origin: DVec3) -> Vec<[f64; 4]> {
    let blades = run(&tile::MODULE, count, |blades| tile::Root {
        field,
        blades,
        tile_x: at.x,
        tile_z: at.y,
        count,
        _pad0: 0,
    });
    let standing = blades.iter().filter(|b: &&[f32; 4]| b[3] > 0.0);
    standing
        .map(|b| {
            let p = origin + Vec3::new(b[0], b[1], b[2]).as_dvec3();
            [p.x, p.y, p.z, b[3].into()]
        })
        .collect()
}

/// A tile draws as much of its grass as the ground under it takes as drawn, at every distance: as tufts
/// take the blades' place across it, neither its near side nor its far side is drawn twice or left bare.
#[test]
fn a_tile_draws_what_the_ground_takes_as_drawn() {
    let settings = GrassSettings::default();
    let mut bed = Bed::new([0.2; 3], 0.0);
    let mut field = Grass::new(device(), &bed.desc(settings)).unwrap();
    let candidates = (f64::from(settings.density) * TILE_SIZE * TILE_SIZE).round() as u32;
    // On the plain that is grown all over.
    let at = IVec2::new(-128, 128);
    let center = (at.as_dvec2() + 0.5) * TILE_SIZE;
    for away in (39..=79).step_by(4) {
        let look = Look::from(center + DVec2::new(0.0, away.into()), Vec3::NEG_Z);
        let (field, _) = bed.frame(&mut field, look, None);
        let areas = run(&drawn::MODULE, candidates, |areas| drawn::Root {
            field,
            areas,
            tile_x: at.x,
            tile_z: at.y,
            count: candidates,
            _pad0: 0,
        });
        let sum = |k: usize| {
            areas
                .iter()
                .map(|a: &[f32; 3]| f64::from(a[k]))
                .sum::<f64>()
        };
        let [drawn, taken] = [sum(0), sum(1)].map(|a| a / sum(2));
        assert!(
            (drawn - taken).abs() < 0.08,
            "{away} m away {drawn} of a tile is drawn, and the ground takes {taken}"
        );
    }
    bed.remove(field);
    drop(bed);
    assert_clean();
}

/// A field keeps what the site has under the blades it draws while the eye moves, past a frame that
/// never ran too, and asks again for what comes into view, and about all of it where the field's origin
/// steps or the site changes.
#[test]
fn a_field_keeps_what_the_site_has_under_its_blades() {
    let settings = GrassSettings {
        full: 8.0,
        tuft_start: 12.0,
        tuft_full: 16.0,
        height_fade: 20.0,
        range: 24.0,
        exact_blades: 0,
        chords: 0,
        cast_fade: 0.0,
        cast_range: 0.0,
        ..GrassSettings::default()
    };
    let mut bed = Bed::new([0.2; 3], 0.0);
    let usage = TextureUsage::SAMPLED | TextureUsage::STORAGE;
    let image = device()
        .create_texture(
            &TextureDesc::d2(Format::Rgba16Float, EXTENT.x, EXTENT.y, usage),
            TextureMemory::Dedicated,
            "view image",
        )
        .unwrap();
    let mut field = Grass::new(device(), &bed.desc(settings)).unwrap();
    let history = bed.r.create_view_history().unwrap();
    bed.r.wait_paths().unwrap();
    let view = Shot {
        history,
        image: &image,
        sunlight: 0.0,
        reference: false,
    };
    // Among the hills: in place, a step on, over a tile's border, past where the origin steps, and there
    // once the ground has risen. The GPU runs neither the first frame nor one that crosses a border.
    let mut taken = Vec::new();
    for (x, raised, dropped) in [
        (12.5, 0.0, true),
        (12.5, 0.0, false),
        (12.5, 0.0, false),
        (12.9, 0.0, false),
        (17.0, 0.0, false),
        (25.0, 0.0, true),
        (25.0, 0.0, false),
        (109.0, 0.0, false),
        (109.0, 0.25, false),
    ] {
        bed.raised = raised;
        bed.dropping = dropped;
        let look = Look::from(DVec2::new(x, 20.0), Vec3::new(0.4, -0.15, -1.0).normalize());
        let (written, id) = bed.frame(&mut field, look, Some(&view));
        if dropped {
            continue;
        }
        let items = field.counts(id).items;
        let kept = run(&kept::MODULE, items, |items_of| kept::Root {
            field: written,
            items: items_of,
            count: items,
            _pad0: 0,
            _pad1: 0,
        });
        let held: u32 = kept.iter().map(|k| k.held).sum();
        let off: u32 = kept.iter().map(|k| k.off).sum();
        let astray = kept.iter().map(|k| k.astray).fold(0.0, f32::max);
        assert!(held > 0, "nothing is kept at {x}");
        assert_eq!(off, 0, "of {held} at {x}, by up to {astray} m");
        let mut pages: Vec<_> = kept.iter().map(|k| k.page).collect();
        pages.sort_unstable();
        pages.dedup();
        assert_eq!(pages.len(), kept.len(), "items share pages at {x}");
        taken.push(f64::from(kept[0].taken) / f64::from(items));
    }
    for (k, all) in [(0, 1.0), (1, 0.0), (5, 1.0), (6, 1.0)] {
        assert_eq!(taken[k], all, "{k} of {taken:?}");
    }
    assert!(
        taken[2] < 0.5 && taken[3] < 0.9 && taken[4] < 0.9,
        "{taken:?}"
    );
    bed.r.destroy_view_history(history);
    bed.remove(field);
    drop(bed);
    assert_clean();
}

/// Wind bends a blade and leaves it as long as it was, so none outgrows the box it is culled by, and
/// strays from the chord that rays trace no further than its triangles' `error` says.
#[test]
fn wind_leaves_a_blade_as_long_as_it_was() {
    let count = 1 << 14;
    let blades = run(&slid::MODULE, count, |blades| slid::Root {
        blades,
        count,
        slide: Sways::default().sway,
    });
    for [length, top, stray] in blades {
        assert!((length - 1.0).abs() < 0.04, "a blade is {length} as long");
        assert!(top <= 1.0, "a blade rises to {top} of its length");
        assert!(stray < 1.001, "a blade strays {stray} times its sag");
    }
}

/// What a frame lists fits what the field makes room for, over ground that is grown all over, wherever
/// the eye stands in a tile and whichever way it looks.
#[test]
fn a_frame_lists_no_more_than_it_has_room_for() {
    let mut bed = Bed::new([0.2; 3], 0.0);
    // Where the ground is level and grown all over, as far as the field reaches.
    let plain = DVec2::new(-1024.0, 1024.0);
    let dense = GrassSettings {
        density: 1500.0,
        cast_cone: 2.0,
        ..GrassSettings::default()
    };
    // Looking straight down, a cone just short of a quarter turn traces the most.
    let wide = GrassSettings {
        cast_cone: 1.5,
        ..GrassSettings::default()
    };
    for settings in [GrassSettings::default(), dense, wide] {
        let mut field = Grass::new(device(), &bed.desc(settings)).unwrap();
        let room = field.capacity();
        for at in [[4.0, 4.0], [0.1, 0.1], [7.9, 4.0], [2.0, 6.0]] {
            for forward in [
                Vec3::NEG_Z,
                Vec3::X,
                Vec3::new(0.6, -0.2, 0.7).normalize(),
                Vec3::NEG_Y,
            ] {
                let look = Look::from(plain + DVec2::from(at), forward);
                let (_, id) = bed.frame(&mut field, look, None);
                let listed = field.counts(id);
                assert!(
                    listed.items > 0 && listed.items <= room.items,
                    "{listed:?} of {room:?} at {at:?} along {forward}"
                );
                assert!(
                    listed.caster_items > room.caster_items / 8
                        && listed.caster_items <= room.caster_items,
                    "{listed:?} of {room:?} at {at:?} along {forward}"
                );
            }
        }
        // The counts of the frames above have landed by now.
        for _ in 0..4 {
            bed.frame(&mut field, Look::from(plain + 4.0, Vec3::X), None);
        }
        let batch = &bed.r.stats().producers;
        assert!(batch.vertices > 0 && batch.clusters > 0, "{batch:?}");
        assert_eq!(
            (batch.dropped_clusters, batch.dropped_vertices),
            (0, 0),
            "{batch:?}"
        );
        bed.remove(field);
    }
    drop(bed);
    assert_clean();
}

/// A clearing's profile caps the grass about it at its heights, turned and sized as it is laid, from
/// whichever tiles it stands in. Where it lies on the ground it clears it, past its outer ring the
/// grass rises out from under it, and one registered before others caps nothing.
#[test]
fn a_profile_caps_the_grass_about_a_clearing() {
    const RINGS: u32 = 3;
    const SECTORS: u32 = 4;
    const HEIGHTS: [[f32; SECTORS as usize]; RINGS as usize] = [
        [0.10, 0.10, 0.10, 0.10],
        [0.00, 0.00, 0.12, 0.20],
        [0.00, 0.00, 0.16, 0.08],
    ];
    let profile = ClearingProfile {
        radius: 2.0,
        rings: RINGS,
        sectors: SECTORS,
        heights: HEIGHTS.concat(),
    };
    // As it is laid: near the corner of four tiles.
    const CENTER: Vec2 = Vec2::new(8.5, -0.5);
    const TURN: f32 = 0.7;
    const WIDER: f32 = 1.5;
    const TALLER: f32 = 2.0;
    const ORIGIN: f32 = 5.0;
    const TALL: f32 = 1.0;
    // m: from one ring to the next, and how far the ground lies under the origin.
    const RING: f32 = 1.5;
    const LIFT: f32 = 0.05;

    let mut bed = Bed::new([0.2; 3], 0.0);
    let desc = GrassDesc {
        profile_capacity: 64,
        ..bed.desc(GrassSettings::default())
    };
    let mut field = Grass::new(device(), &desc).unwrap();
    let ids = field.set_profiles(std::slice::from_ref(&profile)).unwrap();
    let clearing = Clearing::new(CENTER.as_dvec2(), 0.0, 0.0).with_profile(
        ids[0],
        ORIGIN.into(),
        Vec2::from_angle(TURN),
        WIDER,
        TALLER,
    );
    let tiles: Vec<_> = clearing.tiles().collect();
    assert_eq!(tiles.len(), 4, "{tiles:?}");
    assert!(tiles.contains(&tile_of(CENTER.as_dvec2())));
    for tile in tiles {
        assert_eq!(field.set_clearings(tile, &[clearing]), 0);
    }
    let look = Look::from(DVec2::new(0.3, 4.1), Vec3::X);
    assert_eq!(field.origin(look.eye), DVec3::ZERO);
    let (written, _) = bed.frame(&mut field, look, None);
    assert!(field.clearings_settled());

    // The point `ring` rings from the center, toward sector `sector`.
    let point = |ring: f32, sector: f32, lift: f32| {
        let along = Vec2::from_angle(TURN + TAU * sector / SECTORS as f32);
        let p = CENTER + ring * RING * along;
        [p.x, ORIGIN - lift, p.y, TALL]
    };
    let cap = |ring: usize, sector: usize| HEIGHTS[ring][sector % SECTORS as usize] * TALLER + LIFT;
    let mean = |a: f32, b: f32| 0.5 * (a + b);
    let mut points = Vec::new();
    let mut caps = Vec::new();
    for ring in 1..RINGS as usize {
        for sector in 0..SECTORS as usize {
            let (r, s) = (ring as f32, sector as f32);
            let next = if ring + 1 < RINGS as usize {
                cap(ring + 1, sector)
            } else {
                TALL
            };
            points.extend([
                point(r, s, LIFT),
                point(r, s + 0.5, LIFT),
                point(r + 0.5, s, LIFT),
                point(RINGS as f32 + 0.01, s, LIFT),
            ]);
            caps.extend([
                cap(ring, sector),
                mean(cap(ring, sector), cap(ring, sector + 1)),
                mean(cap(ring, sector), next),
                TALL,
            ]);
        }
    }
    let left = left_at(written, &points);
    for ((p, left), cap) in points.iter().zip(&left).zip(caps) {
        assert!(
            left[0] == 1.0 && (left[1] - cap).abs() < 1e-3,
            "{left:?} at {p:?}, not {cap}"
        );
    }
    // On the ground between two of its sectors, and over it between the other two.
    let left = left_at(written, &[point(1.5, 0.5, 0.0), point(1.5, 2.5, 0.0)]);
    assert!(left[0][0] == 0.0 && left[1][0] == 1.0, "{left:?}");

    field.set_profiles(&[profile]).unwrap();
    let (written, _) = bed.frame(&mut field, look, None);
    let left = left_at(written, &points);
    assert!(left.iter().all(|&l| l == [1.0, TALL]), "{left:?}");

    bed.remove(field);
    drop(bed);
    assert_clean();
}

/// What the clearings of `field` leave at `points` (`clearings.slang`).
fn left_at(field: GpuPtr<Field>, points: &[[f32; 4]]) -> Vec<[f32; 2]> {
    let count = points.len() as u32;
    let at = upload(points, "points");
    run(&clearings::MODULE, count, |left| clearings::Root {
        field,
        points: at.gpu(),
        left,
        count,
        _pad0: 0,
    })
}

/// What `main` of `module` writes at `count` places over the site, with the root that `root` makes
/// for them.
fn run<T: bytemuck::Pod, R: bytemuck::Pod>(
    module: &'static ShaderModule,
    count: u32,
    root: impl FnOnce(GpuPtr<T>) -> R,
) -> Vec<T> {
    let out = device()
        .gpu_malloc::<T>(MemoryKind::Readback, count.into(), "written")
        .unwrap();
    let root = upload(&[root(out.gpu())], "root");
    let module = linked::KERNELS.module(module).unwrap();
    dispatch(module, "main", root.gpu(), count.div_ceil(64));
    out.as_slice().unwrap().to_vec()
}
