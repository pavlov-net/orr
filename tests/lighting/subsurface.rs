//! The subsurface walk against openpbr_ref's CPU walk: in analytic slabs through
//! `walk_probe.slang` (the walk alone, its subsurface table and its numerics), and through the
//! path loop on the bed's slabs and spheres (entry, exit and geometry), and on dielectric
//! spheres with dense scattering interiors.

use openpbr_ref::walk::{
    DielectricWalks, Light as CpuLight, Medium, Shape, Walks, base_ior, fresnel, top_exit,
};
use openpbr_ref::{Bsdf, Inputs, Reference};
use orr_gpu::{Hazards, KernelSet, Stages};
use orr_lighting::{
    LightingDebugView, ReferenceSettings, SubsurfaceTable, ViewLighting, subsurface_albedo,
};
use orr_math::{DVec3, Mat3, Vec3};
use orr_scene::{DirectionalLight, DiscProfile, Light};
use tests::lighting::bed::{
    Accumulated, BUMPY_HAZY_SPHERE, BUMPY_JADE_SPHERE, BUMPY_SILT_SPHERE, Bed, COATED_JADE_SPHERE,
    DenseInterior, EXTENT, FURNACE_RADIANCE, GLASS_PANE, HAZY_RADIUS, HAZY_SPHERE, Item, JADE,
    JADE_SLAB, JADE_SLAB_THICKNESS, JADE_SPHERE, MILK, MILK_SPHERE, PANE_IOR, Paths, RIPPLED_POOL,
    ROUGH_GLASS_SPHERE, ROUGH_JADE_ROUGHNESS, ROUGH_JADE_SPHERE, SILT, SILT_SPHERE, Spec,
    TEXTURED_JADE_ROUGHNESS, TEXTURED_JADE_SPHERE, TURBID_WATER, VERY_ROUGH_JADE_ROUGHNESS,
    VERY_ROUGH_JADE_SPHERE, WALK_BLOCKS, WALK_FURNACE, WALK_SLABS, WALK_SPHERE, WATER_BOX,
    WHITE_FLOOR, WHITE_WALK_FURNACE, assert_within_noise, look, walk_block_material,
};
use tests::lighting::shaders::walk_probe;
use tests::lighting::{assert_clean, device, pipeline, readback, render, run, upload};

/// Lanes per case of `walk_probe.slang`.
const LANES: u64 = 256;

/// One probe case: subsurface color, anisotropy, mean free path per channel (m), slab
/// thickness (m) and step cap.
#[derive(Clone, Copy, Debug)]
struct Case {
    color: f32,
    anisotropy: f32,
    radius: [f32; 3],
    thickness: f32,
    max_steps: u32,
}

impl Case {
    fn inputs(&self) -> Inputs {
        Inputs {
            subsurface_weight: 1.0,
            subsurface_color: [self.color; 3],
            subsurface_radius: 1.0,
            subsurface_radius_scale: self.radius,
            subsurface_scatter_anisotropy: self.anisotropy,
            ..Inputs::default()
        }
    }
}

/// Per case, the mean throughput leaving through the slab's top and the walks whose
/// throughput was not finite, over `walks` walks per lane.
fn probe(cases: &[Case], walks: u32) -> Vec<(DVec3, u32)> {
    let table = SubsurfaceTable::new(device()).unwrap();
    let module = pipeline(&walk_probe::MODULE, "main");
    let gpu_cases: Vec<walk_probe::WalkCase> = cases
        .iter()
        .map(|c| walk_probe::WalkCase {
            color: [c.color; 3],
            anisotropy: c.anisotropy,
            radius: c.radius,
            thickness: c.thickness,
            max_steps: c.max_steps,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        })
        .collect();
    let input = upload(&gpu_cases, "walk cases");
    let sums = readback::<[f32; 4]>(cases.len() as u64 * LANES, "walk sums");
    let root = upload(
        &[walk_probe::Root {
            cases: input.gpu(),
            sums: sums.gpu(),
            table: table.gpu(),
            walks,
            seed: 7,
        }],
        "walk probe root",
    );
    let mut list = render().command_list().unwrap();
    list.dispatch(
        &module,
        root.gpu(),
        [(LANES / 64) as u32, cases.len() as u32, 1],
    );
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);
    let s = sums.as_slice().unwrap();
    let total = f64::from(walks) * LANES as f64;
    Vec::from_fn(cases.len(), |i| {
        let lanes = &s[i * LANES as usize..(i + 1) * LANES as usize];
        let mean = lanes
            .iter()
            .map(|l| Vec3::from_slice(l).as_dvec3())
            .sum::<DVec3>()
            / total;
        (mean, lanes.iter().map(|l| l[3] as u32).sum())
    })
}

fn cpu_top(case: &Case, walks: usize) -> DVec3 {
    top_exit(
        f64::from(case.thickness),
        &Medium::of(&case.inputs()),
        DVec3::NEG_Z,
        walks,
        u32::MAX,
        11,
    )
}

fn relative(a: DVec3, b: DVec3) -> f64 {
    (a / b - 1.0).abs().max_element()
}

#[test]
fn walks_match_the_cpu_walk_from_a_quarter_to_16_mean_free_paths() {
    let cases: Vec<Case> = [0.0025f32, 0.01, 0.04, 0.16]
        .iter()
        .map(|&thickness| Case {
            color: 0.8,
            anisotropy: 0.0,
            radius: [0.01, 0.005, 0.0025],
            thickness,
            max_steps: 1024,
        })
        .collect();
    for (case, (gpu, bad)) in cases.iter().zip(probe(&cases, 256)) {
        let cpu = cpu_top(case, 400_000);
        let e = relative(gpu, cpu);
        assert!(
            bad == 0 && e < 0.02,
            "{case:?}: GPU {gpu:?}, CPU {cpu:?} ({e:.4}), {bad} not finite"
        );
    }
    assert_clean();
}

#[test]
fn the_subsurface_table_keeps_what_capped_walks_would_carry_out() {
    let mut cases = Vec::new();
    for color in [0.8f32, 0.9] {
        for anisotropy in [0.0f32, 0.8] {
            for max_steps in [16, 32, 64] {
                cases.push(Case {
                    color,
                    anisotropy,
                    radius: [0.01; 3],
                    thickness: 1.0,
                    max_steps,
                });
            }
        }
    }
    for (case, (gpu, _)) in cases.iter().zip(probe(&cases, 256)) {
        let cpu = cpu_top(case, 400_000);
        let e = relative(gpu, cpu);
        assert!(
            e < 0.02,
            "{case:?}: GPU {gpu:?}, uncapped CPU {cpu:?} ({e:.4})"
        );
    }
    assert_clean();
}

#[test]
fn walks_stay_finite_and_within_energy() {
    let mut cases = Vec::new();
    for radius in [1e-6f32, 1e-3, 1.0, 10.0] {
        for anisotropy in [-0.999f32, 0.0, 0.999] {
            for color in [0.0f32, 1.0] {
                cases.push(Case {
                    color,
                    anisotropy,
                    radius: [radius, radius * 0.5, radius * 0.25],
                    thickness: 0.1,
                    max_steps: 16,
                });
            }
        }
    }
    for (case, (top, bad)) in cases.iter().zip(probe(&cases, 64)) {
        assert_eq!(bad, 0, "{case:?}: walks not finite");
        assert!(
            top.max_element() <= 1.02,
            "{case:?}: {top:?} leaves the top"
        );
    }
    assert_clean();
}

/// The CPU walk's inputs for the bed's walk models.
fn walk_inputs(specular_weight: f32, radius_scale: [f32; 3]) -> Inputs {
    Inputs {
        subsurface_weight: 1.0,
        subsurface_color: [0.8; 3],
        subsurface_radius: 0.01,
        subsurface_radius_scale: radius_scale,
        specular_roughness: 0.4,
        specular_ior: 1.4,
        specular_weight,
        ..Inputs::default()
    }
}

/// openpbr_ref's walks of `inputs` in `shape` through the medium orr's paths walk: the albedo
/// `subsurface_albedo` gives behind the material's own surface.
fn cpu_walks(inputs: &Inputs, shape: Shape) -> Walks<'_> {
    let mut walks = Walks::new(inputs, shape);
    let albedo = subsurface_albedo(
        inputs.subsurface_color,
        walks.medium.anisotropy as f32,
        inputs.specular_roughness,
        base_ior(inputs) as f32,
    );
    walks.medium.albedo = DVec3::from_array(albedo.map(f64::from));
    walks
}

const SUN_DIRECTION: Vec3 = Vec3::new(0.5, 0.8, -0.3);
const SUN_LUX: f32 = 1000.0;

fn sun() -> DirectionalLight {
    DirectionalLight {
        direction_to_light: SUN_DIRECTION.normalize(),
        illuminance: Vec3::splat(SUN_LUX),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    }
}

/// The reference with at most one bounce after the first vertex, showing `debug_view`.
fn settings(debug_view: LightingDebugView) -> ViewLighting {
    ViewLighting {
        reference: Some(ReferenceSettings::default()),
        ..real_time(debug_view)
    }
}

/// As [`settings`], with the real-time path, whose walks stop at `sss_max_steps` and take
/// their way out's light by next-event estimation.
fn real_time(debug_view: LightingDebugView) -> ViewLighting {
    ViewLighting {
        debug_view,
        sss_max_steps: 1024,
        max_bounces: 1,
        reference: None,
        ..ViewLighting::default()
    }
}

/// The renders' pre-exposure, which keeps every frame's pixels under the HDR ceiling: a sun's
/// light through a rough surface from inside comes as rare, bright samples.
const PRE_EXPOSURE: f32 = 1.0 / 64.0;

/// `spec` through `paths`, accumulated over `frames`, in radiance before pre-exposure. The
/// reference ends a path whose walk reaches its step cap, so none may.
fn render_spec(paths: &Paths, spec: Spec, frames: u32) -> Accumulated {
    render_spec_at(paths, spec, frames, 5)
}

/// [`render_spec`] from seed `seed`.
fn render_spec_at(paths: &Paths, spec: Spec, frames: u32, seed: u32) -> Accumulated {
    accumulate(&mut Bed::with(spec), paths, frames, seed)
}

/// [`render_spec`] with the eye inside the interior of model `medium`'s material.
fn render_inside(paths: &mut Paths, spec: Spec, medium: &str, frames: u32) -> Accumulated {
    let mut bed = Bed::with(spec);
    paths.settings.camera_medium = Some(bed.material(medium));
    let image = accumulate(&mut bed, paths, frames, 5);
    paths.settings.camera_medium = None;
    image
}

/// `frames` of `paths` on `bed` from seed `seed`, in radiance before pre-exposure.
fn accumulate(bed: &mut Bed, paths: &Paths, frames: u32, seed: u32) -> Accumulated {
    bed.set_pre_exposure(PRE_EXPOSURE);
    let mut image = bed.accumulate(frames, seed, &mut |list, f| paths.record(list, f));
    for texel in &mut image.mean {
        for c in &mut texel[..3] {
            *c /= PRE_EXPOSURE;
        }
    }
    if paths.settings.reference.is_some() {
        let stats = bed.lighting.stats(bed.last_frame()).unwrap();
        assert_eq!(stats.capped_walks, 0, "reference walks reached their cap");
    }
    image
}

#[test]
fn the_opaque_path_walks_as_the_cpu_walk_does() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        settings(LightingDebugView::Subsurface),
    );
    lit_slabs_match_the_cpu_walk(&paths);
    a_lit_sphere_matches_the_cpu_walk(&paths, Vec3::ZERO);
    // 256 m out, the rounding margin a walk's first query starts past is about 4 mm, past the
    // sphere's shortest mean free path.
    a_lit_sphere_matches_the_cpu_walk(&paths, Vec3::new(256.0, 0.0, 0.0));
    a_block_seen_head_on_returns_its_subsurface_color(&paths);
    paths.settings = real_time(LightingDebugView::None);
    paths.settings.sss_max_steps = 16;
    a_furnace_sphere_returns(&paths, WALK_FURNACE, cpu_furnace_sphere());
    // OpenPBR's white furnace: the specular layer and the walk under it lose nothing.
    a_furnace_sphere_returns(&paths, WHITE_WALK_FURNACE, DVec3::ONE);
    assert_clean();
}

/// The unit direction of pixel `(x, y)`'s center ray from a camera at `eye` looking at
/// `target` with vertical field of view `fov_y`.
fn pixel_ray(eye: Vec3, target: Vec3, fov_y: f32, x: f64, y: f64) -> Vec3 {
    let r = look(eye, target);
    let t = (fov_y * 0.5).tan();
    let aspect = EXTENT[0] as f32 / EXTENT[1] as f32;
    let u = (x as f32 / EXTENT[0] as f32) * 2.0 - 1.0;
    let v = 1.0 - (y as f32 / EXTENT[1] as f32) * 2.0;
    (r * Vec3::new(u * t * aspect, v * t, -1.0)).normalize()
}

/// World to the CPU walk's frame, whose +z is world +y.
fn local(v: Vec3) -> DVec3 {
    DVec3::new(f64::from(v.x), f64::from(-v.z), f64::from(v.y))
}

fn cpu_sun() -> CpuLight {
    CpuLight::Sun {
        direction: local(SUN_DIRECTION).normalize(),
        illuminance: DVec3::splat(f64::from(SUN_LUX)),
    }
}

fn mean_rgb(a: &Accumulated, pixels: impl Iterator<Item = usize>) -> DVec3 {
    let mut sum = DVec3::ZERO;
    let mut n = 0.0;
    for i in pixels {
        sum += Vec3::from_slice(&a.mean[i]).as_dvec3();
        n += 1.0;
    }
    sum / n
}

fn lit_slabs_match_the_cpu_walk(paths: &Paths) {
    let (eye, target, fov_y) = (Vec3::new(0.0, 1.0, 0.25), Vec3::ZERO, 0.6);
    let inputs = walk_inputs(1.0, [1.0, 0.5, 0.25]);
    // The window of pixels around the image's center that the comparison averages.
    let half = 16u32;
    let (cx, cy) = (EXTENT[0] / 2, EXTENT[1] / 2);
    for (model, thickness) in WALK_SLABS {
        let spec = Spec {
            copies: vec![Item {
                model,
                linear: Mat3::IDENTITY,
                at: Vec3::ZERO,
            }],
            lights: vec![Light::Directional(sun())],
            environment: None,
            eye,
            target,
            fov_y,
            focus: None,
        };
        let gpu = render_spec(paths, spec, 256);
        let window = (cy - half..cy + half)
            .flat_map(|y| (cx - half..cx + half).map(move |x| (y * EXTENT[0] + x) as usize));
        let gpu = mean_rgb(&gpu, window);
        let walks = cpu_walks(
            &inputs,
            Shape::Slab {
                thickness: f64::from(thickness),
            },
        );
        let cpu = walks.mean(1_000_000, cpu_sun(), 13, |rng| {
            let x = f64::from(cx - half) + (rng.f64() * f64::from(2 * half)).floor() + 0.5;
            let y = f64::from(cy - half) + (rng.f64() * f64::from(2 * half)).floor() + 0.5;
            let d = pixel_ray(eye, target, fov_y, x, y);
            (DVec3::ZERO, DVec3::Z, local(-d))
        });
        let e = relative(gpu, cpu);
        assert!(e < 0.02, "{model}: GPU {gpu:?}, CPU {cpu:?} ({e:.4})");
    }
}

/// Each pixel and its center ray from `eye` toward `target`.
fn center_rays(eye: Vec3, target: Vec3, fov_y: f32) -> impl Iterator<Item = (usize, DVec3)> {
    (0..EXTENT[0] * EXTENT[1]).map(move |i| {
        let (x, y) = (i % EXTENT[0], i / EXTENT[0]);
        let ray = pixel_ray(eye, target, fov_y, f64::from(x) + 0.5, f64::from(y) + 0.5);
        (i as usize, local(ray))
    })
}

/// The pixels whose center ray from `eye` toward `target` meets the sphere of `radius` at the
/// origin, with the boundary point, its normal and the view there.
fn sphere_pixels(
    eye: Vec3,
    target: Vec3,
    fov_y: f32,
    radius: f32,
) -> Vec<(usize, DVec3, DVec3, DVec3)> {
    let e = local(eye);
    let r2 = f64::from(radius * radius);
    center_rays(eye, target, fov_y)
        .filter_map(|(pixel, d)| {
            let b = e.dot(d);
            let disc = b * b - (e.length_squared() - r2);
            // Pixels within a hair of the silhouette are left out: the mesh and the sphere
            // disagree there.
            (disc > 1e-3 * r2).then(|| {
                let p = e + d * (-b - disc.sqrt());
                (pixel, p, p.normalize(), -d)
            })
        })
        .collect()
}

/// The pixels whose center ray from `eye` toward `target` meets the front of the plane of unit
/// `normal`, `offset` along it from the origin, at a point `keep` takes, with the point and the
/// view there.
fn plane_pixels(
    eye: Vec3,
    target: Vec3,
    fov_y: f32,
    normal: DVec3,
    offset: f64,
    keep: impl Fn(DVec3) -> bool,
) -> Vec<(usize, DVec3, DVec3)> {
    let e = local(eye);
    center_rays(eye, target, fov_y)
        .filter_map(|(pixel, d)| {
            let p = e + d * ((offset - e.dot(normal)) / d.dot(normal));
            (d.dot(normal) < 0.0 && keep(p)).then_some((pixel, p, -d))
        })
        .collect()
}

/// A sphere of [`WALK_SPHERE`] centered at `at`, lit by the sun, against the CPU walk.
fn a_lit_sphere_matches_the_cpu_walk(paths: &Paths, at: Vec3) {
    let radius = 0.04f32;
    let (eye, target, fov_y) = (Vec3::new(0.0, 0.05, 0.25), Vec3::ZERO, 0.4);
    let spec = Spec {
        copies: vec![Item {
            model: WALK_SPHERE,
            linear: Mat3::from_diagonal(Vec3::splat(radius)),
            at,
        }],
        lights: vec![Light::Directional(sun())],
        environment: None,
        eye: at + eye,
        target: at + target,
        fov_y,
        focus: None,
    };
    let gpu = render_spec(paths, spec, 128);
    let pixels = sphere_pixels(eye, target, fov_y, radius);
    let gpu = mean_rgb(&gpu, pixels.iter().map(|p| p.0));
    let inputs = walk_inputs(1.0, [1.0, 0.5, 0.25]);
    let walks = cpu_walks(
        &inputs,
        Shape::Sphere {
            radius: f64::from(radius),
        },
    );
    let cpu = walks.mean(2_000_000, cpu_sun(), 17, |rng| {
        let (_, p, n, v) = pixels[(rng.f64() * pixels.len() as f64) as usize];
        (p, n, v)
    });
    let e = relative(gpu, cpu);
    assert!(
        e < 0.02,
        "sphere at {at}: GPU {gpu:?}, CPU {cpu:?} ({e:.4})"
    );
}

/// The path shaders' `INTERIOR_EXACT_ROUGHNESS`: from it real-time walks take a sun through their
/// rough surface wherever they meet it.
const EXACT_ROUGHNESS: f32 = 0.6;

/// The CPU walks of `interior` in `shape` as `paths` walk it with surface roughness `roughness`:
/// the reference takes a sun through a rough surface wherever a walk meets it, and so do real-time
/// walks from [`EXACT_ROUGHNESS`]; below it their way out weighs it by the walk's last scatter
/// through the surface's plane.
fn cpu_dielectric(
    paths: &Paths,
    interior: &DenseInterior,
    shape: Shape,
    roughness: f32,
) -> DielectricWalks {
    let real_time = paths.settings.reference.is_none();
    let (extinction, albedo) = interior.rec2020();
    DielectricWalks {
        shape,
        medium: Medium {
            extinction,
            albedo,
            anisotropy: f64::from(interior.anisotropy),
            surface_ior: f64::from(interior.ior),
        },
        roughness: f64::from(roughness),
        exact_sun: !real_time || roughness >= EXACT_ROUGHNESS,
        conditioned: real_time && roughness < EXACT_ROUGHNESS,
        ways_out: std::sync::OnceLock::new(),
    }
}

/// The light an interior's sphere sits in.
#[derive(Clone, Copy, Debug)]
enum Lighting {
    Uniform,
    Sun,
}

/// Where an interior's sphere is seen from, scaled by its radius, and the view's field of view.
const SPHERE_EYE: Vec3 = Vec3::new(0.0, 1.2, 4.0);
const SPHERE_FOV_Y: f32 = 0.6;

/// Interior sphere `model` scaled to `radius` under `what`.
fn lit_sphere_spec(model: &'static str, radius: f32, what: Lighting) -> Spec {
    let (lights, environment) = match what {
        Lighting::Uniform => (Vec::new(), Some(FURNACE_RADIANCE)),
        Lighting::Sun => (vec![Light::Directional(sun())], None),
    };
    Spec {
        copies: vec![Item {
            model,
            linear: Mat3::from_diagonal(Vec3::splat(radius)),
            at: Vec3::ZERO,
        }],
        lights,
        environment,
        eye: SPHERE_EYE * radius,
        target: Vec3::ZERO,
        fov_y: SPHERE_FOV_Y,
        focus: None,
    }
}

/// The mean light leaving interior sphere `model` scaled to `radius` under `what`, over the pixels
/// that see it, through `paths`.
fn lit_sphere(paths: &Paths, model: &'static str, radius: f32, what: Lighting) -> DVec3 {
    let pixels = sphere_pixels(SPHERE_EYE * radius, Vec3::ZERO, SPHERE_FOV_Y, radius);
    // A sun reaches few walks: the mean of 128 frames varies by 0.8% from seed to seed.
    let frames = match what {
        Lighting::Uniform => 128,
        Lighting::Sun => 1024,
    };
    let spec = lit_sphere_spec(model, radius, what);
    let image = render_spec(paths, spec, frames);
    mean_rgb(&image, pixels.iter().map(|p| p.0))
}

/// The light leaving through the walks of `interior`'s sphere `model` of surface roughness
/// `roughness` scaled to `radius`, under each of `lighting`, within `tolerance` of the CPU walk.
/// The CPU walk takes uniform light exactly, and a sun as `paths` do: through the way out as the
/// real-time walk does, or through the rough surface wherever a walk meets it in the reference.
fn interior_matches_the_cpu_walk(
    paths: &Paths,
    model: &'static str,
    interior: &DenseInterior,
    roughness: f32,
    radius: f32,
    lighting: &[Lighting],
    tolerance: f64,
) {
    let pixels = sphere_pixels(SPHERE_EYE * radius, Vec3::ZERO, SPHERE_FOV_Y, radius);
    let shape = Shape::Sphere {
        radius: f64::from(radius),
    };
    let cpu = cpu_dielectric(paths, interior, shape, roughness);
    for &what in lighting {
        let light = match what {
            Lighting::Uniform => CpuLight::Uniform {
                radiance: DVec3::from(FURNACE_RADIANCE.map(f64::from)),
            },
            Lighting::Sun => cpu_sun(),
        };
        let gpu = lit_sphere(paths, model, radius, what);
        let want = cpu.mean(2_000_000, light, 19, |rng| {
            let (_, p, n, v) = pixels[(rng.f64() * pixels.len() as f64) as usize];
            (p, n, v)
        });
        let e = relative(gpu, want);
        assert!(
            e < tolerance,
            "{model} under {what:?}: GPU {gpu:?}, CPU {want:?} ({e:.4})"
        );
    }
}

/// A sun straight below [`JADE_SLAB`], seen through its top face at 45 degrees, through the
/// real-time walk within `tolerance` of the CPU walk. Walks that leave its thin slab through the
/// bottom face mostly last scattered near it, so an exit lobe that takes the light inside as
/// uniform gets them two to three times too bright.
fn a_thin_slab_lit_from_behind_matches_the_cpu_walk(paths: &Paths, tolerance: f64) {
    let (eye, target, fov_y) = (Vec3::new(0.0, 1.0, 1.0), Vec3::ZERO, 0.6);
    let pixels = plane_pixels(eye, target, fov_y, DVec3::Z, 0.0, |p| {
        p.x.abs() < 1.0 && p.y.abs() < 1.0
    });
    let direction = Vec3::NEG_Y;
    let spec = Spec {
        copies: vec![Item {
            model: JADE_SLAB,
            linear: Mat3::IDENTITY,
            at: Vec3::ZERO,
        }],
        lights: vec![Light::Directional(DirectionalLight {
            direction_to_light: direction,
            ..sun()
        })],
        environment: None,
        eye,
        target,
        fov_y,
        focus: None,
    };
    let image = render_spec(paths, spec, 128);
    let gpu = mean_rgb(&image, pixels.iter().map(|p| p.0));
    let shape = Shape::Slab {
        thickness: f64::from(JADE_SLAB_THICKNESS),
    };
    let light = CpuLight::Sun {
        direction: local(direction),
        illuminance: DVec3::splat(f64::from(SUN_LUX)),
    };
    let want = cpu_dielectric(paths, &JADE, shape, 0.0).mean(2_000_000, light, 23, |rng| {
        let (_, p, v) = pixels[(rng.f64() * pixels.len() as f64) as usize];
        (p, DVec3::Z, v)
    });
    let e = relative(gpu, want);
    assert!(
        e < tolerance,
        "the thin slab lit from behind: GPU {gpu:?}, CPU {want:?} ({e:.4})"
    );
}

/// A wide sun behind and above a cube of [`JADE`] a few mean free paths across, seen from above
/// through the lower half of its front, through the real-time walk within `tolerance` of the exact
/// CPU walk. The plane of each face goes on past the cube, where no light comes in, and near the
/// lower edge the view crosses less than a mean free path of the cube.
fn a_backlit_cube_matches_the_cpu_walk(paths: &Paths, tolerance: f64) {
    const SIDE: f32 = 0.5;
    const SUN_RADIUS: f32 = 0.35;
    let half = 0.5 * SIDE;
    let (eye, target, fov_y) = (Vec3::new(0.0, 1.2, 1.2), Vec3::ZERO, 0.4);
    let front = local(Vec3::Z);
    // Pixels at the cube's edges see past it.
    let edge = f64::from(half) - 0.01;
    let pixels = plane_pixels(eye, target, fov_y, front, f64::from(half), |p| {
        p.x.abs() < edge && p.z > -edge && p.z < 0.0
    });
    let spec = Spec {
        copies: vec![Item {
            model: JADE_SLAB,
            linear: Mat3::from_diagonal(Vec3::new(
                SIDE / 20.0,
                SIDE / JADE_SLAB_THICKNESS,
                SIDE / 20.0,
            )),
            at: Vec3::new(0.0, half, 0.0),
        }],
        lights: vec![Light::Directional(DirectionalLight {
            angular_radius: SUN_RADIUS,
            ..sun()
        })],
        environment: None,
        eye,
        target,
        fov_y,
        focus: None,
    };
    let image = render_spec(paths, spec, 128);
    let gpu = mean_rgb(&image, pixels.iter().map(|p| p.0));
    let light = CpuLight::Disc {
        direction: local(SUN_DIRECTION).normalize(),
        illuminance: DVec3::splat(f64::from(SUN_LUX)),
        radius: f64::from(SUN_RADIUS),
    };
    let shape = Shape::Cube {
        side: f64::from(SIDE),
    };
    let walks = DielectricWalks {
        exact_sun: true,
        conditioned: false,
        ..cpu_dielectric(paths, &JADE, shape, 0.0)
    };
    let want = walks.mean(2_000_000, light, 29, |rng| {
        let (_, p, v) = pixels[(rng.f64() * pixels.len() as f64) as usize];
        (p, front, v)
    });
    let e = relative(gpu, want);
    assert!(
        e < tolerance,
        "the backlit cube: GPU {gpu:?}, CPU {want:?} ({e:.4})"
    );
}

/// Uniform light through the reference, and a sun through the real-time walk. The reference ends
/// a walk where it meets the surface, so each stretch of a walk between two meetings is a bounce.
/// A milk sphere ten times as large under the sun is seen from 42 m, where a ray's origin lies
/// farther off the surface than the milk's mean free path: the walk still reflects and scatters
/// from the surface itself.
#[test]
fn dense_interiors_walk_as_the_cpu_walk_does() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        settings(LightingDebugView::Subsurface),
    );
    paths.settings.reference = None;
    paths.settings.max_bounces = 2;
    interior_matches_the_cpu_walk(
        &paths,
        MILK_SPHERE,
        &MILK,
        0.0,
        10.0,
        &[Lighting::Sun],
        0.02,
    );
    for (model, interior) in [(MILK_SPHERE, &MILK), (JADE_SPHERE, &JADE)] {
        paths.settings.reference = Some(ReferenceSettings::default());
        paths.settings.max_bounces = REFERENCE_BOUNCES;
        let uniform = [Lighting::Uniform];
        interior_matches_the_cpu_walk(&paths, model, interior, 0.0, 1.0, &uniform, 0.02);
        paths.settings.reference = None;
        paths.settings.max_bounces = 2;
        let sun = [Lighting::Sun];
        interior_matches_the_cpu_walk(&paths, model, interior, 0.0, 1.0, &sun, 0.02);
    }
    a_thin_slab_lit_from_behind_matches_the_cpu_walk(&paths, 0.03);
    a_backlit_cube_matches_the_cpu_walk(&paths, 0.02);
    assert_clean();
}

/// A real-time walk's way out weighs the sun by the scatter its last step started from, whose sharp
/// forward peak that step rarely ran along. It takes the sun's light as the CPU walk does, and after a
/// few frames no pixel is far brighter than the rest.
#[test]
fn a_sun_through_forward_scattering_walks_leaves_no_bright_specks() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        real_time(LightingDebugView::Subsurface),
    );
    paths.settings.max_bounces = 2;
    let spec = lit_sphere_spec(SILT_SPHERE, 1.0, Lighting::Sun);
    let image = render_spec(&paths, spec, 16);
    let pixels = sphere_pixels(SPHERE_EYE, Vec3::ZERO, SPHERE_FOV_Y, 1.0);
    let ratio = brightest(&image, &pixels.iter().map(|p| p.0).collect::<Vec<_>>());
    assert!(
        ratio < 60.0,
        "a pixel is {ratio:.0} times as bright as their mean"
    );
    let sun = [Lighting::Sun];
    interior_matches_the_cpu_walk(&paths, SILT_SPHERE, &SILT, 0.0, 1.0, &sun, 0.02);
    // Bumps turn the surface toward total reflection, where a draw leaves it with a chance near 0.
    let spec = lit_sphere_spec(BUMPY_SILT_SPHERE, 1.0, Lighting::Sun);
    let at: Vec<usize> = pixels.iter().map(|p| p.0).collect();
    let mut ratios: Vec<f64> = (0..15)
        .map(|seed| brightest(&render_spec_at(&paths, spec.clone(), 16, 5 + seed), &at))
        .collect();
    ratios.sort_by(f64::total_cmp);
    assert!(
        ratios[7] < 90.0,
        "under bumps a pixel is {:.0} times as bright as their mean",
        ratios[7]
    );
    assert_clean();
}

/// The brightest of `pixels` over their mean.
fn brightest(image: &Accumulated, pixels: &[usize]) -> f64 {
    let sum = |i: usize| mean_rgb(image, std::iter::once(i)).element_sum();
    let max = pixels.iter().map(|&i| sum(i)).fold(0.0, f64::max);
    max / mean_rgb(image, pixels.iter().copied()).element_sum()
}

/// A reference's scatter inside an interior takes the sun along the ways its surface refracts it that
/// its walks find, and a ray that meets the sun's disc brings the light of the others alone. Beside
/// rays alone the two add up to the same light, on a sphere whose normal map bends the sun along many
/// ways too: a walk finds them only where the map's normals change smoothly across each texel.
#[test]
fn a_scatter_in_an_interior_shares_the_sun_with_its_rays() {
    let mut paths = Paths::new(&KernelSet::default(), settings(LightingDebugView::None));
    paths.settings.max_bounces = 8;
    paths.settings.reference = Some(ReferenceSettings {
        photons: 0,
        ..ReferenceSettings::default()
    });
    let mut render = |model, angular_radius, view, frames| {
        paths.settings.debug_view = view;
        let mut spec = lit_sphere_spec(model, HAZY_RADIUS, Lighting::Sun);
        spec.lights = vec![Light::Directional(DirectionalLight {
            angular_radius,
            ..sun()
        })];
        render_spec(&paths, spec, frames)
    };
    let eye = SPHERE_EYE * HAZY_RADIUS;
    let pixels: Vec<usize> = sphere_pixels(eye, Vec3::ZERO, SPHERE_FOV_Y, HAZY_RADIUS)
        .iter()
        .map(|p| p.0)
        .collect();
    for (model, tolerance) in [(HAZY_SPHERE, 0.02), (BUMPY_HAZY_SPHERE, 0.05)] {
        // Rays alone meet the disc rarely, so they take more frames to settle.
        let [rays, both] = [
            (LightingDebugView::BsdfOnly, 1024),
            (LightingDebugView::None, 512),
        ]
        .map(|(view, frames)| mean_rgb(&render(model, 0.3, view, frames), pixels.iter().copied()));
        let error = relative(both, rays);
        assert!(
            error < tolerance,
            "{model}: {both} beside {rays} by rays alone"
        );
    }
    assert_clean();
}

/// The middle of a white floor 2 m down in a rippled pool under a sun of `angular_radius`, from
/// straight above, clear of the ripples' reflections of the sun.
fn pool_spec(angular_radius: f32) -> Spec {
    let item = |model, at| Item {
        model,
        linear: Mat3::IDENTITY,
        at,
    };
    Spec {
        copies: vec![
            item(RIPPLED_POOL, Vec3::ZERO),
            item(WHITE_FLOOR, Vec3::new(0.0, -2.0, 0.0)),
        ],
        lights: vec![Light::Directional(DirectionalLight {
            angular_radius,
            ..sun()
        })],
        environment: None,
        eye: Vec3::new(0.0, 6.0, 0.01),
        target: Vec3::new(0.0, -2.0, 0.0),
        fov_y: 0.3,
        focus: None,
    }
}

/// Ripples bend the sun onto a point of the floor under them along several ways. The reference's
/// estimates there and at scatters in the water take them all, so with rays they bring what rays
/// alone bring of a wide sun, and by themselves as much of a narrow one, with no bright specks.
/// Real time takes the same light from water too thin to walk, and limits what a chain along a
/// caustic brings one frame. Rays alone bring the little light that reflects inside the water on its
/// way, of a narrow sun as rare samples far brighter than the floor, so its views leave rays out.
#[test]
fn a_floor_under_ripples_takes_the_sun_by_all_its_ways() {
    let mut paths = Paths::new(&KernelSet::default(), settings(LightingDebugView::None));
    paths.settings.max_bounces = 3;
    let reference = Some(ReferenceSettings {
        photons: 0,
        ..ReferenceSettings::default()
    });
    let mut render = |angular_radius, view, reference: Option<ReferenceSettings>, frames| {
        paths.settings.debug_view = view;
        paths.settings.reference = reference;
        render_spec(&paths, pool_spec(angular_radius), frames)
    };
    let all: Vec<usize> = (0..(EXTENT[0] * EXTENT[1]) as usize).collect();
    let mean = |image: &Accumulated| mean_rgb(image, all.iter().copied());
    let rays = render(0.15, LightingDebugView::BsdfOnly, reference, 128);
    let both = render(0.15, LightingDebugView::None, reference, 64);
    let narrow = render(4.65e-3, LightingDebugView::NeeOnly, reference, 64);
    let real = render(4.65e-3, LightingDebugView::NeeOnly, None, 64);
    let [rays, both, still, live] = [&rays, &both, &narrow, &real].map(mean);
    let error = relative(both, rays);
    assert!(error < 0.02, "{both} beside {rays} by rays alone");
    for (what, light) in [("reference", still), ("real time", live)] {
        let error = relative(light, both);
        assert!(
            error < 0.02,
            "{what}: {light} under a narrow sun beside {both}"
        );
    }
    let bright = brightest(&narrow, &all);
    assert!(
        bright < 30.0,
        "the brightest pixel is {bright} times the mean"
    );
    paths.settings.debug_view = LightingDebugView::NeeOnly;
    paths.settings.reference = None;
    let mut bed = Bed::with(pool_spec(4.65e-3));
    let settled = live.element_sum();
    let mut speck = 0.0f64;
    for seed in 0..64 {
        let frame = accumulate(&mut bed, &paths, 1, 100 + seed);
        // One pixel of each 2x2 block takes the chains' light for all four.
        for y in (0..EXTENT[1]).step_by(2) {
            for x in (0..EXTENT[0]).step_by(2) {
                let block = [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)];
                let pixels = block.map(|(x, y)| (y * EXTENT[0] + x) as usize);
                let bright = mean_rgb(&frame, pixels.into_iter()).element_sum() / settled;
                speck = speck.max(bright);
            }
        }
    }
    assert!(
        speck < 80.0,
        "a frame's brightest block is {speck:.0} times the settled mean"
    );
    assert_clean();
}

/// A thin pane 100 m above an interior passes the sun through both faces, including internal
/// reflections. So far up, what it reflects of the body's light back onto the body is too
/// little to see. The sun's shadow jobs leave the interior where
/// a very rough jade's walk meets its surface, and where rough glass is lit from inside or its
/// outer face keeps its job while its ray goes in; their rays lie outside the interior, as the
/// pane does, and not in the medium the path's ray goes on in: next-event estimation alone, which
/// is what the jobs carry. In the whole view a BSDF ray the pane passes on to the sun is weighed
/// against the jobs as the vertex before the pane left it, since the jobs took the sun through the
/// pane.
#[test]
fn a_pane_above_an_interior_passes_the_sun_as_in_the_air() {
    let mut paths = Paths::new(&KernelSet::default(), real_time(LightingDebugView::NeeOnly));
    paths.settings.max_bounces = 2;
    let (eye, target, fov_y) = (Vec3::new(0.0, 1.2, 4.0), Vec3::ZERO, 0.6);
    let pixels = sphere_pixels(eye, target, fov_y, 1.0);
    let sun_cos = f64::from(SUN_DIRECTION.normalize().y);
    let f = fresnel(f64::from(PANE_IOR), sun_cos);
    let wanted = (1.0 - f) / (1.0 + f);
    let mut failures = Vec::new();
    for (view, model) in [LightingDebugView::NeeOnly, LightingDebugView::None]
        .into_iter()
        .flat_map(|v| [(v, VERY_ROUGH_JADE_SPHERE), (v, ROUGH_GLASS_SPHERE)])
    {
        paths.settings.debug_view = view;
        let lit = |pane: bool| {
            let mut copies = vec![Item {
                model,
                linear: Mat3::IDENTITY,
                at: Vec3::ZERO,
            }];
            if pane {
                copies.push(Item {
                    model: GLASS_PANE,
                    linear: Mat3::IDENTITY,
                    at: Vec3::new(0.0, 100.0, 0.0),
                });
            }
            let spec = Spec {
                copies,
                lights: vec![Light::Directional(sun())],
                environment: None,
                eye,
                target,
                fov_y,
                focus: None,
            };
            mean_rgb(&render_spec(&paths, spec, 128), pixels.iter().map(|p| p.0))
        };
        let ratio = lit(true) / lit(false);
        if (ratio / wanted - 1.0).abs().max_element() >= 0.02 {
            failures.push(format!(
                "{model} in {view:?}: the pane passes {ratio:?} of the sun"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{}; its transmission in the air {wanted:.4}",
        failures.join("; ")
    );
    assert_clean();
}

/// Bounces enough for the reference's walks, which end where they meet the surface.
const REFERENCE_BOUNCES: u32 = 64;

/// A rough surface scatters the walks by its BSDF seen from inside: the reference takes a sun
/// through it wherever a walk meets it, and so do real-time walks past [`EXACT_ROUGHNESS`]; below
/// it they take it where they leave, by their last scatter through the surface's plane.
#[test]
fn rough_interiors_walk_as_the_cpu_walk_does() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        settings(LightingDebugView::Subsurface),
    );
    paths.settings.max_bounces = REFERENCE_BOUNCES;
    let (model, roughness) = (ROUGH_JADE_SPHERE, ROUGH_JADE_ROUGHNESS);
    let (uniform, sun) = ([Lighting::Uniform], [Lighting::Sun]);
    interior_matches_the_cpu_walk(&paths, model, &JADE, roughness, 1.0, &uniform, 0.02);
    // The surface's transmission from inside peaks steeply toward the sun for a few ways a walk
    // reaches it, so both estimates of the reference's sun are a sum of rare, bright samples.
    interior_matches_the_cpu_walk(&paths, model, &JADE, roughness, 1.0, &sun, 0.1);
    paths.settings.reference = None;
    paths.settings.max_bounces = 2;
    let both = [Lighting::Uniform, Lighting::Sun];
    interior_matches_the_cpu_walk(&paths, model, &JADE, roughness, 1.0, &both, 0.02);
    let (model, roughness) = (VERY_ROUGH_JADE_SPHERE, VERY_ROUGH_JADE_ROUGHNESS);
    interior_matches_the_cpu_walk(&paths, model, &JADE, roughness, 1.0, &sun, 0.03);
    assert_clean();
}

/// A real-time walk meets its surface with the inputs the surface has where the walk meets it, as
/// the reference's walk does. A texture that halves a jade sphere's roughness takes it from past
/// [`EXACT_ROUGHNESS`] to below it, and the walks take the light as the CPU walk does at the halved
/// roughness. Under an even sky, the walks in a rough jade sphere whose normal map tilts its
/// normals, and in a smooth one under a tinted coat, let out what the reference's let out.
#[test]
fn walks_meet_their_surface_with_its_inputs_there() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        settings(LightingDebugView::Subsurface),
    );
    paths.settings.reference = None;
    paths.settings.max_bounces = 2;
    let both = [Lighting::Uniform, Lighting::Sun];
    let (model, roughness) = (TEXTURED_JADE_SPHERE, TEXTURED_JADE_ROUGHNESS);
    interior_matches_the_cpu_walk(&paths, model, &JADE, roughness, 1.0, &both, 0.02);
    let mut failures = Vec::new();
    for model in [BUMPY_JADE_SPHERE, COATED_JADE_SPHERE] {
        paths.settings.reference = None;
        paths.settings.max_bounces = 2;
        let real_time = lit_sphere(&paths, model, 1.0, Lighting::Uniform);
        paths.settings.reference = Some(ReferenceSettings::default());
        paths.settings.max_bounces = REFERENCE_BOUNCES;
        let reference = lit_sphere(&paths, model, 1.0, Lighting::Uniform);
        let e = relative(real_time, reference);
        if e >= 0.02 {
            failures.push(format!(
                "{model}: real time {real_time:?}, the reference {reference:?} ({e:.4})"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
    assert_clean();
}

/// Next-event estimation reaches the surface of a dense interior's walks through the water's
/// surface by a manifold walk, whose re-runs trace each walk's step to its surface again to weigh
/// the light the walk bent:
/// a very rough jade sphere in a box of water under a wide sun, seen from in the water, takes as
/// much light by next-event estimation alone as by its rays alone, in real time, where the walks
/// meet the surface, and in the reference, where they end at it. Through the water, next-event
/// estimation falls a few percent short of the rays for an opaque sphere there too.
#[test]
fn walks_take_the_light_a_manifold_walk_bends() {
    let mut paths = Paths::new(&KernelSet::default(), real_time(LightingDebugView::NeeOnly));
    paths.settings.max_bounces = 4;
    // The sphere lies 1.5 m under the water's surface, in a box so wide and deep that the light
    // its walls and floor reflect never reaches it: next-event estimation can't take light past
    // those mirrors, which the rays meet.
    let (eye, target, fov_y) = (Vec3::new(0.0, 0.6, 2.6), Vec3::ZERO, 0.6);
    let radius = 0.8;
    let pixels = sphere_pixels(eye, target, fov_y, radius);
    let spec = || Spec {
        copies: vec![
            Item {
                model: WATER_BOX,
                linear: Mat3::from_diagonal(Vec3::new(10.0, 5.0, 10.0)),
                at: Vec3::new(0.0, -8.5, 0.0),
            },
            Item {
                model: VERY_ROUGH_JADE_SPHERE,
                linear: Mat3::from_diagonal(Vec3::splat(radius)),
                at: Vec3::ZERO,
            },
        ],
        lights: vec![Light::Directional(DirectionalLight {
            angular_radius: 0.25,
            ..sun()
        })],
        environment: None,
        eye,
        target,
        fov_y,
        focus: None,
    };
    let mut failures = Vec::new();
    for reference in [false, true] {
        paths.settings.reference = reference.then(ReferenceSettings::default);
        paths.settings.max_bounces = if reference { REFERENCE_BOUNCES } else { 4 };
        let mut light = |view| {
            paths.settings.debug_view = view;
            let image = render_inside(&mut paths, spec(), WATER_BOX, 512);
            mean_rgb(&image, pixels.iter().map(|p| p.0))
        };
        let (nee, bsdf) = (
            light(LightingDebugView::NeeOnly),
            light(LightingDebugView::BsdfOnly),
        );
        if relative(nee, bsdf) >= 0.1 {
            failures.push(format!(
                "reference {reference}: next-event estimation {nee:?}, rays {bsdf:?}"
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
    assert_clean();
}

/// A lamp in murky water, a scattering length and more deep but not across, lights the water seen
/// through its top as in the reference, by the light that scatters once: a real-time walk from a
/// scatter there meets no lamp, so the scatter takes the lamp's light itself. What the walk's later
/// scatters would take of it, real time leaves out, and so does a reference that ends at its first.
#[test]
fn a_lamp_in_murky_water_lights_it() {
    let mut paths = Paths::new(&KernelSet::default(), real_time(LightingDebugView::None));
    let spec = || Spec {
        copies: vec![Item {
            model: TURBID_WATER,
            linear: Mat3::from_diagonal(Vec3::new(0.05, 1.25, 0.05)),
            at: Vec3::ZERO,
        }],
        lights: vec![Light::Point {
            position: DVec3::new(0.0, 3.5, 0.0),
            intensity: Vec3::splat(1000.0),
            shaping: None,
            shadows: true,
        }],
        environment: None,
        eye: Vec3::new(0.0, 7.0, 2.0),
        target: Vec3::new(0.0, 5.0, 0.0),
        fov_y: 0.3,
        focus: None,
    };
    let mut light = |reference, max_bounces| {
        paths.settings.reference = reference;
        paths.settings.max_bounces = max_bounces;
        let image = render_spec(&paths, spec(), 256);
        mean_rgb(&image, 0..image.mean.len())
    };
    // A walk takes a bounce to start.
    let (lit, reference) = (light(None, 1), light(Some(ReferenceSettings::default()), 0));
    let e = relative(lit, reference);
    assert!(
        e < 0.02,
        "real time {lit:?}, the reference {reference:?} ({e:.4})"
    );
    assert_clean();
}

/// A walk stopped at the default step cap leaves at its entry with the share of what it would yet
/// carry out through the Fresnel surface; without it the milk sphere is a third darker.
#[test]
fn capped_interior_walks_keep_the_table_share() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        real_time(LightingDebugView::Subsurface),
    );
    paths.settings.max_bounces = 2;
    paths.settings.sss_max_steps = 16;
    let both = [Lighting::Uniform, Lighting::Sun];
    interior_matches_the_cpu_walk(&paths, MILK_SPHERE, &MILK, 0.0, 4.0, &both, 0.12);
    interior_matches_the_cpu_walk(&paths, JADE_SPHERE, &JADE, 0.0, 4.0, &both, 0.12);
    assert_clean();
}

/// Pipelines compiled for what a scene and its settings may meet hold the code its paths run:
/// a subsurface sphere and a dense interior trace the same paths through them as through the
/// pipelines that hold everything. The images compare BSDF rays alone, as above.
#[test]
fn specialized_pipelines_trace_the_paths_the_general_ones_do() {
    let mut paths = Paths::new(
        &KernelSet::default(),
        real_time(LightingDebugView::BsdfOnly),
    );
    paths.settings.max_bounces = 2;
    paths.settings.sss_max_steps = 16;
    for model in [WALK_SPHERE, MILK_SPHERE] {
        let spec = Spec {
            copies: vec![Item {
                model,
                linear: Mat3::IDENTITY,
                at: Vec3::ZERO,
            }],
            lights: vec![Light::Directional(sun())],
            environment: Some(FURNACE_RADIANCE),
            eye: Vec3::new(0.0, 1.2, 4.0),
            target: Vec3::ZERO,
            fov_y: 0.6,
            focus: None,
        };
        paths.specialize = false;
        let general = render_spec(&paths, spec.clone(), 4);
        let noise = render_spec_at(&paths, spec.clone(), 4, 6);
        paths.specialize = true;
        let specialized = render_spec(&paths, spec, 4);
        // Each body that shades a vertex prepares its BSDF anew, and the driver need not round
        // those copies alike in two specializations: a path can drift by its last bits and, at a
        // draw near a threshold, go elsewhere, so the images agree up to sampling noise. A
        // feature a mask left out changes its light past the noise between seeds.
        assert_within_noise(model, &specialized, &general, &noise, 1.25);
    }
    assert_clean();
}

/// OpenPBR's subsurface color: what a semi-infinite medium seen head-on under uniform light
/// returns of the light its surface lets in, here between the subsurface color table's entries.
fn a_block_seen_head_on_returns_its_subsurface_color(paths: &Paths) {
    let (eye, target, fov_y) = (Vec3::new(0.0, 1.0, 0.05), Vec3::ZERO, 0.1);
    for (model, specular_weight) in WALK_BLOCKS {
        let spec = Spec {
            copies: vec![Item {
                model,
                linear: Mat3::IDENTITY,
                at: Vec3::ZERO,
            }],
            lights: Vec::new(),
            environment: Some(FURNACE_RADIANCE),
            eye,
            target,
            fov_y,
            focus: None,
        };
        let image = render_spec(paths, spec, 128);
        let mean = mean_rgb(&image, 0..(EXTENT[0] * EXTENT[1]) as usize);
        let m = walk_block_material(specular_weight);
        let inputs = Inputs {
            subsurface_weight: m.subsurface_weight,
            subsurface_color: m.subsurface_color,
            subsurface_radius: m.subsurface_radius,
            subsurface_scatter_anisotropy: m.subsurface_scatter_anisotropy,
            specular_weight: m.specular_weight,
            specular_roughness: m.specular_roughness,
            specular_ior: m.specular_ior,
            ..Inputs::default()
        };
        // What crosses the surface into the medium from straight above.
        let mut bsdf = Reference::new();
        bsdf.prepare(&inputs, [0.0, 0.0, 1.0]);
        let mut rng = openpbr_ref::walk::rng(23, 0);
        let samples = 1 << 20;
        let mut into = DVec3::ZERO;
        for _ in 0..samples {
            if let Some(s) = bsdf.sample([rng.f32(), rng.f32(), rng.f32()])
                && s.wi[2] < 0.0
            {
                into += DVec3::from_array(s.weight.map(f64::from));
            }
        }
        let color = DVec3::from_array(m.subsurface_color.map(f64::from));
        let wanted = f64::from(FURNACE_RADIANCE[0]) * into / f64::from(samples) * color;
        let e = relative(mean, wanted);
        assert!(e < 0.01, "{model}: {mean:?}, wanted {wanted:?} ({e:.4})");
    }
}

/// What the CPU walk of [`WALK_FURNACE`] returns in a furnace, per unit radiance, over the
/// sphere's pixels as `a_furnace_sphere_returns` sees them: more than its color, which it
/// returns seen head-on alone.
fn cpu_furnace_sphere() -> DVec3 {
    let (eye, target, fov_y) = (Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 0.6);
    let inputs = walk_inputs(0.0, [1.0; 3]);
    let walks = cpu_walks(&inputs, Shape::Sphere { radius: 1.0 });
    let pixels = sphere_pixels(eye, target, fov_y, 1.0);
    let light = CpuLight::Uniform {
        radiance: DVec3::ONE,
    };
    walks.mean(1_000_000, light, 19, |rng| {
        let (_, p, n, v) = pixels[(rng.f64() * pixels.len() as f64) as usize];
        (p, n, v)
    })
}

/// Sphere `model` in a furnace returns `share` of its radiance. With the default cap, so the
/// subsurface table takes part.
fn a_furnace_sphere_returns(paths: &Paths, model: &'static str, share: DVec3) {
    let (eye, target, fov_y) = (Vec3::new(0.0, 0.0, 4.0), Vec3::ZERO, 0.6);
    let spec = Spec {
        copies: vec![Item {
            model,
            linear: Mat3::IDENTITY,
            at: Vec3::ZERO,
        }],
        lights: Vec::new(),
        environment: Some(FURNACE_RADIANCE),
        eye,
        target,
        fov_y,
        focus: None,
    };
    let image = render_spec(paths, spec, 64);
    let pixels = sphere_pixels(eye, target, fov_y, 1.0);
    let mean = mean_rgb(&image, pixels.iter().map(|p| p.0));
    let wanted = f64::from(FURNACE_RADIANCE[0]) * share;
    let e = relative(mean, wanted);
    assert!(
        e < 0.01,
        "the {model} sphere returns {mean:?}, wanted {wanted}"
    );
}
