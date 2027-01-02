//! The froxel volume: the slice mapping, the froxel lookup of points, froxel in-scatter
//! against the reference camera march in open haze and under a canopy, silhouettes against
//! fogged sky and distant surfaces, fog an object uncovers and fog in front of a surface the
//! camera nears, camera segments ending at dielectric layers, and directional lights past the
//! shadowed ones. Aerial perspective: its slice mapping,
//! surfaces at 1, 5 and 30 km against the reference march, no seam where it meets the
//! froxels, the shadows of distant geometry in it, and long path segments' march against a fine
//! one. Blended particles: in shade against in sun inside and beyond the froxel volume, fogged by
//! the single scattering in front of them and through the aerial-perspective LUT past the froxels,
//! and steady at a still camera. Path rays: the in-scatter in front of a particle on a long way
//! past it, and the in-scatter behind a glass slab, each against a CPU integral. Medium proxies on
//! the camera ray: a plume against the reference march and, per pixel, against a fine march of its
//! grid; overlapping boxes, surfaces inside boxes and eyes inside boxes against Beer's law, inside
//! and past the froxels; sky pixels past the froxels; and proxies off screen. Smoke: its opacity on
//! the camera ray, a column across a shaft against the reference march, and sheets past the
//! froxels. The eye under water: a turbid view per channel against the reference's distance
//! samples, also past the froxels and with shafts, a waterline at the near plane from either side,
//! a body in the water, a light in the water, flicker, and particles under water. A dense
//! interior's ways out take the sun through the fog.

use bytemuck::{Pod, Zeroable};
use orr_color::luminance;
use orr_gpu::{Allocation, CommandList, Hazards, KernelSet, Stages};
use orr_lighting::path_may::{
    MAY_FROXELS, MAY_LOCAL_LIGHTS, MAY_MEDIUM, MAY_PARTICLES, MAY_REFERENCE, MAY_SCATTERING,
    MAY_VIEW,
};
use orr_lighting::{
    AERIAL_SIZE, DofBackgroundPass, LightingDebugView, MediaSettings, ReferenceSettings,
    ViewLighting,
};
use orr_math::{DVec3, Mat3, Quat, Vec2, Vec3};
use orr_pack::material::{Material, slot};
use orr_pack::volume::GridSampler;
use orr_scene::{
    BoundTexture, InstanceFlags, MaterialGpu, MaterialId, MediumData, MediumProxy, MediumProxyId,
    Opacity, ProxyDensity, RendererDesc,
};
use orr_scene::{DirectionalLight, DiscProfile, Light};
use std::cell::RefCell;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use tests::lighting::bed::{
    Accumulated, BLACK_SPHERE, Bed, BedFrame, CANOPY, CLEAR_PRISM, COATED_EMITTER, CROWD, EMITTER,
    EXTENT, FLOOR, GLASS_PANE, GLASS_SLAB, GLASS_SPHERE, GLAZED_CEILING, Gate, Item, LEAF,
    MILK_SPHERE, MIRROR, NEAR, PLUME, POOL_IOR, PRISM_HALF_HEIGHT, Particle, ParticleLook, Paths,
    ROUGH_TURBID_WATER, RT_RANGE, SKY, SUN, Spec, TURBID_SIGMA_S, TURBID_SIGMA_T, TURBID_WATER,
    WATER_BOX, WHITE_SPHERE, assert_gate, fresnel, look, pixel_of, pixel_ray, plume_volume,
    prism_corners, rec2020, reference, water_transmission,
};
use tests::lighting::shaders::{froxel_lookup, froxel_probe, segment_probe};
use tests::lighting::{assert_clean, finish, pipeline, readback, render, texture, upload};
use tests::renderer::renderer_desc;

/// Kernels with the stock height fog linked as the medium (`media_types.slang`).
fn fog_kernels() -> &'static KernelSet {
    &tests::lighting::fogged::KERNELS
}

/// `media_types`' `FogData`: extinction at `base_height`, 1/m, falling by e every
/// `falloff_height` m.
struct Fog {
    density: f32,
    base_height: f32,
    falloff_height: f32,
}

/// `media_types`' `FogData` as the GPU reads it.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct FogGpu([f32; 4]);

impl MediumData for FogGpu {
    const TYPE: &'static str = "StockFog";
}

const HAZE: Fog = Fog {
    density: 2e-3,
    base_height: 0.0,
    falloff_height: 100.0,
};

/// Fog that shows over a few meters, thin enough above them for the sky and the sun to light it.
const LOW_FOG: Fog = Fog {
    density: 0.3,
    base_height: 0.0,
    falloff_height: 2.0,
};

fn directional(elevation: f32, azimuth: f32, illuminance: f32) -> Light {
    let (e, a) = (elevation.to_radians(), azimuth.to_radians());
    Light::Directional(DirectionalLight {
        direction_to_light: Vec3::new(e.cos() * a.sin(), e.sin(), -e.cos() * a.cos()),
        illuminance: Vec3::splat(illuminance),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    })
}

fn at(model: &'static str, p: Vec3) -> Item {
    Item {
        model,
        linear: Mat3::IDENTITY,
        at: p,
    }
}

/// A bed of `copies`, `lights` and a uniform `environment` in `fog`, its camera at `eye`
/// looking at `target`. A sphere behind the camera stands in when `copies` is empty.
fn foggy(
    fog: &Fog,
    mut copies: Vec<Item>,
    lights: Vec<Light>,
    environment: Option<[f32; 3]>,
    eye: Vec3,
    target: Vec3,
) -> (Bed, Allocation<FogGpu>) {
    if copies.is_empty() {
        copies.push(at(WHITE_SPHERE, eye + (eye - target).normalize() * 30.0));
    }
    let spec = Spec {
        copies,
        lights,
        environment,
        eye,
        target,
        fov_y: 0.8,
        focus: None,
    };
    let renderer = RendererDesc {
        kernels: fog_kernels(),
        ..renderer_desc()
    };
    let data = upload(
        &[FogGpu([
            fog.density,
            fog.base_height,
            fog.falloff_height,
            0.0,
        ])],
        "fog data",
    );
    let bed = Bed::with_linked(spec, &renderer, RT_RANGE, |w| w.set_medium(data.gpu()));
    (bed, data)
}

/// The fog kernels' paths, compiled once for the whole binary.
/// Taken only once the test's bed stands: a bed waits for others to go, which may wait for these.
fn fog_paths() -> MutexGuard<'static, Paths> {
    static PATHS: OnceLock<Mutex<Paths>> = OnceLock::new();
    PATHS
        .get_or_init(|| Mutex::new(Paths::new(fog_kernels(), ViewLighting::default())))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn settings(reference: bool, media: MediaSettings) -> ViewLighting {
    ViewLighting {
        media,
        debug_view: LightingDebugView::Media,
        reference: reference.then(ReferenceSettings::default),
        ..ViewLighting::default()
    }
}

/// In-scatter over `frames` frames: froxels, or the reference camera march in 64 steps.
fn inscatter(bed: &mut Bed, reference: bool, media: MediaSettings, frames: u32) -> Accumulated {
    let media = if reference {
        MediaSettings {
            segment_steps: 64,
            ..media
        }
    } else {
        media
    };
    shown(bed, settings(reference, media), frames)
}

/// What media apply writes under `lighting` over `frames` frames.
fn shown(bed: &mut Bed, lighting: ViewLighting, frames: u32) -> Accumulated {
    let mut paths = fog_paths();
    paths.settings = lighting;
    bed.accumulate(frames, 3, &mut |list, f| paths.record(list, f))
}

/// Mean luminance of each 8 x 8 block.
fn block_luminance(a: &Accumulated) -> Vec<f64> {
    let [w, h] = EXTENT;
    let mut out = Vec::new();
    for by in 0..h / 8 {
        for bx in 0..w / 8 {
            let mut sum = 0.0;
            for y in by * 8..by * 8 + 8 {
                for x in bx * 8..bx * 8 + 8 {
                    let p = a.mean[(y * w + x) as usize];
                    sum += luminance([p[0], p[1], p[2]].map(f64::from));
                }
            }
            out.push(sum / 64.0);
        }
    }
    out
}

/// The largest and the mean relative error of `a`'s blocks against `reference`'s.
fn block_errors(a: &Accumulated, reference: &Accumulated) -> (f64, f64) {
    let (a, r) = (block_luminance(a), block_luminance(reference));
    let errors: Vec<f64> = a
        .iter()
        .zip(&r)
        .map(|(a, r)| (a - r).abs() / r.max(1e-9))
        .collect();
    let worst = errors.iter().copied().fold(0.0, f64::max);
    (worst, errors.iter().sum::<f64>() / errors.len() as f64)
}

/// The froxels' slices over [0, `near_range`] and the aerial-perspective LUT's over
/// [`near_range`, `ap_range`]: each distance to its slice coordinate and back.
#[test]
fn slices_map_distances_and_back() {
    let (near_range, ap_range) = (256.0f32, 128_000.0f32);
    for (entry, start, end, slices) in [
        ("main", 0.0, near_range, 64),
        ("aerial", near_range, ap_range, AERIAL_SIZE),
    ] {
        let distances: Vec<f32> = (0..=1000)
            .map(|k| start + (end - start) * (k as f32 / 1000.0))
            .collect();
        let input = upload(&distances, "distances");
        let out = readback::<[f32; 2]>(distances.len() as u64, "slices");
        let root = upload(
            &[froxel_probe::Root {
                distances: input.gpu(),
                out: out.gpu(),
                count: distances.len() as u32,
                slices,
                near_range,
                ap_range,
            }],
            "froxel probe root",
        );
        let p = pipeline(&froxel_probe::MODULE, entry);
        let mut list = render().command_list().unwrap();
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(
            &p,
            root.gpu(),
            [(distances.len() as u32).div_ceil(64), 1, 1],
        );
        finish(list);
        for (t, [c, back]) in distances.iter().zip(out.as_slice().unwrap()) {
            let expected = slices as f32 * ((t - start) / (end - start)).sqrt();
            assert!(
                (c - expected).abs() < 1e-4 * slices as f32,
                "{entry}: {t} m maps to slice {c}, not {expected}"
            );
            assert!(
                (back - t).abs() <= 1e-4 * end,
                "{entry}: {t} m comes back as {back}"
            );
        }
    }
    assert_clean();
}

/// The pipelines made for exactly what a fogged scene may meet hold what its paths read of the
/// froxels and the march of the haze behind glass: a glass sphere on a floor under the sun in haze
/// renders through them as through the pipelines that may meet everything.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_through_fog() {
    let fogs = RefCell::new(Vec::new());
    assert_gate(
        fog_kernels(),
        &Gate {
            what: "a glass sphere in haze",
            held: &[u128::from(MAY_VIEW | MAY_FROXELS | MAY_MEDIUM)],
            ruled_out: 0,
            bed: &|| {
                let (bed, fog) = foggy(
                    &HAZE,
                    vec![
                        at(FLOOR, Vec3::ZERO),
                        at(GLASS_SPHERE, Vec3::new(0.0, 1.0, 0.0)),
                    ],
                    vec![Light::Directional(SUN)],
                    Some(SKY),
                    Vec3::new(0.0, 2.0, 5.0),
                    Vec3::new(0.0, 0.8, 0.0),
                );
                fogs.borrow_mut().push(fog);
                bed
            },
            setup: &|bed, _| {
                bed.set_pre_exposure(1.0 / 64.0);
                Box::new(())
            },
            settings: ViewLighting::default(),
        },
    );
    assert_clean();
}

/// As above, where the rays past a glass pane meet emissive particles, a sphere light and fog dense
/// enough to show in front of the floor they hit.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_past_particles_in_fog() {
    let fogs = RefCell::new(Vec::new());
    assert_gate(
        fog_kernels(),
        &Gate {
            what: "particles and a sphere light in fog",
            held: &[u128::from(
                MAY_VIEW | MAY_FROXELS | MAY_MEDIUM | MAY_PARTICLES | MAY_LOCAL_LIGHTS,
            )],
            ruled_out: 0,
            bed: &|| {
                let (mut bed, fog) = foggy(
                    &LOW_FOG,
                    vec![
                        at(FLOOR, Vec3::ZERO),
                        at(GLASS_PANE, Vec3::new(0.0, 1.5, 0.0)),
                    ],
                    vec![Light::Sphere {
                        position: DVec3::new(-0.5, 0.8, 0.0),
                        radius: 0.25,
                        intensity: Vec3::splat(500.0),
                        shaping: None,
                        shadows: true,
                    }],
                    None,
                    Vec3::new(0.0, 2.5, 3.5),
                    Vec3::new(0.0, 0.3, 0.0),
                );
                let column: Vec<Particle> = (0..6)
                    .map(|k| Particle {
                        center: Vec3::new(0.5, 0.4 + 0.12 * k as f32, 0.0),
                        size: 0.4,
                    })
                    .collect();
                let look = ParticleLook {
                    albedo: [0.0; 3],
                    emission: [900.0, 600.0, 400.0],
                    opacity: 0.4,
                    anisotropy: 0.0,
                };
                bed.set_particles(&column, look, Opacity::Particle);
                fogs.borrow_mut().push(fog);
                bed
            },
            setup: &|_, _| Box::new(()),
            settings: ViewLighting::default(),
        },
    );
    assert_clean();
}

/// As above, where the reference's rays fly through the fog, in a scene without an interior that
/// scatters: the only vertices in a medium are the fog's. The light ahead of the camera shows the
/// fog's phase function, and is so wide that the function's narrow peak seldom draws far more light
/// than next-event estimation does.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_in_a_reference_of_fog() {
    let fogs = RefCell::new(Vec::new());
    assert_gate(
        fog_kernels(),
        &Gate {
            what: "the reference in fog",
            held: &[u128::from(MAY_VIEW | MAY_REFERENCE | MAY_MEDIUM)],
            ruled_out: MAY_SCATTERING.into(),
            bed: &|| {
                let (mut bed, fog) = foggy(
                    &LOW_FOG,
                    vec![at(FLOOR, Vec3::ZERO)],
                    vec![Light::Directional(DirectionalLight {
                        direction_to_light: Vec3::new(0.0, 0.6, -0.8),
                        angular_radius: 0.2,
                        ..SUN
                    })],
                    Some(SKY),
                    Vec3::new(0.0, 1.0, 5.0),
                    Vec3::new(0.0, 0.8, 0.0),
                );
                bed.keep_materials_of(&[FLOOR]);
                fogs.borrow_mut().push(fog);
                bed
            },
            setup: &|bed, _| {
                bed.set_pre_exposure(1.0 / 64.0);
                Box::new(())
            },
            settings: reference(3),
        },
    );
    assert_clean();
}

/// One shadowed sun at 10 degrees in open height fog, seen 18 to 80 degrees away in a wide
/// view and 1 to 9 degrees away in a narrow one whose 8 x 8 tiles span what they do at
/// 1080p: each 8 x 8 block's froxel in-scatter within 5% of the reference camera march.
#[test]
fn open_haze_matches_the_reference_march() {
    let sun = directional(10.0, 0.0, 1_000.0);
    let eye = Vec3::new(0.0, 2.0, 0.0);
    for (azimuth, elevation, fov_y) in [(48.0f32, 5.0f32, 0.8f32), (5.0, 10.0, 0.1)] {
        let (a, e) = (azimuth.to_radians(), elevation.to_radians());
        let target = eye + Vec3::new(a.sin() * e.cos(), e.sin(), -a.cos() * e.cos());
        let (mut bed, _fog) = foggy(&HAZE, Vec::new(), vec![sun], None, eye, target);
        bed.spec.fov_y = fov_y;
        let froxels = inscatter(&mut bed, false, MediaSettings::default(), 64);
        let reference = inscatter(&mut bed, true, MediaSettings::default(), 256);
        let (worst, mean) = block_errors(&froxels, &reference);
        assert!(
            worst < 0.05,
            "a block's in-scatter is {worst:.3} off the reference at {azimuth} deg (mean {mean:.3})"
        );
    }
    assert_clean();
}

const DENSE: Fog = Fog {
    density: 2e-2,
    base_height: 0.0,
    falloff_height: 100.0,
};

/// Dense fog lit by an emitter under a blue coat and a fuzz, whose winners' coats the froxels' view
/// kernel weighs: the in-scatter's tint, blue over red, within 2% of the reference camera march's,
/// which weighs the coat at each of its own samples, and its mean over the bare emitter's within 15%
/// of the reference's ratio. Froxels the kernel left unweighed hold no light of the emitter's.
#[test]
fn fog_lit_by_a_coated_emitter_takes_its_coat() {
    let lit = |model| {
        let emitter = Item {
            model,
            linear: Mat3::from_rotation_x(-0.6),
            at: Vec3::new(0.0, 4.0, -2.0),
        };
        let eye = Vec3::new(0.0, 1.0, 2.5);
        foggy(
            &DENSE,
            vec![emitter],
            Vec::new(),
            None,
            eye,
            Vec3::new(0.0, 1.5, -2.0),
        )
    };
    let mean = |a: &Accumulated| {
        let blocks = block_rgb(a);
        let n = blocks.len() as f64;
        blocks.iter().fold([0.0; 3], |s, b| {
            [s[0] + b[0] / n, s[1] + b[1] / n, s[2] + b[2] / n]
        })
    };
    let (mut coated, _fog) = lit(COATED_EMITTER);
    let froxels = mean(&inscatter(&mut coated, false, MediaSettings::default(), 64));
    let reference = mean(&inscatter(&mut coated, true, MediaSettings::default(), 256));
    let (mut bare, _fog) = lit(EMITTER);
    let bare_froxels = mean(&inscatter(&mut bare, false, MediaSettings::default(), 64));
    let bare_reference = mean(&inscatter(&mut bare, true, MediaSettings::default(), 256));
    let tint = |m: [f64; 3]| m[2] / m[0];
    let (got, wanted) = (tint(froxels), tint(reference));
    assert!(
        (got - wanted).abs() < 0.02 * wanted,
        "the coated emitter's fog is {got:.3} as blue as red, the reference's {wanted:.3}"
    );
    let (got, wanted) = (
        froxels[1] / bare_froxels[1],
        reference[1] / bare_reference[1],
    );
    assert!(
        (got - wanted).abs() < 0.15 * wanted,
        "the coated emitter's fog is {got:.3} of the bare one's, the reference's {wanted:.3}"
    );
    assert_clean();
}

fn mean_luminance(a: &Accumulated) -> f64 {
    let n = a.mean.len() as f64;
    a.mean
        .iter()
        .map(|p| luminance([p[0], p[1], p[2]].map(f64::from)))
        .sum::<f64>()
        / n
}

/// Two suns at 10 degrees from either side over a slatted canopy, both shadowed, in a view
/// whose 8 x 8 tiles span what they do at 1080p: each block's froxel in-scatter, shafts
/// included, within 5% of the reference camera march, and the fog under the canopy darker
/// than without it.
#[test]
fn canopy_shafts_match_the_reference_march() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 3.0, -10.0);
    let suns = vec![
        directional(10.0, 90.0, 1_000.0),
        directional(10.0, -90.0, 800.0),
    ];
    let media = MediaSettings {
        froxel_shadowed_lights: 2,
        ..MediaSettings::default()
    };
    let canopy = vec![at(CANOPY, Vec3::new(0.0, 6.0, 0.0))];
    let (mut bed, _fog) = foggy(&DENSE, canopy, suns.clone(), None, eye, target);
    bed.spec.fov_y = 0.1;
    let froxels = inscatter(&mut bed, false, media, 64);
    let reference = inscatter(&mut bed, true, media, 256);
    let (worst, mean) = block_errors(&froxels, &reference);
    assert!(
        worst < 0.05,
        "a block's in-scatter is {worst:.3} off the reference (mean {mean:.3})"
    );

    let (mut open, _fog) = foggy(&DENSE, Vec::new(), suns, None, eye, target);
    open.spec.fov_y = 0.1;
    let open = inscatter(&mut open, false, media, 64);
    let (under, outside) = (mean_luminance(&froxels), mean_luminance(&open));
    assert!(
        under < 0.75 * outside,
        "fog under the canopy is {under:.3}, in the open {outside:.3}"
    );
    assert_clean();
}

/// An alpha-tested leaf and an opaque square against fogged sky and against a sphere 1 km
/// away, lit by a sun and the sky's environment: the pixels within two pixels of their
/// silhouettes take the in-scatter they take without them.
#[test]
fn silhouettes_against_fog_have_no_halos() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(30.0, 20.0, 1_000.0)];
    let front = [
        at(LEAF, Vec3::new(-1.2, 2.0, -6.0)),
        at(MIRROR, Vec3::new(1.4, 2.0, -6.0)),
    ];
    let fogged = |copies: Vec<Item>| {
        let (mut bed, _fog) = foggy(&HAZE, copies, sun.clone(), Some(SKY), eye, target);
        inscatter(&mut bed, false, MediaSettings::default(), 32)
    };
    let a = fogged(front.to_vec());
    let [w, h] = EXTENT;
    let on = |x: i32, y: i32| {
        (0..w as i32).contains(&x)
            && (0..h as i32).contains(&y)
            && a.mean[(y as u32 * w + x as u32) as usize][3] > 0.5
    };
    let lum = |p: [f32; 4]| luminance([p[0], p[1], p[2]].map(f64::from));
    for background in [None, Some(distant(1_000.0))] {
        let with = fogged(front.iter().copied().chain(background).collect());
        let without = fogged(background.into_iter().collect());
        let mut worst = 0.0f64;
        let mut checked = 0;
        for y in 0..h as i32 {
            for x in 0..w as i32 {
                let beside = (-2..=2).any(|dy| (-2..=2).any(|dx| on(x + dx, y + dy)));
                if on(x, y) || !beside {
                    continue;
                }
                let i = (y as u32 * w + x as u32) as usize;
                let open = lum(without.mean[i]);
                worst = worst.max((lum(with.mean[i]) - open).abs() / open);
                checked += 1;
            }
        }
        assert!(checked > 100, "{checked} pixels beside the silhouettes");
        assert!(
            worst < 0.03,
            "{background:?}: beside a silhouette the in-scatter is {worst:.3} off its own without it"
        );
    }
    assert_clean();
}

/// A ball that covers fog from the view's first frame on goes away. The fog lies under a roof,
/// which keeps the sun off it and lets the sky's light in from the sides: it has its own light in
/// the first frame that shows it.
#[test]
fn uncovered_fog_has_its_light_at_once() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let roof = Item {
        linear: Mat3::from_diagonal(Vec3::new(200.0, 0.5, 200.0)),
        ..at(BLACK_SPHERE, Vec3::new(0.0, 10.0, 0.0))
    };
    let sun = vec![directional(30.0, 0.0, 3e6)];
    let copies = vec![distant(100.0), roof];
    let (mut bed, _fog) = foggy(&DENSE, copies, sun, Some(SKY), eye, target);
    let ball = Item {
        linear: Mat3::from_diagonal(Vec3::splat(1.3)),
        ..at(BLACK_SPHERE, Vec3::new(0.0, 2.0, -4.0))
    };
    let away = Item {
        at: Vec3::new(0.0, -500.0, -4.0),
        ..ball
    };
    let group = bed.add_flagged(away, InstanceFlags::RASTER | InstanceFlags::RAY);
    let mut paths = fog_paths();
    paths.settings = settings(false, MediaSettings::default());
    let covered = pixel_of(&bed.spec, ball.at);
    let light = |a: &Accumulated| luminance(a.around(covered, 24));
    let record = &mut |l: &mut CommandList<'_>, f: &mut BedFrame<'_>| paths.record(l, f);
    bed.accumulate(64, 3, record);
    let settled = light(&bed.accumulate_on(64, 32, 3, record));
    bed.place(group, ball);
    bed.accumulate(24, 3, record);
    bed.place(group, away);
    let first = light(&bed.accumulate_on(24, 1, 3, record));
    assert!(
        (first / settled - 1.0).abs() < 0.2,
        "fog a ball uncovers has {first} in its first frame, {settled} settled"
    );
    assert_clean();
}

/// A camera moves toward a surface that keeps the sun off the fog in front of it: the froxels it
/// brings into view from behind the surface, which no frame lit, bring no light with them.
#[test]
fn fog_in_front_of_a_surface_takes_no_light_from_behind_it() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let ahead = Vec3::new(0.0, 0.0, -10.0);
    let sun = vec![directional(25.0, 0.0, 1_000.0)];
    let wall = Item {
        linear: Mat3::from_diagonal(Vec3::splat(60.0)),
        ..at(BLACK_SPHERE, Vec3::new(0.0, 2.0, -100.0))
    };
    let (mut bed, _fog) = foggy(&DENSE, vec![wall], sun, None, eye, eye + ahead);
    let mut paths = fog_paths();
    paths.settings = settings(false, MediaSettings::default());
    let center = Vec2::new(EXTENT[0] as f32, EXTENT[1] as f32) * 0.5;
    let record = &mut |l: &mut CommandList<'_>, f: &mut BedFrame<'_>| paths.record(l, f);
    bed.accumulate(16, 3, record);
    let mut worst = 0.0f64;
    for n in 1..=32 {
        let at = eye - Vec3::new(0.0, 0.0, 8.0 / 60.0 * n as f32);
        let moving = bed.follow(at, at + ahead, 15 + n, record);
        worst = worst.max(luminance(moving.around(center, 12)));
    }
    assert!(worst < 1e-4, "the shaded fog holds {worst}");
    assert_clean();
}

/// Seven directional lights, the brightest shadowed: every froxel in front of the surfaces
/// traces at most two rays, and each unshadowed light adds its share to the fog.
#[test]
fn unshadowed_directional_lights_each_light_the_fog() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let mut lights = vec![directional(40.0, 20.0, 1_000.0)];
    lights.extend((0..6).map(|k| directional(45.0, 60.0 * k as f32, 300.0)));
    let copies = vec![at(FLOOR, Vec3::ZERO)];
    let (mut bed, _fog) = foggy(&HAZE, copies, lights.clone(), None, eye, target);
    let media = MediaSettings::default();
    let all = mean_luminance(&inscatter(&mut bed, false, media, 32));
    let stats = bed.view().media_stats(bed.last_frame()).unwrap();
    // One shadow ray each, and one more unless every candidate came out 0.
    let active = stats.active_froxels;
    assert!(active > 0);
    assert!(
        (2 * active - active / 100..=2 * active).contains(&stats.froxel_rays),
        "{stats:?}"
    );

    for k in 1..7 {
        bed.set_light(k, None);
    }
    let shadowed = mean_luminance(&inscatter(&mut bed, false, media, 32));
    let share = (all - shadowed) / 6.0;
    assert!(share > 0.0, "the unshadowed lights add {share}");
    for k in 1..7 {
        for (j, l) in lights.iter().enumerate().skip(1) {
            bed.set_light(j, (j != k).then_some(*l));
        }
        let without = mean_luminance(&inscatter(&mut bed, false, media, 32));
        let added = all - without;
        assert!(
            (0.5 * share..1.5 * share).contains(&added),
            "light {k} adds {added:.3} to the fog; an equal share is {share:.3}"
        );
    }
    assert_clean();
}

/// Points between their froxel's column rays and inside its slice, seen from the bed's
/// view, map back to that froxel.
#[test]
fn froxel_lookup_finds_the_froxel_of_each_point() {
    let near_range = 256.0;
    let (mut bed, _fog) = foggy(
        &HAZE,
        Vec::new(),
        Vec::new(),
        Some(SKY),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(3.0, 1.0, -10.0),
    );
    let grid = [EXTENT[0].div_ceil(8), EXTENT[1].div_ceil(8), 64];
    let count = u64::from(grid[0] * grid[1] * grid[2]);
    let out = readback::<[u32; 4]>(count, "froxels found");
    let p = pipeline(&froxel_lookup::MODULE, "main");
    let mut roots = Vec::new();
    bed.accumulate(1, 0, &mut |list, f| {
        let root = upload(
            &[froxel_lookup::Root {
                view: f.pass().view,
                out: out.gpu(),
                columns: grid[0],
                rows: grid[1],
                slices: grid[2],
                near_range,
            }],
            "froxel lookup root",
        );
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&p, root.gpu(), grid.map(|n| n.div_ceil(4)));
        roots.push(root);
    });
    let found = out.as_slice().unwrap();
    for z in 0..grid[2] {
        for y in 0..grid[1] {
            for x in 0..grid[0] {
                let f = found[((z * grid[1] + y) * grid[0] + x) as usize];
                assert_eq!(f, [x, y, z, 1], "froxel {x}, {y}, {z}");
            }
        }
    }
    assert_clean();
}

/// A clear glass sphere of radius 1 m at 6 m and at 16 m in uniform haze against fogged
/// sky: the in-scatter at the image center grows with the distance to the glass's front
/// face (5 m and 15 m), not to the sky behind it.
#[test]
fn camera_segments_end_at_dielectric_layers() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(30.0, 20.0, 1_000.0)];
    let center = |copies| {
        let (mut bed, _fog) = foggy(&HAZE, copies, sun.clone(), Some(SKY), eye, target);
        let a = inscatter(&mut bed, false, MediaSettings::default(), 16);
        let [w, h] = EXTENT;
        let mut sum = 0.0;
        for y in h / 2 - 4..h / 2 + 4 {
            for x in w / 2 - 4..w / 2 + 4 {
                let p = a.mean[(y * w + x) as usize];
                sum += luminance([p[0], p[1], p[2]].map(f64::from));
            }
        }
        sum / 64.0
    };
    let near = center(vec![at(GLASS_SPHERE, Vec3::new(0.0, 2.0, -6.0))]);
    let far = center(vec![at(GLASS_SPHERE, Vec3::new(0.0, 2.0, -16.0))]);
    let sky = center(Vec::new());
    assert!(
        far < 0.2 * sky,
        "in-scatter to the glass {far:.4}, to the sky {sky:.4}"
    );
    let ratio = far / near;
    assert!(
        (ratio - 3.0).abs() < 0.15,
        "in-scatter to the glass at 15 m is {ratio:.3} times that at 5 m"
    );
    assert_clean();
}

/// Haze for kilometers: extinction 3e-5 /m at the ground, falling by e every km.
const AIR: Fog = Fog {
    density: 3e-5,
    base_height: 0.0,
    falloff_height: 1000.0,
};

/// A white sphere whose near face lies `distance` m straight ahead of an eye at (0, 2, 0)
/// looking along -z, filling the middle of the view.
fn distant(distance: f32) -> Item {
    let radius = 0.15 * distance;
    Item {
        model: WHITE_SPHERE,
        linear: Mat3::from_diagonal(Vec3::splat(radius)),
        at: Vec3::new(0.0, 2.0, -(distance + radius)),
    }
}

/// Mean luminance of the four 8 x 8 blocks at the middle of the image.
fn middle_blocks(a: &Accumulated) -> [f64; 4] {
    let blocks = block_luminance(a);
    let (columns, rows) = (EXTENT[0] / 8, EXTENT[1] / 8);
    let at = |bx: u32, by: u32| blocks[(by * columns + bx) as usize];
    let (x, y) = (columns / 2, rows / 2);
    [at(x - 1, y - 1), at(x, y - 1), at(x - 1, y), at(x, y)]
}

/// Surfaces 1, 5 and 30 km away in haze thinning with altitude, under a sun at 20 degrees
/// beside the view: the in-scatter in front of them, the froxels' to `near_range` and the
/// aerial-perspective LUT's past it, within 5% of the reference camera march per 8 x 8 block
/// at the middle of the view.
#[test]
fn distant_surfaces_match_the_reference_march() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(20.0, 100.0, 1_000.0)];
    for distance in [1_000.0, 5_000.0, 30_000.0] {
        let copies = vec![distant(distance)];
        let (mut bed, _fog) = foggy(&AIR, copies, sun.clone(), None, eye, target);
        let lut = middle_blocks(&inscatter(&mut bed, false, MediaSettings::default(), 16));
        let reference = middle_blocks(&inscatter(&mut bed, true, MediaSettings::default(), 256));
        for (l, r) in lut.iter().zip(&reference) {
            assert!(
                (l - r).abs() < 0.05 * r,
                "at {distance} m a block's in-scatter is {l:.2}, the reference's {r:.2}"
            );
        }
    }
    assert_clean();
}

/// Surfaces a quarter meter either side of `near_range` in haze under a sun: the in-scatter
/// in front of them, from the froxels alone and from the froxels and the aerial-perspective
/// LUT, within 1% of each other.
#[test]
fn aerial_perspective_meets_the_froxels_without_a_seam() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(20.0, 100.0, 1_000.0)];
    let near_range = 256.0;
    let [inside, past] = [near_range - 0.25, near_range + 0.25].map(|d| {
        let (mut bed, _fog) = foggy(&HAZE, vec![distant(d)], sun.clone(), None, eye, target);
        middle_blocks(&inscatter(&mut bed, false, MediaSettings::default(), 16))
    });
    for (a, b) in inside.iter().zip(&past) {
        assert!(
            (b - a).abs() < 0.01 * a,
            "in-scatter {a:.3} just inside near_range, {b:.3} just past it"
        );
    }
    assert_clean();
}

/// A sphere 300 m in radius 1.5 km ahead, between the eye and two low suns to either side of it,
/// whose shadows cross the haze in front of it past the froxels: that haze within 5% of the
/// reference camera march per 8 x 8 block at the middle of the view, and well darker than without
/// the far shadows.
#[test]
fn distant_geometry_shades_the_haze_past_the_froxels() {
    let haze = Fog {
        density: 3e-4,
        base_height: 0.0,
        falloff_height: 1000.0,
    };
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let suns = vec![
        directional(8.0, 12.0, 1_000.0),
        directional(12.0, -15.0, 600.0),
    ];
    let ridge = Item {
        model: WHITE_SPHERE,
        linear: Mat3::from_diagonal(Vec3::splat(300.0)),
        at: Vec3::new(0.0, 2.0, -1_800.0),
    };
    let (mut bed, _fog) = foggy(&haze, vec![ridge], suns, None, eye, target);
    let media = MediaSettings {
        froxel_shadowed_lights: 2,
        ..MediaSettings::default()
    };
    let shaded = middle_blocks(&inscatter(&mut bed, false, media, 64));
    let unshaded = MediaSettings {
        shadow_range: 0.0,
        ..media
    };
    let open = middle_blocks(&inscatter(&mut bed, false, unshaded, 64));
    let reference = middle_blocks(&inscatter(&mut bed, true, media, 256));
    for ((s, o), r) in shaded.iter().zip(&open).zip(&reference) {
        assert!(
            (s - r).abs() < 0.05 * r,
            "a block's in-scatter is {s:.3}, the reference's {r:.3}"
        );
        assert!(
            *s < 0.8 * o,
            "a block's in-scatter is {s:.3}, without the far shadows {o:.3}"
        );
    }
    assert_clean();
}

/// Path segments from a mirror on the ground up to terrain 5 and 20 km away, rising at 0.5 to
/// 5 degrees, in haze thinning with altitude under a low sun: `segment_inscatter`'s march,
/// averaged over its jitter, within 5% of a fine march of the same segment.
#[test]
fn long_segments_match_a_fine_march() {
    let (mut bed, _fog) = foggy(
        &AIR,
        Vec::new(),
        vec![directional(10.0, 20.0, 1_000.0)],
        None,
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 2.0, -10.0),
    );
    let mut segments = Vec::new();
    for t in [5_000.0f32, 20_000.0] {
        for elevation in [0.5f32, 2.0, 5.0] {
            let e = elevation.to_radians();
            segments.push(segment_probe::MarchSegment {
                origin: [0.0, 0.0, -50.0],
                t,
                dir: [0.0, e.sin(), -e.cos()],
                _pad: 0.0,
            });
        }
    }
    let input = upload(&segments, "segments");
    let out = readback::<[f32; 4]>(2 * segments.len() as u64, "segment in-scatter");
    let p = pipeline(&segment_probe::MODULE, "main");
    let mut roots = Vec::new();
    bed.accumulate(1, 0, &mut |list, f| {
        let root = upload(
            &[segment_probe::Root {
                set: f.lighting.light_set(),
                segments: input.gpu(),
                out: out.gpu(),
                count: segments.len() as u32,
                steps: MediaSettings::default().segment_steps,
                jitters: 64,
                fine_steps: 4096,
                _pad0: 0,
                _pad1: 0,
            }],
            "segment probe root",
        );
        list.barrier(Stages::ALL, Stages::COMPUTE, Hazards::empty());
        list.dispatch(&p, root.gpu(), [1, 1, 1]);
        roots.push(root);
    });
    let lum = |p: [f32; 4]| luminance([p[0], p[1], p[2]].map(f64::from));
    for (s, pair) in segments.iter().zip(out.as_slice().unwrap().chunks(2)) {
        let (march, fine) = (lum(pair[0]), lum(pair[1]));
        assert!(fine > 0.0);
        assert!(
            (march - fine).abs() < 0.05 * fine,
            "over {} m rising {:.3}: the march gives {march:.3}, the fine march {fine:.3}",
            s.t,
            s.dir[1]
        );
    }
    assert_clean();
}

/// White particles 0.4 m across facing the camera, opaque.
const WHITE_PARTICLES: ParticleLook = ParticleLook {
    albedo: [0.8; 3],
    emission: [0.0; 3],
    opacity: 1.0,
    anisotropy: 0.0,
};

/// Two particles 3 m apart over the floor under the sun and the sky, the right one in the
/// shadow of a white sphere 3 m toward the sun from it.
fn sun_and_shade() -> (Spec, [Vec3; 2]) {
    let (lit, shaded) = (Vec3::new(-1.5, 1.0, 0.0), Vec3::new(1.5, 1.0, 0.0));
    let blocker = shaded + SUN.direction_to_light * 3.0;
    let spec = Spec {
        copies: vec![at(FLOOR, Vec3::ZERO), at(WHITE_SPHERE, blocker)],
        lights: vec![Light::Directional(SUN)],
        environment: Some(SKY),
        eye: Vec3::new(0.0, 1.2, 6.0),
        target: Vec3::new(0.0, 1.0, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    (spec, [lit, shaded])
}

/// A particle in the shadow of a sphere is darker than one in the sun, lit by the froxels
/// inside their range and by its own shadow ray and the world cache beyond it.
#[test]
fn particles_in_shade_are_darker_than_in_the_sun() {
    let paths = Paths::new(&KernelSet::default(), ViewLighting::default());
    for near_range in [256.0, 2.0] {
        let (spec, points) = sun_and_shade();
        let mut bed = Bed::with(spec.clone());
        bed.set_near_range(near_range);
        let particles = points.map(|center| Particle { center, size: 0.2 });
        bed.set_particles(&particles, WHITE_PARTICLES, Opacity::Particle);
        let a = bed.accumulate(16, 5, &mut |list, f| paths.record(list, f));
        let [lit, shaded] = points.map(|p| luminance(a.around(pixel_of(&spec, p), 2)));
        assert!(
            lit > 0.0 && shaded < 0.6 * lit,
            "near_range {near_range}: in the sun {lit:.1}, in the shade {shaded:.1}"
        );
    }
    assert_clean();
}

/// An emissive opaque particle 40 m away in height fog under a uniform sky: what reaches the
/// eye from it is its emission through the fog's transmittance plus the sky's single
/// scattering over the segment in front of it, L (1 - T), not its emission pasted over the
/// fogged sky. The froxels' light resamples a few of the light tiles the scene draws each frame
/// by its frame count, and blends the result into a history that fills over 16 frames: the
/// frames before it has filled weigh single draws, so the comparison takes the frames after
/// them.
#[test]
fn particles_in_fog_take_the_fog_in_front_of_them() {
    let fog = Fog {
        density: 0.02,
        base_height: 0.0,
        falloff_height: 100.0,
    };
    let eye = Vec3::new(0.0, 1.0, 0.0);
    let target = Vec3::new(0.0, 1.0, -40.0);
    let emission = 2000.0f32;
    let (mut bed, _fog) = foggy(&fog, Vec::new(), Vec::new(), Some(SKY), eye, target);
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [emission; 3],
        opacity: 1.0,
        anisotropy: 0.0,
    };
    bed.set_particles(
        &[Particle {
            center: target,
            size: 1.0,
        }],
        look,
        Opacity::Particle,
    );
    let mut paths = fog_paths();
    paths.settings = ViewLighting::default();
    bed.accumulate(16, 3, &mut |list, f| paths.record(list, f));
    let a = bed.accumulate_on(16, 32, 3, &mut |list, f| paths.record(list, f));
    let got = luminance(a.around(pixel_of(&bed.spec, target), 2));
    let sigma = f64::from(fog.density) * (-f64::from(eye.y) / f64::from(fog.falloff_height)).exp();
    let transmittance = (-sigma * 40.0).exp();
    let sky = luminance(SKY.map(f64::from));
    let inscatter = sky * (1.0 - transmittance);
    let wanted = f64::from(emission) * transmittance + inscatter;
    assert!(
        (got - wanted).abs() <= 0.05 * wanted,
        "fogged particle {got:.1}, wanted {wanted:.1}: emission through the fog {:.1}, in-scatter {inscatter:.1}",
        f64::from(emission) * transmittance
    );
    assert_clean();
}

/// An emissive opaque particle 40 m away in height fog with nothing lit, the froxels ending at
/// 16 m: what reaches the eye is its emission through the fog's transmittance, the froxels'
/// to 16 m and the aerial-perspective LUT's past it.
#[test]
fn particles_past_the_froxels_take_the_aerial_transmittance() {
    let fog = Fog {
        density: 0.02,
        base_height: 0.0,
        falloff_height: 100.0,
    };
    let eye = Vec3::new(0.0, 1.0, 0.0);
    let target = Vec3::new(0.0, 1.0, -40.0);
    let emission = 2000.0f32;
    let (mut bed, _fog) = foggy(&fog, Vec::new(), Vec::new(), None, eye, target);
    bed.set_near_range(16.0);
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [emission; 3],
        opacity: 1.0,
        anisotropy: 0.0,
    };
    bed.set_particles(
        &[Particle {
            center: target,
            size: 1.0,
        }],
        look,
        Opacity::Particle,
    );
    let mut paths = fog_paths();
    paths.settings = ViewLighting::default();
    let a = bed.accumulate(4, 3, &mut |list, f| paths.record(list, f));
    let got = luminance(a.around(pixel_of(&bed.spec, target), 2));
    let sigma = f64::from(fog.density) * (-f64::from(eye.y) / f64::from(fog.falloff_height)).exp();
    let wanted = f64::from(emission) * (-sigma * 40.0).exp();
    assert!(
        (got - wanted).abs() <= 0.03 * wanted,
        "fogged particle {got:.1}, its emission through the fog {wanted:.1}"
    );
    assert_clean();
}

/// At a still camera a sunlit particle in haze does not flicker: from one frame to the next it
/// changes by under 1% (root mean square), the noise its froxels' blended light keeps, even while
/// its level still drifts slowly.
#[test]
fn particles_stay_steady_at_a_still_camera() {
    let (spec, [lit, _]) = sun_and_shade();
    let (mut bed, _fog) = foggy(
        &HAZE,
        spec.copies.clone(),
        spec.lights.clone(),
        spec.environment,
        spec.eye,
        spec.target,
    );
    bed.set_particles(
        &[Particle {
            center: lit,
            size: 0.2,
        }],
        WHITE_PARTICLES,
        Opacity::Particle,
    );
    let mut paths = fog_paths();
    paths.settings = ViewLighting::default();
    let mut frames = Vec::new();
    for k in 0..48 {
        let a = bed.follow(spec.eye, spec.target, k, &mut |list, f| {
            paths.record(list, f);
        });
        if k >= 32 {
            frames.push(luminance(a.around(pixel_of(&spec, lit), 2)));
        }
    }
    let mean = frames.iter().sum::<f64>() / frames.len() as f64;
    let steps = frames.windows(2).map(|w| (w[1] - w[0]) * (w[1] - w[0]));
    let change = (steps.sum::<f64>() / (frames.len() - 1) as f64).sqrt() / mean;
    assert!(
        change < 0.01,
        "frame to frame the particle changes by {:.2}% around {mean:.1}",
        100.0 * change
    );
    assert_clean();
}

/// Extinction of `fog` at height `y`, 1/m.
fn extinction(fog: &Fog, y: f32) -> f64 {
    f64::from(fog.density) * (-f64::from(y - fog.base_height) / f64::from(fog.falloff_height)).exp()
}

/// The mean luminance of the 8 x 8 block at the middle of the image over 32 frames, past 16 that
/// fill the froxels' history.
fn middle(bed: &mut Bed) -> f64 {
    let mut paths = fog_paths();
    // Froxels give a directional light they don't shadow no phase function.
    paths.settings = ViewLighting {
        media: MediaSettings {
            froxel_shadowed_lights: 2,
            ..MediaSettings::default()
        },
        ..ViewLighting::default()
    };
    bed.accumulate(16, 3, &mut |list, f| paths.record(list, f));
    let a = bed.accumulate_on(16, 32, 3, &mut |list, f| paths.record(list, f));
    let [w, h] = EXTENT;
    luminance(a.around(Vec2::new((w / 2) as f32, (h / 2) as f32), 4))
}

/// A mirror turned to send the view's middle along +x through haze under a sun to a black sphere
/// 600 m away, with an opaque black particle across that way 10 m or 300 m from the mirror: the
/// haze's in-scatter in front of the far particle passes it. The views' differences take the
/// eye's own segment and the mirror out: the in-scatter in front of the far particle over that of
/// the whole way, each less that in front of the near one, is the share of the way's in-scatter
/// a CPU integral gives.
#[test]
fn the_in_scatter_in_front_of_a_particle_passes_it() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let mirror = Vec3::new(0.0, 2.0, -4.0);
    let (near, far, wall) = (10.0f32, 300.0f32, 600.0f32);
    let view = |particle: Option<(f32, f32)>| {
        let copies = vec![
            Item {
                model: MIRROR,
                linear: Mat3::from_rotation_y(std::f32::consts::FRAC_PI_4),
                at: mirror,
            },
            Item {
                model: BLACK_SPHERE,
                linear: Mat3::from_diagonal(Vec3::splat(100.0)),
                at: mirror + Vec3::new(wall + 100.0, 0.0, 0.0),
            },
        ];
        // A sun with no x component: nothing shadows the way.
        let sun = vec![directional(30.0, 180.0, 1_000.0)];
        let (mut bed, _fog) = foggy(&HAZE, copies, sun, None, eye, target);
        if let Some((distance, size)) = particle {
            let black = ParticleLook {
                albedo: [0.0; 3],
                emission: [0.0; 3],
                opacity: 1.0,
                anisotropy: 0.0,
            };
            let center = mirror + Vec3::new(distance, 0.0, 0.0);
            bed.set_particles(&[Particle { center, size }], black, Opacity::Particle);
        }
        middle(&mut bed)
    };
    let open = view(None);
    let covered_near = view(Some((near, 5.0)));
    let covered_far = view(Some((far, 50.0)));
    let sigma = extinction(&HAZE, mirror.y);
    let through = |d: f32| (-sigma * f64::from(d)).exp();
    let wanted = (through(near) - through(far)) / (through(near) - through(wall));
    let got = (covered_far - covered_near) / (open - covered_near);
    assert!(
        open > 1.05 * covered_near,
        "the way's in-scatter {open:.3} hardly shows over {covered_near:.3}"
    );
    assert!(
        (got - wanted).abs() < 0.02 * wanted,
        "in-scatter in front of the particle over the way's {got:.4}, a CPU integral's {wanted:.4}"
    );
    assert_clean();
}

/// The in-scatter of haze over three `ways` in m at 2 m height, in front of what the view's middle
/// sees past `what`, grows with the way as a CPU integral says, each less that of the shortest way.
/// The froxels reach to `near_range`. `scene` gives a way's copies and its suns, which nothing
/// shadows the way from.
fn assert_in_scatter_grows(
    what: &str,
    near_range: f32,
    ways: [f32; 3],
    scene: &dyn Fn(f32) -> (Vec<Item>, Vec<Light>),
) {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let [short, mid, long] = ways.map(|way| {
        let (copies, suns) = scene(way);
        let (mut bed, _fog) = foggy(&HAZE, copies, suns, None, eye, target);
        bed.set_near_range(near_range);
        middle(&mut bed)
    });
    assert!(
        mid > 1.02 * short,
        "past {what}, froxels to {near_range} m, the in-scatter of {} m {mid:.4} hardly shows over that of {} m {short:.4}",
        ways[1],
        ways[0]
    );
    let sigma = extinction(&HAZE, eye.y);
    let [near, middle, far] = ways.map(|way| (-sigma * f64::from(way)).exp());
    let wanted = (near - far) / (near - middle);
    let got = (long - short) / (mid - short);
    assert!(
        (got - wanted).abs() < 0.02 * wanted,
        "in-scatter of {} m over that of {} m past {what}, froxels to {near_range} m, {got:.3}, a CPU integral's {wanted:.3}",
        ways[2],
        ways[1]
    );
    assert_clean();
}

/// A mirror 4 m in front of the eye that sends the view's middle along +x, and a black sphere of
/// `radius` that it reflects `way` m away.
fn mirrored_sphere(way: f32, radius: f32) -> Vec<Item> {
    let mirror = Vec3::new(0.0, 2.0, -4.0);
    vec![
        Item {
            model: MIRROR,
            linear: Mat3::from_rotation_y(std::f32::consts::FRAC_PI_4),
            at: mirror,
        },
        Item {
            model: BLACK_SPHERE,
            linear: Mat3::from_diagonal(Vec3::splat(radius)),
            at: mirror + Vec3::new(way + radius, 0.0, 0.0),
        },
    ]
}

/// A mirror in haze under two suns shows the haze's in-scatter in front of a black sphere 2.5, 10 and
/// 60 m away, in the froxels and past them. The haze takes under 1% of the light over the first way.
#[test]
fn a_mirror_shows_the_in_scatter_in_front_of_what_it_reflects() {
    for near_range in [256.0, 2.0] {
        assert_in_scatter_grows("the mirror", near_range, [2.5, 10.0, 60.0], &|way| {
            let suns = vec![
                directional(30.0, 180.0, 1_000.0),
                directional(60.0, 180.0, 800.0),
            ];
            (mirrored_sphere(way, 0.2 * way), suns)
        });
    }
}

/// Dense fog in a mirror under a wide roof stays dark where its way leaves the view, and where it
/// passes behind a sphere the camera sees, though no froxel there is lit. So it does where glass
/// of the roof's own model lies under it.
#[test]
fn fog_in_a_mirror_under_a_roof_takes_no_sun() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let roof = |model| Item {
        model,
        linear: Mat3::from_diagonal(Vec3::new(200.0, 0.5, 200.0)),
        at: Vec3::new(0.0, 10.0, 0.0),
    };
    let screen = Item {
        model: BLACK_SPHERE,
        linear: Mat3::from_diagonal(Vec3::splat(0.5)),
        at: Vec3::new(0.9, 2.0, -2.0),
    };
    for (what, way, before, roof) in [
        ("out of the view", 40.0, None, roof(BLACK_SPHERE)),
        ("behind a sphere", 2.5, Some(screen), roof(BLACK_SPHERE)),
        ("under glass", 40.0, None, roof(GLAZED_CEILING)),
    ] {
        let [open, roofed] = [None, Some(roof)].map(|roof| {
            let mut copies = mirrored_sphere(way, 1.0);
            copies.extend(before);
            copies.extend(roof);
            let sun = vec![directional(30.0, 180.0, 1_000.0)];
            let (mut bed, _fog) = foggy(&DENSE, copies, sun, None, eye, target);
            middle(&mut bed)
        });
        assert!(
            roofed < 0.02 * open,
            "{what} the fog under the roof is {roofed:.4}, in the open {open:.4}"
        );
    }
    assert_clean();
}

/// The view's middle through a clear glass slab, faces 1 m apart across the view, in haze under a
/// sun to a black sphere 2, 20 and 60 m behind it: rays leaving the glass take the haze's
/// in-scatter on their way.
#[test]
fn rays_leaving_glass_take_the_in_scatter_behind_it() {
    let glass = Vec3::new(0.0, 2.0, -4.0);
    assert_in_scatter_grows("the glass", 256.0, [2.0, 20.0, 60.0], &|way| {
        let copies = vec![
            Item {
                model: GLASS_SLAB,
                linear: Mat3::from_diagonal(Vec3::new(1.0, 4.0, 1.0)),
                at: glass,
            },
            Item {
                model: BLACK_SPHERE,
                linear: Mat3::from_diagonal(Vec3::splat(10.0)),
                at: glass - Vec3::new(0.0, 0.0, 0.5 + way + 10.0),
            },
        ];
        (copies, vec![directional(30.0, 90.0, 1_000.0)])
    });
}

/// Mean of each channel of each 8 x 8 block.
fn block_rgb(a: &Accumulated) -> Vec<[f64; 3]> {
    let [w, h] = EXTENT;
    let mut out = Vec::new();
    for by in 0..h / 8 {
        for bx in 0..w / 8 {
            let mut sum = [0.0; 3];
            for y in by * 8..by * 8 + 8 {
                for x in bx * 8..bx * 8 + 8 {
                    let p = a.mean[(y * w + x) as usize];
                    for c in 0..3 {
                        sum[c] += f64::from(p[c]) / 64.0;
                    }
                }
            }
            out.push(sum);
        }
    }
    out
}

/// The worst and the mean error of any channel of any block against `reference`.
fn block_rgb_errors(a: &Accumulated, reference: &Accumulated) -> (f64, f64) {
    let mut worst = 0.0f64;
    let (mut sum, mut n) = (0.0, 0.0);
    for (a, r) in block_rgb(a).iter().zip(&block_rgb(reference)) {
        for c in 0..3 {
            let e = (a[c] - r[c]).abs() / r[c].max(1e-9);
            worst = worst.max(e);
            sum += e;
            n += 1.0;
        }
    }
    (worst, sum / n)
}

/// `lighting` with `medium` holding the eye, through the froxels or as the reference's distance
/// samples, in both of which a single scatter lights the water.
fn water_view(medium: Option<MaterialId>, reference: bool) -> ViewLighting {
    ViewLighting {
        camera_medium: medium,
        max_bounces: 0,
        reference: reference.then(ReferenceSettings::default),
        ..ViewLighting::default()
    }
}

/// Turbid water around the origin, top at 4 m, and `more`, lit by `lights`; no fog above it.
fn turbid_lit(
    lights: Vec<Light>,
    eye: Vec3,
    target: Vec3,
    more: Vec<Item>,
) -> (Bed, Allocation<FogGpu>, MaterialId) {
    let mut copies = vec![at(TURBID_WATER, Vec3::ZERO)];
    copies.extend(more);
    let (bed, fog) = foggy(&CLEAR, copies, lights, None, eye, target);
    let water = bed.material(TURBID_WATER);
    (bed, fog, water)
}

/// [`turbid_lit`] under a high sun.
fn turbid(eye: Vec3, target: Vec3, more: Vec<Item>) -> (Bed, Allocation<FogGpu>, MaterialId) {
    let sun = vec![directional(60.0, 30.0, 1_000.0)];
    turbid_lit(sun, eye, target, more)
}

fn assert_matches(what: &str, a: &Accumulated, reference: &Accumulated, tolerance: f64) {
    let (worst, mean) = block_rgb_errors(a, reference);
    assert!(
        worst < tolerance,
        "{what}: a block is {worst:.3} off the reference (mean {mean:.3})"
    );
}

/// The eye 3 m below the surface of turbid water over a floor, looking along it under a high sun:
/// in-scatter whose color changes with the light's depth, the floor seen through chromatic
/// absorption and the surface from below, all per channel. The froxels hold the whole camera
/// segment, and the scene's medium none of it.
#[test]
fn an_underwater_view_matches_the_reference() {
    let (mut bed, _fog, water) = turbid(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -10.0),
        vec![at(FLOOR, Vec3::new(0.0, -4.0, 0.0))],
    );
    let lit = shown(&mut bed, water_view(Some(water), false), 32);
    let stats = bed.view().media_stats(bed.last_frame()).unwrap();
    assert_eq!(stats.eye_columns, EXTENT[0] / 8 * (EXTENT[1] / 8));
    let reference = shown(&mut bed, water_view(Some(water), true), 768);
    assert_matches("under water", &lit, &reference, 0.05);
    let blocks = block_rgb(&lit);
    let [r, g, b] = blocks[blocks.len() / 2];
    assert!(b > g && g > r, "the water's color {r:.3} {g:.3} {b:.3}");
    assert_clean();
}

/// The view of [`an_underwater_view_matches_the_reference`] with the light the water scatters many
/// times, which is most of what the eye sees there: in front of the floor, which sends light back
/// into it, and of the sky.
#[test]
fn turbid_water_shows_the_light_it_scatters_many_times() {
    let (mut bed, _fog, water) = turbid(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -10.0),
        vec![at(FLOOR, Vec3::new(0.0, -4.0, 0.0))],
    );
    let bounced = |max_bounces, reference| ViewLighting {
        max_bounces,
        ..water_view(Some(water), reference)
    };
    let once = mean_luminance(&shown(&mut bed, bounced(0, false), 32));
    // The cells fill as each takes the light of the others.
    let mut paths = fog_paths();
    paths.settings = bounced(3, false);
    bed.accumulate(256, 3, &mut |list, f| paths.record(list, f));
    let lit = bed.accumulate_on(256, 64, 3, &mut |list, f| paths.record(list, f));
    drop(paths);
    // At its most scattered color the water keeps under a hundredth of the light past as many.
    let reference = shown(&mut bed, bounced(12, true), 128);
    let wanted = mean_luminance(&reference);
    assert!(
        wanted > 1.5 * once,
        "light scattered many times hardly shows: {wanted:.4} over {once:.4} for once"
    );
    let brightness = mean_luminance(&lit) / wanted;
    assert!(
        (brightness - 1.0).abs() < 0.04,
        "the water shows {brightness:.3} of its light"
    );
    assert_matches("many times", &lit, &reference, 0.1);
    assert_clean();
}

/// A sphere light in turbid water beside the view, with no surface between it and the froxels it
/// lights: what reaches them crosses the water they lie in, so the view's mean luminance matches
/// the reference's.
#[test]
fn a_light_in_the_water_lights_it_through_the_water() {
    let light = Light::Sphere {
        position: DVec3::new(4.0, 0.0, 1.0),
        radius: 0.1,
        intensity: Vec3::splat(2000.0),
        shaping: None,
        shadows: true,
    };
    let (mut bed, _fog, water) = turbid_lit(
        vec![light],
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -10.0),
        vec![at(FLOOR, Vec3::new(0.0, -4.0, 0.0))],
    );
    let lit = mean_luminance(&shown(&mut bed, water_view(Some(water), false), 64));
    let reference = mean_luminance(&shown(&mut bed, water_view(Some(water), true), 768));
    assert!(
        (lit - reference).abs() < 0.05 * reference,
        "the froxels' view is {lit:.4}, the reference's {reference:.4}"
    );
    assert_clean();
}

/// A sphere light in turbid water behind and beside the view, a sphere between it and the froxels
/// out of the view's sight: from a light surfaces cast no shadow from, the froxels' view matches
/// the reference's and the view without the sphere, the water's depth along the way kept; from
/// one with shadows, the sphere darkens it.
#[test]
fn a_light_without_shadows_lights_the_water_past_a_sphere() {
    let light = |shadows| Light::Sphere {
        position: DVec3::new(4.0, 0.0, 3.0),
        radius: 0.1,
        intensity: Vec3::splat(2000.0),
        shaping: None,
        shadows,
    };
    let view = |shadows, occluded: bool, reference: bool| {
        let mut more = vec![at(FLOOR, Vec3::new(0.0, -4.0, 0.0))];
        if occluded {
            more.push(Item {
                model: WHITE_SPHERE,
                linear: Mat3::from_diagonal(Vec3::splat(1.2)),
                at: Vec3::new(2.0, 0.0, 1.5),
            });
        }
        let (mut bed, _fog, water) = turbid_lit(
            vec![light(shadows)],
            Vec3::new(0.0, 1.0, 0.0),
            Vec3::new(0.0, 0.0, -10.0),
            more,
        );
        let frames = if reference { 768 } else { 64 };
        mean_luminance(&shown(&mut bed, water_view(Some(water), reference), frames))
    };
    let froxels = view(false, true, false);
    let reference = view(false, true, true);
    assert!(
        (froxels - reference).abs() < 0.05 * reference,
        "the froxels' view is {froxels:.4}, the reference's {reference:.4}"
    );
    let open = view(false, false, false);
    assert!(
        (froxels - open).abs() < 0.05 * open,
        "past the sphere {froxels:.4}, without it {open:.4}"
    );
    let shadowed = view(true, true, false);
    assert!(
        shadowed < 0.9 * open,
        "from a light with shadows {shadowed:.4}, without the sphere {open:.4}"
    );
    assert_clean();
}

/// The same view with the froxels ending 8 m out: slices stop before the far wall and the floor,
/// and the rest of the segment goes on through the same water.
#[test]
fn the_interior_goes_on_past_the_froxels() {
    let (mut bed, _fog, water) = turbid(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -10.0),
        Vec::new(),
    );
    bed.set_near_range(8.0);
    let lit = shown(&mut bed, water_view(Some(water), false), 32);
    let reference = shown(&mut bed, water_view(Some(water), true), 768);
    assert_matches("past the froxels", &lit, &reference, 0.05);
    assert_clean();
}

/// Slats over the water and a view across them: shafts below the surface, against the reference
/// and darker on average than open water.
#[test]
fn shafts_below_a_surface_match_the_reference() {
    let eye = Vec3::new(0.0, 1.0, 0.0);
    let target = Vec3::new(10.0, 1.5, 0.0);
    let slats = vec![at(CANOPY, Vec3::new(0.0, 6.0, 0.0))];
    let (mut bed, _fog, water) = turbid(eye, target, slats);
    bed.spec.fov_y = 0.1;
    let lit = shown(&mut bed, water_view(Some(water), false), 64);
    let reference = shown(&mut bed, water_view(Some(water), true), 768);
    assert_matches("shafts", &lit, &reference, 0.05);
    let (mut open, _fog, water) = turbid(eye, target, Vec::new());
    open.spec.fov_y = 0.1;
    let open = shown(&mut open, water_view(Some(water), false), 32);
    let (under, outside) = (mean_luminance(&lit), mean_luminance(&open));
    assert!(
        under < 0.8 * outside,
        "under the slats {under:.3}, in open water {outside:.3}"
    );
    assert_clean();
}

/// The single scattering CPU integral of the froxels' in-scatter that `spec`'s camera sees through
/// pixel (`x`, `y`) from inside turbid water whose box (half extents 20 x 4 x 20 m around the
/// origin) has a flat top at 4 m of IOR [`POOL_IOR`]: `light` gives the irradiance across its beam
/// that reaches a point `depth` m under the surface along the beam's cosine there below, and the
/// in-scatter takes the water's isotropic scattering of it over the water from the eye to the box,
/// per Rec.2020 channel.
fn water_inscatter(spec: &Spec, x: f64, y: f64, light: &dyn Fn(DVec3) -> (f64, f64)) -> [f64; 3] {
    let [w, h] = EXTENT.map(f64::from);
    let tan = (0.5 * f64::from(spec.fov_y)).tan();
    let ndc = [2.0 * x / w - 1.0, 1.0 - 2.0 * y / h];
    let q = Vec3::new((ndc[0] * tan * w / h) as f32, (ndc[1] * tan) as f32, -1.0);
    let dir = (look(spec.eye, spec.target) * q).normalize().as_dvec3();
    let eye = spec.eye.as_dvec3();
    let half = DVec3::new(20.0, 4.0, 20.0);
    let exit = (0..3)
        .map(|a| (half[a] * dir[a].signum() - eye[a]) / dir[a])
        .fold(f64::INFINITY, f64::min);
    let sigma_t = rec2020(TURBID_SIGMA_T.map(|s| (-s).exp())).map(|c| -f64::from(c).ln());
    let sigma_s = rec2020(TURBID_SIGMA_S).map(f64::from);
    let steps = 4000;
    let dt = exit / f64::from(steps);
    let mut sum = [0.0; 3];
    for k in 0..steps {
        let t = (f64::from(k) + 0.5) * dt;
        let p = eye + dir * t;
        let (e, cos) = light(p);
        let leg = (half.y - p.y) / cos;
        for c in 0..3 {
            sum[c] += sigma_s[c] / (4.0 * std::f64::consts::PI)
                * e
                * (-sigma_t[c] * (leg + t)).exp()
                * dt;
        }
    }
    sum
}

/// Turbid water under a rough surface (roughness 0.05) with the eye in it, looking along it under a
/// low sun, then a point light 1.5 m over the surface 5 m to the side, then one 0.3 m over it 8 m
/// to the side, whose light meets the surface at about 86 degrees and leaves it under the water
/// within a degree of the critical angle: the froxels take each light's chain through the surface
/// by manifold walks, so each 8 x 8 block's in-scatter matches the single scattering CPU integral
/// of the light refracted at the flat surface, per channel, within 5%. Straight shadow rays would
/// take the sun past the surface unbent, along a slant 1.7 times as long through the water and
/// without the beam's widening there, and the lamp's light along the straight line, at the angle
/// it meets the surface at there and by the paraxial scale of its apparent depth. Last, the first
/// lamp with dark slats 0.1 m under the surface across every straight way from the view's middle
/// to the lamp: the walks' seeds find the chains between the slats, which take the light where no
/// slat shades their leg under the surface, and the view's in-scatter summed over its blocks
/// matches the CPU integral's, which takes the chains' shade.
#[test]
fn froxels_under_a_rough_surface_take_the_light_their_walks_bend() {
    let n = POOL_IOR;
    let eye = Vec3::new(0.0, 1.0, 0.0);
    let target = Vec3::new(10.0, 1.0, 0.0);
    let (elevation, illuminance) = (25.0f64, 1_000.0f64);
    let (lamp, grazing) = (DVec3::new(6.0, 5.5, 5.0), DVec3::new(6.0, 4.3, 8.0));
    let intensity = 20_000.0f64;
    let sun_light = directional(elevation as f32, 0.0, illuminance as f32);
    let point = |position: DVec3| Light::Point {
        position,
        intensity: Vec3::splat(intensity as f32),
        shaping: None,
        shadows: true,
    };
    let top = 4.0;
    // The sun's beam below a flat surface: Fresnel's transmittance, and its width over the
    // surface's widened from the cosine above to the one below.
    let sun = |_: DVec3| {
        let c = elevation.to_radians().sin();
        let below = (1.0 - (1.0 - c * c) / (n * n)).sqrt();
        (illuminance * (1.0 - fresnel(n, c)) * c / below, below)
    };
    // The lamp's beam to a point under the surface: the chain whose angles above and below keep
    // Snell's law and whose legs reach the point, and the solid angle its beam leaves the lamp in
    // over the area across it at the point.
    let lamp_light = |lamp: DVec3, p: DVec3| {
        let (h1, h2) = (lamp.y - top, top - p.y);
        let r = DVec3::new(p.x - lamp.x, 0.0, p.z - lamp.z).length();
        let reach = |a: f64| {
            let b = (a.sin() / n).asin();
            h1 * a.tan() + h2 * b.tan()
        };
        let (mut lo, mut hi) = (0.0, 0.5 * std::f64::consts::PI - 1e-9);
        // Halving the span 64 times leaves it under a double's rounding of the angle.
        for _ in 0..64 {
            let mid = 0.5 * (lo + hi);
            if reach(mid) < r { lo = mid } else { hi = mid }
        }
        let a = 0.5 * (lo + hi);
        let b = (a.sin() / n).asin();
        let spread = h1 / a.cos().powi(2) + h2 / b.cos().powi(2) * a.cos() / (n * b.cos());
        // Toward the lamp, sin a / r -> 1 / (h1 + h2 / n), the paraxial limit.
        let across = if r > 1e-9 {
            a.sin() / r
        } else {
            1.0 / (h1 + h2 / n)
        };
        (
            intensity * (1.0 - fresnel(n, a.cos())) * across / (spread * b.cos()),
            b.cos(),
        )
    };
    let near = |p: DVec3| lamp_light(lamp, p);
    let low = |p: DVec3| lamp_light(grazing, p);
    // The canopy turned so its slats run along x, 1 m wide across z with 1 m gaps, one on z in
    // [0.5, 1.5]: the straight ways from the view's middle cross their height at z = 3.22, on a
    // slat, and the chains between 1.1 and 2.5.
    let slat_height = top - 0.1;
    let slats = Item {
        model: CANOPY,
        linear: Mat3::from_rotation_y(std::f32::consts::FRAC_PI_2),
        at: Vec3::new(0.0, slat_height as f32, -0.5),
    };
    let slatted = |p: DVec3| {
        let (e, below) = lamp_light(lamp, p);
        let toward = DVec3::new(lamp.x - p.x, 0.0, lamp.z - p.z).normalize_or_zero();
        let z = p.z + toward.z * (slat_height - p.y) * (1.0 - below * below).sqrt() / below;
        let shaded = (z + 1.5).rem_euclid(2.0) < 1.0;
        (if shaded { 0.0 } else { e }, below)
    };
    // The grazing lamp's light comes in rare bright walks: 64 frames often leave some block more than
    // 5% off, and over 1024 the worst one is 4% off, among the farthest froxels.
    for (name, light, frames, reach, more) in [
        (
            "sun",
            sun_light,
            64,
            &sun as &dyn Fn(DVec3) -> (f64, f64),
            None,
        ),
        ("lamp", point(lamp), 64, &near, None),
        ("grazing lamp", point(grazing), 1024, &low, None),
        ("lamp past slats", point(lamp), 64, &slatted, Some(slats)),
    ] {
        let blockwise = more.is_none();
        let copies = [
            vec![at(ROUGH_TURBID_WATER, Vec3::ZERO)],
            more.into_iter().collect(),
        ]
        .concat();
        let (mut bed, _fog) = foggy(&CLEAR, copies, vec![light], None, eye, target);
        bed.spec.fov_y = 0.3;
        let water = bed.material(ROUGH_TURBID_WATER);
        let view = ViewLighting {
            debug_view: LightingDebugView::Media,
            ..water_view(Some(water), false)
        };
        let mut paths = fog_paths();
        paths.settings = view;
        bed.accumulate(16, 3, &mut |list, f| paths.record(list, f));
        let lit = bed.accumulate_on(16, frames, 3, &mut |list, f| paths.record(list, f));
        let stats = bed.view().media_stats(bed.last_frame()).unwrap();
        assert!(stats.froxel_walks > 0, "{name}: no froxel walked");
        let w = EXTENT[0];
        let mut worst = (0.0f64, [0.0; 3], [0.0; 3], 0);
        let mut sums = [[0.0f64; 3]; 2];
        for (b, got) in block_rgb(&lit).iter().enumerate() {
            let (bx, by) = (b as u32 % (w / 8), b as u32 / (w / 8));
            // The block's mean by the midpoints of its quarters: the in-scatter changes smoothly
            // across a block.
            let mut wanted = [0.0; 3];
            for y in 0..2 {
                for x in 0..2 {
                    let px = f64::from(bx * 8 + 4 * x) + 2.0;
                    let py = f64::from(by * 8 + 4 * y) + 2.0;
                    let l = water_inscatter(&bed.spec, px, py, reach);
                    for c in 0..3 {
                        wanted[c] += l[c] / 4.0;
                    }
                }
            }
            for c in 0..3 {
                sums[0][c] += got[c];
                sums[1][c] += wanted[c];
            }
            for c in 0..3 {
                let e = (got[c] - wanted[c]).abs() / wanted[c];
                if e > worst.0 {
                    worst = (e, *got, wanted, b);
                }
            }
        }
        // The slats' shade has edges finer than the froxels, which blur it across blocks: the
        // view's whole in-scatter holds.
        if !blockwise {
            for c in 0..3 {
                let e = (sums[0][c] - sums[1][c]).abs() / sums[1][c];
                assert!(
                    e < 0.05,
                    "{name}: in-scatter summed over the view {:.2} in channel {c}, the CPU integral's {:.2}, {e:.3} off",
                    sums[0][c],
                    sums[1][c]
                );
            }
            continue;
        }
        assert!(
            worst.0 < 0.05,
            "{name}: block {} in-scatter {:?} against the CPU integral's {:?}, {:.3} off",
            worst.3,
            worst.1,
            worst.2,
            worst.0
        );
    }
    assert_clean();
}

/// Refracts unit `d` through a surface of normal `n` (either way) into a medium `eta` times as dense
/// as the one it leaves, with the incidence cosine before and the refraction cosine after.
fn refract(d: DVec3, n: DVec3, eta: f64) -> (DVec3, f64, f64) {
    let n = if d.dot(n) > 0.0 { -n } else { n };
    let c = -d.dot(n);
    let t = (1.0 - (1.0 - c * c) / (eta * eta)).sqrt();
    ((d / eta + n * (c / eta - t)).normalize(), c, t)
}

/// A clear upright glass prism in haze under a sun whose light crosses two of its sides at their
/// least deviation, seen from beside the beam it bends 37 degrees off the sun's way, which no
/// froxel's straight way to the sun crosses glass along: only the froxels' seeded walks find its
/// chains, which they then recall, and the seeds run in a frame by a chance that follows how often
/// chains took light of late, with each chain they take weighed by its reciprocal and by the count
/// of seeds it takes to find it again. The view's in-scatter over
/// that of the same view without the prism, less 1, is the beams' share: for each pair of sides
/// the sun's light crosses, the CPU's beam irradiance over the sun's (Fresnel's transmittance at
/// both and the beam's widths) times the share of the haze's in-scatter along each pixel's ray
/// that lies in that beam, summed over the view, within 4%: the froxels, which sample the beam at a
/// point each and blend across the slices of its sharp edges, read a few percent under the
/// integral even given the exact beam at their points. The froxels weigh the beams by the sun's
/// own direction, so the haze's phase function and its transmittance toward the light leave the
/// ratio alone.
#[test]
fn froxels_beside_a_prism_take_its_beam_by_their_seeds() {
    let n = 1.5;
    let height = 4.0f64;
    let corners = prism_corners().map(Vec3::as_dvec3);
    // The sides, each from corner i to the next, with their outward normals; the sun meets the
    // first (corners 0, 1) at the least deviation toward the last (2, 0).
    let faces = [0, 1, 2].map(|i| {
        let (p, q) = (corners[i], corners[(i + 1) % 3]);
        let normal = DVec3::Y.cross(q - p).normalize();
        let mid = 0.5 * (p + q);
        (
            p,
            q,
            if normal.dot(mid) < 0.0 {
                -normal
            } else {
                normal
            },
        )
    });
    // At the least deviation the ray inside runs along +x, parallel to the base.
    let half = ((60.0f64.to_radians() * 0.5).sin() * n).asin() - 30.0f64.to_radians();
    let elevation = 20.0f64.to_radians();
    let sun_way = DVec3::new(
        elevation.cos() * half.cos(),
        -elevation.sin(),
        elevation.cos() * half.sin(),
    );
    // Each beam through a side the sun lights and another it leaves by without total internal
    // reflection: the ways in and out and its irradiance over the sun's.
    let mut beams = Vec::new();
    for (i, entry) in faces.iter().enumerate() {
        if sun_way.dot(entry.2) >= 0.0 {
            continue;
        }
        let (inside, c1, c2) = refract(sun_way, entry.2, n);
        for (j, exit) in faces.iter().enumerate() {
            if j == i || inside.dot(exit.2) <= 0.0 {
                continue;
            }
            let (out, c3, c4) = refract(inside, exit.2, 1.0 / n);
            if out.is_nan() {
                continue;
            }
            let share = (1.0 - fresnel(n, c1)) * (1.0 - fresnel(n, c4)) * c1 * c3 / (c2 * c4);
            beams.push((*entry, inside, *exit, out, share));
        }
    }
    // Back along a way from `p` to a side, within it.
    let within = |p: DVec3, way: DVec3, f: (DVec3, DVec3, DVec3)| {
        let t = (p - f.0).dot(f.2) / way.dot(f.2);
        let q = p - way * t;
        let along = (q - f.0).dot(f.1 - f.0) / (f.1 - f.0).length_squared();
        (t > 0.0 && (0.0..=1.0).contains(&along) && q.y.abs() <= height).then_some(q)
    };
    // The beams' irradiance at `p` over the sun's: back to the side a beam leaves by, then inside
    // back to the one it entered by, with nothing else of the prism between.
    let in_beams = |p: DVec3| {
        beams
            .iter()
            .filter(|(entry, inside, exit, out, _)| {
                within(p, *out, *exit)
                    .and_then(|q| within(q, *inside, *entry))
                    .is_some()
            })
            .map(|b| b.4)
            .sum::<f64>()
    };
    let sun = Light::Directional(DirectionalLight {
        direction_to_light: (-sun_way).as_vec3(),
        illuminance: Vec3::splat(1_000.0),
        angular_radius: 4.65e-3,
        disc: DiscProfile::Uniform,
    });
    let eye = Vec3::new(4.0, 0.0, -6.0);
    let target = Vec3::new(4.0, 0.0, 0.0);
    // A black backdrop whose near face lies at z = 0 in front of the eye.
    let backdrop = Item {
        model: BLACK_SPHERE,
        linear: Mat3::from_diagonal(Vec3::splat(10.0)),
        at: Vec3::new(4.0, 0.0, 10.0),
    };
    let prism = Item {
        model: CLEAR_PRISM,
        linear: Mat3::from_diagonal(Vec3::new(
            1.0,
            (height / f64::from(PRISM_HALF_HEIGHT)) as f32,
            1.0,
        )),
        at: Vec3::ZERO,
    };
    let fog = Fog {
        density: 0.02,
        base_height: 0.0,
        falloff_height: 100.0,
    };
    let render = |copies: Vec<Item>| {
        let (mut bed, _fog) = foggy(&fog, copies, vec![sun], None, eye, target);
        bed.spec.fov_y = 0.3;
        let mut paths = fog_paths();
        paths.settings = settings(false, MediaSettings::default());
        bed.accumulate(64, 3, &mut |list, f| paths.record(list, f));
        let a = bed.accumulate_on(64, 256, 3, &mut |list, f| paths.record(list, f));
        (a, bed.spec.clone())
    };
    let (with, spec) = render(vec![backdrop, prism]);
    let (without, _) = render(vec![backdrop]);
    let total = |a: &Accumulated| {
        a.mean
            .iter()
            .map(|p| luminance([p[0], p[1], p[2]].map(f64::from)))
            .sum::<f64>()
    };
    let got = total(&with) / total(&without) - 1.0;
    // The CPU's share of each pixel's in-scatter that lies in the beam, by the haze's extinction
    // along the ray; the view's rays all reach the backdrop at a like distance.
    let [w, h] = EXTENT.map(f64::from);
    let tan = (0.5 * f64::from(spec.fov_y)).tan();
    let sigma = f64::from(fog.density);
    let center = backdrop.at.as_dvec3();
    let (mut lit, mut all) = (0.0, 0.0);
    for y in 0..EXTENT[1] {
        for x in 0..EXTENT[0] {
            let ndc = [
                2.0 * (f64::from(x) + 0.5) / w - 1.0,
                1.0 - 2.0 * (f64::from(y) + 0.5) / h,
            ];
            let q = Vec3::new((ndc[0] * tan * w / h) as f32, (ndc[1] * tan) as f32, -1.0);
            let dir = (look(spec.eye, spec.target) * q).normalize().as_dvec3();
            let from = spec.eye.as_dvec3();
            let to = from - center;
            let (bq, cq) = (to.dot(dir), to.length_squared() - 100.0);
            let end = -bq - (bq * bq - cq).sqrt();
            let steps = 2000;
            let dt = end / f64::from(steps);
            for k in 0..steps {
                let t = (f64::from(k) + 0.5) * dt;
                let weight = (-sigma * t).exp() * dt;
                all += weight;
                lit += weight * in_beams(from + dir * t);
            }
        }
    }
    let wanted = lit / all;
    assert!(
        wanted > 0.02,
        "the beam crosses too little of the view: its share {wanted:.4}"
    );
    assert!(
        (got - wanted).abs() < 0.04 * wanted,
        "the prism's beam adds {got:.4} of the view's in-scatter, the CPU's {wanted:.4}"
    );
    assert_clean();
}

/// A surface through the near plane, with the eye on either side of it: pixels with the near-plane
/// point in the water take the water's in-scatter, the others none, with nothing crossing the
/// waterline. A view that names no medium gets its volumes from the columns' count.
#[test]
fn a_waterline_at_the_near_plane_is_clean() {
    let level = 4.0;
    for (above, medium) in [(-0.004, true), (0.004, false)] {
        let eye = Vec3::new(0.0, level + above, 0.0);
        let (mut bed, _fog, water) = turbid(eye, eye + Vec3::new(0.0, 0.0, -10.0), Vec::new());
        let medium = medium.then_some(water);
        let inscatter_only = |reference: bool| ViewLighting {
            debug_view: if reference {
                LightingDebugView::None
            } else {
                LightingDebugView::Media
            },
            ..water_view(medium, reference)
        };
        let lit = shown(&mut bed, inscatter_only(false), 32);
        let stats = bed.view().media_stats(bed.last_frame()).unwrap();
        assert!(stats.eye_columns > 0, "{above}: no column in the water");
        let shown_full = shown(&mut bed, water_view(medium, false), 32);
        let reference = shown(&mut bed, inscatter_only(true), 512);
        // Rows from the top: the near-plane point sits 0.05 x tan(angle) above the eye's height.
        let [w, h] = EXTENT;
        let tan = (0.4f32).tan();
        let line = (0.5 * h as f32 * (1.0 + above / (NEAR * tan))).round() as u32;
        let row = |a: &Accumulated, y: u32| {
            let rgb = (0..w).map(|x| a.mean[(y * w + x) as usize]);
            rgb.map(|p| luminance([p[0], p[1], p[2]].map(f64::from)))
                .sum::<f64>()
                / f64::from(w)
        };
        let below = row(&lit, line + 3);
        assert!(below > 0.0, "{above}: nothing below the waterline");
        for y in 0..line.saturating_sub(1) {
            let air = row(&lit, y);
            assert!(
                air < 1e-3 * below,
                "{above}: row {y} above the waterline at {line} takes {air:.4}, below it {below:.4}"
            );
        }
        for y in line + 3..h - 3 {
            let (a, r) = (row(&shown_full, y), row(&reference, y));
            assert!(
                (a - r).abs() < 0.08 * r,
                "{above}: row {y}, waterline {line}: {a:.3} against the reference {r:.3}"
            );
        }
    }
    assert_clean();
}

/// A glass sphere in the water does not end the water for the pixels beside it: the blocks clear
/// of its silhouette and of its shadow match the reference. In the shadow the froxels take the
/// sun by walks through the sphere and the surface, and the reference by paths that find the sun
/// through them.
#[test]
fn a_body_in_the_water_leaves_no_halo() {
    let target = Vec3::new(0.0, 0.0, -6.0);
    let (mut bed, _fog, water) = turbid(Vec3::ZERO, target, vec![at(GLASS_SPHERE, target)]);
    let lit = shown(&mut bed, water_view(Some(water), false), 32);
    let reference = shown(&mut bed, water_view(Some(water), true), 768);
    // The sphere's silhouette at 6 m.
    let [w, h] = EXTENT;
    let tan = (0.4f32).tan();
    let radius = h as f32 / (2.0 * tan) * (1.0 / 6.0) / (1.0 - 1.0 / 36.0f32).sqrt();
    // The sun's way in the water, refracted at the flat top, and the m one pixel spans at 1 m.
    let Light::Directional(sun) = directional(60.0, 30.0, 1_000.0) else {
        unreachable!()
    };
    let across = sun.direction_to_light * Vec3::new(1.0, 0.0, 1.0) / 1.33;
    let travel = -(across + Vec3::Y * (1.0 - across.length_squared()).sqrt());
    let pixel = 2.0 * tan / h as f32;
    // Whether the ray through a block's center passes within the sphere's radius of the shadow's
    // axis, widened by a block and the froxel column the lookup blends.
    let shadowed = |px: f32, py: f32| {
        let ray = Vec3::new(
            (2.0 * px / w as f32 - 1.0) * tan * w as f32 / h as f32,
            (1.0 - 2.0 * py / h as f32) * tan,
            -1.0,
        )
        .normalize();
        (1..400).any(|k| {
            let t = 0.05 * k as f32;
            let q = ray * t - target;
            let along = q.dot(travel);
            along > 0.0 && (q - travel * along).length() < 1.0 + 12.0 * pixel * t
        })
    };
    let (a, r) = (block_rgb(&lit), block_rgb(&reference));
    let (columns, rows) = (w / 8, h / 8);
    let mut checked = 0;
    for by in 0..rows {
        for bx in 0..columns {
            let (px, py) = ((bx * 8 + 4) as f32, (by * 8 + 4) as f32);
            let d = Vec2::new(px - w as f32 / 2.0, py - h as f32 / 2.0);
            if d.length() < radius + 6.0 || shadowed(px, py) {
                continue;
            }
            let i = (by * columns + bx) as usize;
            for c in 0..3 {
                let e = (a[i][c] - r[i][c]).abs() / r[i][c];
                assert!(
                    e < 0.05,
                    "block {bx} {by} channel {c}: {e:.3} off the reference"
                );
            }
            checked += 1;
        }
    }
    assert!(checked > 20, "{checked} blocks beside the sphere");
    assert_clean();
}

/// Mean |dY| / Y frame to frame of a still camera, from frame 60, over blocks of 2 x 2 pixels, one
/// of which takes the light through the water's surface for all four.
fn flicker(bed: &mut Bed, lighting: ViewLighting) -> f64 {
    let (eye, target) = (bed.spec.eye, bed.spec.target);
    let mut paths = fog_paths();
    paths.settings = lighting;
    let mut last: Option<Vec<f64>> = None;
    let (mut sum, mut n) = (0.0, 0.0);
    for k in 0..76 {
        let a = bed.follow(eye, target, k, &mut |list, f| paths.record(list, f));
        if k < 60 {
            continue;
        }
        let [w, h] = EXTENT.map(|e| e / 2);
        let mut y = vec![0.0; (w * h) as usize];
        for (i, p) in a.mean.iter().enumerate() {
            let (px, py) = (i as u32 % (2 * w), i as u32 / (2 * w));
            y[(py / 2 * w + px / 2) as usize] += luminance([p[0], p[1], p[2]].map(f64::from));
        }
        if let Some(last) = &last {
            for (a, b) in y.iter().zip(last) {
                if *b > 0.0 {
                    sum += (a - b).abs() / b;
                    n += 1.0;
                }
            }
        }
        last = Some(y);
    }
    sum / n
}

/// The same underwater view at a still camera holds steady through the froxels, the in-scatter
/// alone within 0.5% and with the paths' noise before denoising within 1%, where one distance
/// sample per pixel does not.
#[test]
fn an_underwater_view_stays_steady() {
    let (mut bed, _fog, water) = turbid(
        Vec3::new(0.0, 1.0, 0.0),
        Vec3::new(0.0, 0.0, -10.0),
        Vec::new(),
    );
    let froxels = flicker(&mut bed, water_view(Some(water), false));
    let inscatter = ViewLighting {
        debug_view: LightingDebugView::Media,
        ..water_view(Some(water), false)
    };
    let inscatter = flicker(&mut bed, inscatter);
    let sampled = flicker(&mut bed, water_view(Some(water), true));
    assert!(
        inscatter < 0.005 && froxels < 0.01 && sampled > 0.05,
        "frame to frame the in-scatter changes by {:.2}%, the froxels' view by {:.2}%, one distance sample's by {:.2}%",
        100.0 * inscatter,
        100.0 * froxels,
        100.0 * sampled
    );
    assert_clean();
}

/// A white particle in clear blue water, seen from inside it: its light takes the absorption from
/// the surface down, and its fog the absorption back to the eye, per channel, against the same
/// model on the CPU, inside the froxels and past them.
#[test]
fn particles_under_water_take_its_color() {
    let eye = Vec3::new(0.0, -1.0, 2.0);
    let target = Vec3::new(0.0, -1.0, 0.0);
    let illuminance = 10_000.0f32;
    let copies = vec![at(WATER_BOX, Vec3::ZERO)];
    let sun = vec![directional(90.0, 0.0, illuminance)];
    let (mut bed, _fog) = foggy(&CLEAR, copies, sun, None, eye, target);
    let water = bed.material(WATER_BOX);
    bed.set_particles(
        &[Particle {
            center: target,
            size: 0.5,
        }],
        WHITE_PARTICLES,
        Opacity::Particle,
    );
    let mut paths = fog_paths();
    paths.settings = ViewLighting {
        camera_medium: Some(water),
        ..ViewLighting::default()
    };
    let leave = 1.0 - fresnel(1.33, 1.0);
    let phase = 1.0 / (4.0 * std::f64::consts::PI);
    // 3 m up to the surface at 2 m, 2 m back to the eye.
    let wanted = water_transmission()
        .map(|t| f64::from(illuminance) * 0.8 * phase * leave * t.powf(3.0) * t.powf(2.0));
    for near_range in [None, Some(1.0)] {
        if let Some(near_range) = near_range {
            bed.set_near_range(near_range);
        }
        let a = bed.accumulate(16, 3, &mut |list, f| paths.record(list, f));
        let got = a.around(pixel_of(&bed.spec, target), 2);
        for c in 0..3 {
            assert!(
                (got[c] - wanted[c]).abs() <= 0.05 * wanted[c],
                "near_range {near_range:?}, channel {c}: {got:?} against {wanted:?}"
            );
        }
    }
    assert_clean();
}

/// A milk sphere in the air 2 m up under a sun 60 degrees high, seen by the light leaving through
/// its walks alone, which media apply leaves as the paths wrote it: the light a walk's way out
/// takes from the sun crosses the fog outside every interior, which dims it, per channel, by the
/// fog's transmittance toward the sun from the sphere, 0.57 here.
#[test]
fn a_dense_interiors_way_out_takes_the_sun_through_the_fog() {
    const THICK: Fog = Fog {
        density: 5e-3,
        base_height: 0.0,
        falloff_height: 100.0,
    };
    let center = Vec3::new(0.0, 2.0, 0.0);
    let elevation = 60.0f32;
    let walked = |fog: &Fog| {
        let sun = vec![directional(elevation, 30.0, 1_000.0)];
        let (eye, target) = (center + Vec3::new(0.0, 0.5, 4.0), center);
        let (mut bed, _fog) = foggy(fog, vec![at(MILK_SPHERE, center)], sun, None, eye, target);
        let lighting = ViewLighting {
            debug_view: LightingDebugView::Subsurface,
            max_bounces: 2,
            ..ViewLighting::default()
        };
        let a = shown(&mut bed, lighting, 64);
        let mut sum = [0.0f64; 3];
        for p in &a.mean {
            for c in 0..3 {
                sum[c] += f64::from(p[c]);
            }
        }
        sum
    };
    let (fogged, clear) = (walked(&THICK), walked(&CLEAR));
    let depth = f64::from(THICK.density * THICK.falloff_height)
        * (-f64::from(center.y - THICK.base_height) / f64::from(THICK.falloff_height)).exp()
        / f64::from(elevation.to_radians().sin());
    let want = (-depth).exp();
    for c in 0..3 {
        let through = fogged[c] / clear[c];
        assert!(
            (through - want).abs() < 0.02 * want,
            "channel {c}: the fog passes {through:.4} of the walks' light, its transmittance toward the sun {want:.4}"
        );
    }
    assert_clean();
}

/// No medium outside the proxies.
const CLEAR: Fog = Fog {
    density: 0.0,
    base_height: 0.0,
    falloff_height: 100.0,
};

/// Transmittance from the eye per pixel, in the froxel debug view's red channel.
fn camera_transmittance(bed: &mut Bed, frames: u32) -> Vec<f64> {
    let lighting = ViewLighting {
        debug_view: LightingDebugView::Froxels,
        ..ViewLighting::default()
    };
    shown(bed, lighting, frames)
        .mean
        .iter()
        .map(|p| f64::from(p[0]))
        .collect()
}

fn plume_proxy(bed: &Bed, extinction: f32) -> MediumProxy {
    let v = bed.volume(PLUME);
    MediumProxy {
        position: DVec3::ZERO,
        rotation: Quat::IDENTITY,
        scale: 1.0,
        density: v.density(v.grid("density").unwrap()),
        extinction: Vec3::splat(extinction),
        albedo: Vec3::splat(0.9),
        anisotropy: 0.3,
    }
}

fn plume_view(fog: &Fog) -> (Bed, Allocation<FogGpu>) {
    foggy(
        fog,
        Vec::new(),
        vec![directional(40.0, 60.0, 1_000.0)],
        None,
        Vec3::new(0.0, 1.5, 5.0),
        Vec3::new(0.0, 1.5, 0.0),
    )
}

/// The plume in haze under a sun: each 8 x 8 block's in-scatter within 5% of the reference
/// camera march, whose steps trace their own shadow rays.
#[test]
fn a_plume_on_the_camera_ray_matches_the_reference_march() {
    let (mut bed, _fog) = plume_view(&HAZE);
    let proxy = plume_proxy(&bed, 1.0);
    bed.set_medium_proxy(MediumProxyId(0), Some(proxy));
    let media = MediaSettings {
        segment_steps: 32,
        ..MediaSettings::default()
    };
    let froxels = inscatter(&mut bed, false, media, 32);
    let reference = inscatter(&mut bed, true, media, 32);
    let (worst, mean) = block_errors(&froxels, &reference);
    assert!(
        worst < 0.05,
        "a block's in-scatter is {worst:.3} off the reference (mean {mean:.3})"
    );
    assert_clean();
}

/// Fog whose scene gains its first glass and its first medium proxy at once, after frames without
/// either: from the frame that does, it is lit as in a scene that held both from its first frame.
#[test]
fn fog_that_gains_glass_and_a_plume_is_lit_as_with_them_from_the_start() {
    let glass = Material {
        transmission_weight: 1.0,
        specular_ior: 1.5,
        double_sided: 1,
        ..Material::default()
    };
    let glass = MaterialGpu::new(&glass, &[BoundTexture::NONE; slot::COUNT]);
    let [gained, held] = [4, 0].map(|frames_without| {
        let (mut bed, _fog) = foggy(
            &HAZE,
            vec![
                at(FLOOR, Vec3::ZERO),
                at(CLEAR_PRISM, Vec3::new(1.0, 1.5, 0.0)),
            ],
            vec![directional(40.0, 60.0, 1_000.0)],
            None,
            Vec3::new(0.0, 1.5, 5.0),
            Vec3::new(0.0, 1.5, 0.0),
        );
        let mut paths = fog_paths();
        paths.settings = settings(false, MediaSettings::default());
        bed.keep_materials_of(&[FLOOR]);
        if frames_without > 0 {
            bed.accumulate(frames_without, 3, &mut |list, f| paths.record(list, f));
            let stats = bed.view().media_stats(bed.last_frame()).unwrap();
            // The prism's mesh, built as glass, is a layer whatever its material holds.
            assert_eq!(stats.froxel_walks, 0);
        }
        let prism = bed.material(CLEAR_PRISM);
        bed.write_materials(|w| w.update(prism, &glass).unwrap());
        let plume = plume_proxy(&bed, 1.0);
        bed.set_medium_proxy(MediumProxyId(0), Some(plume));
        let lit = bed.accumulate(8, 3, &mut |list, f| paths.record(list, f));
        let stats = bed.view().media_stats(bed.last_frame()).unwrap();
        assert!(stats.froxel_flagged_rays > 0 && stats.froxel_walks > 0);
        lit
    });
    let (worst, mean) = block_errors(&gained, &held);
    assert!(
        worst < 1e-3,
        "a block's in-scatter is {worst:.4} off (mean {mean:.4})"
    );
    assert_clean();
}

/// The plume's transmittance per pixel within 5% of a fine march of its cooked grid along the
/// pixel's ray, with detail inside an 8 x 8 tile that the froxels could not hold.
#[test]
fn a_plume_keeps_detail_finer_than_a_froxel() {
    let (mut bed, _fog) = plume_view(&CLEAR);
    let proxy = plume_proxy(&bed, 1.5);
    bed.set_medium_proxy(MediumProxyId(0), Some(proxy));
    let got = camera_transmittance(&mut bed, 32);

    let (info, pages) = plume_volume();
    let sampler = GridSampler::new(&info, 0, &pages).unwrap();
    let [w, h] = EXTENT;
    let to_world = look(bed.spec.eye, bed.spec.target);
    let tan = (0.5 * bed.spec.fov_y).tan();
    let aspect = w as f32 / h as f32;
    let dt = 5e-3;
    let want: Vec<f64> = (0..w * h)
        .map(|i| {
            let (x, y) = (i % w, i / w);
            let ndc = [
                (x as f32 + 0.5) / w as f32 * 2.0 - 1.0,
                1.0 - (y as f32 + 0.5) / h as f32 * 2.0,
            ];
            let dir = (to_world * Vec3::new(ndc[0] * tan * aspect, ndc[1] * tan, -1.0)).normalize();
            let tau: f64 = (0..800)
                .map(|k| {
                    let p = bed.spec.eye + dir * (3.0 + (k as f32 + 0.5) * dt);
                    f64::from(sampler.sample(p.to_array()).max(0.0))
                })
                .sum::<f64>()
                * f64::from(dt);
            (-1.5 * tau).exp()
        })
        .collect();

    let mut worst = (0.0f64, 0, 0.0, 0.0);
    for (i, (g, t)) in got.iter().zip(&want).enumerate() {
        let e = (g - t).abs() / t.max(0.05);
        if e > worst.0 {
            worst = (e, i, *g, *t);
        }
    }
    assert!(
        worst.0 <= 0.05,
        "pixel {}: transmittance {:.4}, a fine march's {:.4}",
        worst.1,
        worst.2,
        worst.3
    );
    let tile_spread = (0..h / 8)
        .flat_map(|ty| (0..w / 8).map(move |tx| (tx, ty)))
        .map(|(tx, ty)| {
            let tile = (0..64).map(|k| want[((ty * 8 + k / 8) * w + tx * 8 + k % 8) as usize]);
            let (lo, hi) = tile.fold((1.0f64, 0.0f64), |(l, h), v| (l.min(v), h.max(v)));
            hi - lo
        })
        .fold(0.0f64, f64::max);
    assert!(tile_spread > 0.2, "the widest tile spans {tile_spread:.3}");
    assert_clean();
}

fn box_proxy(z: f32, half_z: f32, extinction: f32, albedo: f32) -> MediumProxy {
    MediumProxy {
        position: DVec3::new(0.0, 2.0, f64::from(z)),
        rotation: Quat::IDENTITY,
        scale: 1.0,
        density: ProxyDensity::Uniform {
            half_extent: Vec3::new(4.0, 4.0, half_z),
        },
        extinction: Vec3::splat(extinction),
        albedo: Vec3::splat(albedo),
        anisotropy: 0.0,
    }
}

/// Transmittance at the middle of the view.
fn middle_transmittance(a: &[f64]) -> f64 {
    let [w, h] = EXTENT;
    a[(h / 2 * w + w / 2) as usize]
}

/// Boxes of [8, 12] m at extinction 0.2 and [11, 15] m at 0.1 along the center ray, in haze:
/// Beer's law over their spans and the haze's own, whether they overlap a surface or the eye
/// and whether they lie inside or past the froxels.
#[test]
fn proxy_boxes_on_the_camera_ray_take_beer_law() {
    let sigma = f64::from(HAZE.density) * (-2.0 / f64::from(HAZE.falloff_height)).exp();
    let sun = vec![directional(30.0, 20.0, 1_000.0)];
    let boxes = [
        box_proxy(-10.0, 2.0, 0.2, 0.5),
        box_proxy(-13.0, 2.0, 0.1, 0.5),
    ];
    let cases = [
        // Surface past the boxes, from outside and from inside the first, inside and past the
        // froxels.
        (
            20.0,
            vec![
                (256.0, 0.0, 0.2 * 4.0 + 0.1 * 4.0),
                (4.0, 0.0, 0.2 * 4.0 + 0.1 * 4.0),
                (256.0, -10.0, 0.2 * 2.0 + 0.1 * 4.0),
            ],
        ),
        // Surface inside their overlap.
        (
            11.5,
            vec![
                (256.0, 0.0, 0.2 * 3.5 + 0.1 * 0.5),
                (4.0, 0.0, 0.2 * 3.5 + 0.1 * 0.5),
            ],
        ),
    ];
    for (surface, views) in cases {
        let radius = 0.15 * surface;
        let copy = Item {
            model: WHITE_SPHERE,
            linear: Mat3::from_diagonal(Vec3::splat(radius)),
            at: Vec3::new(0.0, 2.0, -(surface + radius)),
        };
        let eye = Vec3::new(0.0, 2.0, 0.0);
        let target = Vec3::new(0.0, 2.0, -10.0);
        let (mut bed, _fog) = foggy(&HAZE, vec![copy], sun.clone(), None, eye, target);
        for (k, b) in boxes.iter().enumerate() {
            bed.set_medium_proxy(MediumProxyId(k as u32), Some(*b));
        }
        for (near_range, eye_z, tau) in views {
            bed.set_near_range(near_range);
            bed.spec.eye = Vec3::new(0.0, 2.0, eye_z);
            bed.spec.target = bed.spec.eye - Vec3::Z * 10.0;
            let got = middle_transmittance(&camera_transmittance(&mut bed, 8));
            let distance = f64::from(surface + eye_z);
            let want = (-tau - sigma * distance).exp();
            assert!(
                (got - want).abs() <= 0.01 * want,
                "near_range {near_range}, eye at {eye_z}, surface at {surface}: {got:.4}, wanted {want:.4}"
            );
        }
    }
    assert_clean();
}

/// A box lit by a sun in haze, in front of a surface: the in-scatter at the middle of the view
/// within 5% of the reference march inside the froxels, and within 10% past them, where the
/// aerial-perspective LUT's haze takes no shadow from the box.
#[test]
fn a_proxy_box_lights_like_the_reference_inside_and_past_the_froxels() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(30.0, 20.0, 1_000.0)];
    let (mut bed, _fog) = foggy(&HAZE, vec![distant(20.0)], sun, None, eye, target);
    bed.set_medium_proxy(MediumProxyId(0), Some(box_proxy(-10.0, 2.0, 0.3, 0.9)));
    let media = MediaSettings {
        segment_steps: 32,
        ..MediaSettings::default()
    };
    for (near_range, tolerance) in [(256.0, 0.05), (4.0, 0.1)] {
        bed.set_near_range(near_range);
        let got = middle_blocks(&inscatter(&mut bed, false, media, 16));
        let reference = middle_blocks(&inscatter(&mut bed, true, media, 32));
        for (g, r) in got.iter().zip(&reference) {
            assert!(
                (g - r).abs() < tolerance * r,
                "near_range {near_range}: in-scatter {g:.2}, the reference's {r:.2}"
            );
        }
    }
    assert_clean();
}

/// On sky pixels the environment holds the medium past `near_range`. A box past it that lets
/// everything through leaves the in-scatter as without it, and a black box that lets nothing
/// through ends it as a surface at its near face does, with no light through.
#[test]
fn sky_pixels_past_the_froxels_keep_the_medium_in_front_of_a_box() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(30.0, 20.0, 1_000.0)];
    let near_range = 4.0;
    let middle = |bed: &mut Bed, proxy: Option<MediumProxy>| {
        bed.set_near_range(near_range);
        bed.set_medium_proxy(MediumProxyId(0), proxy);
        // A box and a surface of another shape shade the haze in front of them unlike.
        let media = MediaSettings {
            shadow_range: 0.0,
            ..MediaSettings::default()
        };
        let s = middle_blocks(&inscatter(bed, false, media, 16));
        let t = middle_transmittance(&camera_transmittance(bed, 4));
        (s[0], t)
    };
    let (mut open_sky, _fog) = foggy(&HAZE, Vec::new(), sun.clone(), None, eye, target);
    let (open, open_t) = middle(&mut open_sky, None);
    let (clear, clear_t) = middle(&mut open_sky, Some(box_proxy(-30.0, 10.0, 1e-7, 0.0)));
    assert!(
        (clear - open).abs() <= 0.01 * open && (clear_t - open_t).abs() <= 0.01 * open_t,
        "a clear box past the froxels: in-scatter {clear:.3} and transmittance {clear_t:.3}, without it {open:.3} and {open_t:.3}"
    );
    let (black, black_t) = middle(&mut open_sky, Some(box_proxy(-30.0, 10.0, 8.0, 0.0)));
    let (mut wall, _fog) = foggy(&HAZE, vec![distant(20.0)], sun, None, eye, target);
    let (surface, _) = middle(&mut wall, None);
    assert!(
        (black - surface).abs() <= 0.05 * surface && black_t < 1e-3,
        "a black box at 20 m: in-scatter {black:.3} and transmittance {black_t:.5}, a surface there {surface:.3}"
    );
    assert_clean();
}

/// Proxies behind the eye or beside the view leave media apply without its ray; one on screen,
/// or holding the eye, counts.
#[test]
fn only_proxies_in_the_frustum_count_as_visible() {
    let (mut bed, _fog) = foggy(
        &CLEAR,
        Vec::new(),
        Vec::new(),
        Some(SKY),
        Vec3::new(0.0, 2.0, 0.0),
        Vec3::new(0.0, 2.0, -10.0),
    );
    let at = |x: f64, z: f64, half: f32| MediumProxy {
        position: DVec3::new(x, 2.0, z),
        ..box_proxy(0.0, half, 0.5, 0.5)
    };
    for (proxy, visible) in [
        (at(0.0, 20.0, 2.0), 0),
        (at(60.0, -10.0, 2.0), 0),
        (at(0.0, -20.0, 2.0), 1),
        (at(0.0, 0.0, 2.0), 1),
    ] {
        bed.set_medium_proxy(MediumProxyId(0), Some(proxy));
        let _ = inscatter(&mut bed, false, MediaSettings::default(), 2);
        let stats = bed.view().media_stats(bed.last_frame()).unwrap();
        assert_eq!(stats.visible_proxies, visible, "{proxy:?}");
    }
    assert_clean();
}

fn smoke_look(opacity: f32, albedo: f32) -> ParticleLook {
    ParticleLook {
        albedo: [albedo; 3],
        emission: [0.0; 3],
        opacity,
        anisotropy: 0.0,
    }
}

/// Smoke between the eye and the fog behind it takes from the camera ray what its opacity takes:
/// a sheet wider than the view, two of them, and specks far smaller than a froxel, whose share
/// of each 8 x 8 block is what they let through on average.
#[test]
fn smoke_takes_its_opacity_from_the_camera_ray() {
    let eye = Vec3::new(0.0, 1.5, 5.0);
    let target = Vec3::new(0.0, 1.5, 0.0);
    for (distances, wanted) in [(vec![4.0], 0.6), (vec![4.0, 6.0], 0.36)] {
        let (mut bed, _fog) = foggy(&CLEAR, Vec::new(), Vec::new(), None, eye, target);
        let sheets: Vec<Particle> = distances
            .iter()
            .map(|&d| Particle {
                center: eye + (target - eye).normalize() * d,
                size: 40.0,
            })
            .collect();
        bed.set_particles(&sheets, smoke_look(0.4, 0.0), Opacity::Smoke);
        let got = middle_transmittance(&camera_transmittance(&mut bed, 1));
        assert!(
            (got - wanted).abs() < 0.01,
            "{} sheets let through {got:.3}, not {wanted}",
            distances.len()
        );
    }

    // Specks 2 cm across in a grid 8 m away. Its middle is on a corner of the froxels' columns
    // and 12 specks fill a column's cell on each axis, so every cell the middle pixel reads
    // takes the same share.
    let n = 40;
    let half = 0.01;
    let [w, h] = EXTENT.map(|e| e as f32);
    let pixel = 2.0 * 8.0 * 0.4f32.tan() / h;
    let [columns, rows] = EXTENT.map(|e| e.div_ceil(8) as f32);
    let pitch = Vec2::new(w / (columns - 1.0), h / (rows - 1.0)) * pixel / 12.0;
    let specks: Vec<Particle> = Vec::from_fn(n * n, |i| Particle {
        center: Vec3::new(
            ((i % n) as f32 + 0.5 - n as f32 / 2.0) * pitch.x,
            1.5 + ((i / n) as f32 + 0.5 - n as f32 / 2.0) * pitch.y,
            -3.0,
        ),
        size: half,
    });
    let opacity = 0.8;
    let (mut bed, _fog) = foggy(&CLEAR, Vec::new(), Vec::new(), None, eye, target);
    bed.set_particles(&specks, smoke_look(opacity, 0.0), Opacity::Smoke);
    let got = middle_transmittance(&camera_transmittance(&mut bed, 1));
    let share = f64::from((2.0 * half) * (2.0 * half) / (pitch.x * pitch.y));
    let wanted = 1.0 - share * f64::from(opacity);
    assert!(
        (got - wanted).abs() < 0.01,
        "specks covering {share:.3} let through {got:.3}, not {wanted:.3}"
    );
    assert_clean();
}

/// Smoke filling a room around the eye, from specks to sheets wider than the view, some of it
/// behind the eye or beside the view, lets through the same whether each square is a cluster or 64
/// of them share one.
#[test]
fn smoke_of_full_clusters_lets_through_what_its_squares_do_one_by_one() {
    let eye = Vec3::new(0.0, 1.5, 0.0);
    let target = Vec3::new(0.0, 1.5, -1.0);
    // Points of a low-discrepancy sequence, so sizes and places mix within each cluster.
    let at = |i: usize, step: f64| (((i + 1) as f64 * step).fract() * 2.0 - 1.0) as f32;
    let crowds: Vec<[Particle; CROWD]> = Vec::from_fn(4, |c| {
        std::array::from_fn(|k| {
            let i = c * CROWD + k;
            let way = Vec3::new(at(i, 0.856_675), at(i, 0.733_892), at(i, 0.628_707));
            Particle {
                center: eye + 4.0 * way,
                size: if k % 32 == 5 {
                    40.0
                } else {
                    0.8 * at(i, 0.538_597).powi(4) + 0.01
                },
            }
        })
    });
    let look = smoke_look(0.05, 0.0);
    let [apart, crowded] = [false, true].map(|crowded| {
        let (mut bed, _fog) = foggy(&CLEAR, Vec::new(), Vec::new(), None, eye, target);
        if crowded {
            bed.set_crowds(&crowds, look, Opacity::Smoke);
        } else {
            bed.set_particles(crowds.as_flattened(), look, Opacity::Smoke);
        }
        camera_transmittance(&mut bed, 1)
    });
    let (least, most) =
        (apart.iter().copied()).fold((1.0f64, 0.0f64), |(l, m), t| (l.min(t), m.max(t)));
    assert!(
        least > 0.2 && most < 0.9 && most - least > 0.05,
        "the smoke lets through {least:.3} to {most:.3}"
    );
    for (i, (a, c)) in apart.iter().zip(&crowded).enumerate() {
        assert!(
            (a - c).abs() < 0.003,
            "pixel {i}: full clusters let through {c:.4}, their squares {a:.4}"
        );
    }
    assert_clean();
}

/// A column of smoke crossing a shaft under the canopy, against the reference camera march, which
/// takes each sheet on the ray with its own shadow ray. Averaged over the height of the view inside
/// the column, in-scatter is within 5%: froxels blur the sun's hard pattern on the sheets over
/// their columns, so single blocks there are not. Beside it every block is. Black smoke darkens
/// the shaft behind it; white smoke adds to it.
#[test]
fn smoke_across_a_shaft_matches_the_reference_march() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 3.0, -10.0);
    let sun = vec![directional(10.0, 90.0, 1_000.0)];
    let canopy = vec![at(CANOPY, Vec3::new(0.0, 6.0, 0.0))];
    let dir = (target - eye).normalize();
    let half = 0.1;
    let column: Vec<Particle> = (0..16)
        .map(|k| 3.0 + 0.25 * k as f32)
        .flat_map(|d| {
            (-8..=8).map(move |y| Particle {
                center: eye + dir * d + Vec3::Y * (y as f32 * 2.0 * half * d / 5.0),
                size: half * d / 5.0,
            })
        })
        .collect();
    let (mut clear, _fog) = foggy(&DENSE, canopy.clone(), sun.clone(), None, eye, target);
    clear.spec.fov_y = 0.1;
    let open = block_luminance(&inscatter(&mut clear, false, MediaSettings::default(), 64));
    // The column covers about a third of the view's width around its center.
    let w = (EXTENT[0] / 8) as usize;
    let inside = |b: usize| (2 * (b % w) + 1).abs_diff(w) <= 1;
    let beside = |b: usize| (2 * (b % w) + 1).abs_diff(w) >= 12;
    let inside_mean = |v: &[f64]| {
        let kept: Vec<f64> = (0..v.len()).filter(|&b| inside(b)).map(|b| v[b]).collect();
        kept.iter().sum::<f64>() / kept.len() as f64
    };
    for (albedo, name) in [(0.0, "black"), (0.8, "white")] {
        let (mut bed, _fog) = foggy(&DENSE, canopy.clone(), sun.clone(), None, eye, target);
        bed.spec.fov_y = 0.1;
        bed.set_particles(&column, smoke_look(0.15, albedo), Opacity::Smoke);
        let froxels = block_luminance(&inscatter(&mut bed, false, MediaSettings::default(), 64));
        let reference = block_luminance(&inscatter(&mut bed, true, MediaSettings::default(), 256));
        let (f, r) = (inside_mean(&froxels), inside_mean(&reference));
        assert!(
            (f - r).abs() < 0.05 * r,
            "{name} smoke: in-scatter inside the column is {f:.3e}, the reference's {r:.3e}"
        );
        for b in (0..froxels.len()).filter(|&b| beside(b)) {
            let (f, r) = (froxels[b], reference[b]);
            assert!(
                (f - r).abs() < 0.05 * r.max(1e-9),
                "{name} smoke: block {b} beside the column is {f:.3e}, the reference's {r:.3e}"
            );
        }
        let without = inside_mean(&open);
        if albedo == 0.0 {
            assert!(
                f < 0.8 * without,
                "black smoke leaves {f:.3e} of {without:.3e}"
            );
        } else {
            assert!(
                f > without,
                "white smoke gives {f:.3e}, without it {without:.3e}"
            );
        }
    }
    assert_clean();
}

/// Smoke past `near_range`: sheets on sky pixels and in front of a surface let through what their
/// opacity lets through, and a lit sheet in haze in front of a surface, or on the sky without
/// haze, scatters what the reference march gives it.
#[test]
fn smoke_past_the_froxels_matches_the_reference_march() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sun = vec![directional(30.0, 20.0, 1_000.0)];
    // Off the view's axis, so no pixel's ray runs exactly along the edge a sheet's two triangles
    // share, where Metal reports a hit on both.
    let sheet = |d: f32| Particle {
        center: Vec3::new(0.013, 2.007, -d),
        size: 40.0,
    };
    for copies in [Vec::new(), vec![distant(20.0)]] {
        for (distances, wanted) in [(vec![4.0], 0.6), (vec![4.0, 6.0], 0.36)] {
            let (mut bed, _fog) = foggy(&CLEAR, copies.clone(), sun.clone(), None, eye, target);
            bed.set_near_range(2.0);
            let sheets: Vec<Particle> = distances.iter().map(|&d| sheet(d)).collect();
            bed.set_particles(&sheets, smoke_look(0.4, 0.0), Opacity::Smoke);
            let got = middle_transmittance(&camera_transmittance(&mut bed, 1));
            assert!(
                (got - wanted).abs() < 0.01,
                "{} sheets let through {got:.3}, not {wanted}",
                distances.len()
            );
        }
    }
    for (fog, copies) in [(&HAZE, vec![distant(20.0)]), (&CLEAR, Vec::new())] {
        let (mut bed, _fog) = foggy(fog, copies, sun.clone(), None, eye, target);
        bed.set_near_range(2.0);
        bed.set_particles(&[sheet(6.0)], smoke_look(0.4, 0.8), Opacity::Smoke);
        let got = middle_blocks(&inscatter(&mut bed, false, MediaSettings::default(), 16));
        let reference = middle_blocks(&inscatter(&mut bed, true, MediaSettings::default(), 64));
        for (g, r) in got.iter().zip(&reference) {
            assert!(
                (g - r).abs() < 0.05 * r,
                "a block's in-scatter is {g:.2}, the reference's {r:.2}"
            );
        }
    }
    assert_clean();
}

/// Particles, points and smoke spread behind a sphere, with some in front of it: around the sphere
/// the image is what it is without the sphere, up to its silhouette, and on it what it is without
/// those behind. The view lists no particle that lies well inside the silhouette.
#[test]
fn what_a_sphere_hides_of_particles_and_smoke_leaves_the_rest_as_it_is() {
    enum Shape {
        Squares,
        Points,
        Smoke,
    }
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let (center, radius) = (Vec3::new(0.7, 2.2, -6.0), 1.5);
    let sphere = Item {
        model: BLACK_SPHERE,
        linear: Mat3::from_diagonal(Vec3::splat(radius)),
        at: center,
    };
    let across = |z: f32, pitch: f32, size: f32, middle: Vec3, n: usize| {
        // In blocks of 8 x 8, so that the points that share a cluster lie together.
        Vec::from_fn(64 * n * n, |i| {
            let (block, k) = (i / 64, i % 64);
            let x = (8 * (block % n) + k % 8) as f32 + 0.5 - 4.0 * n as f32;
            let y = (8 * (block / n) + k / 8) as f32 + 0.5 - 4.0 * n as f32;
            Particle {
                center: Vec3::new(middle.x + pitch * x, middle.y + pitch * y, z),
                size,
            }
        })
    };
    // Pixels from the sphere's silhouette, positive outside it.
    let to = (center - eye).as_dvec3();
    let outside = |spec: &Spec, p: Vec2| {
        let per_radian = f64::from(EXTENT[1]) / (2.0 * (0.5 * f64::from(spec.fov_y)).tan());
        let angle = pixel_ray(spec, p).angle_between(to);
        (angle - (f64::from(radius) / to.length()).asin()) * per_radian
    };
    for (shape, size) in [
        (Shape::Squares, 0.05),
        (Shape::Points, 0.05),
        (Shape::Points, 0.002),
        (Shape::Smoke, 0.1),
    ] {
        let behind = across(-12.0, 0.125, size, target, 10);
        let front = across(-3.0, 0.1, size, 0.5 * (eye + center), 1);
        let all = [behind.clone(), front.clone()].concat();
        let render = |copies: Vec<Item>, particles: &[Particle]| {
            let (mut bed, _fog) = foggy(&CLEAR, copies, Vec::new(), None, eye, target);
            let shine = ParticleLook {
                albedo: [0.0; 3],
                emission: [1.0; 3],
                opacity: 1.0,
                anisotropy: 0.0,
            };
            let mut lighting = ViewLighting::default();
            match shape {
                Shape::Squares => bed.set_particles(particles, shine, Opacity::Particle),
                Shape::Points => bed.set_points(particles, shine, None),
                Shape::Smoke => {
                    bed.set_particles(particles, smoke_look(0.9, 0.0), Opacity::Smoke);
                    // Its red channel is the transmittance.
                    lighting.debug_view = LightingDebugView::Froxels;
                }
            }
            let a = shown(&mut bed, lighting, 1);
            let red: Vec<f64> = a.mean.iter().map(|p| f64::from(p[0])).collect();
            (red, bed.listed_particles(), bed.spec.clone())
        };
        let (got, listed, spec) = render(vec![sphere], &all);
        let (open, every, _) = render(Vec::new(), &all);
        let (covered, ..) = render(vec![sphere], &front);
        let (least, most) = open
            .iter()
            .fold((f64::MAX, f64::MIN), |(l, m), &t| (l.min(t), m.max(t)));
        let full = most - least;
        assert!(full > 1e-3, "size {size}: an even image, {full}");
        let mut compared = [0; 2];
        for (i, &g) in got.iter().enumerate() {
            let [x, y] = [i as u32 % EXTENT[0], i as u32 / EXTENT[0]].map(|c| c as f32 + 0.5);
            let pixels = outside(&spec, Vec2::new(x, y));
            // A frame's jitter moves the silhouette by up to half a pixel along each axis, and the
            // sphere is a mesh inside the true one.
            let want = if pixels > 1.5 {
                open[i]
            } else if pixels < -4.0 {
                covered[i]
            } else {
                continue;
            };
            compared[usize::from(pixels > 0.0)] += 1;
            assert!(
                (g - want).abs() <= 0.01 * full,
                "size {size}: pixel {x}, {y}, {pixels:.1} pixels outside the sphere, shows {g:.5}, not {want:.5}"
            );
        }
        assert!(compared.iter().all(|&n| n > 500), "compared {compared:?}");
        let hidden = behind
            .iter()
            .filter(|p| outside(&spec, pixel_of(&spec, p.center)) < -8.0)
            .count() as u32;
        match shape {
            Shape::Squares => assert!(
                listed + hidden <= every,
                "{listed} squares listed of {every}, {hidden} of them well hidden"
            ),
            Shape::Points => assert!(listed < every, "{listed} clusters of points of {every}"),
            Shape::Smoke => {}
        }
    }
    assert_clean();
}

/// The background layer of depth of field shows the smoke behind a sphere as the view without the
/// sphere does.
#[test]
fn a_background_layer_shows_the_smoke_behind_what_is_in_front() {
    let eye = Vec3::new(0.0, 2.0, 0.0);
    let target = Vec3::new(0.0, 2.0, -10.0);
    let sphere = Item {
        model: BLACK_SPHERE,
        linear: Mat3::from_diagonal(Vec3::splat(1.5)),
        at: Vec3::new(0.0, 2.0, -6.0),
    };
    // Every pixel's rays start 9 m down the view axis, past the sphere.
    let past = [[NEAR / 9.0, 0.0, 0.0, 0.0]; (EXTENT[0] * EXTENT[1]) as usize];
    let mask = texture(EXTENT[0], EXTENT[1], &past, "dof mask");
    let focus = upload(&[6.0f32], "focus distance");
    let [with, without] = [vec![sphere], Vec::new()].map(|copies| {
        let (mut bed, _fog) = foggy(&CLEAR, copies, Vec::new(), Some([1.0; 3]), eye, target);
        let smoke = Particle {
            center: Vec3::new(0.0, 2.0, -12.0),
            size: 2.0,
        };
        bed.set_particles(&[smoke], smoke_look(0.9, 0.0), Opacity::Smoke);
        bed.accumulate_background_layer(true);
        let mut paths = fog_paths();
        paths.settings = ViewLighting::default();
        paths.dof_background = Some(DofBackgroundPass {
            mask: mask.slot.index(),
            aperture_radius: 0.01,
            focus_distance: focus.gpu(),
        });
        let layer = bed.accumulate(1, 3, &mut |list, f| paths.record(list, f));
        paths.dof_background = None;
        layer
    });
    let middle = (EXTENT[1] / 2 * EXTENT[0] + EXTENT[0] / 2) as usize;
    let dimmed = without.mean[middle][0];
    assert!(dimmed < 0.2, "the smoke lets {dimmed} of the sky through");
    for (i, (a, b)) in with.mean.iter().zip(&without.mean).enumerate() {
        assert!(
            (a[0] - b[0]).abs() < 0.01,
            "pixel {i}: {} behind the sphere, {} without it",
            a[0],
            b[0]
        );
    }
    assert_clean();
}
