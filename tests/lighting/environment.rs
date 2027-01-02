//! The baked environment, its sampling and statistics, directional discs, and media.

use std::f64::consts::PI;

use orr_color::RgbPrimaries;
use orr_gpu::{DEFAULT_ENVIRONMENT, GpuPtr, KernelSet, TextureIndex};
use orr_lighting::{DirectionalState, ENVIRONMENT_SIZE, SceneLighting};
use orr_math::{Affine3, DVec3, Mat3, Quat, Vec3};
use orr_pack::AffineRows;
use orr_pack::texture::octahedral;
use orr_scene::{DirectionalLight, DiscProfile, Light, LightId};
use orr_scene::{Dome, DomeGpu, LightGpu, MediumData, SceneDesc, SceneWriter};
use shader_math::stats::chi_square_p;
use test_util::rng::Rng;
use tests::lighting::shaders::{
    disc_probe, env_probe, fog_probe, glint, octahedral as mapping, slab_directional,
    textured_probe,
};
use tests::lighting::{
    TestScene, TestTexture, assert_clean, compute_barrier, copy_back, finish, kernels,
    linear_clamp, pipeline, read_buffer, readback, render, texture, upload,
};

const DIRECTIONAL: &str = "orr_lighting.light_sampling.directional";

/// The slab's extinction and height (`media_types.slang`).
const SLAB_SIGMA_T: [f64; 3] = [2e-4, 4e-4, 8e-4];
const SLAB_HEIGHT: f64 = 1000.0;

const SUN_RADIUS: f32 = 4.65e-3;

/// `media_types.slang`'s `Slab`, which reads no record.
struct SlabData;

impl MediumData for SlabData {
    const TYPE: &'static str = "Slab";
    const NULL_SAFE: bool = true;
}

/// A scene on `kernels` holding `lights` from LightId 0 and what `data` sets, after one frame.
fn scene_with(
    kernels: &'static KernelSet,
    lights: &[DirectionalLight],
    data: impl FnOnce(&mut SceneWriter<'_>) + 'static,
) -> TestScene {
    let mut scene = TestScene::linked(SceneDesc::default(), kernels, data);
    scene.write(|w, _| {
        for l in lights {
            w.add_light(&Light::Directional(*l)).unwrap();
        }
    });
    scene
}

fn v3(a: [f32; 3]) -> DVec3 {
    Vec3::from_array(a).as_dvec3()
}

/// Transmittance through the slab from altitude `y0` toward a directional light.
fn slab_transmittance(y0: f64, dir: DVec3) -> DVec3 {
    let exit = if dir.y > 0.0 { SLAB_HEIGHT } else { 0.0 };
    let a = ((exit - y0.clamp(0.0, SLAB_HEIGHT)) / dir.y).abs();
    DVec3::from_array(SLAB_SIGMA_T.map(|s| (-s * a).exp()))
}

fn rel(a: DVec3, b: DVec3) -> f64 {
    ((a - b).abs() / b.abs().max(DVec3::splat(1e-30))).max_element()
}

fn uniform_sun(direction: Vec3, illuminance: Vec3) -> DirectionalLight {
    DirectionalLight {
        direction_to_light: direction.normalize(),
        illuminance,
        angular_radius: SUN_RADIUS,
        disc: DiscProfile::Uniform,
    }
}

fn textured(
    direction: Vec3,
    illuminance: Vec3,
    radius: f32,
    albedo: TextureIndex,
) -> DirectionalLight {
    DirectionalLight {
        direction_to_light: direction.normalize(),
        illuminance,
        angular_radius: radius,
        disc: DiscProfile::Textured {
            albedo,
            up: Vec3::Y,
            lit_by: [LightId(0), LightId::NONE, LightId::NONE, LightId::NONE],
        },
    }
}

/// A 16 x 16 albedo varying smoothly from 0.2 to 0.8.
fn gradient_albedo() -> TestTexture {
    let texels: Vec<[f32; 4]> = Vec::from_fn(256, |i| {
        let (x, y) = ((i % 16) as f32 / 15.0, (i / 16) as f32 / 15.0);
        [0.2 + 0.6 * x, 0.2 + 0.6 * y, 0.5, 1.0]
    });
    texture(16, 16, &texels, "albedo gradient")
}

#[test]
fn equal_area_mapping_matches_the_cook() {
    let n = 4096u32;
    let points: Vec<[f32; 2]> = (0..n)
        .map(|i| {
            [
                ((i % 64) as f32 + 0.37) / 64.0,
                ((i / 64) as f32 + 0.71) / 64.0,
            ]
        })
        .collect();
    let mut rng = Rng::new(7);
    let dirs: Vec<[f32; 4]> = (0..n)
        .map(|_| {
            let [x, y, z] = rng.unit();
            [x, y, z, 0.0]
        })
        .collect();
    let points_in = upload(&points, "points");
    let dirs_in = upload(&dirs, "dirs");
    let dirs_out = readback::<[f32; 4]>(u64::from(n), "dirs out");
    let points_out = readback::<[f32; 2]>(u64::from(n), "points out");
    let root = upload(
        &[mapping::Root {
            points: points_in.gpu(),
            dirs_out: dirs_out.gpu(),
            dirs_in: dirs_in.gpu(),
            points_out: points_out.gpu(),
            count: n,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }],
        "octahedral root",
    );
    let p = pipeline(&mapping::MODULE, "main");
    let mut list = render().command_list().unwrap();
    list.dispatch(&p, root.gpu(), [n / 64, 1, 1]);
    finish(list);

    let mut worst = 0.0f32;
    for i in 0..n as usize {
        let d = octahedral::to_dir(points[i]);
        let g = dirs_out.as_slice().unwrap()[i];
        worst = worst.max(
            (Vec3::from_array(d) - Vec3::new(g[0], g[1], g[2]))
                .abs()
                .max_element(),
        );
        let p = octahedral::from_dir([dirs[i][0], dirs[i][1], dirs[i][2]]);
        let q = points_out.as_slice().unwrap()[i];
        worst = worst.max((p[0] - q[0]).abs().max((p[1] - q[1]).abs()));
    }
    assert!(
        worst < 2e-6,
        "largest difference from the cook's mapping {worst}"
    );
    assert_clean();
}

/// Samples the scene's baked environment 2^20 times into equal-area latitude-longitude bins
/// and compares the counts with the bins' probabilities integrated from its density.
fn sampling_matches_density(scene: &TestScene, lighting: &mut SceneLighting) {
    let bins = 32 * 16u64;
    let threads = 1u32 << 14;
    let per_thread = 64u32;
    let mut histogram = readback::<u32>(bins, "histogram");
    histogram.as_mut_slice().unwrap().fill(0);
    let mut mismatches = readback::<u32>(1, "mismatches");
    mismatches.as_mut_slice().unwrap().fill(0);
    let probability = readback::<f32>(bins, "bin probability");
    let root = upload(
        &[env_probe::Root {
            environment: lighting.environment(),
            histogram: histogram.gpu(),
            mismatches: mismatches.gpu(),
            bin_probability: probability.gpu(),
            samples_per_thread: per_thread,
            seed: 3,
            subdivisions: 96,
            _pad: 0,
        }],
        "env probe root",
    );
    let probe = [
        pipeline(&env_probe::MODULE, "sample"),
        pipeline(&env_probe::MODULE, "integrate"),
    ];
    let mut list = render().command_list().unwrap();
    lighting.record(&mut list, &scene.pass([0.0; 3])).unwrap();
    compute_barrier(&mut list);
    list.dispatch(&probe[0], root.gpu(), [threads / 64, 1, 1]);
    list.dispatch(&probe[1], root.gpu(), [bins as u32, 1, 1]);
    finish(list);

    let samples = f64::from(threads * per_thread);
    let p: Vec<f64> = probability
        .as_slice()
        .unwrap()
        .iter()
        .map(|&p| f64::from(p))
        .collect();
    let total: f64 = p.iter().sum();
    assert!((total - 1.0).abs() < 2e-3, "density integrates to {total}");
    let expected: Vec<f64> = p.iter().map(|p| p * samples).collect();
    let observed: Vec<f64> = histogram
        .as_slice()
        .unwrap()
        .iter()
        .map(|&c| f64::from(c))
        .collect();
    for (o, e) in observed.iter().zip(&expected) {
        assert!(*e > 0.0 || *o == 0.0, "samples in a bin of zero density");
    }
    let pvalue = chi_square_p(&observed, &expected);
    assert!(pvalue > 0.01, "chi-square p = {pvalue}");
    let wrong = mismatches.as_slice().unwrap()[0];
    assert!(
        f64::from(wrong) < samples * 1e-4,
        "{wrong} samples whose density differs from environment_pdf"
    );
}

#[test]
fn hdr_map_sampling_matches_its_density() {
    // An equal-area HDR map in Rec.709: a dim floor, a broad warm lobe, a sky gradient and a
    // 2 deg hot spot.
    let n = 512u32;
    let lobe = DVec3::new(0.3, 0.4, 0.8).normalize();
    let spot = DVec3::new(-0.6, 0.3, 0.2).normalize();
    let texels: Vec<[f32; 4]> = (0..n * n)
        .map(|i| {
            let st = [
                ((i % n) as f32 + 0.5) / n as f32,
                ((i / n) as f32 + 0.5) / n as f32,
            ];
            let d = v3(octahedral::to_dir(st));
            let mut c = DVec3::splat(40.0)
                + DVec3::new(1.0, 0.8, 0.6) * 3000.0 * (-30.0 * (1.0 - d.dot(lobe))).exp()
                + DVec3::new(0.5, 0.7, 1.0) * 500.0 * d.y.max(0.0);
            if d.dot(spot) > 2.0f64.to_radians().cos() {
                c += DVec3::splat(20000.0);
            }
            [c.x as f32, c.y as f32, c.z as f32, 1.0]
        })
        .collect();
    let map = texture(n, n, &texels, "hdr map");
    let r = Mat3::from_rotation_y(0.5);
    let data = upload(
        &[DomeGpu {
            map: map.slot.index(),
            sampler: linear_clamp(),
            color: [2.0; 3],
            primaries: orr_color::Primaries::Rec709.id().into(),
            from_world: AffineRows::from(Affine3::from_mat3(r)).rows,
            ..bytemuck::Zeroable::zeroed()
        }],
        "hdr map data",
    );
    let map = data.gpu();
    let scene = scene_with(&KernelSet::NONE, &[], move |w| w.set_environment(map));
    let mut lighting = scene.lighting();
    sampling_matches_density(&scene, &mut lighting);
    assert_clean();
}

/// A scene's domes add to the linked environment: a dome bakes as the default map does with the
/// same map, turn and color; the bake holds the map and every dome added, its mean theirs added
/// and its sampling following the sum; and the domes removed leave the map alone.
#[test]
fn scene_domes_add_to_the_environment_and_sample_as_their_sum() {
    let n = 128u32;
    let lobe = DVec3::new(-0.2, 0.5, 0.7).normalize();
    let texels: Vec<[f32; 4]> = (0..n * n)
        .map(|i| {
            let st = [
                ((i % n) as f32 + 0.5) / n as f32,
                ((i / n) as f32 + 0.5) / n as f32,
            ];
            let d = v3(octahedral::to_dir(st));
            let c = DVec3::splat(5.0)
                + DVec3::new(1.0, 0.7, 0.4) * 2000.0 * (-20.0 * (1.0 - d.dot(lobe))).exp();
            [c.x as f32, c.y as f32, c.z as f32, 1.0]
        })
        .collect();
    let map = texture(n, n, &texels, "dome map");
    let tint = [0.5f32, 1.0, 2.0];
    let uniform = [40.0f32, 30.0, 20.0];
    let turn = Quat::from_rotation_y(0.7);
    let rec2020 = orr_color::Primaries::Rec2020.id();
    let data = upload(
        &[DomeGpu {
            map: map.slot.index(),
            sampler: linear_clamp(),
            color: tint,
            primaries: rec2020.into(),
            from_world: AffineRows::from(Affine3::from_quat(turn)).rows,
            ..bytemuck::Zeroable::zeroed()
        }],
        "turned map",
    );
    let textured = Dome {
        map: map.slot.index(),
        primaries: rec2020,
        rotation: turn,
        color: Vec3::from_array(tint),
    };
    let flat = Dome {
        map: TextureIndex::NONE,
        primaries: 0,
        rotation: Quat::IDENTITY,
        color: Vec3::from_array(uniform),
    };
    let at = data.gpu();
    let mut scene = scene_with(&KernelSet::NONE, &[], move |w| w.set_environment(at));
    let mut lighting = scene.lighting();
    // The baked mean and the pyramid's finest level.
    let bake = |scene: &TestScene, lighting: &mut SceneLighting| {
        let mut list = render().command_list().unwrap();
        lighting.record(&mut list, &scene.pass([0.0; 3])).unwrap();
        finish(list);
        let e = read_buffer(lighting.environment(), 1)[0];
        let mean: [f32; 4] = bytemuck::cast(e.mean);
        let size = u64::from(ENVIRONMENT_SIZE).pow(2);
        (
            v3([mean[0], mean[1], mean[2]]),
            read_buffer(e.pyramid, size),
        )
    };
    let (map_mean, map_texels) = bake(&scene, &mut lighting);

    // The dome alone, the map unset.
    let mut ids = Vec::new();
    scene.write(|w, _| {
        w.set_environment(GpuPtr::<DomeGpu>::NULL);
        ids.push(w.add_dome(&textured));
    });
    let (dome_mean, dome_texels) = bake(&scene, &mut lighting);
    assert!(
        rel(dome_mean, map_mean) < 1e-5,
        "the dome's mean {dome_mean} against the map's {map_mean}"
    );
    let worst = dome_texels
        .iter()
        .zip(&map_texels)
        .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
        .fold(0.0f32, f32::max);
    assert!(
        worst < 1e-4,
        "the dome's bake differs from the map's by {worst}"
    );

    // The map and both domes.
    scene.write(|w, _| {
        w.set_environment(at);
        ids.push(w.add_dome(&flat));
    });
    sampling_matches_density(&scene, &mut lighting);
    // The equal-area map's mean is its texels' mean, whatever its rotation.
    let texel_mean = texels
        .iter()
        .fold(DVec3::ZERO, |a, t| a + v3([t[0], t[1], t[2]]))
        / f64::from(n * n);
    let want = 2.0 * texel_mean * v3(tint) + v3(uniform);
    let (got, _) = bake(&scene, &mut lighting);
    assert!(rel(got, want) < 0.01, "baked mean {got} for {want}");

    // The domes removed.
    scene.write(|w, _| {
        for &id in &ids {
            w.remove_dome(id).unwrap();
        }
        assert!(w.remove_dome(ids[0]).is_err(), "a dome removed twice");
    });
    let (got, _) = bake(&scene, &mut lighting);
    assert!(
        rel(got, map_mean) < 1e-5,
        "baked mean {got} with the domes removed, {map_mean} before"
    );
    drop(map);
    assert_clean();
}

#[test]
fn procedural_sky_sampling_matches_its_density() {
    let mut scene = TestScene::procedural(SceneDesc::default());
    scene.write(|_, _| {});
    let mut lighting = scene.lighting();
    sampling_matches_density(&scene, &mut lighting);
    assert_clean();
}

#[test]
fn sky_stats_match_a_uniform_environment_and_a_slab() {
    let c = [1024.0f32, 512.0, 256.0];
    let data = upload(
        &[DomeGpu {
            map: TextureIndex::NONE,
            sampler: linear_clamp(),
            color: c,
            primaries: 0,
            from_world: AffineRows::from(Affine3::IDENTITY).rows,
            ..bytemuck::Zeroable::zeroed()
        }],
        "uniform environment data",
    );
    let lights = [
        uniform_sun(Vec3::new(0.3, 0.8, 0.2), Vec3::new(1.0e5, 0.9e5, 0.8e5)),
        DirectionalLight {
            disc: DiscProfile::LimbDarkened,
            ..uniform_sun(Vec3::new(-0.5, 0.6, 0.1), Vec3::new(5.0e4, 5.0e4, 4.0e4))
        },
        textured(
            Vec3::new(0.1, 0.9, -0.3),
            Vec3::splat(0.3),
            0.01,
            TextureIndex::NONE,
        ),
    ];
    let linked = kernels(
        DEFAULT_ENVIRONMENT,
        SlabData::TYPE,
        &[(&slab_directional::MODULE, DIRECTIONAL)],
    );
    let map = data.gpu();
    let scene = scene_with(linked, &lights, move |w| {
        w.set_environment(map);
        w.set_medium(GpuPtr::<SlabData>::NULL);
    });
    let mut lighting = scene.lighting();
    let focus = [10.0, 100.0, -5.0];
    let mut list = render().command_list().unwrap();
    lighting.record(&mut list, &scene.pass(focus)).unwrap();
    finish(list);
    let stats = lighting
        .stats(scene.frame)
        .expect("this frame's statistics");
    assert!(lighting.stats(scene.frame + 1).is_none());
    assert_eq!(stats.directional_lights, 3);
    let sky = read_buffer(scene.root_value().sky_stats, 1)[0];
    assert_eq!(
        bytemuck::bytes_of(&sky),
        bytemuck::bytes_of(&stats.sky),
        "the scene's SkyStats differ from the statistics read back"
    );

    let c = v3(c);
    let xyz = RgbPrimaries::REC2020.rgb_to_xyz() * c;
    let xy = [xyz.x / xyz.element_sum(), xyz.y / xyz.element_sum()];
    assert!(
        (f64::from(sky.dome_luminance) / xyz.y - 1.0).abs() < 1e-5,
        "dome luminance {} against {}",
        sky.dome_luminance,
        xyz.y
    );
    for k in 0..2 {
        assert!(
            (f64::from(sky.dome_xy[k]) - xy[k]).abs() < 1e-5,
            "dome xy {:?} against {xy:?}",
            sky.dome_xy
        );
    }
    let expected: DVec3 = scene.lights()[..3]
        .iter()
        .map(|l| v3(l.color) * slab_transmittance(f64::from(focus[1]), v3(l.direction)))
        .sum();
    let got = DVec3::new(
        f64::from(sky.directional[0]),
        f64::from(sky.directional[1]),
        f64::from(sky.directional[2]),
    );
    assert!(
        rel(got, expected) < 1e-4,
        "directional {got} against {expected}"
    );
    assert_clean();
}

/// Lights of `lights` (LightIds from 0) as the scene stores them, their states from a
/// default scene pass at `focus`, per light the cosine-weighted integral of
/// `directional_disc` through the slab over its cone, and `textured_disc_integral` from a
/// scene compute kernel.
struct Discs {
    table: Vec<LightGpu>,
    states: Vec<DirectionalState>,
    integrals: Vec<DVec3>,
    textured: Vec<[f32; 4]>,
}

fn discs(lights: &[DirectionalLight], focus: [f32; 3]) -> Discs {
    let count = lights.len() as u32;
    let mut scene = TestScene::new(SceneDesc::default());
    let textured = readback::<[f32; 4]>(u64::from(count), "textured integrals");
    let probe = pipeline(&textured_probe::MODULE, "main");
    scene.frame(
        |w, _| {
            for l in lights {
                w.add_light(&Light::Directional(*l)).unwrap();
            }
        },
        |c| {
            let root = c
                .put_root(&textured_probe::Root {
                    scene: c.root,
                    integrals: textured.gpu(),
                    count,
                    _pad0: 0,
                    _pad1: 0,
                })
                .unwrap();
            c.cmd.dispatch(&probe, root, [1, 1, 1]);
        },
    );
    let mut lighting = scene.lighting();
    let integrals = readback::<[f32; 4]>(u64::from(count), "disc integrals");
    let root = upload(
        &[disc_probe::Root {
            set: lighting.light_set(),
            integrals: integrals.gpu(),
            eye: [focus[0], focus[1], focus[2], 0.0],
            resolution: 1024,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        }],
        "disc probe root",
    );
    let p = pipeline(&disc_probe::MODULE, "integrate");
    let mut list = render().command_list().unwrap();
    lighting.record(&mut list, &scene.pass(focus)).unwrap();
    compute_barrier(&mut list);
    list.dispatch(&p, root.gpu(), [count, 1, 1]);
    let states = copy_back(
        &mut list,
        lighting.directional_states(),
        u64::from(count),
        "states",
    );
    finish(list);
    Discs {
        table: scene.lights()[..lights.len()].to_vec(),
        states: states.as_slice().unwrap().to_vec(),
        integrals: integrals
            .as_slice()
            .unwrap()
            .iter()
            .map(|v| DVec3::new(f64::from(v[0]), f64::from(v[1]), f64::from(v[2])))
            .collect(),
        textured: textured.as_slice().unwrap().to_vec(),
    }
}

#[test]
fn disc_integrals_equal_illuminance_times_transmittance() {
    let albedo = gradient_albedo();
    let sun = Vec3::new(0.3, 0.8, 0.2).normalize();
    // The textured disc is lit at a 45 deg phase.
    let side = sun.cross(Vec3::Z).normalize();
    let moon = -(Mat3::from_axis_angle(side, 45f32.to_radians()) * sun);
    let table = [
        uniform_sun(sun, Vec3::new(1.0e5, 0.9e5, 0.8e5)),
        DirectionalLight {
            disc: DiscProfile::LimbDarkened,
            ..uniform_sun(Vec3::new(-0.5, 0.6, 0.1), Vec3::new(5.0e4, 5.0e4, 4.0e4))
        },
        textured(moon, Vec3::new(0.3, 0.25, 0.2), 0.02, albedo.slot.index()),
    ];
    let focus = [0.0, 100.0, 0.0];
    let d = discs(&table, focus);
    for (i, l) in d.table.iter().enumerate() {
        let expected = v3(l.color) * slab_transmittance(100.0, v3(l.direction));
        let e = rel(d.integrals[i], expected);
        assert!(
            e < 5e-3,
            "light {i}: disc integral {} against {expected} ({e})",
            d.integrals[i]
        );
    }
    assert_clean();
}

/// Within 1% of the full disc: a fixed 64-point pattern cannot hold 1% of a thin crescent.
#[test]
fn textured_disc_follows_the_lambert_phase_curve() {
    let sun = Vec3::new(0.2, 0.7, 0.3).normalize();
    let side = sun.cross(Vec3::Z).normalize();
    let phases = [0.0f32, 45.0, 90.0, 135.0];
    let mut table = vec![uniform_sun(sun, Vec3::ONE)];
    for a in phases {
        // The angle between the sunlight's travel and the view toward the disc is `a`.
        let toward_disc = -(Mat3::from_axis_angle(side, a.to_radians()) * sun);
        table.push(textured(
            toward_disc,
            Vec3::ZERO,
            SUN_RADIUS,
            TextureIndex::NONE,
        ));
    }
    let d = discs(&table, [0.0; 3]);
    let integral = |i: usize| f64::from(d.states[i].integral[1]);
    let full = integral(1);
    let sin2 = f64::from(SUN_RADIUS).sin().powi(2);
    let lambert_full = sin2 * 2.0 / 3.0 * f64::from(d.table[0].color[1]);
    assert!(
        (full / lambert_full - 1.0).abs() < 5e-3,
        "full disc {full} against {lambert_full}"
    );
    for (k, a) in phases.iter().enumerate() {
        let a = f64::from(*a).to_radians();
        let curve = (a.sin() + (PI - a) * a.cos()) / PI;
        let got = integral(k + 1) / full;
        assert!(
            (got - curve).abs() < 0.01,
            "phase {} deg: {got} of full against {curve}",
            a.to_degrees()
        );
    }
    for (i, s) in d.states.iter().enumerate() {
        assert_eq!(
            s.integral.map(f32::to_bits),
            [0, 1, 2].map(|c| d.textured[i][c].to_bits()),
            "light {i}: the scene compute kernel's integral differs from the scene pass's"
        );
    }
    assert_clean();
}

#[test]
fn glint_converges_to_the_same_value_from_nee_and_bsdf_sampling() {
    let albedo = gradient_albedo();
    let table = [
        DirectionalLight {
            angular_radius: 0.05,
            ..uniform_sun(Vec3::new(0.3, 0.8, 0.2), Vec3::splat(1.0e5))
        },
        DirectionalLight {
            disc: DiscProfile::LimbDarkened,
            ..uniform_sun(Vec3::new(-0.5, 0.6, 0.1), Vec3::new(5.0e4, 5.0e4, 4.0e4))
        },
        textured(
            Vec3::new(0.1, 0.9, -0.3),
            Vec3::splat(0.3),
            0.03,
            albedo.slot.index(),
        ),
    ];
    let scene = scene_with(&KernelSet::NONE, &table, |_| {});
    let mut lighting = scene.lighting();
    let threads = 1u32 << 16;
    let per_thread = 1024;
    let sums: Vec<_> = Vec::from_fn(table.len(), |i| {
        readback::<[f32; 4]>(u64::from(threads), &format!("glint sums {i}"))
    });
    let roots: Vec<_> = table
        .iter()
        .zip(&sums)
        .enumerate()
        .map(|(i, (l, s))| {
            let a = l.direction_to_light.normalize();
            upload(
                &[glint::Root {
                    set: lighting.light_set(),
                    sums: s.gpu(),
                    wo: [-a.x, a.y, -a.z, 0.0],
                    light: i as u32,
                    samples_per_thread: per_thread,
                    alpha: 0.1,
                    seed: 5,
                }],
                "glint root",
            )
        })
        .collect();
    let mut list = render().command_list().unwrap();
    lighting.record(&mut list, &scene.pass([0.0; 3])).unwrap();
    compute_barrier(&mut list);
    let p = pipeline(&glint::MODULE, "main");
    for root in &roots {
        list.dispatch(&p, root.gpu(), [threads / 64, 1, 1]);
    }
    finish(list);

    let n = f64::from(threads) * f64::from(per_thread);
    for (i, s) in sums.iter().enumerate() {
        let mut t = [0.0f64; 4];
        for v in s.as_slice().unwrap() {
            for k in 0..4 {
                t[k] += f64::from(v[k]);
            }
        }
        let mean = |k: usize| t[k] / n;
        let error = |k: usize| ((t[k + 1] / n - mean(k).powi(2)) / n).sqrt();
        let (nee, bsdf) = (mean(0), mean(2));
        let sigma = (error(0).powi(2) + error(2).powi(2)).sqrt();
        assert!(nee > 0.0, "light {i}: no glint");
        assert!(
            (nee - bsdf).abs() < 4.0 * sigma,
            "light {i}: NEE {nee} against BSDF {bsdf} (sigma {sigma})"
        );
    }
    assert_clean();
}

#[test]
fn stock_height_fog_matches_a_numerical_integral() {
    let (density, base, falloff) = (2e-3f64, 50.0, 200.0);
    let fog = upload(
        &[[density as f32, base as f32, falloff as f32, 0.0]],
        "fog data",
    );
    let mut rays: Vec<[f32; 8]> = Vec::new();
    for y0 in [-100.0f32, 0.0, 50.0, 300.0, 2000.0] {
        for dy in [1.0f32, 0.5, 0.05, 1e-4, 0.0, -1e-4, -0.3, -1.0] {
            let d = Vec3::new((1.0 - dy * dy).sqrt(), dy, 0.0);
            for t in [1.0f32, 300.0, 20000.0, f32::INFINITY] {
                if t.is_infinite() && dy <= 0.0 {
                    continue;
                }
                rays.push([0.0, y0, 0.0, t, d.x, d.y, d.z, 0.0]);
            }
        }
    }
    let n = 8192usize;
    let cosines: Vec<f32> = (0..=n)
        .map(|k| 1.0 - 2.0 * (k as f64 / n as f64).powi(4))
        .map(|c| c as f32)
        .collect();
    let rays_gpu = upload(&rays, "rays");
    let cos_gpu = upload(&cosines, "cosines");
    let transmittance = readback::<f32>(rays.len() as u64, "transmittance");
    let diameters = [5.0f32, 20.0, 50.0];
    let phases: Vec<_> = diameters
        .iter()
        .map(|_| readback::<f32>(cosines.len() as u64, "phase"))
        .collect();
    let roots: Vec<_> = diameters
        .iter()
        .zip(&phases)
        .map(|(&d, phase)| {
            upload(
                &[fog_probe::Root {
                    fog: fog.gpu().address().0,
                    rays: rays_gpu.gpu().cast(),
                    transmittance: transmittance.gpu(),
                    cosines: cos_gpu.gpu(),
                    phase: phase.gpu(),
                    ray_count: rays.len() as u32,
                    cosine_count: cosines.len() as u32,
                    diameter_um: d,
                    _pad0: 0,
                    _pad1: 0,
                    _pad2: 0,
                }],
                "fog root",
            )
        })
        .collect();
    let p = pipeline(&fog_probe::MODULE, "main");
    let mut list = render().command_list().unwrap();
    for root in &roots {
        list.dispatch(&p, root.gpu(), [(cosines.len() as u32).div_ceil(64), 1, 1]);
    }
    finish(list);

    let extinction = |h: f64| density * (-(h - base) / falloff).exp();
    for (ray, &got) in rays.iter().zip(transmittance.as_slice().unwrap()) {
        let (y0, dy) = (f64::from(ray[1]), f64::from(ray[5]));
        let t = if ray[3].is_infinite() {
            40.0 * falloff / dy
        } else {
            f64::from(ray[3])
        };
        // Simpson's rule along the ray.
        let steps = 20_000;
        let h = t / f64::from(steps);
        let depth: f64 = (0..=steps)
            .map(|k| {
                let w = if k == 0 || k == steps {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                w * extinction(y0 + dy * h * f64::from(k))
            })
            .sum::<f64>()
            * h
            / 3.0;
        let expected = (-depth).exp();
        let got = f64::from(got);
        if expected > 1e-20 {
            assert!(
                (got / expected - 1.0).abs() < 1e-3,
                "ray {ray:?}: {got} against {expected}"
            );
        } else {
            assert!(got < 1e-15, "ray {ray:?}: {got} against {expected}");
        }
    }
    for (d, phase) in diameters.iter().zip(&phases) {
        let p = phase.as_slice().unwrap();
        let integral: f64 = (0..n)
            .map(|k| {
                let dc = f64::from(cosines[k]) - f64::from(cosines[k + 1]);
                0.5 * dc * (f64::from(p[k]) + f64::from(p[k + 1]))
            })
            .sum::<f64>()
            * 2.0
            * PI;
        assert!(
            (integral - 1.0).abs() < 0.01,
            "fog phase at {d} um integrates to {integral}"
        );
    }
    assert_clean();
}
