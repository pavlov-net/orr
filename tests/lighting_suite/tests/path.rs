//! The path kernel on the bed's analytic scenes: the furnace, convergence, the three
//! estimators against each other, pixel subsets, directional lights, ray counts, ray
//! origins, the thin lens and the background layer behind foreground, emissive particles as
//! lights, and a glossy reflection of a textured emitter under a mip bias.

use lighting_suite::bed::{
    Accumulated, Analytic, BLACK_SPHERE, BUMPY_FLOOR, Bed, COATED_EMITTER, CONVERGES, EMITTER,
    EMITTER_FIELD, EMITTER_LUMINANCE, EXTENT, FLOOR, FURNACE_RADIANCE, FloorDecal, FrostGuide,
    GLASS_SPHERE, GLOSSY_FLOOR, GLOSSY_MIRROR, Gate, Item, LAYERED_SPHERE, LIGHT_FLOOR, MIRROR,
    NEAR, Particle, ParticleLook, Paths, QUADRANT_EMITTER, RT_RANGE, SKINNED_EMITTER, SKY,
    SMOOTH_FLOOR, SUN, Spec, StrandRow, TILED_FLOOR, TINTED_FLOOR, TRANSLUCENT_SHEET, TROUGH,
    WATER_BOX, WHITE_FLOOR, WHITE_FLOOR_ALBEDO, assert_close, assert_converges, assert_gate,
    assert_renders_alike, assert_within_noise, glass_scene, image_mean, light_bed, luminance,
    mean_where, occluded_light_spec, particle_bed, pixel_of, plume_bed, producer_slab_bed,
    reference, render_paths, slab_spec, surface_mean,
};
use lighting_suite::shaders::origins;
use lighting_suite::welch::{assert_mean, assert_same_mean};
use lighting_suite::{
    assert_clean, device, pipeline, read, readback, render, run, texture, upload,
};
use orr_color::rec709_to_rec2020;
use orr_gpu::{Hazards, KernelSet, Stages, TextureIndex};
use orr_lighting::LocalLights;
use orr_lighting::path_may::MAY_VIEW;
use orr_lighting::{
    CausticSettings, DofBackgroundPass, LightReuse, LightSetGpu, LightingDebugView, OriginProbes,
    ReferenceSettings, SceneLightingSettings, ThinLens, ViewLighting,
};
use orr_math::{Affine3, DVec3, Mat3, Quat, Vec2, Vec3};
use orr_scene::{DirectionalLight, DiscProfile, Light, LightId};
use orr_scene::{
    Dome, GroupKind, GroupWriter, InstanceFlags, InstancesDesc, MediumProxy, MediumProxyId,
    Opacity, Projection, ProxyDensity, RendererDesc, SceneFeatures, TransformGroupDesc,
};

fn paths(settings: ViewLighting) -> Paths {
    Paths::new(&KernelSet::default(), settings)
}

fn debug(view: LightingDebugView, max_bounces: u32) -> ViewLighting {
    ViewLighting {
        debug_view: view,
        ..reference(max_bounces)
    }
}

fn uniform_disc(direction: Vec3, illuminance: f32, angular_radius: f32) -> DirectionalLight {
    DirectionalLight {
        direction_to_light: direction.normalize(),
        illuminance: Vec3::splat(illuminance),
        angular_radius,
        disc: DiscProfile::Uniform,
    }
}

fn directional(direction: Vec3, illuminance: f32, angular_radius: f32) -> Light {
    Light::Directional(uniform_disc(direction, illuminance, angular_radius))
}

fn at(model: &'static str, linear: Mat3, at: Vec3) -> Item {
    Item { model, linear, at }
}

fn sphere_on_ground(lights: Vec<Light>, environment: Option<[f32; 3]>) -> Spec {
    Spec {
        lights,
        environment,
        ..Analytic::SunAndGround.spec()
    }
}

#[test]
fn an_albedo_one_sphere_in_a_uniform_environment_returns_the_environment() {
    let mut bed = Bed::new(Analytic::Furnace);
    let p = paths(reference(6));
    let image = render_paths(&mut bed, &p, 64, 1);
    let expected = FURNACE_RADIANCE.map(f64::from);
    assert_close("furnace sphere", surface_mean(&image), expected, 0.005);
    assert_close(
        "furnace sky",
        mean_where(&image, |p| p[3] < 0.5),
        expected,
        1e-3,
    );
    assert_clean();
}

/// The reference keeps what the HDR ceiling clips from real time: at a pre-exposure that puts the
/// furnace's sky past the largest half, its sky comes out as it is where a real-time view's sits
/// at the ceiling, and a NaN pre-exposure reaches its pixels as NaN where real time shows black.
/// An emitter the camera sees past what the G-buffer's emission holds comes out as it is too.
#[test]
fn the_reference_keeps_what_the_hdr_ceiling_clips() {
    // `apply_hdr_ceiling`'s largest channel.
    const CEILING: f64 = 16384.0;
    const PRE_EXPOSURE: f32 = 128.0;
    let mut bed = Bed::new(Analytic::Furnace);
    let (exact, real_time) = (paths(reference(6)), paths(ViewLighting::default()));
    let sky = |image: &Accumulated| mean_where(image, |p| p[3] < 0.5);
    bed.set_pre_exposure(PRE_EXPOSURE);
    let expected = FURNACE_RADIANCE.map(|c| f64::from(c * PRE_EXPOSURE));
    assert_close(
        "reference sky",
        sky(&render_paths(&mut bed, &exact, 1, 1)),
        expected,
        1e-3,
    );
    assert_close(
        "real-time sky",
        sky(&render_paths(&mut bed, &real_time, 1, 1)),
        [CEILING; 3],
        0.0,
    );
    bed.set_pre_exposure(f32::NAN);
    let image = render_paths(&mut bed, &exact, 1, 1);
    let finite = image
        .mean
        .iter()
        .filter(|p| p[..3].iter().any(|c| !c.is_nan()))
        .count();
    assert_eq!(
        finite, 0,
        "{finite} reference pixels hold a number under a NaN pre-exposure"
    );
    let image = render_paths(&mut bed, &real_time, 1, 1);
    let lit = image.mean.iter().filter(|p| p[..3] != [0.0; 3]).count();
    assert_eq!(
        lit, 0,
        "{lit} real-time pixels hold light under a NaN pre-exposure"
    );
    drop(bed);

    // Past the largest rgb9e5 value, 65408, which the G-buffer's emission is packed in.
    const LAMP_PRE_EXPOSURE: f32 = 4096.0;
    let mut lamp = Bed::with(Spec {
        copies: vec![at(LIGHT_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 5.0, 0.01),
        target: Vec3::ZERO,
        fov_y: 0.3,
        focus: None,
    });
    lamp.set_pre_exposure(LAMP_PRE_EXPOSURE);
    let [w, h] = EXTENT;
    let seen = render_paths(&mut lamp, &exact, 1, 1).around(Vec2::new(w as f32, h as f32) * 0.5, 2);
    assert_close(
        "emitter seen directly",
        seen,
        [f64::from(EMITTER_LUMINANCE * LAMP_PRE_EXPOSURE); 3],
        1e-4,
    );
    assert_clean();
}

/// The paths trace a view's camera rays in place of the raster: their hits, the paths' first
/// vertices, write the G-buffer the guides and the update paths read, and the view of a sphere on
/// the ground under a sun and a sky, of an alpha-tested quad over it, and of the Cornell box, whose
/// emissive quad the camera sees, comes out as the rastered one does.
#[test]
fn traced_camera_rays_render_what_the_raster_draws() {
    let raster = paths(ViewLighting::default());
    let traced = paths(ViewLighting {
        traced_primary: true,
        ..ViewLighting::default()
    });
    for (scene, pre_exposure) in [
        (Analytic::SunAndGround, 1.0 / 64.0),
        (Analytic::AlphaQuad, 1.0 / 64.0),
        (Analytic::CornellBox, 1.0),
    ] {
        let mut bed = Bed::new(scene);
        bed.set_pre_exposure(pre_exposure);
        assert_renders_alike(&format!("{scene:?}"), &mut bed, &raster, &traced);
    }
    assert_clean();
}

/// The converged reference of `bed`'s scene: `frames` frames of `reference(bounces)`.
fn truth(bed: &mut Bed, bounces: u32, frames: u32) -> Accumulated {
    render_paths(bed, &paths(reference(bounces)), frames, 7)
}

/// Real-time paths converge to the reference on an alpha-tested quad, up to the world cache's
/// bias.
#[test]
#[ignore = "superseded by scene S19; deleted once it lands"]
fn real_time_paths_converge_on_an_alpha_tested_quad() {
    let mut bed = Bed::new(Analytic::AlphaQuad);
    // At a pre-exposure of 1 the sunlit ground passes the HDR ceiling, which would clip the
    // samples that draw the sun.
    bed.set_pre_exposure(1.0 / 64.0);
    let truth = truth(&mut bed, 12, 1024);
    assert_converges(
        "alpha quad",
        &mut bed,
        &paths(ViewLighting::default()),
        &truth,
        CONVERGES,
    );
    assert_clean();
}

/// The ray origin bias view, which a callable of the first vertex alone draws, draws nothing: two
/// seeds show the same image, the offset of each surface pixel's ray origin, which is off the
/// surface. The reference, whose paths trace their own camera rays, shows it of the G-buffer's
/// surfaces as real time does.
#[test]
fn the_origin_bias_view_draws_the_first_vertex_alone() {
    let mut bed = Bed::new(Analytic::CornellBox);
    for (what, settings) in [
        ("real time", ViewLighting::default()),
        ("reference", reference(1)),
    ] {
        let origin_bias = paths(ViewLighting {
            debug_view: LightingDebugView::RayOriginBias,
            ..settings
        });
        let a = render_paths(&mut bed, &origin_bias, 1, 1);
        let b = render_paths(&mut bed, &origin_bias, 1, 2);
        assert!(a.mean == b.mean, "{what}: the view differs by seed");
        let surface: Vec<f32> = a.mean.iter().filter(|p| p[3] > 0.5).map(|p| p[0]).collect();
        assert!(!surface.is_empty(), "{what}: no surface pixel");
        let low = surface.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(low > 0.0, "{what}: a surface pixel's origin {low} m off it");
    }
    assert_clean();
}

/// Real-time paths converge to the reference through the lobes a plain surface lacks, through the
/// stages the pipeline's table makes for them and its first vertex: a sphere under a coat, a fuzz
/// and a thin film, and a thin-walled sheet whose subsurface carries the sun's light through it,
/// seen from its shaded side.
#[test]
#[ignore = "superseded by scenes S02, S07, S09, S11 and S16; deleted once they land"]
fn real_time_paths_converge_through_coats_fuzz_films_and_thin_walls() {
    let mut bed = Bed::with(Spec {
        copies: vec![
            at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            at(LAYERED_SPHERE, Mat3::IDENTITY, Vec3::new(-1.2, 1.0, 0.0)),
            at(TRANSLUCENT_SHEET, Mat3::IDENTITY, Vec3::new(1.0, 1.1, 0.0)),
        ],
        eye: Vec3::new(0.0, 1.5, -4.0),
        target: Vec3::new(0.0, 0.9, 0.0),
        ..Analytic::SunAndGround.spec()
    });
    bed.set_pre_exposure(1.0 / 64.0);
    let truth = truth(&mut bed, 12, 1024);
    let real_time = paths(ViewLighting::default());
    assert_converges(
        "layered sphere and translucent sheet",
        &mut bed,
        &real_time,
        &truth,
        CONVERGES,
    );
    assert_clean();
}

/// Real-time paths converge to the reference through glass, in six cases: a solid slab and a
/// tinted one under the sky, from camera rays that the layer guides trace, and with the
/// frosted-glass pass over a rough one; two thin-walled panes, one behind the other, whose sunlit
/// shadow a shadow ray's walk crosses one after the other; a glass sphere that focuses the sun's
/// caustic photons on the floor; a dispersive sphere that splits paths by wavelength; and an eye
/// inside water, whose interiors start the path. Only the sphere's scene gathers caustic photons.
/// Runs the cases `run`, in that order.
fn glass_cases(run: std::ops::Range<usize>) {
    let [slabs, frosted, lens, pane, prism, water] =
        ["slabs", "frosted", "lens", "pane", "prism", "water"].map(glass_scene);
    // Each case's scene, whether its eye lies in the water, and whether it gathers caustic
    // photons and runs the frosted-glass pass.
    for (what, spec, under_water, photons, frost) in [
        ("slabs", slabs, false, false, false),
        ("frosted slab", frosted, false, false, true),
        ("panes", pane, false, false, false),
        ("caustic of a sphere", lens, false, true, false),
        ("dispersive sphere", prism, false, false, false),
        ("eye in water", water, true, false, false),
    ]
    .into_iter()
    .skip(run.start)
    .take(run.len())
    {
        let mut bed = Bed::with(spec);
        bed.set_pre_exposure(1.0 / 64.0);
        if !photons {
            let no_photons = SceneLightingSettings {
                caustics: CausticSettings {
                    photons: 0,
                    ..bed.lighting.settings().caustics
                },
                ..*bed.lighting.settings()
            };
            bed.lighting.set_settings(&no_photons).unwrap();
        }
        let camera_medium = under_water.then(|| bed.material(WATER_BOX));
        let truth = render_paths(
            &mut bed,
            &paths(ViewLighting {
                camera_medium,
                ..reference(12)
            }),
            1024,
            7,
        );
        let mut real_time = paths(ViewLighting {
            camera_medium,
            ..ViewLighting::default()
        });
        if frost {
            real_time.frost_guide = Some(FrostGuide::new(0.25));
        }
        assert_converges(what, &mut bed, &real_time, &truth, CONVERGES);
    }
    assert_clean();
}

/// The cases of [`glass_cases`] with glass in the open.
#[test]
#[ignore = "superseded by scenes S02, S07, S09, S11 and S16; deleted once they land"]
fn real_time_paths_converge_through_glass() {
    glass_cases(0..3);
}

/// The cases of [`glass_cases`] whose glass focuses photons and splits wavelengths.
#[test]
fn real_time_paths_converge_through_caustics_and_dispersion() {
    glass_cases(3..5);
}

/// The case of [`glass_cases`] with water around the eye.
#[test]
fn real_time_paths_converge_through_an_interior_around_the_eye() {
    glass_cases(5..6);
}

/// The relative error of `a`'s mean luminance against `truth`'s, and the largest of its 4x4
/// blocks' in size.
fn mean_and_worst_block(a: &Accumulated, truth: &Accumulated) -> (f64, f64) {
    let [w, h] = EXTENT;
    let (mut sum, mut sum_truth) = (0.0, 0.0);
    let mut blocks = [[(0.0f64, 0.0f64); 4]; 4];
    for y in 0..h {
        for x in 0..w {
            let i = (y * w + x) as usize;
            let (l, t) = (luminance(&a.mean[i]), luminance(&truth.mean[i]));
            sum += l;
            sum_truth += t;
            let b = &mut blocks[(y * 4 / h) as usize][(x * 4 / w) as usize];
            b.0 += l;
            b.1 += t;
        }
    }
    let worst = blocks
        .iter()
        .flatten()
        .map(|&(l, t)| ((l - t) / t).abs())
        .fold(0.0, f64::max);
    ((sum - sum_truth) / sum_truth, worst)
}

/// A milky slab and a cloud on the floor under the sun and the sky, whose interiors scatter and
/// walk. In real time a scatter ends its path in the world cache, whose bias keeps the image
/// within a looser bound of the reference than the CPU walks' checks of the reference
/// (`subsurface.rs`) hold it to.
#[test]
fn real_time_paths_converge_through_scattering_interiors() {
    let mut bed = Bed::with(glass_scene("milk"));
    bed.set_pre_exposure(1.0 / 64.0);
    let no_photons = SceneLightingSettings {
        caustics: CausticSettings {
            photons: 0,
            ..bed.lighting.settings().caustics
        },
        ..*bed.lighting.settings()
    };
    bed.lighting.set_settings(&no_photons).unwrap();
    let truth = render_paths(&mut bed, &paths(reference(3)), 1024, 7);
    let real_time = paths(ViewLighting::default());
    render_paths(&mut bed, &real_time, 32, 3);
    let (mean, worst) = mean_and_worst_block(&render_paths(&mut bed, &real_time, 256, 13), &truth);
    assert!(
        mean.abs() < 0.03 && worst < 0.2,
        "milky slab and cloud in real time: mean {mean:+.4}, worst block {worst:.4}"
    );
    assert_clean();
}

/// Real-time paths converge to the reference where the sun bends through solid glass and a
/// coated emitter's light passes its coat: a tinted slab over the floor under the sun and a sky,
/// whose shadow the sun's light through both faces fills by manifold next-event estimation, by
/// BSDF rays that its estimate leaves to them, and by caustic photons, beside an emitter with a
/// coat and fuzz.
#[test]
fn real_time_paths_converge_through_solid_glass_and_coated_emitters() {
    let mut bed = Bed::with(slab_spec(true));
    bed.set_pre_exposure(1.0 / 64.0);
    let truth = truth(&mut bed, 12, 1024);
    let real_time = paths(ViewLighting::default());
    assert_converges(
        "slab and coated emitter",
        &mut bed,
        &real_time,
        &truth,
        CONVERGES,
    );
    assert_clean();
}

/// Solid glass that a producer entry shows lights the floor under it through the pipelines made
/// for exactly what the scene may meet as the same glass on a copy does: the entry's glass, whose
/// material bounds an interior, ends a shadow ray and is solid to the manifold walk's face rays,
/// so the sun's light through both of its faces fills the slab's shadow by manifold next-event
/// estimation and BSDF rays leave it to it.
#[test]
fn solid_glass_on_a_producer_entry_lights_the_floor_as_on_a_copy() {
    let mut specialized = paths(ViewLighting::default());
    specialized.specialize = true;
    let mut copy = Bed::with(slab_spec(false));
    let mut producer = producer_slab_bed();
    for bed in [&mut copy, &mut producer] {
        bed.set_pre_exposure(1.0 / 64.0);
        render_paths(bed, &specialized, 32, 3);
    }
    let shown = render_paths(&mut producer, &specialized, 32, 1);
    let same_seed = render_paths(&mut copy, &specialized, 32, 1);
    let noise = render_paths(&mut copy, &specialized, 32, 2);
    assert_within_noise("producer slab", &shown, &same_seed, &noise, 1.25);
    assert_clean();
}

/// Real-time paths converge to the reference through what lies in front of a hit and along a
/// ray: a floor under six stacked emissive particles, which rays from the floor meet in more than
/// one batch of layers; a sphere and a rect light over a glossy floor, which BSDF rays meet
/// through the lights' proxies; and the sun through a smoke plume's medium proxy, whose volume
/// shadow rays march.
#[test]
fn real_time_paths_converge_through_particles_light_proxies_and_media() {
    let real_time = paths(ViewLighting::default());
    let scenes: [(&str, &dyn Fn() -> Bed, f32); 3] = [
        ("particles", &particle_bed, 1.0),
        ("sphere and rect lights", &light_bed, 1.0),
        ("smoke plume", &plume_bed, 1.0 / 64.0),
    ];
    for (what, make, pre_exposure) in scenes {
        let mut bed = make();
        bed.set_pre_exposure(pre_exposure);
        let truth = truth(&mut bed, 12, 1024);
        assert_converges(what, &mut bed, &real_time, &truth, CONVERGES);
    }
    assert_clean();
}

#[test]
fn reference_error_halves_with_four_times_the_frames() {
    let mut bed = Bed::new(Analytic::CornellBox);
    let p = paths(reference(4));
    let truth = render_paths(&mut bed, &p, 256, 100);
    let mut error =
        |frames, seed| rms_difference(&render_paths(&mut bed, &p, frames, seed), &truth);
    let e4 = error(4, 1);
    let e16 = error(16, 2);
    assert!(
        e4 / e16 > 1.7,
        "rms error {e4} at 4 frames and {e16} at 16 frames"
    );
    assert_clean();
}

#[test]
fn half_the_pixels_trace_half_the_rays_and_converge_to_every_pixel() {
    let mut bed = Bed::new(Analytic::CornellBox);
    let subset = |p| ViewLighting {
        pixel_fraction: p,
        ..reference(4)
    };
    let every = image_mean(&render_paths(&mut bed, &paths(subset(1.0)), 256, 1));
    let half = image_mean(&render_paths(&mut bed, &paths(subset(0.5)), 256, 2));
    assert_close("half the pixels", half, every, 0.01);
    let mut rays = |p| {
        let settings = ViewLighting {
            debug_view: LightingDebugView::RaysPerPixel,
            ..subset(p)
        };
        image_mean(&render_paths(&mut bed, &paths(settings), 8, 3))[0]
    };
    // Every pixel traces its camera ray, and the path past its first hit runs on the share.
    let ratio = (rays(0.5) - 1.0) / (rays(1.0) - 1.0);
    assert!(
        (0.45..0.55).contains(&ratio),
        "rays per pixel ratio {ratio} past the camera ray"
    );
    assert_clean();
}

#[test]
fn next_event_and_bsdf_estimators_agree_with_their_combination() {
    let spec = sphere_on_ground(
        vec![directional(Vec3::new(0.4, 0.8, 0.3), 500.0, 0.15)],
        Some(SKY.map(|c| c / 50.0)),
    );
    let mut bed = Bed::with(spec);
    let full = image_mean(&render_paths(&mut bed, &paths(reference(2)), 128, 1));
    let nee = render_paths(
        &mut bed,
        &paths(debug(LightingDebugView::NeeOnly, 2)),
        128,
        2,
    );
    let bsdf = render_paths(
        &mut bed,
        &paths(debug(LightingDebugView::BsdfOnly, 2)),
        512,
        3,
    );
    assert_close("next-event only", image_mean(&nee), full, 0.01);
    assert_close("BSDF only", image_mean(&bsdf), full, 0.01);
    assert_clean();
}

/// A point light, which no ray meets, lights the scene as a sphere of 5 mm and the same
/// intensity does, which next-event estimation and the scatter's rays share: next-event
/// estimation carries the point whole.
#[test]
fn a_point_light_lights_as_a_small_sphere_of_its_intensity() {
    let position = DVec3::new(1.5, 2.5, 1.2);
    let intensity = Vec3::new(40.0, 30.0, 20.0);
    let mut means = Vec::new();
    for light in [
        Light::Point {
            position,
            intensity,
            shaping: None,
            shadows: true,
        },
        Light::Sphere {
            position,
            radius: 0.005,
            intensity,
            shaping: None,
            shadows: true,
        },
    ] {
        let mut bed = Bed::with(sphere_on_ground(vec![light], None));
        means.push(image_mean(&render_paths(
            &mut bed,
            &paths(reference(2)),
            128,
            1,
        )));
    }
    assert!(means[1].iter().all(|&c| c > 1e-3), "{means:?}");
    assert_close("point against sphere", means[0], means[1], 0.01);
    assert_clean();
}

/// A light that surfaces cast no shadow from lights a floor under a sphere in its way as it does
/// with the sphere gone, carried whole by next-event estimation; one with shadows leaves the
/// sphere's shadow. Smoke between the sphere and the floor, a medium, dims the light without
/// shadows as it dims the one with shadows and no sphere.
#[test]
fn surfaces_cast_no_shadow_from_a_light_without_shadows() {
    let position = DVec3::new(0.0, 6.0, 0.0);
    let intensity = Vec3::splat(400.0);
    let point = |shadows| Light::Point {
        position,
        intensity,
        shaping: None,
        shadows,
    };
    let sphere = |shadows| Light::Sphere {
        position,
        radius: 0.05,
        intensity,
        shaping: None,
        shadows,
    };
    // An absorbing slab 0.8 m thick under the sphere, over the view.
    let smoke = MediumProxy {
        position: DVec3::new(0.0, 3.4, 0.0),
        rotation: Quat::IDENTITY,
        scale: 1.0,
        density: ProxyDensity::Uniform {
            half_extent: Vec3::new(4.0, 0.4, 4.0),
        },
        extinction: Vec3::splat(0.5),
        albedo: Vec3::ZERO,
        anisotropy: 0.0,
    };
    let direct = |light, occluded, smoky: bool| {
        let mut bed = Bed::with(occluded_light_spec(light, occluded));
        if smoky {
            bed.set_medium_proxy(MediumProxyId(0), Some(smoke));
        }
        let p = paths(debug(LightingDebugView::DirectOnly, 1));
        image_mean(&render_paths(&mut bed, &p, 64, 1))
    };
    for (what, light) in [
        ("point", &point as &dyn Fn(bool) -> Light),
        ("sphere", &sphere),
    ] {
        let open = direct(light(true), false, false);
        assert_close(what, direct(light(false), true, false), open, 0.01);
        let shadowed = direct(light(true), true, false);
        assert!(
            shadowed[1] < 0.9 * open[1],
            "{what}: the sphere's shadow, {shadowed:?} against {open:?}"
        );
        let smoky = direct(light(true), false, true);
        assert_close(
            &format!("{what} through smoke"),
            direct(light(false), true, true),
            smoky,
            0.01,
        );
        assert!(
            smoky[1] < 0.85 * open[1],
            "{what}: the smoke, {smoky:?} against {open:?}"
        );
    }
    assert_clean();
}

#[test]
fn a_directional_light_glints_on_a_mirror_smooth_dielectric() {
    let to_light = Vec3::new(0.35, 0.876, 0.263).normalize();
    let spec = Spec {
        copies: vec![at(SMOOTH_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![directional(to_light, 1000.0, 0.05)],
        environment: None,
        eye: Vec3::new(-to_light.x, to_light.y, -to_light.z) * 3.0,
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let mut bed = Bed::with(spec);
    let image = render_paths(&mut bed, &paths(ViewLighting::default()), 4, 1);
    let disc = 1000.0 / (std::f64::consts::PI * 0.05f64.sin().powi(2));
    let brightest = image.mean.iter().map(luminance).fold(0.0, f64::max);
    assert!(
        brightest > 0.02 * disc,
        "brightest pixel {brightest} nits, disc {disc} nits"
    );
    assert_clean();
}

#[test]
fn grazing_normal_mapped_surfaces_have_no_black_texels() {
    let spec = Spec {
        copies: vec![at(BUMPY_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        eye: Vec3::new(0.0, 0.3, 5.0),
        target: Vec3::new(0.0, 0.0, -5.0),
        ..sphere_on_ground(vec![Light::Directional(SUN)], Some(SKY))
    };
    let mut bed = Bed::with(spec);
    bed.set_pre_exposure(1.0 / 64.0);
    let image = render_paths(&mut bed, &paths(ViewLighting::default()), 16, 1);
    let mut lit: Vec<f64> = image
        .mean
        .iter()
        .filter(|p| p[3] > 0.5)
        .map(luminance)
        .collect();
    lit.sort_by(f64::total_cmp);
    let median = lit[lit.len() / 2];
    let black = lit.iter().filter(|&&l| l <= 1e-3 * median).count();
    assert_eq!(
        black,
        0,
        "{black} of {} surface pixels are black",
        lit.len()
    );
    assert_clean();
}

#[test]
fn bright_and_faint_directional_lights_add_up() {
    let lights = [
        directional(Vec3::new(0.35, 0.876, 0.263), 100_000.0, 4.65e-3),
        directional(Vec3::new(-0.5, 0.6, 0.2), 100_000.0, 4.65e-3),
        directional(Vec3::new(0.1, 0.3, -0.9), 0.3, 4.65e-3),
    ];
    let p = paths(reference(3));
    let render_with = |lights: Vec<Light>| {
        let mut bed = Bed::with(sphere_on_ground(lights, None));
        bed.set_pre_exposure(1.0 / 64.0);
        image_mean(&render_paths(&mut bed, &p, 64, 1))
    };
    let all = render_with(lights.to_vec());
    let mut sum = [0.0; 3];
    for l in lights {
        let one = render_with(vec![l]);
        for c in 0..3 {
            sum[c] += one[c];
        }
    }
    assert_close("three lights against their sum", all, sum, 0.01);
    assert_clean();
}

/// A real-time pixel's radiance target holds the half nearest its light: a diffuse floor under a
/// sun with no disc to speak of, whose light is known, at pre-exposures that put it all over a
/// half's step.
#[test]
fn the_radiance_target_rounds_to_nearest() {
    let toward = Vec3::new(0.3, 0.8, -0.5).normalize();
    let lit =
        f64::from(WHITE_FLOOR_ALBEDO) / std::f64::consts::PI * 100_000.0 * f64::from(toward.y);
    let settings = ViewLighting {
        traced_primary: true,
        ..ViewLighting::default()
    };
    let mut worst = 0.0f64;
    for i in 0..12 {
        let pre_exposure = 1.0 / (64.0 + 5.3 * i as f32);
        let mut bed = Bed::with(Spec {
            copies: vec![at(WHITE_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
            lights: vec![directional(toward, 100_000.0, 1e-4)],
            environment: None,
            ..Analytic::SunAndGround.spec()
        });
        bed.set_pre_exposure(pre_exposure);
        let image = render_paths(&mut bed, &paths(settings), 1, 1);
        let pixel = (EXTENT[1] * 3 / 4 * EXTENT[0] + EXTENT[0] / 2) as usize;
        let want = lit * f64::from(pre_exposure);
        let step = 2f64.powi(want.log2().floor() as i32 - 10);
        worst = worst.max(((f64::from(image.mean[pixel][0]) - want) / step).abs());
    }
    assert!(
        worst < 0.6,
        "a stored radiance lies {worst} half steps from its value"
    );
    assert_clean();
}

#[test]
fn rays_leave_surfaces_from_the_origin_to_30_km() {
    let module = pipeline(&origins::MODULE, "main");
    let mut cases = Vec::new();
    let mut seed = 0x9e37_79b9u32;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 * 2.0 - 1.0
    };
    let mut push = |p: Vec3, plane: Vec3, n: Vec3, d: Vec3, policy: u32, error: f32, scale: f32| {
        cases.push(origins::OriginCase {
            position: p.to_array(),
            policy,
            plane_point: plane.to_array(),
            _pad: 0,
            geometric_normal: n.to_array(),
            error,
            dir: d.to_array(),
            scale,
        });
    };
    for distance in [0.0f32, 2_000.0, 30_000.0] {
        for i in 0..512u32 {
            let n = Vec3::new(next(), next(), next()).normalize();
            let d = Vec3::new(next(), next(), next()).normalize();
            let p = Vec3::new(next(), next(), next()).normalize() * distance
                + Vec3::new(next(), next(), next());
            let policy = i % 3;
            // The visible triangle's plane lies off the point along the normal, on either side.
            let plane = if policy == 2 {
                p - n * (next() * 0.05)
            } else {
                p
            };
            let scale = if i % 4 < 2 { 1.0 } else { 1_000.0 };
            let error = if i.is_multiple_of(2) { 0.0 } else { 0.01 };
            push(p, plane, n, d, policy, error, scale);
        }
    }
    let input = upload(&cases, "origin cases");
    let out = readback::<[f32; 4]>(cases.len() as u64, "origins");
    let root = upload(
        &[origins::Root {
            cases: input.gpu(),
            origins: out.gpu(),
            count: cases.len() as u32,
            _pad0: 0,
            _pad1: 0,
        }],
        "origins root",
    );
    let mut list = render().command_list().unwrap();
    list.dispatch(&module, root.gpu(), [cases.len().div_ceil(64) as u32, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);
    for (c, o) in cases.iter().zip(out.as_slice().unwrap()) {
        let p = DVec3::from(c.position.map(f64::from));
        let plane = DVec3::from(c.plane_point.map(f64::from));
        let o = DVec3::from([o[0], o[1], o[2]].map(f64::from));
        let n = DVec3::from(c.geometric_normal.map(f64::from)).normalize();
        let d = DVec3::from(c.dir.map(f64::from));
        let side = if n.dot(d) < 0.0 { -n } else { n };
        // Off the plane the ray leaves from: the visible triangle's, or the point's own.
        let from = if c.policy == 2 { plane } else { p };
        let moved = (o - from).dot(side);
        // Past the geometric error, where the policy clears it, and the rounding of coordinates
        // up to the point's magnitude and the scale, by a margin of ulps and no more.
        let error = if c.policy == 0 {
            f64::from(c.error)
        } else {
            0.0
        };
        let ulp = p.abs().max_element().max(f64::from(c.scale)) / 8_388_608.0;
        assert!(
            moved >= error + 32.0 * ulp && moved <= error + 512.0 * ulp,
            "{c:?}: origin {moved} m off the plane, {} ulps past the error",
            (moved - error) / ulp
        );
    }
    assert_clean();
}

/// Grazing shadow rays cast no self-intersection speckle across scales: close-up geometry, a
/// 1 km unsubdivided tilted quad crossing the origin, a tilted quad 500 m from the eye, and a
/// secondary reflection onto the 1 km quad, from both raster G-buffer first vertices and traced
/// hits; and a quad in a group anchored 20 km away is drawn within its rays' offset of where it
/// is traced.
#[test]
fn grazing_rays_cast_no_self_shadow_speckle_across_scales() {
    let angle = 3f32.to_radians();
    let tilt = Mat3::from_rotation_x(0.35) * Mat3::from_rotation_z(-0.27);
    let normal = (tilt * Vec3::Y).normalize();
    let tangent = (tilt * Vec3::Z).normalize();
    let sun = (tangent * angle.cos() + normal * angle.sin()).normalize();
    let cases = [
        (
            "close tilted quad",
            at(LIGHT_FLOOR, tilt * 0.25, Vec3::ZERO),
            Vec3::new(0.0, 0.3, -0.5),
            Vec3::ZERO,
        ),
        (
            "1 km tilted quad through origin",
            at(LIGHT_FLOOR, tilt * 500.0, Vec3::ZERO),
            Vec3::new(0.0, 1.0, -1.5),
            Vec3::ZERO,
        ),
        (
            "tilted quad 500 m from eye",
            at(LIGHT_FLOOR, tilt * 500.0, Vec3::ZERO),
            Vec3::new(0.0, 250.0, -500.0),
            Vec3::ZERO,
        ),
    ];
    let gbuffer_direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        max_bounces: 0,
        ..ViewLighting::default()
    };
    let traced_direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..reference(1)
    };
    for (name, copy, eye, target) in cases {
        let spec = Spec {
            copies: vec![copy],
            lights: vec![directional(sun, 1000.0, 4.65e-3)],
            environment: None,
            eye,
            target,
            fov_y: 0.8,
            focus: None,
        };
        let mut bed = Bed::with(spec);
        for (mode, settings) in [("gbuffer", gbuffer_direct), ("traced", traced_direct)] {
            let image = render_paths(&mut bed, &paths(settings), 4, 1);
            let lit: Vec<f64> = image
                .mean
                .iter()
                .filter(|p| p[3] > 0.5)
                .map(luminance)
                .collect();
            assert!(!lit.is_empty(), "{name} ({mode}): no surface pixels");
            let mean = lit.iter().sum::<f64>() / lit.len() as f64;
            assert!(
                mean > 0.0,
                "{name} ({mode}): surface is black (all pixels self-shadowed)"
            );
            let speckle = lit.iter().filter(|&&l| l < 0.25 * mean).count();
            assert_eq!(
                speckle,
                0,
                "{name} ({mode}): {speckle} of {} pixels shadowed themselves (mean {mean})",
                lit.len()
            );
        }
    }
    // A quad beside the eye in a group anchored 20 km away, its translation canceling the
    // anchor's distance: the raster's eye-relative frame places it where the traced frame does,
    // within the offset its rays leave by.
    let anchor = DVec3::new(20_000.123_456_789, 0.0, 0.0);
    let quad = Vec3::new(0.6, 0.0, 0.0);
    let face = Mat3::from_rotation_z(-1.2) * Mat3::from_rotation_x(0.2);
    let mut bed = Bed::with(Spec {
        copies: Vec::new(),
        lights: vec![directional(sun, 1000.0, 4.65e-3)],
        environment: None,
        eye: Vec3::new(1.512_345_7, 0.3, -0.3),
        target: quad,
        fov_y: 0.8,
        focus: None,
    });
    let model = bed.model(LIGHT_FLOOR);
    bed.write(|w| {
        let group = w
            .create_transform_group(&TransformGroupDesc {
                count: 1,
                writer: GroupWriter::Cpu,
                kind: GroupKind::Placements,
                anchor,
            })
            .unwrap();
        let at = (quad.as_dvec3() - anchor).as_vec3();
        w.transforms(group, 0, 1).unwrap()[0] =
            Affine3::from_mat3_translation(face * 0.05, at).into();
        w.add_instances(&InstancesDesc {
            model,
            copies: 1,
            transforms: group,
            first: 0,
            pose: None,
            material_set: None,
            flags: InstanceFlags::RASTER | InstanceFlags::RAY,
            rt_range: RT_RANGE,
            animation_range: 0.0,
            user_tag: 0,
        })
        .unwrap();
    });
    let direct = paths(gbuffer_direct);
    let mut probes = OriginProbes::default();
    let center = EXTENT.map(|e| e / 2);
    bed.accumulate(1, 1, &mut |list, f| {
        direct.record(list, f);
        let v = f.view;
        probes
            .record(
                device(),
                &KernelSet::default(),
                list,
                f.frame,
                v.scene,
                v.view,
                v.gbuffer,
                center,
            )
            .unwrap();
    });
    let probe = probes.take(bed.last_frame()).pop().unwrap();
    let g = probe.gpu;
    let wide = |v: [f32; 4]| DVec3::from([v[0], v[1], v[2]].map(f64::from));
    let traced = wide(g.camera_origin) + wide(g.camera_direction) * f64::from(g.traced.t);
    let apart = (traced - wide(g.position))
        .dot(wide(g.geometric_normal))
        .abs();
    assert!(
        g.traced.hit != 0 && apart < f64::from(g.offset),
        "the drawn quad lies {apart} m off its traced copy, past its rays' offset:\n{probe}"
    );
    // Secondary traced bounce: a mirror on the -Z side reflects the 1 km tilted quad under the
    // same 3-degree grazing sun, exercising bounce-1 ray_origin with large triangle origin_scale.
    let reflected = Spec {
        copies: vec![
            at(LIGHT_FLOOR, tilt * 500.0, Vec3::ZERO),
            at(
                MIRROR,
                Mat3::from_rotation_x(0.95) * 2.0,
                Vec3::new(0.0, 4.0, -6.0),
            ),
        ],
        lights: vec![directional(sun, 1000.0, 4.65e-3)],
        environment: None,
        eye: Vec3::new(0.0, 1.5, -4.0),
        target: Vec3::new(0.0, 4.0, -6.0),
        fov_y: 0.4,
        focus: None,
    };
    let mut bed = Bed::with(reflected);
    let image = render_paths(&mut bed, &paths(reference(2)), 4, 1);
    let lit: Vec<f64> = image
        .mean
        .iter()
        .filter(|p| p[3] > 0.5)
        .map(luminance)
        .collect();
    assert!(!lit.is_empty(), "reflected 1 km quad: no surface pixels");
    let mean = lit.iter().sum::<f64>() / lit.len() as f64;
    assert!(
        mean > 0.0,
        "reflected 1 km quad: surface is black (all pixels self-shadowed)"
    );
    let speckle = lit.iter().filter(|&&l| l < 0.25 * mean).count();
    assert_eq!(
        speckle,
        0,
        "reflected 1 km quad: {speckle} of {} pixels shadowed themselves (mean {mean})",
        lit.len()
    );
    assert_clean();
}

#[test]
fn a_coarser_traced_cut_casts_no_self_shadow_speckle() {
    let angle = 5f32.to_radians();
    let eye = Vec3::new(0.0, 3.0, -6.0);
    let fov_y = 0.8;
    // The view sees only the valley: the trough's near end lies below the frame.
    let spec = Spec {
        copies: vec![at(TROUGH, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![directional(
            Vec3::new(0.0, angle.sin(), angle.cos()),
            1000.0,
            4.65e-3,
        )],
        environment: None,
        eye,
        target: Vec3::new(0.0, 0.3, 0.0),
        fov_y,
        focus: Some((
            eye,
            Projection { fov_y, near: NEAR }.pixels_per_radian(EXTENT[1]),
        )),
    };
    // The raster draws the finest level; ray tracing holds the coarsest, whose error stays
    // under its threshold even at the trough's nearest point to the eye.
    let renderer = RendererDesc {
        raster_error_pixels: 0.01,
        rt_error_pixels: 16.0,
        ..RendererDesc::default()
    };
    let mut bed = Bed::with_renderer(spec, &renderer);
    let image = render_paths(
        &mut bed,
        &paths(debug(LightingDebugView::DirectOnly, 0)),
        4,
        1,
    );
    let lit: Vec<f64> = image
        .mean
        .iter()
        .filter(|p| p[3] > 0.5)
        .map(luminance)
        .collect();
    let mean = lit.iter().sum::<f64>() / lit.len() as f64;
    let speckle = lit.iter().filter(|&&l| l < 0.25 * mean).count();
    assert!(
        speckle * 1000 <= lit.len(),
        "{speckle} of {} pixels shadow themselves",
        lit.len()
    );
    let bias_paths = paths(debug(LightingDebugView::RayOriginBias, 0));
    let mut probes = OriginProbes::default();
    let center = EXTENT.map(|e| e / 2);
    let bias = bed.accumulate(1, 1, &mut |list, f| {
        bias_paths.record(list, f);
        let v = f.view;
        probes
            .record(
                device(),
                &KernelSet::default(),
                list,
                f.frame,
                v.scene,
                v.view,
                v.gbuffer,
                center,
            )
            .unwrap();
    });
    let probe = probes.take(bed.last_frame()).pop().unwrap();
    let g = probe.gpu;
    assert!(
        g.raster_error == 0.0 && g.traced_error > 2.0 * g.floor,
        "the traced cut is not coarser than the raster at the center pixel:\n{probe}"
    );
    let bias = surface_mean(&bias)[0];
    assert!(
        bias > 0.5 * f64::from(g.traced_error),
        "x1 offsets {bias} m on average against the traced cut's error {} m: the paths do not offset by it",
        g.traced_error
    );
    assert_clean();
}

/// Pearson correlation of `pairs`.
fn correlation(pairs: impl Iterator<Item = (f64, f64)> + Clone) -> f64 {
    let n = pairs.clone().count() as f64;
    let (ma, mb) = pairs
        .clone()
        .fold((0.0, 0.0), |(x, y), (a, b)| (x + a / n, y + b / n));
    let (mut ab, mut aa, mut bb) = (0.0, 0.0, 0.0);
    for (a, b) in pairs {
        ab += (a - ma) * (b - mb);
        aa += (a - ma) * (a - ma);
        bb += (b - mb) * (b - mb);
    }
    ab / (aa * bb).sqrt()
}

#[test]
fn noise_on_a_lit_plane_is_uncorrelated_across_pixels_and_frames() {
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: Some(SKY),
        eye: Vec3::new(0.0, 4.0, 1.0),
        target: Vec3::ZERO,
        fov_y: 0.6,
        focus: None,
    };
    let mut bed = Bed::with(spec);
    bed.set_pre_exposure(1.0 / 16.0);
    let p = paths(ViewLighting::default());
    let first = render_paths(&mut bed, &p, 1, 5);
    let second = bed.accumulate_from(1, 1, 5, &mut |list, f| p.record(list, f));
    let l = |a: &Accumulated, i: usize| luminance(&a.mean[i]);
    let [w, h] = EXTENT.map(|v| v as usize);
    let drawn = |i: usize| first.mean[i][3] > 0.5;
    let right = (0..w * h).filter(|&i| i % w + 1 < w && drawn(i) && drawn(i + 1));
    let down = (0..w * (h - 1)).filter(|&i| drawn(i) && drawn(i + w));
    let frames = (0..w * h).filter(|&i| drawn(i));
    let across = correlation(right.map(|i| (l(&first, i), l(&first, i + 1))));
    let below = correlation(down.map(|i| (l(&first, i), l(&first, i + w))));
    let over_time = correlation(frames.map(|i| (l(&first, i), l(&second, i))));
    for (what, r) in [("across", across), ("down", below)] {
        assert!(r.abs() < 0.05, "noise correlation {what}: {r}");
    }
    // Consecutive frames take consecutive points of each pixel's scrambled Sobol sequence,
    // which are stratified against each other: their correlation is negative by design.
    assert!(
        over_time < 0.05,
        "noise correlation frame to frame: {over_time}"
    );
    assert_clean();
}

#[test]
fn the_background_layer_sees_past_the_foreground_as_a_lens_does_without_it() {
    let lens = ThinLens {
        aperture_radius: 0.05,
        focus_distance: 5.0,
    };
    let background = Analytic::SunAndGround.spec();
    let mut without = Bed::with(background.clone());
    without.set_pre_exposure(1.0 / 64.0);
    let truth = render_paths(
        &mut without,
        &paths(ViewLighting {
            reference: Some(ReferenceSettings {
                lens: Some(lens),
                ..ReferenceSettings::default()
            }),
            ..reference(2)
        }),
        256,
        1,
    );
    drop(without);

    // A small mirror 1.2 m in front of the eye hides part of the sphere and the ground; its
    // shadow falls outside the view.
    let forward = (background.target - background.eye).normalize();
    let mut spec = background;
    spec.copies.push(Item {
        model: MIRROR,
        linear: Mat3::from_diagonal(Vec3::splat(0.3)),
        at: spec.eye + 1.2 * forward + Vec3::new(-0.25, 0.0, 0.0),
    });
    let mut with = Bed::with(spec);
    with.set_pre_exposure(1.0 / 64.0);
    let hidden = render_paths(&mut with, &paths(reference(2)), 16, 1);
    assert!(
        hidden.flip(&truth, 1.0 / 500.0).mean > 0.06,
        "the foreground hides too little of the background"
    );

    // Pixels left of `MARKED` start their background rays 2 m along the view axis, past the
    // mirror and before the ground.
    const MARKED: u32 = 96;
    let start = NEAR / 2.0;
    let mask: Vec<[f32; 4]> = (0..EXTENT[0] * EXTENT[1])
        .map(|i| {
            [
                if i % EXTENT[0] < MARKED { start } else { 0.0 },
                0.0,
                0.0,
                0.0,
            ]
        })
        .collect();
    let mask = texture(EXTENT[0], EXTENT[1], &mask, "dof mask");
    let focus = upload(&[lens.focus_distance], "focus distance");
    let mut layer_paths = paths(reference(2));
    layer_paths.dof_background = Some(DofBackgroundPass {
        mask: mask.index,
        aperture_radius: lens.aperture_radius,
        focus_distance: focus.gpu(),
    });
    with.accumulate_background_layer(true);
    let mut layer = render_paths(&mut with, &layer_paths, 256, 1);

    for (i, p) in layer.mean.iter_mut().enumerate() {
        if i as u32 % EXTENT[0] < MARKED {
            assert!(
                (0.0..=start * 1.001).contains(&p[3]),
                "pixel {i}: layer depth {} not past the mask's {start}",
                p[3]
            );
        } else {
            assert_eq!(*p, [0.0, 0.0, 0.0, -1.0], "unmarked pixel {i}");
            *p = truth.mean[i];
        }
    }
    let e = layer.flip(&truth, 1.0 / 500.0);
    assert!(
        e.mean < 0.06,
        "background layer against the lens reference without the foreground: {e:?}"
    );
    assert_clean();
}

/// A ring of colored sphere lights, two spots and three rects around the sphere on the
/// ground, under a dim sky and no directional light.
fn many_lights() -> Spec {
    let mut lights = Vec::new();
    for k in 0..24 {
        let a = f64::from(k) * std::f64::consts::TAU / 24.0;
        let r = 1.6 + 0.4 * f64::from(k % 3);
        let hue = Vec3::new(
            1.0 + (k % 2) as f32,
            1.0 + (k % 3) as f32 * 0.5,
            1.0 + (k % 5) as f32 * 0.25,
        );
        lights.push(Light::Sphere {
            position: DVec3::new(r * a.cos(), 0.3 + 0.2 * f64::from(k % 4), r * a.sin()),
            radius: 0.05,
            intensity: hue * (2.0 + (k % 7) as f32 * 3.0),
            shaping: None,
            shadows: true,
        });
    }
    for x in [-0.8f64, 0.8] {
        lights.push(Light::Sphere {
            position: DVec3::new(x, 2.5, 0.8),
            radius: 0.1,
            intensity: Vec3::splat(150.0),
            shaping: Some(orr_scene::Shaping {
                axis: Vec3::new(-x as f32 * 0.3, -1.0, -0.2).normalize(),
                cone_angle: 0.45,
                cone_softness: 1.0 / 3.0,
                focus: 0.0,
                focus_tint: Vec3::ZERO,
            }),
            shadows: true,
        });
    }
    for (k, z) in [-1.5f64, 0.0, 1.5].into_iter().enumerate() {
        lights.push(Light::Rect {
            center: DVec3::new(-2.5, 1.0, z),
            edge_x: Vec3::new(0.0, 0.0, 0.6),
            edge_y: Vec3::new(0.0, 0.4, 0.0),
            luminance: Vec3::splat(40.0 * (k + 1) as f32),
            shaping: None,
            shadows: true,
        });
    }
    Spec {
        lights,
        environment: Some(SKY.map(|c| c / 2000.0)),
        ..Analytic::SunAndGround.spec()
    }
}

/// Mean rgb of each quarter of the image.
fn quarter_means(a: &Accumulated) -> Vec<[f64; 3]> {
    tile_means(a, 2)
}

/// Mean rgb of each tile of the image cut into `n` x `n`, row by row.
fn tile_means(a: &Accumulated, n: usize) -> Vec<[f64; 3]> {
    let [w, h] = EXTENT.map(|e| e as usize);
    let mut out = Vec::new();
    for ty in 0..n {
        for tx in 0..n {
            let mut sum = [0.0f64; 3];
            for y in ty * h / n..(ty + 1) * h / n {
                for x in tx * w / n..(tx + 1) * w / n {
                    let p = a.mean[y * w + x];
                    for c in 0..3 {
                        sum[c] += f64::from(p[c]);
                    }
                }
            }
            out.push(sum.map(|s| s / (w * h / (n * n)) as f64));
        }
    }
    out
}

/// The view's local samplers draw a first vertex's lights by what its tile fed back, and the
/// direct light they give is the light the scene's selection gives without them: the first
/// vertices pick among the points each sampler drew for the frame.
#[test]
fn light_feedback_and_local_samplers_keep_direct_light_unbiased() {
    let mut bed = Bed::with(many_lights());
    let direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    };
    let by_power = SceneLightingSettings {
        feedback_share: 0.0,
        ..*bed.lighting.settings()
    };
    bed.lighting.set_settings(&by_power).unwrap();
    let plain = render_paths(
        &mut bed,
        &paths(ViewLighting {
            local_light_share: 0.0,
            ..direct
        }),
        96,
        1,
    );
    bed.lighting
        .set_settings(&SceneLightingSettings::default())
        .unwrap();
    let guided = render_paths(&mut bed, &paths(direct), 96, 2);
    let stats = bed.lighting.stats(bed.last_frame()).unwrap();
    assert!(stats.feedback_pixels > 0, "no pixel fed back a light");
    assert_close("image", image_mean(&guided), image_mean(&plain), 0.015);
    for (q, (g, p)) in quarter_means(&guided)
        .into_iter()
        .zip(quarter_means(&plain))
        .enumerate()
    {
        assert_close(&format!("quarter {q}"), g, p, 0.04);
    }
    assert_clean();
}

/// [`many_lights`] with a light of each other kind light reuse names its samples by: a point
/// light and an emissive quad, which the sphere shadows on the ground with the rest.
fn reuse_lights() -> Spec {
    let mut spec = many_lights();
    spec.lights.push(Light::Point {
        position: DVec3::new(-1.2, 1.4, 1.2),
        intensity: Vec3::splat(20.0),
        shaping: None,
        shadows: true,
    });
    spec.copies
        .push(at(EMITTER, Mat3::IDENTITY, Vec3::new(1.3, 1.9, -0.8)));
    spec
}

/// Reusing first-vertex light samples across pixels and frames leaves the direct light as drawing
/// each vertex's candidates afresh gives it, where no shadow ray drops samples ahead of the paths:
/// the reservoirs' weights hold the reuse's MIS weights, which weigh every pixel's and frame's
/// samples by targets that leave shadows out alike, and the first light's density is the
/// shading pixel's own. Tiles of the image hold the shadow edges the sphere casts from each kind
/// of light, where a reservoir that miscounts what its pixel's past or neighbors could have drawn
/// shows first.
#[test]
fn reused_first_vertex_lights_keep_direct_light_unbiased() {
    let mut bed = Bed::with(reuse_lights());
    let direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    };
    let fresh = render_paths(&mut bed, &paths(direct), 512, 1);
    // Reused samples last for frames and spread over pixels, so one run's mean wanders further
    // than its frame count suggests: the mean of a few short runs from seeds of their own.
    let reuse = paths(ViewLighting {
        light_reuse: Some(LightReuse {
            visibility: false,
            ..LightReuse::default()
        }),
        ..direct
    });
    let runs: Vec<Accumulated> = (0..4)
        .map(|k| render_paths(&mut bed, &reuse, 128, 2 + 10 * k))
        .collect();
    let mean_of = |v: Vec<[f64; 3]>| -> [f64; 3] {
        let n = v.len() as f64;
        v.into_iter()
            .fold([0.0; 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]])
            .map(|c| c / n)
    };
    let image = mean_of(runs.iter().map(image_mean).collect());
    assert_close("image", image, image_mean(&fresh), 0.015);
    for (t, f) in tile_means(&fresh, 4).into_iter().enumerate() {
        let r = mean_of(runs.iter().map(|a| tile_means(a, 4)[t]).collect());
        assert_close(&format!("tile {t}"), r, f, 0.06);
    }
    assert_clean();
}

/// Diagnostic, not a gate: each 4 x 4 tile's direct light (r + g + b) under light reuse with
/// each of its stages alone and together, without the visibility pass, against fresh candidates:
/// the ratio of means over several seeds, and in brackets the ratio's spread from seed to seed
/// over the root of the seeds (its standard error). A ratio off 1 by several standard errors is
/// bias.
#[test]
#[ignore = "diagnostic: run by hand with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
fn reused_first_vertex_light_tiles_by_stage() {
    let mut bed = Bed::with(reuse_lights());
    let direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    };
    let frames = 384;
    let seeds = 6;
    // Per seed, each tile's r + g + b.
    let mut runs_of = |light_reuse: Option<LightReuse>, first_seed: u32| -> Vec<Vec<f64>> {
        let lighting = ViewLighting {
            light_reuse,
            ..direct
        };
        (0..seeds)
            .map(|k| {
                let a = render_paths(&mut bed, &paths(lighting), frames, first_seed + 10 * k);
                tile_means(&a, 4)
                    .iter()
                    .map(|t| t[0] + t[1] + t[2])
                    .collect()
            })
            .collect()
    };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let fresh = runs_of(None, 1);
    let reuse = |temporal: bool, neighbors: u32, decorrelation: f32| {
        Some(LightReuse {
            temporal,
            neighbors,
            visibility: false,
            decorrelation,
            ..LightReuse::default()
        })
    };
    let configs = [
        ("fresh again", None),
        ("temporal", reuse(true, 0, 0.0)),
        ("spatial, 1 neighbor", reuse(false, 1, 0.0)),
        ("spatial, 3 neighbors", reuse(false, 3, 0.0)),
        ("both, 1 neighbor", reuse(true, 1, 0.0)),
        ("both, 3 neighbors", reuse(true, 3, 0.0)),
        (
            "defaults (both, 1 neighbor, decorrelation)",
            reuse(true, 1, 0.1),
        ),
    ];
    for (name, light_reuse) in configs {
        let runs = runs_of(light_reuse, 2);
        let cells: Vec<String> = (0..16)
            .map(|t| {
                let f: Vec<f64> = fresh.iter().map(|r| r[t]).collect();
                let r: Vec<f64> = runs.iter().map(|r| r[t]).collect();
                let (fm, rm) = (mean(&f), mean(&r));
                // Standard error of each mean, then of the ratio to first order.
                let se = |v: &[f64], m: f64| {
                    (v.iter().map(|x| (x - m) * (x - m)).sum::<f64>()
                        / ((v.len() - 1) * v.len()) as f64)
                        .sqrt()
                };
                let ratio = rm / fm;
                let error = ratio * ((se(&r, rm) / rm).powi(2) + (se(&f, fm) / fm).powi(2)).sqrt();
                format!("{ratio:.3} ({error:.3})")
            })
            .collect();
        println!("{name}:");
        for row in cells.chunks(4) {
            println!("  {}", row.join("  "));
        }
    }
    assert_clean();
}

/// Diagnostic, not a gate: how far one frame's direct light lies from the converged image, as
/// the mean over pixels and frames of the squared error over the converged value squared
/// (relative MSE), for fresh candidates and for light reuse, each past a warm-up that fills the
/// reuse's history. What a denoiser sees of each.
#[test]
#[ignore = "diagnostic: run by hand with --ignored --nocapture"]
#[allow(clippy::print_stdout)]
fn reused_first_vertex_light_noise() {
    for (scene, spec) in [
        ("31 lights", reuse_lights()),
        ("300 lights", crowded_lights()),
    ] {
        println!("{scene}:");
        light_noise(spec);
    }
}

/// [`reuse_lights`] with 270 more small sphere lights of many colors and powers scattered over
/// the ground around the sphere, so no few lights dominate any pixel.
fn crowded_lights() -> Spec {
    let mut spec = reuse_lights();
    for k in 0..270u32 {
        // A low-discrepancy scatter over a 4 m disc, at heights from 0.1 to 1.5 m.
        let a = f64::from(k) * 2.399_963;
        let r = 1.2 + 2.8 * (f64::from(k) / 270.0).sqrt();
        let hue = Vec3::new(
            1.0 + (k % 3) as f32,
            1.0 + (k % 5) as f32 * 0.5,
            1.0 + (k % 7) as f32 * 0.3,
        );
        spec.lights.push(Light::Sphere {
            position: DVec3::new(r * a.cos(), 0.1 + 0.2 * f64::from(k % 8), r * a.sin()),
            radius: 0.02,
            intensity: hue * (0.5 + (k % 11) as f32 * 0.6),
            shaping: None,
            shadows: true,
        });
    }
    spec
}

#[allow(clippy::print_stdout)]
fn light_noise(spec: Spec) {
    let mut bed = Bed::with(spec);
    let direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    };
    let converged = render_paths(&mut bed, &paths(direct), 2048, 1);
    let (warm, frames) = (40, 40);
    let reuse = |visibility: bool, neighbors: u32| {
        Some(LightReuse {
            visibility,
            neighbors,
            ..LightReuse::default()
        })
    };
    let configs = [
        ("fresh, 1 candidate", 1, None),
        ("fresh, 8 candidates", 8, None),
        ("fresh, 16 candidates", 16, None),
        ("fresh, 32 candidates", 32, None),
        ("reuse, 1 candidate", 1, reuse(true, 3)),
        ("reuse, 2 candidates", 2, reuse(true, 3)),
        ("reuse, 8 candidates", 8, reuse(true, 3)),
        ("reuse, 1 candidate, no visibility", 1, reuse(false, 3)),
        ("reuse, 1 candidate, 1 neighbor", 1, reuse(true, 1)),
        (
            "reuse, 1 candidate, 1 neighbor, no visibility",
            1,
            reuse(false, 1),
        ),
        (
            "reuse, 4 candidates, 1 neighbor, no visibility",
            4,
            reuse(false, 1),
        ),
    ];
    for (name, candidates, light_reuse) in configs {
        let p = paths(ViewLighting {
            primary_di_candidates: candidates,
            light_reuse: light_reuse.map(|r| LightReuse { candidates, ..r }),
            ..direct
        });
        render_paths(&mut bed, &p, warm, 2);
        let mut sum = 0.0f64;
        let mut count = 0u64;
        for k in 0..frames {
            let one = bed.accumulate_on(warm + k, 1, 2, &mut |list, f| p.record(list, f));
            for (a, c) in one.mean.iter().zip(&converged.mean) {
                let (a, c) = (f64::from(a[0] + a[1] + a[2]), f64::from(c[0] + c[1] + c[2]));
                if c > 1e-3 {
                    sum += (a - c) * (a - c) / (c * c);
                    count += 1;
                }
            }
        }
        println!("  {name}: relative MSE {:.4}", sum / count as f64);
    }
    assert_clean();
}

/// With the visibility pass, which drops samples shadows block before reuse spreads them, light
/// reuse darkens the lit side of shadow edges a little and no more: the image's direct light
/// stays near what fresh candidates give it.
#[test]
fn reused_first_vertex_lights_with_visibility_stay_near() {
    let mut bed = Bed::with(reuse_lights());
    let direct = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    };
    let fresh = render_paths(&mut bed, &paths(direct), 96, 1);
    let reused = render_paths(
        &mut bed,
        &paths(ViewLighting {
            light_reuse: Some(LightReuse {
                visibility: true,
                ..LightReuse::default()
            }),
            ..direct
        }),
        96,
        2,
    );
    assert_close("image", image_mean(&reused), image_mean(&fresh), 0.05);
    assert_clean();
}

/// Tiles of the bed view's local samplers that hold a slot for the light with feedback id `id`.
fn tiles_naming(bed: &Bed, id: u32) -> usize {
    let (local, [columns, rows]) = bed.view().local_lights();
    let tiles: Vec<LocalLights> = read(local, u64::from(columns * rows));
    tiles
        .iter()
        .filter(|t| t.lights[..t.count as usize].iter().any(|l| l.id == id))
        .count()
}

/// Each tile's lookup table in the bed view's local samplers holds what the host writes from the
/// tile's slots, and some tile holds an entry split into several slots.
fn assert_lookups(bed: &Bed) {
    let (local, [columns, rows]) = bed.view().local_lights();
    let tiles: Vec<LocalLights> = read(local, u64::from(columns * rows));
    let environment = read::<LightSetGpu>(bed.lighting.light_set(), 1)[0].candidate_count;
    let mut runs = 0;
    for (i, tile) in tiles.iter().enumerate() {
        let mut host = *tile;
        host.fill_lookup(environment);
        assert_eq!(tile.lookup, host.lookup, "tile {i}'s lookup table");
        assert_eq!(
            tile.environment_gain.to_bits(),
            host.environment_gain.to_bits(),
            "tile {i}'s environment gain"
        );
        // A split entry's lookup word has its top bit set.
        runs += tile
            .lookup
            .iter()
            .filter(|e| e[0] != u32::MAX && e[1] >> 31 != 0)
            .count();
    }
    assert!(runs > 0, "no tile split an entry into several slots");
}

/// A sphere light and the sky feed back from the ground they light, and the frame after the
/// light table and the emissive list grow finds both in the view's local samplers as the frame
/// before did: the environment's feedback id moved with the two, and the samplers read what
/// the view fed back by the ids of the tables it was written under. The scene's selection
/// still counts the feedback of the frame that grew the tables.
#[test]
fn a_views_light_feedback_follows_its_lights_as_the_light_tables_grow() {
    let lamp = |intensity: f32, x: f64| Light::Sphere {
        position: DVec3::new(x, 1.5, 1.0),
        radius: 0.1,
        intensity: Vec3::splat(intensity),
        shaping: None,
        shadows: true,
    };
    let mut bed = Bed::with(sphere_on_ground(
        vec![lamp(200.0, 0.0)],
        Some(SKY.map(|c| c / 20.0)),
    ));
    let p = paths(ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    });
    let environment =
        |bed: &Bed| read::<LightSetGpu>(bed.lighting.light_set(), 1)[0].candidate_count;
    bed.accumulate(4, 1, &mut |list, f| p.record(list, f));
    let held = environment(&bed);
    let before = [0, held].map(|id| tiles_naming(&bed, id));
    assert!(
        before.iter().all(|&tiles| tiles > 0),
        "tiles naming the lamp and the sky: {before:?}"
    );

    bed.add_light_at(1, LightId(40), lamp(0.0, 30.0));
    // A dark particle out of sight takes the emissive list's first entry.
    let speck = Particle {
        center: Vec3::new(0.0, -50.0, 0.0),
        size: 0.01,
    };
    let dark = ParticleLook {
        albedo: [0.0; 3],
        emission: [0.0; 3],
        opacity: 1.0,
        anisotropy: 0.0,
    };
    bed.set_particles(&[speck], dark, Opacity::Particle);
    bed.accumulate_on(4, 1, 1, &mut |list, f| p.record(list, f));
    let grown = environment(&bed);
    assert!(
        grown > held + 40,
        "the light table and the emissive list never grew"
    );
    let after = [0, grown].map(|id| tiles_naming(&bed, id));
    for (what, (before, after)) in ["lamp", "sky"]
        .into_iter()
        .zip(before.into_iter().zip(after))
    {
        assert!(
            2 * after > before,
            "{what}: {after} tiles name it after the table grew, {before} before"
        );
    }
    bed.accumulate_on(5, 1, 1, &mut |list, f| p.record(list, f));
    let stats = bed.lighting.stats(bed.last_frame()).unwrap();
    assert!(
        stats.feedback_pixels > 0,
        "no pixel of the frame that grew the table fed back a light"
    );
    assert_clean();
}

/// The share of each light of `lights` in each tile of the bed view's local samplers, all 0 where a
/// sampler holds no slot.
fn tile_shares<const N: usize>(bed: &Bed, lights: [u32; N]) -> Vec<[f64; N]> {
    let (local, [columns, rows]) = bed.view().local_lights();
    let tiles: Vec<LocalLights> = read(local, u64::from(columns * rows));
    tiles
        .iter()
        .map(|t| {
            let mut shares = [0.0; N];
            let mut below = 0;
            for l in &t.lights[..t.count as usize] {
                if let Some(k) = lights.iter().position(|&id| id == l.id) {
                    shares[k] += f64::from(l.cdf - below) / f64::from(u32::MAX);
                }
                below = l.cdf;
            }
            shares
        })
        .collect()
}

/// Where the paths trace the camera rays, the local samplers run before the frame's surfaces are
/// known and take the surfaces the last frame's camera rays met, found again along this frame's
/// rays: past a step of the camera sideways over a floor lit by a lamp on each side, each tile
/// shares its draws between the lamps as the raster view's tile does, which finds its surfaces in
/// the G-buffer. A tile between the lamps draws near evenly from both, so no test of which leads.
#[test]
fn a_traced_views_local_samplers_follow_a_camera_step() {
    let lamp = |x: f64| Light::Sphere {
        position: DVec3::new(x, 0.3, 0.0),
        radius: 0.05,
        intensity: Vec3::splat(20.0),
        shaping: None,
        shadows: true,
    };
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![lamp(-1.5), lamp(1.5)],
        environment: None,
        eye: Vec3::new(0.0, 2.5, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let step = Vec3::new(1.5, 0.0, 0.0);
    let [raster, traced] = [false, true].map(|traced| {
        let mut bed = Bed::with(spec.clone());
        let p = paths(ViewLighting {
            debug_view: LightingDebugView::DirectOnly,
            traced_primary: traced,
            ..ViewLighting::default()
        });
        render_paths(&mut bed, &p, 4, 1);
        bed.follow(spec.eye + step, spec.target + step, 4, &mut |list, f| {
            p.record(list, f);
        });
        tile_shares(&bed, [0, 1])
    });
    let lit = raster
        .iter()
        .filter(|t| t.iter().sum::<f64>() > 0.0)
        .count();
    let differ = raster
        .iter()
        .zip(&traced)
        .filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| (a - b).abs() > 0.5))
        .count();
    assert!(lit > 0, "no raster tile draws from a lamp");
    assert!(
        differ <= lit / 8,
        "{differ} of {lit} tiles share their draws between the lamps unlike the raster view's"
    );
    assert_clean();
}

/// The root mean square of the luminance difference of `a` and `b`.
fn rms_difference(a: &Accumulated, b: &Accumulated) -> f64 {
    let sum: f64 = a
        .mean
        .iter()
        .zip(&b.mean)
        .map(|(p, q)| (luminance(p) - luminance(q)).powi(2))
        .sum();
    (sum / a.mean.len() as f64).sqrt()
}

/// Where the paths trace the camera rays, the first vertices, which the camera rays' hits run,
/// draw from the local samplers too: the direct light they give agrees with the reference's, and
/// the samplers leave less noise than the scene's selection alone.
#[test]
fn traced_first_vertices_draw_from_the_local_samplers() {
    let mut bed = Bed::with(many_lights());
    let traced = |local_light_share| {
        paths(ViewLighting {
            debug_view: LightingDebugView::DirectOnly,
            traced_primary: true,
            local_light_share,
            ..ViewLighting::default()
        })
    };
    let guided = traced(0.5);
    let truth = render_paths(
        &mut bed,
        &paths(debug(LightingDebugView::DirectOnly, 1)),
        96,
        1,
    );
    let image = render_paths(&mut bed, &guided, 96, 2);
    assert_close("image", image_mean(&image), image_mean(&truth), 0.015);
    for (q, (g, t)) in quarter_means(&image)
        .into_iter()
        .zip(quarter_means(&truth))
        .enumerate()
    {
        assert_close(&format!("quarter {q}"), g, t, 0.04);
    }
    let noise = |bed: &mut Bed, p: &Paths| {
        let a = render_paths(bed, p, 16, 3);
        let b = render_paths(bed, p, 16, 4);
        rms_difference(&a, &b)
    };
    let with = noise(&mut bed, &guided);
    let without = noise(&mut bed, &traced(0.0));
    assert!(
        with < 0.6 * without,
        "noise {with} with the local samplers, {without} without"
    );
    assert_clean();
}

/// The mean of the image's bottom 16 rows: the floor in front of the particle scenes' eye.
fn floor_mean(a: &Accumulated) -> [f64; 3] {
    let [w, h] = EXTENT;
    let rows = &a.mean[((h - 16) * w) as usize..];
    let mut sum = [0.0f64; 3];
    for p in rows {
        for c in 0..3 {
            sum[c] += f64::from(p[c]);
        }
    }
    sum.map(|s| s / rows.len() as f64)
}

/// The floor in front of an emissive particle of opacity 0.5 is lit as in front of an opaque
/// emitter of half its emission: light sampling takes the particle's emission at its opacity,
/// and the rays leaving the floor meet it there, weighted against light sampling.
#[test]
fn an_emissive_particle_lights_as_an_emitter_of_its_opacity() {
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let quad = [Particle {
        center: Vec3::new(0.0, 0.6, -1.0),
        size: 0.5,
    }];
    let paths = paths(ViewLighting::default());
    let floor = |emission: f32, opacity: f32, class: Opacity| {
        let mut bed = Bed::with(spec.clone());
        let look = ParticleLook {
            albedo: [0.0; 3],
            emission: [emission; 3],
            opacity,
            anisotropy: 0.0,
        };
        bed.set_particles(&quad, look, class);
        floor_mean(&render_paths(&mut bed, &paths, 32, 1))
    };
    let particle = floor(2000.0, 0.5, Opacity::Particle);
    let opaque = floor(1000.0, 1.0, Opacity::Opaque);
    assert_close("floor", particle, opaque, 0.03);
    assert_clean();
}

/// A particle tinted and faded by its vertex color shows and lights as one whose material holds
/// that tint and fade, as a particle and as smoke: the stock draw's pixels on it under a sun, so
/// its albedo shows as well as its emission, and the floor in front of it as light sampling and
/// BSDF rays each light it, which read its emission and opacity at their own points, agree
/// within 3%.
#[test]
fn a_particle_faded_by_its_vertex_color_looks_and_lights_as_its_material() {
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let quad = [Particle {
        center: Vec3::new(0.0, 0.6, -1.0),
        size: 0.5,
    }];
    let (tint, fade) = ([0.5, 0.75, 1.0], 0.4);
    let look = ParticleLook {
        albedo: [0.6; 3],
        emission: [2000.0; 3],
        opacity: 1.0,
        anisotropy: 0.0,
    };
    // The stream multiplies in linear Rec.709, and the look's white is white in both.
    let tinted = |k: f32| {
        let c = rec709_to_rec2020(DVec3::from_array(tint.map(f64::from)) * f64::from(k));
        c.as_vec3().to_array()
    };
    let held = ParticleLook {
        albedo: tinted(0.6),
        emission: tinted(2000.0),
        opacity: fade,
        anisotropy: 0.0,
    };
    // A sun from behind the eye about as bright on the particle as its emission.
    let lit = Spec {
        lights: vec![directional(Vec3::new(0.0, 1.0, 2.0), 40_000.0, 4.65e-3)],
        ..spec.clone()
    };
    let shown_at = pixel_of(&spec, quad[0].center);
    let shown = paths(ViewLighting::default());
    let nee = paths(debug(LightingDebugView::NeeOnly, 1));
    let bsdf = paths(debug(LightingDebugView::BsdfOnly, 1));
    let measure = |set: &dyn Fn(&mut Bed)| {
        let mut bed = Bed::with(lit.clone());
        set(&mut bed);
        let on = render_paths(&mut bed, &shown, 16, 1).around(shown_at, 3);
        let mut bed = Bed::with(spec.clone());
        set(&mut bed);
        [
            on,
            floor_mean(&render_paths(&mut bed, &nee, 64, 1)),
            floor_mean(&render_paths(&mut bed, &bsdf, 256, 1)),
        ]
    };
    for class in [Opacity::Particle, Opacity::Smoke] {
        let faded = measure(&|bed| {
            bed.set_faded_particles(&quad, look, class, [tint[0], tint[1], tint[2], fade]);
        });
        let material = measure(&|bed| bed.set_particles(&quad, held, class));
        for (what, (a, b)) in ["shown", "next-event", "BSDF"]
            .into_iter()
            .zip(faded.into_iter().zip(material))
        {
            assert!(b[0] > 1.0, "{class:?} {what}: {b:?}");
            assert_close(&format!("{class:?} {what}"), a, b, 0.03);
        }
    }
    assert_clean();
}

/// A particle scatters a light by its material's subsurface scatter anisotropy, as a particle
/// and as smoke: lit from behind toward the eye, a forward-scattering one shows far brighter than
/// a back-scattering one.
#[test]
fn a_particle_scatters_by_its_material_anisotropy() {
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![directional(Vec3::new(0.0, 0.2, -1.0), 10_000.0, 4.65e-3)],
        environment: None,
        eye: Vec3::new(0.0, 0.6, 4.0),
        target: Vec3::new(0.0, 0.6, -1.0),
        fov_y: 0.8,
        focus: None,
    };
    let quad = [Particle {
        center: Vec3::new(0.0, 0.6, -1.0),
        size: 0.5,
    }];
    let shown_at = pixel_of(&spec, quad[0].center);
    let shown = paths(ViewLighting::default());
    for class in [Opacity::Particle, Opacity::Smoke] {
        let [forward, backward] = [0.6, -0.6].map(|anisotropy| {
            let mut bed = Bed::with(spec.clone());
            let look = ParticleLook {
                albedo: [0.8; 3],
                emission: [0.0; 3],
                opacity: 0.5,
                anisotropy,
            };
            bed.set_particles(&quad, look, class);
            render_paths(&mut bed, &shown, 16, 1).around(shown_at, 3)
        });
        // Henyey-Greenstein about 11 degrees off forward: g = 0.6 gives some 50 times g = -0.6, less
        // the light the floor scatters up; g = ±0.3 would give only 6.
        assert!(
            (0..3).all(|c| forward[c] > 15.0 * backward[c] && backward[c] > 0.0),
            "{class:?}: {forward:?} against {backward:?}"
        );
    }
    assert_clean();
}

/// An emissive point of opacity 0.5 lights the floor as a sphere light of its radius and half
/// its emission does, by light sampling, by BSDF rays and by both: each takes it as a sphere,
/// whose light is the same from every side. Under the point, where BSDF rays carry much of what
/// both give, the two techniques' weights must agree too.
#[test]
fn an_emissive_point_lights_as_a_sphere_of_its_radius() {
    let (center, radius) = (Vec3::new(0.0, 0.6, -1.0), 0.25);
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let sphere = Spec {
        lights: vec![Light::Sphere {
            position: center.as_dvec3(),
            radius,
            intensity: Vec3::splat(1000.0 * std::f32::consts::PI * radius * radius),
            shaping: None,
            shadows: true,
        }],
        ..spec.clone()
    };
    let under = pixel_of(&spec, Vec3::new(center.x, 0.0, center.z));
    let lit = |a: &Accumulated| [floor_mean(a), a.around(under, 3)];
    let full = paths(ViewLighting::default());
    let want = lit(&render_paths(&mut Bed::with(sphere), &full, 32, 1));
    assert!(want[0][0] > 0.1, "the sphere light: {want:?}");
    let mut bed = Bed::with(spec);
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [2000.0; 3],
        opacity: 0.5,
        anisotropy: 0.0,
    };
    bed.set_points(
        &[Particle {
            center,
            size: radius,
        }],
        look,
        None,
    );
    for (what, paths, frames) in [
        ("both", &full, 32),
        (
            "next-event",
            &paths(debug(LightingDebugView::NeeOnly, 1)),
            64,
        ),
        ("BSDF", &paths(debug(LightingDebugView::BsdfOnly, 1)), 256),
    ] {
        let [floor, below] = lit(&render_paths(&mut bed, paths, frames, 1));
        assert_close(what, floor, want[0], 0.03);
        // BSDF rays alone are too noisy under the point for the tolerance.
        if what != "BSDF" {
            assert_close(&format!("{what} under the point"), below, want[1], 0.04);
        }
    }
    assert_clean();
}

/// A point's pixels add up to its sphere's: the radiance of its emission at its opacity over
/// the solid angle the sphere subtends, for a point some 6 pixels across and one a tenth of a
/// pixel across, drawn at about a pixel with its opacity scaled down. The points step over a
/// grid of sixteen places within a pixel, as jitter moves them, since one place alone rounds
/// the smaller one's pixels by up to 5%.
#[test]
fn a_points_pixels_add_up_to_its_sphere_at_any_size() {
    let spec = Spec {
        copies: Vec::new(),
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 0.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    // Pixels per radian on the view axis, and the render-space size of a pixel 4 m away.
    let ppr = Projection {
        fov_y: spec.fov_y,
        near: NEAR,
    }
    .pixels_per_radian(EXTENT[1]);
    let step = 4.0 / ppr;
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [2000.0; 3],
        opacity: 0.5,
        anisotropy: 0.0,
    };
    // A point 5.7 pixels in radius, and one of 0.11.
    let points = [
        Particle {
            center: Vec3::new(-0.3, 0.0, 0.0),
            size: 0.2,
        },
        Particle {
            center: Vec3::new(0.3, 0.0, 0.0),
            size: 0.004,
        },
    ];
    let windows = [8u32, 3];
    let shown = paths(ViewLighting::default());
    let mut totals = [[0.0f64; 3]; 2];
    let grid = 4;
    let mut bed = Bed::with(spec.clone());
    for i in 0..grid {
        for j in 0..grid {
            let shift = Vec3::new(i as f32 + 0.5, j as f32 + 0.5, 0.0) * (step / grid as f32);
            let placed = points.map(|p| Particle {
                center: p.center + shift,
                ..p
            });
            bed.set_points(&placed, look, None);
            let a = render_paths(&mut bed, &shown, 2, 1);
            for ((total, p), half) in totals.iter_mut().zip(&points).zip(windows) {
                let mean = a.around(pixel_of(&spec, p.center), half);
                let pixels = f64::from(4 * half * half);
                for c in 0..3 {
                    total[c] += mean[c] * pixels / f64::from(grid * grid);
                }
            }
        }
    }
    for (total, p) in totals.into_iter().zip(&points) {
        let to = p.center - spec.eye;
        let sin = f64::from(p.size / to.length());
        let solid_angle = 2.0 * std::f64::consts::PI * (1.0 - (1.0 - sin * sin).sqrt());
        // A pixel's solid angle shrinks by the cube of the cosine off the view axis.
        let cos = f64::from(-to.z / to.length());
        let pixel = cos.powi(3) / f64::from(ppr * ppr);
        let want = 1000.0 * solid_angle / pixel;
        assert_close(&format!("radius {}", p.size), total, [want; 3], 0.02);
    }
    assert_clean();
}

/// A point of opacity 0.5 shadows a sun to half on the floor under it: a shadow ray takes the
/// sphere's light through it, as a path does.
#[test]
fn a_points_shadow_passes_its_transparency() {
    let center = Vec3::new(0.0, 0.6, -1.0);
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![directional(Vec3::new(0.0, 1.0, 0.0), 10_000.0, 4.65e-3)],
        environment: None,
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let mut bed = Bed::with(spec.clone());
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [0.0; 3],
        opacity: 0.5,
        anisotropy: 0.0,
    };
    bed.set_points(&[Particle { center, size: 0.4 }], look, None);
    let a = render_paths(&mut bed, &paths(ViewLighting::default()), 16, 1);
    let under = a.around(pixel_of(&spec, Vec3::new(center.x, 0.0, center.z)), 1);
    let beside = a.around(pixel_of(&spec, Vec3::new(1.5, 0.0, center.z)), 1);
    assert!(beside[0] > 1.0, "the lit floor: {beside:?}");
    assert_close("under the point", under, beside.map(|c| 0.5 * c), 0.03);
    assert_clean();
}

/// A quad with a back of its own lights the floor on each side by both techniques: light
/// sampling takes each side by its emission and reads what that side shows, and BSDF rays weigh
/// what they meet against it, so a black back leaves the floor behind dark to both. A mirrored
/// placement keeps the sides.
#[test]
fn light_sampling_takes_each_side_of_a_surface_with_a_back() {
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    let quad = [Particle {
        center: Vec3::new(0.0, 1.0, 0.0),
        size: 1.0,
    }];
    let look = |emission: f32| ParticleLook {
        albedo: [0.0; 3],
        emission: [emission; 3],
        opacity: 1.0,
        anisotropy: 0.0,
    };
    let before = pixel_of(&spec, Vec3::new(0.0, 0.0, 1.4));
    let behind = pixel_of(&spec, Vec3::new(1.5, 0.0, -1.0));
    let full = paths(reference(1));
    let nee = paths(debug(LightingDebugView::NeeOnly, 1));
    let bsdf = paths(debug(LightingDebugView::BsdfOnly, 1));
    for (back, mirror) in [(0.0, 1.0), (2000.0, 1.0), (2000.0, -1.0)] {
        let mut bed = Bed::with(spec.clone());
        let place = Affine3::from_scale(Vec3::new(mirror, 1.0, 1.0));
        bed.set_sided_quads(&quad, look(1000.0), look(back), place);
        let lit = |bed: &mut Bed, paths: &Paths, frames| {
            let a = render_paths(bed, paths, frames, 1);
            [a.around(before, 4), a.around(behind, 4)]
        };
        let by_full = lit(&mut bed, &full, 128);
        let by_nee = lit(&mut bed, &nee, 128);
        let by_bsdf = lit(&mut bed, &bsdf, 512);
        assert!(by_full[0][0] > 1.0, "the floor in front: {by_full:?}");
        assert_close("next-event in front", by_nee[0], by_full[0], 0.05);
        assert_close("BSDF in front", by_bsdf[0], by_full[0], 0.05);
        assert_eq!(by_nee[1][0] > 1.0, back > 0.0, "next-event behind");
        assert_eq!(by_bsdf[1][0] > 1.0, back > 0.0, "BSDF behind");
        if back > 0.0 {
            assert_close("next-event behind", by_nee[1], by_full[1], 0.1);
            assert_close("BSDF behind", by_bsdf[1], by_full[1], 0.1);
        }
    }
    assert_clean();
}

/// Per-render means of green over the `2 half` square pixels around `at`, each of `frames`
/// frames from its own seed.
fn patch_means(
    bed: &mut Bed,
    paths: &Paths,
    at: Vec2,
    renders: u32,
    frames: u32,
    seed: u32,
) -> Vec<f64> {
    (0..renders)
        .map(|k| render_paths(bed, paths, frames, seed * 1000 + k).around(at, 6)[1])
        .collect()
}

/// The floor below `copy` seen from the side, lit by it alone.
fn over_floor(floor: &'static str, copy: Item, lights: Vec<Light>) -> Spec {
    Spec {
        copies: vec![at(floor, Mat3::IDENTITY, Vec3::ZERO), copy],
        lights,
        environment: None,
        eye: Vec3::new(0.0, 1.5, 4.0),
        target: Vec3::new(0.0, 0.3, 0.0),
        fov_y: 0.8,
        focus: None,
    }
}

/// A cooked emitter tilted and stretched unevenly over the floor lights it alike by next-event
/// estimation and by BSDF rays, by Welch's test over renders: light sampling draws the copy's
/// traced triangles at the density that hits on them read, and the light set names its entry.
/// Under a coat and fuzz, next-event estimation passes the winner's light through them along
/// its shadow ray, as BSDF rays see it; with an emission texture, it reads the texel at the uv
/// of the point it draws, as the hit there does.
#[test]
fn a_cooked_emitter_lights_the_floor_alike_by_next_event_and_bsdf_rays() {
    let linear = Mat3::from_rotation_x(-0.6) * Mat3::from_diagonal(Vec3::new(1.6, 1.0, 0.7));
    for emitter in [EMITTER, COATED_EMITTER, QUADRANT_EMITTER] {
        let spec = over_floor(
            FLOOR,
            at(emitter, linear, Vec3::new(0.0, 1.0, 0.0)),
            Vec::new(),
        );
        let patch = pixel_of(&spec, Vec3::new(0.0, 0.0, 0.6));
        let mut bed = Bed::with(spec);
        let nee = patch_means(
            &mut bed,
            &paths(debug(LightingDebugView::NeeOnly, 1)),
            patch,
            16,
            8,
            1,
        );
        let stats = bed.lighting.stats(bed.last_frame()).unwrap();
        assert_eq!(stats.emissive_entries, 1, "{emitter}: emissive entries");
        let bsdf = patch_means(
            &mut bed,
            &paths(debug(LightingDebugView::BsdfOnly, 1)),
            patch,
            16,
            32,
            2,
        );
        let full = patch_means(&mut bed, &paths(reference(1)), patch, 16, 8, 3);
        assert!(
            nee.iter().sum::<f64>() > 0.0,
            "{emitter}: next-event lit nothing"
        );
        assert_same_mean(&format!("{emitter}: next-event against BSDF"), &nee, &bsdf);
        assert_same_mean(&format!("{emitter}: full against BSDF"), &full, &bsdf);
    }
    assert_clean();
}

/// A floor over an emitter that faces its underside stays dark by next-event estimation and by
/// BSDF rays, though its normal map turns texels toward directions below it: a surface takes
/// light only from the side of its triangle the path is on.
#[test]
fn a_normal_map_takes_no_light_through_its_surface() {
    let up = Mat3::from_rotation_x(std::f32::consts::PI) * Mat3::from_diagonal(Vec3::splat(6.0));
    let spec = over_floor(
        BUMPY_FLOOR,
        at(EMITTER, up, Vec3::new(0.0, -0.5, 0.0)),
        Vec::new(),
    );
    let mut bed = Bed::with(spec);
    for view in [LightingDebugView::NeeOnly, LightingDebugView::BsdfOnly] {
        let image = render_paths(&mut bed, &paths(debug(view, 1)), 16, 1);
        let brightest = image.mean.iter().map(luminance).fold(0.0, f64::max);
        assert_eq!(brightest, 0.0, "{view:?}: the brightest pixel");
    }
    assert_clean();
}

/// The floor under a single-sided emitter is lit by next-event estimation and by BSDF rays where
/// the emitter faces it, and stays dark to both where its back does: a back emits nothing.
#[test]
fn a_single_sided_emitters_back_lights_nothing() {
    for (down, linear) in [
        (true, Mat3::IDENTITY),
        (false, Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0))),
    ] {
        let spec = over_floor(FLOOR, at(EMITTER, linear, Vec3::Y), Vec::new());
        let patch = pixel_of(&spec, Vec3::new(0.0, 0.0, 0.6));
        let mut bed = Bed::with(spec);
        for view in [LightingDebugView::NeeOnly, LightingDebugView::BsdfOnly] {
            let green = render_paths(&mut bed, &paths(debug(view, 1)), 16, 1).around(patch, 4)[1];
            assert_eq!(
                green > 0.0,
                down,
                "{view:?}, facing down {down}: green {green}"
            );
        }
    }
    assert_clean();
}

/// The single-sided floor turned over, so the sun lights its back, shows in a mirror as its
/// front does there: a ray that reaches a single-sided surface's back shades it as the front.
#[test]
fn a_single_sided_floor_shows_its_back_in_a_mirror_lit_as_its_front() {
    const MIRROR_Z: f32 = -1.5;
    let spec = |floor: Mat3| Spec {
        copies: vec![
            at(FLOOR, floor, Vec3::ZERO),
            at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, MIRROR_Z)),
        ],
        lights: vec![Light::Directional(SUN)],
        environment: None,
        eye: Vec3::new(2.0, 1.6, 3.0),
        target: Vec3::new(0.3, 0.5, MIRROR_Z),
        fov_y: 0.8,
        focus: None,
    };
    let upright = spec(Mat3::IDENTITY);
    let patch = pixel_of(&upright, Vec3::new(0.0, 0.0, 2.0 * MIRROR_Z - 0.6));
    let p = paths(reference(2));
    let lit = |spec: Spec| {
        let mut bed = Bed::with(spec);
        bed.set_pre_exposure(1.0 / 64.0);
        render_paths(&mut bed, &p, 16, 1).around(patch, 4)
    };
    let front = lit(upright);
    let back = lit(spec(Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0))));
    assert!(front[1] > 0.0, "the front in the mirror: {front:?}");
    assert_close("the back in the mirror", back, front, 0.03);
    assert_clean();
}

/// A floor whose normal map tilts texels away from a grazing view keeps every texel sunlit where
/// a mirror shows it, so its vertex is resolved from a hit: the shading normal leans toward the
/// ray on the triangle's front, and only a ray behind the triangle's plane turns the frame. The
/// sun alone lights it, since a texel turned below the floor would still see a sky.
#[test]
fn a_grazing_normal_mapped_floor_in_a_mirror_has_no_black_texels() {
    const MIRROR_Z: f32 = -1.5;
    let spec = Spec {
        copies: vec![
            at(BUMPY_FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, MIRROR_Z)),
        ],
        eye: Vec3::new(0.0, 0.3, 1.0),
        target: Vec3::new(0.0, 0.12, MIRROR_Z),
        fov_y: 0.3,
        ..sphere_on_ground(vec![Light::Directional(SUN)], None)
    };
    // The mirror's rows that show the floor about 3 to 8 m from the eye's image, 2 to 6 degrees
    // under its view.
    let rows = [0.2, 0.03].map(|y| pixel_of(&spec, Vec3::new(0.0, y, MIRROR_Z)).y.round() as u32);
    let mut bed = Bed::with(spec);
    bed.set_pre_exposure(1.0 / 64.0);
    let image = render_paths(&mut bed, &paths(ViewLighting::default()), 16, 1);
    let width = EXTENT[0] as usize;
    let mut lit: Vec<f64> = image.mean[rows[0] as usize * width..rows[1] as usize * width]
        .iter()
        .map(luminance)
        .collect();
    lit.sort_by(f64::total_cmp);
    let median = lit[lit.len() / 2];
    let black = lit.iter().filter(|&&l| l <= 1e-3 * median).count();
    assert_eq!(black, 0, "{black} of {} texels are black", lit.len());
    assert_clean();
}

/// A single-sided sheet over the floor casts the sun's shadow whichever side faces the sun: rays
/// meet a single-sided surface's back.
#[test]
fn a_single_sided_sheet_shadows_from_either_side() {
    let sheet = Mat3::from_diagonal(Vec3::splat(0.1));
    let spec = |linear: Mat3| {
        over_floor(
            FLOOR,
            at(FLOOR, linear, Vec3::Y),
            vec![Light::Directional(SUN)],
        )
    };
    let to_sun = SUN.direction_to_light;
    let under = spec(sheet);
    let shadowed = pixel_of(&under, Vec3::Y - to_sun / to_sun.y);
    let open = pixel_of(&under, Vec3::new(1.5, 0.0, 1.0));
    let p = paths(debug(LightingDebugView::NeeOnly, 1));
    for (side, linear) in [
        ("front", sheet),
        (
            "back",
            Mat3::from_diagonal(Vec3::new(1.0, -1.0, -1.0)) * sheet,
        ),
    ] {
        let mut bed = Bed::with(spec(linear));
        bed.set_pre_exposure(1.0 / 64.0);
        let a = render_paths(&mut bed, &p, 4, 1);
        let [dark, lit] = [shadowed, open].map(|at| a.around(at, 2)[1]);
        assert!(lit > 0.0, "{side} to the sun: the open floor {lit}");
        assert!(
            dark <= 1e-3 * lit,
            "{side} to the sun: green {dark} in the shadow, {lit} beside it"
        );
    }
    assert_clean();
}

/// The floor seen in a mirror takes a cooked emitter's light alike by next-event estimation and
/// by BSDF rays, under a coat and fuzz too: the floor is then the path's second vertex, which
/// the plain opaque shade takes, and its next-event estimate passes the winner's light through
/// the emitter's coat and fuzz as the BSDF ray that hits the emitter sees it.
#[test]
fn a_coated_emitter_lights_a_floor_seen_in_a_mirror_alike_by_next_event_and_bsdf_rays() {
    let linear = Mat3::from_rotation_x(-0.6) * Mat3::from_diagonal(Vec3::new(1.6, 1.0, 0.7));
    const MIRROR_Z: f32 = -1.5;
    for emitter in [EMITTER, COATED_EMITTER] {
        let spec = Spec {
            copies: vec![
                at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
                at(emitter, linear, Vec3::new(0.0, 1.0, 0.0)),
                at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, MIRROR_Z)),
            ],
            lights: Vec::new(),
            environment: None,
            eye: Vec3::new(2.0, 1.6, 3.0),
            target: Vec3::new(0.3, 0.5, MIRROR_Z),
            fov_y: 0.8,
            focus: None,
        };
        // The floor point the emitter lights, where the mirror shows it.
        let lit = Vec3::new(0.0, 0.0, 0.6);
        let patch = pixel_of(&spec, Vec3::new(lit.x, lit.y, 2.0 * MIRROR_Z - lit.z));
        let mut bed = Bed::with(spec);
        let nee = patch_means(
            &mut bed,
            &paths(debug(LightingDebugView::NeeOnly, 2)),
            patch,
            16,
            8,
            1,
        );
        let bsdf = patch_means(
            &mut bed,
            &paths(debug(LightingDebugView::BsdfOnly, 2)),
            patch,
            16,
            32,
            2,
        );
        let full = patch_means(&mut bed, &paths(reference(2)), patch, 16, 8, 3);
        assert!(
            nee.iter().sum::<f64>() > 0.0,
            "{emitter}: next-event lit nothing"
        );
        assert_same_mean(&format!("{emitter}: next-event against BSDF"), &nee, &bsdf);
        assert_same_mean(&format!("{emitter}: full against BSDF"), &full, &bsdf);
    }
    assert_clean();
}

/// Pipelines compiled for what a scene may hold read what its surfaces read at a hit: a floor
/// whose vertex colors tint its base color, under a decal, seen in a mirror, so the path's
/// second vertex is resolved from its hit and not from the G-buffer. The pipelines that hold
/// everything show the tint and the decal there, and the scene's own render the same image.
#[test]
fn specialized_pipelines_read_vertex_colors_and_decals_at_a_hit() {
    const MIRROR_Z: f32 = -1.5;
    let spec = Spec {
        copies: vec![
            at(TINTED_FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, MIRROR_Z)),
        ],
        lights: Vec::new(),
        environment: Some(FURNACE_RADIANCE),
        eye: Vec3::new(2.0, 1.6, 3.0),
        target: Vec3::new(0.3, 0.5, MIRROR_Z),
        fov_y: 0.8,
        focus: None,
    };
    // A black decal on the floor, and the floor points left of it the mirror shows.
    let decal = FloorDecal {
        material: BLACK_SPHERE,
        channels: orr_scene::DecalChannels::BASE_COLOR,
        center: Vec3::new(0.0, 0.0, 0.6),
        half_extent: Vec3::new(0.8, 0.8, 0.5),
    };
    let seen = |x: f32| pixel_of(&spec, Vec3::new(x, 0.0, 2.0 * MIRROR_Z - decal.center.z));
    let mut paths = paths(ViewLighting {
        debug_view: LightingDebugView::BsdfOnly,
        max_bounces: 2,
        ..ViewLighting::default()
    });
    let mut render = |specialize| {
        paths.specialize = specialize;
        let mut bed = Bed::with_features(spec.clone(), &[decal]);
        render_paths(&mut bed, &paths, 8, 1)
    };
    let general = render(false);
    let [under, near, far] = [0.0, -1.4, -2.2].map(|x| general.around(seen(x), 2));
    assert!(
        under[1] < 0.1 * near[1],
        "the decal: green {} under it, {} beside it",
        under[1],
        near[1]
    );
    // The floor's vertex colors go from red at -x to green at +x.
    let (near, far) = (near[0] / near[1], far[0] / far[1]);
    assert!(
        far > 1.2 * near,
        "the tint: red over green {far} at -2.2 m, {near} at -1.4 m"
    );
    let specialized = render(true);
    assert!(
        bits(&general) == bits(&specialized),
        "the scene's own pipelines changed the image"
    );
    assert_clean();
}

/// A mirror sees the emission a decal writes on a floor whose own hit group has no emitter.
#[test]
fn a_mirror_sees_an_emissive_decal_on_a_plain_floor() {
    const MIRROR_Z: f32 = -1.5;
    let mut spec = mirrored_floor(FLOOR, 0.0, MIRROR_Z);
    spec.environment = None;
    let decal = FloorDecal {
        material: LIGHT_FLOOR,
        channels: orr_scene::DecalChannels::EMISSION,
        center: Vec3::new(0.0, 0.0, 0.6),
        half_extent: Vec3::new(0.8, 0.8, 0.5),
    };
    let patch = pixel_of(&spec, Vec3::new(0.0, 0.0, 2.0 * MIRROR_Z - decal.center.z));
    let mut paths = paths(ViewLighting {
        debug_view: LightingDebugView::BsdfOnly,
        max_bounces: 2,
        ..ViewLighting::default()
    });
    paths.specialize = true;
    let mut bed = Bed::with_features(spec, &[decal]);
    let seen = render_paths(&mut bed, &paths, 8, 1).around(patch, 2);
    assert!(seen[1] > 0.0, "the only light in the mirror: {seen:?}");
    assert_clean();
}

/// The furnace with its environment as a dome of the same radiance in place of its map.
fn dome_furnace() -> Bed {
    let spec = Spec {
        environment: None,
        ..Analytic::Furnace.spec()
    };
    Bed::with_linked(spec, &RendererDesc::default(), RT_RANGE, |w| {
        w.add_dome(&Dome {
            map: TextureIndex::NONE,
            primaries: 0,
            rotation: Quat::IDENTITY,
            color: Vec3::from_array(FURNACE_RADIANCE),
        });
    })
}

/// A dome lights the scene and shows in its sky as the environment map does: the furnace under a
/// dome of its radiance renders as under its map of that radiance, up to the noise between
/// seeds, and the sky the camera sees, which has none, alike.
#[test]
fn a_dome_lights_and_shows_as_the_environment_map() {
    let mut paths = paths(ViewLighting {
        max_bounces: 2,
        ..ViewLighting::default()
    });
    // One set of pipelines for both scenes; `specialized_pipelines_light_a_scene_by_its_dome`
    // takes the dome scene's own.
    paths.specialize = false;
    // Two beds of the map, at the dome's seed and at another, and the dome's, all from the same
    // scene frame id, so their light tiles draw alike.
    let mut beds = [
        Bed::new(Analytic::Furnace),
        Bed::new(Analytic::Furnace),
        dome_furnace(),
    ];
    let frames = beds.iter().map(Bed::frames_begun).max().unwrap();
    for bed in &mut beds {
        bed.run_to(frames);
    }
    let [want, noise, dome] =
        [(0, 1), (1, 2), (2, 1)].map(|(bed, seed)| render_paths(&mut beds[bed], &paths, 32, seed));
    let [sky, mapped_sky] = [&dome, &want].map(|a| a.around(Vec2::new(4.0, 4.0), 2));
    assert!(
        (0..3).all(|k| sky[k] > 0.0 && (sky[k] / mapped_sky[k] - 1.0).abs() < 1e-3),
        "the sky {sky:?} under the dome, {mapped_sky:?} under the map"
    );
    assert_within_noise("the dome against the map", &dome, &want, &noise, 1.25);
    assert_clean();
}

/// The pipelines made for what a scene under a dome may meet hold the domes' code: the dome's
/// furnace renders through them as through the pipelines that may meet everything.
#[test]
fn specialized_pipelines_light_a_scene_by_its_dome() {
    let domes = u64::from(!SceneFeatures(!SceneFeatures::DOMES.0).surface_may()) << 32;
    assert_gate(
        &KernelSet::default(),
        &Gate {
            what: "the furnace under a dome",
            held: &[u64::from(MAY_VIEW) | domes],
            bed: &dome_furnace,
            setup: &|_, _| Box::new(()),
            settings: ViewLighting {
                max_bounces: 2,
                ..ViewLighting::default()
            },
        },
    );
    assert_clean();
}

/// The image as bits, for renders that must agree exactly.
fn bits(a: &Accumulated) -> Vec<[u32; 4]> {
    a.mean.iter().map(|p| p.map(f32::to_bits)).collect()
}

/// A floor at `floor_x` along x and the mirror standing over it at `mirror_z`, in a furnace,
/// from an eye that sees the floor in front of the mirror reflected in it.
fn mirrored_floor(floor: &'static str, floor_x: f32, mirror_z: f32) -> Spec {
    Spec {
        copies: vec![
            at(floor, Mat3::IDENTITY, Vec3::new(floor_x, 0.0, 0.0)),
            at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, mirror_z)),
        ],
        lights: Vec::new(),
        environment: Some(FURNACE_RADIANCE),
        eye: Vec3::new(2.0, 1.6, 3.0),
        target: Vec3::new(0.3, 0.5, mirror_z),
        fov_y: 0.8,
        focus: None,
    }
}

/// Pipelines compiled for what a scene may hold read a tile set at a hit: a floor whose base
/// color is two tiles, a dark one and a bright one, seen in a mirror, so the path's second
/// vertex is resolved from its hit. The pipelines that hold everything show each tile where its
/// square of uv lies, and the scene's own render the same image.
#[test]
fn specialized_pipelines_read_a_tile_set_at_a_hit() {
    const MIRROR_Z: f32 = -1.5;
    // The tiles meet under x = -1.
    let spec = mirrored_floor(TILED_FLOOR, -1.0, MIRROR_Z);
    let seen = |x: f32| pixel_of(&spec, Vec3::new(x, 0.0, 2.0 * MIRROR_Z - 0.6));
    let mut paths = paths(ViewLighting {
        debug_view: LightingDebugView::BsdfOnly,
        max_bounces: 2,
        ..ViewLighting::default()
    });
    let mut render = |specialize| {
        paths.specialize = specialize;
        let mut bed = Bed::with_features(spec.clone(), &[]);
        render_paths(&mut bed, &paths, 8, 1)
    };
    let general = render(false);
    let [dark, bright] = [-1.8, -0.3].map(|x| general.around(seen(x), 2)[1]);
    assert!(
        bright > 5.0 * dark,
        "the tiles: green {dark} on the dark one, {bright} on the bright one"
    );
    let specialized = render(true);
    assert!(
        bits(&general) == bits(&specialized),
        "the scene's own pipelines changed the image"
    );
    assert_clean();
}

/// Pipelines compiled for what a scene may hold shade a strand at a hit: a fence of dark
/// strands on the floor, seen in a mirror, so the path's second vertex is resolved from its
/// hit on a strand. The pipelines that hold everything show the fence darker than the floor
/// beside it, and the scene's own render the same image.
#[test]
fn specialized_pipelines_shade_strands_at_a_hit() {
    const MIRROR_Z: f32 = -1.5;
    let spec = mirrored_floor(FLOOR, 0.0, MIRROR_Z);
    // Strands that touch, from x = -0.5 to 0.1 in front of the mirror.
    let row = StrandRow {
        count: 16,
        first: Vec3::new(-0.5, 0.0, 0.6),
        step: Vec3::new(0.04, 0.0, 0.0),
        height: 1.0,
        radius: 0.03,
        albedo: [0.05; 3],
    };
    let seen = |x: f32| pixel_of(&spec, Vec3::new(x, 0.5, 2.0 * MIRROR_Z - row.first.z));
    let mut paths = paths(ViewLighting {
        debug_view: LightingDebugView::BsdfOnly,
        max_bounces: 2,
        ..ViewLighting::default()
    });
    let mut render = |specialize| {
        paths.specialize = specialize;
        let mut bed = Bed::with(spec.clone());
        bed.set_strands(row);
        render_paths(&mut bed, &paths, 8, 1)
    };
    let general = render(false);
    let [fence, beside] = [-0.2, -1.4].map(|x| general.around(seen(x), 2)[1]);
    assert!(
        fence < 0.5 * beside,
        "the strands: green {fence} on them, {beside} beside them"
    );
    let specialized = render(true);
    assert!(
        bits(&general) == bits(&specialized),
        "the scene's own pipelines changed the image"
    );
    assert_clean();
}

/// A view whose frames stop tracing photons keeps none of their pipelines among those its
/// frames ran: the bed checks each frame on its scene's own pipelines against what it asked.
#[test]
fn a_view_that_stops_tracing_photons_runs_only_what_it_asks_for() {
    let mut bed = Bed::new(Analytic::CornellBox);
    let mut real_time = paths(ViewLighting::default());
    real_time.specialize = true;
    render_paths(&mut bed, &real_time, 2, 1);
    let mut reference = paths(ViewLighting {
        reference: Some(ReferenceSettings {
            photons: 0,
            ..ReferenceSettings::default()
        }),
        ..reference(2)
    });
    reference.specialize = true;
    render_paths(&mut bed, &reference, 2, 1);
    assert_clean();
}

/// Green of each of the `2 half` square pixels around `at`, row by row.
fn patch_pixels(a: &Accumulated, at: Vec2, half: u32) -> Vec<f64> {
    let w = EXTENT[0];
    let (cx, cy) = (at.x.round() as u32, at.y.round() as u32);
    (cy - half..cy + half)
        .flat_map(|y| (cx - half..cx + half).map(move |x| (y * w + x) as usize))
        .map(|i| f64::from(a.mean[i][1]))
        .collect()
}

/// A skinned emitter bent off its rest pose lights the floor alike by next-event estimation and
/// by BSDF rays: light sampling draws the triangles of the cut its skinned BLAS traces, as
/// skinned, at the density hits on them read.
#[test]
fn a_skinned_emitter_off_its_rest_pose_lights_the_floor_alike_by_next_event_and_bsdf_rays() {
    let spec = Spec {
        copies: vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 1.5, 4.0),
        target: Vec3::new(0.0, 0.3, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let patch = pixel_of(&spec, Vec3::new(0.3, 0.0, 0.4));
    let mut bed = Bed::with(spec);
    // The second joint turns the strip's +x half down toward the floor.
    bed.add_skinned(
        SKINNED_EMITTER,
        Affine3::from_translation(Vec3::new(0.0, 0.8, 0.0)),
        &[Affine3::IDENTITY, Affine3::from_rotation_z(-0.7)],
    );
    let nee = patch_means(
        &mut bed,
        &paths(debug(LightingDebugView::NeeOnly, 1)),
        patch,
        16,
        8,
        1,
    );
    let stats = bed.lighting.stats(bed.last_frame()).unwrap();
    assert_eq!(stats.emissive_entries, 1, "emissive entries");
    assert_ne!(
        bed.skin_state(0).blas,
        0,
        "the strip traces no skinned BLAS"
    );
    let bsdf = patch_means(
        &mut bed,
        &paths(debug(LightingDebugView::BsdfOnly, 1)),
        patch,
        16,
        32,
        2,
    );
    assert!(nee.iter().sum::<f64>() > 0.0, "next-event lit nothing");
    assert_same_mean("next-event against BSDF", &nee, &bsdf);
    assert_clean();
}

/// A sparse field of small emitters close over the floor lights it alike by next-event
/// estimation with and without the local samplers, which refine the field's tree toward the
/// floor each tile sees, by the two weighed against BSDF rays, and by BSDF rays alone; the
/// refinement lowers the variance of next-event estimation, as the nodes near a tile's surfaces
/// carry most of its light.
#[test]
fn a_sparse_emitter_field_lights_alike_by_every_technique_and_refines_toward_the_floor() {
    const RENDERS: u32 = 24;
    const FRAMES: u32 = 2;
    const WARM: u32 = 4;
    let spec = over_floor(
        FLOOR,
        at(EMITTER_FIELD, Mat3::IDENTITY, Vec3::new(0.0, 0.4, 0.0)),
        Vec::new(),
    );
    let patch = pixel_of(&spec, Vec3::new(0.0, 0.0, 1.5));
    let mut bed = Bed::with(spec);
    // Local samplers run outside the reference, on the light feedback of the frames before, so
    // each technique's renders continue one view after a camera cut and frames that feed it.
    let refined = ViewLighting {
        debug_view: LightingDebugView::NeeOnly,
        reference: None,
        ..reference(1)
    };
    let flat = ViewLighting {
        local_light_share: 0.0,
        ..refined
    };
    let weighed = ViewLighting {
        debug_view: LightingDebugView::DirectOnly,
        ..refined
    };
    let mut continued = |settings: ViewLighting, seed: u32| -> Vec<Accumulated> {
        let p = paths(settings);
        render_paths(&mut bed, &p, WARM, seed);
        let renders = (0..RENDERS)
            .map(|k| {
                let first = WARM + k * FRAMES;
                bed.accumulate_on(first, FRAMES, seed, &mut |list, f| p.record(list, f))
            })
            .collect();
        if settings.local_light_share > 0.0 {
            assert_lookups(&bed);
        }
        renders
    };
    let by_refined = continued(refined, 1);
    let by_flat = continued(flat, 2);
    let by_weighed = continued(weighed, 3);
    let means =
        |a: &[Accumulated]| -> Vec<f64> { a.iter().map(|a| a.around(patch, 6)[1]).collect() };
    let by_bsdf = patch_means(
        &mut bed,
        &paths(debug(LightingDebugView::BsdfOnly, 1)),
        patch,
        RENDERS,
        16,
        4,
    );
    assert!(by_bsdf.iter().sum::<f64>() > 0.0, "the field lit nothing");
    assert_same_mean("refined against BSDF", &means(&by_refined), &by_bsdf);
    assert_same_mean("flat against BSDF", &means(&by_flat), &by_bsdf);
    assert_same_mean("weighed against BSDF", &means(&by_weighed), &by_bsdf);
    // Each pixel's variance over the renders, pooled over the patch.
    let variance = |a: &[Accumulated]| {
        let pixels: Vec<Vec<f64>> = a.iter().map(|a| patch_pixels(a, patch, 6)).collect();
        let n = pixels.len() as f64;
        let mut pooled = 0.0;
        for i in 0..pixels[0].len() {
            let m = pixels.iter().map(|p| p[i]).sum::<f64>() / n;
            pooled += pixels.iter().map(|p| (p[i] - m).powi(2)).sum::<f64>() / (n - 1.0);
        }
        pooled / pixels[0].len() as f64
    };
    let (vr, vf) = (variance(&by_refined), variance(&by_flat));
    assert!(vr < vf, "refined variance {vr} against flat {vf}");
    assert_clean();
}

/// A sphere light and a rect light over a glossy floor show in its reflection alike by
/// next-event estimation and by BSDF rays, which meet the lights' proxies and weigh them against
/// light sampling: as placed, and once the lights have moved to ids past their table and a
/// medium proxy set after them has moved their instances in the PTLAS.
#[test]
fn sphere_and_rect_lights_reach_bsdf_rays_through_their_proxies() {
    let lights = vec![
        Light::Sphere {
            position: DVec3::new(-0.6, 1.2, -0.5),
            radius: 0.15,
            intensity: Vec3::splat(40.0),
            shaping: None,
            shadows: true,
        },
        Light::Rect {
            center: DVec3::new(0.6, 1.2, -0.5),
            edge_x: Vec3::new(0.4, 0.0, 0.0),
            edge_y: Vec3::new(0.0, 0.0, 0.3),
            luminance: Vec3::splat(200.0),
            shaping: None,
            shadows: true,
        },
    ];
    // The rect faces edge_x x edge_y: down.
    let spec = Spec {
        copies: vec![at(GLOSSY_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights,
        environment: None,
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: Vec3::new(0.0, 0.0, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let mut bed = Bed::with(spec.clone());
    let lit = |bed: &mut Bed, when: &str| {
        for (what, under) in [
            ("sphere", Vec3::new(-0.6, 0.0, 0.2)),
            ("rect", Vec3::new(0.6, 0.0, 0.2)),
        ] {
            let patch = pixel_of(&spec, under);
            let nee = patch_means(
                bed,
                &paths(debug(LightingDebugView::NeeOnly, 1)),
                patch,
                16,
                8,
                1,
            );
            let bsdf = patch_means(
                bed,
                &paths(debug(LightingDebugView::BsdfOnly, 1)),
                patch,
                16,
                16,
                2,
            );
            let full = patch_means(bed, &paths(reference(1)), patch, 16, 8, 3);
            assert!(
                bsdf.iter().sum::<f64>() > 0.0,
                "{when}, {what}: BSDF rays met no light"
            );
            assert_same_mean(
                &format!("{when}, {what}: next-event against BSDF"),
                &nee,
                &bsdf,
            );
            assert_same_mean(&format!("{when}, {what}: full against BSDF"), &full, &bsdf);
        }
    };
    lit(&mut bed, "as placed");
    // The lights move to ids past their table and past the proxies the PTLAS holds for it. A
    // frame later a medium proxy that nothing meets moves the light proxies' instances, which
    // the PTLAS made for it writes anew.
    for (from, to) in [(0, 23), (1, 57)] {
        bed.set_light(from, None);
        bed.add_light_at(from, LightId(to), spec.lights[from]);
    }
    render_paths(&mut bed, &paths(reference(1)), 1, 0);
    bed.set_medium_proxy(
        MediumProxyId(6),
        Some(MediumProxy {
            position: DVec3::new(0.0, 500.0, 0.0),
            rotation: Quat::IDENTITY,
            scale: 1.0,
            density: ProxyDensity::Uniform {
                half_extent: Vec3::ONE,
            },
            extinction: Vec3::ZERO,
            albedo: Vec3::ZERO,
            anisotropy: 0.0,
        }),
    );
    lit(&mut bed, "after the tables grew");
    assert_clean();
}

/// A sphere light lights the floor below it alike at any radius that keeps it clear of the
/// floor's horizon, a radius below the smallest half included.
#[test]
fn a_sphere_light_smaller_than_any_half_lights_like_a_larger_one() {
    let spec = |radius: f32| Spec {
        copies: vec![at(WHITE_FLOOR, Mat3::IDENTITY, Vec3::ZERO)],
        lights: vec![Light::Sphere {
            position: DVec3::new(0.0, 1.0, 0.0),
            radius,
            intensity: Vec3::splat(40.0),
            shaping: None,
            shadows: true,
        }],
        environment: None,
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: Vec3::new(0.0, 0.0, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let patch = pixel_of(&spec(0.1), Vec3::new(0.3, 0.0, 0.4));
    let mut means = Vec::new();
    for radius in [0.1, 1e-9] {
        let mut bed = Bed::with(spec(radius));
        means.push(patch_means(
            &mut bed,
            &paths(debug(LightingDebugView::NeeOnly, 1)),
            patch,
            16,
            8,
            1,
        ));
    }
    let larger = means[0].iter().sum::<f64>() / means[0].len() as f64;
    assert!(larger > 0.0, "the light lit nothing");
    // The nearly noiseless point takes a tolerance: tile samples round each light's radiance to
    // 9 bits, differently at each radius.
    assert_mean("1 nm against 10 cm", &means[1], larger, 0.005);
    assert_clean();
}

/// A sphere light behind a glass sphere lights the glossy floor below alike by the full
/// estimator and by BSDF rays alone: rays bent through the glass meet the light's proxy, and
/// what reaches the floor through the glass is owned once.
#[test]
fn a_sphere_light_behind_glass_lights_a_glossy_floor_alike_by_full_and_bsdf_rays() {
    let spec = Spec {
        copies: vec![
            at(GLOSSY_FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            at(
                GLASS_SPHERE,
                Mat3::from_diagonal(Vec3::splat(0.3)),
                Vec3::new(0.0, 0.6, 0.0),
            ),
        ],
        lights: vec![Light::Sphere {
            position: DVec3::new(0.0, 1.5, 0.0),
            radius: 0.12,
            intensity: Vec3::splat(60.0),
            shaping: None,
            shadows: true,
        }],
        environment: None,
        eye: Vec3::new(0.0, 1.2, 2.5),
        target: Vec3::new(0.0, 0.2, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let patch = pixel_of(&spec, Vec3::new(0.0, 0.0, 0.3));
    let mut bed = Bed::with(spec);
    let full = patch_means(&mut bed, &paths(reference(3)), patch, 16, 16, 1);
    let bsdf = patch_means(
        &mut bed,
        &paths(debug(LightingDebugView::BsdfOnly, 3)),
        patch,
        16,
        64,
        2,
    );
    assert!(bsdf.iter().sum::<f64>() > 0.0, "BSDF rays met no light");
    assert_same_mean("full against BSDF", &full, &bsdf);
    assert_clean();
}

/// A glossy mirror that the camera sees through reflects a textured emitter: next-event
/// estimation weighs the light its BSDF rays meet, so their hits read the emitter's point as light
/// sampling does, and the view's mip bias, large enough to average the texture, moves nothing.
#[test]
fn a_glossy_reflection_of_a_textured_emitter_takes_no_mip_bias() {
    let spec = Spec {
        copies: vec![
            at(GLOSSY_MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, 0.0)),
            // Facing the mirror, behind the eye.
            at(
                QUADRANT_EMITTER,
                Mat3::from_diagonal(Vec3::splat(4.0))
                    * Mat3::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::new(0.0, 1.0, 4.0),
            ),
        ],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: Vec3::new(0.0, 1.0, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let p = paths(reference(1));
    let render = |bias, seed| {
        let mut bed = Bed::with(spec.clone());
        bed.set_mip_bias(bias);
        render_paths(&mut bed, &p, 32, seed)
    };
    let unbiased = render(0.0, 1);
    let noise = render(0.0, 2);
    let biased = render(6.0, 1);
    assert_within_noise(
        "reflection under a mip bias",
        &biased,
        &unbiased,
        &noise,
        1.25,
    );
    assert_clean();
}
