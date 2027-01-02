//! Dielectric paths on the bed: the interior list, Beer transmittance through a slab, the glass
//! furnace and a diffuse sphere beside glass in one, single scattering against a CPU integral, an
//! albedo-1 medium, presence layers, a camera inside water, layer guides under camera rotation,
//! a textured floor through an ideal window against the floor seen directly, the frosted-glass term
//! of rough glass, dispersion: a white line through a prism against a CPU model, a dispersive
//! furnace in the reference and in real time, and paths without dispersive hits, the layer tiles
//! against tracing every tile, the dielectric layer view, an emissive particle seen through glass,
//! and each pixel's front layer.

use orr_gpu::{Hazards, KernelSet, Stages};
use orr_lighting::{LightingDebugView, LightingScratch, ReferenceSettings, ThinLens, ViewLighting};
use orr_math::{DVec3, Mat3, Vec2, Vec3};
use orr_pack::material::{Material, slot};
use orr_scene::Opacity;
use orr_scene::{BoundTexture, DirectionalLight, DiscProfile, Light, MaterialGpu, SceneRoot};
use tests::lighting::bed::{
    Accumulated, Analytic, BLACK_SPHERE, Bed, CHECKER_FLOOR, CLOUD_SPHERE, Capture,
    DEPTH_SPLIT_SLAB, DISPERSIVE_SPHERE, EMITTER_LUMINANCE, EXTENT, FLOOR, FURNACE_RADIANCE,
    FlatColor, FrostGuide, GLASS_SLAB, GLASS_SPHERE, IDEAL_WINDOW, Item, LIGHT_FLOOR, LINE,
    LINE_HALF_HEIGHT, LINE_HALF_WIDTH, LIT_SLAB, MILK_SIGMA_S, MILK_SIGMA_T, MILKY_SLAB,
    MIXED_SLAB, NEAR, OverlayFrontLayer, PRESENCE_VEIL, PRESENCE_VEIL_OPACITY, PRISM, PRISM_ABBE,
    PRISM_HALF_HEIGHT, PRISM_IOR, Particle, ParticleLook, Paths, ROUGH_GLASS_SPHERE, ROUGH_SLAB,
    SLAB_THICKNESS, SMOOTH_FLOOR, SUN, SpareView, Spec, StrandRow, TINTED_SLAB, TWO_SIDED_SLAB,
    WATER_BOX, WHITE_SPHERE, WIDE_GLASS, YIELDING_WATER, assert_close, assert_within_noise,
    fresnel, image_mean, pixel_of, prism_corners, reference, surface_mean, water_transmission,
};
use tests::lighting::shaders::interior_probe;
use tests::lighting::welch::assert_mean;
use tests::lighting::{assert_clean, pipeline, readback, render, run, upload};

/// `MATERIAL_NONE`.
const NONE: u32 = u32::MAX;

/// The front layer at the image's center after the camera turned for one frame, against the
/// depth and motion of an opaque floor in its plane: over a floor at y = 0, a smooth glass
/// slab's top or a veil of low coverage is the front layer, a particle above 0.1 coverage is
/// when it is nearest, and glass in front of a particle keeps it. A particle under the floor
/// or of low coverage, or a layer that is not there, leaves no front layer. The layer's weight
/// is the veil's coverage, the overlay's, and for glass the share of the light it reflects.
#[test]
fn the_front_layer_is_the_nearest_overlay_or_see_through_layer() {
    let mut realtime = paths(ViewLighting::default());
    realtime.overlay_front = true;
    let eye = Vec3::new(0.0, 5.0, 0.01);
    let turned = Vec3::new(0.15, 0.05, 0.0);
    let spec = |copies| from_above(copies, Vec::new(), eye.y);
    let [w, h] = EXTENT;
    let pixels: Vec<usize> = (h / 2 - 4..h / 2 + 4)
        .flat_map(|y| (w / 2 - 4..w / 2 + 4).map(move |x| (y * w + x) as usize))
        .collect();
    let front = |copies: Vec<Item>, particle: Option<(f32, f32)>| {
        let mut bed = Bed::with(spec(copies));
        if let Some((y, opacity)) = particle {
            bed.set_particles(
                &[Particle {
                    center: Vec3::new(0.0, y, 0.0),
                    size: 0.3,
                }],
                ParticleLook {
                    albedo: [0.5; 3],
                    emission: [0.0; 3],
                    opacity,
                    anisotropy: 0.0,
                },
                Opacity::Particle,
            );
        }
        render_paths(&mut bed, &realtime, 1);
        bed.follow(eye, turned, 1, &mut |list, f| realtime.record(list, f));
        realtime.overlay_front(&mut bed)
    };
    // The depth and motion of an opaque floor at height y, as the G-buffer has them.
    let plane = |y: f32| {
        let mut bed = Bed::with(spec(vec![at(FLOOR, Vec3::new(0.0, y, 0.0))]));
        render_paths(&mut bed, &realtime, 1);
        bed.follow(eye, turned, 1, &mut |list, f| realtime.record(list, f));
        let g = bed.guides();
        (
            g.depth.iter().map(|d| d[0]).collect::<Vec<_>>(),
            g.motion.iter().map(|m| [m[0], m[1]]).collect::<Vec<_>>(),
        )
    };
    let floor = at(FLOOR, Vec3::ZERO);
    let slab = at(TINTED_SLAB, Vec3::new(0.0, 0.5, 0.0));
    let veil = at(PRESENCE_VEIL, Vec3::new(0.0, 1.0, 0.0));
    let slab_top = 0.5 + SLAB_THICKNESS * 0.5;

    let is_plane = |what: &str, front: &OverlayFrontLayer, y: f32| {
        let (depth, motion) = (&front.depth, &front.motion);
        let (want_depth, want_motion) = plane(y);
        for &i in &pixels {
            assert!(
                (depth[i] / want_depth[i] - 1.0).abs() < 1e-3,
                "{what}: pixel {i} depth {} against {}",
                depth[i],
                want_depth[i]
            );
            let (m, want) = (motion[i], want_motion[i]);
            assert!(
                (m[0] - want[0]).abs() < 2e-4 && (m[1] - want[1]).abs() < 2e-4,
                "{what}: pixel {i} motion {m:?} against {want:?}"
            );
        }
        assert!(want_motion[pixels[0]][0].abs() > 1e-3, "the camera turned");
    };
    let is_empty = |what: &str, front: OverlayFrontLayer| {
        for &i in &pixels {
            assert_eq!(front.depth[i], 0.0, "{what}: pixel {i}");
            assert_eq!(front.motion[i], [0.0; 2], "{what}: pixel {i}");
            assert_eq!(front.weight[i], 0.0, "{what}: pixel {i}");
        }
    };
    let weighs = |what: &str, front: &OverlayFrontLayer, range: std::ops::Range<f32>| {
        for &i in &pixels {
            let w = front.weight[i];
            assert!(range.contains(&w), "{what}: pixel {i} weight {w}");
        }
    };

    is_empty("an opaque floor", front(vec![floor], None));
    let glass = front(vec![floor, slab], None);
    is_plane("glass with what lies behind dominant", &glass, slab_top);
    weighs("glass", &glass, 0.005..0.5);
    let opacity = PRESENCE_VEIL_OPACITY;
    let veiled = front(vec![floor, veil], None);
    is_plane("a veil below half coverage", &veiled, 1.0);
    weighs("a veil", &veiled, opacity - 0.005..opacity + 0.005);
    let open = front(vec![floor], Some((1.0, 0.5)));
    is_plane("a particle in the open", &open, 1.0);
    weighs("a particle", &open, 0.495..0.505);
    let above = front(vec![floor, slab], Some((1.5, 0.5)));
    is_plane("a particle above glass", &above, 1.5);
    weighs("a particle above glass", &above, 0.495..0.505);
    let below = front(vec![floor, slab], Some((0.2, 0.5)));
    is_plane("a particle below glass", &below, slab_top);
    weighs(
        "a particle below glass, which the glass shows",
        &below,
        0.005..0.5,
    );
    is_empty(
        "a particle under the floor",
        front(vec![floor], Some((-1.0, 0.5))),
    );
    is_empty(
        "a particle below the coverage",
        front(vec![floor], Some((1.0, 0.05))),
    );
    assert_clean();
}

fn paths(settings: ViewLighting) -> Paths {
    Paths::new(&KernelSet::default(), settings)
}

fn render_paths(bed: &mut Bed, paths: &Paths, frames: u32) -> Accumulated {
    bed.accumulate(frames, 1, &mut |list, f| paths.record(list, f))
}

fn at(model: &'static str, at: Vec3) -> Item {
    Item {
        model,
        linear: Mat3::IDENTITY,
        at,
    }
}

/// A camera 3-4 m above `copies`, looking straight down at the origin.
fn from_above(copies: Vec<Item>, lights: Vec<Light>, height: f32) -> Spec {
    Spec {
        copies,
        lights,
        environment: None,
        eye: Vec3::new(0.0, height, 0.01),
        target: Vec3::ZERO,
        fov_y: 0.3,
        focus: None,
    }
}

/// Mean rgb of the `side` x `side` pixels at the image's center.
fn center(a: &Accumulated, side: u32) -> [f64; 3] {
    let [w, h] = EXTENT;
    a.around(Vec2::new(w as f32, h as f32) * 0.5, side / 2)
}

/// Mean of `v` over the `2 half` pixels of column `x` around the image's middle row.
fn column_mean(v: impl Fn(usize) -> f32, x: u32, half: u32) -> f32 {
    let [w, h] = EXTENT;
    let rows = h / 2 - half..h / 2 + half;
    let count = rows.len() as f32;
    rows.map(|y| v((y * w + x) as usize)).sum::<f32>() / count
}

/// Per crossing of `script`, a material and whether it is entered: the interior list after it,
/// innermost last, the innermost entry other than the material, and whether the list hides the
/// surface crossed. Each material's priority is `priorities`' entry.
fn interior_lists(priorities: &[i32], script: &[(u32, u32)]) -> Vec<([u32; 4], u32, bool)> {
    let materials: Vec<_> = priorities
        .iter()
        .map(|&priority| {
            let solid = Material {
                transmission_weight: 1.0,
                priority,
                ..Default::default()
            };
            MaterialGpu::new(&solid, &[BoundTexture::NONE; slot::COUNT])
        })
        .collect();
    let materials = upload(&materials, "interior materials");
    let scene = SceneRoot {
        materials: materials.gpu(),
        ..bytemuck::Zeroable::zeroed()
    };
    let scene = upload(&[scene], "interior scene");
    let steps: Vec<_> = script
        .iter()
        .map(|&(material, front)| interior_probe::Crossing { material, front })
        .collect();
    let steps = upload(&steps, "interior steps");
    let lists = readback::<[u32; 4]>(script.len() as u64, "interior lists");
    let outside = readback::<u32>(script.len() as u64, "interior outside");
    let hidden = readback::<u32>(script.len() as u64, "interior hidden");
    let root = upload(
        &[interior_probe::Root {
            steps: steps.gpu(),
            lists: lists.gpu(),
            outside: outside.gpu(),
            hidden: hidden.gpu(),
            scene: scene.gpu(),
            count: script.len() as u32,
            _pad0: 0,
        }],
        "interior root",
    );
    let probe = pipeline(&interior_probe::MODULE, "main");
    let mut list = render().command_list().unwrap();
    list.dispatch(&probe, root.gpu(), [1, 1, 1]);
    list.barrier(Stages::COMPUTE, Stages::HOST, Hazards::empty());
    run(list);
    let (lists, outside) = (lists.as_slice().unwrap(), outside.as_slice().unwrap());
    let hidden = hidden.as_slice().unwrap();
    let out = (0..script.len())
        .map(|i| (lists[i], outside[i], hidden[i] != 0))
        .collect();
    assert_clean();
    out
}

#[test]
fn the_interior_list_keeps_nested_media_innermost_last() {
    let script = [
        (1, 1),
        (2, 1),
        (2, 0),
        (3, 1),
        (4, 1),
        (5, 1),
        (6, 1),
        (4, 0),
        (9, 0),
        (5, 1),
    ];
    let n = NONE;
    let wanted = [
        ([1, n, n, n], n, false),
        ([1, 2, n, n], 1, false),
        ([1, n, n, n], 1, false),
        ([1, 3, n, n], 1, false),
        ([1, 3, 4, n], 3, false),
        ([1, 3, 4, 5], 4, false),
        // A full list drops its outermost entry.
        ([3, 4, 5, 6], 5, false),
        ([3, 5, 6, n], 6, false),
        // Leaving a medium the list does not hold, or entering one it holds, changes nothing.
        ([3, 5, 6, n], 6, false),
        ([3, 5, 6, n], 6, false),
    ];
    assert_eq!(interior_lists(&[0; 10], &script), wanted);
}

/// Of two solids that overlap, the one of the higher priority is there, whichever was entered
/// first, and hides the other's surface (Schmidt and Budge 2002, "Simple nested dielectrics in
/// ray traced images", section 3).
#[test]
fn a_higher_priority_holds_where_solids_overlap() {
    // Water, glass and ice, a second glass, and smoke.
    let priorities = [-1, 0, 1, 0, -2];
    let (water, glass, ice, other, smoke) = (0, 1, 2, 3, 4);
    let script = [
        // Water whose surface lies inside the glass that holds it.
        (glass, 1),
        (water, 1),
        (glass, 0),
        // Ice that sticks out of the water, left through the water's top first.
        (ice, 1),
        (water, 0),
        (water, 1),
        (ice, 0),
        // Equal priorities nest in the order they were entered.
        (glass, 1),
        (other, 1),
        (ice, 1),
        // A full list doesn't take one that would be its outermost entry.
        (smoke, 1),
        // Ice hides the surfaces of every solid that it overlaps.
        (glass, 0),
    ];
    let n = NONE;
    let wanted = [
        ([glass, n, n, n], n, false),
        ([water, glass, n, n], glass, true),
        ([water, n, n, n], water, false),
        ([water, ice, n, n], water, false),
        ([ice, n, n, n], ice, true),
        ([water, ice, n, n], ice, true),
        ([water, n, n, n], water, false),
        ([water, glass, n, n], water, false),
        ([water, glass, other, n], glass, false),
        ([water, glass, other, ice], other, false),
        ([water, glass, other, ice], ice, true),
        ([water, other, ice, n], ice, true),
    ];
    assert_eq!(interior_lists(&priorities, &script), wanted);
}

/// A tinted slab over an emitter, seen straight down: Fresnel at both faces and Beer's law
/// over the thickness, its internal reflections included. A double-sided slab has the same
/// interior, which a ray leaves at its back faces.
#[test]
fn a_slab_transmits_its_beer_law_share_between_two_fresnel_faces() {
    let (f, t) = (fresnel(1.5, 1.0), 0.5);
    let through = (1.0 - f) * (1.0 - f) * t / (1.0 - f * f * t * t);
    let l = f64::from(EMITTER_LUMINANCE) * through;
    for slab in [TINTED_SLAB, TWO_SIDED_SLAB] {
        let spec = from_above(
            vec![
                at(LIGHT_FLOOR, Vec3::ZERO),
                at(slab, Vec3::new(0.0, 0.5, 0.0)),
            ],
            Vec::new(),
            3.0,
        );
        let image = render_paths(&mut Bed::with(spec), &paths(reference(2)), 32);
        assert_close(slab, center(&image, 8), [l; 3], 0.015);
    }
    assert_clean();
}

/// Water whose mesh reaches a third of the way into the glass it lies on or under, over an emitter
/// seen straight down: the glass is there where the two overlap, so the light crosses two thirds of
/// the water and three faces, air to water, water to glass and glass to air, from either side.
#[test]
fn water_that_overlaps_glass_ends_at_the_glass() {
    let (r1, r2, r3) = (
        fresnel(1.33, 1.0),
        fresnel(1.5 / 1.33, 1.0),
        fresnel(1.5, 1.0),
    );
    let t = 0.5f64.powf(2.0 / 3.0);
    // The glass with the faces on its two sides, then the water over it.
    let glass = (1.0 - r2) * (1.0 - r3) / (1.0 - r2 * r3);
    let back = r2 + (1.0 - r2).powi(2) * r3 / (1.0 - r2 * r3);
    let through = (1.0 - r1) * t * glass / (1.0 - r1 * back * t * t);
    let l = f64::from(EMITTER_LUMINANCE) * through;
    let (low, high) = (0.5, 0.5 + SLAB_THICKNESS * 2.0 / 3.0);
    for (water, glass) in [(high, low), (low, high)] {
        let spec = from_above(
            vec![
                at(LIGHT_FLOOR, Vec3::ZERO),
                at(YIELDING_WATER, Vec3::new(0.0, water, 0.0)),
                at(WIDE_GLASS, Vec3::new(0.0, glass, 0.0)),
            ],
            Vec::new(),
            3.0,
        );
        for settings in [reference(2), ViewLighting::default()] {
            let mut bed = Bed::with_features(spec.clone(), &[]);
            let image = render_paths(&mut bed, &paths(settings), 32);
            let what = format!(
                "water at {water}, reference {}",
                settings.reference.is_some()
            );
            assert_close(&what, center(&image, 8), [l; 3], 0.015);
        }
    }
    assert_clean();
}

/// A path reads a textured `transmission_depth` where it enters the slab. The slab tilts 45
/// degrees about x, so the view refracts along its local z and enters where the texture holds
/// 128 / 255, taking that much more extinction than the slab's own depth, and leaves where it holds
/// 1. Internal reflections keep the reading of the entry.
#[test]
fn a_path_takes_the_texels_of_a_textured_depth_where_it_enters() {
    let tilt = std::f64::consts::FRAC_PI_4;
    let inside = (tilt.sin() / 1.5).asin();
    let chord = f64::from(SLAB_THICKNESS) / inside.cos();
    let (f, t) = (
        fresnel(1.5, tilt.cos()),
        0.5f64.powf(chord / f64::from(SLAB_THICKNESS) * 255.0 / 128.0),
    );
    let through = (1.0 - f) * (1.0 - f) * t / (1.0 - f * f * t * t);
    let spec = from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            Item {
                model: DEPTH_SPLIT_SLAB,
                linear: Mat3::from_rotation_x(tilt as f32),
                at: Vec3::new(0.0, 0.5, 0.0),
            },
        ],
        Vec::new(),
        3.0,
    );
    let image = render_paths(&mut Bed::with(spec), &paths(reference(2)), 32);
    let l = f64::from(EMITTER_LUMINANCE) * through;
    assert_close("through the slab", center(&image, 8), [l; 3], 0.015);
    assert_clean();
}

/// One model holding the emitter and the tinted slab shows what the two models show: each cluster
/// traces and rasters by its own class, so the emitter is the G-buffer's surface (black against a
/// white sky and the white glass) and the slab a layer in front of it.
#[test]
fn a_model_mixing_classes_traces_each_cluster_by_its_class() {
    let spec = from_above(
        vec![at(MIXED_SLAB, Vec3::new(0.0, 0.5, 0.0))],
        Vec::new(),
        3.0,
    );
    let mut bed = Bed::with(spec);
    let settings = paths(reference(2));
    let frames: Vec<f64> = Vec::from_fn(8, |_| center(&render_paths(&mut bed, &settings, 4), 8)[1]);
    let (f, t) = (fresnel(1.5, 1.0), 0.5);
    let through = (1.0 - f) * (1.0 - f) * t / (1.0 - f * f * t * t);
    assert_mean(
        "slab",
        &frames,
        f64::from(EMITTER_LUMINANCE) * through,
        0.01,
    );
    let flat = FlatColor::new([1.0; 3]);
    let surface = bed.accumulate(1, 0, &mut |list, f| flat.record(list, f));
    let [w, h] = EXTENT;
    let held = surface.mean[(h / 2 * w + w / 2) as usize];
    assert_eq!(held, [0.0, 0.0, 0.0, 1.0], "the G-buffer's center pixel");
    assert_clean();
}

/// Opaque geometry that rays trace and the camera doesn't see, between the eye and the tinted slab,
/// leaves the slab as the camera sees it. In real time the camera ray of a layered tile looks for
/// layers alone, since the G-buffer holds the opaque surface the camera sees; the reference's camera
/// rays trace what the camera sees. A black sphere is a model of opaque geometry alone; the mixed
/// slab's emitter, with its own slab off to the side, is opaque geometry of a model that mixes
/// classes, which the search goes on past.
#[test]
fn traced_opaque_geometry_before_the_gbuffer_surface_hides_no_layer() {
    let (f, t) = (fresnel(1.5, 1.0), 0.5);
    let through = (1.0 - f) * (1.0 - f) * t / (1.0 - f * f * t * t);
    let views = [
        ViewLighting {
            max_bounces: 2,
            local_light_share: 0.0,
            ..ViewLighting::default()
        },
        reference(2),
    ]
    .map(paths);
    for traced in [
        Item {
            model: BLACK_SPHERE,
            linear: Mat3::from_diagonal(Vec3::splat(0.2)),
            at: Vec3::new(0.0, 1.5, 0.0),
        },
        at(MIXED_SLAB, Vec3::new(0.0, 1.2, -0.8)),
    ] {
        let mut bed = Bed::with(from_above(
            vec![
                at(LIGHT_FLOOR, Vec3::ZERO),
                at(TINTED_SLAB, Vec3::new(0.0, 0.5, 0.0)),
            ],
            Vec::new(),
            3.0,
        ));
        bed.add_traced(traced);
        for view in &views {
            let frames: Vec<f64> =
                Vec::from_fn(8, |_| center(&render_paths(&mut bed, view, 4), 8)[1]);
            assert_mean(
                traced.model,
                &frames,
                f64::from(EMITTER_LUMINANCE) * through,
                0.01,
            );
        }
    }
    assert_clean();
}

/// An emitter inside the tinted slab, seen straight down: the view enters by Fresnel, Beer's law
/// runs to the emitter, and refraction scales its radiance by 1 / n^2.
#[test]
fn an_emitter_inside_glass_reaches_the_eye_by_beer_and_the_squared_ior() {
    let spec = from_above(
        vec![at(LIT_SLAB, Vec3::new(0.0, 0.5, 0.0))],
        Vec::new(),
        3.0,
    );
    let mut bed = Bed::with(spec);
    let settings = paths(reference(2));
    let frames: Vec<f64> = Vec::from_fn(8, |_| center(&render_paths(&mut bed, &settings, 4), 8)[1]);
    let beer = 0.5f64.powf(0.5 * f64::from(SLAB_THICKNESS) / 0.3);
    let enter = 1.0 - fresnel(1.5, 1.0);
    let l = f64::from(EMITTER_LUMINANCE) * enter * beer / (1.5 * 1.5);
    assert_mean("emitter in glass", &frames, l, 0.01);
    assert_clean();
}

/// A clear glass sphere in a uniform environment keeps at most, and here nearly all, the
/// environment's radiance.
#[test]
fn a_glass_sphere_in_a_furnace_keeps_its_energy() {
    let settings = ViewLighting {
        dielectric_depth: 8,
        ..reference(4)
    };
    let image = render_paths(
        &mut Bed::with(sphere_furnace(GLASS_SPHERE)),
        &paths(settings),
        16,
    );
    let mean = surface_mean(&image);
    for c in 0..3 {
        let ratio = mean[c] / f64::from(FURNACE_RADIANCE[c]);
        assert!(
            (0.97..=1.005).contains(&ratio),
            "channel {c}: {ratio} of the environment"
        );
    }
    assert_clean();
}

/// A rough glass sphere in a uniform environment keeps the energy of the paths that reflect
/// inside it more often than the dielectric depth.
#[test]
fn a_rough_glass_sphere_in_a_furnace_keeps_its_energy_past_the_dielectric_depth() {
    let settings = ViewLighting {
        dielectric_depth: 2,
        ..ViewLighting::default()
    };
    let mut bed = Bed::with(sphere_furnace(ROUGH_GLASS_SPHERE));
    let image = render_paths(&mut bed, &paths(settings), 64);
    assert_furnace_white(surface_mean(&image), 0.99..=1.01);
    assert_clean();
}

/// A white diffuse sphere beside a clear glass one in a uniform environment returns the
/// environment on its side that faces the glass, in real time and in the reference: the light
/// it takes through the glass, where shadow rays end, comes in full by BSDF rays. So it does beside
/// a row of glass, through which a real-time path goes straight on past its eighth layer. The
/// window's pixels read at most four light tiles between them in a frame, so its mean settles
/// slowly: the frames are as many as put the 1% several times past its spread.
#[test]
fn a_diffuse_sphere_beside_glass_in_a_furnace_returns_the_environment() {
    let white = Vec3::new(-1.1, 0.0, 0.0);
    for glasses in [1u8, 6] {
        let row = (0..glasses).map(|i| at(GLASS_SPHERE, Vec3::X * (1.1 + 2.2 * f32::from(i))));
        let spec = Spec {
            copies: std::iter::once(at(WHITE_SPHERE, white))
                .chain(row)
                .collect(),
            lights: Vec::new(),
            environment: Some(FURNACE_RADIANCE),
            eye: Vec3::new(0.0, 0.0, 6.0),
            target: Vec3::ZERO,
            fov_y: 0.8,
            focus: None,
        };
        let facing = pixel_of(&spec, white + Vec3::new(0.8, 0.0, 0.6));
        let mut bed = Bed::with(spec);
        for (what, settings) in [
            ("real time", ViewLighting::default()),
            ("reference", reference(8)),
        ] {
            let image = render_paths(&mut bed, &paths(settings), 512);
            let got = image.around(facing, 4);
            assert_close(
                &format!("{what}, {glasses} glass spheres"),
                got,
                FURNACE_RADIANCE.map(f64::from),
                0.01,
            );
        }
    }
    assert_clean();
}

/// A scattering slab under a wide sun disc 20 degrees from the zenith, seen straight down, so
/// that its top mirrors none of the disc into view, against the single-scattering integral of the same model over the disc: each direction's
/// light refracts into the medium by Fresnel, its beam narrowing to the refracted cosine,
/// scatters isotropically once, and leaves through the camera's refraction, which scales
/// radiance by 1 / n^2. Shadow rays end at the slab, so the light comes by the bent rays alone.
#[test]
fn a_scattering_slab_matches_single_scattering_within_5_percent() {
    const RADIUS: f32 = 0.25;
    let tilt = 20f32.to_radians();
    let axis = Vec3::new(tilt.sin(), tilt.cos(), 0.0);
    let sun = DirectionalLight {
        direction_to_light: axis,
        illuminance: Vec3::splat(1000.0),
        angular_radius: RADIUS,
        disc: DiscProfile::Uniform,
    };
    let spec = from_above(
        vec![at(MILKY_SLAB, Vec3::new(0.0, 0.5, 0.0))],
        vec![Light::Directional(sun)],
        4.0,
    );
    let image = render_paths(&mut Bed::with(spec), &paths(reference(0)), 128);
    let (sigma_t, sigma_s) = (f64::from(MILK_SIGMA_T), f64::from(MILK_SIGMA_S));
    let depth = 1.0;
    let leave = 1.0 - fresnel(1.5, 1.0);
    let phase = 1.0 / (4.0 * std::f64::consts::PI);
    // The disc's radiance, uniform, from its illuminance on a plane facing it.
    let r = f64::from(RADIUS);
    let disc = 1000.0 / (std::f64::consts::PI * r.sin().powi(2));
    let (u, v) = {
        let a = axis.as_dvec3();
        let u = a.cross(DVec3::Z).normalize();
        (u, a.cross(u))
    };
    const STEPS: u32 = 256;
    let mut l = 0.0;
    let cos_r = r.cos();
    for i in 0..STEPS {
        for j in 0..STEPS {
            // A uniform grid over the cap's cosine and azimuth.
            let c = 1.0 - (1.0 - cos_r) * (f64::from(i) + 0.5) / f64::from(STEPS);
            let phi = std::f64::consts::TAU * (f64::from(j) + 0.5) / f64::from(STEPS);
            let s = (1.0 - c * c).sqrt();
            let w = c * axis.as_dvec3() + s * (phi.cos() * u + phi.sin() * v);
            let d_omega = std::f64::consts::TAU * (1.0 - cos_r) / f64::from(STEPS * STEPS);
            let mu = w.y;
            let mu_t = (1.0 - (1.0 - mu * mu) / (1.5 * 1.5)).sqrt();
            let k = sigma_t * (1.0 + 1.0 / mu_t);
            let beam = disc * d_omega * mu * (1.0 - fresnel(1.5, mu)) / mu_t;
            l += beam * leave * phase * sigma_s * (1.0 - (-k * depth).exp()) / k / (1.5 * 1.5);
        }
    }
    assert_close("single scattering", center(&image, 16), [l; 3], 0.05);
    assert_clean();
}

/// The scattering slab under a point lamp 200 m away 20 degrees from the zenith, against the same
/// single-scattering integral: the lamp's light reaches a scatter by the chain through the slab's
/// top, whatever the medium takes along the straight way to the lamp, which its 200 m of milk put
/// below the least float. A lamp that far lights the slab as a sun of its illuminance does.
#[test]
fn a_far_lamp_over_a_scattering_slab_lights_its_scatters_by_their_chains() {
    let tilt = 20f64.to_radians();
    let axis = DVec3::new(tilt.sin(), tilt.cos(), 0.0);
    let (distance, illuminance) = (200.0f64, 1000.0f64);
    let lamp = DVec3::new(0.0, 1.0, 0.0) + axis * distance;
    let spec = from_above(
        vec![at(MILKY_SLAB, Vec3::new(0.0, 0.5, 0.0))],
        vec![Light::Point {
            position: lamp,
            intensity: Vec3::splat((illuminance * distance * distance) as f32),
            shaping: None,
            shadows: true,
        }],
        4.0,
    );
    let image = render_paths(&mut Bed::with(spec), &paths(reference(0)), 128);
    let (sigma_t, sigma_s) = (f64::from(MILK_SIGMA_T), f64::from(MILK_SIGMA_S));
    let mu = axis.y;
    let mu_t = (1.0 - (1.0 - mu * mu) / (1.5 * 1.5)).sqrt();
    let k = sigma_t * (1.0 + 1.0 / mu_t);
    let beam = illuminance * mu * (1.0 - fresnel(1.5, mu)) / mu_t;
    let l = beam * (1.0 - fresnel(1.5, 1.0)) * sigma_s / (4.0 * std::f64::consts::PI)
        * (1.0 - (-k).exp())
        / k
        / (1.5 * 1.5);
    assert_close("single scattering", center(&image, 16), [l; 3], 0.05);
    assert_clean();
}

/// A sphere of non-absorbing scattering medium in a uniform environment keeps at most its
/// energy.
#[test]
fn an_albedo_one_medium_keeps_at_most_its_energy() {
    let settings = ViewLighting {
        dielectric_depth: 8,
        ..reference(32)
    };
    let image = render_paths(
        &mut Bed::with(sphere_furnace(CLOUD_SPHERE)),
        &paths(settings),
        16,
    );
    let mean = surface_mean(&image);
    for c in 0..3 {
        let ratio = mean[c] / f64::from(FURNACE_RADIANCE[c]);
        assert!(
            (0.3..=1.02).contains(&ratio),
            "channel {c}: {ratio} of the environment"
        );
    }
    assert_clean();
}

/// A black veil of opacity 1/4 over an emitter passes three quarters of its light.
#[test]
fn presence_layers_pass_light_by_their_opacity() {
    let spec = from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            at(PRESENCE_VEIL, Vec3::new(0.0, 0.5, 0.0)),
        ],
        Vec::new(),
        3.0,
    );
    let image = render_paths(&mut Bed::with(spec), &paths(reference(1)), 64);
    let l = f64::from(EMITTER_LUMINANCE) * f64::from(1.0 - PRESENCE_VEIL_OPACITY);
    assert_close("veil", center(&image, 16), [l; 3], 0.03);
    assert_clean();
}

/// The floor seen from inside a water box lit by the sun: against the same floor without
/// water, the water's absorption along the camera ray and along the sun's refracted path from
/// the surface, and Fresnel where sunlight enters.
#[test]
fn a_camera_inside_water_sees_its_absorption() {
    let eye = Vec3::new(0.0, 1.5, 2.0);
    let spec = |copies| Spec {
        copies,
        lights: vec![Light::Directional(SUN)],
        environment: None,
        eye,
        target: Vec3::ZERO,
        fov_y: 0.3,
        focus: None,
    };
    let top = 3.99;
    // The box widened to 24 m, so the sunlight its sides pass lands on the floor only past
    // 10 m from the middle.
    let mut wet = Bed::with(spec(vec![
        at(FLOOR, Vec3::ZERO),
        Item {
            model: WATER_BOX,
            linear: Mat3::from_diagonal(Vec3::new(4.0, 1.0, 4.0)),
            at: Vec3::new(0.0, top - 2.0, 0.0),
        },
    ]));
    let water = wet.material(WATER_BOX);
    let inside = ViewLighting {
        camera_medium: Some(water),
        ..reference(0)
    };
    let under = center(&render_paths(&mut wet, &paths(inside), 64), 4);
    let mut dry = Bed::with(spec(vec![at(FLOOR, Vec3::ZERO)]));
    let open = center(&render_paths(&mut dry, &paths(reference(0)), 64), 4);
    let sun = SUN.direction_to_light.normalize();
    // The sunlight refracts at the surface on its way down to the floor.
    let mu = f64::from(sun.y);
    let mu_t = (1.0 - (1.0 - mu * mu) / (1.33 * 1.33)).sqrt();
    let path = f64::from(eye.length()) + f64::from(top) / mu_t;
    let leave = 1.0 - fresnel(1.33, mu);
    let transmitted = water_transmission();
    let wanted: [f64; 3] = std::array::from_fn(|c| open[c] * leave * transmitted[c].powf(path));
    assert_close("under water", under, wanted, 0.05);
    assert_clean();
}

/// An eye in water just over a glass slab, its near plane inside the slab: under the reference,
/// whose pinhole rays start at the near plane in the interiors there, the emitter under both
/// takes the slab from the near plane down, the face into the water, the water below it and the
/// squared IOR ratio of that refraction. A real-time path starts on the slab's bottom face in the
/// near-plane list's interiors, which must keep the water around the slab too; its froxels hold
/// the camera segment, which a clear slab and the short gap of water above it barely dim.
#[test]
fn a_near_plane_inside_a_solid_in_water_keeps_both_interiors() {
    let slab = 2.0f32;
    let gap = NEAR * 0.5;
    let mut bed = Bed::with(from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            at(WATER_BOX, Vec3::new(0.0, 1.99, 0.0)),
            at(TINTED_SLAB, Vec3::new(0.0, slab, 0.0)),
        ],
        Vec::new(),
        slab + SLAB_THICKNESS * 0.5 + gap,
    ));
    let inside = ViewLighting {
        camera_medium: Some(bed.material(WATER_BOX)),
        ..reference(2)
    };
    let got = center(&render_paths(&mut bed, &paths(inside), 16), 4);
    let in_slab = f64::from(1.0 - (NEAR - gap) / SLAB_THICKNESS);
    let below = f64::from(slab - SLAB_THICKNESS * 0.5);
    let leave = 1.0 - fresnel(1.5 / 1.33, 1.0);
    let scale = (1.5f64 / 1.33).powi(2);
    let wanted = water_transmission().map(|c| {
        f64::from(EMITTER_LUMINANCE) * 0.5f64.powf(in_slab) * leave * scale * c.powf(below)
    });
    assert_close("through the slab and water", got, wanted, 0.02);
    // More strands in front of the near plane than the walk to it crosses surfaces.
    let top = slab + SLAB_THICKNESS * 0.5;
    bed.set_strands(StrandRow {
        count: 12,
        first: Vec3::new(-0.07, top + 0.003, 0.01),
        step: Vec3::new(0.0, 0.0018, 0.0),
        along: Vec3::new(0.17, 0.0, 0.0),
        radius: 0.0008,
        albedo: [0.05; 3],
    });
    let behind = center(&render_paths(&mut bed, &paths(inside), 16), 4);
    assert_close("past the strands", behind, got, 0.005);
    drop(bed);

    let mut bed = Bed::with(from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            at(WATER_BOX, Vec3::new(0.0, 1.99, 0.0)),
            at(GLASS_SLAB, Vec3::new(0.0, slab, 0.0)),
        ],
        Vec::new(),
        slab + SLAB_THICKNESS * 0.5 + gap,
    ));
    let real_time = ViewLighting {
        camera_medium: Some(bed.material(WATER_BOX)),
        max_bounces: 2,
        ..ViewLighting::default()
    };
    let got = center(&render_paths(&mut bed, &paths(real_time), 16), 4);
    let wanted =
        water_transmission().map(|c| f64::from(EMITTER_LUMINANCE) * leave * scale * c.powf(below));
    assert_close(
        "real time, through the clear slab and water",
        got,
        wanted,
        0.02,
    );
    assert_clean();
}

/// The same eye behind a lens: its rays start at the eye, in the water, so they cross the slab's
/// top face themselves and take the whole slab and the water on both sides of it.
#[test]
fn a_lens_ray_takes_the_interiors_at_the_lens_not_the_near_plane() {
    let slab = 2.0f32;
    let gap = NEAR * 0.5;
    let mut bed = Bed::with(from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            at(WATER_BOX, Vec3::new(0.0, 1.99, 0.0)),
            at(TINTED_SLAB, Vec3::new(0.0, slab, 0.0)),
        ],
        Vec::new(),
        slab + SLAB_THICKNESS * 0.5 + gap,
    ));
    let lens = ViewLighting {
        camera_medium: Some(bed.material(WATER_BOX)),
        reference: Some(ReferenceSettings {
            lens: Some(ThinLens {
                aperture_radius: 1e-5,
                focus_distance: 2.0,
            }),
            ..ReferenceSettings::default()
        }),
        ..reference(2)
    };
    let got = center(&render_paths(&mut bed, &paths(lens), 16), 4);
    let water = f64::from(gap + slab - SLAB_THICKNESS * 0.5);
    let leave = 1.0 - fresnel(1.5 / 1.33, 1.0);
    let wanted = water_transmission()
        .map(|c| f64::from(EMITTER_LUMINANCE) * 0.5 * leave * leave * c.powf(water));
    assert_close("through the slab and water", got, wanted, 0.02);
    assert_clean();
}

/// A camera turning in place moves every static point alike, whatever its depth, so the
/// glass slab's pixels take the same motion as the floor alone gives there.
#[test]
fn layer_guides_reproject_with_the_camera() {
    let realtime = paths(ViewLighting::default());
    let motion = |spec: Spec| {
        let mut bed = Bed::with(spec.clone());
        render_paths(&mut bed, &realtime, 1);
        let turned = spec.target + Vec3::new(0.15, 0.05, 0.0);
        bed.follow(spec.eye, turned, 1, &mut |list, f| realtime.record(list, f));
        bed.guides()
    };
    let glass = Analytic::DielectricSlab.spec();
    let floor = Spec {
        copies: vec![at(FLOOR, Vec3::ZERO)],
        ..glass.clone()
    };
    let (a, b) = (motion(glass), motion(floor));
    let mut layered = 0;
    for (i, (ma, mb)) in a.motion.iter().zip(&b.motion).enumerate() {
        assert!(
            (ma[0] - mb[0]).abs() < 2e-4 && (ma[1] - mb[1]).abs() < 2e-4,
            "pixel {i}: {ma:?} against {mb:?}"
        );
        if (a.depth[i][0] - b.depth[i][0]).abs() > 1e-4 {
            layered += 1;
        }
    }
    assert!(layered > 100, "only {layered} pixels took a layer's depth");
    assert_clean();
}

/// A checkered floor seen through an ideal window, which passes every ray on unbent, shades as
/// the floor seen directly: the camera sees it through the window, so its hits read their
/// texture with the same footprint and the view's mip bias as the camera rays' own. The bias is
/// large, so hits that read the finer levels of hits the camera does not see show a sharper
/// checker. The view is narrow, as a camera ray's footprint is its pixel's on the image plane, which
/// the cone past the window overstates away from the view's axis.
#[test]
fn a_floor_seen_through_an_ideal_window_shades_as_one_seen_directly() {
    let direct = Spec {
        copies: vec![at(CHECKER_FLOOR, Vec3::ZERO)],
        lights: Vec::new(),
        environment: Some([1.0; 3]),
        eye: Vec3::new(0.0, 1.5, 3.0),
        target: Vec3::new(0.0, 0.0, -1.0),
        fov_y: 0.2,
        focus: None,
    };
    let through = Spec {
        copies: vec![
            at(CHECKER_FLOOR, Vec3::ZERO),
            at(IDEAL_WINDOW, Vec3::new(0.0, 1.5, 2.0)),
        ],
        ..direct.clone()
    };
    let paths = paths(reference(1));
    let render = |spec, seed| {
        let mut bed = Bed::with(spec);
        bed.set_mip_bias(5.0);
        tests::lighting::bed::render_paths(&mut bed, &paths, 16, seed)
    };
    let seen = render(direct.clone(), 1);
    let noise = render(direct, 2);
    let windowed = render(through, 1);
    assert_within_noise("floor through the window", &windowed, &seen, &noise, 1.25);
    assert_clean();
}

/// Rough glass over an emitter's edge on a black floor: the frosted-glass term softens the
/// edge in the depth-of-field guide, darker on its lit side and lighter on its dark side. The guide keeps
/// what output wrote away from the edge, outside the glass and under smooth glass. The image is as
/// bright as without the pass.
#[test]
fn rough_glass_adds_its_blur_into_the_depth_of_field_guide() {
    const FILL: f32 = 0.25;
    let [w, _] = EXTENT;
    let render = |model| {
        let spec = from_above(
            vec![
                at(SMOOTH_FLOOR, Vec3::ZERO),
                at(LIGHT_FLOOR, Vec3::new(1.0, 0.01, 0.0)),
                at(model, Vec3::new(0.0, 0.5, 0.0)),
            ],
            Vec::new(),
            5.0,
        );
        let mut p = paths(ViewLighting::default());
        let plain = render_paths(&mut Bed::with(spec.clone()), &p, 1);
        p.frost_guide = Some(FrostGuide::new(FILL));
        let radiance = render_paths(&mut Bed::with(spec), &p, 1);
        assert_close(model, image_mean(&radiance), image_mean(&plain), 0.01);
        (radiance, p.frost_guide.as_ref().unwrap().read())
    };

    let (radiance, guide) = render(ROUGH_SLAB);
    let lit = column_mean(|i| radiance.mean[i][1], w / 2 + 12, 8);
    assert!(lit > 0.05 * EMITTER_LUMINANCE, "the emitter shows at {lit}");
    let term = |x| column_mean(|i| guide[i] - FILL, x, 8);
    assert!(term(w / 2) < -0.1 * lit, "lit side {}", term(w / 2));
    assert!(term(w / 2 - 1) > 0.1 * lit, "dark side {}", term(w / 2 - 1));
    for x in [w / 2 - 24, w / 2 + 24] {
        assert!(term(x).abs() < 0.01 * lit, "column {x}: {}", term(x));
    }
    for (i, &g) in guide[..(4 * w) as usize].iter().enumerate() {
        assert_eq!(g, FILL, "pixel {i} outside the glass");
    }

    let (_, smooth) = render(TINTED_SLAB);
    for (i, &g) in smooth.iter().enumerate() {
        assert_eq!(g, FILL, "pixel {i} under smooth glass");
    }
    assert_clean();
}

/// Blurring an even background changes nothing, however near the glass each part of it lies: behind
/// a tinted rough slab, where one emitter touches the glass, which blurs it by less than a pixel,
/// and one as bright lies far below, the frosted-glass term is 0 on both sides of the edge between
/// them.
#[test]
fn rough_glass_blurs_an_even_background_into_itself_at_any_distance() {
    let [w, _] = EXTENT;
    let spec = from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::new(-0.8, 0.0, 0.0)),
            at(LIGHT_FLOOR, Vec3::new(1.0, 1.99, 0.0)),
            at(ROUGH_SLAB, Vec3::new(0.0, 2.0 + 0.5 * SLAB_THICKNESS, 0.0)),
        ],
        Vec::new(),
        26.0,
    );
    let mut p = paths(ViewLighting::default());
    p.frost_guide = Some(FrostGuide::new(0.0));
    let radiance = render_paths(&mut Bed::with(spec), &p, 1);
    let guide = p.frost_guide.as_ref().unwrap().read();
    for x in w / 2 - 4..w / 2 + 4 {
        let lit = column_mean(|i| radiance.mean[i][1], x, 2);
        assert!(lit > 0.1 * EMITTER_LUMINANCE, "column {x} shows {lit}");
        let term = column_mean(|i| guide[i], x, 2);
        assert!(term.abs() < 0.01 * lit, "column {x} of {lit}: {term}");
    }
    assert_clean();
}

/// The blur of a rough slab changes nothing over a floor the sun lights evenly through it, so the
/// frosted-glass term there is no more than the noise of the sunlight on the floor, which one pixel
/// of each block takes for all of them.
#[test]
fn rough_glass_blurs_even_sunlight_into_itself() {
    const FILL: f32 = 0.25;
    let [w, h] = EXTENT;
    let mut bed = Bed::with(from_above(
        vec![
            at(FLOOR, Vec3::ZERO),
            at(ROUGH_SLAB, Vec3::new(0.0, 0.5, 0.0)),
        ],
        vec![Light::Directional(SUN)],
        5.0,
    ));
    bed.set_pre_exposure(1.0 / 4096.0);
    let mut p = paths(ViewLighting::default());
    p.frost_guide = Some(FrostGuide::new(FILL));
    let lit = center(&render_paths(&mut bed, &p, 32), 32)[1];
    let guide = p.frost_guide.as_ref().unwrap().read();
    let terms: Vec<f64> = (h / 2 - 16..h / 2 + 16)
        .flat_map(|y| (w / 2 - 16..w / 2 + 16).map(move |x| (y * w + x) as usize))
        .map(|i| f64::from((guide[i] - FILL).abs()))
        .collect();
    let mean = terms.iter().sum::<f64>() / terms.len() as f64;
    assert!(
        mean < 0.2 * lit,
        "the term is {mean} on average where the slab shows {lit}"
    );
    assert_clean();
}

/// The floor a rough glass sphere stands on takes in real time the light it takes in the reference.
/// Much of it is a wide sun's that bounce rays meet through the glass along chains no estimate finds.
/// Every pixel's rays meet it, though only one pixel's of each block can tell whose light it is.
/// 64 frames of the two modes differ by 4% from noise alone, so it takes 16 times as many.
#[test]
fn rays_that_meet_the_sun_through_rough_glass_keep_its_light() {
    let sun = DirectionalLight {
        angular_radius: 0.2,
        ..SUN
    };
    let shows = |lighting| {
        let mut bed = Bed::with(from_above(
            vec![
                at(FLOOR, Vec3::ZERO),
                at(ROUGH_GLASS_SPHERE, Vec3::new(0.0, 1.05, 0.0)),
            ],
            vec![Light::Directional(sun)],
            5.0,
        ));
        bed.set_pre_exposure(1.0 / 4096.0);
        center(&render_paths(&mut bed, &paths(lighting), 1024), 32)
    };
    let real_time = shows(ViewLighting {
        max_bounces: 2,
        ..ViewLighting::default()
    });
    assert_close("the floor", real_time, shows(reference(2)), 0.05);
    assert_clean();
}

/// A frosted pixel's background is its surface's light alone, which the layer chain's
/// transmittance weighs: under rough glass over an emitter's edge in absorbing water, the
/// frosted-glass term dims by the water's transmittance down to the surface once.
#[test]
fn the_frosted_glass_term_takes_the_water_behind_the_glass() {
    const FILL: f32 = 0.25;
    let [w, h] = EXTENT;
    // The water box is 4 m tall, its surface `depth` m above the floor, the glass in air above it.
    let pool = |depth: Option<f32>| {
        let mut copies = vec![
            at(SMOOTH_FLOOR, Vec3::ZERO),
            at(LIGHT_FLOOR, Vec3::new(1.0, 0.01, 0.0)),
            at(ROUGH_SLAB, Vec3::new(0.0, 2.5, 0.0)),
        ];
        if let Some(d) = depth {
            copies.push(at(WATER_BOX, Vec3::new(0.0, d - 2.0, 0.0)));
        }
        Bed::with(from_above(copies, Vec::new(), 5.0))
    };
    let mut p = paths(ViewLighting::default());
    p.frost_guide = Some(FrostGuide::new(FILL));
    // The term's step across the edge, its mean over 8 columns left of it (dark) less over 8
    // right of it (lit), over seeds.
    let step = |bed: &mut Bed, p: &Paths| {
        let mut sum = 0.0;
        for seed in 1..=16 {
            bed.accumulate(1, seed, &mut |list, f| p.record(list, f));
            let guide = p.frost_guide.as_ref().unwrap().read();
            let band = |x0: u32| {
                let rows = h / 2 - 8..h / 2 + 8;
                let sum: f64 = rows
                    .clone()
                    .flat_map(|y| (x0..x0 + 8).map(move |x| (y * w + x) as usize))
                    .map(|i| f64::from(guide[i] - FILL))
                    .sum();
                sum / (rows.len() * 8) as f64
            };
            sum += band(w / 2 - 8) - band(w / 2);
        }
        sum / 16.0
    };
    // The water's transmittance over `d` m, as the term's luminance weighs it.
    let t = water_transmission();
    let through = |d: f64| 0.25 * t[0].powf(d) + 0.5 * t[1].powf(d) + 0.25 * t[2].powf(d);
    // The background is the surface's light, which the chain's transmittance weighs once: the
    // water's surface 0.49 m over the emitter passes 1 - F of it.
    let surface = 1.0 - fresnel(1.33, 1.0);
    let [dry, shallow, deep] = [None, Some(0.5), Some(1.5)].map(|depth| step(&mut pool(depth), &p));
    let pools = [
        (shallow / dry, surface * through(0.49), "shallow"),
        (deep / shallow, through(1.0), "deeper"),
    ];
    for (got, want, of) in pools {
        assert!(
            (got / want - 1.0).abs() < 0.05,
            "the {of} pool scales the term by {got}, not by {want}"
        );
    }
    assert_clean();
}

/// The sphere `model` in a uniform environment, filling most of the view.
fn sphere_furnace(model: &'static str) -> Spec {
    Spec {
        copies: vec![at(model, Vec3::ZERO)],
        lights: Vec::new(),
        environment: Some(FURNACE_RADIANCE),
        eye: Vec3::new(0.0, 0.0, 4.0),
        target: Vec3::ZERO,
        fov_y: 0.6,
        focus: None,
    }
}

/// Checks each channel of `mean` is within `range` of the furnace's.
fn assert_furnace_white(mean: [f64; 3], range: std::ops::RangeInclusive<f64>) {
    for c in 0..3 {
        let ratio = mean[c] / f64::from(FURNACE_RADIANCE[c]);
        assert!(
            range.contains(&ratio),
            "channel {c}: {ratio} of the environment"
        );
    }
}

/// A clear dispersive glass sphere in a uniform environment keeps its energy and its color:
/// the wavelengths a path splits into return to white on average.
#[test]
fn a_dispersive_sphere_in_a_furnace_stays_white() {
    let settings = ViewLighting {
        dielectric_depth: 8,
        ..reference(4)
    };
    let image = render_paths(
        &mut Bed::with(sphere_furnace(DISPERSIVE_SPHERE)),
        &paths(settings),
        64,
    );
    assert_furnace_white(surface_mean(&image), 0.97..=1.02);
    assert_clean();
}

/// In real time a pixel seen through clear dispersive glass holds all four of its path's
/// wavelengths in each frame, not one: a single wavelength's Rec.2020 color has a negative
/// channel, which ray reconstruction does not average back. In a furnace each frame's pixels on
/// the sphere stay clear of negative channels, once the view holds the snapshots the frames
/// before asked for, and their mean over frames stays white.
#[test]
fn a_real_time_frame_through_dispersive_glass_holds_every_wavelength() {
    let realtime = paths(ViewLighting {
        dielectric_depth: 8,
        ..ViewLighting::default()
    });
    let mut bed = Bed::with(sphere_furnace(DISPERSIVE_SPHERE));
    render_paths(&mut bed, &realtime, 8);
    let frame = render_paths(&mut bed, &realtime, 1);
    let sphere: Vec<_> = frame.mean.iter().filter(|p| p[3] > 0.5).collect();
    assert!(!sphere.is_empty(), "nothing drawn");
    let negative = sphere
        .iter()
        .filter(|p| p[..3].iter().any(|&c| c < 0.0))
        .count();
    let share = negative as f64 / sphere.len() as f64;
    assert!(
        share < 0.1,
        "{share} of the sphere's pixels have a negative channel in one frame"
    );
    assert_furnace_white(
        surface_mean(&render_paths(&mut bed, &realtime, 32)),
        0.95..=1.03,
    );
    assert_clean();
}

/// Without a dispersive material, turning dispersion off changes no pixel's radiance or ray
/// count. The radiance compared is the BSDF rays': next-event estimation draws some of its
/// candidates from the light tiles, which the scene pass presamples by its own frame, not the
/// view's.
#[test]
fn paths_without_dispersive_hits_ignore_the_dispersion_setting() {
    let spec = from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            at(ROUGH_SLAB, Vec3::new(0.0, 0.5, 0.0)),
            at(GLASS_SPHERE, Vec3::new(0.6, 1.2, 0.0)),
        ],
        Vec::new(),
        3.0,
    );
    let mut bed = Bed::with(spec);
    let mut paths = paths(reference(2));
    let mut render = |dispersion, debug_view| {
        paths.settings = ViewLighting {
            dispersion,
            debug_view,
            ..reference(2)
        };
        render_paths(&mut bed, &paths, 2)
    };
    for view in [LightingDebugView::BsdfOnly, LightingDebugView::RaysPerPixel] {
        let (on, off, again) = (render(true, view), render(false, view), render(true, view));
        assert!(on.mean.iter().any(|p| p[3] > 0.5), "nothing drawn");
        assert!(on == again, "{view:?} differs between identical runs");
        assert!(on == off, "{view:?} differs");
    }
    assert_clean();
}

/// The CPU model's wavelength step, nm, over 360-830 nm.
const STEP_NM: f64 = 0.25;

fn wavelengths() -> impl Iterator<Item = f64> {
    (0..=(470.0 / STEP_NM) as usize).map(|i| 360.0 + i as f64 * STEP_NM)
}

/// The prism glass's IOR at `nm`: OpenPBR's Cauchy fit through its IOR at 587.6 nm and its
/// Abbe number over 486.1 and 656.3 nm.
fn prism_ior(nm: f64) -> f64 {
    let (d, f, c) = (587.6f64, 486.1f64, 656.3f64);
    let n_d = f64::from(PRISM_IOR);
    let b = (n_d - 1.0) / (f64::from(PRISM_ABBE) * (f.powi(-2) - c.powi(-2)));
    n_d + b * (nm.powi(-2) - d.powi(-2))
}

/// Refraction of unit `d` through a surface of unit normal `n` facing against it, from IOR
/// `from` to `to`; none on total internal reflection.
fn refract(d: DVec3, n: DVec3, from: f64, to: f64) -> Option<DVec3> {
    let eta = from / to;
    let c = -d.dot(n);
    let k = 1.0 - eta * eta * (1.0 - c * c);
    (k >= 0.0).then(|| eta * d + (eta * c - k.sqrt()) * n)
}

/// The prism's side faces: two corners and the outward normal.
fn prism_faces() -> [(DVec3, DVec3, DVec3); 3] {
    let corners = prism_corners().map(Vec3::as_dvec3);
    std::array::from_fn(|i| {
        let (p, q) = (corners[i], corners[(i + 1) % 3]);
        let n = DVec3::Y.cross(q - p).normalize();
        (p, q, if n.dot(p + q) < 0.0 { -n } else { n })
    })
}

/// A ray from `o` along `d` through the prism at IOR `ior`: where it leaves, its direction
/// and the Fresnel transmission of both faces.
fn through_prism(o: DVec3, d: DVec3, ior: f64) -> Option<(DVec3, DVec3, f64)> {
    let faces = prism_faces();
    // The nearest side face the ray meets from outside, or from inside.
    let hit = |o: DVec3, d: DVec3, inside: bool| {
        faces
            .iter()
            .filter_map(|&(p, q, n)| {
                let facing = d.dot(n);
                if facing == 0.0 || (facing > 0.0) != inside {
                    return None;
                }
                let t = (p - o).dot(n) / facing;
                let x = o + d * t;
                let along = (x - p).dot(q - p) / (q - p).length_squared();
                let on = (0.0..=1.0).contains(&along) && x.y.abs() < f64::from(PRISM_HALF_HEIGHT);
                (t > 1e-9 && on).then_some((t, x, n))
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
    };
    let (_, x1, n1) = hit(o, d, false)?;
    let inner = refract(d, n1, 1.0, ior)?;
    let (_, x2, n2) = hit(x1, inner, true)?;
    let out = refract(inner, -n2, ior, 1.0)?;
    let t = (1.0 - fresnel(ior, -d.dot(n1))) * (1.0 - fresnel(1.0 / ior, inner.dot(n2)));
    Some((x2, out, t))
}

/// A thin white line seen through a dispersive prism near minimum deviation splits into its
/// spectrum. Each pixel's ray, refracted at each wavelength's IOR, reaches the line over a
/// band of wavelengths; the CPU model adds their colors per pixel. The distance between the
/// blue and red channels' centroids along the rows, which the spread between 486 and 656 nm
/// sets, matches the model's within 2%, and each channel's light within 3%. Both are taken
/// over every row: a pixel's light comes from the few frames whose hero wavelength reaches the
/// line and whose Fresnel draws pass both faces, too few in a band of rows for those bounds.
#[test]
fn a_white_line_seen_through_a_prism_splits_by_the_abbe_number() {
    let ior = f64::from(PRISM_IOR);
    // The ray that refracts at 587.6 nm into a path parallel to the base.
    let [(_, _, entry), (base_start, base_end, _), _] = prism_faces();
    let inside = (base_end - base_start).normalize();
    let forward = -refract(-inside, -entry, ior, 1.0).expect("leaves the entry face");
    let eye = -forward * 3.0;
    let (exit, out, _) = through_prism(eye, forward, ior).expect("crosses the prism");
    let line_at = exit + out * 4.0;
    let facing = -out;
    let line = Item {
        model: LINE,
        linear: Mat3::from_rotation_y(facing.x.atan2(facing.z) as f32),
        at: line_at.as_vec3(),
    };
    let fov_y = 0.16f32;
    let spec = Spec {
        copies: vec![at(PRISM, Vec3::ZERO), line],
        lights: Vec::new(),
        environment: None,
        eye: eye.as_vec3(),
        target: Vec3::ZERO,
        fov_y,
        focus: None,
    };
    let image = render_paths(&mut Bed::with(spec), &paths(reference(0)), 256);

    let [w, h] = EXTENT;
    let (wf, hf) = (f64::from(w), f64::from(h));
    let back = -forward;
    let right = DVec3::Y.cross(back).normalize();
    let up = back.cross(right);
    let tan = f64::from(fov_y * 0.5).tan();
    let lateral = DVec3::Y.cross(facing);
    let luminance = f64::from(EMITTER_LUMINANCE);
    let mut rendered = vec![DVec3::ZERO; w as usize];
    for (i, p) in image.mean.iter().enumerate() {
        rendered[i % w as usize] += DVec3::new(p[0].into(), p[1].into(), p[2].into());
    }
    // What the model adds to each column in row `y`.
    let model_row = |y: u32| -> Vec<DVec3> {
        let sy = (1.0 - 2.0 * (f64::from(y) + 0.5) / hf) * tan;
        (0..w)
            .map(|x| {
                let sx = (2.0 * (f64::from(x) + 0.5) / wf - 1.0) * tan * wf / hf;
                let d = (forward + right * sx + up * sy).normalize();
                wavelengths()
                    .filter_map(|nm| {
                        let (o, d, t) = through_prism(eye, d, prism_ior(nm))?;
                        let toward = d.dot(-facing);
                        if toward <= 0.0 {
                            return None;
                        }
                        let off = o + d * ((line_at - o).dot(-facing) / toward) - line_at;
                        let on = off.dot(lateral).abs() < f64::from(LINE_HALF_WIDTH)
                            && off.y.abs() < f64::from(LINE_HALF_HEIGHT);
                        on.then(|| orr_color::d65_rec2020_density(nm) * (t * luminance * STEP_NM))
                    })
                    .sum::<DVec3>()
            })
            .collect()
    };
    // Every row, in bands of rows on a thread each, added in row order.
    let rows: Vec<u32> = (0..h).collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from);
    let mut model = vec![DVec3::ZERO; w as usize];
    std::thread::scope(|scope| {
        let bands: Vec<_> = rows
            .chunks(rows.len().div_ceil(threads))
            .map(|band| scope.spawn(|| band.iter().map(|&y| model_row(y)).collect::<Vec<_>>()))
            .collect();
        for band in bands {
            for row in band.join().expect("a model thread panicked") {
                for (sum, c) in model.iter_mut().zip(row) {
                    *sum += c;
                }
            }
        }
    });
    // The columns the model's spectrum spans. Light that reaches the line by other routes,
    // such as a reflection off the base between the two refractions, which undoes the
    // dispersion, lands elsewhere and is left out.
    let lit: Vec<usize> = (0..w as usize)
        .filter(|&x| model[x].abs().max_element() > 0.0)
        .collect();
    let span = lit[0]..=lit[lit.len() - 1];
    // Where along the row channel `c`'s light lies, in pixels, and how much there is.
    let centroid = |row: &[DVec3], c: usize| {
        let sum: f64 = span.clone().map(|x| row[x][c]).sum();
        let at: f64 = span.clone().map(|x| x as f64 * row[x][c]).sum();
        (at / sum, sum)
    };
    let (model_blue, model_blue_sum) = centroid(&model, 2);
    let (model_red, model_red_sum) = centroid(&model, 0);
    let (blue, blue_sum) = centroid(&rendered, 2);
    let (red, red_sum) = centroid(&rendered, 0);
    let (wanted, got) = (model_blue - model_red, blue - red);
    assert!(
        wanted.abs() > 10.0,
        "the model's blue and red lie {wanted} pixels apart"
    );
    assert!(
        (got - wanted).abs() <= 0.02 * wanted.abs(),
        "blue and red lie {got} pixels apart, in the model {wanted}"
    );
    for (what, a, b) in [
        ("red", red_sum, model_red_sum),
        ("blue", blue_sum, model_blue_sum),
    ] {
        assert!(
            (a - b).abs() <= 0.03 * b,
            "{what} light {a}, in the model {b}"
        );
    }
    assert_clean();
}

/// How far apart in half-float steps two builds of the path pipeline, with and without layer
/// code, may round a pixel's radiance: now and then a pixel lands a step apart.
const BUILD_STEPS: u16 = 1;

/// Without raster marks a reference traces all tiles with glass and none in the next
/// scene. A reused view must not blend the slab's guides into the opaque floor.
#[test]
fn an_unlayered_reference_clears_the_previous_views_traced_tiles() {
    let mut p = paths(reference(2));
    p.every_tile = true;
    let mut spare = SpareView::new();
    let mut glass = Bed::new(Analytic::DielectricSlab);
    glass.accumulate(1, 1, &mut |list, f| p.record_on(list, f, &mut spare));

    let mut floor = Bed::with(from_above(vec![at(FLOOR, Vec3::ZERO)], Vec::new(), 5.0));
    let (mut fresh, mut reused) = (Capture::new(), Capture::new());
    floor.accumulate(1, 1, &mut |list, f| {
        p.record(list, f);
        p.record_on(list, f, &mut spare);
        list.barrier(
            Stages::ALL,
            Stages::COMPUTE | Stages::TRANSFER,
            Hazards::empty(),
        );
        fresh.record(list, f.target);
        reused.record(list, &spare.view);
    });
    let (a, b) = (fresh.guides(), reused.guides());
    assert!(a.depth == b.depth, "stale layer depth");
    assert!(a.specular_albedo == b.specular_albedo, "stale layer albedo");
    assert_clean();
}

/// The layer tile marks one frame of `spec` rasters, the word marking every tile last.
fn layer_tile_marks(spec: Spec) -> Vec<u32> {
    const TILES: u64 = (EXTENT[0].div_ceil(8) * EXTENT[1].div_ceil(8)) as u64;
    let mut bed = Bed::with(spec);
    let marks = readback::<u32>(TILES + 1, "layer tiles");
    bed.accumulate(1, 1, &mut |list, f| {
        list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
        list.copy(
            marks.gpu().cast(),
            f.view.targets.layer_tiles.cast(),
            4 * (TILES + 1),
        );
    });
    marks.as_slice().unwrap().to_vec()
}

/// An eye inside the bounds of a model, beside its opaque section, turned away from its slab far
/// from the eye: no layer can lie before the near plane, so no tile is traced.
#[test]
fn a_model_reaching_the_eye_marks_no_tile_without_a_layer_cluster_there() {
    let eye = Vec3::new(0.95, -0.3, 0.95);
    let marks = layer_tile_marks(Spec {
        copies: vec![at(MIXED_SLAB, Vec3::ZERO)],
        lights: Vec::new(),
        environment: None,
        eye,
        target: eye + Vec3::new(1.0, 0.0, 1.0),
        fov_y: 0.3,
        focus: None,
    });
    assert!(marks.iter().all(|&m| m == 0));
    assert_clean();
}

/// An eye 2 m above a glass sheet 1.6 km wide and 3 mm thick, inside its cluster's bounding
/// sphere, looking up and away from it: the sheet lies nowhere near the near plane, so no tile is
/// traced.
#[test]
fn an_eye_inside_a_wide_layer_clusters_sphere_far_from_its_surface_marks_no_tile() {
    let eye = Vec3::new(3.0, 2.0, -5.0);
    let marks = layer_tile_marks(Spec {
        copies: vec![Item {
            model: TINTED_SLAB,
            linear: Mat3::from_diagonal(Vec3::new(1000.0, 0.01, 1000.0)),
            at: Vec3::ZERO,
        }],
        lights: Vec::new(),
        environment: None,
        eye,
        target: eye + Vec3::new(1.0, 1.0, 1.0),
        fov_y: 0.3,
        focus: None,
    });
    assert!(marks.iter().all(|&m| m == 0));
    assert_clean();
}

/// Tracing only the tiles the layers rastered into, and those beside them, leaves the guides bit
/// for bit as tracing every tile does, on scenes whose layers cover part of the image, through both
/// entries, into views of their own in the same frame. The radiance of a traced tile, which both
/// views take from one build, matches bit for bit too, and that of any other within
/// [`BUILD_STEPS`]; the frosted-glass term, which blurs that radiance, within 1%. Both views'
/// paths read the scene's world cache and caustic grid as the frame left them, so they repeat
/// exactly within a frame.
#[test]
fn layer_tiles_trace_what_every_tile_traces() {
    const TILES: u64 = (EXTENT[0].div_ceil(8) * EXTENT[1].div_ceil(8)) as u64;
    let scenes = [
        Analytic::DielectricSlab.spec(),
        from_above(
            vec![
                at(SMOOTH_FLOOR, Vec3::ZERO),
                at(LIGHT_FLOOR, Vec3::new(1.0, 0.01, 0.0)),
                at(ROUGH_SLAB, Vec3::new(0.0, 0.5, 0.0)),
            ],
            Vec::new(),
            5.0,
        ),
        from_above(
            vec![
                at(LIGHT_FLOOR, Vec3::ZERO),
                at(PRESENCE_VEIL, Vec3::new(0.0, 0.5, 0.0)),
            ],
            Vec::new(),
            16.0,
        ),
        from_above(
            vec![
                at(FLOOR, Vec3::ZERO),
                at(GLASS_SPHERE, Vec3::new(0.4, 0.5, -0.3)),
            ],
            vec![Light::Directional(SUN)],
            16.0,
        ),
    ];
    let paths = |every_tile| {
        // Real-time paths start on the layers the guides find. Reference views with layers
        // list every tile. No local light samplers, which follow each view's history.
        let lighting = ViewLighting {
            max_bounces: 2,
            local_light_share: 0.0,
            ..ViewLighting::default()
        };
        let mut p = Paths::new(&KernelSet::default(), lighting);
        p.frost_guide = Some(FrostGuide::new(0.25));
        p.every_tile = every_tile;
        // Pipelines that hold more than the scene round differently, and a view takes
        // them while its own compile: both views wait for the scene's.
        p.specialize = true;
        p
    };
    let (tiled, every) = (paths(false), paths(true));
    for (s, spec) in scenes.iter().enumerate() {
        let what = format!("scene {s}");
        let marks = readback::<u32>(TILES + 1, "layer tiles");
        let mut bed = Bed::with(spec.clone());
        let mut spare = SpareView::new();
        let (mut a, mut b) = (Capture::new(), Capture::new());
        let done = Stages::COMPUTE | Stages::RAY | Stages::TRANSFER;
        bed.accumulate(1, 1, &mut |list, f| {
            list.barrier(Stages::ALL, Stages::TRANSFER, Hazards::empty());
            list.copy(
                marks.gpu().cast(),
                f.view.targets.layer_tiles.cast(),
                4 * (TILES + 1),
            );
            tiled.record(list, f);
            every.record_on(list, f, &mut spare);
            list.barrier(done, Stages::COMPUTE | Stages::TRANSFER, Hazards::empty());
            a.record(list, f.target);
            b.record(list, &spare.view);
        });
        let tiles = &marks.as_slice().unwrap()[..TILES as usize];
        let marked = tiles.iter().filter(|&&m| m != 0).count();
        assert!(
            marked > 0 && marked < TILES as usize,
            "{what}: layers marked {marked} of {TILES} tiles"
        );
        let apart = |(x, y): (&[u16; 4], &[u16; 4])| -> u16 {
            x.iter().zip(y).map(|(p, q)| p.abs_diff(*q)).max().unwrap()
        };
        let [columns, rows] = EXTENT.map(|e| e.div_ceil(8) as i32);
        let beside = |x: i32, y: i32, dx: i32, dy: i32| {
            let (u, v) = (x + dx, y + dy);
            (0..columns).contains(&u)
                && (0..rows).contains(&v)
                && tiles[(v * columns + u) as usize] != 0
        };
        let allowed = |pixel: usize| {
            let x = (pixel as u32 % EXTENT[0] / 8) as i32;
            let y = (pixel as u32 / EXTENT[0] / 8) as i32;
            let traced = (-1..=1).any(|dy| (-1..=1).any(|dx| beside(x, y, dx, dy)));
            if traced { 0 } else { BUILD_STEPS }
        };
        let (ra, rb) = (a.radiance(), b.radiance());
        let steps = || ra.iter().zip(&rb).map(apart);
        let differ = steps()
            .enumerate()
            .filter(|&(pixel, s)| s > allowed(pixel))
            .count();
        let largest = steps().max().unwrap();
        assert_eq!(
            differ, 0,
            "{what}: radiance differs on {differ} pixels, by up to {largest} half-float steps"
        );
        let frost = |p: &Paths| p.frost_guide.as_ref().unwrap().read();
        let (x, y) = (frost(&tiled), frost(&every));
        let frost_apart = x
            .iter()
            .zip(&y)
            .map(|(p, q)| (p - q).abs() / (1.0 + p.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            frost_apart <= 1e-2,
            "{what}: frosted-glass term differs by {frost_apart}"
        );
        a.guides().assert_same(&b.guides(), &what);
    }

    assert_clean();
}

/// Two views that take one memory in turn show what two that each have their own do, bit for bit,
/// in the same frames. The second takes more of the memory than the first, which so moves into
/// larger blocks after its first frame, and back into smaller ones once the second is gone.
#[test]
fn views_over_one_scratch_show_what_views_with_their_own_do() {
    let spec = from_above(
        vec![
            at(LIGHT_FLOOR, Vec3::ZERO),
            at(ROUGH_SLAB, Vec3::new(0.0, 0.5, 0.0)),
            at(GLASS_SPHERE, Vec3::new(0.4, 1.0, -0.3)),
        ],
        vec![Light::Directional(SUN)],
        16.0,
    );
    // No local light samplers, which follow the history of each view's own light feedback.
    let lighting = ViewLighting {
        max_bounces: 2,
        local_light_share: 0.0,
        ..ViewLighting::default()
    };
    let frosted = |lighting| {
        let mut p = paths(lighting);
        p.frost_guide = Some(FrostGuide::new(0.25));
        p
    };
    let small = frosted(lighting);
    let large = frosted(ViewLighting {
        sparse_paths: true,
        ..lighting
    });
    let mut bed = Bed::with(spec);
    let shared = LightingScratch::new(true);
    let mut views = [
        SpareView::over(&shared),
        SpareView::over(&shared),
        SpareView::new(),
        SpareView::new(),
    ];
    let mut compare = |views: &mut [SpareView], paths: &[&Paths]| {
        let mut captures: Vec<_> = views.iter().map(|_| Capture::new()).collect();
        bed.accumulate(2, 1, &mut |list, f| {
            for ((view, paths), capture) in views.iter_mut().zip(paths).zip(&mut captures) {
                list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
                paths.record_on(list, f, view);
                list.barrier(Stages::ALL, Stages::ALL, Hazards::empty());
                capture.record(list, &view.view);
            }
        });
        let (shared, own) = captures.split_at(views.len() / 2);
        for (k, (a, b)) in shared.iter().zip(own).enumerate() {
            assert!(a.radiance() == b.radiance(), "view {k}: radiance differs");
            a.guides().assert_same(&b.guides(), &format!("view {k}"));
        }
    };
    compare(&mut views, &[&small, &large, &small, &large]);
    let [first, second, own, _] = views;
    drop(second);
    compare(&mut [first, own], &[&small, &small]);
    assert_clean();
}

/// An emissive particle under the tinted slab, seen from above through it and beside it: the
/// slab passes the particle's light by its Fresnel and Beer share, as the dielectric path
/// meets the particle by its emission, and the transparency hook draws none of it over the
/// slab.
#[test]
fn particles_behind_glass_show_through_it() {
    let look = ParticleLook {
        albedo: [0.0; 3],
        emission: [1000.0; 3],
        opacity: 0.5,
        anisotropy: 0.0,
    };
    let particle = [Particle {
        center: Vec3::new(0.0, 0.1, 0.0),
        size: 2.0,
    }];
    let paths = paths(reference(2));
    let seen = |slab: bool| {
        let mut copies = vec![at(FLOOR, Vec3::new(0.0, -50.0, 0.0))];
        if slab {
            copies.push(at(TINTED_SLAB, Vec3::new(0.0, 0.5, 0.0)));
        }
        let mut bed = Bed::with(from_above(copies, Vec::new(), 3.0));
        bed.set_particles(&particle, look, Opacity::Particle);
        center(&render_paths(&mut bed, &paths, 16), 8)
    };
    let open = seen(false);
    let through = seen(true);
    assert_close("beside the slab", open, [500.0; 3], 0.01);
    let (f, t) = (fresnel(1.5, 1.0), 0.5);
    let share = (1.0 - f) * (1.0 - f) * t / (1.0 - f * f * t * t);
    assert_close("through the slab", through, open.map(|v| v * share), 0.03);
    assert_clean();
}

/// The DielectricLayer view shows, on the pixels whose first vertex is a layer, the share of its
/// albedo the layer reflects in red and transmits in green, and the layers the path met over the
/// dielectric depth in blue: the tinted slab seen from above fills the view, whose center pixels
/// see its top face head on, reflecting the share Fresnel's law gives at normal incidence, and
/// whose paths meet its top face and its bottom one on their way to the floor.
#[test]
fn the_dielectric_layer_view_shows_a_slab_s_shares_and_layers() {
    let mut bed = Bed::with(from_above(
        vec![
            at(SMOOTH_FLOOR, Vec3::ZERO),
            at(TINTED_SLAB, Vec3::new(0.0, 0.5, 0.0)),
        ],
        vec![Light::Directional(SUN)],
        4.0,
    ));
    let settings = ViewLighting {
        debug_view: LightingDebugView::DielectricLayer,
        ..ViewLighting::default()
    };
    let image = render_paths(&mut bed, &paths(settings), 4);
    let depth = f64::from(settings.dielectric_depth);
    // Pixels on a layer: their shares sum to 1.
    let layered = image
        .mean
        .iter()
        .filter(|p| (p[0] + p[1] - 1.0).abs() < 1e-3)
        .count();
    assert!(
        layered >= image.mean.len() * 9 / 10,
        "{layered} of {} pixels on the slab",
        image.mean.len()
    );
    let [red, _, blue] = center(&image, 4);
    let reflected = fresnel(1.5, 1.0);
    assert!(
        (red - reflected).abs() < 0.01,
        "the slab's center reflects {red} of its albedo, not {reflected}"
    );
    assert!(
        blue >= 2.0 / depth,
        "the center's paths meet {} layers",
        blue * depth
    );
    assert_clean();
}
