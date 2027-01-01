//! The code of the path tracer that not every scene runs: the pipelines made for exactly
//! what a scene and its settings may meet hold it behind each of its `specialize.slang` bits.

use std::any::Any;

use orr_gpu::KernelSet;
use orr_lighting::path_may::{
    MAY_ANISOTROPY, MAY_BACKGROUND, MAY_CACHE, MAY_CAUSTICS, MAY_COVERAGE, MAY_DEBUG,
    MAY_DIRECTIONAL, MAY_DISPERSION, MAY_EMISSIVE, MAY_FIRST_LIGHTS, MAY_FROST, MAY_INTERIORS,
    MAY_LAYERS, MAY_LOCAL_LIGHTS, MAY_PARTICLES, MAY_PHOTON, MAY_PROXIES, MAY_REFERENCE,
    MAY_SCATTERING, MAY_SUBSURFACE, MAY_UPDATE, MAY_VIEW, MAY_WALK,
};
use orr_lighting::{
    DofBackgroundPass, LightReuse, LightingDebugView, ReferenceSettings, ThinLens, ViewLighting,
};
use orr_math::{Mat3, Vec3};
use orr_pack::material::Hair;
use orr_scene::Light;
use orr_scene::SceneFeatures;
use tests::lighting::bed::{
    Analytic, BRUSHED_FLOOR, Bed, EXTENT, FLOOR, FrostGuide, GLOSSY_FLOOR, Gate, Item, MIRROR,
    NEAR, OBJECT_NORMAL_FLOOR, Paths, SECOND_UV_FLOOR, SKY, SUN, Spec, StrandRow, WATER_BOX,
    WEIGHTED_FLOOR, WIDE_GLASS, YIELDING_WATER, assert_gate, cubes_spec, glass_scene, item_at,
    light_bed, particle_bed, plume_bed, point_bed, producer_slab_bed, reference, shaped_bed,
    slab_spec, splat_bed, unshadowed_bed,
};
use tests::lighting::{assert_clean, texture, upload};

/// A gate of [`gates`]: [`Gate`] with a scene and a setup that capture nothing.
struct Row {
    what: &'static str,
    held: Vec<u128>,
    bed: fn() -> Bed,
    setup: fn(&mut Bed, &mut Paths) -> Box<dyn Any>,
    settings: ViewLighting,
}

/// The bit of `path_may2` or `path_may3`, the second and third words, that `feature` decides.
fn scene_bit(feature: SceneFeatures) -> u128 {
    u128::from(!SceneFeatures(!feature.0).surface_may()) << 32
}

/// A scene's frames at a pre-exposure that keeps sunlit ground under the HDR ceiling.
fn dim(bed: &mut Bed, _: &mut Paths) -> Box<dyn Any> {
    bed.set_pre_exposure(1.0 / 64.0);
    Box::new(())
}

/// The feature pack's floor `model`, turned by `linear`, under the sun and `environment`.
fn floor_bed(model: &'static str, linear: Mat3, environment: Option<[f32; 3]>) -> Bed {
    let spec = Spec {
        copies: vec![Item {
            model,
            linear,
            at: Vec3::ZERO,
        }],
        lights: vec![Light::Directional(SUN)],
        environment,
        eye: Vec3::new(0.0, 3.0, 3.0),
        target: Vec3::ZERO,
        fov_y: 0.8,
        focus: None,
    };
    Bed::with_features(spec, &[])
}

/// The code of the path tracer that not every scene runs, by the `path_may`, `path_may2` and
/// `path_may3` bits it sits behind, each with a scene whose paths run it.
fn gates() -> Vec<Row> {
    let view = u128::from(MAY_VIEW);
    let manifolds = scene_bit(SceneFeatures::INTERIORS | SceneFeatures::DIRECTIONAL_LIGHTS);
    let sparse = u128::from(orr_scene::path_may2::MAY2_SPARSE_PATHS) << 32;
    let real_time = ViewLighting::default();
    let row = |what, held: &[u128], bed, setup, settings| Row {
        what,
        held: held.to_vec(),
        bed,
        setup,
        settings,
    };
    let plain: fn(&mut Bed, &mut Paths) -> Box<dyn Any> = |_, _| Box::new(());
    let in_water: fn(&mut Bed, &mut Paths) -> Box<dyn Any> = |bed, paths| {
        paths.settings.camera_medium = Some(bed.material(WATER_BOX));
        dim(bed, paths)
    };
    let thin_lens = ViewLighting {
        reference: Some(ReferenceSettings {
            lens: Some(ThinLens {
                aperture_radius: 0.02,
                focus_distance: 2.0,
            }),
            ..ReferenceSettings::default()
        }),
        ..reference(4)
    };
    vec![
        row(
            "the sun's disc in a glossy floor",
            &[
                view | u128::from(MAY_DIRECTIONAL | MAY_CACHE),
                u128::from(MAY_UPDATE),
            ],
            || {
                // The eye looks down the sun's reflection, so the floor's BSDF rays meet its disc.
                let to_sun = SUN.direction_to_light;
                Bed::with(Spec {
                    copies: vec![Item {
                        model: GLOSSY_FLOOR,
                        linear: Mat3::IDENTITY,
                        at: Vec3::ZERO,
                    }],
                    lights: vec![Light::Directional(SUN)],
                    environment: None,
                    eye: 4.0 * Vec3::new(-to_sun.x, to_sun.y, -to_sun.z),
                    target: Vec3::ZERO,
                    fov_y: 0.8,
                    focus: None,
                })
            },
            dim,
            real_time,
        ),
        row(
            "emissive quad",
            &[view | u128::from(MAY_EMISSIVE)],
            || Bed::new(Analytic::CornellBox),
            plain,
            real_time,
        ),
        row(
            "alpha-tested quad",
            &[view | u128::from(MAY_COVERAGE)],
            || Bed::new(Analytic::AlphaQuad),
            dim,
            real_time,
        ),
        row(
            "subsurface walks",
            &[view | u128::from(MAY_WALK | MAY_SUBSURFACE)],
            || Bed::new(Analytic::SubsurfaceSlab),
            dim,
            real_time,
        ),
        row(
            "rays of subsurface walks",
            &[view | u128::from(MAY_DEBUG | MAY_WALK)],
            || Bed::new(Analytic::SubsurfaceSlab),
            dim,
            ViewLighting {
                debug_view: LightingDebugView::RaysPerPixel,
                ..real_time
            },
        ),
        row(
            "the world cache at the first vertex",
            &[view | u128::from(MAY_DEBUG)],
            || Bed::new(Analytic::SunAndGround),
            dim,
            ViewLighting {
                debug_view: LightingDebugView::WorldCache,
                ..real_time
            },
        ),
        row(
            "manifold walk through solid glass",
            &[view | u128::from(MAY_LAYERS) | manifolds],
            || Bed::with(slab_spec(false)),
            dim,
            real_time,
        ),
        row(
            "coated emitter",
            &[view
                | u128::from(MAY_EMISSIVE)
                | scene_bit(SceneFeatures::COATED_EMITTERS | SceneFeatures::EXTENDED)],
            || Bed::with(slab_spec(true)),
            dim,
            real_time,
        ),
        row(
            "scattering interiors",
            &[view | u128::from(MAY_INTERIORS | MAY_LAYERS | MAY_SCATTERING)],
            || Bed::with(glass_scene("milk")),
            dim,
            real_time,
        ),
        row(
            "elements a copy traces on a run",
            &[view | scene_bit(SceneFeatures::ELEMENTS) | scene_bit(SceneFeatures::ZONES)],
            || Bed::with(cubes_spec()),
            dim,
            real_time,
        ),
        row(
            "thin panes",
            &[view | u128::from(MAY_LAYERS) | scene_bit(SceneFeatures::THIN_DIELECTRICS)],
            || Bed::with(glass_scene("pane")),
            dim,
            real_time,
        ),
        row(
            "dispersive sphere",
            &[view | u128::from(MAY_DISPERSION)],
            || Bed::with(glass_scene("prism")),
            dim,
            real_time,
        ),
        row(
            "frosted slab's edge",
            &[view | u128::from(MAY_FROST)],
            || Bed::with(glass_scene("frosted edge")),
            |bed, paths| {
                paths.frost_guide = Some(FrostGuide::new(0.25));
                dim(bed, paths)
            },
            real_time,
        ),
        row(
            "caustic of a sphere",
            &[view | u128::from(MAY_CAUSTICS), u128::from(MAY_PHOTON)],
            || Bed::with(glass_scene("lens")),
            dim,
            real_time,
        ),
        row(
            "the reference's photon map",
            &[
                view | u128::from(MAY_REFERENCE | MAY_CAUSTICS),
                u128::from(MAY_PHOTON),
            ],
            || Bed::with(glass_scene("lens")),
            dim,
            reference(4),
        ),
        row(
            "eye in water",
            &[
                view | u128::from(MAY_INTERIORS),
                u128::from(MAY_UPDATE | MAY_INTERIORS),
            ],
            || Bed::with(glass_scene("water")),
            in_water,
            real_time,
        ),
        row(
            "lens in water",
            &[view | u128::from(MAY_REFERENCE | MAY_INTERIORS)],
            || Bed::with(glass_scene("water")),
            in_water,
            thin_lens,
        ),
        row(
            "particles",
            &[view | u128::from(MAY_PARTICLES)],
            particle_bed,
            plain,
            real_time,
        ),
        row(
            "sphere and rect lights",
            &[view | u128::from(MAY_LOCAL_LIGHTS)],
            light_bed,
            plain,
            real_time,
        ),
        row(
            "smoke plume",
            &[view | u128::from(MAY_PROXIES)],
            plume_bed,
            dim,
            real_time,
        ),
        row(
            "the background layer",
            &[u128::from(MAY_BACKGROUND)],
            || Bed::new(Analytic::SunAndGround),
            |bed, paths| {
                // The layer is read from frames whose paths record it, past the exposure's own.
                dim(bed, paths);
                bed.accumulate_background_layer(true);
                // The left half's background rays start past the near plane.
                let mask: Vec<[f32; 4]> = (0..EXTENT[0] * EXTENT[1])
                    .map(|i| {
                        let start = if i % EXTENT[0] < EXTENT[0] / 2 {
                            NEAR / 2.0
                        } else {
                            0.0
                        };
                        [start, 0.0, 0.0, 0.0]
                    })
                    .collect();
                let mask = texture(EXTENT[0], EXTENT[1], &mask, "dof mask");
                let focus = upload(&[5.0f32], "focus distance");
                paths.dof_background = Some(DofBackgroundPass {
                    mask: mask.slot.index(),
                    aperture_radius: 0.05,
                    focus_distance: focus.gpu(),
                });
                Box::new((mask, focus))
            },
            reference(2),
        ),
        row(
            "a light a cone shapes",
            &[view | u128::from(MAY_LOCAL_LIGHTS) | scene_bit(SceneFeatures::SHAPED_LIGHTS)],
            shaped_bed,
            plain,
            real_time,
        ),
        row(
            "a light surfaces cast no shadow from",
            &[view | u128::from(MAY_LOCAL_LIGHTS) | scene_bit(SceneFeatures::UNSHADOWED_LIGHTS)],
            unshadowed_bed,
            plain,
            real_time,
        ),
        row(
            "manifold walk through solid glass on a producer entry",
            &[view | u128::from(MAY_LAYERS) | manifolds | scene_bit(SceneFeatures::PRODUCERS)],
            producer_slab_bed,
            dim,
            real_time,
        ),
        row(
            "points",
            &[view | u128::from(MAY_PARTICLES) | scene_bit(SceneFeatures::POINTS)],
            point_bed,
            plain,
            real_time,
        ),
        row(
            "splats",
            &[view | scene_bit(SceneFeatures::SPLATS)],
            splat_bed,
            plain,
            real_time,
        ),
        row(
            "a floor whose base weight a texture past the transmission slot sets",
            &[view | scene_bit(SceneFeatures::MORE_TEXTURES)],
            || floor_bed(WEIGHTED_FLOOR, Mat3::IDENTITY, None),
            dim,
            real_time,
        ),
        row(
            "first lights from light reuse",
            &[view | u128::from(MAY_FIRST_LIGHTS)],
            light_bed,
            plain,
            ViewLighting {
                light_reuse: Some(LightReuse::default()),
                ..real_time
            },
        ),
        row(
            "sparse paths in a box lit by an emissive quad",
            &[view | sparse, u128::from(MAY_UPDATE) | sparse],
            || Bed::new(Analytic::CornellBox),
            plain,
            ViewLighting {
                sparse_paths: true,
                ..real_time
            },
        ),
        row(
            "learned light in a box lit by an emissive quad",
            &[view | u128::from(orr_scene::path_may3::MAY3_LEARNED_LIGHT) << 64],
            || Bed::new(Analytic::CornellBox),
            plain,
            ViewLighting {
                learned_light: true,
                ..real_time
            },
        ),
        row(
            "strands of hair over a floor and in a mirror",
            &[view | scene_bit(SceneFeatures::HAIR)],
            || {
                let item = |model, at| Item {
                    model,
                    linear: Mat3::IDENTITY,
                    at,
                };
                let mut bed = Bed::with(Spec {
                    copies: vec![
                        item(FLOOR, Vec3::ZERO),
                        item(MIRROR, Vec3::new(0.0, 1.0, -1.0)),
                    ],
                    lights: vec![Light::Directional(SUN)],
                    environment: Some(SKY),
                    eye: Vec3::new(1.2, 1.0, 3.0),
                    target: Vec3::new(0.0, 0.6, 0.0),
                    fov_y: 0.8,
                    focus: None,
                });
                bed.set_hair(
                    StrandRow {
                        count: 6,
                        first: Vec3::new(-0.8, 0.1, 0.0),
                        step: Vec3::new(0.3, 0.0, 0.0),
                        along: Vec3::new(0.1, 1.0, 0.0),
                        radius: 0.08,
                        albedo: [0.7, 0.5, 0.3],
                    },
                    Hair {
                        absorption: 0.3,
                        ..Hair::default()
                    },
                );
                bed
            },
            dim,
            real_time,
        ),
        row(
            "brushed metal",
            &[view | u128::from(MAY_ANISOTROPY)],
            || {
                Bed::with(Spec {
                    copies: vec![Item {
                        model: BRUSHED_FLOOR,
                        linear: Mat3::IDENTITY,
                        at: Vec3::ZERO,
                    }],
                    ..Analytic::SunAndGround.spec()
                })
            },
            dim,
            real_time,
        ),
        row(
            "the caustics of the reference's photon map alone",
            &[
                view | u128::from(MAY_REFERENCE | MAY_DEBUG | MAY_CAUSTICS),
                u128::from(MAY_PHOTON | MAY_REFERENCE),
            ],
            || Bed::with(glass_scene("lens")),
            dim,
            ViewLighting {
                debug_view: LightingDebugView::Caustics,
                ..reference(4)
            },
        ),
        row(
            "a turned floor with a normal map of mesh space directions",
            &[view | scene_bit(SceneFeatures::OBJECT_NORMALS)],
            || floor_bed(OBJECT_NORMAL_FLOOR, Mat3::from_rotation_y(0.6), Some(SKY)),
            dim,
            real_time,
        ),
        row(
            "a floor with a texture on uv set 1 in a mirror",
            &[view | scene_bit(SceneFeatures::SECOND_UVS)],
            || {
                let spec = Spec {
                    copies: vec![
                        item_at(SECOND_UV_FLOOR, Mat3::IDENTITY, Vec3::ZERO),
                        item_at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, -1.0)),
                    ],
                    lights: vec![Light::Directional(SUN)],
                    environment: None,
                    eye: Vec3::new(0.0, 1.0, 1.5),
                    target: Vec3::new(0.0, 0.8, -1.0),
                    fov_y: 0.8,
                    focus: None,
                };
                Bed::with_features(spec, &[])
            },
            dim,
            real_time,
        ),
        row(
            "water that overlaps the glass it lies on",
            &[view | scene_bit(SceneFeatures::PRIORITIES)],
            || {
                let spec = Spec {
                    copies: vec![
                        item_at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
                        item_at(YIELDING_WATER, Mat3::IDENTITY, Vec3::new(0.0, 0.7, 0.0)),
                        item_at(WIDE_GLASS, Mat3::IDENTITY, Vec3::new(0.0, 0.5, 0.0)),
                    ],
                    lights: vec![Light::Directional(SUN)],
                    environment: Some(SKY),
                    eye: Vec3::new(0.0, 2.0, 2.0),
                    target: Vec3::ZERO,
                    fov_y: 0.8,
                    focus: None,
                };
                Bed::with_features(spec, &[])
            },
            dim,
            real_time,
        ),
    ]
}

/// The gates of [`gates`] in `run`, each by [`assert_gate`].
fn gate_rows(run: std::ops::Range<usize>) {
    for row in gates().into_iter().skip(run.start).take(run.len()) {
        assert_gate(
            &KernelSet::default(),
            &Gate {
                what: row.what,
                held: &row.held,
                ruled_out: 0,
                bed: &row.bed,
                setup: &row.setup,
                settings: row.settings,
            },
        );
    }
    assert_clean();
}

/// The pipelines made for exactly what a scene and its settings may meet hold the code its
/// paths run behind each gate of [`gates`]: on opaque scenes.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does() {
    gate_rows(0..8);
}

/// As above, through glass.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_through_glass() {
    gate_rows(8..16);
}

/// As above, on what lies along a ray, and from the background layer.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_through_layers() {
    gate_rows(16..20);
}

/// As above, through a producer entry's glass, from a shaped light and a light surfaces cast no
/// shadow from, on a particle entry's points, on splats, and on a texture past the transmission slot.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_through_producer_glass() {
    gate_rows(20..27);
}

/// As above, from light reuse's first lights, under sparse paths and learned light, on strands of
/// hair, on brushed metal, in a debug view of the caustics, and in any row past them.
#[test]
fn specialized_pipelines_launch_the_paths_the_general_one_does_under_sparse_paths() {
    gate_rows(27..gates().len());
}

/// Metal links a launch with the stages its raygen's reach names alone, where a call of any other
/// goes through a null function.
#[test]
fn launches_of_first_vertices_reach_every_callable_they_call() {
    let variant = orr_shaders::Variant::requested().unwrap();
    // The scenes whose paths' first vertices have launches of their own.
    let split = !u128::from(MAY_WALK | MAY_DEBUG | MAY_REFERENCE);
    let calls = orr_lighting::first_launch_calls(&KernelSet::default(), split, variant).unwrap();
    let missed: Vec<_> = calls.iter().filter(|(_, reached)| !reached).collect();
    assert!(!calls.is_empty() && missed.is_empty(), "{missed:?}");
}
