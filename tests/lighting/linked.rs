//! Linked kernels through the path kernel: linked coverage against the equivalent alpha texture, and a
//! linked surface in a mirror, through smooth and blurry interfaces, behind glass and at each
//! bounce. A scene's data against its linked types. Linked surfaces and coverage, geometry kinds
//! and rich materials in real time against the reference.

use std::assert_matches;

use orr_gpu::{GpuPtr, KernelSet};
use orr_lighting::{LightingDebugView, ReferenceSettings, ViewLighting};
use orr_math::{Affine3, Mat3, Vec3};
use orr_pack::material::{Material, slot};
use orr_scene::testing::renderer_desc;
use orr_scene::{
    BoundTexture, Light, MaterialGpu, MaterialId, MaterialWriter, Opacity, material_flags,
};
use orr_scene::{DirectionalLight, DomeGpu, EnvironmentData, RendererDesc, SceneDesc, SceneWriter};
use tests::lighting::bed::{
    Accumulated, BARE_LEAF, BLURRY_MIRROR, Bed, CONVERGES, EXTENT, Emit, FLOOR, FURNACE_RADIANCE,
    FloorDecal, GLASS_SLAB, Item, LAYERED_SPHERE, LINKED_POOL, MIRROR, PANEL, Particle,
    ParticleLook, Paths, RINGS_LEAF, RIPPLED_DEPTH, SKINNED_EMITTER, SKY, SMOOTH_MIRROR,
    SMOOTH_WINDOW, SUN, Spec, StrandRow, WHITE_FLOOR, WHITE_SPHERE, assert_close, assert_converges,
    assert_within_noise, floor_mean, image_mean, line_up, luminance, mean_where, pixel_of,
    quad_scene, reference, render_paths, surface_mean,
};
use tests::lighting::{TestScene, assert_clean, linked};

fn at(model: &'static str, linear: Mat3, at: Vec3) -> Item {
    Item { model, linear, at }
}

fn debug(view: LightingDebugView, max_bounces: u32) -> ViewLighting {
    ViewLighting {
        debug_view: view,
        ..reference(max_bounces)
    }
}

/// A renderer whose beds' panels have `surfaces/context.slang` as their surface.
fn linked_renderer() -> RendererDesc {
    RendererDesc {
        kernels: &linked::KERNELS,
        ..renderer_desc()
    }
}

fn linked_bed(spec: Spec) -> Bed {
    Bed::with_renderer(spec, &linked_renderer())
}

fn linked_paths(settings: ViewLighting) -> Paths {
    Paths::new(&linked::KERNELS, settings)
}

/// Under ripples a linked surface shows across a triangle many times their width, estimates find
/// the ways the sun refracts to a floor by the change of the normal over the step the surface
/// names (`ISurface.normal_step`), and own them all: they bring what rays alone do.
#[test]
fn light_through_a_linked_surface_is_found_by_the_detail_it_names() {
    let mean = |debug_view, frames| {
        let spec = Spec {
            copies: vec![
                at(LINKED_POOL, Mat3::IDENTITY, Vec3::Y * -0.5 * RIPPLED_DEPTH),
                at(WHITE_FLOOR, Mat3::IDENTITY, Vec3::Y * -2.0),
            ],
            lights: vec![Light::Directional(DirectionalLight {
                angular_radius: 0.15,
                ..SUN
            })],
            environment: None,
            eye: Vec3::new(0.0, 6.0, 0.01),
            target: Vec3::Y * -2.0,
            fov_y: 0.3,
            focus: None,
        };
        let paths = linked_paths(ViewLighting {
            reference: Some(ReferenceSettings {
                photons: 0,
                ..ReferenceSettings::default()
            }),
            ..debug(debug_view, 3)
        });
        let mut bed = linked_bed(spec);
        bed.set_pre_exposure(1.0 / 64.0);
        let image = render_paths(&mut bed, &paths, frames, 5);
        image_mean(&image)
    };
    let rays = mean(LightingDebugView::BsdfOnly, 256);
    let both = mean(LightingDebugView::None, 128);
    assert_close("light under the ripples", both, rays, 0.03);
    assert_clean();
}

/// `Dome`, a linked environment that reads no record.
struct DomeData;

impl EnvironmentData for DomeData {
    const TYPE: &'static str = "Dome";
    const NULL_SAFE: bool = true;
}

/// A record `Dome` would read, if it read one.
struct DomeRecord;

impl EnvironmentData for DomeRecord {
    const TYPE: &'static str = "Dome";
}

static DOME: KernelSet = KernelSet {
    environment: DomeData::TYPE,
    ..KernelSet::NONE
};

/// One frame of a scene on [`DOME`], with `data` setting its linked data.
fn dome_frame(data: impl FnOnce(&mut SceneWriter<'_>) + 'static) {
    TestScene::linked(SceneDesc::default(), &DOME, data).write(|_, _| {});
}

#[test]
fn null_data_serves_a_linked_type_that_reads_none() {
    dome_frame(|w| w.set_environment(GpuPtr::<DomeData>::NULL));
    assert_clean();
}

#[test]
#[should_panic(
    expected = "the kernels link Dome as the environment; this data is for EnvironmentMap"
)]
fn data_for_another_type_panics() {
    dome_frame(|w| w.set_environment(GpuPtr::<DomeGpu>::NULL));
}

#[test]
#[should_panic(expected = "Dome reads its data, and this data is null")]
fn null_data_for_a_type_that_reads_it_panics() {
    dome_frame(|w| w.set_environment(GpuPtr::<DomeRecord>::NULL));
}

#[test]
#[should_panic(expected = "has no data for the environment its kernels link: call set_environment")]
fn a_linked_environment_never_set_panics() {
    dome_frame(|_| {});
}

/// A metal decal over an unlit linked surface is lit as on a plain floor.
#[test]
fn a_decal_over_an_unlit_surface_is_lit() {
    let decal = FloorDecal {
        material: BLURRY_MIRROR,
        channels: orr_scene::DecalChannels::ALL,
        center: Vec3::ZERO,
        half_extent: Vec3::new(0.4, 0.4, 0.2),
    };
    let patch = |model, linear| {
        let spec = Spec {
            copies: vec![at(model, linear, Vec3::ZERO)],
            lights: Vec::new(),
            environment: Some(FURNACE_RADIANCE),
            eye: Vec3::new(0.0, 2.0, 2.0),
            target: Vec3::ZERO,
            fov_y: 0.6,
            focus: None,
        };
        let middle = pixel_of(&spec, Vec3::ZERO);
        let mut bed = Bed::with_linked_features(spec, &linked_renderer(), &[decal]);
        render_paths(&mut bed, &linked_paths(reference(2)), 64, 1).around(middle, 8)
    };
    let floor = patch(FLOOR, Mat3::IDENTITY);
    let up = Mat3::from_rotation_x(-std::f32::consts::FRAC_PI_2);
    assert_close("the decal", patch(PANEL, up), floor, 0.02);
    assert_clean();
}

#[test]
fn a_linked_surface_looks_the_same_in_a_mirror() {
    let panel_facing_back = Mat3::from_rotation_y(std::f32::consts::PI);
    let direct = Spec {
        copies: vec![at(PANEL, Mat3::IDENTITY, Vec3::new(0.0, 1.0, 0.0))],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: Vec3::new(0.0, 1.0, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let mirrored = Spec {
        copies: vec![
            at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, 0.0)),
            at(PANEL, panel_facing_back, Vec3::new(0.0, 1.0, 6.0)),
        ],
        ..direct.clone()
    };
    let color = |spec| {
        let mut bed = linked_bed(spec);
        let p = linked_paths(reference(2));
        let image = render_paths(&mut bed, &p, 4, 1);
        let m = mean_where(&image, |p| luminance(p) > 1.0);
        let total = m[0] + m[1] + m[2];
        m.map(|c| c / total)
    };
    let seen = color(direct);
    let reflected = color(mirrored);
    assert!(
        seen[0] > 0.4 && seen[2] > 0.4,
        "the panel seen directly is not in its near, seen form: {seen:?}"
    );
    assert_close("panel in the mirror", reflected, seen, 0.02);
    assert_clean();
}

/// The camera sees the panel through interfaces as smooth as calm water, which blur it well
/// inside the bound of what it sees through, and not in a mirror that blurs it past the bound: in
/// a smooth mirror, and in it through a smooth window crossed both ways, the panel shows the form
/// of a hit the camera sees; in a blurry mirror, the form of one it does not.
#[test]
fn a_linked_surface_is_seen_through_smooth_interfaces_and_not_in_a_blurry_mirror() {
    let panel = at(
        PANEL,
        Mat3::from_rotation_y(std::f32::consts::PI),
        Vec3::new(0.0, 1.0, 6.0),
    );
    let mirror = |model| at(model, Mat3::IDENTITY, Vec3::new(0.0, 1.0, 0.0));
    let seen_share = |copies| {
        let spec = Spec {
            copies,
            lights: Vec::new(),
            environment: None,
            eye: Vec3::new(0.0, 1.0, 3.0),
            target: Vec3::new(0.0, 1.0, 0.0),
            fov_y: 0.8,
            focus: None,
        };
        let mut bed = linked_bed(spec);
        let image = render_paths(&mut bed, &linked_paths(reference(2)), 4, 1);
        let m = mean_where(&image, |p| luminance(p) > 1.0);
        m[2] / (m[0] + m[1] + m[2])
    };
    let smooth = seen_share(vec![mirror(SMOOTH_MIRROR), panel]);
    let windowed = seen_share(vec![
        mirror(SMOOTH_MIRROR),
        at(SMOOTH_WINDOW, Mat3::IDENTITY, Vec3::new(0.0, 1.0, 2.0)),
        panel,
    ]);
    let blurry = seen_share(vec![mirror(BLURRY_MIRROR), panel]);
    assert!(
        smooth > 0.4,
        "the panel in a smooth mirror is not seen: {smooth}"
    );
    assert!(
        windowed > 0.4,
        "the panel in a smooth mirror through a smooth window is not seen: {windowed}"
    );
    assert!(
        blurry < 0.15,
        "the panel in a blurry mirror is seen: {blurry}"
    );
    assert_clean();
}

/// The panel behind glass is reached only by the layer kernels' rays, whose first-layer ray and
/// guides resolve through the linked surface. The slab's two faces put it at depth 2, and the
/// camera sees it through their refractions.
#[test]
fn a_linked_surface_shows_through_glass() {
    let spec = Spec {
        copies: vec![
            at(PANEL, Mat3::IDENTITY, Vec3::new(0.0, 1.0, 0.0)),
            at(
                GLASS_SLAB,
                Mat3::from_rotation_x(std::f32::consts::FRAC_PI_2),
                Vec3::new(0.0, 1.0, 1.5),
            ),
        ],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 1.0, 3.0),
        target: Vec3::new(0.0, 1.0, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let mut bed = linked_bed(spec);
    let image = render_paths(&mut bed, &linked_paths(reference(4)), 4, 1);
    let m = mean_where(&image, |p| luminance(p) > 1.0);
    let total = m[0] + m[1] + m[2];
    assert!(
        m[1] > 0.4 * total && m[2] > 0.4 * total,
        "the panel behind glass is not in its far, seen form: {m:?}"
    );
    assert_clean();
}

#[test]
fn a_linked_surface_switches_form_only_from_the_second_bounce() {
    let spec = Spec {
        copies: vec![
            at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            at(PANEL, Mat3::IDENTITY, Vec3::new(0.0, 0.8, -1.0)),
            at(WHITE_SPHERE, Mat3::IDENTITY, Vec3::new(1.6, 1.0, 0.0)),
        ],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.0, 2.0, 4.0),
        target: Vec3::new(0.0, 0.5, 0.0),
        fov_y: 0.8,
        focus: None,
    };
    let mut bed = linked_bed(spec);
    let mut light = |view, specialize| {
        let mut p = linked_paths(debug(view, 3));
        p.specialize = specialize;
        render_paths(&mut bed, &p, 32, 1)
    };
    let direct = light(LightingDebugView::DirectOnly, false);
    let indirect = light(LightingDebugView::IndirectOnly, false);
    // The scene's own pipelines shade a linked surface's vertex in the stage that holds the
    // linked surfaces, not in the plain opaque stage, and render the same image.
    let bits =
        |a: &Accumulated| -> Vec<[u32; 4]> { a.mean.iter().map(|p| p.map(f32::to_bits)).collect() };
    assert!(
        bits(&light(LightingDebugView::IndirectOnly, true)) == bits(&indirect),
        "the scene's own pipelines changed the image"
    );
    let (direct, indirect) = (surface_mean(&direct), surface_mean(&indirect));
    assert!(
        direct[1] < 0.15 * direct[0],
        "light from the first bounce holds the far form: {direct:?}"
    );
    assert!(
        indirect[0] < 0.15 * indirect[1],
        "light from later bounces holds the near form: {indirect:?}"
    );
    assert_clean();
}

#[test]
fn linked_coverage_casts_the_shadow_of_the_equivalent_alpha_texture() {
    let paths = linked_paths(ViewLighting {
        max_bounces: 1,
        reference: Some(ReferenceSettings::default()),
        debug_view: LightingDebugView::DirectOnly,
        ..ViewLighting::default()
    });
    let render = |model, seed| {
        let mut bed = linked_bed(quad_scene(model));
        // At a pre-exposure of 1 the sunlit ground passes the HDR ceiling, which would clip the
        // samples that draw the sun.
        bed.set_pre_exposure(1.0 / 64.0);
        render_paths(&mut bed, &paths, 32, seed)
    };
    let leaf = render(BARE_LEAF, 1);
    let noise = render(BARE_LEAF, 2);
    let rings = render(RINGS_LEAF, 1);
    // The linked coverage is the texture's alpha test, so the two differ as two seeds do. The
    // sampler's fixed-point bilinear weights still move a pixel whose center reads within a
    // weight step of the cutoff to the other side.
    assert_within_noise(
        "linked coverage against the texture",
        &rings,
        &leaf,
        &noise,
        1.1,
    );
    assert_clean();
}

/// A linked type may have its hits show another material (`ISurface.pick`): squares of a plain
/// material that does look as ones of the coated, fuzzy, filmed metal itself, seen by the camera, in
/// a mirror and by the floor they light.
#[test]
fn a_linked_surface_shows_the_material_it_picks() {
    assert_picked(&Pick::of(Material {
        base_color: [0.8, 0.2, 0.1],
        metalness: 0.5,
        coat_weight: 1.0,
        coat_roughness: 0.1,
        fuzz_weight: 0.5,
        thin_film_weight: 1.0,
        thin_film_thickness: 0.4,
        specular_anisotropy: 0.6,
        double_sided: 1,
        ..Material::default()
    }));
}

/// A surface that picks by chance shows each material as often as it means to, to the camera and in a
/// mirror, whatever filter the textures are read with.
#[test]
fn a_surface_that_picks_by_chance_shows_each_material_its_share_of_the_time() {
    let matte = |base_color| {
        record(&Material {
            base_color,
            specular_weight: 0.0,
            double_sided: 1,
            ..Material::default()
        })
    };
    // One light for the side the camera sees and one for that in the mirror.
    let behind = DirectionalLight {
        direction_to_light: Vec3::new(0.35043832, 0.8760958, -0.26282874),
        ..SUN
    };
    let spec = Spec {
        lights: vec![Light::Directional(SUN), Light::Directional(behind)],
        ..floor_spec()
    };
    let mut beds = [Some(When::Always), Some(When::ByChance), None].map(|when| {
        let mut bed = linked_bed(spec.clone());
        bed.set_pre_exposure(1.0 / 64.0);
        let material = |w: &mut MaterialWriter<'_>| {
            let shown = w.create(&matte([0.9; 3])).unwrap();
            let own = matte([0.1; 3]);
            // `StandIn` halves what it shades, whether it picks or not.
            match when {
                Some(when) => picking(w, own, shown, when),
                None => w.create(&matte([0.05; 3])).unwrap(),
            }
        };
        bed.set_quads(
            Emit::Quads(&QUADS),
            material,
            Affine3::IDENTITY,
            None,
            Opacity::Opaque,
        );
        bed
    });
    for specialize in [false, true] {
        let mut paths = linked_paths(reference(2));
        paths.specialize = specialize;
        line_up(&mut beds);
        let [shown, mixed, own] = beds
            .each_mut()
            .map(|bed| render_paths(bed, &paths, 64, 1).mean);
        // The pixels wholly on a square, whose neighbors show some of it.
        let differ = |p: usize| shown[p][1] > 4.0 * own[p][1];
        let wide = EXTENT[0] as usize;
        let shares: Vec<f32> = (wide..mixed.len() - wide)
            .filter(|&p| {
                [p, p - 1, p + 1, p - wide, p + wide]
                    .into_iter()
                    .all(differ)
            })
            .map(|p| (mixed[p][1] - own[p][1]) / (shown[p][1] - own[p][1]))
            .collect();
        let mean = shares.iter().sum::<f32>() / shares.len() as f32;
        let off = shares.iter().filter(|s| (*s - 0.25).abs() > 0.2).count();
        assert!(
            shares.len() > 300 && (mean - 0.25).abs() < 0.01 && off * 50 < shares.len(),
            "{mean} on average, {off} of {} pixels off, specialized {specialize}",
            shares.len()
        );
    }
    assert_clean();
}

/// The hit's own material says what its walls are: a leaf that shows a solid material lets light
/// through as one of that material does.
#[test]
fn a_leaf_stays_thin_whatever_material_it_picks() {
    assert_picked(&Pick::of(Material {
        base_color: [0.2, 0.6, 0.1],
        subsurface_weight: 0.7,
        subsurface_color: [0.3, 0.8, 0.1],
        thin_walled: 1,
        double_sided: 1,
        ..Material::default()
    }));
}

/// A pane shows the thin glass it picks, whose tint colors what lies behind it.
#[test]
fn a_pane_shows_the_glass_it_picks() {
    assert_picked(&Pick::of(Material {
        transmission_weight: 1.0,
        transmission_color: [0.2, 0.7, 0.3],
        thin_walled: 1,
        double_sided: 1,
        ..Material::default()
    }));
}

/// The hit's own material says what its interior is: solid glass that shows another bends light as
/// before, by the IOR and the specular weight it reads itself.
#[test]
fn solid_glass_bends_light_alike_whatever_glass_it_picks() {
    let glass = |specular_ior, specular_weight| Material {
        specular_ior,
        specular_weight,
        transmission_weight: 1.0,
        transmission_color: [0.2, 0.7, 0.3],
        double_sided: 1,
        ..Material::default()
    };
    let mut own = glass(1.5, 1.0);
    own.textures[slot::SPECULAR_IOR].vertex = 1;
    own.textures[slot::SPECULAR_WEIGHT].vertex = 2;
    assert_picked(&Pick {
        own,
        shows: glass(1.8, 0.3),
        looks: own,
        color: Some([0.8, 0.7, 1.0, 1.0]),
        ..Pick::of(own)
    });
}

/// The floor and the mirror get the light of the material that glowing squares pick, and none of
/// what their own would emit.
#[test]
fn a_linked_surface_gives_the_light_of_the_material_it_picks() {
    assert_picked(&Pick::of(glowing()));
}

/// So they do that of glowing particles, points and smoke, which rays meet on their way, and the
/// camera sees them as that material too: points and smoke by their scattering as well.
#[test]
fn particles_points_and_smoke_look_and_light_as_the_material_they_pick() {
    let veil = Material {
        alpha_mode: Material::BLEND,
        geometry_opacity: 0.6,
        ..glowing()
    };
    for (kind, when) in [
        (Kind::Quads, When::Always),
        (Kind::Points, When::AtPoints),
        (Kind::Smoke, When::Always),
    ] {
        assert_picked(&Pick {
            kind,
            when,
            ..Pick::of(veil)
        });
    }
    for (kind, when) in [(Kind::Points, When::AtPoints), (Kind::Smoke, When::Always)] {
        assert_picked(&Pick {
            kind,
            when,
            ..Pick::of(Material {
                base_color: [0.8, 0.2, 0.1],
                subsurface_scatter_anisotropy: 0.6,
                emission_luminance: 0.0,
                ..veil
            })
        });
    }
}

/// Light sampling and the rays that leave the floor take the same light of squares whose surface
/// picks by how finely it is asked: that of what it picks where it is asked with no footprint.
#[test]
fn a_surface_that_picks_by_its_footprint_gives_every_estimator_one_light() {
    use LightingDebugView::{BsdfOnly, NeeOnly};
    let mut beds = [When::Always, When::WithoutFootprint].map(|when| {
        let mut bed = linked_bed(floor_spec());
        bed.set_quads(
            Emit::Quads(&QUADS),
            |w| {
                let shown = w.create(&record(&glowing())).unwrap();
                picking(w, record(&Material::default()), shown, when)
            },
            Affine3::IDENTITY,
            None,
            Opacity::Opaque,
        );
        bed
    });
    for (view, frames) in [(NeeOnly, 64), (BsdfOnly, 256)] {
        let paths = linked_paths(debug(view, 1));
        line_up(&mut beds);
        let [always, finest] = beds
            .each_mut()
            .map(|bed| floor_mean(&render_paths(bed, &paths, frames, 1)));
        assert!(always[2] > 1.0, "{view:?}: {always:?}");
        assert_close(&format!("{view:?}"), finest, always, 0.03);
    }
    assert_clean();
}

/// A surface that shades every hit itself and has no emission is dark to every estimator, and so is
/// smoke, whatever its material would emit.
#[test]
fn a_surface_that_never_shows_what_its_material_emits_gives_no_light() {
    for (emit, opacity) in [
        (Emit::Quads(&QUADS), Opacity::Opaque),
        (Emit::Quads(&QUADS), Opacity::Particle),
        (Emit::Points(&QUADS), Opacity::Particle),
        (Emit::Quads(&QUADS), Opacity::Smoke),
    ] {
        let alpha_mode = match opacity {
            Opacity::Opaque => Material::OPAQUE,
            _ => Material::BLEND,
        };
        let gray = MaterialGpu {
            surface: linked::surface::GRAY.into(),
            ..record(&Material {
                alpha_mode,
                ..glowing()
            })
        };
        let mut bed = linked_bed(floor_spec());
        let create = |w: &mut MaterialWriter<'_>| w.create(&gray).unwrap();
        bed.set_quads(emit, create, Affine3::IDENTITY, None, opacity);
        for settings in [reference(6), ViewLighting::default()] {
            let seen = image_mean(&render_paths(&mut bed, &linked_paths(settings), 8, 1));
            assert_eq!(seen, [0.0; 3], "{opacity:?} in {settings:?}");
        }
    }
    assert_clean();
}

/// A floor, and a mirror behind where the picking squares stand, unlit.
fn floor_spec() -> Spec {
    Spec {
        copies: vec![
            at(FLOOR, Mat3::IDENTITY, Vec3::ZERO),
            at(MIRROR, Mat3::IDENTITY, Vec3::new(0.0, 1.0, -1.2)),
        ],
        lights: Vec::new(),
        environment: None,
        eye: Vec3::new(0.6, 1.6, 4.2),
        target: Vec3::new(0.0, 0.7, 0.0),
        fov_y: 0.9,
        focus: None,
    }
}

const QUADS: [Particle; 3] = [quad(-0.9, 0.5), quad(0.0, 0.4), quad(0.9, 0.5)];

const fn quad(x: f32, y: f32) -> Particle {
    Particle {
        center: Vec3::new(x, y, 0.0),
        size: 0.35,
    }
}

fn glowing() -> Material {
    Material {
        emission_color: [0.1, 0.4, 1.0],
        emission_luminance: 40_000.0,
        double_sided: 1,
        ..Material::default()
    }
}

/// A change that some material's picks can't take changes no material, one that lists itself among
/// its picks is held to what it becomes, and a pick that can't be is refused by itself.
#[test]
fn materials_that_pick_each_other_change_together_or_not_at_all() {
    use orr_scene::Error;
    let solid = MaterialGpu {
        surface: linked::surface::STAND_IN.into(),
        ..record(&Material::default())
    };
    let glass = MaterialGpu {
        flags: solid.flags | material_flags::DIELECTRIC,
        ..solid
    };
    let mut bed = linked_bed(quad_scene(BARE_LEAF));
    bed.write_materials(|w| {
        let refused = |r: orr_scene::Result<()>| {
            assert_matches!(r, Err(Error::PickedDielectric { .. }));
        };
        let [picked, first, second] = [(); 3].map(|()| w.create(&solid).unwrap());
        w.set_picks(first, &[picked]).unwrap();
        refused(w.update(picked, &glass));
        // Refused, `picked` is still solid.
        w.set_picks(second, &[picked, first]).unwrap();
        w.update(second, &glass).unwrap();
        w.set_picks(second, &[second, picked]).unwrap();
        // Of the two that pick it, only the solid one minds.
        refused(w.update(picked, &glass));
        w.set_picks(first, &[]).unwrap();
        w.update(picked, &glass).unwrap();
        refused(w.update(second, &solid));

        let plain = w.create(&record(&Material::default())).unwrap();
        let r = w.set_picks(plain, &[first]);
        assert_matches!(r, Err(Error::UndeclaredPick(id)) if id == plain);
        let gone = MaterialId(plain.0 + 1);
        let r = w.set_picks(first, &[plain, gone]);
        assert_matches!(r, Err(Error::UnknownMaterial(id)) if id == gone);
        w.set_picks(first, &[plain]).unwrap();
    });
    assert_clean();
}

fn record(m: &Material) -> MaterialGpu {
    MaterialGpu::new(m, &[BoundTexture::NONE; slot::COUNT])
}

/// The hits at which `StandIn` picks, by the high word of its data.
#[derive(Clone, Copy)]
enum When {
    Always = 0,
    WithoutFootprint = 1,
    AtPoints = 2,
    /// One in four.
    ByChance = 3,
}

/// `own` as a material whose surface (`StandIn`) picks `shown`.
fn picking(
    w: &mut MaterialWriter<'_>,
    own: MaterialGpu,
    shown: MaterialId,
    when: When,
) -> MaterialId {
    let own = MaterialGpu {
        surface: linked::surface::STAND_IN.into(),
        data: u64::from(shown.0) | (when as u64) << 32,
        ..own
    };
    let own = w.create(&own).unwrap();
    w.set_picks(own, &[shown]).unwrap();
    own
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Quads,
    Points,
    Smoke,
}

/// Squares of `own` whose surface (`StandIn`) picks `shows`, and the material they then look as.
struct Pick {
    own: Material,
    shows: Material,
    looks: Material,
    kind: Kind,
    when: When,
    /// Of their vertices.
    color: Option<[f32; 4]>,
}

impl Pick {
    /// Squares that look as `m`, with its walls and coverage but nothing else of it. Where it
    /// emits, their own material does in red.
    fn of(m: Material) -> Self {
        Self {
            own: Material {
                emission_color: [1.0, 0.0, 0.0],
                emission_luminance: m.emission_luminance,
                transmission_weight: m.transmission_weight,
                alpha_mode: m.alpha_mode,
                geometry_opacity: m.geometry_opacity,
                thin_walled: m.thin_walled,
                double_sided: m.double_sided,
                ..Material::default()
            },
            shows: Material {
                thin_walled: 0,
                alpha_mode: Material::OPAQUE,
                geometry_opacity: 1.0,
                ..m
            },
            looks: m,
            kind: Kind::Quads,
            when: When::Always,
            color: None,
        }
    }
}

/// Asserts that squares, points or smoke which pick look as ones of the material they look as
/// itself, whose base color `StandIn` halves but on smoke, which it doesn't shade: by every light,
/// and where they glow, by light sampling alone too, through the pipelines made for the scene as
/// through those that may meet anything, and smoke in the froxels as in the reference's march.
fn assert_picked(p: &Pick) {
    // Where they glow, they alone light the scene, so that nothing hides their light.
    let glows = p.looks.emission_luminance > 0.0;
    let spec = Spec {
        lights: (!glows)
            .then_some(Light::Directional(SUN))
            .into_iter()
            .collect(),
        environment: (!glows).then_some(SKY),
        ..floor_spec()
    };
    let smoke = p.kind == Kind::Smoke;
    let halved = if smoke { 1.0 } else { 0.5 };
    let looks = Material {
        base_color: p.looks.base_color.map(|c| halved * c),
        ..p.looks
    };
    let flags = record(&looks).flags;
    let opacity = if smoke {
        Opacity::Smoke
    } else if p.kind == Kind::Points || flags & material_flags::PRESENCE != 0 {
        Opacity::Particle
    } else if flags & material_flags::DIELECTRIC != 0 {
        Opacity::Dielectric
    } else {
        Opacity::Opaque
    };
    let emit = if p.kind == Kind::Points {
        Emit::Points(&QUADS)
    } else {
        Emit::Quads(&QUADS)
    };
    let mut beds = [false, false, true].map(|picks| {
        let mut bed = linked_bed(spec.clone());
        bed.set_pre_exposure(1.0 / 64.0);
        let mut picked = None;
        let material = |w: &mut MaterialWriter<'_>| {
            if !picks {
                return w.create(&record(&looks)).unwrap();
            }
            // One that becomes what the squares show once they show it.
            let shown = w.create(&record(&Material::default())).unwrap();
            picked = Some(shown);
            // Which light the photons carry, the own material says too.
            let mut own = record(&p.own);
            own.flags &= !material_flags::CASTER;
            own.flags |= flags & material_flags::CASTER;
            picking(w, own, shown, p.when)
        };
        bed.set_quads(emit, material, Affine3::IDENTITY, p.color, opacity);
        if let Some(shown) = picked {
            bed.write_materials(|w| w.update(shown, &record(&p.shows)).unwrap());
        }
        bed
    });
    // Photons start by what the hits' own material shows, so they'd differ in noise.
    let every = ViewLighting {
        reference: Some(ReferenceSettings {
            photons: 0,
            ..ReferenceSettings::default()
        }),
        ..reference(6)
    };
    let sampled = ViewLighting {
        debug_view: LightingDebugView::NeeOnly,
        ..every
    };
    let mut runs = vec![("every light", every, false), ("every light", every, true)];
    if glows {
        runs.push(("sampled light", sampled, false));
        runs.push(("sampled light", sampled, true));
    }
    if smoke {
        runs.push(("real time", ViewLighting::default(), false));
    }
    for (what, settings, specialize) in runs {
        let mut paths = linked_paths(settings);
        paths.specialize = specialize;
        line_up(&mut beds);
        let [itself, noise, picked] = &mut beds;
        let itself = render_paths(itself, &paths, 32, 1);
        let noise = render_paths(noise, &paths, 32, 2);
        let picked = render_paths(picked, &paths, 32, 1);
        let what = format!("what is picked, {what}, specialized {specialize}");
        assert_within_noise(&what, &picked, &itself, &noise, 0.2);
    }
    assert_clean();
}

/// Real-time paths converge to the reference under the sun and the sky through linked types,
/// geometry kinds and rich materials: a surface of its own (`Context`, whose resolve the pipeline
/// makes for its id) beside a floor and a coated, fuzzy, filmed sphere, the rings quad of linked
/// coverage (its id's any-hit shaders) casting its shadow, a skinned emitter and a row of strands;
/// then a producer entry's opaque quads with a back of their own.
#[test]
fn real_time_paths_converge_through_linked_types_geometry_kinds_and_rich_materials() {
    let real_time = linked_paths(ViewLighting::default());
    let truth_paths = linked_paths(reference(12));
    let lit = |copies: Vec<Item>| Spec {
        copies: [vec![at(FLOOR, Mat3::IDENTITY, Vec3::ZERO)], copies].concat(),
        lights: vec![Light::Directional(SUN)],
        environment: Some(SKY),
        eye: Vec3::new(0.3, 1.6, 4.2),
        target: Vec3::new(0.0, 0.7, 0.0),
        fov_y: 0.9,
        focus: None,
    };
    let mixed = linked_bed(lit(vec![
        at(PANEL, Mat3::IDENTITY, Vec3::new(-1.4, 0.7, -0.4)),
        at(
            LAYERED_SPHERE,
            Mat3::from_diagonal(Vec3::splat(0.45)),
            Vec3::new(1.3, 0.45, 0.2),
        ),
        at(
            RINGS_LEAF,
            Mat3::from_diagonal(Vec3::splat(0.6)),
            Vec3::new(0.0, 0.7, -1.2),
        ),
    ]));
    let quads = linked_bed(lit(Vec::new()));
    let mut beds = [
        ("linked, layered, skinned and strands", mixed),
        ("producer quads", quads),
    ];
    {
        let bed = &mut beds[0].1;
        bed.add_skinned(
            SKINNED_EMITTER,
            Affine3::from_translation(Vec3::new(0.6, 1.5, 1.0)),
            &[Affine3::IDENTITY, Affine3::from_rotation_z(-0.5)],
        );
        bed.set_strands(StrandRow {
            count: 12,
            first: Vec3::new(-0.7, 0.0, 1.0),
            step: Vec3::new(0.09, 0.0, 0.0),
            along: Vec3::new(0.0, 0.8, 0.0),
            radius: 0.02,
            albedo: [0.6, 0.45, 0.2],
        });
    }
    {
        let quad = |x: f32, y: f32| Particle {
            center: Vec3::new(x, y, 0.0),
            size: 0.35,
        };
        let look = |albedo: [f32; 3]| ParticleLook {
            albedo,
            emission: [0.0; 3],
            opacity: 1.0,
            anisotropy: 0.0,
        };
        beds[1].1.set_sided_quads(
            &[quad(-0.9, 0.5), quad(0.0, 0.9), quad(0.9, 0.5)],
            look([0.7, 0.6, 0.2]),
            look([0.1, 0.3, 0.7]),
            Affine3::IDENTITY,
        );
    }
    for (what, bed) in &mut beds {
        // At a pre-exposure of 1 the sunlit ground passes the HDR ceiling, which would clip the
        // samples that draw the sun.
        bed.set_pre_exposure(1.0 / 64.0);
        let truth = render_paths(bed, &truth_paths, 1024, 7);
        assert_converges(what, bed, &real_time, &truth, CONVERGES);
    }
    assert_clean();
}

/// The most a scene's own pipeline may meet: every bit of a mask's words. Only the pipeline that
/// may meet everything has the ones above them.
const SCENE_MOST: u128 =
    u128::MAX >> 32 | (orr_lighting::path_may::MAY3_MEDIUM_LAYER as u128) << 96;

/// The kernel variant a device asks for by default.
fn requested() -> orr_shaders::Variant {
    orr_shaders::Variant::requested().unwrap()
}

/// The largest pipeline a scene's own mask makes, from the kernels that link the suite's surface
/// types: a stage made for one linked type holds that type's code alone. One that shades its own
/// hits leaves the standard surface out, and what a material's textures add to it. One that only
/// covers shades with the standard surface's closest-hits, and one that only shades covers with the
/// standard surface's any-hits, so neither has a copy of a standard stage of its own. Neither
/// declares its other side, so no stage serves any type.
#[test]
fn each_linked_type_gets_stages_of_its_own_code() {
    use linked::surface::{CONTEXT, RINGS};
    let stages = |may: u128| {
        orr_lighting::path_stage_sizes(&linked::KERNELS, may, requested())
            .unwrap()
            .stages
    };
    let sizes = stages(SCENE_MOST);
    let own_of = |sizes: &[orr_lighting::StageSize], entry: &str, geometry: &str, surface: u8| {
        let stage = sizes
            .iter()
            .find(|s| (s.entry, s.geometry, s.hit_surface) == (entry, geometry, surface.into()));
        stage
            .and_then(|s| Some((s.own?, i64::from(s.instructions))))
            .expect("a stage made for the type")
    };
    // A copy of the standard surface would grow with textures as much as the standard stage does.
    let untextured =
        stages(SCENE_MOST & !(u128::from(orr_scene::path_may2::MAY2_SURFACE_TEXTURES) << 32));
    let past_standard = |sizes| own_of(sizes, "surface_hit", ".triangles", CONTEXT).0;
    let (textured, plain) = (past_standard(&sizes), past_standard(&untextured));
    assert!(textured < plain, "{textured} against {plain}");
    // A copy of the standard stage would add at least the standard stage's own size.
    let (rings, whole) = own_of(&sizes, "cover_hit", ".copies", RINGS);
    assert!(0 < rings && rings < whole - rings, "{rings} of {whole}");
    let made_for = |surface: u8, role: orr_lighting::Role| {
        sizes
            .iter()
            .filter(|s| s.role == role && s.hit_surface == u32::from(surface))
            .count()
    };
    assert_eq!(made_for(RINGS, orr_lighting::Role::Hit), 0);
    assert_eq!(made_for(CONTEXT, orr_lighting::Role::AnyHit), 0);
    // Where any record's own weights may give it a lobe, a type that shades every hit itself
    // leaves them out.
    let rich = sizes
        .iter()
        .find(|s| {
            (s.entry, s.geometry, s.hit_surface) == ("surface_hit", ".triangles", CONTEXT.into())
        })
        .map(|s| s.rich);
    assert_eq!(rich, Some(false));
    assert!(
        sizes
            .iter()
            .all(|s| s.hit_surface != u32::MAX || s.geometry.is_empty())
    );
}

/// The pipeline that may meet everything stands in for any scene, linked types and all, so it
/// shades every linked surface through the stage made for any id, one per kind and kernel,
/// however many types link: it holds no stage made for one type but that of hair, which no surface
/// links.
#[test]
fn the_pipeline_that_may_meet_everything_holds_no_stage_per_linked_type() {
    let sizes = orr_lighting::path_stage_sizes(&linked::KERNELS, u128::MAX, requested())
        .unwrap()
        .stages;
    let shaded = |s: &&orr_lighting::StageSize| !s.geometry.is_empty() && s.entry != "strand_hit";
    assert!(
        sizes
            .iter()
            .filter(shaded)
            .all(|s| s.hit_surface == u32::MAX)
    );
    let scene = orr_lighting::path_stage_sizes(&linked::KERNELS, SCENE_MOST, requested())
        .unwrap()
        .stages;
    assert!(
        sizes.iter().filter(shaded).count() < scene.iter().filter(shaded).count(),
        "the general pipeline's hit stages against a scene's"
    );
}
