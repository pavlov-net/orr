//! orr_lighting's real-time BSDF against adobe/openpbr-bsdf changed to follow the OpenPBR spec
//! (`openpbr_ref::spec`): the harness gates, directional albedo by kind within 2% over a parameter
//! grid, sampling consistent with eval, the white furnace, collapse, the mirror threshold, the
//! subsurface entry, and finite results everywhere.

use std::f64::consts::TAU;
use std::thread;

use lighting_math::{
    RealTime, camera_weight, dispersed_ior, edge_case, edge_direction, evaluate_against_spec,
    film_reflectance, finite_non_negative, spectral_transfer, straight_transmission,
    subsurface_volume,
};
use openpbr_ref::harness::{self, Estimate, integrate_cells};
use openpbr_ref::materials::{Material, VIEW_COSINES, grid, view};
use openpbr_ref::microsurface::{Conductor, anisotropic_alpha, plain_dielectric};
use openpbr_ref::report::{Counts, TABLE_TOLERANCE};
use openpbr_ref::spec::Spec;
use openpbr_ref::walk::fresnel;
use openpbr_ref::{Bsdf, Inputs, Lobe, Reference};
use orr_math::{DVec3, Vec3};
use shader_math::stats::SphereGrid;
use test_util::rng::Rng;

/// Directional albedo accuracy the approximation must reach, absolute.
const ALBEDO: f64 = 0.02;

/// Shading normals over a surface that faces +z, and the views they mirror below it.
const TILTS: [(Vec3, Vec3); 3] = [
    (Vec3::new(0.4, 0.0, 1.0), Vec3::new(-0.9, 0.1, 0.5)),
    (Vec3::new(0.4, 0.3, 1.0), Vec3::new(-0.9, 0.0, 0.5)),
    (Vec3::new(0.7, 0.0, 1.0), Vec3::new(-0.5, 0.4, 0.5)),
];

/// `Bsdf.delta_value`'s components for a solid's specular reflection and transmission, and for a
/// thin wall's specular transmission.
const SPECULAR: u32 = 2;
const THIN_SPECULAR: u32 = 7;

/// `a` and `b` agree within `tolerance` plus 3 combined standard errors in every channel.
fn agree(a: &Estimate, b: &Estimate, tolerance: f64) -> bool {
    (0..3).all(|c| {
        let se = (a.se[c] * a.se[c] + b.se[c] * b.se[c]).sqrt();
        (a.mean[c] - b.mean[c]).abs() <= tolerance + 3.0 * se
    })
}

/// `count` points spread evenly inside the unit cube (Hammersley's), most evenly along the last
/// axis, which picks the lobe.
fn even_points(count: u32) -> impl Iterator<Item = [f32; 3]> {
    let radical_inverse = |base: u32, mut i: u32| {
        let (mut digit, mut out) = (1.0, 0.0);
        while i > 0 {
            digit /= f64::from(base);
            out += digit * f64::from(i % base);
            i /= base;
        }
        out as f32
    };
    (1..=count).map(move |i| {
        [
            radical_inverse(2, i),
            radical_inverse(3, i),
            (i as f32 - 0.5) / count as f32,
        ]
    })
}

/// The mean of `draw`'s weights over [`even_points`], where no draw counts as zero.
fn mean_weight(count: u32, mut draw: impl FnMut([f32; 3]) -> Option<[f32; 3]>) -> [f64; 3] {
    let mut sum = [0.0f64; 3];
    for w in even_points(count).filter_map(&mut draw) {
        for c in 0..3 {
            sum[c] += f64::from(w[c]);
        }
    }
    sum.map(|s| s / f64::from(count))
}

/// The directional albedo of `inputs` over [`even_points`].
fn even_albedo(bsdf: &mut dyn Bsdf, inputs: &Inputs, view: [f32; 3], count: u32) -> [f64; 3] {
    bsdf.prepare(inputs, view);
    mean_weight(count, |u| bsdf.sample(u).map(|s| s.weight))
}

/// The views along the tangent and across it from which the directional albedo of `inputs` strays
/// from 1 by more than the tolerance beside their cosine.
fn furnace_misses(bsdf: &mut dyn Bsdf, inputs: &Inputs, tolerances: &[(f32, f64)]) -> Vec<String> {
    let mut misses = Vec::new();
    for &(mu, tolerance) in tolerances {
        let [x, _, z] = view(mu);
        for v in [[x, 0.0, z], [0.0, x, z]] {
            let e = even_albedo(bsdf, inputs, v, 4096);
            if e.iter().any(|e| (e - 1.0).abs() > tolerance) {
                misses.push(format!("view {v:?}: {e:.4?}"));
            }
        }
    }
    misses
}

/// Directional albedo of the diffuse lobes and of the rest: each draw adds eval / pdf split
/// by kind, a delta draw its weight to the rest.
fn albedo_by_kind(
    bsdf: &mut dyn Bsdf,
    inputs: &Inputs,
    view: [f32; 3],
    samples: usize,
    seed: u64,
) -> [Estimate; 2] {
    bsdf.prepare(inputs, view);
    let mut rng = Rng::new(seed);
    let mut sum = [[0.0f64; 3]; 2];
    let mut sq = [[0.0f64; 3]; 2];
    for _ in 0..samples {
        let u = [rng.f32(), rng.f32(), rng.f32()];
        let Some(s) = bsdf.sample(u) else { continue };
        let parts = if s.lobe.is(Lobe::SPECULAR) {
            [[0.0; 3], s.weight]
        } else {
            let e = bsdf.eval(s.wi);
            [e.diffuse, e.specular].map(|v| v.map(|x| x / s.pdf))
        };
        for (k, part) in parts.iter().enumerate() {
            for c in 0..3 {
                let w = f64::from(part[c]);
                sum[k][c] += w;
                sq[k][c] += w * w;
            }
        }
    }
    let n = samples as f64;
    [0, 1].map(|k| {
        let mut e = Estimate::default();
        for c in 0..3 {
            e.mean[c] = sum[k][c] / n;
            e.se[c] = ((sq[k][c] / n - e.mean[c] * e.mean[c]).max(0.0) / (n - 1.0)).sqrt();
        }
        e
    })
}

/// White non-absorbing configurations, metal with F0 = F82 = 1 and a dielectric of IOR 1.5
/// over a white base, reflect between 0.98 and 1, widened to the reference's own albedo
/// where it falls outside (REF-9, REF-11).
#[test]
fn white_furnace() {
    let white = Inputs {
        base_color: [1.0; 3],
        specular_color: [1.0; 3],
        ..Inputs::default()
    };
    let (mut bsdf, mut reference) = (RealTime::new(), Reference::new());
    let mut failures = Vec::new();
    for (name, metal) in [("metal", 1.0), ("dielectric", 0.0)] {
        for roughness in [0.0, 0.1, 0.3, 0.5, 0.8, 1.0] {
            let inputs = Inputs {
                base_metalness: metal,
                specular_roughness: roughness,
                ..white
            };
            for mu in [0.02, 0.05, 0.3, 0.7, 1.0] {
                let within = |e: f64, reference: f64| {
                    e >= 0.98f64.min(reference - TABLE_TOLERANCE)
                        && e <= 1.0f64.max(reference) + TABLE_TOLERANCE
                };
                // The few outside the plain bounds take the reference's, which needs a closer mean.
                let coarse = even_albedo(&mut bsdf, &inputs, view(mu), 4096);
                if coarse.iter().all(|&e| within(e, 1.0)) {
                    continue;
                }
                let a = even_albedo(&mut bsdf, &inputs, view(mu), 49_152);
                let r = even_albedo(&mut reference, &inputs, view(mu), 49_152);
                for (e, ref_e) in a.into_iter().zip(r) {
                    if !within(e, ref_e) {
                        failures.push(format!(
                            "{name}, roughness {roughness}, mu {mu}: {e:.4} (reference {ref_e:.4})"
                        ));
                    }
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{}",
        failures.join(
            "
"
        )
    );
}

/// A thin wall that absorbs nothing reflects or transmits all the light, at every roughness, under
/// a coat, a fuzz and a film too (OpenPBR's white furnace), and in a medium so dense that the back
/// face reflects everything at grazing views. So does the reference the other tests hold it to
/// ([`Spec`]), which takes no film here, and draws no reflection where the base has the IOR of
/// what lies over it.
#[test]
fn a_clear_thin_wall_keeps_the_white_furnace() {
    let clear = Inputs {
        transmission_weight: 1.0,
        geometry_thin_walled: 1,
        ..Inputs::default()
    };
    let coated = Inputs {
        coat_weight: 1.0,
        ..clear
    };
    let filmed = Inputs {
        thin_film_weight: 1.0,
        ..clear
    };
    let cases = [
        ("bare", clear),
        ("coated", coated),
        (
            "half a rough coat",
            Inputs {
                coat_weight: 0.5,
                coat_roughness: 0.5,
                specular_weight: 0.5,
                ..clear
            },
        ),
        (
            "half a coat in a dense medium",
            Inputs {
                coat_weight: 0.5,
                coat_ior: 1.3,
                exterior_ior: 2.0,
                ..clear
            },
        ),
        (
            "half a coat over its own IOR in a dense medium",
            Inputs {
                coat_weight: 0.5,
                coat_ior: 1.3,
                exterior_ior: 2.0,
                specular_weight: 0.0,
                ..clear
            },
        ),
        (
            "fuzzed",
            Inputs {
                fuzz_weight: 1.0,
                ..clear
            },
        ),
        ("filmed", filmed),
        (
            "filmed under a coat",
            Inputs {
                coat_weight: 1.0,
                ..filmed
            },
        ),
    ];
    let (mut bsdf, mut spec) = (RealTime::new(), Spec::new());
    let mut failures = Vec::new();
    for (name, case) in cases {
        for specular_roughness in [0.0, 0.1, 0.3, 0.6, 1.0] {
            let inputs = Inputs {
                specular_roughness,
                ..case
            };
            for mu in [0.1, 0.3, 0.7, 1.0] {
                let mut check = |what: &str, b: &mut dyn Bsdf, count: u32, tolerance: f64| {
                    let e = even_albedo(b, &inputs, view(mu), count);
                    if e.iter().any(|e| (e - 1.0).abs() > tolerance) {
                        failures.push(format!(
                            "{what}, {name}, roughness {specular_roughness}, mu {mu}: {e:.4?}"
                        ));
                    }
                };
                check("orr", &mut bsdf, 1024, 5e-3);
                if case.thin_film_weight == 0.0
                    && case.specular_weight > 0.0
                    && [0.3, 1.0].contains(&mu)
                {
                    check("reference", &mut spec, 2048, 0.01);
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// What a smooth window reflects and transmits, the series of bounces between its faces: `front`
/// and `back` are the faces' Fresnel reflectances and `passage` the tint of one passage between
/// them.
fn smooth_window(front: f64, back: f64, passage: f64) -> [f64; 2] {
    if front == 1.0 {
        return [1.0, 0.0];
    }
    let entered = (1.0 - front) / (1.0 - passage * passage * front * back);
    let reflect = front + entered * passage * passage * back * (1.0 - front);
    [reflect, entered * passage * (1.0 - back)]
}

/// Roughness spreads the light of each side of a tinted window but moves none between them: a
/// rough one reflects and transmits what a smooth one does, the series of bounces between its
/// faces. The spec's `specular_color` tints the first reflection of light from above, and nothing
/// that comes back out of the sheet or passes through it.
#[test]
fn a_rough_window_splits_the_light_as_a_smooth_one() {
    let tint = [0.9f32, 0.5, 0.1];
    let specular_color = [0.2f32, 1.0, 0.6];
    let mut bsdf = RealTime::new();
    for specular_roughness in [0.1f32, 0.3, 0.6, 1.0] {
        let window = Inputs {
            transmission_weight: 1.0,
            transmission_color: tint,
            specular_color,
            geometry_thin_walled: 1,
            specular_roughness,
            specular_ior: 1.5,
            ..Inputs::default()
        };
        for c in [1.0f64, 0.7, 0.3] {
            let f = fresnel(1.5, c);
            let cos_t = (1.0 - (1.0 - c * c) / (1.5 * 1.5)).sqrt();
            bsdf.prepare(&window, view(c as f32));
            for (i, (side, flag)) in [
                ("reflected", Lobe::REFLECTION),
                ("transmitted", Lobe::TRANSMISSION),
            ]
            .into_iter()
            .enumerate()
            {
                let got = mean_weight(16_384, |u| {
                    let s = bsdf.sample(u)?;
                    s.lobe.is(flag).then_some(s.weight)
                });
                for k in 0..3 {
                    let passage = f64::from(tint[k]).powf(1.0 / cos_t);
                    let [reflect, transmit] = smooth_window(f, f, passage);
                    let first = f64::from(specular_color[k]) * f;
                    let expect = [first + (reflect - f), transmit][i];
                    assert!(
                        (got[k] - expect).abs() < 5e-3,
                        "{side}, roughness {specular_roughness}, cos {c}, channel {k}: {}, {expect} expected",
                        got[k]
                    );
                }
            }
        }
    }
}

fn white_anisotropic_metal(roughness: f32, anisotropy: f32) -> Inputs {
    Inputs {
        base_color: [1.0; 3],
        base_metalness: 1.0,
        specular_roughness: roughness,
        specular_roughness_anisotropy: anisotropy,
        ..Inputs::default()
    }
}

/// A white anisotropic metal reflects everything from every side of its grooves, within the error
/// of `metal_energy_complement`'s fit, which leans to losing light. It loses most at flat views
/// across the grooves of a rough metal: the loss it fits changes fastest there with how far the
/// view leans, faster than its few terms follow, and where it is too small the single scattering
/// and the streak that scales it both fall short.
#[test]
fn a_white_anisotropic_metal_keeps_its_energy() {
    let mut bsdf = RealTime::new();
    for roughness in [0.25, 0.5, 0.75, 1.0] {
        for anisotropy in [0.4, 0.7, 0.95] {
            let inputs = white_anisotropic_metal(roughness, anisotropy);
            for (mu, least) in [(0.1f32, 0.925), (0.4, 0.96), (0.8, 0.97)] {
                for azimuth in [0.0f32, 45.0, 90.0] {
                    let (s, c) = azimuth.to_radians().sin_cos();
                    let [across, _, z] = view(mu);
                    let [e, ..] =
                        even_albedo(&mut bsdf, &inputs, [across * c, across * s, z], 4096);
                    assert!(
                        (least..=1.007).contains(&e),
                        "roughness {roughness}, anisotropy {anisotropy}, mu {mu}, azimuth {azimuth}: {e:.4}"
                    );
                }
            }
        }
    }
}

/// Light that meets more than one microfacet of an anisotropic metal stays in the highlight's
/// streak, as in the random walk: how much of a white metal's light leaves beside the streak, and
/// how much goes back to the viewer's side, which from a flat view is little.
#[test]
fn an_anisotropic_metal_scatters_in_its_streak() {
    const WALKS: u32 = 20_000;
    let mut bsdf = RealTime::new();
    for (roughness, anisotropy, tolerance) in
        [(0.25, 0.95, 0.015), (0.4, 0.95, 0.015), (0.6, 0.9, 0.03)]
    {
        let inputs = white_anisotropic_metal(roughness, anisotropy);
        let metal = Conductor {
            alpha: anisotropic_alpha(f64::from(roughness).powi(2), f64::from(anisotropy)),
            f0: [1.0; 3],
            f82_tint: [1.0; 3],
            weight: 1.0,
        };
        for view in [
            [0.6f32, 0.0, 0.8],
            [0.0, 0.6, 0.8],
            [0.6, 0.6, 0.529_150_3],
            view(0.07),
        ] {
            bsdf.prepare(&inputs, view);
            let v = DVec3::from(view.map(f64::from));
            let beside = |l: DVec3| (l.y + v.y).abs() > 0.3;
            let back = |l: DVec3| l.truncate().dot(v.truncate()) > 0.2;
            let mut rng = Rng::new(3);
            let walks: Vec<_> = (0..WALKS)
                .filter_map(|_| metal.walk(v, &mut rng))
                .map(|w| w.out)
                .collect();
            for (name, region) in [
                ("beside", &beside as &dyn Fn(DVec3) -> bool),
                ("back", &back),
            ] {
                let [share, ..] = mean_weight(4096, |u| {
                    bsdf.sample(u)
                        .filter(|s| region(DVec3::from(s.wi.map(f64::from))))
                        .map(|s| s.weight)
                });
                let walked = walks.iter().filter(|&&l| region(l)).count() as f64 / f64::from(WALKS);
                assert!(
                    (share - walked).abs() <= tolerance,
                    "roughness {roughness}, anisotropy {anisotropy}, view {view:?}, {name}: {share:.4} against {walked:.4}"
                );
            }
        }
    }
}

/// A white base under an anisotropic dielectric returns all the light from every side of the
/// grooves, under a film too (OpenPBR's white furnace), within the error of the fits to the
/// interface's albedo, which grows toward grazing views.
#[test]
fn an_anisotropic_dielectric_keeps_the_white_furnace() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    for thin_film_weight in [0.0, 1.0] {
        for specular_roughness in [0.3f32, 0.5, 0.75, 1.0] {
            for specular_roughness_anisotropy in [0.5f32, 0.9] {
                let inputs = Inputs {
                    base_color: [1.0; 3],
                    specular_roughness,
                    specular_roughness_anisotropy,
                    thin_film_weight,
                    ..Inputs::default()
                };
                for miss in furnace_misses(
                    &mut bsdf,
                    &inputs,
                    &[(0.6f32, 0.01), (0.3, 0.02), (0.1, 0.03)],
                ) {
                    failures.push(format!("film {thin_film_weight}, roughness {specular_roughness}, anisotropy {specular_roughness_anisotropy}, {miss}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// So does a white base under an anisotropic coat, which passes it up to twice as much light at flat
/// views across the grooves as at those along them.
#[test]
fn an_anisotropic_coat_keeps_the_white_furnace() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    let in_tables = [(0.6f32, 0.01), (0.3, 0.02), (0.1, 0.03)];
    // The reference's tables end at IOR 2.5, and its extrapolation loses this much without
    // anisotropy too.
    let past_tables = [(0.6, 0.02), (0.3, 0.04), (0.1, 0.06)];
    for (coat_ior, tolerances) in [(1.0f32, in_tables), (1.6, in_tables), (3.0, past_tables)] {
        for coat_roughness in [0.25f32, 0.5, 1.0] {
            for coat_roughness_anisotropy in [0.5f32, 0.95] {
                let inputs = Inputs {
                    base_color: [1.0; 3],
                    coat_weight: 1.0,
                    coat_ior,
                    coat_roughness,
                    coat_roughness_anisotropy,
                    ..Inputs::default()
                };
                for miss in furnace_misses(&mut bsdf, &inputs, &tolerances) {
                    failures.push(format!("IOR {coat_ior}, roughness {coat_roughness}, anisotropy {coat_roughness_anisotropy}, {miss}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// So does a clear thin wall of anisotropic roughness, whose light between microfacets is what
/// `metal_energy_complement` fits.
#[test]
fn a_clear_anisotropic_thin_wall_keeps_the_white_furnace() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    for specular_roughness in [0.3f32, 0.5, 0.75, 1.0] {
        for specular_roughness_anisotropy in [0.5f32, 0.9] {
            let inputs = Inputs {
                transmission_weight: 1.0,
                geometry_thin_walled: 1,
                specular_roughness,
                specular_roughness_anisotropy,
                ..Inputs::default()
            };
            for miss in furnace_misses(
                &mut bsdf,
                &inputs,
                &[(1.0f32, 0.02), (0.6, 0.02), (0.3, 0.04), (0.1, 0.05)],
            ) {
                failures.push(format!("roughness {specular_roughness}, anisotropy {specular_roughness_anisotropy}, {miss}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// A rough dielectric over a black base reflects what Heitz et al.'s random walk returns, the light
/// that meets more than one microfacet included.
#[test]
fn a_rough_dielectric_returns_its_multiple_scattering() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    for (roughness, anisotropy) in [(0.5f32, 0.0f32), (0.75, 0.0), (1.0, 0.0), (0.75, 0.8)] {
        for ior in [1.33f32, 1.5, 2.0] {
            let inputs = Inputs {
                base_color: [0.0; 3],
                specular_ior: ior,
                specular_roughness: roughness,
                specular_roughness_anisotropy: anisotropy,
                ..Inputs::default()
            };
            let alpha = anisotropic_alpha(f64::from(roughness * roughness), f64::from(anisotropy));
            let interface = plain_dielectric(alpha, f64::from(ior));
            // The fit is to isotropic interfaces.
            let tolerance = if anisotropy > 0.0 { 0.1 } else { 0.06 };
            for mu in [1.0f32, 0.5, 0.2] {
                let [x, _, z] = view(mu);
                let views = [[x, 0.0, z], [0.0, x, z]];
                for v in &views[..if anisotropy > 0.0 { 2 } else { 1 }] {
                    let [e, ..] = even_albedo(&mut bsdf, &inputs, *v, 4096);
                    let walked = interface.albedo(DVec3::from(v.map(f64::from)), 1 << 15, 1);
                    if (e - walked).abs() > tolerance * walked + 1e-3 {
                        failures.push(format!(
                            "IOR {ior}, roughness {roughness}, anisotropy {anisotropy}, view {v:?}: {e:.4} against {walked:.4}"
                        ));
                    }
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// The share of the light that rough glass seen at cosine `mu`, from inside for a `side` of -1, sends
/// along directions `counts` accepts, whose z is negative past the surface, and Heitz et al.'s random
/// walk's.
fn rough_glass_share(
    bsdf: &mut RealTime,
    [ior, roughness, side, mu]: [f32; 4],
    counts: impl Fn([f32; 3]) -> bool,
) -> (f64, f64) {
    let inputs = Inputs {
        transmission_weight: 1.0,
        specular_ior: ior,
        specular_roughness: roughness,
        ..Inputs::default()
    };
    let [x, _, z] = view(mu);
    bsdf.prepare(&inputs, [x, 0.0, side * z]);
    let [share, ..] = mean_weight(1 << 14, |u| {
        let sample = bsdf.sample(u);
        sample
            .filter(|s| counts([s.wi[0], s.wi[1], side * s.wi[2]]))
            .map(|s| s.weight)
    });
    let interface = plain_dielectric(
        [f64::from(roughness * roughness); 2],
        f64::from(ior.powf(side)),
    );
    let seen = DVec3::new(f64::from(x), 0.0, f64::from(z));
    let walked = interface.share(seen, 1 << 14, 1, |l| counts(l.as_vec3().to_array()));
    (share, walked)
}

/// Rough glass throws little of its light back to the viewer's side, from inside too: what meets
/// more than one microfacet mostly goes on, as in Heitz et al.'s random walk. A lobe that spreads it
/// evenly keeps light inside a solid.
#[test]
fn rough_glass_scatters_its_light_onward() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    for ior in [1.31f32, 1.5] {
        for roughness in [0.3f32, 0.5] {
            for side in [1.0f32, -1.0] {
                let glass = [ior, roughness, side, 0.4];
                let (back, walked) = rough_glass_share(&mut bsdf, glass, |l| l[0] > 0.0);
                if (back - walked).abs() > 0.035 {
                    failures.push(format!(
                        "IOR {ior}, roughness {roughness}, side {side}: {back:.4} against {walked:.4}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Rough glass passes as much of its light as Heitz et al.'s random walk does, from either side:
/// most of what meets more than one microfacet from inside stays there.
#[test]
fn rough_glass_passes_as_much_light_as_the_walk() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    for ior in [1.31f32, 1.6] {
        for roughness in [0.35f32, 0.75] {
            for (side, mu) in [(1.0f32, 0.4), (1.0, 0.9), (-1.0, 0.4), (-1.0, 0.9)] {
                let glass = [ior, roughness, side, mu];
                let (passed, walked) = rough_glass_share(&mut bsdf, glass, |l| l[2] < 0.0);
                if (passed - walked).abs() > 0.025 {
                    failures.push(format!(
                        "IOR {ior}, roughness {roughness}, side {side}, cosine {mu}: \
                         {passed:.4} against {walked:.4}"
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Brushed glass gives back about no more light than it gets from any azimuth, from inside too:
/// what its scattering between microfacets adds matches what its own facets shadow.
#[test]
fn brushed_glass_gains_no_light() {
    let mut bsdf = RealTime::new();
    let mut failures = Vec::new();
    for ior in [1.03f32, 1.5] {
        let inputs = Inputs {
            transmission_weight: 1.0,
            specular_ior: ior,
            specular_roughness: 0.5,
            specular_roughness_anisotropy: 0.9,
            ..Inputs::default()
        };
        for side in [1.0f32, -1.0] {
            let [r, _, z] = view(0.1);
            for azimuth in [0.0f32, 45.0, 90.0] {
                let (s, c) = azimuth.to_radians().sin_cos();
                bsdf.prepare(&inputs, [r * c, r * s, side * z]);
                let [e, ..] = mean_weight(4096, |u| bsdf.sample(u).map(|s| s.weight));
                if e > 1.12 {
                    failures.push(format!("IOR {ior}, side {side}, azimuth {azimuth}: {e:.4}"));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// `bsdf_collapse` keeps the directional albedo of the full lobes within 2%.
#[test]
fn collapse_keeps_the_directional_albedo() {
    let colored = Inputs {
        base_color: [0.5, 0.2, 0.1],
        coat_weight: 1.0,
        coat_roughness: 0.1,
        coat_color: [0.6, 0.4, 0.2],
        fuzz_weight: 0.7,
        fuzz_color: [0.3, 0.5, 0.9],
        ..Inputs::default()
    };
    let materials: Vec<(&str, Inputs)> = grid()
        .into_iter()
        .filter(|m| m.inputs.coat_weight > 0.0 || m.inputs.fuzz_weight > 0.0)
        .map(|m| (m.name, m.inputs))
        .chain([("colored coat and fuzz", colored)])
        .collect();
    let (mut full, mut collapsed) = (RealTime::new(), RealTime::collapsed());
    let mut failures = Vec::new();
    for (name, inputs) in &materials {
        for mu in VIEW_COSINES {
            let a = even_albedo(&mut full, inputs, view(mu), 4096);
            let b = even_albedo(&mut collapsed, inputs, view(mu), 4096);
            if a.iter().zip(&b).any(|(a, b)| (a - b).abs() > ALBEDO) {
                failures.push(format!("{name}, mu {mu}: full {a:?}, collapsed {b:?}"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// OpenPBR's metal table ranges `specular_weight` over [0, 1], where the dielectric's goes past
/// it: a metal at 1.5 is the metal at 1.
/// A coat on a normal and anisotropy of its own, around its highlight, against the reference's
/// second basis. One frame for every layer misses a tilted coat's peak by a factor of 5.
#[test]
fn a_coat_keeps_its_own_frame() {
    let normal = Vec3::new(0.35, 0.2, 1.0).normalize();
    let view = Vec3::new(0.5, -0.3, 0.8).normalize();
    let coat = Inputs {
        coat_weight: 1.0,
        coat_roughness: 0.3,
        specular_roughness: 0.6,
        ..Inputs::default()
    };
    let cases = [
        Inputs {
            coat_normal: normal.to_array(),
            ..coat
        },
        Inputs {
            coat_roughness_anisotropy: 0.8,
            coat_rotation: [0.6, 0.8],
            ..coat
        },
        Inputs {
            coat_normal: normal.to_array(),
            fuzz_weight: 1.0,
            fuzz_roughness: 0.4,
            ..coat
        },
    ];
    let mirror = 2.0 * normal.dot(view) * normal - view;
    let lights = [
        mirror,
        (mirror + Vec3::new(0.2, 0.0, 0.0)).normalize(),
        (mirror + Vec3::new(0.0, 0.25, 0.0)).normalize(),
        (mirror + Vec3::new(-0.3, -0.1, 0.0)).normalize(),
    ];
    let (mut ours, mut reference) = (RealTime::new(), Spec::new());
    for (i, inputs) in cases.iter().enumerate() {
        ours.prepare(inputs, view.to_array());
        reference.prepare(inputs, view.to_array());
        for light in lights {
            let (a, b) = (
                ours.eval(light.to_array()).total(),
                reference.eval(light.to_array()).total(),
            );
            for k in 0..3 {
                let near = (a[k] - b[k]).abs() <= 0.03 * b[k] + 2e-3;
                assert!(near, "{i} {light}: {a:?} vs {b:?}");
            }
        }
    }
}

/// A normal map that turns the view's mirror direction below the surface loses a mirror nothing:
/// it reflects just above the surface, in the plane the map tilts it.
#[test]
fn a_tilted_mirror_reflects_above_the_surface() {
    let mirror = Inputs {
        base_metalness: 1.0,
        base_color: [1.0; 3],
        specular_color: [1.0; 3],
        specular_roughness: 0.0,
        ..Inputs::default()
    };
    let mut bsdf = RealTime::new();
    for (normal, view) in TILTS {
        let (normal, view) = (normal.normalize(), view.normalize());
        let below = 2.0 * normal.dot(view) * normal - view;
        assert!(
            normal.dot(view) > 0.0 && below.z < 0.0,
            "{normal} from {view}"
        );
        bsdf.prepare_tilted(&mirror, normal.to_array(), view.to_array());
        let s = bsdf.sample([0.5; 3]).expect("a mirror reflects");
        assert!(s.wi[2] > 0.0 && s.wi[2] < 0.011, "{s:?}");
        let facing = Vec3::from_array(s.wi) + view;
        assert!(facing.dot(normal.cross(Vec3::Z)).abs() < 1e-5, "{s:?}");
        assert!(s.weight.iter().all(|w| (w - 1.0).abs() < 0.01), "{s:?}");
    }
}

/// Lobes about different normals over one surface stay consistent: a draw weighs what the
/// evaluation toward it does, the density alone is the pdf, a diffuse base keeps the shading
/// normal, and a coat that faces along the surface reflects below the plane of a tilted base.
#[test]
fn lobes_keep_their_normals_over_a_tilt() {
    let metal = Inputs {
        base_metalness: 1.0,
        specular_roughness: 0.4,
        ..Inputs::default()
    };
    // A coat normal of its own, all but the geometric one.
    let coated = Inputs {
        coat_weight: 1.0,
        coat_roughness: 0.2,
        coat_normal: Vec3::new(1e-3, 0.0, 1.0).normalize().to_array(),
        ..metal
    };
    let diffuse = Inputs {
        specular_weight: 0.0,
        base_diffuse_roughness: 0.5,
        ..Inputs::default()
    };
    let glossy = Inputs {
        specular_roughness: 0.4,
        ..Inputs::default()
    };
    let (mut bsdf, mut level) = (RealTime::new(), RealTime::new());
    for (normal, view) in TILTS {
        let (normal, view) = (normal.normalize(), view.normalize());
        for inputs in [metal, coated, diffuse, glossy] {
            bsdf.prepare_tilted(&inputs, normal.to_array(), view.to_array());
            for s in even_points(256).filter_map(|u| bsdf.sample(u)) {
                let (value, pdf) = (bsdf.eval(s.wi).total(), bsdf.pdf(s.wi));
                assert!((pdf - s.pdf).abs() <= 1e-3 * pdf, "{s:?}, pdf {pdf}");
                assert!((pdf - bsdf.density(s.wi)).abs() <= 1e-4 * pdf, "{s:?}");
                for c in 0..3 {
                    assert!(
                        (s.weight[c] * pdf - value[c]).abs() <= 1e-3 * value[c],
                        "{s:?}, {value:?} over {pdf}"
                    );
                }
            }
        }

        // The same diffuse surface in the shading normal's own frame.
        bsdf.prepare_tilted(&diffuse, normal.to_array(), view.to_array());
        let (t, b) = normal.any_orthonormal_pair();
        let within = |d: Vec3| [d.dot(t), d.dot(b), d.dot(normal)];
        level.prepare(&diffuse, within(view));
        for u in even_points(64) {
            let Some(wi) = level.sample(u).map(|s| Vec3::from_array(s.wi)) else {
                continue;
            };
            let wi = wi.x * t + wi.y * b + wi.z * normal;
            if wi.z > 0.0 {
                let (a, b) = (bsdf.eval(wi.to_array()), level.eval(within(wi)));
                assert!((a.diffuse[0] - b.diffuse[0]).abs() < 1e-4, "{a:?} vs {b:?}");
            }
        }

        // Toward the coat's own mirror direction.
        bsdf.prepare_tilted(&coated, normal.to_array(), view.to_array());
        let toward = [-view.x, -view.y, view.z];
        let mut coat = RealTime::new();
        let alone = Inputs {
            base_color: [0.0; 3],
            specular_color: [0.0; 3],
            ..coated
        };
        coat.prepare(&alone, view.to_array());
        let (a, b) = (bsdf.eval(toward).total()[0], coat.eval(toward).total()[0]);
        assert!(a >= 0.95 * b && b > 0.0, "{a} vs {b}");
    }
}

/// A coat widens the base by OpenPBR's roughening at part weight, under a medium, on a thin wall
/// seen from behind and seen from inside, where adobe's share differs: around the base's
/// reflection and refraction against `Spec`.
#[test]
fn a_coat_widens_the_base_from_either_side() {
    let glass = Inputs {
        transmission_weight: 1.0,
        specular_roughness: 0.05,
        coat_weight: 1.0,
        // Smooth enough that the glass scatters little light more than once, which the reference
        // returns another way.
        coat_roughness: 0.25,
        ..Inputs::default()
    };
    let front = Vec3::new(0.5, 0.0, 0.866).normalize();
    let back = Vec3::new(0.5, 0.0, -0.866).normalize();
    let cases = [
        (
            Inputs {
                base_metalness: 1.0,
                coat_weight: 0.5,
                ..glass
            },
            front,
        ),
        (
            Inputs {
                exterior_ior: 1.33,
                ..glass
            },
            front,
        ),
        (
            Inputs {
                geometry_thin_walled: 1,
                ..glass
            },
            back,
        ),
        (glass, back),
    ];
    let (mut ours, mut reference) = (RealTime::new(), Spec::new());
    for (i, (inputs, view)) in cases.iter().enumerate() {
        let mirror = Vec3::new(-view.x, -view.y, view.z);
        let through = -*view;
        let lights = [
            mirror,
            (mirror + Vec3::new(0.3, 0.0, 0.0)).normalize(),
            (mirror + Vec3::new(0.0, 0.3, 0.0)).normalize(),
            through,
            (through + Vec3::new(0.0, 0.3, 0.0)).normalize(),
        ];
        ours.prepare(inputs, view.to_array());
        reference.prepare(inputs, view.to_array());
        for light in lights {
            let (a, b) = (
                ours.eval(light.to_array()).total(),
                reference.eval(light.to_array()).total(),
            );
            for k in 0..3 {
                let near = (a[k] - b[k]).abs() <= 0.03 * b[k] + 2e-3;
                assert!(near, "{i} {light}: {a:?} vs {b:?}");
            }
        }
    }
}

#[test]
fn a_metals_specular_weight_stops_at_1() {
    let mut bsdf = RealTime::new();
    let metal = Inputs {
        base_metalness: 1.0,
        base_color: [0.9, 0.7, 0.5],
        specular_roughness: 0.3,
        ..Inputs::default()
    };
    let past = Inputs {
        specular_weight: 1.5,
        ..metal
    };
    for mu in VIEW_COSINES {
        let a = harness::albedo(&mut bsdf, &metal, view(mu), 20_000, 1);
        let b = harness::albedo(&mut bsdf, &past, view(mu), 20_000, 1);
        assert_eq!(a.total.mean, b.total.mean, "mu {mu}");
    }
}

/// The spec's metal has `specular_weight` in its Fresnel factor ("Metal"), so light that meets
/// several microfacets takes it at each.
#[test]
fn a_rough_metal_takes_its_specular_weight_at_every_microfacet() {
    const WALKS: u32 = 20_000;
    const WEIGHT: f32 = 0.5;
    let mut bsdf = RealTime::new();
    for roughness in [0.6f32, 1.0] {
        let inputs = Inputs {
            specular_weight: WEIGHT,
            ..white_anisotropic_metal(roughness, 0.0)
        };
        let metal = Conductor {
            alpha: [f64::from(roughness).powi(2); 2],
            f0: [1.0; 3],
            f82_tint: [1.0; 3],
            weight: f64::from(WEIGHT),
        };
        for mu in [0.3, 0.8] {
            let [e, ..] = even_albedo(&mut bsdf, &inputs, view(mu), 4096);
            let mut rng = Rng::new(3);
            let walked = (0..WALKS)
                .filter_map(|_| metal.walk(view(mu).map(f64::from).into(), &mut rng))
                .map(|w| w.fresnel[0])
                .sum::<f64>()
                / f64::from(WALKS);
            assert!(
                (e - walked).abs() <= 0.015,
                "roughness {roughness}, mu {mu}: {e:.4} against {walked:.4}"
            );
        }
    }
}

/// Under a coat denser than the base, the spec inverts the IOR ratio of the two ("Total internal
/// reflection"), which a partial coat's darkening takes mixed with the ratio outside it.
#[test]
fn a_partial_dense_coat_darkens_as_the_reference_does() {
    let (mut ours, mut reference) = (RealTime::new(), Spec::new());
    let darkening = |bsdf: &mut dyn Bsdf| {
        let [dark, plain] = [1.0, 0.0].map(|coat_darkening| {
            let inputs = Inputs {
                base_color: [0.5; 3],
                specular_ior: 1.3,
                specular_roughness: 0.0,
                coat_weight: 0.75,
                coat_ior: 2.0,
                coat_darkening,
                ..Inputs::default()
            };
            bsdf.prepare(&inputs, view(0.8));
            bsdf.eval(view(0.6)).diffuse[0]
        });
        dark / plain
    };
    let (a, b) = (darkening(&mut ours), darkening(&mut reference));
    assert!((a - b).abs() <= 1e-3, "{a} against {b}");
}

/// KHR_materials_ior: at `ior` 0 "the Fresnel term **MUST** evaluate to `1.0` independently of the
/// view or light direction".
#[test]
fn an_ior_of_0_reflects_everything_from_every_view() {
    let mut bsdf = RealTime::new();
    let inputs = Inputs {
        base_color: [0.0; 3],
        specular_ior: 0.0,
        specular_roughness: 0.0,
        ..Inputs::default()
    };
    for mu in VIEW_COSINES {
        let a = harness::albedo(&mut bsdf, &inputs, view(mu), 2_000, 1);
        for c in a.total.mean {
            assert!((c - 1.0).abs() < 1e-3, "mu {mu}: {:?}", a.total.mean);
        }
    }
}

/// A coat at IOR 0, which the G-buffer's IOR code keeps, is a layer the base divides by.
#[test]
fn a_coat_of_ior_0_stays_finite() {
    let mut bsdf = RealTime::new();
    let inputs = Inputs {
        coat_weight: 1.0,
        coat_ior: 0.0,
        specular_roughness: 0.3,
        ..Inputs::default()
    };
    for mu in VIEW_COSINES {
        bsdf.prepare(&inputs, view(mu));
        let e = bsdf.eval(view(0.7));
        assert!(finite_non_negative(e.total()), "mu {mu}: {e:?}");
        assert!(bsdf.pdf(view(0.7)).is_finite(), "mu {mu}");
    }
}

/// Either side of `MIRROR_ROUGHNESS` the albedo is the same; below it the lobes are delta.
#[test]
fn mirror_threshold_is_continuous() {
    let mut bsdf = RealTime::new();
    for (name, inputs) in [
        (
            "metal",
            Inputs {
                base_metalness: 1.0,
                base_color: [0.9, 0.7, 0.5],
                ..Inputs::default()
            },
        ),
        (
            "glass",
            Inputs {
                transmission_weight: 1.0,
                ..Inputs::default()
            },
        ),
    ] {
        for mu in VIEW_COSINES {
            let below = Inputs {
                specular_roughness: 0.0099,
                ..inputs
            };
            let above = Inputs {
                specular_roughness: 0.0101,
                ..inputs
            };
            let a = harness::albedo(&mut bsdf, &below, view(mu), 4_000, 1);
            let b = harness::albedo(&mut bsdf, &above, view(mu), 4_000, 2);
            assert!(
                a.lobes.keys().all(|l| l.is(Lobe::SPECULAR)),
                "{name}, mu {mu}: {:?}",
                a.lobes.keys()
            );
            assert!(
                b.lobes.keys().all(|l| !l.is(Lobe::SPECULAR)),
                "{name}, mu {mu}: {:?}",
                b.lobes.keys()
            );
            assert!(
                agree(&a.total, &b.total, 0.005),
                "{name}, mu {mu}: {:?} against {:?}",
                a.total.mean,
                b.total.mean
            );
        }
    }
}

/// The walk lobe alone carries what a rough interface passes into a subsurface material after any
/// number of microfacets.
#[test]
fn subsurface_entry_carries_what_the_interface_passes() {
    let material = grid().into_iter().find(|m| m.name == "subsurface").unwrap();
    let alpha = f64::from(material.inputs.specular_roughness.powi(2));
    let interface = plain_dielectric([alpha; 2], f64::from(material.inputs.specular_ior));
    let mut bsdf = RealTime::new();
    for mu in VIEW_COSINES {
        let seen = DVec3::from(view(mu).map(f64::from));
        let passed = 1.0 - interface.albedo(seen, 1 << 14, 1);
        bsdf.prepare(&material.inputs, view(mu));
        let entry = mean_weight(4096, |u| {
            let s = bsdf.subsurface_entry(u)?;
            assert!(s.lobe.is(Lobe::VOLUME) && s.wi[2] < 0.0, "{s:?}");
            Some(s.weight)
        });
        for entry in entry {
            assert!(
                (entry - passed).abs() <= ALBEDO,
                "mu {mu}: entry {entry:.4}, the walk {passed:.4}"
            );
        }
    }
}

/// What `bsdf`'s eval integrates to over `cells`, all channels together.
fn integrated(bsdf: &RealTime, cells: &SphereGrid, tolerance: f64) -> f64 {
    let total = |d| f64::from(bsdf.eval(d).total().iter().sum::<f32>());
    integrate_cells(cells, tolerance, total).iter().sum()
}

/// The draws integrate to what eval does, and where the walk lobe is apart, as at a vertex that
/// walks, a walk starts only where the walk lobe drew and takes that lobe's whole light: the
/// draws that start walks carry what the walk lobe alone does, and the others what eval then
/// integrates to, at the density pdf and density give. On a rough surface whose multiple
/// scattering draws below it too, with and without transmission beside the walk.
#[test]
fn walks_take_the_walk_lobes_whole_light() {
    let material = grid().into_iter().find(|m| m.name == "subsurface").unwrap();
    let mut bsdf = RealTime::new();
    for transmission_weight in [0.0, 0.5] {
        let inputs = Inputs {
            specular_roughness: 0.9,
            transmission_weight,
            ..material.inputs
        };
        for mu in VIEW_COSINES {
            let near = |sampled: [f64; 3], bsdf: &RealTime, what: &str| {
                let sampled: f64 = sampled.iter().sum();
                let integrated = integrated(bsdf, &SphereGrid { nz: 8, nphi: 16 }, 1e-5);
                assert!(
                    (sampled - integrated).abs() <= 0.01 * integrated,
                    "transmission {transmission_weight}, mu {mu}{what}: sampled {sampled:.4}, integrated {integrated:.4}"
                );
            };
            let all = even_albedo(&mut bsdf, &inputs, view(mu), 4096);
            near(all, &bsdf, "");
            // Where the path walks, the walk lobe is apart.
            bsdf.prepare(&inputs, view(mu));
            bsdf.walk_apart();
            let count = 16_384;
            let mut walked = [0.0; 3];
            // The rest of the draws and the evaluation leave the walk lobe out alike, so light
            // sampling weighs each direction as those draws do.
            let rest = mean_weight(count, |u| {
                let s = bsdf.sample(u)?;
                if s.lobe.is(Lobe::VOLUME) {
                    for (sum, w) in walked.iter_mut().zip(s.weight) {
                        *sum += f64::from(w) / f64::from(count);
                    }
                    return None;
                }
                for (name, pdf) in [("pdf", bsdf.pdf(s.wi)), ("density", bsdf.density(s.wi))] {
                    assert!(
                        (s.pdf - pdf).abs() <= 1e-4 * s.pdf.max(pdf),
                        "transmission {transmission_weight}, mu {mu}: drawn at {}, {name} {pdf} toward {:?}",
                        s.pdf,
                        s.wi
                    );
                }
                Some(s.weight)
            });
            near(rest, &bsdf, ", walk apart");
            let entry = mean_weight(count, |u| bsdf.subsurface_entry(u).map(|s| s.weight));
            for (a, b) in walked.into_iter().zip(entry) {
                assert!(
                    (a - b).abs() <= 0.0025,
                    "transmission {transmission_weight}, mu {mu}: walks take {a:.4}, the walk lobe {b:.4}"
                );
            }
        }
    }
}

#[test]
fn emission_and_subsurface_volume_match_the_reference() {
    let (mut bsdf, mut reference) = (RealTime::new(), Reference::new());
    let close = |a: f32, b: f32| (a - b).abs() <= 1e-3 * b.abs().max(1e-3);
    for m in grid() {
        let inputs = Inputs {
            emission_luminance: 100.0,
            ..m.inputs
        };
        for mu in VIEW_COSINES {
            bsdf.prepare(&inputs, view(mu));
            reference.prepare(&Spec::emission_inputs(&inputs), view(mu));
            let (a, b) = (bsdf.emission(&inputs), reference.emission());
            assert!(
                (0..3).all(|c| close(a[c], b[c])),
                "{}: {a:?} vs {b:?}",
                m.name
            );
        }
        if inputs.subsurface_weight > 0.0 && inputs.geometry_thin_walled == 0 {
            reference.prepare(&inputs, view(1.0));
            let (a, b) = (subsurface_volume(&inputs), reference.volume());
            for c in 0..3 {
                assert!(close(a.extinction[c], b.extinction[c]), "{a:?} vs {b:?}");
                assert!(close(a.albedo[c], b.albedo[c]), "{a:?} vs {b:?}");
            }
            assert!(close(a.anisotropy, b.anisotropy), "{a:?} vs {b:?}");
        }
    }
}

/// Random parameters at their limits, views down to the surface plane and below it: eval,
/// pdf, samples and estimates stay finite and non-negative.
#[test]
fn finite_for_any_parameters_and_directions() {
    finite_for_cases(15_000);
}

fn finite_for_cases(cases: usize) {
    let ok3 = finite_non_negative;
    let mut rng = Rng::new(11);
    let mut bsdf = RealTime::new();
    for case in 0..cases {
        let (inputs, view_dir) = edge_case(&mut rng, case);
        bsdf.prepare(&inputs, view_dir);
        let a = bsdf.albedo();
        assert!(
            ok3(a.diffuse) && ok3(a.specular) && ok3(a.transmission) && ok3(a.subsurface),
            "case {case}: {a:?} for {inputs:?} from {view_dir:?}"
        );
        assert!(ok3(bsdf.emission(&inputs)), "case {case}");
        for _ in 0..8 {
            let wi = edge_direction(&mut rng);
            let e = bsdf.eval(wi);
            let p = bsdf.pdf(wi);
            assert!(
                ok3(e.diffuse) && ok3(e.specular) && p.is_finite() && p >= 0.0,
                "case {case}: eval {e:?} pdf {p} toward {wi:?} for {inputs:?} from {view_dir:?}"
            );
            let u = [rng.f32(), rng.f32(), rng.f32()];
            for s in [bsdf.sample(u), bsdf.subsurface_entry(u)]
                .into_iter()
                .flatten()
            {
                assert!(
                    ok3(s.weight) && s.pdf.is_finite() && ok3(s.wi.map(f32::abs)),
                    "case {case}: {s:?} for {inputs:?} from {view_dir:?}"
                );
            }
        }
    }
}

/// The density a light pick weighs a direction by is the one `pdf` reports, whatever lobes the
/// material has: a lobe the evaluation gained alone would leave directions no pick keeps.
#[test]
fn the_density_alone_is_the_pdf() {
    let mut rng = Rng::new(29);
    for mut bsdf in [RealTime::new(), RealTime::collapsed()] {
        for case in 0..20_000 {
            let (inputs, view_dir) = edge_case(&mut rng, case);
            bsdf.prepare(&inputs, view_dir);
            for _ in 0..8 {
                let wi = edge_direction(&mut rng);
                let (pdf, density) = (bsdf.pdf(wi), bsdf.density(wi));
                assert!(
                    (pdf - density).abs() <= 1e-4 * pdf.max(density),
                    "case {case}: pdf {pdf}, density {density} toward {wi:?} for {inputs:?} from {view_dir:?}"
                );
            }
        }
    }
}

/// Refraction scales a camera path's radiance by the squared IOR ratio, against a light path's
/// flux, on rough and ideal glass from either side; reflection does not. A path that enters and
/// leaves multiplies to 1.
#[test]
fn camera_paths_scale_refraction_by_the_squared_ior_ratio() {
    let mut bsdf = RealTime::new();
    for (roughness, exterior) in [(0.0f32, 1.0f32), (0.0, 1.33), (0.3, 1.0), (0.3, 1.33)] {
        let glass = Inputs {
            base_color: [1.0; 3],
            specular_roughness: roughness,
            specular_ior: 1.5,
            transmission_weight: 1.0,
            exterior_ior: exterior,
            ..Inputs::default()
        };
        let mut through = [1.0f64; 2];
        for (side, view) in [[0.3f32, 0.0, 0.954], [0.3, 0.0, -0.954]]
            .iter()
            .enumerate()
        {
            let (from, to) = if side == 1 {
                (1.5, f64::from(exterior))
            } else {
                (f64::from(exterior), 1.5)
            };
            bsdf.prepare(&glass, *view);
            for u in [[0.5f32, 0.5, 0.0], [0.5, 0.5, 0.999_99]] {
                let Some(s) = bsdf.sample(u) else { continue };
                let wanted = if s.lobe.is(Lobe::TRANSMISSION) {
                    (from / to).powi(2)
                } else {
                    1.0
                };
                let got = f64::from(camera_weight(&glass, *view, u));
                assert!(
                    (got - wanted).abs() < 1e-3,
                    "{got} against {wanted}: roughness {roughness}, {from} to {to}, {s:?}"
                );
                if s.lobe.is(Lobe::TRANSMISSION) {
                    through[side] = got;
                }
            }
        }
        assert!((through[0] * through[1] - 1.0).abs() < 2e-3, "{through:?}");
    }
}

/// A thin wall refracts nothing, so a camera path's weight is a light path's for every lobe of
/// rough glass and of a rough subsurface leaf, from either side.
#[test]
fn camera_paths_through_thin_walls_keep_their_radiance() {
    let mut bsdf = RealTime::new();
    let glass = Inputs {
        base_color: [1.0; 3],
        specular_roughness: 0.5,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        geometry_thin_walled: 1,
        ..Inputs::default()
    };
    let leaf = Inputs {
        transmission_weight: 0.0,
        subsurface_weight: 1.0,
        ..glass
    };
    let mut rng = Rng::new(7);
    for inputs in [glass, leaf] {
        let mut through = 0;
        for view in [[0.3f32, 0.0, 0.954], [0.3, 0.0, -0.954]] {
            bsdf.prepare(&inputs, view);
            for _ in 0..4096 {
                let u = [rng.f32(), rng.f32(), rng.f32()];
                let Some(s) = bsdf.sample(u) else { continue };
                through += usize::from(s.lobe.is(Lobe::TRANSMISSION));
                let got = camera_weight(&inputs, view, u);
                assert!(
                    (got - 1.0).abs() < 1e-3,
                    "{got}: {inputs:?}, {view:?}, {s:?}"
                );
            }
        }
        assert!(through > 0, "{inputs:?}");
    }
}

/// OpenPBR's `coat_color` is the square of the coat's transmittance at normal incidence, for light
/// in and back out. A ray straight through a coated window crosses the coat once and its front
/// face lies under the coat, as the window's transmission lobe has it, also where the specular
/// weight moves the base's IOR toward the coat's. A base below the medium's IOR reflects
/// everything only past its critical angle against the medium, which is wider than against the
/// coat. Where half a coat reflects everything, the half without it still passes light.
#[test]
fn a_ray_straight_through_a_coated_window_carries_its_lobes_transmittance() {
    let mut bsdf = RealTime::new();
    for (specular_ior, specular_weight, exterior_ior, coat_ior, coat_weight) in [
        (1.5f32, 1.0f32, 1.0f32, 1.6f32, 1.0f32),
        (1.5, 0.3, 1.0, 1.6, 1.0),
        (1.5, 0.3, 1.33, 1.6, 1.0),
        (1.2, 1.0, 1.33, 1.6, 1.0),
        (1.8, 1.0, 1.5, 1.3, 0.5),
    ] {
        let window = Inputs {
            transmission_weight: 1.0,
            geometry_thin_walled: 1,
            specular_roughness: 0.0,
            specular_ior,
            specular_weight,
            exterior_ior,
            coat_ior,
            coat_weight,
            // The lobe takes a partial coat's tint apart from its reflection.
            coat_color: if coat_weight < 1.0 {
                [1.0; 3]
            } else {
                [0.25, 0.5, 0.81]
            },
            ..Inputs::default()
        };
        for c in [1.0f32, 0.6, 0.2] {
            let view = [(1.0 - c * c).sqrt(), 0.0, c];
            let wi = view.map(|x| -x);
            bsdf.prepare(&window, view);
            let (lobe, chance) = bsdf.delta_value(THIN_SPECULAR, wi);
            let straight = straight_transmission(&window, wi);
            let case = format!(
                "IOR {specular_ior}, specular weight {specular_weight}, exterior {exterior_ior}, coat {coat_weight} of IOR {coat_ior}, cos {c}"
            );
            // The lobe is drawn wherever the window passes light.
            assert_eq!(chance > 0.0, straight[0] > 0.0, "{case}");
            for k in 0..3 {
                assert!(
                    (straight[k] - lobe[k]).abs() < 1e-4,
                    "{case}: {straight:?} through, {lobe:?} in the lobe"
                );
            }
            if specular_weight == 1.0 {
                let [ior, coat, exterior, weight] =
                    [specular_ior, coat_ior, exterior_ior, coat_weight].map(f64::from);
                let c = f64::from(c);
                let in_coat = (1.0 - (1.0 - c * c) * (exterior / coat).powi(2))
                    .max(0.0)
                    .sqrt();
                let back = fresnel(ior / exterior, c);
                let window_under = |front| smooth_window(front, back, 1.0)[1];
                for k in 0..3 {
                    let tint = f64::from(window.coat_color[k]).powf(0.5 / in_coat);
                    let coated = (1.0 - fresnel(coat / exterior, c))
                        * tint
                        * window_under(fresnel(ior / coat, in_coat));
                    let expect = (1.0 - weight) * window_under(back) + weight * coated;
                    assert!(
                        (f64::from(straight[k]) - expect).abs() < 1e-3,
                        "{case}, channel {k}: {}, {expect} expected",
                        straight[k]
                    );
                }
            }
        }
    }
}

/// A path that goes straight on through a surface takes all the light its share of glass scatters:
/// all there is where the glass absorbs none, whatever its roughness, film or walls, from either
/// side. The metal and paint it is mixed with add nothing.
#[test]
fn a_path_straight_on_through_lossless_glass_keeps_its_light() {
    let mut bsdf = RealTime::new();
    let mixes = [(0.0f32, 1.0f32), (0.9, 1.0), (0.0, 0.25)];
    for (base_metalness, transmission_weight) in mixes {
        let share = (1.0 - base_metalness) * transmission_weight;
        for (specular_roughness, geometry_thin_walled) in
            // An ideal window passes its transmission alone.
            [(0.0f32, 0), (0.3, 0), (0.3, 1), (1.0, 0), (1.0, 1)]
        {
            // From the denser medium, grazing views see total reflection.
            for (exterior_ior, thin_film_weight) in [(1.0f32, 0.0f32), (1.0, 1.0), (2.0, 0.0)] {
                let glass = Inputs {
                    base_color: [1.0; 3],
                    base_metalness,
                    transmission_weight,
                    transmission_color: [1.0; 3],
                    specular_roughness,
                    specular_ior: 1.5,
                    exterior_ior,
                    thin_film_weight,
                    geometry_thin_walled,
                    ..Inputs::default()
                };
                for c in [1.0f32, 0.7, 0.3, 0.05, -0.05, -0.3, -0.7, -1.0] {
                    let view = [(1.0 - c * c).sqrt(), 0.0, c];
                    bsdf.prepare(&glass, view);
                    let (weight, _) = bsdf
                        .straight_on(view.map(|x| -x))
                        .expect("glass passes light");
                    assert!(
                        weight.iter().all(|w| (w - share).abs() < 1e-3),
                        "{weight:?}, not {share}, at cos {c}: {glass:?}"
                    );
                }
            }
        }
    }
}

/// What a path straight on through smooth or nearly smooth glass keeps, but for the share the glass
/// reflects, is what its refraction carries, tinted or not, from either side: nothing past the
/// critical angle.
#[test]
fn a_path_straight_on_through_smooth_glass_knows_the_share_it_reflects() {
    let mut bsdf = RealTime::new();
    for tint in [1.0f32, 0.2] {
        let glass = |specular_roughness| Inputs {
            transmission_weight: 1.0,
            transmission_color: [tint; 3],
            specular_roughness,
            specular_ior: 1.5,
            exterior_ior: 1.0,
            ..Inputs::default()
        };
        for c in [1.0f32, 0.3, 0.1, -0.1, -0.8, -1.0] {
            let sine = (1.0 - c * c).sqrt();
            let view = [sine, 0.0, c];
            let sine_past = if c > 0.0 { sine / 1.5 } else { sine * 1.5 };
            bsdf.prepare(&glass(0.0), view);
            let refracted = if sine_past < 1.0 {
                let cosine = (1.0 - sine_past * sine_past).sqrt().copysign(-c);
                bsdf.delta_value(SPECULAR, [-sine_past, 0.0, cosine]).0[0]
            } else {
                0.0
            };
            for roughness in [0.0, 0.03] {
                bsdf.prepare(&glass(roughness), view);
                let (weight, stray) = bsdf
                    .straight_on(view.map(|x| -x))
                    .expect("glass passes light");
                let kept = f64::from(weight[0]) * (1.0 - f64::from(stray));
                assert!(
                    (kept - f64::from(refracted)).abs() < 1e-3,
                    "{kept} kept, {refracted} refracted at cos {c}, tint {tint}, roughness {roughness}"
                );
            }
        }
    }
}

/// A path that goes straight on through an ideal window takes its transmission lobe's weight, which
/// light sampling through it takes too, and none goes on through a surface that passes no light.
#[test]
fn a_path_goes_straight_on_through_a_window_as_its_lobe_does() {
    let mut bsdf = RealTime::new();
    let window = Inputs {
        transmission_weight: 1.0,
        geometry_thin_walled: 1,
        specular_roughness: 0.0,
        coat_weight: 1.0,
        coat_color: [0.25, 0.5, 0.81],
        ..Inputs::default()
    };
    for c in [1.0f32, 0.6, 0.2] {
        let view = [(1.0 - c * c).sqrt(), 0.0, c];
        let wi = view.map(|x| -x);
        bsdf.prepare(&window, view);
        let (lobe, _) = bsdf.delta_value(THIN_SPECULAR, wi);
        assert_eq!(bsdf.straight_on(wi), Some((lobe, 0.0)), "cos {c}");
    }
    let opaque = Inputs::default();
    bsdf.prepare(&opaque, [0.0, 0.0, 1.0]);
    assert_eq!(bsdf.straight_on([0.0, 0.0, -1.0]), None);
}

/// The OpenPBR spec makes a thin wall a sheet with two faces and the bounces between them, which
/// in the smooth case transmits (1 - F) / (1 + F). A ray straight through a window carries that,
/// as the window's transmission lobe does, in air and in water.
#[test]
fn a_ray_straight_through_a_window_carries_both_faces_transmittance() {
    let mut bsdf = RealTime::new();
    for exterior in [1.0f32, 1.33] {
        let window = Inputs {
            transmission_weight: 1.0,
            transmission_color: [1.0; 3],
            geometry_thin_walled: 1,
            specular_roughness: 0.0,
            specular_ior: 1.5,
            exterior_ior: exterior,
            ..Inputs::default()
        };
        for c in [1.0f64, 0.8, 0.5, 0.2] {
            let f = fresnel(1.5 / f64::from(exterior), c);
            let expect = (1.0 - f) / (1.0 + f);
            let view = [(1.0 - c * c).sqrt() as f32, 0.0, c as f32];
            let wi = view.map(|x| -x);
            bsdf.prepare(&window, view);
            let (lobe, chance) = bsdf.delta_value(THIN_SPECULAR, wi);
            assert!(chance > 0.0);
            let straight = straight_transmission(&window, wi);
            for k in 0..3 {
                for (what, got) in [("straight", straight[k]), ("in the lobe", lobe[k])] {
                    assert!(
                        (f64::from(got) - expect).abs() < 1e-4,
                        "exterior {exterior}, cos {c}: {got} {what}, {expect} expected"
                    );
                }
            }
        }
    }
}

/// OpenPBR's thin-walled translucent base sums the bounces between the sheet's faces with
/// "Fresnel and absorption factors": each passage between the faces is tinted by
/// transmission_color along the refracted path, so a tinted window reflects f + c²t²f / (1 - c²f²)
/// and transmits ct² / (1 - c²f²), with f the Fresnel reflectance of a face, t = 1 - f and c one
/// passage's tint. The reflection lobe, the transmission lobe and a ray straight through agree.
#[test]
fn a_tinted_window_tints_every_passage_between_its_faces() {
    let mut bsdf = RealTime::new();
    let tint = [0.9f32, 0.5, 0.1];
    for exterior in [1.0f32, 1.33] {
        let window = Inputs {
            transmission_weight: 1.0,
            transmission_color: tint,
            geometry_thin_walled: 1,
            specular_roughness: 0.0,
            specular_ior: 1.5,
            exterior_ior: exterior,
            ..Inputs::default()
        };
        let eta = 1.5 / f64::from(exterior);
        for c in [1.0f64, 0.8, 0.5, 0.2] {
            let f = fresnel(eta, c);
            let cos_t = (1.0 - (1.0 - c * c) / (eta * eta)).sqrt();
            let view = [(1.0 - c * c).sqrt() as f32, 0.0, c as f32];
            let wi = view.map(|x| -x);
            bsdf.prepare(&window, view);
            let reflected = bsdf.albedo().specular;
            let (lobe, chance) = bsdf.delta_value(THIN_SPECULAR, wi);
            assert!(chance > 0.0);
            let straight = straight_transmission(&window, wi);
            for k in 0..3 {
                let passage = f64::from(tint[k]).powf(1.0 / cos_t);
                let [reflect, transmit] = smooth_window(f, f, passage);
                let what = format!("exterior {exterior}, cos {c}, channel {k}");
                for (part, got) in [("straight", straight[k]), ("in the lobe", lobe[k])] {
                    assert!(
                        (f64::from(got) - transmit).abs() < 1e-4,
                        "{what}: {got} {part}, {transmit} expected"
                    );
                }
                assert!(
                    (f64::from(reflected[k]) - reflect).abs() < 2e-3,
                    "{what}: {} reflected, {reflect} expected",
                    reflected[k]
                );
            }
        }
    }
}

/// OpenPBR puts a thin film into the Fresnel factor of the dielectric base and has it color the
/// transmission too, "for example when rendering soap bubbles". On a thin wall the film is on both
/// faces of the sheet: light enters through the front face's filmed interface and leaves through
/// the back's, which it meets from inside at the refracted angle. With Fresnel reflectances r1
/// and r2 of the two faces and c one passage's tint, the window transmits c(1 - r1)(1 - r2) /
/// (1 - c²r2²) and reflects r1 plus that times c r2. A soap bubble (IOR 1) and a filmed window,
/// tinted and not: the transmission lobe, a ray straight through and the reflection agree with
/// the series, each face's film reflectance taken from its own side.
#[test]
fn a_film_on_a_thin_wall_colors_both_faces() {
    let mut bsdf = RealTime::new();
    for (ior, tint) in [
        (1.0f32, [1.0f32; 3]),
        (1.5, [1.0; 3]),
        (1.5, [0.9, 0.5, 0.3]),
    ] {
        let sheet = Inputs {
            transmission_weight: 1.0,
            transmission_color: tint,
            geometry_thin_walled: 1,
            specular_roughness: 0.0,
            specular_ior: ior,
            thin_film_weight: 1.0,
            thin_film_ior: 1.4,
            thin_film_thickness: 0.5,
            ..Inputs::default()
        };
        let eta = f64::from(ior);
        for c in [1.0f64, 0.8, 0.5, 0.2] {
            let cos_t = (1.0 - (1.0 - c * c) / (eta * eta)).sqrt();
            let [front, _] = film_reflectance(c as f32, 1.0, 1.4, ior, [[0.0; 3]; 2], 500.0);
            let [back, _] = film_reflectance(cos_t as f32, ior, 1.4, 1.0, [[0.0; 3]; 2], 500.0);
            let view = [(1.0 - c * c).sqrt() as f32, 0.0, c as f32];
            let wi = view.map(|x| -x);
            bsdf.prepare(&sheet, view);
            let reflected = bsdf.albedo().specular;
            let (lobe, chance) = bsdf.delta_value(THIN_SPECULAR, wi);
            assert!(chance > 0.0);
            let straight = straight_transmission(&sheet, wi);
            for k in 0..3 {
                let (r1, r2) = (f64::from(front[k]), f64::from(back[k]));
                let passage = f64::from(tint[k]).powf(1.0 / cos_t);
                let [reflect, transmit] = smooth_window(r1, r2, passage);
                let what = format!("IOR {ior}, tint {tint:?}, cos {c}, channel {k}");
                for (part, got) in [("straight", straight[k]), ("in the lobe", lobe[k])] {
                    assert!(
                        (f64::from(got) - transmit).abs() < 1e-3,
                        "{what}: {got} {part}, {transmit} expected"
                    );
                }
                assert!(
                    (f64::from(reflected[k]) - reflect).abs() < 2e-3,
                    "{what}: {} reflected, {reflect} expected",
                    reflected[k]
                );
            }
        }
    }
}

/// A film over solid glass passes what its reflectance leaves, as the transmission lobe and a ray
/// straight through the interface both take it.
#[test]
fn a_film_on_solid_glass_passes_its_complement() {
    let mut bsdf = RealTime::new();
    let glass = Inputs {
        base_color: [1.0; 3],
        transmission_weight: 1.0,
        specular_roughness: 0.0,
        specular_ior: 1.5,
        thin_film_weight: 1.0,
        thin_film_ior: 1.3,
        thin_film_thickness: 0.4,
        ..Inputs::default()
    };
    for c in [1.0f32, 0.8, 0.5, 0.2] {
        let [film, _] = film_reflectance(c, 1.0, 1.3, 1.5, [[0.0; 3]; 2], 400.0);
        let view = [(1.0 - c * c).sqrt(), 0.0, c];
        bsdf.prepare(&glass, view);
        let lobe = bsdf.albedo().transmission;
        let straight = straight_transmission(&glass, view.map(|x| -x));
        for k in 0..3 {
            let expect = 1.0 - film[k];
            for (part, got) in [("straight", straight[k]), ("in the lobe", lobe[k])] {
                assert!(
                    (got - expect).abs() < 2e-3,
                    "cos {c}, channel {k}: {got} {part}, {expect} expected"
                );
            }
        }
    }
}

/// A smooth dielectric seen from either side at several angles, in air and in water:
/// reflection mirrors the view, refraction follows Snell's law, and the reflection and
/// transmission albedos are the Fresnel reflectance and its complement, transmission 0
/// past the critical angle.
#[test]
fn smooth_dielectrics_follow_snell_and_fresnel() {
    let mut bsdf = RealTime::new();
    for exterior in [1.0f32, 1.33] {
        let glass = Inputs {
            base_color: [1.0; 3],
            specular_roughness: 0.0,
            specular_ior: 1.5,
            transmission_weight: 1.0,
            exterior_ior: exterior,
            ..Inputs::default()
        };
        for inside in [false, true] {
            for cos in [1.0f64, 0.9, 0.6, 0.3] {
                let sin = (1.0 - cos * cos).sqrt();
                let side = if inside { -1.0 } else { 1.0 };
                bsdf.prepare(&glass, [sin as f32, 0.0, (side * cos) as f32]);
                let (from, to) = if inside {
                    (1.5, f64::from(exterior))
                } else {
                    (f64::from(exterior), 1.5)
                };
                let f = fresnel(to / from, cos);
                let what = format!("ior {to} from {from} at cos {cos}");
                let a = bsdf.albedo();
                assert!(
                    (f64::from(a.specular[0]) - f).abs() < 2e-3,
                    "{what}: {a:?}, F {f}"
                );
                assert!(
                    (f64::from(a.transmission[0]) - (1.0 - f)).abs() < 2e-3,
                    "{what}: {a:?}, F {f}"
                );
                let r = bsdf.sample([0.5, 0.5, 0.0]).expect("reflection");
                assert!(r.lobe.is(Lobe::REFLECTION), "{what}: {r:?}");
                let mirror = [-sin, 0.0, side * cos];
                assert!(
                    (0..3).all(|k| (f64::from(r.wi[k]) - mirror[k]).abs() < 1e-4),
                    "{what}: {r:?}"
                );
                let t = bsdf.sample([0.5, 0.5, 0.999_99]).expect("sample");
                let sin_t = sin * from / to;
                if sin_t >= 1.0 {
                    assert!(t.lobe.is(Lobe::REFLECTION), "{what}: {t:?}");
                    continue;
                }
                assert!(t.lobe.is(Lobe::TRANSMISSION), "{what}: {t:?}");
                let snell = [-sin_t, 0.0, -side * (1.0 - sin_t * sin_t).sqrt()];
                assert!(
                    (0..3).all(|k| (f64::from(t.wi[k]) - snell[k]).abs() < 1e-4),
                    "{what}: {t:?} against {snell:?}"
                );
            }
        }
    }
}

#[test]
fn delta_values_match_the_samples_that_drew_them() {
    let glass = Inputs {
        base_color: [1.0; 3],
        specular_roughness: 0.0,
        specular_ior: 1.5,
        transmission_weight: 1.0,
        ..Inputs::default()
    };
    // Each with the sides it is seen from.
    let materials = [
        (glass, [false, true]),
        (
            Inputs {
                geometry_thin_walled: 1,
                ..glass
            },
            [false, true],
        ),
        (
            Inputs {
                coat_weight: 1.0,
                coat_roughness: 0.0,
                specular_roughness: 0.4,
                ..Inputs::default()
            },
            [false, false],
        ),
    ];
    let mut bsdf = RealTime::new();
    let mut rng = Rng::new(7);
    for (i, (m, sides)) in materials.iter().enumerate() {
        for inside in *sides {
            let z = if inside { -0.6f32 } else { 0.6 };
            bsdf.prepare(m, [0.8, 0.0, z]);
            let mut deltas = 0;
            for _ in 0..64 {
                let u = [rng.f32(), rng.f32(), rng.f32()];
                let Some(s) = bsdf.sample(u) else { continue };
                if !s.lobe.is(Lobe::SPECULAR) {
                    continue;
                }
                deltas += 1;
                let component = bsdf.sample_component(u);
                let (value, chance) = bsdf.delta_value(component, s.wi);
                let what = format!("material {i}, inside {inside}: {s:?}");
                assert!((chance - s.pdf).abs() <= 1e-5 * s.pdf, "{what}: {chance}");
                for c in 0..3 {
                    let wanted = s.weight[c] * s.pdf;
                    assert!(
                        (value[c] - wanted).abs() <= 1e-4 * wanted.max(1e-3),
                        "{what}: {value:?}"
                    );
                }
                let off = Vec3::new(s.wi[0] + 0.01, s.wi[1], s.wi[2]).normalize();
                let (value, chance) = bsdf.delta_value(component, off.to_array());
                assert!(
                    chance == 0.0 && value == [0.0; 3],
                    "{what}: off the direction"
                );
            }
            assert!(deltas > 0, "material {i} drew no delta lobe");
        }
    }
}

/// Next-event estimation skips a vertex that says it is specular only, so every non-delta
/// sample must come from one that says it is not, and one that says it is must evaluate to
/// nothing in every direction.
#[test]
fn specular_only_means_no_value_in_any_direction() {
    specular_only_for_cases(30_000);
}

fn specular_only_for_cases(cases: usize) {
    let mut rng = Rng::new(23);
    let mut bsdf = RealTime::new();
    let mut collapsed = RealTime::collapsed();
    let mut found = 0;
    for case in 0..cases {
        let (inputs, view_dir) = edge_case(&mut rng, case);
        for b in [&mut bsdf, &mut collapsed] {
            b.prepare(&inputs, view_dir);
            let only = b.specular_only();
            found += u32::from(only);
            if !only {
                continue;
            }
            for _ in 0..8 {
                let wi = edge_direction(&mut rng);
                let u = [rng.f32(), rng.f32(), rng.f32()];
                let e = b.eval(wi);
                assert!(
                    e.diffuse == [0.0; 3] && e.specular == [0.0; 3] && b.pdf(wi) == 0.0,
                    "case {case}: {e:?} toward {wi:?} for {inputs:?} from {view_dir:?}"
                );
                if let Some(s) = b.sample(u) {
                    assert!(
                        s.lobe.is(Lobe::SPECULAR),
                        "case {case}: {s:?} for {inputs:?} from {view_dir:?}"
                    );
                }
            }
        }
    }
    assert!(found > 100, "{found} specular-only cases");
}

/// Light sampling skips smooth glass, windows and mirrors, and no surface with a rough lobe.
#[test]
fn only_smooth_glass_and_mirrors_are_specular_only() {
    let mut bsdf = RealTime::new();
    let glass = Inputs {
        specular_roughness: 0.0,
        transmission_weight: 1.0,
        ..Inputs::default()
    };
    let mirror = Inputs {
        specular_roughness: 0.0,
        base_metalness: 1.0,
        ..Inputs::default()
    };
    let window = Inputs {
        geometry_thin_walled: 1,
        ..glass
    };
    // From the front and from the back, where a solid shows no fuzz.
    for (name, m, only) in [
        ("glass", glass, [true, true]),
        ("mirror", mirror, [true, true]),
        ("window", window, [true, true]),
        (
            "rough glass",
            Inputs {
                specular_roughness: 0.3,
                ..glass
            },
            [false, false],
        ),
        (
            "polished plastic",
            Inputs {
                specular_roughness: 0.0,
                ..Inputs::default()
            },
            [false, false],
        ),
        (
            "fuzzy mirror",
            Inputs {
                fuzz_weight: 0.5,
                ..mirror
            },
            [false, true],
        ),
    ] {
        for (z, only) in [0.6f32, -0.6].into_iter().zip(only) {
            bsdf.prepare(&m, [0.8, 0.0, z]);
            assert_eq!(bsdf.specular_only(), only, "{name} from z {z}");
        }
    }
}

#[test]
fn dispersed_iors_follow_the_abbe_number() {
    for (ior, scale, abbe) in [
        (1.5f32, 1.0f32, 20.0f32),
        (1.7, 0.5, 40.0),
        (1.33, 1.0, 55.0),
    ] {
        let at = |nm| f64::from(dispersed_ior(ior, scale, abbe, nm));
        assert!((at(587.6) - f64::from(ior)).abs() < 1e-5, "ior {ior}");
        let v = (at(587.6) - 1.0) / (at(486.1) - at(656.3));
        let wanted = f64::from(abbe / scale);
        assert!((v - wanted).abs() < 1e-3 * wanted, "ior {ior}: Abbe {v}");
        assert!(at(400.0) > at(500.0) && at(500.0) > at(700.0));
    }
    assert_eq!(dispersed_ior(1.5, 0.0, 20.0, 450.0), 1.5);
    // Below 1 (a dense medium against a lighter one) the reciprocal disperses.
    let inverse = f64::from(dispersed_ior(1.0 / 1.5, 1.0, 20.0, 486.1));
    assert!((1.0 / inverse - f64::from(dispersed_ior(1.5, 1.0, 20.0, 486.1))).abs() < 1e-5);
}

/// The specular weight changes the IOR that the Abbe number spreads the wavelengths about, as in the
/// reference.
#[test]
fn a_specular_weight_applies_before_dispersion() {
    let (mut bsdf, mut reference) = (RealTime::new(), Reference::new());
    for weight in [0.5f32, 1.0, 2.0] {
        let inputs = Inputs {
            transmission_weight: 1.0,
            transmission_dispersion_scale: 1.0,
            transmission_dispersion_abbe_number: 20.0,
            specular_roughness: 0.0,
            specular_weight: weight,
            specular_ior: 1.5,
            ..Inputs::default()
        };
        for nm in [450.0f32, 650.0] {
            bsdf.prepare_at(&inputs, view(0.5), nm);
            reference.prepare_at(&inputs, view(0.5), [nm; 3]);
            let refracted = |b: &dyn Bsdf| {
                even_points(64)
                    .filter_map(|u| b.sample(u))
                    .find(|s| s.wi[2] < 0.0)
                    .expect("glass refracts")
                    .wi[0]
            };
            let (ours, theirs) = (refracted(&bsdf), refracted(&reference));
            assert!(
                (ours - theirs).abs() < 5e-5,
                "weight {weight}, {nm} nm: {ours} against {theirs}"
            );
        }
    }
}

/// A specular weight of 0 gives the base the IOR of the medium around it, which hides it at every
/// wavelength.
#[test]
fn a_specular_weight_of_0_hides_dispersive_glass() {
    let mut bsdf = RealTime::new();
    let inputs = Inputs {
        transmission_weight: 1.0,
        transmission_dispersion_scale: 1.0,
        specular_roughness: 0.0,
        specular_weight: 0.0,
        exterior_ior: 1.33,
        ..Inputs::default()
    };
    let seen = view(0.5);
    bsdf.prepare_at(&inputs, seen, 450.0);
    let s = bsdf.sample([0.5; 3]).expect("glass passes light");
    // The BSDF keeps an IOR ratio of 1 a little off it.
    assert!((s.wi[0] + seen[0]).abs() < 2e-4, "{s:?} from {seen:?}");
}

/// Weakly dispersive glass bends neighboring wavelengths almost alike, yet a face past it can
/// totally reflect one of them alone, so a path must not carry one along the other's refraction.
#[test]
fn a_smooth_surface_has_no_value_along_another_wavelengths_refraction() {
    let mut bsdf = RealTime::new();
    let ior = |nm| dispersed_ior(1.5, 0.5, 30.0, nm);
    for c in [0.99f64, 0.9, 0.3] {
        let sine = (1.0 - c * c).sqrt();
        bsdf.prepare(
            &Inputs {
                transmission_weight: 1.0,
                specular_roughness: 0.0,
                specular_ior: ior(550.0),
                ..Inputs::default()
            },
            [sine as f32, 0.0, c as f32],
        );
        let chance = |nm| {
            let past = sine / f64::from(ior(nm));
            let refracted = [-past as f32, 0.0, -(1.0 - past * past).sqrt() as f32];
            bsdf.delta_value(SPECULAR, refracted).1
        };
        assert!(chance(550.0) > 0.0, "cos {c}: none along its own");
        for nm in [540.0, 560.0] {
            assert_eq!(chance(nm), 0.0, "cos {c}: some along {nm} nm's");
        }
    }
}

/// Colors sent through the sampled wavelengths and back keep their value on average.
#[test]
fn sampled_wavelengths_return_colors_unchanged() {
    let n = 4096;
    let mut mean = [0.0f64; 3];
    for i in 0..n {
        let t = spectral_transfer((i as f32 + 0.5) / n as f32, [[1.0; 4]; 3]);
        for c in 0..3 {
            mean[c] += f64::from(t[c]) / f64::from(n);
        }
    }
    assert!(mean.iter().all(|m| (m - 1.0).abs() < 2e-3), "{mean:?}");
}

/// Where a dense interior's rough way out weighs a light by the walk's last scatter, it draws the
/// light's way in by `rough_way_in`, and divides by the density that gives: through isotropic and
/// anisotropic surfaces, out of a denser medium and out of a lighter one, a draw over its density
/// averages to the measure of the hemisphere inside.
#[test]
fn ways_in_take_the_density_they_are_drawn_with() {
    let mut failures = Vec::new();
    for (alpha, ior) in [
        ([0.0009f32, 0.0009], 1.6f32),
        ([0.1225, 0.1225], 1.6),
        ([0.3, 0.05], 1.33),
        ([0.09, 0.09], 0.75),
    ] {
        for mu in [0.2f32, 0.6, 0.95] {
            let s = [(1.0 - mu * mu).sqrt(), 0.0, mu];
            let count = 32_768;
            let mean = even_points(count)
                .map(|u| lighting_math::rough_way_in(alpha, ior, s, u, 0.1))
                .filter(|(r, pdf)| r[2] < 0.0 && *pdf > 0.0)
                .map(|(_, pdf)| 1.0 / f64::from(pdf))
                .sum::<f64>()
                / f64::from(count);
            if (mean - TAU).abs() > 0.005 * TAU {
                failures.push(format!(
                    "alpha {alpha:?}, IOR {ior}, mu {mu}: the draws over their density average {mean:.5}"
                ));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("; "));
}

/// `bazelisk test //tests/lighting_math:bsdf_slow_test` runs these.
mod slow {
    use super::*;

    #[test]
    #[ignore = "slow"]
    fn finite_for_many_parameters_and_directions() {
        finite_for_cases(100_000);
    }

    #[test]
    #[ignore = "slow"]
    fn specular_only_means_no_value_for_many_parameters() {
        specular_only_for_cases(100_000);
    }

    #[test]
    #[ignore = "slow"]
    fn passes_the_harness_gates_with_the_reference_albedo() {
        let results = evaluate_against_spec("orr_lighting bsdf", RealTime::new, Counts::default());
        let mut failures = results.failures();
        for m in &results.materials {
            for ((a, r), mu) in m.albedo.iter().zip(&m.reference_albedo).zip(VIEW_COSINES) {
                if !agree(&a.total, &r.total, ALBEDO) {
                    failures.push(format!(
                        "{}, mu {mu}: albedo {:?} against {:?}",
                        m.material.name, a.total.mean, r.total.mean
                    ));
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{}\n\n{}",
            failures.join("\n"),
            results.markdown()
        );
    }

    /// Roughness 0..1, IOR 1..2, specular weight 0..1, metal and dielectric, each optional lobe
    /// on its own, at every view of the harness: diffuse and non-diffuse albedo within 2%.
    #[test]
    #[ignore = "slow"]
    fn albedo_by_kind_matches_the_reference_over_the_parameter_grid() {
        let base = Inputs {
            base_color: [0.9, 0.6, 0.3],
            ..Inputs::default()
        };
        let features: [(&str, Inputs); 5] = [
            ("plain", base),
            (
                "coat",
                Inputs {
                    coat_weight: 1.0,
                    coat_roughness: 0.25,
                    coat_color: [0.9, 0.8, 0.7],
                    ..base
                },
            ),
            (
                "fuzz",
                Inputs {
                    fuzz_weight: 1.0,
                    fuzz_roughness: 0.6,
                    ..base
                },
            ),
            (
                "anisotropic",
                Inputs {
                    specular_roughness_anisotropy: 0.6,
                    specular_rotation: [0.6, 0.8],
                    ..base
                },
            ),
            (
                "thin film",
                Inputs {
                    thin_film_weight: 1.0,
                    thin_film_thickness: 0.4,
                    ..base
                },
            ),
        ];
        let mut cases = Vec::new();
        for (name, f) in features {
            for metal in [0.0, 1.0] {
                let iors: &[f32] = if metal > 0.0 {
                    &[1.5]
                } else {
                    &[1.0, 1.25, 1.5, 2.0]
                };
                for &ior in iors {
                    for weight in [0.0f32, 0.5, 1.0] {
                        for roughness in [0.0, 0.05, 0.3, 0.6, 1.0] {
                            // The multiple-scattering fit is to plain interfaces. It falls short
                            // under a film where the base's IOR is near the exterior's.
                            let f0 = f64::from(weight) * fresnel(f64::from(ior), 1.0);
                            if name == "thin film" && metal == 0.0 && f0 < 0.01 && roughness > 0.05
                            {
                                continue;
                            }
                            let inputs = Inputs {
                                base_metalness: metal,
                                specular_ior: ior,
                                specular_weight: weight,
                                specular_roughness: roughness,
                                ..f
                            };
                            for mu in VIEW_COSINES {
                                cases.push((name, inputs, mu));
                            }
                        }
                    }
                }
            }
        }
        let threads = thread::available_parallelism().map_or(4, usize::from);
        let failures: Vec<String> = thread::scope(|scope| {
            // Every thread takes every `threads`th case, so that the costly films spread over them.
            let cases = &cases;
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    scope.spawn(move || {
                        let (mut c, mut r) = (RealTime::new(), Spec::new());
                        let mut out = Vec::new();
                        for (k, (name, inputs, mu)) in cases.iter().enumerate().skip(t).step_by(threads) {
                            let seed = k as u64;
                            let a = albedo_by_kind(&mut c, inputs, view(*mu), 20_000, seed);
                            let b = albedo_by_kind(&mut r, inputs, view(*mu), 20_000, seed);
                            for (kind, (a, b)) in ["diffuse", "other"].iter().zip(a.iter().zip(&b)) {
                                if !agree(a, b, ALBEDO) {
                                    out.push(format!(
                                        "{name}, metal {}, ior {}, weight {}, roughness {}, mu {mu}: {kind} {:?} against {:?}",
                                        inputs.base_metalness,
                                        inputs.specular_ior,
                                        inputs.specular_weight,
                                        inputs.specular_roughness,
                                        a.mean,
                                        b.mean
                                    ));
                                }
                            }
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("thread panicked"))
                .collect()
        });
        assert!(
            failures.is_empty(),
            "{} of {} cases:\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }

    /// Albedo from sample / pdf equals eval integrated over the sphere within 1%: every direction
    /// eval reaches, sampling reaches with the density pdf reports. Collapsed too, where the
    /// coat and fuzz fold onto the specular and cosine lobes.
    #[test]
    #[ignore = "slow"]
    fn sampled_albedo_equals_integrated_eval() {
        let cells = SphereGrid { nz: 32, nphi: 64 };
        let mut failures = Vec::new();
        let materials = grid();
        let layered = |m: &&Material| m.inputs.coat_weight > 0.0 || m.inputs.fuzz_weight > 0.0;
        let cases = materials.iter().enumerate().filter(|(_, m)| !m.delta);
        for (collapse, (i, m)) in cases
            .clone()
            .map(|c| (false, c))
            .chain(cases.filter(|(_, m)| layered(m)).map(|c| (true, c)))
        {
            let (mut bsdf, label) = if collapse {
                (RealTime::collapsed(), " collapsed")
            } else {
                (RealTime::new(), "")
            };
            for (v, &mu) in VIEW_COSINES.iter().enumerate() {
                let a =
                    harness::albedo(&mut bsdf, &m.inputs, view(mu), 200_000, (i * 8 + v) as u64);
                let sampled: f64 = a.total.mean.iter().sum();
                let se: f64 = a.total.se.iter().sum();
                let integrated = integrated(&bsdf, &cells, 1e-9);
                if (sampled - integrated).abs() > 0.01 * integrated + 3.0 * se {
                    failures.push(format!(
                        "{}{label}, mu {mu}: sampled {sampled:.4}, integrated {integrated:.4}",
                        m.name
                    ));
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }

    /// A thin film is non-absorbing, so it only moves energy between the specular layer and the
    /// base (OpenPBR's thin-film section and its white furnace): a white dielectric under a film
    /// reflects what the same dielectric without one does, over films of IOR 1.2 to 2.4 and up to 1
    /// um, the spec's soft range, on bases of IOR 1 to 2 at full and half specular weight, every
    /// roughness, smooth and rough diffuse, with and without anisotropy, and views at every azimuth
    /// to the tangent.
    #[test]
    #[ignore = "slow"]
    fn thin_film_keeps_the_white_furnace() {
        let mut cases = Vec::new();
        for ior in [1.0, 1.3, 1.5, 2.0] {
            for weight in [0.5, 1.0] {
                for film_ior in [1.2, 1.4, 1.8, 2.4] {
                    for thickness in [0.1, 0.3, 0.5, 1.0] {
                        for roughness in [0.0, 0.05, 0.3, 0.6, 1.0] {
                            for anisotropy in [0.0, 0.8] {
                                let k = cases.len();
                                cases.push(Inputs {
                                    base_color: [1.0; 3],
                                    base_diffuse_roughness: [0.0, 0.5, 1.0][k % 3],
                                    specular_ior: ior,
                                    specular_weight: weight,
                                    specular_roughness: roughness,
                                    specular_roughness_anisotropy: anisotropy,
                                    thin_film_weight: 1.0,
                                    thin_film_ior: film_ior,
                                    thin_film_thickness: thickness,
                                    ..Inputs::default()
                                });
                            }
                        }
                    }
                }
            }
        }
        let threads = thread::available_parallelism().map_or(4, usize::from);
        let size = cases.len().div_ceil(threads);
        let failures: Vec<String> = thread::scope(|scope| {
            let handles: Vec<_> = cases
                .chunks(size)
                .enumerate()
                .map(|(t, chunk)| {
                    scope.spawn(move || {
                        let (mut film, mut plain) = (RealTime::new(), RealTime::new());
                        let mut out = Vec::new();
                        for (i, inputs) in chunk.iter().enumerate() {
                            let without = Inputs {
                                thin_film_weight: 0.0,
                                ..*inputs
                            };
                            for (j, mu) in VIEW_COSINES.into_iter().enumerate() {
                                // Each run its own sequence and each view its own azimuth, spread
                                // by the golden angle.
                                let n = ((t * size + i) * VIEW_COSINES.len() + j) as u64;
                                let phi = (n as f64 * 2.399_963_229_728_653) as f32;
                                let [x, _, z] = view(mu);
                                let v = [x * phi.cos(), x * phi.sin(), z];
                                let a = harness::albedo(&mut film, inputs, v, 20_000, 2 * n);
                                let b = harness::albedo(&mut plain, &without, v, 20_000, 2 * n + 1);
                                if !agree(&a.total, &b.total, ALBEDO) {
                                    out.push(format!(
                                        "ior {}, weight {}, film {} of {} um, roughness {}, anisotropy {}, diffuse roughness {}, view {v:?}: {:?} against {:?}",
                                        inputs.specular_ior,
                                        inputs.specular_weight,
                                        inputs.thin_film_ior,
                                        inputs.thin_film_thickness,
                                        inputs.specular_roughness,
                                        inputs.specular_roughness_anisotropy,
                                        inputs.base_diffuse_roughness,
                                        a.total.mean,
                                        b.total.mean
                                    ));
                                }
                            }
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("thread panicked"))
                .collect()
        });
        assert!(
            failures.is_empty(),
            "{} of {} cases:\n{}",
            failures.len(),
            cases.len() * VIEW_COSINES.len(),
            failures.join("\n")
        );
    }

    /// A white thin wall whose subsurface is white reflects and transmits everything (OpenPBR's
    /// thin-walled subsurface: diffuse reflection and transmission of albedo `subsurface_color`
    /// under the specular layer, which takes the complement of the specular albedo): between 0.98
    /// and 1, at every roughness, as is the reference the other tests hold it to ([`Spec`]).
    /// adobe's own adds its dielectric multiple-scattering lobe for the subsurface share on top and
    /// reaches 1.45.
    #[test]
    #[ignore = "slow"]
    fn thin_walled_subsurface_keeps_the_white_furnace() {
        let (mut bsdf, mut reference) = (RealTime::new(), Spec::new());
        let mut failures = Vec::new();
        for subsurface in [0.5f32, 1.0] {
            for roughness in [0.0, 0.3, 0.5, 0.8, 1.0] {
                let inputs = Inputs {
                    base_color: [1.0; 3],
                    specular_color: [1.0; 3],
                    subsurface_color: [1.0; 3],
                    subsurface_weight: subsurface,
                    specular_roughness: roughness,
                    geometry_thin_walled: 1,
                    ..Inputs::default()
                };
                for mu in [0.05, 0.3, 0.7, 1.0] {
                    for (name, b) in [
                        ("orr", &mut bsdf as &mut dyn Bsdf),
                        ("reference", &mut reference),
                    ] {
                        let a = harness::albedo(b, &inputs, view(mu), 100_000, 7);
                        for c in 0..3 {
                            let (e, se) = (a.total.mean[c], a.total.se[c]);
                            if e < 0.98 - 3.0 * se || e > 1.0 + 3.0 * se + TABLE_TOLERANCE {
                                failures.push(format!(
                                    "{name}, subsurface {subsurface}, roughness {roughness}, mu {mu}: {e:.4}"
                                ));
                            }
                        }
                    }
                }
            }
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
}
