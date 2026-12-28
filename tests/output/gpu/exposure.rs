//! Auto and manual exposure on the GPU against CPU models of the meter and adapt.

use half::f16;
use orr_color::{Chromaticity, rec709_to_rec2020};
use orr_gpu::{OutputFormat, TextureIndex};
use orr_output::{
    AutoExposure, CalibrationPattern, Denoised, DisplayRequest, Exposure, ExposureTelemetry, Grade,
    GradeCurve, MID_GRAY, MeterWeights, OutputDebug, Physiological, ViewOutput,
    ev100_from_exposure, ev100_from_luminance, exposure_from_ev100, luminance_from_ev100,
};
use orr_scene::SkyStats;
use orr_scene::testing::assert_clean;
use tests::output::{Harness, adapt_step, keyed, natural_image, window_mean_ev100};

const SIDE: u32 = 128;
const FILTER: (f64, f64) = (0.10, 0.90);

/// A cut, whose frame sets the exposure, and a frame lit with it.
fn settle(h: &mut Harness, scale: f32, output: &ViewOutput) -> ExposureTelemetry {
    h.cut_next();
    h.frame(scale, output, None);
    h.frame(scale, output, None)
}

/// Exposed stops away from MID_GRAY of luminance `nits` at telemetry `t`.
fn stops_from_mid_gray(nits: f32, t: &ExposureTelemetry) -> f32 {
    (nits * exposure_from_ev100(t.adapted_ev100) / MID_GRAY).log2()
}

#[test]
fn a_cut_shows_a_uniform_field_at_mid_gray_on_its_own_frame() {
    let mut h = Harness::new(SIDE, SIDE);
    // Alternating extremes: lit with the exposure of the scene before it, a cut's frame would
    // clip the bright scenes at the HDR ceiling and underflow RGBA16F on the dark ones.
    for nits in [1e-4f32, 1e5, 1e-2, 1e3, 1e-3, 1e4, 0.1, 100.0, 1.0, 10.0] {
        h.set_image(&vec![nits; h.pixels()]);
        h.cut_next();
        let t = h.frame(1.0, &ViewOutput::default(), None);
        let off = stops_from_mid_gray(nits, &t);
        assert!(off.abs() < 0.01, "{nits} cd/m2: {off} stops from mid gray");
    }
    assert_clean();
}

/// Ray reconstruction leaves faint light in a black sky, and a view is exposed as if there were none.
/// Light there counts where the frame it read had some or a surface, where a hook drew it, and where
/// it is far brighter than the rest of that sky, as from a lamp the frame's samples missed.
#[test]
fn light_a_denoiser_leaves_in_a_black_sky_is_not_metered() {
    const HALF: usize = SIDE as usize / 2;
    let mut h = Harness::new(SIDE, SIDE);
    // The top 40 rows of the frame at half the size are sky, 80 of the image.
    let sky = 40 * HALF;
    let image = |sky_nits: f32, rest: f32| {
        let mut nits = vec![rest; 4 * HALF * HALF];
        nits[..4 * sky].fill(sky_nits);
        nits
    };
    let read = |h: &mut Harness, sky_texel: [f32; 4], rest: f32| {
        let mut texels = vec![[rest; 4]; HALF * HALF];
        texels[..sky].fill(sky_texel);
        h.texture("read by the denoiser", [SIDE / 2; 2], &texels)
    };
    let metered = |h: &mut Harness, nits: &[f32]| {
        h.set_image(nits);
        let t = settle(h, 1.0, &ViewOutput::default());
        t.metered_ev100.unwrap()
    };
    let black = metered(&mut h, &image(0.0, 10.0));
    let glow = metered(&mut h, &image(1e-3, 10.0));
    assert!(glow < black - 5.0, "{glow} of {black}");

    let none = TextureIndex::NONE;
    let empty = read(&mut h, [0.0; 4], 1.0);
    let covered = read(&mut h, [0.0, 0.0, 0.0, 1.0], 1.0);
    let lit = read(&mut h, [1.0; 4], 1.0);
    let nothing = read(&mut h, [0.0; 4], 0.0);
    // What the denoiser left, pre-exposed: no darker than the image, or far darker, as before a hook
    // drew the light.
    let left = [1.0, 1e-6].map(|v| h.texture("denoised", [SIDE; 2], &vec![[v; 4]; h.pixels()]));
    let cases = [
        ("a black sky", empty, none, none, black),
        ("smoke without light", empty, covered, none, black),
        ("a hook that kept it", empty, none, left[0], black),
        ("a surface", covered, none, none, glow),
        ("smoke with light", empty, lit, none, glow),
        ("light from a hook", empty, none, left[1], glow),
        ("a lamp not sampled", nothing, none, none, black),
    ];
    for (name, radiance, overlay, output, expected) in cases {
        let denoised = Denoised {
            radiance,
            overlay,
            output,
        };
        h.set_denoised([SIDE / 2; 2], denoised);
        let ev100 = metered(&mut h, &image(1e-3, 10.0));
        let off = ev100 - expected;
        assert!(off.abs() < 0.01, "{name}: {ev100} of {expected}");
    }

    // A hook's light above a range narrower than those stops still counts, in the top bin.
    let denoised = Denoised {
        radiance: nothing,
        overlay: none,
        output: left[1],
    };
    h.set_denoised([SIDE / 2; 2], denoised);
    h.set_image(&vec![1e3; h.pixels()]);
    let narrow = ViewOutput {
        exposure: Exposure::Auto(AutoExposure {
            range_ev100: (4.0..=7.0).into(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let top = settle(&mut h, 1.0, &narrow).metered_ev100;
    assert!(top.is_some_and(|ev100| ev100 > 6.9), "{top:?}");
    assert_clean();
}

/// A view sets its exposure once. On the frame after the one that set it, a scene four stops
/// brighter or darker moves the exposure by the adaptation step and no further, whether the
/// frame that set it was a cut's or the first with light after a cut into black, whose
/// pre-exposure still waits at the reference.
#[test]
fn the_frame_after_the_one_that_sets_the_exposure_only_adapts() {
    let mut h = Harness::new(SIDE, SIDE);
    let output = ViewOutput::default();
    let auto = AutoExposure::default();
    let nits = 100.0f32;
    h.set_image(&vec![nits; h.pixels()]);
    for black in [0, 2] {
        for (scale, speed) in [
            (16.0f32, auto.speed_brighten),
            (1.0 / 16.0, -auto.speed_darken),
        ] {
            h.cut_next();
            for _ in 0..black {
                h.frame(0.0, &output, None);
            }
            let set = h.frame(1.0, &output, None);
            let off = stops_from_mid_gray(nits, &set);
            assert!(off.abs() < 0.01, "{off} stops from mid gray");
            let next = h.frame(scale, &output, None);
            let (step, expected) = (next.adapted_ev100 - set.adapted_ev100, speed * h.dt);
            assert!(
                (step - expected).abs() <= 0.02 * expected.abs() + 2e-5,
                "{black} black frames, scene times {scale}: {step} EV against {expected}"
            );
        }
    }
    assert_clean();
}

/// While the pre-exposure keeps still, the level says how bright the next frame is shown: it follows
/// the exposure as the view opens up to a scene three stops darker, and goes back at once with the
/// light, though the view shows that too bright until it has adapted.
#[test]
fn the_level_tells_how_bright_a_frame_is_shown_or_soon_will_be() {
    let mut h = Harness::new(SIDE, SIDE);
    let output = ViewOutput::default();
    h.set_image(&vec![100.0; h.pixels()]);
    settle(&mut h, 1.0, &output);
    let level = |h: &Harness| f16::from_bits(h.next_exposure().level as u16).to_f32();
    let lit = h.next_exposure().pre_exposure;
    assert!((level(&h) - 1.0).abs() < 0.01, "{} at first", level(&h));
    h.dt = 0.25;
    for f in 0..40 {
        let t = h.frame(0.125, &output, None);
        let expected = exposure_from_ev100(t.adapted_ev100) / lit;
        let off = level(&h) / expected - 1.0;
        assert!(
            off.abs() < 2e-3,
            "frame {f} in the dark: {off} off {expected}"
        );
    }
    assert!(level(&h) > 7.0, "{} in the dark", level(&h));
    let t = h.frame(1.0, &output, None);
    assert_eq!(h.next_exposure().pre_exposure, lit);
    assert!(exposure_from_ev100(t.adapted_ev100) > 1.5 * lit);
    assert!((level(&h) - 1.0).abs() < 0.01, "{} in the light", level(&h));
    assert_clean();
}

/// A history that cannot rescale is dropped on the frame a view's pre-exposure steps from the
/// reference to its first exposure, so every frame shows the scene at its exposure through
/// it. After a cut with light to meter that is the next frame. After a cut into black the
/// pre-exposure waits at the reference until a frame has read back that the view found
/// light, and steps on the one after, whether the readback is a frame late or two.
#[test]
fn a_history_starts_over_on_the_frame_pre_exposure_steps() {
    for lag in [1, 2] {
        history_starts_over_where_pre_exposure_steps(lag);
    }
    assert_clean();
}

fn history_starts_over_where_pre_exposure_steps(lag: u64) {
    let mut h = Harness::new(SIDE, SIDE);
    h.readback_lag = lag;
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    let output = ViewOutput {
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    let reference = exposure_from_ev100(AutoExposure::default().reference_ev100);
    // Twelve stops brighter and ten darker than the reference keys.
    for nits in [1e4f32, 1e-3] {
        h.set_image(&vec![nits; h.pixels()]);
        // What the frame shows over the scene at the frame's exposure.
        let shown = |h: &Harness, t: &ExposureTelemetry| {
            h.display_linear()[0][1] / (nits * exposure_from_ev100(t.adapted_ev100))
        };
        h.history = 0.9;
        h.cut_next();
        for f in 0..6 {
            let t = h.frame(1.0, &output, Some(&display));
            let off = shown(&h, &t) - 1.0;
            assert!(
                off.abs() < 2e-3,
                "{nits} cd/m2, lag {lag}, frame {f} from a cut with light: shown {off} off"
            );
        }

        // The history starts with the first lit frame, so that frame meters the scene.
        h.history = 0.0;
        h.cut_next();
        for _ in 0..3 {
            h.frame(0.0, &output, Some(&display));
        }
        let found = h.frame(1.0, &output, Some(&display));
        assert_eq!(found.pre_exposure, reference);
        h.history = 0.9;
        for _ in 1..lag {
            let waits = h.frame(1.0, &output, Some(&display));
            assert_eq!(waits.pre_exposure, reference);
        }
        let told = h.frame(1.0, &output, Some(&display));
        let follows = told.pre_exposure / exposure_from_ev100(told.adapted_ev100) - 1.0;
        assert!(
            follows.abs() < 1e-5,
            "pre-exposure {follows} off the exposure"
        );
        for f in 0..6 {
            let t = h.frame(1.0, &output, Some(&display));
            let off = shown(&h, &t) - 1.0;
            assert!(
                off.abs() < 2e-3,
                "{nits} cd/m2, lag {lag}, frame {f} from the step after a black cut: shown {off} off"
            );
        }
    }
}

/// An adapting view whose scene falls under RGBA16F at its pre-exposure holds its exposure on
/// the black frame and meters the light once a frame has read that back and let the next be lit
/// eight stops higher.
#[test]
fn an_adapting_view_finds_light_that_underflowed() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = 1e4f32;
    h.set_image(&vec![nits; h.pixels()]);
    let output = ViewOutput::default();
    let settled = settle(&mut h, 1.0, &output);
    let scale = (-26.0f32).exp2();
    let black = h.frame(scale, &output, None);
    assert_eq!(black.metered_ev100, None);
    assert_eq!(black.adapted_ev100, settled.adapted_ev100);
    assert_eq!(h.frame(scale, &output, None).metered_ev100, None);
    let found = h.frame(scale, &output, None);
    let metered = found
        .metered_ev100
        .expect("light at the raised pre-exposure");
    // The light sits a dozen steps above zero in RGBA16F.
    let off = metered - ev100_from_luminance(nits * scale);
    assert!(off.abs() < 0.1, "metered {off} EV from the scene");
    assert!(found.adapted_ev100 < settled.adapted_ev100);
    for _ in 0..4 {
        let t = h.frame(scale, &output, None);
        assert_eq!(t.pre_exposure, found.pre_exposure);
    }
    assert_clean();
}

/// A view that looked for light on black frames shows its scene, not one clipped by RGBA16F, as soon
/// as a frame has read back that there is light again.
#[test]
fn light_that_returns_after_black_shows_at_once() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = 1e4f32;
    h.set_image(&vec![nits; h.pixels()]);
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    let output = ViewOutput {
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    let settled = settle(&mut h, 1.0, &output);
    for _ in 0..20 {
        h.frame(0.0, &output, Some(&display));
    }
    for _ in 0..2 {
        h.frame(1.0, &output, Some(&display));
    }
    for f in 2..60 {
        let t = h.frame(1.0, &output, Some(&display));
        let off = h.display_linear()[0][1] / (nits * exposure_from_ev100(t.adapted_ev100)) - 1.0;
        assert!(off.abs() < 2e-3, "frame {f}: shown {off} off");
        let moved = (t.adapted_ev100 - settled.adapted_ev100).abs();
        assert!(moved < 0.5, "frame {f}: {moved} EV off");
    }
    assert_clean();
}

/// A view that looked for light on black frames and finds a far darker scene comes back down as far as
/// it can meter the scene, so that RGBA16F doesn't clip what it shows bright while it adapts.
#[test]
fn a_dark_scene_after_black_leaves_room_for_highlights() {
    for stops in [6.0f32, 15.0, 22.0] {
        let mut h = Harness::new(SIDE, SIDE);
        h.set_image(&vec![1e4; h.pixels()]);
        let output = ViewOutput::default();
        settle(&mut h, 1.0, &output);
        for _ in 0..20 {
            h.frame(0.0, &output, None);
        }
        for f in 0..1200 {
            let t = h.frame((-stops).exp2(), &output, None);
            let above = (t.pre_exposure / exposure_from_ev100(t.adapted_ev100)).log2();
            let room = 4.0f32.max(stops - 12.0) + 4.0;
            assert!(
                f < 3 || above <= room,
                "{stops} stops darker, frame {f}: pre-exposure {above} stops above the exposure"
            );
            assert!(
                t.metered_ev100.is_some(),
                "{stops} stops darker, frame {f}: black"
            );
        }
    }
    assert_clean();
}

/// While a view adapts from daylight to a cave, 20 stops darker, its pre-exposure never rises so far
/// above its exposure that RGBA16F clips what it shows bright, and it takes two steps.
#[test]
fn a_deep_fall_of_light_leaves_room_for_highlights() {
    let mut h = Harness::new(SIDE, SIDE);
    h.set_image(&vec![1e4; h.pixels()]);
    let output = ViewOutput::default();
    let mut last = settle(&mut h, 1.0, &output);
    let mut steps = 0;
    for f in 0..600 {
        let t = h.frame((-20.0f32).exp2(), &output, None);
        let above = (t.pre_exposure / exposure_from_ev100(t.adapted_ev100)).log2();
        assert!(
            above <= 8.0,
            "frame {f}: pre-exposure {above} stops above the exposure"
        );
        steps += usize::from(t.pre_exposure != last.pre_exposure);
        last = t;
    }
    assert_eq!(steps, 2);
    assert_clean();
}

/// With a bound on how far the exposure goes from what the view is used to, night after daylight is
/// found once, and not lost again by a pre-exposure that fits the bounded exposure.
#[test]
fn night_after_daylight_is_found_once_under_a_bound() {
    let mut h = Harness::new(SIDE, SIDE);
    h.set_image(&vec![1e4; h.pixels()]);
    let output = ViewOutput {
        exposure: Exposure::Auto(AutoExposure {
            physiological: Some(Physiological::default()),
            ..AutoExposure::default()
        }),
        ..ViewOutput::default()
    };
    let mut last = settle(&mut h, 1.0, &output);
    let mut steps = 0;
    for f in 0..120 {
        let t = h.frame(5e-9, &output, None);
        steps += usize::from(t.pre_exposure != last.pre_exposure);
        assert!(f < 20 || t.metered_ev100.is_some(), "frame {f}: {t:?}");
        last = t;
    }
    assert!(steps <= 4, "{steps} steps");
    assert_clean();
}

#[test]
fn bright_and_dark_scenes_fit_rgba16f() {
    let mut h = Harness::new(SIDE, SIDE);
    // Gray cards under 100,000 lux and 0.1 lux, spread +-8 stops.
    for lux in [1e5f32, 0.1] {
        let card = MID_GRAY * lux / std::f32::consts::PI;
        let nits = natural_image(h.pixels(), ev100_from_luminance(card), 2.0);
        h.set_image(&nits);
        let before = settle(&mut h, 1.0, &ViewOutput::default());
        h.frame(1.0, &ViewOutput::default(), None);
        // Every pixel is a normal RGBA16F value: within one f16 step of the exact
        // pre-exposed radiance.
        for (got, l) in h.radiance().iter().zip(&nits) {
            let exact = l * before.pre_exposure;
            let error = (got[0] / exact - 1.0).abs();
            assert!(error <= 1.0 / 1024.0, "{lux} lux: {got:?} against {exact}");
        }
    }
    assert_clean();
}

#[test]
fn black_first_frames_do_not_initialize() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = 50.0;
    h.set_image(&vec![nits; h.pixels()]);
    let auto = ViewOutput::default();
    let reference = AutoExposure::default().reference_ev100;
    for _ in 0..2 {
        let t = h.frame(0.0, &auto, None);
        assert_eq!(t.metered_ev100, None);
        assert_eq!(
            [t.adapted_ev100, t.target_ev100, t.long_term_ev100],
            [reference; 3]
        );
        assert_eq!(t.pre_exposure, exposure_from_ev100(reference));
    }
    // The first frame with light, lit at the reference the black frames kept, takes its
    // target.
    let t = h.frame(1.0, &auto, None);
    let off = stops_from_mid_gray(nits, &t);
    assert!(off.abs() < 0.01, "{off} stops from mid gray");
    assert_clean();
}

/// A view that has set no exposure is shown at the exposure it is lit with: under a metering
/// mask that weighs every pixel zero, a lit frame leaves the view unset and shows at the
/// reference.
#[test]
fn an_unset_view_shows_at_its_pre_exposure() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = 10.0f32;
    h.set_image(&vec![nits; h.pixels()]);
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    let auto = AutoExposure {
        metering_mask: Some(h.uniform_mask(0.0)),
        ..AutoExposure::default()
    };
    let reference = auto.reference_ev100;
    let output = ViewOutput {
        exposure: Exposure::Auto(auto),
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    for frame in 0..2 {
        let t = h.frame(1.0, &output, Some(&display));
        assert_eq!(t.metered_ev100, None);
        assert_eq!(t.adapted_ev100, reference);
        let shown = h.display_linear()[0][1];
        let expected = nits * exposure_from_ev100(reference);
        assert!(
            (shown / expected - 1.0).abs() < 2e-3,
            "frame {frame}: {shown} against {expected}"
        );
    }
    assert_clean();
}

#[test]
fn adaptation_follows_the_analytic_curve() {
    let mut h = Harness::new(SIDE, SIDE);
    let auto = AutoExposure::default();
    let output = ViewOutput::default();
    let dt = f64::from(h.dt);
    let nits = 10.0f32;
    h.set_image(&vec![nits; h.pixels()]);
    let mut prev = settle(&mut h, 1.0, &output);
    // Four stops brighter for 1.5 s, then four stops darker than the start for 4 s.
    for (scale, frames) in [(16.0f32, 45), (1.0 / 16.0, 120)] {
        let target = keyed(f64::from(ev100_from_luminance(nits * scale)), 0.0);
        for _ in 0..frames {
            let t = h.frame(scale, &output, None);
            assert!((f64::from(t.target_ev100) - target).abs() < 0.01);
            let from = f64::from(prev.adapted_ev100);
            let model = adapt_step(
                from,
                f64::from(t.target_ev100),
                f64::from(auto.speed_brighten),
                f64::from(auto.speed_darken),
                f64::from(auto.exponential_ev),
                dt,
            ) - from;
            let step = f64::from(t.adapted_ev100) - from;
            assert!(
                (step - model).abs() <= 0.02 * model.abs() + 2e-5,
                "step {step} against the model's {model}"
            );
            prev = t;
        }
    }

    // A 0.1 EV/s ramp moves exposure smoothly.
    let nits = natural_image(h.pixels(), 7.0, 1.5);
    h.set_image(&nits);
    let mut prev = settle(&mut h, 1.0, &output);
    for f in 1..=90 {
        let scale = (0.1 * f as f32 * h.dt).exp2();
        let t = h.frame(scale, &output, None);
        let step = (t.adapted_ev100 - prev.adapted_ev100).abs();
        assert!(step <= 0.01, "frame {f}: {step} EV step");
        prev = t;
    }
    assert_clean();
}

fn gray_sky(dome_ev100: f32, card_ev100: f32) -> SkyStats {
    let illuminance = luminance_from_ev100(card_ev100) * std::f32::consts::PI / MID_GRAY;
    SkyStats {
        dome_luminance: luminance_from_ev100(dome_ev100),
        dome_xy: [Chromaticity::D65.x as f32, Chromaticity::D65.y as f32],
        _pad: 0.0,
        directional: [illuminance, illuminance, illuminance, 0.0],
    }
}

#[test]
fn references_match_the_cpu_mix() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = natural_image(h.pixels(), 6.0, 1.5);
    let metered = window_mean_ev100(&nits, FILTER);
    h.set_image(&nits);
    let (dome, card) = (14.0f32, 4.0f32);
    let sky = gray_sky(dome, card);
    h.set_sky(sky);
    let weights = MeterWeights {
        histogram: 1.0,
        dome: 2.0,
        directional: 1.0,
    };
    let mix = (metered + 2.0 * f64::from(dome) + f64::from(card)) / 4.0;

    let single = ViewOutput {
        exposure: Exposure::Auto(AutoExposure {
            references: Some(weights),
            ..AutoExposure::default()
        }),
        ..ViewOutput::default()
    };
    let t = settle(&mut h, 1.0, &single);
    let metered_gpu = f64::from(t.metered_ev100.unwrap());
    assert!(
        (metered_gpu - metered).abs() < 0.01,
        "{metered_gpu} against {metered}"
    );
    let expected = keyed(mix, 0.0);
    assert!((f64::from(t.adapted_ev100) - expected).abs() < 0.05);
    assert_eq!(t.sky.dome_luminance, sky.dome_luminance);
    assert_eq!(t.sky.directional_lux, [sky.directional[0]; 3]);

    // Two stages: the mix sets the long-term exposure, which bounds the histogram's target.
    let physiological = Physiological {
        bound_brighten: 1.0,
        bound_darken: 1.5,
        ..Physiological::default()
    };
    let two = ViewOutput {
        exposure: Exposure::Auto(AutoExposure {
            references: Some(weights),
            physiological: Some(physiological),
            ..AutoExposure::default()
        }),
        ..ViewOutput::default()
    };
    h.cut_next();
    let t = h.frame(1.0, &two, None);
    let long_term = f64::from(t.long_term_ev100);
    assert!((long_term - expected).abs() < 0.05);
    // The histogram alone keys about 4.5 stops darker than the mix.
    assert!(keyed(metered, 0.0) < long_term - 1.5);
    let target = f64::from(t.target_ev100);
    assert!(
        (target - (long_term - 1.5)).abs() < 1e-4,
        "{target}, long term {long_term}"
    );
    assert_eq!(t.adapted_ev100, t.target_ev100);
    assert_clean();
}

#[test]
fn exposure_stays_inside_the_clamp_window() {
    let mut h = Harness::new(SIDE, SIDE);
    h.set_image(&natural_image(h.pixels(), 0.0, 1.0));
    let window = std::range::RangeInclusive::from(4.0f32..=6.0);
    for physiological in [None, Some(Physiological::default())] {
        let output = ViewOutput {
            exposure: Exposure::Auto(AutoExposure {
                clamp_ev100: window,
                physiological,
                ..AutoExposure::default()
            }),
            ..ViewOutput::default()
        };
        settle(&mut h, 1.0, &output);
        // The scene sweeps 12 stops up and back, a quarter stop a frame.
        for f in (0..=48).chain((0..48).rev()) {
            let t = h.frame((0.25 * f as f32).exp2(), &output, None);
            for ev in [t.adapted_ev100, t.target_ev100] {
                assert!(window.contains(&ev), "frame {f}: {ev} outside {window:?}");
            }
        }
    }
    assert_clean();
}

#[test]
fn manual_exposure_shows_from_the_step_frame() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = 100.0f32;
    h.set_image(&vec![nits; h.pixels()]);
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    // The grade's exposure and matrix together halve the image.
    let grade = Grade {
        exposure_ev: 1.0,
        matrix: [[0.25, 0.0, 0.0], [0.0, 0.25, 0.0], [0.0, 0.0, 0.25]],
        ..Grade::default()
    };
    for (frame, ev100) in [(1, 8.0f32), (2, 8.0), (3, 8.0), (4, 10.0), (5, 10.0)] {
        let output = ViewOutput {
            exposure: Exposure::Manual { ev100 },
            grade: grade.clone(),
            debug: OutputDebug::Linear,
            ..ViewOutput::default()
        };
        let t = h.frame(1.0, &output, Some(&display));
        assert_eq!(t.adapted_ev100, ev100);
        let expected = 0.5 * nits * exposure_from_ev100(ev100);
        for p in h.display_linear() {
            for c in &p[..3] {
                assert!(
                    (c / expected - 1.0).abs() < 2e-3,
                    "frame {frame}: {c} against {expected}"
                );
            }
        }
    }
    assert_clean();
}

#[test]
fn grade_curves_match_the_cpu_curve_on_each_channel() {
    let mut h = Harness::new(SIDE, SIDE);
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    // Red lifts shadows and rolls highlights off, green inverts nothing but bends sharply,
    // blue is flat below its first knot; each is checked below, between and above its knots.
    let curves = [
        GradeCurve::new([(-6.0, -4.0), (0.0, 0.0), (4.0, 2.5)]),
        GradeCurve::new([(-1.0, -1.5), (0.0, 0.0), (0.5, 1.5), (5.0, 3.0)]),
        GradeCurve::new([(-5.0, -5.0), (-4.0, -5.0), (2.0, 2.0)]),
    ];
    let ev100 = 8.0;
    let output = ViewOutput {
        exposure: Exposure::Manual { ev100 },
        grade: Grade {
            curves: curves.clone(),
            ..Grade::default()
        },
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    for stops in [-9.0f32, -4.5, -0.7, 0.3, 3.0, 6.5] {
        let exposed = MID_GRAY * stops.exp2();
        h.set_image(&vec![exposed / exposure_from_ev100(ev100); h.pixels()]);
        h.frame(1.0, &output, Some(&display));
        let expected = curves.each_ref().map(|c| c.apply(exposed));
        for p in h.display_linear() {
            for (c, e) in p[..3].iter().zip(expected) {
                assert!((c / e - 1.0).abs() < 5e-3, "{stops} stops: {c} against {e}");
            }
        }
    }
    assert_clean();
}

/// The scene's scale on frame `f` of a ramp: `stops` down over `frames`, held as long, then
/// back up over `frames` and held again.
fn down_and_up(f: u32, frames: u32, stops: f32) -> f32 {
    let at = match f / frames {
        0 => f as f32 / frames as f32,
        1 => 1.0,
        2 => 1.0 - (f - 2 * frames) as f32 / frames as f32,
        _ => 0.0,
    };
    (-stops * at).exp2()
}

#[test]
fn a_moving_pre_exposure_never_shows() {
    let mut h = Harness::new(SIDE, SIDE);
    let nits = natural_image(h.pixels(), 6.0, 1.0);
    h.set_image(&nits);
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    // The scene moves six stops down at 3 stops/s and back; adapting as fast both ways, the
    // exposure follows it nearly all the way.
    let output = ViewOutput {
        exposure: Exposure::Auto(AutoExposure {
            speed_brighten: 3.0,
            speed_darken: 3.0,
            ..AutoExposure::default()
        }),
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    let mut prev = settle(&mut h, 1.0, &output);
    let (mut lowest, mut highest) = (prev.adapted_ev100, prev.adapted_ev100);
    for f in 0..240 {
        let scale = down_and_up(f, 60, 6.0);
        let t = h.frame(scale, &output, Some(&display));
        // This frame, lit at the last one's pre-exposure, shows its own adapted exposure.
        let shown = h.display_linear()[0][1];
        let expected = nits[0] * scale * exposure_from_ev100(t.adapted_ev100);
        assert!(
            (shown / expected - 1.0).abs() < 2e-3,
            "frame {f}: {shown} against {expected}, lit at {}",
            prev.pre_exposure
        );
        lowest = lowest.min(t.adapted_ev100);
        highest = highest.max(t.adapted_ev100);
        prev = t;
    }
    assert!(highest - lowest > 5.0, "exposure moved {lowest}..{highest}");
    assert_clean();
}

/// A history that keeps its last image whatever its pre-exposure, as ray reconstruction's does,
/// holds the scene's light in one unit while the exposure moves: every frame shows what a history
/// of the scene's own light would, at the frame's exposure. Such a history starts over where the
/// pre-exposure steps, which it does once each way over eight stops and not over three.
#[test]
fn a_history_unaware_of_pre_exposure_holds_the_scenes_light() {
    const KEPT: f32 = 0.9;
    let nits = 50.0;
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    let output = ViewOutput {
        debug: OutputDebug::Linear,
        ..ViewOutput::default()
    };
    for (stops, steps) in [(3.0, 0), (8.0, 2)] {
        let mut h = Harness::new(SIDE, SIDE);
        h.set_image(&vec![nits; h.pixels()]);
        // The history starts on a frame lit with the exposure the cut set.
        settle(&mut h, 1.0, &output);
        let mut lit = h.frame(1.0, &output, Some(&display)).pre_exposure;
        let mut next = lit;
        h.history = KEPT;
        let (mut held, mut stepped) = (nits, 0);
        for f in 0..480 {
            let scale = down_and_up(f, 60, stops);
            let t = h.frame(scale, &output, Some(&display));
            let kept = if next == lit { KEPT } else { 0.0 };
            stepped += usize::from(next != lit);
            held = held * kept + nits * scale * (1.0 - kept);
            let shown = h.display_linear()[0][1] / exposure_from_ev100(t.adapted_ev100);
            // Each of the ten or so frames the history averages rounds to RGBA16F.
            assert!(
                (shown / held - 1.0).abs() < 1.5e-2,
                "{stops} stops, frame {f}: {shown} cd/m2 shown, {held} held"
            );
            (lit, next) = (next, t.pre_exposure);
        }
        assert_eq!(stepped, steps, "steps over {stops} stops");
    }
    assert_clean();
}

#[test]
fn debug_views() {
    let mut h = Harness::new(SIDE, SIDE / 2);
    let nits = 100.0f32;
    h.set_image(&vec![nits; h.pixels()]);
    let display = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
    // Half a stop above mid gray: an eighth of the way from green to red, at 85%, in Rec.709,
    // which PQ shows in Rec.2020.
    let ev100 = ev100_from_exposure(MID_GRAY * 0.5f32.exp2() / nits);
    let heatmap = ViewOutput {
        exposure: Exposure::Manual { ev100 },
        debug: OutputDebug::ExposureHeatmap,
        ..ViewOutput::default()
    };
    h.frame(1.0, &heatmap, Some(&display));
    let expected = rec709_to_rec2020([0.85 / 12.0, 0.85 * (1.0 - 0.9 / 12.0), 0.0])
        .as_vec3()
        .to_array();
    for p in h.display_linear() {
        for c in 0..3 {
            assert!(
                (p[c] - expected[c]).abs() < 2e-3,
                "{p:?} against {expected:?}"
            );
        }
    }

    let pattern = ViewOutput {
        debug: OutputDebug::Pattern(CalibrationPattern::PaperWhite { nits: 200.0 }),
        ..heatmap
    };
    h.frame(1.0, &pattern, Some(&display));
    let levels = CalibrationPattern::PaperWhite { nits: 200.0 }.levels(&display);
    let image = h.display_linear();
    let at = |x: u32, y: u32| image[(y * SIDE + x) as usize][0];
    let step = |v: f32| v / 1024.0;
    assert!((at(SIDE / 2, SIDE / 4) - levels.patch).abs() <= step(levels.patch));
    assert!((at(0, 0) - levels.surround).abs() <= step(levels.surround));
    assert_clean();
}

mod local_exposure {
    use orr_gpu::OutputFormat;
    use orr_output::{
        DisplayRequest, Exposure, LocalExposure, OutputDebug, ViewOutput, exposure_from_ev100,
        keyed_ev100, luminance_from_ev100,
    };
    use orr_scene::testing::assert_clean;
    use tests::output::Harness;

    use super::settle;

    /// EV100 `ev` with a quarter-stop checkerboard over it.
    fn checker(x: u32, y: u32, ev: f32) -> f32 {
        let d = if (x + y).is_multiple_of(2) {
            0.125
        } else {
            -0.125
        };
        luminance_from_ev100(ev + d)
    }

    fn with(strength: Option<f32>, output: &ViewOutput) -> ViewOutput {
        ViewOutput {
            local_exposure: strength.map(|strength| LocalExposure { strength }),
            ..output.clone()
        }
    }

    /// Manual exposure keying `ev100` to mid gray, shown linear.
    fn manual(ev100: f32) -> ViewOutput {
        ViewOutput {
            exposure: Exposure::Manual {
                ev100: keyed_ev100(ev100, 0.0),
            },
            debug: OutputDebug::Linear,
            ..ViewOutput::default()
        }
    }

    /// A quarter of sky, half middle ground and a quarter of deep shadow, each a
    /// quarter-stop checkerboard: with the meter on target, sky clips at the SDR peak and
    /// the shadow sits below 2^-10 of paper white.
    #[test]
    fn compresses_a_wide_scene() {
        let (w, h) = (256, 128);
        let mut harness = Harness::new(w, h);
        let mid = 10.0;
        let image: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (x, y)))
            .map(|(x, y)| {
                let ev = match y * 4 / h {
                    0 => mid + 3.2,
                    3 => mid - 11.8,
                    _ => mid,
                };
                checker(x, y, ev)
            })
            .collect();
        harness.set_image(&image);
        let sdr = DisplayRequest::default().resolve(&[OutputFormat::Sdr], None, false);
        let shares = |harness: &mut Harness, strength| {
            let output = with(strength, &ViewOutput::default());
            settle(harness, 1.0, &output);
            harness.frame(1.0, &output, Some(&sdr));
            let image = harness.display_linear();
            let n = image.len() as f32;
            let peak = image.iter().filter(|p| p[1] >= 0.99).count() as f32 / n;
            let dark = image.iter().filter(|p| p[1] < 2f32.powi(-10)).count() as f32 / n;
            (peak, dark)
        };
        let (peak, dark) = shares(&mut harness, None);
        assert!(
            peak > 0.05 && dark > 0.05,
            "global: {peak} at peak, {dark} dark"
        );
        let (peak, dark) = shares(&mut harness, Some(0.5));
        assert!(
            peak < 0.05 && dark < 0.05,
            "local: {peak} at peak, {dark} dark"
        );
        assert_clean();
    }

    #[test]
    fn keeps_an_image_of_uniform_base() {
        let (w, h) = (128, 96);
        let mut harness = Harness::new(w, h);
        let hdr = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
        // EV100 9 is a grid bin's center.
        let ev = 9.0;
        let uniform = vec![luminance_from_ev100(ev); harness.pixels()];
        let checkered: Vec<f32> = (0..h)
            .flat_map(|y| (0..w).map(move |x| checker(x, y, ev)))
            .collect();
        for image in [uniform, checkered] {
            harness.set_image(&image);
            let mut shown = |strength| {
                let output = with(strength, &manual(ev));
                harness.frame(1.0, &output, Some(&hdr));
                harness.frame(1.0, &output, Some(&hdr));
                harness.display_linear()
            };
            let global = shown(None);
            for strength in [0.5, 1.0] {
                for (a, b) in shown(Some(strength)).iter().zip(&global) {
                    let change = (a[1] / b[1] - 1.0).abs();
                    assert!(
                        change < 1e-3,
                        "strength {strength}: {} against {}",
                        a[1],
                        b[1]
                    );
                }
            }
        }
        assert_clean();
    }

    #[test]
    fn keeps_a_step_edge_sharp() {
        let (w, h) = (288, 64);
        let edge = 144;
        let mut harness = Harness::new(w, h);
        let hdr = DisplayRequest::default().resolve(&[OutputFormat::Hdr10Pq], None, false);
        // Grid bin centers, ten stops apart, with the pivot between them.
        let (low, high) = (5.0, 15.0);
        let image: Vec<f32> = (0..h)
            .flat_map(|_| (0..w).map(|x| luminance_from_ev100(if x < edge { low } else { high })))
            .collect();
        harness.set_image(&image);
        let output = with(Some(0.5), &manual(0.5 * (low + high)));
        harness.frame(1.0, &output, Some(&hdr));
        let t = harness.frame(1.0, &output, Some(&hdr));
        let s = exposure_from_ev100(t.adapted_ev100);
        let shown = harness.display_linear();
        // Stops each pixel moved from global exposure.
        let moved = |x: u32, y: u32| {
            let i = (y * w + x) as usize;
            (shown[i][1] / (image[i] * s)).log2()
        };
        let across = moved(w - 1, h / 2) - moved(0, h / 2) + (high - low);
        assert!(
            (across - 5.0).abs() < 0.05,
            "{across} stops across the edge"
        );
        for y in 0..h {
            for x in (0..w).filter(|&x| x.abs_diff(edge) > 64) {
                let side = if x < edge { 2.5 } else { -2.5 };
                let off = moved(x, y) - side;
                assert!(off.abs() < 0.1, "({x}, {y}): {off} EV from its side");
            }
        }
        assert_clean();
    }

    #[test]
    fn turning_it_off_frees_the_grid() {
        let mut harness = Harness::new(64, 64);
        harness.set_image(&vec![100.0; harness.pixels()]);
        harness.frame(1.0, &with(Some(0.5), &ViewOutput::default()), None);
        assert!(harness.output().local_exposure_bytes() > 0);
        harness.frame(1.0, &ViewOutput::default(), None);
        assert_eq!(harness.output().local_exposure_bytes(), 0);
        assert_clean();
    }
}
