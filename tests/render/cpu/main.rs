//! The render area's checks that need no GPU: the pinned playlists' manifests, which scenes
//! cover what orr cooks, the gates' noise and CIELAB, the temporal shots' error and windows, and
//! the HTML report's rendering, results and images.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::BufReader;
use std::process::ExitCode;

use orr::lighting::path_may;
use orr::scene::path_may2;
use orr_color::luminance;
use tests::libtest::Args;
use tests::render::compare::Then;
use tests::render::gates::{
    Channel, Expected, FlipGate, Gate, GateState, Measured, Patch, REAL_TIME, REFERENCE, Region,
    Truth, Verdict, cielab, mean_over, measure, noise,
};
use tests::render::image::Image;
use tests::render::known;
use tests::render::report::{
    KnownNote, ModeImages, ModeReport, OracleAgreement, RunReport, SceneReport, ShotRatio,
    ShotReport, StepResponse, StepSample, problem_lines, render_html, render_results,
    write_mode_images,
};
use tests::render::run::{Outcome, RunKind, Tally};
use tests::render::shot::{ColdRuns, Frozen, Shot, Trace, Windows, judge as judge_shot};
use tests::render::single_frame::{self, Figure, SingleFrame, Tile};
use tests::render::{coverage, masks, scenes};

type Check = fn() -> Outcome;

fn main() -> ExitCode {
    let args = Args::from_env();
    let checks: [(&str, Check); 17] = [
        ("playlists_load", playlists_load),
        ("coverage_names_real_scenes", coverage_names_real_scenes),
        (
            "known_differences_name_real_scenes_and_gates",
            known_differences_name_real_scenes_and_gates,
        ),
        (
            "a_known_difference_holds_at_its_figure_and_fails_off_it",
            a_known_difference_holds_at_its_figure_and_fails_off_it,
        ),
        (
            "region_noise_reads_a_known_variance_and_fails_a_biased_tile",
            region_noise_reads_a_known_variance_and_fails_a_biased_tile,
        ),
        (
            "the_worst_patch_fails_a_dark_rim_the_tiles_pass",
            the_worst_patch_fails_a_dark_rim_the_tiles_pass,
        ),
        (
            "flip_gate_passes_noise_and_fails_a_wrong_patch",
            flip_gate_passes_noise_and_fails_a_wrong_patch,
        ),
        ("cielab_reads_known_colors", cielab_reads_known_colors),
        (
            "shot_error_takes_out_the_reference_noise",
            shot_error_takes_out_the_reference_noise,
        ),
        (
            "ghosting_reads_how_far_a_picture_trails",
            ghosting_reads_how_far_a_picture_trails,
        ),
        (
            "shot_frames_map_to_their_states_and_windows",
            shot_frames_map_to_their_states_and_windows,
        ),
        (
            "a_shot_s_view_travels_between_its_cameras",
            a_shot_s_view_travels_between_its_cameras,
        ),
        (
            "single_frame_error_reads_the_frames_noise_without_the_references",
            single_frame_error_reads_the_frames_noise_without_the_references,
        ),
        (
            "single_frame_noise_follows_a_tile_s_rare_bright_frames",
            single_frame_noise_follows_a_tile_s_rare_bright_frames,
        ),
        (
            "masks_fail_a_bit_no_scene_sets_and_an_untrue_exemption",
            masks_fail_a_bit_no_scene_sets_and_an_untrue_exemption,
        ),
        (
            "report_renders_cards_shots_and_coverage",
            report_renders_cards_shots_and_coverage,
        ),
        (
            "report_images_encode_and_amplify_differences",
            report_images_encode_and_amplify_differences,
        ),
    ];
    let mut tally = Tally::default();
    for (name, check) in checks {
        if !args.takes_name(name) {
            continue;
        }
        if args.list {
            Tally::list(name);
        } else {
            tally.add(name, &check(), &[]);
        }
    }
    if args.list {
        ExitCode::SUCCESS
    } else {
        tally.finish()
    }
}

/// Every scene header of the quick and complete playlists loads and holds together.
fn playlists_load() -> Outcome {
    for complete in [false, true] {
        match scenes(complete) {
            Ok((_, broken)) if !broken.is_empty() => {
                let all: Vec<String> = broken.into_iter().map(|b| b.error).collect();
                return Outcome::Failed(all.join("; "));
            }
            Ok(_) => {}
            Err(e) => return Outcome::Failed(e),
        }
    }
    Outcome::Ok
}

/// Every scene the coverage table names, and every scene waiting to render, is in the complete
/// playlist.
fn coverage_names_real_scenes() -> Outcome {
    let scenes = match scenes(true) {
        Ok((s, _)) => s,
        Err(e) => return Outcome::Failed(e),
    };
    let absent = |path: &str| !scenes.iter().any(|s| s.path == path);
    let missing: Vec<String> = coverage::table()
        .into_iter()
        .filter_map(|(field, cover)| match cover {
            coverage::Cover::By(paths) => Some((field, paths)),
            _ => None,
        })
        .flat_map(|(field, paths)| {
            paths
                .iter()
                .filter(|path| absent(path))
                .map(move |path| format!("{field}: {path}"))
        })
        .chain(
            coverage::WAITING
                .iter()
                .filter(|(path, _)| absent(path))
                .map(|(path, _)| format!("waiting: {path}")),
        )
        .collect();
    if missing.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(format!("no such scene for {}", missing.join(", ")))
    }
}

/// Every known difference is written whole, once per scene, and names a scene of the complete
/// playlist that its reference renders gate, and gates that scene has. Each figure is past two
/// thirds of its threshold: held to half its figure, a smaller one allows nothing its gate fails
/// without it.
fn known_differences_name_real_scenes_and_gates() -> Outcome {
    let differences = match known::differences() {
        Ok(d) => d,
        Err(e) => return Outcome::Failed(e),
    };
    let scenes = match scenes(true) {
        Ok((s, _)) => s,
        Err(e) => return Outcome::Failed(e),
    };
    let mut wrong = Vec::new();
    for (i, d) in differences.iter().enumerate() {
        wrong.extend(known::check(d));
        if differences[..i].iter().any(|e| e.scene == d.scene) {
            wrong.push(format!("{}: listed twice", d.scene));
        }
        let Some(scene) = scenes.iter().find(|s| s.path == d.scene) else {
            wrong.push(format!("{}: no such scene", d.scene));
            continue;
        };
        let h = &scene.header;
        if !matches!(h.oracle, tests::render::scene::Oracle::Rendered) {
            wrong.push(format!("{}: compares with a closed form", d.scene));
        }
        let [t, _] = h.gates.thresholds(false);
        let regions = Region::all(&h.regions, h.extent);
        for (name, figure) in &d.expected {
            let plain = regions.iter().any(|r| &r.name == name && r.white.is_none());
            let (size, limit) = if name == known::FLIP {
                (figure.channels()[0], t.flip_p99)
            } else if plain {
                let x = figure.channels().map(f64::abs);
                (x[0].max(x[1]).max(x[2]), t.region_tolerance)
            } else {
                wrong.push(format!("{}: no gate {name}", d.scene));
                continue;
            };
            let least = limit * 2.0 / 3.0;
            if size <= least {
                wrong.push(format!(
                    "{}: {name} expects {size}, not past {least}",
                    d.scene
                ));
            }
        }
    }
    if wrong.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(wrong.join("; "))
    }
}

/// A gate at a known difference's figures reads known, and the verdict lists it; the same gate
/// with the difference gone, grown past the threshold, or moved in one channel only, fails.
fn a_known_difference_holds_at_its_figure_and_fails_off_it() -> Outcome {
    let expected = [0.08, 0.06, 0.02];
    let gate = |expected: [f64; 3], bias: [f64; 3]| Gate {
        expected: Some(Expected {
            figure: expected,
            within: expected.iter().fold(0.0, |a: f64, x| a.max(x.abs())) / 2.0,
        }),
        ..Gate::of_channels(
            "tile 2,3".into(),
            bias.map(|bias| Channel { bias, noise: 0.001 }),
        )
    };
    let measured = |g: Gate| Measured {
        flip_mean: 0.01,
        flip: FlipGate {
            error: 0.02,
            floor: 0.001,
            floor_high: 0.0011,
            expected: None,
        },
        regions: vec![g],
        colors: Vec::new(),
        patch: None,
    };
    let t = REFERENCE.region_tolerance;
    // Near the threshold, where a vanished difference is within it of its figure.
    let small = [0.004, -0.012, 0.002];
    let cases = [
        (expected, [0.083, 0.058, 0.021], GateState::Known),
        (expected, [0.0; 3], GateState::Fail),
        (expected, expected.map(|x| x + 3.0 * t), GateState::Fail),
        (expected, expected.map(|x| -x), GateState::Fail),
        // Red, the worst channel, holds while green strays.
        (expected, [0.08, 0.06 - 3.0 * t, 0.02], GateState::Fail),
        (small, [0.005, -0.0115, 0.002], GateState::Known),
        (small, [0.0; 3], GateState::Fail),
    ];
    let mut wrong = Vec::new();
    for (expected, bias, want) in cases {
        let g = gate(expected, bias);
        let state = g.state(t);
        let verdict = tests::render::gates::judge(&measured(g), &REFERENCE);
        let agrees = match want {
            GateState::Known => matches!(&verdict, Verdict::Known(why) if why.contains("tile 2,3")),
            _ => matches!(verdict, Verdict::Fail(_)),
        };
        if state != want || !agrees {
            wrong.push(format!(
                "bias {bias:?} expecting {expected:?}: {state:?}, {verdict:?}, not {want:?}"
            ));
        }
    }
    if wrong.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(wrong.join("; "))
    }
}

/// The extent of the gates' synthetic images.
const EXTENT: [u32; 2] = [256, 256];

fn hash(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^ (x >> 16)
}

/// Draw `i` of stream `stream` from the standard normal distribution, by Box–Muller.
fn normal(stream: u32, i: u32) -> f64 {
    let s = hash(stream);
    let u = |k: u32| (f64::from(hash(s ^ hash(2 * i + k))) + 0.5) / 4_294_967_296.0;
    (-2.0 * u(0).ln()).sqrt() * (std::f64::consts::TAU * u(1)).cos()
}

/// The quick scenes' masks must set every bit that isn't exempt, and may set none that is, but one
/// that only some devices set.
fn masks_fail_a_bit_no_scene_sets_and_an_untrue_exemption() -> Outcome {
    let scenes = match scenes(false) {
        Ok((s, _)) => s,
        Err(e) => return Outcome::Failed(e),
    };
    let quick: Vec<_> = scenes.iter().collect();
    let check = |mask: u128| {
        let masks: Vec<(String, u128)> = quick.iter().map(|s| (s.name(), mask)).collect();
        masks::check(&quick, &masks)
    };
    let needed = masks::BITS
        .iter()
        .filter(|b| b.exempt.is_none())
        .fold(0, |mask, b| mask | b.mask);
    if !matches!(check(needed), Outcome::Ok) {
        return Outcome::Failed(format!("{:?} with every bit needed", check(needed)));
    }
    for b in masks::BITS {
        let outcome = check(needed ^ b.mask);
        let right = match &outcome {
            Outcome::Ok => b.by_device,
            Outcome::Failed(why) => !b.by_device && why.contains(b.name),
            _ => false,
        };
        if !right {
            return Outcome::Failed(format!("{} flipped: {outcome:?}", b.name));
        }
    }
    Outcome::Ok
}

/// A smooth image of a gray ramp across and a warm one down, about 1 cd/m2.
fn smooth() -> Image {
    let [w, h] = EXTENT;
    let rgb = (0..h)
        .flat_map(|y| {
            (0..w).map(move |x| {
                let (u, v) = (x as f32 / w as f32, y as f32 / h as f32);
                [
                    0.6 + 0.6 * u + 0.3 * v,
                    0.6 + 0.6 * u,
                    0.6 + 0.6 * u - 0.3 * v,
                ]
            })
        })
        .collect();
    Image { size: EXTENT, rgb }
}

/// `image` with independent normal noise of deviation `sigma` added to every channel.
fn noisy(image: &Image, sigma: f64, stream: u32) -> Image {
    let rgb = image
        .rgb
        .iter()
        .enumerate()
        .map(|(p, px)| {
            std::array::from_fn(|c| {
                (f64::from(px[c]) + sigma * normal(stream, 3 * p as u32 + c as u32)) as f32
            })
        })
        .collect();
    Image {
        size: image.size,
        rgb,
    }
}

/// `image` with independent normal noise of deviation `sigma` added to every pixel, the same in
/// each of its channels.
fn gray_noisy(image: &Image, sigma: f64, stream: u32) -> Image {
    let rgb = image
        .rgb
        .iter()
        .enumerate()
        .map(|(p, px)| {
            let n = sigma * normal(stream, p as u32);
            px.map(|v| (f64::from(v) + n) as f32)
        })
        .collect();
    Image {
        size: image.size,
        rgb,
    }
}

/// `image` with the pixels of `rect` scaled by `k`.
fn scaled(image: &Image, rect: [u32; 4], k: f32) -> Image {
    let mut out = image.clone();
    for y in rect[1]..rect[3] {
        for x in rect[0]..rect[2] {
            let p = (y * image.size[0] + x) as usize;
            out.rgb[p] = out.rgb[p].map(|v| v * k);
        }
    }
    out
}

/// A gray image of luminance `level` with independent normal noise of deviation `sigma`, the
/// same in every channel so that its luminance holds all of it.
fn gray(level: f64, sigma: f64, stream: u32) -> Image {
    let [w, h] = EXTENT;
    let rgb = (0..w * h)
        .map(|p| [(level + sigma * normal(stream, p)) as f32; 3])
        .collect();
    Image { size: EXTENT, rgb }
}

/// A frame's error against two noisy reference halves reads the frame's own noise alone: their
/// noise, which the squared error against their mean would add, is taken out.
fn shot_error_takes_out_the_reference_noise() -> Outcome {
    let reference = Frozen::new([&gray(1.0, 0.1, 1), &gray(1.0, 0.1, 2)]);
    let frame = tests::render::shot::luminances(gray(1.0, 0.05, 3).rgb);
    let mut trace = Trace::new(0, EXTENT[0]);
    if let Err(e) = trace.add(frame, &reference, None) {
        return Outcome::Failed(e);
    }
    // The frame's variance over the reference plus the floor of 1% of its mean, squared; the
    // sum over 65536 pixels holds it to about 1e-4.
    let expected = 0.05f64.powi(2) / 1.01f64.powi(2);
    match trace.error[0] {
        e if (e - expected).abs() < 3e-4 => Outcome::Ok,
        e => Outcome::Failed(format!("error {e}, not {expected:.5}")),
    }
}

/// Of dark stripes that move a pixel a frame, a picture mixed from this frame and the one before
/// trails by the share of the older one, and a picture of its own frame doesn't, however noisy the
/// references are.
fn ghosting_reads_how_far_a_picture_trails() -> Outcome {
    let [w, h] = EXTENT;
    // `shares` of the stripes as they were 0, 1, ... frames before frame 17.
    let stripes = |shares: &[(i32, f32)], sigma: f64, stream: u32| {
        let level = |p: u32| {
            shares.iter().map(move |&(back, share)| {
                let dark = ((p % w) as i32 + back).rem_euclid(16) < 5;
                share * if dark { 0.5 } else { 1.0 }
            })
        };
        let rgb = (0..w * h).map(|p| [level(p).sum(); 3]).collect();
        gray_noisy(&Image { size: EXTENT, rgb }, sigma, stream)
    };
    let reference = |back: i32, stream: u32| {
        let [a, b] = [stream, stream + 1].map(|s| stripes(&[(back, 1.0)], 0.05, s));
        Frozen::new([&a, &b])
    };
    let (now, before) = (reference(0, 1), reference(1, 3));
    let shot = serde_json::json!({
        "frames": 50,
        "references": [0, 17],
        "events": { "slide": { "frame": 16, "until": 17 } },
    });
    let shot: Shot = match serde_json::from_value(shot) {
        Ok(s) => s,
        Err(e) => return Outcome::Failed(e.to_string()),
    };
    for (shares, want) in [(&[(0, 1.0)][..], 0.0), (&[(0, 0.7), (1, 0.3)][..], 0.3)] {
        let mut trace = Trace::new(17, w);
        let frame = tests::render::shot::luminances(stripes(shares, 0.02, 5).rgb);
        if let Err(e) = trace.add(frame, &now, Some(&before)) {
            return Outcome::Failed(e);
        }
        match Trace::ghosting(&[trace], &shot.events[0]) {
            Some(g) if (g - want).abs() < 0.02 => {}
            g => return Outcome::Failed(format!("{shares:?} trails by {g:?}, not {want}")),
        }
    }
    Outcome::Ok
}

/// A camera with an `until` is traveled to, from the pose at the event's frame to the camera's own
/// at `until`, each still, and isn't a cut; back to the first camera likewise.
fn a_shot_s_view_travels_between_its_cameras() -> Outcome {
    let shot: Shot = match serde_json::from_value(serde_json::json!({
        "frames": 128,
        "camera": "/A",
        "references": (0..=88).collect::<Vec<u32>>(),
        "events": {
            "out": { "frame": 32, "until": 40, "camera": "/B" },
            "back": { "frame": 80, "until": 88, "camera": "/A" },
        },
    })) {
        Ok(s) => s,
        Err(e) => return Outcome::Failed(e.to_string()),
    };
    if let Some(e) = shot.events.iter().find(|e| e.cold()) {
        return Outcome::Failed(format!("{} counts as a cut", e.name));
    }
    let b = || Some("/B".to_owned());
    for (f, camera, travel) in [
        (32, None, None),
        (34, None, Some((b(), 0.25))),
        (40, b(), None),
        (86, b(), Some((None, 0.75))),
        (88, None, None),
    ] {
        let state = shot.state(f);
        if (&state.camera, &state.travel) != (&camera, &travel) {
            return Outcome::Failed(format!("frame {f} is at {state:?}"));
        }
        if shot.moved(f) != (f != 32) {
            return Outcome::Failed(format!("frame {f} moved: {}", shot.moved(f)));
        }
    }
    Outcome::Ok
}

/// A shot's frames take the reference of their state, a light back at its authored scale
/// sharing frame 0's; its windows sit around each event; events too close together are refused;
/// and its ratios pool each window's frames, a cold start's over all its runs with their ratios'
/// standard error as its noise.
fn shot_frames_map_to_their_states_and_windows() -> Outcome {
    let shot = |down: u32| -> Result<Shot, String> {
        serde_json::from_value(serde_json::json!({
            "frames": 112,
            "references": [0, 32],
            "events": {
                "up": { "frame": 32, "light": "/L", "scale": 10.0 },
                "down": { "frame": down, "light": "/L", "scale": 1.0, "reset": true },
            },
        }))
        .map_err(|e| e.to_string())
    };
    if shot(64).is_ok() {
        return Outcome::Failed("an event 32 frames after another is accepted".into());
    }
    let shot = match shot(72) {
        Ok(s) => s,
        Err(e) => return Outcome::Failed(e),
    };
    let of = match shot.reference_of() {
        Ok(of) => of,
        Err(e) => return Outcome::Failed(e),
    };
    let want = |f: u32| usize::from((32..72).contains(&f));
    if let Some(f) = (0..112).find(|&f| of[f as usize] != want(f)) {
        return Outcome::Failed(format!("frame {f} takes reference {:?}", of[f as usize]));
    }
    let windows = Windows {
        before: (16, 32),
        recovery: (32, 49),
        settled: (56, 72),
    };
    if shot.windows(0) != windows {
        return Outcome::Failed(format!("the up event's windows are {:?}", shot.windows(0)));
    }
    let trace = |error: f64| {
        let mut t = Trace::new(0, EXTENT[0]);
        t.error = vec![error; 112];
        t.flicker = vec![Some(error); 112];
        t
    };
    // The shipping stack's recoveries sum to 16 a run and its cold starts' to 16, 16, 32 and 32:
    // pooled 64/96 = 2/3, each run 16/3 off 2/3 of its cold start, so the standard error is
    // √(4 (16/3)² / (4 · 3)) over the mean cold start, 24: 2/(9√3).
    let cold = ColdRuns {
        shipping: vec![trace(1.0); 4],
        starts: BTreeMap::from([(1, [1.0, 1.0, 2.0, 2.0].map(trace).to_vec())]),
    };
    let ratios = match judge_shot(
        &shot,
        &[trace(1.0), trace(1.0)],
        &[trace(2.0), trace(2.0)],
        &cold,
    ) {
        Ok(r) => r,
        Err(e) => return Outcome::Failed(e),
    };
    if ratios.len() != 9 {
        return Outcome::Failed(format!("{} ratios, not 9", ratios.len()));
    }
    let (cold, rest): (Vec<_>, Vec<_>) = ratios.iter().partition(|r| r.gate.name == "cold start");
    let want = (2.0 / 3.0, 2.0 / (9.0 * 3f64.sqrt()));
    match (
        cold.as_slice(),
        rest.iter()
            .find(|r| (r.gate.error - 0.5).abs() > 1e-12 || r.gate.noise != 0.0),
    ) {
        (_, Some(r)) => Outcome::Failed(format!("{r:?}")),
        ([c], None)
            if (c.gate.error - want.0).abs() < 1e-12 && (c.gate.noise - want.1).abs() < 1e-12 =>
        {
            Outcome::Ok
        }
        _ => Outcome::Failed(format!("cold starts {cold:?}, not {want:?}")),
    }
}

/// Region noise against a known variance: two runs' per-pixel spread gives the standard error
/// of their mean, as a median over the tiles. At that noise every tile passes, and a 5% bias in
/// one tile fails that tile alone.
fn region_noise_reads_a_known_variance_and_fails_a_biased_tile() -> Outcome {
    // Each run's per-pixel deviation.
    const SIGMA: f64 = 0.05;
    let truth = smooth();
    let regions = Region::all(&BTreeMap::new(), EXTENT);
    let pixels = |r: &Region| f64::from((r.rect[2] - r.rect[0]) * (r.rect[3] - r.rect[1]));
    let expected: Vec<f64> = regions
        .iter()
        .map(|r| SIGMA / (2.0 * pixels(r)).sqrt() / luminance(mean_over(&truth, r.rect)))
        .collect();
    let a = noisy(&truth, SIGMA, 1);
    let b = noisy(&truth, SIGMA, 2);
    let mut ratios: Vec<f64> = noise([&a, &b], &truth, &regions)
        .iter()
        .zip(&expected)
        .flat_map(|(n, e)| n.map(|n| n / e))
        .collect();
    ratios.sort_by(f64::total_cmp);
    let median = ratios[ratios.len() / 2];
    if (median - 1.0).abs() > 0.1 {
        return Outcome::Failed(format!("runs' noise reads {median} of the standard error"));
    }

    let truth_only = Truth {
        image: &truth,
        halves: None,
    };
    let t = REFERENCE.region_tolerance;
    let states = |a: &Image, b: &Image| -> Vec<(String, GateState)> {
        let (m, _) = measure([a, b], &truth_only, &regions, &[]);
        m.regions
            .iter()
            .map(|g| (g.name.clone(), g.state(t)))
            .collect()
    };
    let unclean: Vec<_> = states(&a, &b)
        .into_iter()
        .filter(|(_, s)| *s != GateState::Pass)
        .collect();
    if !unclean.is_empty() {
        return Outcome::Failed(format!("unbiased runs don't pass {unclean:?}"));
    }
    let rect = regions
        .iter()
        .find(|r| r.name == "tile 3,4")
        .expect("the grid's tile")
        .rect;
    let failed: Vec<String> = states(&scaled(&a, rect, 1.05), &scaled(&b, rect, 1.05))
        .into_iter()
        .filter(|(_, s)| *s == GateState::Fail)
        .map(|(name, _)| name)
        .collect();
    if failed != ["tile 3,4"] {
        return Outcome::Failed(format!("a 5% bias in tile 3,4 fails {failed:?}"));
    }
    Outcome::Ok
}

/// A disk that loses light toward its rim, as a glass sphere whose paths are cut short does, passes
/// every tile, and its worst patch, on the rim, fails. Unbiased runs' worst patch passes at any
/// noise, and so does the disk's under noise that hides it.
fn the_worst_patch_fails_a_dark_rim_the_tiles_pass() -> Outcome {
    const CENTER: [f64; 2] = [128.0, 128.0];
    const RADIUS: f64 = 47.0;
    let truth = smooth();
    let mut dark = truth.clone();
    for (i, px) in dark.rgb.iter_mut().enumerate() {
        let i = i as u32;
        let at = [i % EXTENT[0], i / EXTENT[0]].map(|v| f64::from(v) + 0.5);
        let r = (at[0] - CENTER[0]).hypot(at[1] - CENTER[1]) / RADIUS;
        if r < 1.0 {
            *px = px.map(|v| v * (1.0 - 0.07 * r.powi(4)) as f32);
        }
    }
    let regions = Region::all(&BTreeMap::new(), EXTENT);
    let reference = Truth {
        image: &truth,
        halves: None,
    };
    let t = REAL_TIME;
    for (image, sigma, want) in [
        (&truth, 0.05, GateState::Pass),
        (&truth, 1.0, GateState::Pass),
        (&dark, 0.05, GateState::Fail),
        (&dark, 1.0, GateState::Pass),
    ] {
        let runs = [noisy(image, sigma, 1), noisy(image, sigma, 2)];
        let (m, _) = measure([&runs[0], &runs[1]], &reference, &regions, &[]);
        let failed = |g: &&Gate| g.state(t.region_tolerance) == GateState::Fail;
        if let Some(g) = m.regions.iter().find(failed) {
            return Outcome::Failed(format!("at noise {sigma}, a tile fails: {g:?}"));
        }
        let Some(patch) = &m.patch else {
            return Outcome::Failed("no patch".into());
        };
        let state = Patch::state(&patch.gate, t.patch_tolerance);
        if state != want {
            return Outcome::Failed(format!(
                "at noise {sigma}, {state:?}, not {want:?}: {patch:?}"
            ));
        }
        let verdict = tests::render::gates::judge(&m, &t);
        let named = matches!(&verdict, Verdict::Fail(why) if why.contains(&patch.gate.name));
        if named != (want == GateState::Fail) {
            return Outcome::Failed(format!("at noise {sigma}, the verdict is {verdict:?}"));
        }
    }
    Outcome::Ok
}

/// Single frames with a known deviation against a reference mean of two runs as noisy, their
/// channels' noise alike, as one path's is: each tile's RMS error reads the frames' deviation
/// alone, the reference mean's own variance reads half its runs', both over seeds, and each
/// tile's stated noise is the spread of its mean square over them.
fn single_frame_error_reads_the_frames_noise_without_the_references() -> Outcome {
    const SIGMA: f64 = 0.05;
    const SEEDS: u32 = 12;
    let truth = smooth();
    let measured: Vec<SingleFrame> = (0..SEEDS)
        .map(|seed| {
            let stream = |k: u32| 1000 * seed + k;
            let reference = [
                gray_noisy(&truth, SIGMA, stream(1)),
                gray_noisy(&truth, SIGMA, stream(2)),
            ];
            let frames = |run: u32| -> Vec<Image> {
                (0..single_frame::FRAMES)
                    .map(|f| gray_noisy(&truth, SIGMA, stream(100 * run + f + 3)))
                    .collect()
            };
            let singles = [frames(1), frames(2)];
            single_frame::measure(
                [&singles[0], &singles[1]],
                single_frame::GAP,
                [&reference[0], &reference[1]],
                1.0,
            )
        })
        .collect();
    let regions = Region::all(&BTreeMap::new(), EXTENT);
    let mut worst = (String::new(), 0.0_f64);
    let mut noise_ratios = Vec::new();
    for (i, region) in regions.iter().enumerate() {
        let d = luminance(mean_over(&truth, region.rect));
        let n = f64::from(SEEDS);
        let over_seeds = |f: &dyn Fn(&Figure) -> f64| -> f64 {
            measured.iter().map(|m| f(&m.tiles[i].figure)).sum::<f64>() / n
        };
        let ratios = [
            over_seeds(&|f| f.mean_square) / (SIGMA / d).powi(2),
            over_seeds(&|f| f.reference_rms.powi(2)) / ((SIGMA / d).powi(2) / 2.0),
        ];
        for r in ratios {
            if (r - 1.0).abs() > worst.1 {
                worst = (format!("{}: {ratios:?}", region.name), (r - 1.0).abs());
            }
        }
        let squares: Vec<f64> = measured
            .iter()
            .map(|m| m.tiles[i].figure.mean_square)
            .collect();
        let mean = squares.iter().sum::<f64>() / n;
        let spread = (squares.iter().map(|s| (s - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let stated = measured
            .iter()
            .map(|m| m.tiles[i].figure.noise)
            .sum::<f64>()
            / n;
        noise_ratios.push(spread / stated);
    }
    if worst.1 > 0.05 {
        return Outcome::Failed(format!(
            "a tile's mean square error and reference variance read {} of the variances",
            worst.0
        ));
    }
    noise_ratios.sort_by(f64::total_cmp);
    let median = noise_ratios[noise_ratios.len() / 2];
    if (median - 1.0).abs() > 0.2 {
        return Outcome::Failed(format!(
            "tiles' mean squares spread {median} times their stated noise over seeds"
        ));
    }
    Outcome::Ok
}

/// Single frames as in the check before, but one in eight holds a bright 4x4 patch in tile 3,4,
/// as a firefly makes: that tile's stated noise follows the spread of its mean square over seeds,
/// which the other tiles' runs, pooled, understate.
fn single_frame_noise_follows_a_tile_s_rare_bright_frames() -> Outcome {
    const SIGMA: f64 = 0.05;
    const SEEDS: u32 = 48;
    const FIREFLY: f32 = 0.8;
    let truth = smooth();
    let regions = Region::all(&BTreeMap::new(), EXTENT);
    let Some((i, rect)) = regions
        .iter()
        .enumerate()
        .find(|(_, r)| r.name == "tile 3,4")
        .map(|(i, r)| (i, r.rect))
    else {
        return Outcome::Failed("no tile 3,4".into());
    };
    let figures: Vec<Figure> = (0..SEEDS)
        .map(|seed| {
            let stream = |k: u32| 1000 * seed + k;
            let reference = [
                gray_noisy(&truth, SIGMA, stream(1)),
                gray_noisy(&truth, SIGMA, stream(2)),
            ];
            let frames = |run: u32| -> Vec<Image> {
                (0..single_frame::FRAMES)
                    .map(|f| {
                        let k = stream(100 * run + f + 3);
                        let mut image = gray_noisy(&truth, SIGMA, k);
                        if hash(k ^ 0x5bd1_e995).is_multiple_of(8) {
                            for y in rect[1]..rect[1] + 4 {
                                for x in rect[0]..rect[0] + 4 {
                                    let p = (y * EXTENT[0] + x) as usize;
                                    image.rgb[p] = image.rgb[p].map(|v| v + FIREFLY);
                                }
                            }
                        }
                        image
                    })
                    .collect()
            };
            let singles = [frames(1), frames(2)];
            single_frame::measure(
                [&singles[0], &singles[1]],
                single_frame::GAP,
                [&reference[0], &reference[1]],
                1.0,
            )
            .tiles[i]
                .figure
        })
        .collect();
    let n = f64::from(SEEDS);
    let mean = figures.iter().map(|f| f.mean_square).sum::<f64>() / n;
    let spread = (figures
        .iter()
        .map(|f| (f.mean_square - mean).powi(2))
        .sum::<f64>()
        / (n - 1.0))
        .sqrt();
    let stated = figures.iter().map(|f| f.noise).sum::<f64>() / n;
    let ratio = spread / stated;
    if !(0.67..=1.5).contains(&ratio) {
        return Outcome::Failed(format!(
            "tile 3,4's mean square spreads {ratio} times its stated noise over seeds"
        ));
    }
    Outcome::Ok
}

/// The HDR-FLIP gate against a reference that is itself the mean of two noisy halves, with a
/// patch of 2% of the pixels too bright: runs with little noise pass without it and fail with it;
/// where the noise floor is over the threshold they can't pass, and the patch fails while it
/// stands above the floor. A reference as noisy as the runs raises the floor with them. A
/// uniform error within the threshold stays within the fail bound under noise.
fn flip_gate_passes_noise_and_fails_a_wrong_patch() -> Outcome {
    let truth = smooth();
    let regions = Region::all(&BTreeMap::new(), EXTENT);
    let t = REFERENCE.flip_p99;
    let patch = [100, 100, 136, 136];
    let whole = [0, 0, EXTENT[0], EXTENT[1]];
    let cases = [
        (0.005, 0.01, patch, 1.0, GateState::Pass),
        (0.005, 0.01, patch, 1.4, GateState::Fail),
        (0.005, 0.1, patch, 1.0, GateState::Underpowered),
        (0.005, 0.1, patch, 1.4, GateState::Fail),
        // Under the floor, the patch doesn't move the p99.
        (0.005, 0.2, patch, 1.2, GateState::Underpowered),
        (0.1, 0.1, patch, 1.0, GateState::Underpowered),
        // A uniform 3% reads about 0.045 alone, within the threshold. It composes with the
        // noise under quadrature, so noise doesn't push it past the fail bound.
        (0.005, 0.001, whole, 1.03, GateState::Pass),
        (0.005, 0.02, whole, 1.03, GateState::Underpowered),
    ];
    for (reference_sigma, sigma, rect, k, want) in cases {
        let (r0, r1) = (
            noisy(&truth, reference_sigma, 3),
            noisy(&truth, reference_sigma, 4),
        );
        let reference = Image::mean(&[&r0, &r1]);
        let a = scaled(&noisy(&truth, sigma, 5), rect, k);
        let b = scaled(&noisy(&truth, sigma, 6), rect, k);
        let truth = Truth {
            image: &reference,
            halves: Some([&r0, &r1]),
        };
        let g = measure([&a, &b], &truth, &regions, &[]).0.flip;
        let state = g.state(t);
        if state != want {
            return Outcome::Failed(format!(
                "reference noise {reference_sigma}, noise {sigma}, {rect:?} at {k}: {state:?}, \
                 {g:?} against {t}, not {want:?}"
            ));
        }
    }
    Outcome::Ok
}

/// The color gate's CIELAB: D65 at its white is L* 100 with no hue, and Rec.709's red is the
/// published (53.24, 80.09, 67.20).
fn cielab_reads_known_colors() -> Outcome {
    let red = orr_color::rec709_to_rec2020([20.0, 0.0, 0.0]).to_array();
    let cases = [
        ([50.0; 3], 50.0, [100.0, 0.0, 0.0]),
        (red, 20.0, [53.24, 80.09, 67.20]),
    ];
    for (rgb, white, want) in cases {
        let got = cielab(rgb, white);
        if (0..3).any(|c| (got[c] - want[c]).abs() > 0.01) {
            return Outcome::Failed(format!("{rgb:?} at white {white}: {got:?}, not {want:?}"));
        }
    }
    Outcome::Ok
}

/// Verifies scene ordering (failures, not assessed, passes), provisional-reference tagging, image
/// views, problems and the overlays' data, predicted mask decoding, shots, the coverage list, and
/// HTML escaping.
fn report_renders_cards_shots_and_coverage() -> Outcome {
    let mask_cornell = u128::from(path_may::MAY_CACHE) | u128::from(path_may::MAY_LOCAL);
    let mask_dome = (u128::from(path_may2::MAY2_DOMES)) << 32;

    let pass_scene = SceneReport {
        path: "materials/color_chart".into(),
        name: "S04 materials/color_chart".into(),
        doc: Some("S04: ColorChecker chart read as sRGB and Display P3.".into()),
        tags: vec!["quick".into(), "color".into()],
        extent: Some([256, 256]),
        outcome: Outcome::Ok,
        oracle: Some(OracleAgreement::SingleOracle {
            oracle: "Karma".into(),
            provisional: true,
            replicas: Some(2),
            max_region_noise: Some(0.001),
        }),
        cook_seconds: Some(0.02),
        reference: Some(ModeReport {
            label: "orr reference vs Karma".into(),
            reference_label: "Karma".into(),
            candidate_label: "orr reference".into(),
            verdict: Verdict::Pass,
            provisional: true,
            thresholds: REFERENCE,
            override_reason: None,
            known: None,
            measured: Some(Measured {
                flip_mean: 0.005,
                flip: FlipGate {
                    error: 0.012,
                    floor: 0.003,
                    floor_high: 0.0033,
                    expected: None,
                },
                regions: vec![Gate {
                    name: "tile 0,0".into(),
                    error: 0.002,
                    bias: Some(-0.002),
                    noise: 0.0005,
                    channels: None,
                    expected: None,
                }],
                colors: vec![Gate {
                    name: "dark_skin".into(),
                    error: 0.25,
                    bias: None,
                    noise: 0.05,
                    channels: None,
                    expected: None,
                }],
                patch: None,
            }),
            settle_frames: Some(9),
            ms_per_frame: Some(1.1),
            path_mask: Some(mask_dome),
            images: Some(ModeImages {
                reference: Some("images/materials_color_chart/reference-reference.png".into()),
                orr: Some("images/materials_color_chart/reference-orr.png".into()),
                diff_16x: Some("images/materials_color_chart/reference-diff16x.png".into()),
                flip_heatmap: Some("images/materials_color_chart/reference-flip.png".into()),
            }),
            single_frame: None,
            earlier: None,
        }),
        real_time: None,
        real_time_vs_reference: None,
        regions: vec![
            region("tile 0,0", [0, 0, 32, 32]),
            region("dark_skin", [8, 8, 24, 24]),
        ],
        error: None,
    };

    let unassessed_scene = SceneReport {
        path: "lights/dome".into(),
        name: "S05 lights/dome".into(),
        doc: None,
        tags: vec!["quick".into()],
        extent: Some([256, 256]),
        outcome: Outcome::Ignored("reference: the playlist lists no reference renders".into()),
        oracle: Some(OracleAgreement::SingleOracle {
            oracle: "Karma".into(),
            provisional: true,
            replicas: None,
            max_region_noise: None,
        }),
        cook_seconds: Some(0.01),
        reference: Some(ModeReport {
            label: "orr reference vs Karma".into(),
            reference_label: "Karma".into(),
            candidate_label: "orr reference".into(),
            verdict: Verdict::NotAssessed(
                "the playlist lists no reference renders <script>alert(1)</script>".into(),
            ),
            provisional: true,
            thresholds: REFERENCE,
            override_reason: None,
            known: None,
            measured: None,
            settle_frames: Some(9),
            ms_per_frame: Some(0.6),
            path_mask: Some(mask_dome),
            images: None,
            single_frame: None,
            earlier: None,
        }),
        real_time: None,
        real_time_vs_reference: None,
        regions: Vec::new(),
        error: None,
    };

    let provisional_fail = SceneReport {
        path: "transport/cornell".into(),
        name: "S07 transport/cornell".into(),
        doc: Some("S07: Cornell Box with published geometry and ceiling light.".into()),
        tags: vec!["quick".into(), "transport".into()],
        extent: Some([256, 256]),
        outcome: Outcome::Failed("reference: tile 1,5: 0.0375 over 0.01".into()),
        oracle: Some(OracleAgreement::SingleOracle {
            oracle: "Karma".into(),
            provisional: true,
            replicas: Some(2),
            max_region_noise: Some(0.002),
        }),
        cook_seconds: Some(0.01),
        reference: Some(ModeReport {
            label: "orr reference vs Karma".into(),
            reference_label: "Karma".into(),
            candidate_label: "orr reference".into(),
            verdict: Verdict::Fail("tile 1,5: 0.0375 over 0.01".into()),
            provisional: true,
            thresholds: REFERENCE,
            override_reason: None,
            known: Some(KnownNote {
                reason: "Karma loses energy on\nrough metal.".into(),
                renderer: "Karma".into(),
            }),
            measured: Some(Measured {
                flip_mean: 0.03,
                flip: FlipGate {
                    error: 0.11,
                    floor: 0.02,
                    floor_high: 0.022,
                    expected: None,
                },
                regions: vec![
                    Gate {
                        name: "tile 0,0".into(),
                        error: 0.02,
                        bias: Some(0.02),
                        noise: 0.002,
                        channels: None,
                        expected: None,
                    },
                    Gate {
                        name: "tile 1,5".into(),
                        error: 0.0375,
                        bias: Some(-0.0375),
                        noise: 0.002,
                        channels: None,
                        expected: None,
                    },
                    Gate {
                        expected: Some(Expected {
                            figure: [0.05; 3],
                            within: 0.025,
                        }),
                        ..Gate::of_channels(
                            "tile 2,3".into(),
                            [0.051, 0.05, 0.049].map(|bias| Channel { bias, noise: 0.001 }),
                        )
                    },
                ],
                colors: Vec::new(),
                patch: None,
            }),
            settle_frames: Some(9),
            ms_per_frame: Some(1.4),
            path_mask: Some(mask_cornell),
            images: Some(ModeImages {
                reference: Some("images/transport_cornell/reference-reference.png".into()),
                orr: Some("images/transport_cornell/reference-orr.png".into()),
                diff_16x: Some("images/transport_cornell/reference-diff16x.png".into()),
                flip_heatmap: Some("images/transport_cornell/reference-flip.png".into()),
            }),
            single_frame: None,
            earlier: None,
        }),
        real_time: Some(ModeReport {
            label: "orr real-time vs Karma".into(),
            reference_label: "Karma".into(),
            candidate_label: "orr real-time".into(),
            verdict: Verdict::Pass,
            provisional: false,
            thresholds: REAL_TIME,
            override_reason: None,
            known: None,
            measured: None,
            settle_frames: Some(8),
            ms_per_frame: Some(0.7),
            path_mask: Some(mask_cornell),
            images: None,
            single_frame: Some(Ok(single_frames(0.7, 0.10))),
            earlier: Some(Ok(Then {
                figures: single_frames(0.8, 0.05),
                rev: "def5678".into(),
                same_gpu: true,
            })),
        }),
        real_time_vs_reference: None,
        regions: Region::all(&BTreeMap::new(), [256, 256]),
        error: None,
    };

    let closed_form_fail = SceneReport {
        path: "furnace/lobes".into(),
        name: "S01 furnace/lobes".into(),
        doc: Some("S01: white furnace across OpenPBR lobes.".into()),
        tags: vec!["quick".into()],
        extent: Some([512, 256]),
        outcome: Outcome::Failed("reference: Film: 0.0192 over 0.01".into()),
        oracle: Some(OracleAgreement::ClosedForm { radiance: 1.0 }),
        cook_seconds: Some(0.02),
        reference: Some(ModeReport {
            label: "orr reference vs Closed form".into(),
            reference_label: "Closed form".into(),
            candidate_label: "orr reference".into(),
            verdict: Verdict::Fail("Film: 0.0192 over 0.01".into()),
            provisional: false,
            thresholds: REFERENCE,
            override_reason: None,
            known: None,
            measured: Some(Measured {
                flip_mean: 0.01,
                flip: FlipGate {
                    error: 0.02,
                    floor: 0.001,
                    floor_high: 0.0011,
                    expected: None,
                },
                regions: vec![Gate {
                    name: "Film".into(),
                    error: 0.0192,
                    bias: Some(-0.0192),
                    noise: 0.0003,
                    channels: None,
                    expected: None,
                }],
                colors: Vec::new(),
                patch: Some(Patch {
                    rect: [400, 32, 416, 48],
                    gate: Gate {
                        name: "patch 400,32".into(),
                        error: 0.043,
                        bias: Some(-0.043),
                        noise: 0.002,
                        channels: None,
                        expected: None,
                    },
                }),
            }),
            settle_frames: Some(9),
            ms_per_frame: Some(2.3),
            path_mask: Some(mask_dome),
            images: None,
            single_frame: None,
            earlier: None,
        }),
        real_time: None,
        real_time_vs_reference: None,
        regions: vec![region("Film", [0, 0, 64, 64])],
        error: None,
    };

    let pass_shot = ShotReport {
        id: "D09".into(),
        name: "cut_and_reset".into(),
        event: "camera cut".into(),
        outcome: Outcome::Ok,
        control_arm: "DLSS RR (history reset)".into(),
        preset: Some("Preset D".into()),
        step_response: StepResponse {
            event_frame: 16,
            lag_median: Some(1),
            lag_p90: Some(2),
            overshoot: Some(0.01),
            ghosting: Vec::new(),
            samples: vec![
                StepSample {
                    frame: 15,
                    shipping: 0.2,
                    control: 0.2,
                    reference: 0.2,
                },
                StepSample {
                    frame: 16,
                    shipping: 0.8,
                    control: 0.8,
                    reference: 0.8,
                },
            ],
        },
        ratios: vec![ShotRatio {
            name: "flicker".into(),
            phase: "settled".into(),
            to_control: Some(0.65),
            to_reference: Some(1.02),
            threshold: Some(0.9),
            passed: true,
        }],
    };

    let fail_shot = ShotReport {
        id: "D02".into(),
        name: "light_step".into(),
        event: "light on at frame 16".into(),
        outcome: Outcome::Failed("step lag p90 24 over 12".into()),
        control_arm: "DLSS RR (history reset)".into(),
        preset: Some("Preset D".into()),
        step_response: StepResponse {
            event_frame: 16,
            lag_median: Some(14),
            lag_p90: Some(24),
            overshoot: Some(0.08),
            ghosting: vec![("slide".into(), [0.12, 0.05])],
            samples: vec![
                StepSample {
                    frame: 15,
                    shipping: 0.1,
                    control: 0.1,
                    reference: 0.1,
                },
                StepSample {
                    frame: 16,
                    shipping: 0.3,
                    control: 0.9,
                    reference: 1.0,
                },
                StepSample {
                    frame: 24,
                    shipping: 0.95,
                    control: 0.99,
                    reference: 1.0,
                },
            ],
        },
        ratios: vec![ShotRatio {
            name: "error".into(),
            phase: "just after".into(),
            to_control: Some(1.85),
            to_reference: Some(1.42),
            threshold: Some(1.2),
            passed: false,
        }],
    };

    // Intentionally supply scenes and shots out of order to verify sorting.
    let report = RunReport {
        rev: "abc1234".into(),
        kind: RunKind::Quick,
        local: true,
        frames: 64,
        warmup: 64,
        specialize: false,
        device_seconds: Some(1.5),
        startup_seconds: Some(0.5),
        mask_union: Some(Outcome::Ok),
        compared_with: Some(Ok(())),
        scenes: vec![
            pass_scene,
            unassessed_scene,
            provisional_fail,
            closed_form_fail,
        ],
        shots: vec![pass_shot, fail_shot],
        coverage: coverage::table(),
        mask_bits: masks::BITS.to_vec(),
    };

    let html = render_html(&report);

    let find = |needle: &str| -> Result<usize, String> {
        html.find(needle)
            .ok_or_else(|| format!("report HTML is missing {needle:?}"))
    };
    let check = || -> Result<(), String> {
        // 1. Ordering: failures (S01, S07 by name) before not assessed (S05) before pass (S04).
        let pos_s01 = find("id=\"scene-furnace_lobes\"")?;
        let pos_s07 = find("id=\"scene-transport_cornell\"")?;
        let pos_s05 = find("id=\"scene-lights_dome\"")?;
        let pos_s04 = find("id=\"scene-materials_color_chart\"")?;
        if !(pos_s01 < pos_s07 && pos_s07 < pos_s05 && pos_s05 < pos_s04) {
            return Err(format!(
                "wrong scene order: S01={pos_s01}, S07={pos_s07}, S05={pos_s05}, S04={pos_s04}"
            ));
        }

        // 2. Provisional tag on S07 (Karma fail) and NOT on S01 (closed-form Furnace fail).
        let s01_card = &html[pos_s01..pos_s07];
        let s07_card = &html[pos_s07..pos_s05];
        if s01_card.contains("check the reference first") {
            return Err("closed-form failure S01 was tagged provisional".into());
        }
        if !s07_card.contains("check the reference first") {
            return Err("provisional failure S07 is missing 'check the reference first'".into());
        }

        // S01's worst patch is a problem that the overlay can place.
        for needle in [
            "data-target=\"patch 400,32\"",
            "\"kind\":\"patch\",\"rect\":[400,32,416,48]",
        ] {
            if !s01_card.contains(needle) {
                return Err(format!("S01 card is missing {needle:?}"));
            }
        }

        // 3. Image views with explicit labels, the problems, and the overlays' data on S07.
        for needle in [
            "S07: Cornell Box with published geometry and ceiling light.",
            "class=\"viewer\"",
            "class=\"overlay\"",
            "data-target=\"tile 1,5\"",
            ">orr reference</button>",
            ">Karma</button>",
            "-3.75% ±0.20%",
            "reference-reference.png",
            "reference-orr.png",
            "reference-diff16x.png",
            "reference-flip.png",
            "MAY_CACHE",
            "MAY_LOCAL",
            "\"name\":\"tile 1,5\",\"cls\":\"worse\"",
            "\"name\":\"tile 0,0\",\"cls\":\"same\"",
        ] {
            if !s07_card.contains(needle) {
                return Err(format!("S07 card is missing {needle:?}"));
            }
        }

        // A known tile reads known with its figures, and the scene shows under the known filter
        // though another gate fails it.
        for needle in [
            "has known differences",
            "Known difference: Measured against Karma: Karma loses energy on rough metal.",
            "+5.10/+5.00/+4.90% (known +5.00/+5.00/+5.00%)",
            "data-known=\"true\"",
        ] {
            if !s07_card.contains(needle) && !html.contains(needle) {
                return Err(format!("S07's known difference is missing {needle:?}"));
            }
        }
        find("data-filter=\"known\">Known differences <span class=\"n\">1</span>")?;

        // 4. HTML escaping prevents raw <script> injection.
        if html.contains("<script>alert(1)</script>") {
            return Err("unescaped <script> appeared in report HTML".into());
        }
        if !html.contains("&lt;script&gt;alert(1)&lt;&#x2f;script&gt;") {
            return Err("escaped error reason is missing from report HTML".into());
        }

        // 5. Shots ordered fail (D02) before pass (D09), with SVG and ratios.
        let pos_d02 = find("id=\"shot-D02\"")?;
        let pos_d09 = find("id=\"shot-D09\"")?;
        if pos_d02 >= pos_d09 {
            return Err(format!("wrong shot order: D02={pos_d02}, D09={pos_d09}"));
        }
        let shots_html = &html[pos_d02..];
        for needle in [
            "<svg ",
            "1.850×",
            "1.4200",
            "Preset D",
            "DLSS RR (history reset)",
        ] {
            if !shots_html.contains(needle) {
                return Err(format!("shots section is missing {needle:?}"));
            }
        }

        // 6. Every coverage field and every mask gate bit appears in the coverage section.
        let cov_start = find("id=\"coverage\"")?;
        let cov_html = &html[cov_start..];
        for (entry, _) in coverage::table() {
            let field = entry.rsplit_once('.').map_or(entry.as_str(), |(_, f)| f);
            let needle = format!("<code>{field}</code>");
            if !cov_html.contains(&needle) {
                return Err(format!("coverage section is missing field {entry}"));
            }
        }
        for bit in masks::BITS {
            let needle = format!("<code>{}</code>", bit.name);
            if !cov_html.contains(&needle) {
                return Err(format!("coverage section is missing gate bit {}", bit.name));
            }
        }

        // 7. results.json orders and judges as the page does, with each gate's figures.
        let results: serde_json::Value = serde_json::from_str(&render_results(&report))
            .map_err(|e| format!("results.json doesn't parse: {e}"))?;
        let order: Vec<&str> = results["scenes"]
            .as_array()
            .ok_or("results.json has no scenes")?
            .iter()
            .filter_map(|s| s["path"].as_str())
            .collect();
        let page = [
            "furnace/lobes",
            "transport/cornell",
            "lights/dome",
            "materials/color_chart",
        ];
        if order != page {
            return Err(format!(
                "results.json orders scenes {order:?}, the page {page:?}"
            ));
        }
        let totals = &results["totals"];
        if (
            totals["fail"].as_u64(),
            totals["not_assessed"].as_u64(),
            totals["pass"].as_u64(),
        ) != (Some(3), Some(1), Some(2))
        {
            return Err(format!("results.json's totals are {totals}"));
        }
        let cornell = &results["scenes"][1]["reference"];
        let worst = &cornell["gates"][0];
        let gate = |name: &str| {
            cornell["gates"]
                .as_array()
                .into_iter()
                .flatten()
                .find(|g| g["name"] == name)
        };
        if cornell["status"] != "fail"
            || cornell["provisional"] != true
            || cornell["against"] != "Karma"
            || cornell["flip"]["status"] != "fail"
            || worst["name"] != "tile 1,5"
            || worst["status"] != "fail"
            || worst["bias"].as_f64() != Some(-0.0375)
            || worst["rect"] != serde_json::json!([32, 160, 64, 192])
            || gate("tile 2,3").map(|g| &g["status"]) != Some(&"known".into())
            || gate("tile 0,0").map(|g| &g["status"]) != Some(&"fail".into())
        {
            return Err(format!(
                "results.json misjudges S07's reference mode: {cornell}"
            ));
        }

        let lobes = &results["scenes"][0]["reference"]["gates"];
        let patch = lobes.as_array().into_iter().flatten();
        let patch: Vec<_> = patch.filter(|g| g["kind"] == "patch").collect();
        if patch.len() != 1
            || patch[0]["status"] != "fail"
            || patch[0]["rect"] != serde_json::json!([400, 32, 416, 48])
        {
            return Err(format!(
                "results.json misjudges S01's worst patch: {patch:?}"
            ));
        }

        // 8. The lines a run prints under a scene's test: its worst problems, for a failing mode
        // only.
        let lines = |path: &str| {
            report
                .scenes
                .iter()
                .find(|s| s.path == path)
                .map_or_default(problem_lines)
        };
        let s07 = lines("transport/cornell");
        if s07.len() != 4
            || !s07[0].starts_with("orr reference vs Karma: fail HDR-FLIP p99 0.1100: ")
            || !s07[1].starts_with("orr reference vs Karma: fail tile 1,5 -3.75% ±0.20%: darker")
            || !s07[3].starts_with("orr reference vs Karma: known tile 2,3 ")
        {
            return Err(format!("S07's problem lines are {s07:#?}"));
        }
        let chart = lines("materials/color_chart");
        if !chart.is_empty() {
            return Err(format!("a passing scene has problem lines {chart:#?}"));
        }
        Ok(())
    };
    match check() {
        Ok(()) => Outcome::Ok,
        Err(e) => Outcome::Failed(e),
    }
}

/// A region named `name` over `rect`, for a report to draw.
fn region(name: &str, rect: [u32; 4]) -> Region {
    Region {
        name: name.into(),
        rect,
        expect: None,
        white: None,
    }
}

/// Single-frame figures of every tile at an RMS of 4%, but tile 1,5's at `tile_1_5`, each
/// mean square with a standard error of 1% of it, at `ms_per_frame`.
fn single_frames(ms_per_frame: f64, tile_1_5: f64) -> SingleFrame {
    let figure = |rms: f64| Figure {
        mean_square: rms * rms,
        noise: 0.01 * rms * rms,
        rms,
        reference_rms: 0.005,
        rounding: 1e-7,
        efficiency: rms * rms * ms_per_frame,
    };
    SingleFrame {
        frames: single_frame::FRAMES,
        gap: single_frame::GAP,
        reference: String::new(),
        ms_per_frame,
        whole: figure(0.04),
        tiles: (0..8)
            .flat_map(|y| (0..8).map(move |x| (x, y)))
            .map(|(x, y)| Tile {
                name: format!("tile {x},{y}"),
                figure: figure(if (x, y) == (1, 5) { tile_1_5 } else { 0.04 }),
            })
            .collect(),
    }
}

/// Verifies `write_mode_images` writes valid RGB8 PNGs, maps identical images to a black 16x
/// diff, amplifies a 2% luminance drop clearly, and handles NaN pixels without panicking.
fn report_images_encode_and_amplify_differences() -> Outcome {
    let dir = std::env::temp_dir().join(format!("orr-report-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);

    let read_rgb8 = |rel: &str| -> Result<([u32; 2], Vec<u8>), String> {
        let path = dir.join(rel);
        let file = File::open(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let decoder = png::Decoder::new(BufReader::new(file));
        let mut reader = decoder
            .read_info()
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if reader.info().srgb.is_none() {
            return Err(format!("{}: missing sRGB chunk", path.display()));
        }
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or("no output size")?];
        let info = reader
            .next_frame(&mut buf)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        buf.truncate(info.buffer_size());
        Ok(([info.width, info.height], buf))
    };

    let run = || -> Result<(), String> {
        let size = [4, 2];
        let reference = Image::constant(size, [1.0, 1.0, 1.0]);
        let identical = Image::constant(size, [1.0, 1.0, 1.0]);
        let heatmap = vec![42u8; 4 * 2 * 3];
        let imgs = write_mode_images(
            &dir,
            "furnace/lobes",
            "identical",
            &reference,
            &identical,
            Some(&heatmap),
        )?;
        let (diff_size, diff_pixels) =
            read_rgb8(imgs.diff_16x.as_deref().ok_or("missing diff_16x")?)?;
        if diff_size != size {
            return Err(format!("diff size {diff_size:?} != {size:?}"));
        }
        if !diff_pixels.iter().all(|&b| b == 0) {
            return Err(format!("identical diff wasn't black: {diff_pixels:?}"));
        }
        let (_, flip_pixels) = read_rgb8(imgs.flip_heatmap.as_deref().ok_or("missing flip")?)?;
        if flip_pixels != heatmap {
            return Err("flip heatmap PNG didn't round-trip".into());
        }

        // 2% darker candidate plus one NaN pixel and one super-bright finite pixel (1e20 -> white).
        let mut darker = Image::constant(size, [0.98, 0.98, 0.98]);
        darker.rgb[0] = [f32::NAN, 1.0, 1.0];
        darker.rgb[2] = [1.0e20, 1.0e20, 1.0e20];
        let imgs2 = write_mode_images(&dir, "furnace/lobes", "darker", &reference, &darker, None)?;
        let (_, orr_pixels) = read_rgb8(imgs2.orr.as_deref().ok_or("missing orr")?)?;
        if orr_pixels[0..3] != [255, 0, 255] {
            return Err(format!(
                "NaN pixel wasn't marked magenta: {:?}",
                &orr_pixels[0..3]
            ));
        }
        if orr_pixels[6..9] != [255, 255, 255] {
            return Err(format!(
                "super-bright 1e20 pixel wasn't white (overflowed ACES?): {:?}",
                &orr_pixels[6..9]
            ));
        }
        let (_, diff2) = read_rgb8(imgs2.diff_16x.as_deref().ok_or("missing diff2")?)?;
        // Pixel 1 (0.98 vs 1.0) should show a clear amplified difference (> 50/255 in sRGB).
        if diff2[3] < 50 || diff2[4] < 50 || diff2[5] < 50 {
            return Err(format!(
                "2% difference wasn't amplified enough: {:?}",
                &diff2[3..6]
            ));
        }

        // All-black image encodes cleanly to black with no gain overflow.
        let black = Image::constant(size, [0.0, 0.0, 0.0]);
        let imgs3 = write_mode_images(&dir, "furnace/lobes", "black", &black, &black, None)?;
        let (_, black_pixels) = read_rgb8(imgs3.orr.as_deref().ok_or("missing black orr")?)?;
        if !black_pixels.iter().all(|&b| b == 0) {
            return Err(format!("black image wasn't black: {black_pixels:?}"));
        }
        Ok(())
    };
    let result = run();
    let _ = std::fs::remove_dir_all(&dir);
    match result {
        Ok(()) => Outcome::Ok,
        Err(e) => Outcome::Failed(e),
    }
}
