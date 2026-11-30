//! The render area's checks that need no GPU: HDR-FLIP against FLIP's own tool, the pinned
//! playlists' manifests, and which scenes cover what orr cooks.

mod coverage;

use std::process::ExitCode;

use tests::render::flip::{Exposures, flip_hdr};
use tests::render::run::{Args, Outcome, Tally};
use tests::render::{Files, scenes};

type Check = fn() -> Outcome;

fn main() -> ExitCode {
    let args = Args::from_env();
    let checks: [(&str, Check); 3] = [
        (
            "flip_hdr_matches_the_flip_tool",
            flip_hdr_matches_the_flip_tool,
        ),
        ("playlists_load", playlists_load),
        ("coverage_names_real_scenes", coverage_names_real_scenes),
    ];
    let mut tally = Tally::default();
    for (name, check) in checks {
        if !args.takes_name(name) {
            continue;
        }
        if args.list {
            Tally::list(name);
        } else {
            tally.add(name, &check());
        }
    }
    if args.list || tally.finish() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

/// A pair from 0.001 to 200, uneven in rows and channels so a transposed or swizzled read
/// changes the result. The expected values are what FLIP v1.7's own tool computes for the pair
/// saved as EXRs (`flip -r reference.exr -t test.exr -ppd 67`): the exposures and mean it
/// prints, and the p99 of its pool (`pooledValues.getPercentile(0.99f, false)`, printed by
/// adding a line to `FLIPToolHelpers.h`).
fn flip_hdr_matches_the_flip_tool() -> Outcome {
    let size = [48, 32];
    let mut reference = Vec::new();
    let mut test = Vec::new();
    for y in 0..size[1] {
        for x in 0..size[0] {
            let (fx, fy) = ((x + 1) as f32 / 8.0, (y + 1) as f32 / 4.0);
            let mut r = [fx * fy, 0.5 * fx, 0.25 * fy];
            if (36..40).contains(&x) && (4..8).contains(&y) {
                r = [200.0, 150.0, 90.0];
            }
            if x < 8 && y >= 24 {
                r = [0.004, 0.002, 0.001];
            }
            let mut t = r;
            t[1] *= 1.0 + ((x * 7 + y * 13) % 5) as f32 * 0.05;
            if (10..18).contains(&x) && (20..26).contains(&y) {
                t[0] *= 3.0;
            }
            reference.push(r);
            test.push(t);
        }
    }

    let exposures = Exposures::of(size, &reference);
    if (exposures.start + 6.2049).abs() > 1e-4 || (exposures.stop + 0.6143).abs() > 1e-4 {
        return Outcome::Failed(format!("{exposures:?}"));
    }
    let e = flip_hdr(size, &reference, &test, exposures);
    if (e.mean - 0.182_819_17).abs() > 1e-5 || (e.p99 - 0.680_017_1).abs() > 1e-5 {
        return Outcome::Failed(format!("{e:?}"));
    }
    Outcome::Ok
}

/// Every scene header of the quick and complete playlists loads and holds together.
fn playlists_load() -> Outcome {
    let mut pinned = false;
    for complete in [false, true] {
        match scenes(complete, Files::Headers) {
            Ok(Some((_, broken))) if !broken.is_empty() => {
                let all: Vec<String> = broken.into_iter().map(|b| b.error).collect();
                return Outcome::Failed(all.join("; "));
            }
            Ok(Some(_)) => pinned = true,
            Ok(None) => {}
            Err(e) => return Outcome::Failed(e),
        }
    }
    if pinned {
        Outcome::Ok
    } else {
        Outcome::Ignored("nothing pinned".into())
    }
}

/// Every scene the coverage table names is in the complete playlist.
fn coverage_names_real_scenes() -> Outcome {
    let scenes = match scenes(true, Files::Headers) {
        Ok(Some((s, _))) => s,
        Ok(None) => return Outcome::Ignored("nothing pinned".into()),
        Err(e) => return Outcome::Failed(e),
    };
    let missing: Vec<String> = coverage::table()
        .into_iter()
        .flat_map(|(field, cover)| match cover {
            coverage::Cover::By(ids) => ids
                .iter()
                .filter(|path| !scenes.iter().any(|s| s.path == **path))
                .map(|path| format!("{field}: {path}"))
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    if missing.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(format!("no such scene for {}", missing.join(", ")))
    }
}
