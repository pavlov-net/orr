//! The render area's checks that need no GPU: the pinned playlists' manifests, which scenes
//! cover what orr cooks, and the color gate's CIELAB.

mod coverage;

use std::process::ExitCode;

use tests::render::gates::cielab;
use tests::render::run::{Args, Outcome, Tally};
use tests::render::{Files, scenes};

type Check = fn() -> Outcome;

fn main() -> ExitCode {
    let args = Args::from_env();
    let checks: [(&str, Check); 3] = [
        ("playlists_load", playlists_load),
        ("coverage_names_real_scenes", coverage_names_real_scenes),
        ("cielab_reads_known_colors", cielab_reads_known_colors),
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
    if args.list {
        ExitCode::SUCCESS
    } else {
        tally.finish()
    }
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
        .filter_map(|(field, cover)| match cover {
            coverage::Cover::By(paths) => Some((field, paths)),
            _ => None,
        })
        .flat_map(|(field, paths)| {
            paths
                .iter()
                .filter(|path| !scenes.iter().any(|s| s.path == **path))
                .map(move |path| format!("{field}: {path}"))
        })
        .collect();
    if missing.is_empty() {
        Outcome::Ok
    } else {
        Outcome::Failed(format!("no such scene for {}", missing.join(", ")))
    }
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
