//! The render area's checks that need no GPU: the pinned playlists' manifests, and which scenes
//! cover what orr cooks.

mod coverage;

use std::process::ExitCode;

use tests::render::run::{Args, Outcome, Tally};
use tests::render::{Files, scenes};

type Check = fn() -> Outcome;

fn main() -> ExitCode {
    let args = Args::from_env();
    let checks: [(&str, Check); 2] = [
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
