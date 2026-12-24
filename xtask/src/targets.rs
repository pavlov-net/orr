//! Cargo finds a package's test files itself, and Bazel runs only those its `BUILD.bazel` names.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use toml::{Table, Value};

use crate::manifests::{members, root};

/// Takes the Nsight Perf SDK, which NVIDIA offers to its developers alone.
const EXEMPT: [&str; 1] = ["tests/gpu/counters.rs"];

/// Each kind of target's table in a manifest, with the directory Cargo looks for more in.
const KINDS: [(&str, &str); 4] = [
    ("test", "tests"),
    ("bench", "benches"),
    ("example", "examples"),
    ("bin", "src/bin"),
];

/// The root modules, from `dir`, of the targets besides the library that Cargo finds there.
fn roots(dir: &Path, manifest: &Table) -> BTreeSet<String> {
    let mut found = BTreeSet::new();
    for (kind, place) in KINDS {
        let listed = manifest.get(kind).and_then(Value::as_array);
        let paths = listed.into_iter().flatten().filter_map(|t| t.get("path"));
        found.extend(paths.map(|p| p.as_str().expect("a path").to_owned()));
        let Ok(entries) = fs::read_dir(dir.join(place)) else {
            continue;
        };
        for entry in entries {
            let name = entry.expect("an entry").file_name();
            let path = format!("{place}/{}", name.to_str().expect("a name"));
            let main = format!("{path}/main.rs");
            if path.ends_with(".rs") {
                found.insert(path);
            } else if dir.join(&main).exists() {
                found.insert(main);
            }
        }
    }
    found
}

/// Whether the text of a `BUILD.bazel` names the target at `path`: by its path, or by the name
/// that `bazel/orr.bzl` makes the path from.
fn names(build: &str, path: &str) -> bool {
    let name = Path::new(path).file_stem().and_then(|s| s.to_str());
    let name = name.filter(|&n| n != "main");
    [Some(path), name]
        .into_iter()
        .flatten()
        .any(|text| build.contains(&format!("\"{text}\"")))
}

#[test]
fn bazel_has_every_target_cargo_does() {
    let mut missing = Vec::new();
    for (member, manifest) in members() {
        let dir = root().join(&member);
        let build = dir.join("BUILD.bazel");
        let build =
            fs::read_to_string(&build).unwrap_or_else(|e| panic!("{}: {e}", build.display()));
        for path in roots(&dir, &manifest) {
            let file = format!("{member}/{path}");
            if !names(&build, &path) && !EXEMPT.contains(&file.as_str()) {
                missing.push(file);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "no target in their package's BUILD.bazel: {missing:#?}"
    );
}
