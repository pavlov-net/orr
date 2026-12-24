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

/// Whether a `BUILD.bazel` names the target at `path` in the package at `dir`: by its path, or by
/// the name that `bazel/orr.bzl` makes the path from. The file is the one nearest above the target.
fn named(dir: &Path, path: &str) -> bool {
    let root = dir.join(path);
    let build = root
        .ancestors()
        .skip(1)
        .map(|d| d.join("BUILD.bazel"))
        .find(|f| f.exists())
        .unwrap_or_else(|| panic!("no BUILD.bazel for {}", root.display()));
    let from_build = root
        .strip_prefix(build.parent().expect("a directory"))
        .expect("a path under it")
        .to_str()
        .expect("a path in UTF-8")
        .replace('\\', "/");
    let build = fs::read_to_string(&build).expect("a BUILD.bazel");
    // The macro finds the files itself.
    if build.contains("orr_tests(") && root.parent() == Some(&dir.join("tests")) {
        return true;
    }
    let name = Path::new(path).file_stem().and_then(|s| s.to_str());
    let name = name.filter(|&n| n != "main").unwrap_or(&from_build);
    [from_build.clone(), name.to_owned(), format!("{name}_test")]
        .iter()
        .any(|text| build.contains(&format!("\"{text}\"")))
}

#[test]
fn bazel_has_every_target_cargo_does() {
    let mut missing = Vec::new();
    for (member, manifest) in members() {
        let dir = root().join(&member);
        for path in roots(&dir, &manifest) {
            let file = format!("{member}/{path}");
            if !named(&dir, &path) && !EXEMPT.contains(&file.as_str()) {
                missing.push(file);
            }
        }
    }
    assert!(
        missing.is_empty(),
        "no target in their BUILD.bazel: {missing:#?}"
    );
}
