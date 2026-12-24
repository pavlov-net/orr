//! The workspace's manifests, for the tests that check them. They read the files, as Bazel gives
//! a test no Cargo to ask.

use std::path::{Path, PathBuf};

use toml::Table;

/// The checkout, or under `bazel test` the copies of its files the test names in `data`.
pub(crate) fn root() -> PathBuf {
    test_util::dirs::workspace().unwrap_or_else(|| PathBuf::from("."))
}

/// The manifest at `path`.
pub(crate) fn read(path: &Path) -> Table {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    text.parse()
        .unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Each workspace member's directory from the root, with its manifest. Panics if one of
/// Cargo.lock's isn't there, as under Bazel, `BUILD.bazel` has to list each.
pub(crate) fn members() -> Vec<(String, Table)> {
    let root = root();
    let mut found = Vec::new();
    for member in read(&root.join("Cargo.toml"))["workspace"]["members"]
        .as_array()
        .expect("members")
    {
        let member = member.as_str().expect("a member's path");
        let dirs = match member.strip_suffix("/*") {
            Some(parent) => std::fs::read_dir(root.join(parent))
                .unwrap_or_else(|e| panic!("{parent}: {e}"))
                .map(|e| e.expect("an entry").file_name())
                .map(|name| format!("{parent}/{}", name.to_str().expect("a name")))
                .filter(|dir| root.join(dir).join("Cargo.toml").exists())
                .collect(),
            None => vec![member.to_owned()],
        };
        for dir in dirs {
            let manifest = read(&root.join(&dir).join("Cargo.toml"));
            found.push((dir, manifest));
        }
    }
    let locked = read(&root.join("Cargo.lock"));
    let missing: Vec<&str> = locked["package"]
        .as_array()
        .expect("packages")
        .iter()
        // A package from a registry has a source.
        .filter(|p| p.get("source").is_none())
        .map(|p| p["name"].as_str().expect("a name"))
        .filter(|name| {
            !found
                .iter()
                .any(|(_, m)| m["package"]["name"].as_str() == Some(name))
        })
        .collect();
    assert!(
        missing.is_empty(),
        "xtask/BUILD.bazel doesn't list the manifests of {missing:?}"
    );
    found
}
