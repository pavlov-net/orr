//! Versions that Bazel and Cargo each need, in a file of their own.

use std::fs;

use crate::manifests::{members, read, root};

/// The text between `before` in `file` and the `"` that ends it.
fn quoted(file: &str, before: &[&str]) -> String {
    text(file, before, "\"")
}

/// The text between `before` in `file`, each found after the one before it, and the next `after`.
fn text(file: &str, before: &[&str], after: &str) -> String {
    let text = fs::read_to_string(root().join(file)).unwrap_or_else(|e| panic!("{file}: {e}"));
    let rest = before.iter().fold(text.as_str(), |rest, before| {
        rest.split_once(before)
            .unwrap_or_else(|| panic!("{file} has no {before:?}"))
            .1
    });
    rest.split(after).next().unwrap_or_default().to_owned()
}

#[test]
fn bazel_builds_with_the_versions_cargo_does() {
    const MODULE: &str = "MODULE.bazel";
    let workspace = read(&root().join("Cargo.toml"));
    let rust = read(&root().join("rust-toolchain.toml"));
    let string = |v: &toml::Value| v.as_str().expect("a string").to_owned();
    assert_eq!(
        quoted(MODULE, &["module(", " version = \""]),
        string(&workspace["workspace"]["package"]["version"]),
        "orr's version, which Cargo.toml sets"
    );
    assert_eq!(
        quoted(MODULE, &["toolchains.toolchain(", " version = \""]),
        string(&rust["toolchain"]["channel"]),
        "Rust's version, which rust-toolchain.toml sets"
    );
    let members: Vec<_> = members()
        .iter()
        .map(|(_, manifest)| string(&manifest["package"]["name"]))
        .collect();
    let profile = workspace["profile"]["dev"]["package"].as_table();
    let optimized: Vec<String> = profile
        .expect("packages")
        .iter()
        .filter(|(name, _)| members.contains(name))
        .filter_map(|(name, own)| Some((name, own.get("opt-level")?.as_integer()?)))
        .filter(|&(_, level)| level != 0)
        .map(|(name, level)| format!("\"{name}\": {level},"))
        .collect();
    let levels = text("bazel/orr.bzl", &["_OPT_LEVELS = {"], "}");
    let mut levels: Vec<_> = levels
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    levels.sort_unstable();
    let mut wanted: Vec<_> = optimized.iter().map(String::as_str).collect();
    wanted.sort_unstable();
    assert_eq!(
        levels, wanted,
        "the opt-levels Cargo.toml's dev profile sets"
    );
    assert_eq!(
        quoted(MODULE, &["slang(", " version = \""]),
        quoted(
            "crates/orr_shaders/src/build/slang_sys.rs",
            &["SLANG_VERSION: &str = \""]
        ),
        "Slang's version, which orr_shaders' bindings are of"
    );
    let mise = read(&root().join("mise.toml"));
    let slang = &mise["tools"]["http:slang"];
    assert_eq!(
        quoted(MODULE, &["slang(", " version = \""]),
        string(&slang["version"]),
        "Slang's version, which mise.toml installs for Cargo"
    );
    let mut archives: Vec<_> = slang["platforms"]
        .as_table()
        .expect("platforms")
        .values()
        .map(|archive| {
            let url = string(&archive["url"]);
            let platform = url
                .rsplit_once("{{ version }}-")
                .and_then(|(_, file)| file.strip_suffix(".tar.gz"))
                .expect("a Slang archive's URL");
            let sha256 = string(&archive["checksum"]).replace("sha256:", "");
            format!("\"{platform}\": \"{sha256}\",")
        })
        .collect();
    archives.sort_unstable();
    let pinned = text(MODULE, &["slang(", "sha256 = {"], "}");
    let mut pinned: Vec<_> = pinned
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    pinned.sort_unstable();
    assert_eq!(
        archives, pinned,
        "Slang's archives, which mise.toml installs for Cargo"
    );
}
