//! Cargo packages a crate's own directory alone, so each published crate keeps a copy of the
//! workspace's license files and third-party notices.

use std::path::Path;
use std::{env, fs};

use crate::test::{metadata, published};

#[test]
fn published_crates_carry_the_workspace_licenses() {
    let meta = metadata().unwrap();
    let root = Path::new(meta["workspace_root"].as_str().unwrap());
    let licenses = ["LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_LICENSES.md"]
        .map(|name| (name, fs::read(root.join(name)).unwrap()));
    let mut wrong = Vec::new();
    for package in meta["packages"].as_array().unwrap() {
        if !published(package) {
            continue;
        }
        let dir = Path::new(package["manifest_path"].as_str().unwrap())
            .parent()
            .unwrap();
        for (name, expected) in &licenses {
            let copy = dir.join(name);
            // Set by `xtask regen` alone.
            if env::var_os("ORR_REGEN").is_some_and(|v| v == "1") {
                fs::write(&copy, expected).unwrap();
            } else if fs::read(&copy).ok().as_ref() != Some(expected) {
                wrong.push(copy.display().to_string());
            }
        }
    }
    assert!(
        wrong.is_empty(),
        "these differ from the workspace root's; `cargo run -p xtask -- regen` rewrites them: \
         {wrong:#?}"
    );
}
