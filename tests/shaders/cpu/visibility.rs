use std::path::{Path, PathBuf};

use orr_shaders::build::{SlangCrate, slang_sources, visibility_lints};

/// Every crate under `crates/` with Slang in `src/`, with the API modules its manifest names.
/// Each crate's build.rs gives `src` as its kernels root, imported under the package name.
fn slang_crates(workspace: &Path) -> Vec<SlangCrate> {
    let mut out = Vec::new();
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(workspace.join("crates"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    dirs.sort();
    for dir in dirs {
        let root = dir.join("src");
        if !slang_sources(&root)
            .iter()
            .any(|p| p.extension().is_some_and(|e| e == "slang"))
        {
            continue;
        }
        let manifest: toml::Table =
            toml::from_str(&std::fs::read_to_string(dir.join("Cargo.toml")).unwrap()).unwrap();
        let package = &manifest["package"];
        let name = package["name"].as_str().unwrap();
        let api = package
            .get("metadata")
            .and_then(|m| m.get("orr_shaders"))
            .and_then(|m| m.get("api"))
            .and_then(|a| a.as_array())
            .unwrap_or_else(|| {
                panic!("{name} has Slang but no [package.metadata.orr_shaders] api list")
            });
        out.push(SlangCrate {
            prefix: name.replace('-', "_"),
            root,
            api: api.iter().map(|m| m.as_str().unwrap().to_owned()).collect(),
        });
    }
    out
}

#[test]
fn public_slang_is_api_or_used_elsewhere() {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let crates = slang_crates(workspace);
    let users: Vec<PathBuf> = ["crates", "examples", "tests"]
        .iter()
        .flat_map(|d| slang_sources(&workspace.join(d)))
        .collect();
    let lints = visibility_lints(&crates, &users);
    let lines: Vec<String> = lints.iter().map(ToString::to_string).collect();
    assert!(lines.is_empty(), "{}", lines.join("\n"));
}
