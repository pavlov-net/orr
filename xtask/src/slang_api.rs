//! `slang-api`: the Slang API of each published crate with a `lib.slang`, as JSON for the docs
//! site's reference pages, checked for undocumented declarations.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use orr_shaders::build::SlangApi;

const HELP: &str = "\
Reads the Slang API of each published crate with a `src/lib.slang`: every module the crate
exports, with its public declarations and their members, loaded as the crate's build loads
its kernels (so it runs `cargo check` on those crates first). Writes it as JSON, which the
docs site's src/slang-api.ts turns into pages, and fails when a module or a declaration in it
has no doc comment.

usage: cargo run -p xtask -- slang-api [--out FILE] [-- CARGO_ARGS...]

  --out FILE  write the JSON to FILE instead of standard output
  CARGO_ARGS  passed to the `cargo check` whose build scripts give each crate's Slang roots,
              such as --target-dir

Exits 0 when every declaration has a doc, 1 when one has none (writing nothing), and 2 on any
other failure.
";

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    let mut out = None;
    let mut cargo_args = Vec::new();
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print!("{HELP}");
                return ExitCode::SUCCESS;
            }
            "--out" => match args.next() {
                Some(path) => out = Some(PathBuf::from(path)),
                None => return fail("--out needs a file"),
            },
            "--" => cargo_args.extend(args.by_ref()),
            other => return fail(&format!("unknown argument {other}")),
        }
    }
    let crates = match crates(&cargo_args) {
        Ok(c) => c,
        Err(e) => return fail(&e),
    };
    let crates: Vec<(&str, Option<&Path>)> = crates
        .iter()
        .map(|(name, manifest)| (name.as_str(), manifest.as_deref()))
        .collect();
    let api = match SlangApi::read(&crates) {
        Ok(api) => api,
        Err(e) => return fail(&e.to_string()),
    };
    let undocumented = api.undocumented();
    if !undocumented.is_empty() {
        eprintln!("these declarations of the Slang API have no doc comment:");
        for line in &undocumented {
            eprintln!("  {line}");
        }
        return ExitCode::FAILURE;
    }
    let json = match serde_json::to_string(&api) {
        Ok(json) => json,
        Err(e) => return fail(&e.to_string()),
    };
    let written = match &out {
        Some(path) => fs::write(path, json).map_err(|e| format!("{}: {e}", path.display())),
        None => {
            println!("{json}");
            Ok(())
        }
    };
    match written {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => fail(&e),
    }
}

fn fail(message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(2)
}

/// Each published package with a `src/lib.slang`, by its library's name, with the manifest of
/// its build when its build compiles Slang, from `cargo check` with `cargo_args`.
fn crates(cargo_args: &[String]) -> Result<Vec<(String, Option<PathBuf>)>, String> {
    let meta = crate::test::metadata()?;
    // By package id: the package's name and its library's.
    let mut found = BTreeMap::new();
    for package in meta["packages"].as_array().into_iter().flatten() {
        // `publish = false` reads as an empty list.
        let published = package["publish"].as_array().is_none_or(|p| !p.is_empty());
        let lib = package["targets"]
            .as_array()
            .into_iter()
            .flatten()
            .find(|t| {
                t["kind"]
                    .as_array()
                    .is_some_and(|k| k.iter().any(|k| k == "lib"))
            });
        let (Some(id), Some(name), Some(lib), Some(manifest)) = (
            package["id"].as_str(),
            package["name"].as_str(),
            lib.and_then(|l| l["name"].as_str()),
            package["manifest_path"].as_str(),
        ) else {
            continue;
        };
        if published
            && Path::new(manifest)
                .with_file_name("src")
                .join("lib.slang")
                .is_file()
        {
            found.insert(id.to_owned(), (name.to_owned(), lib.to_owned()));
        }
    }
    let args: Vec<String> = found
        .values()
        .flat_map(|(name, _)| ["-p".to_owned(), name.clone()])
        .chain(cargo_args.iter().cloned())
        .collect();
    let mut manifests: BTreeMap<String, PathBuf> = crate::kernels::check(&args)?
        .into_iter()
        .filter(|(id, _)| found.contains_key(id))
        .collect();
    let mut crates: Vec<(String, Option<PathBuf>)> = found
        .into_iter()
        .map(|(id, (_, lib))| (lib, manifests.remove(&id)))
        .collect();
    crates.sort();
    Ok(crates)
}
