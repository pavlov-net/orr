//! `slangd`: sets up Slang's language server to read the workspace's modules as its builds do.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use orr_shaders::build::{Editor, Manifest};
use serde_json::{Value, json};

const HELP: &str = "\
Sets up slangd, Slang's language server, to load the workspace's modules as the crates' builds
load them. slangd takes plain search paths only, so this links each crate's module prefix
(orr_scene, ...) to its directory under .tools/slangd/roots, replacing what was there, and
prints the editor settings that point slangd at those links, the other search paths, the
language version and the pinned Slang's slangd. It runs `cargo check` on the workspace
first, whose build scripts give the roots.

usage: cargo run -p xtask -- slangd zed|vscode

  zed     print settings for Zed's settings.json (the project's .zed/settings.json)
  vscode  print settings for VS Code's settings.json (the project's .vscode/settings.json)

Run it again after adding a crate with Slang modules or updating Slang.
";

/// The features that build every crate's kernels, the GPU test crates' included.
const FEATURES: &str = "lighting_math/gpu,openpbr_ref/gpu,orr_examples/jolt";

pub(crate) fn run(args: Vec<String>) -> ExitCode {
    let mut editor = None;
    for arg in args {
        match arg.as_str() {
            "--help" | "-h" => {
                print!("{HELP}");
                return ExitCode::SUCCESS;
            }
            "zed" | "vscode" => editor = Some(arg),
            other => return fail(&format!("unknown argument {other}")),
        }
    }
    let Some(editor) = editor else {
        return fail("name the editor: zed or vscode");
    };
    match setup(&editor) {
        Ok(settings) => {
            println!("{settings}");
            ExitCode::SUCCESS
        }
        Err(e) => fail(&e),
    }
}

fn setup(editor: &str) -> Result<String, String> {
    let meta = crate::test::metadata()?;
    let dir = |key: &str| {
        meta[key]
            .as_str()
            .map(PathBuf::from)
            .ok_or_else(|| format!("cargo metadata gives no {key}"))
    };
    let root = dir("workspace_root")?;
    let outputs = [dir("target_directory")?, dir("build_directory")?];
    let args = ["--workspace", "--all-targets", "--features", FEATURES].map(str::to_owned);
    let mut manifests = crate::kernels::check(&args)?
        .into_iter()
        .map(|(_, m)| m)
        .collect::<Vec<_>>();
    manifests.sort();
    manifests.dedup();
    let manifests = manifests
        .iter()
        .map(|m| Manifest::read(m).map_err(|e| e.to_string()))
        .collect::<Result<Vec<_>, _>>()?;
    if manifests.is_empty() {
        return Err("no build in the workspace compiles Slang".to_owned());
    }
    let outputs: Vec<&Path> = outputs.iter().map(PathBuf::as_path).collect();
    let found = Editor::new(&manifests, &outputs).map_err(|e| e.to_string())?;

    for (prefix, dirs) in &found.conflicting {
        let dirs: Vec<String> = dirs.iter().map(|d| d.display().to_string()).collect();
        eprintln!(
            "note: builds mount {} at {}, so slangd finds it in none",
            prefix.display(),
            dirs.join(" and ")
        );
    }

    let links = root.join(".tools").join("slangd").join("roots");
    let at = |e: io::Error| format!("{}: {e}", links.display());
    match fs::remove_dir_all(&links) {
        Err(e) if e.kind() != io::ErrorKind::NotFound => return Err(at(e)),
        _ => {}
    }
    for (prefix, dir) in &found.prefixed {
        let link = links.join(prefix);
        if let Some(parent) = link.parent() {
            fs::create_dir_all(parent).map_err(at)?;
        }
        link_dir(dir, &link).map_err(|e| format!("{}: {e}", link.display()))?;
        // The build serves the root's lib.slang as `import orr_scene;` loads it.
        if dir.join("lib.slang").is_file() {
            let module = prefix.to_string_lossy().replace(['/', '\\'], ".");
            let stub = link.with_extension("slang");
            fs::write(&stub, format!("__exported import {module}.lib;\n"))
                .map_err(|e| format!("{}: {e}", stub.display()))?;
        }
    }

    let search: Vec<String> = std::iter::once(links.as_path())
        .chain(found.search.iter().map(PathBuf::as_path))
        .map(|p| p.display().to_string())
        .collect();
    let slangd = found.slangd.display().to_string();
    // slangd asks for each setting by its dotted name, which VS Code answers from the flat
    // key and Zed by walking nested objects, and takes a pushed change only by the flat key:
    // Zed gets both forms.
    let flat = json!({
        "slang.additionalSearchPaths": search,
        "slang.searchInAllWorkspaceDirectories": false,
        "slang.predefinedLanguageVersion": found.std,
    });
    let settings = match editor {
        "zed" => {
            let mut settings = flat;
            settings["slang"] = json!({
                "additionalSearchPaths": search,
                "searchInAllWorkspaceDirectories": false,
                "predefinedLanguageVersion": found.std,
            });
            json!({ "lsp": { "slangd": { "binary": { "path": slangd }, "settings": settings } } })
        }
        _ => {
            let mut settings = flat;
            settings["slang.slangdLocation"] = Value::String(slangd);
            settings
        }
    };
    serde_json::to_string_pretty(&settings).map_err(|e| e.to_string())
}

#[cfg(unix)]
fn link_dir(dir: &Path, link: &Path) -> io::Result<()> {
    std::os::unix::fs::symlink(dir, link)
}

/// A junction, which unlike a symbolic link needs neither Developer Mode nor an administrator.
#[cfg(windows)]
fn link_dir(dir: &Path, link: &Path) -> io::Result<()> {
    junction::create(dir, link)
}

fn fail(message: &str) -> ExitCode {
    eprintln!("error: {message}");
    ExitCode::from(2)
}
