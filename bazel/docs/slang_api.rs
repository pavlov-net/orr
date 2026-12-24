//! Writes the Slang API of a set of crates as JSON, for the docs site's reference pages: every
//! module each crate's `lib.slang` exports, with its public declarations and their members. Fails
//! when a module or a declaration has no doc comment, and lists each one.
//!
//! usage: slang_api OUT CRATE[=MANIFEST]...
//!
//! MANIFEST is what the crate's build script wrote about its kernels, so that its modules load as
//! they do there. A crate whose build compiles no Slang has none.

use std::error::Error;
use std::path::Path;
use std::process::ExitCode;
use std::{env, fs};

use orr_shaders::build::SlangApi;

fn main() -> Result<ExitCode, Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let out = args.next().ok_or("no output is named")?;
    let args: Vec<String> = args.collect();
    let crates: Vec<(&str, Option<&Path>)> = args
        .iter()
        .map(|arg| match arg.split_once('=') {
            Some((name, manifest)) => (name, Some(Path::new(manifest))),
            None => (arg.as_str(), None),
        })
        .collect();
    let mut api = SlangApi::read(&crates)?;
    // Bazel runs this at the root of the workspace, or of a copy of it.
    let root = env::current_dir()?;
    for module in &mut api.modules {
        module.file = module.file.strip_prefix(&root)?.to_owned();
    }
    let undocumented = api.undocumented();
    if !undocumented.is_empty() {
        eprintln!("these declarations of the Slang API have no doc comment:");
        for line in &undocumented {
            eprintln!("  {line}");
        }
        return Ok(ExitCode::FAILURE);
    }
    fs::write(out, serde_json::to_string(&api)?)?;
    Ok(ExitCode::SUCCESS)
}
