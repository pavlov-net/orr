//! Builds the Slang of every test area. The areas build at once, each on one of cargo's job
//! tokens, so their kernel compiles overlap within cargo's `-j` limit. Sets `cfg(dlss)` when orr
//! has DLSS and `cfg(metalfx)` when it has MetalFX.

use std::env;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Error, concurrently};

/// A test area's Slang.
struct Area {
    /// The area's directory, `tests/<name>/`, and its output directory, `OUT_DIR/<name>/`.
    name: &'static str,
    /// Compiles the kernel sets the area's tests include, from the area's directory into the
    /// output directory, each set given its own [`Build::out_dir`] under it and the area's
    /// name as its [`Build::prefix`], since every area shares the package.
    ///
    /// [`Build::out_dir`]: orr_shaders::build::Build::out_dir
    /// [`Build::prefix`]: orr_shaders::build::Build::prefix
    build: fn(dir: &Path, out: &Path) -> Result<(), Error>,
}

const AREAS: &[Area] = &[];

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(dlss)");
    println!("cargo::rustc-check-cfg=cfg(metalfx)");
    if env::var_os("DEP_ORR_DLSS").is_some() {
        println!("cargo::rustc-cfg=dlss");
    }
    // MetalFX needs no SDK at build time: the feature on an Apple target is enough.
    if env::var_os("CARGO_FEATURE_METALFX").is_some()
        && env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple")
    {
        println!("cargo::rustc-cfg=metalfx");
    }
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let builds = AREAS
        .iter()
        .map(|area| {
            let (dir, out) = (dir.join(area.name), out.join(area.name));
            move || (area.build)(&dir, &out)
        })
        .collect();
    let failures: Vec<String> = AREAS
        .iter()
        .zip(concurrently(builds))
        .filter_map(|(area, result)| Some(format!("{}: {}", area.name, result.err()?)))
        .collect();
    if !failures.is_empty() {
        panic!("{}", failures.join("\n"));
    }
}
