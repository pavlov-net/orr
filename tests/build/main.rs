//! Builds the Slang of the test areas whose features are on. The areas build at once, each on one of cargo's job
//! tokens, so their kernel compiles overlap within cargo's `-j` limit. Sets `cfg(dlss)` when
//! orr has DLSS and `cfg(metalfx)` when it has MetalFX.

// Clippy allows printing in a script named `build.rs` alone.
#![allow(clippy::print_stdout, reason = "cargo reads a build script's stdout")]

use std::env;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Error, concurrently};

#[cfg(feature = "atmosphere")]
mod atmosphere;
#[cfg(feature = "clouds")]
mod clouds;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "lighting")]
mod lighting;
#[cfg(feature = "ocean")]
mod ocean;
#[cfg(feature = "output")]
mod output;
#[cfg(feature = "pack")]
mod pack;
#[cfg(feature = "scene")]
mod scene;
#[cfg(feature = "shaders")]
mod shaders;

/// A test area's Slang.
struct Area {
    /// The area's directory, `tests/<name>/`, and its output directory, `OUT_DIR/<name>/`.
    name: &'static str,
    /// Compiles the kernel sets the area's tests include, from the area's directory into the
    /// output directory, a further set into a directory of its own under it. Each set's
    /// [`Build::prefix`] is the area's name or starts with it, since every area shares the
    /// package; a copy of a crate's own root keeps that crate's name.
    ///
    /// [`Build::prefix`]: orr_shaders::build::Build::prefix
    build: fn(dir: &Path, out: &Path) -> Result<(), Error>,
}

const AREAS: &[Area] = &[
    #[cfg(feature = "atmosphere")]
    Area {
        name: "atmosphere",
        build: atmosphere::build,
    },
    #[cfg(feature = "clouds")]
    Area {
        name: "clouds",
        build: clouds::build,
    },
    #[cfg(feature = "gpu")]
    Area {
        name: "gpu",
        build: gpu::build,
    },
    #[cfg(feature = "lighting")]
    Area {
        name: "lighting",
        build: lighting::build,
    },
    #[cfg(feature = "ocean")]
    Area {
        name: "ocean",
        build: ocean::build,
    },
    #[cfg(feature = "output")]
    Area {
        name: "output",
        build: output::build,
    },
    #[cfg(feature = "pack")]
    Area {
        name: "pack",
        build: pack::build,
    },
    #[cfg(feature = "scene")]
    Area {
        name: "scene",
        build: scene::build,
    },
    #[cfg(feature = "shaders")]
    Area {
        name: "shaders",
        build: shaders::build,
    },
];

fn main() {
    println!("cargo::rerun-if-changed=build");
    println!("cargo::rustc-check-cfg=cfg(dlss)");
    println!("cargo::rustc-check-cfg=cfg(metalfx)");
    if env::var_os("DEP_ORR_OUTPUT_DLSS").is_some() {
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
