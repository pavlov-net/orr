//! Build-script support: reads a crate's Slang kernels with the Vulkan SDK's Slang in process,
//! checks layouts and lints, and generates Rust; and compiles the kernels' code.

mod api;
mod code;
mod codegen;
mod compile;
mod cpu;
mod doc;
mod editor;
mod layout;
mod link;
mod lint;
mod locate;
mod metal;
mod metal_pipeline;
mod model;
#[cfg(feature = "hot-reload")]
mod reload;
mod roots;
mod slang;
mod spirv;
mod sys;
mod toolchain;
mod vfs;

pub use api::{ApiDecl, ApiModule, SlangApi};
pub(crate) use code::compile_variant;
pub use compile::{
    Build, MANIFEST_VAR_PREFIX, Manifest, ManifestModule, Output, concurrently, publish_union,
};
pub use cpu::CpuLibrary;
pub use editor::Editor;
pub use link::LinkPoint;
pub use lint::{Lint, LintError};
use locate::{SLANG_VERSION, VULKAN_SDK_VERSION};
#[cfg(feature = "hot-reload")]
pub use reload::{Reload, Watcher};
use toolchain::{SLANG_STD, SLANGC_OPTIONS};

use std::path::{Path, PathBuf};
use std::{env, io};

/// libloading's own message names only the call that failed; the OS's reason is its source.
fn load_reason(e: &libloading::Error) -> String {
    use std::error::Error;
    e.source()
        .map_or_else(|| e.to_string(), |reason| format!("{e}: {reason}"))
}

/// A build failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// `VULKAN_SDK`, `ORR_TOOLS` or a fetched tool's `ORR_<ITEM>` variable holds a path that is
    /// not absolute or does not exist.
    #[error("{var} is {}, which {problem}", path.display())]
    BadPath {
        /// The variable.
        var: String,
        /// Its value.
        path: PathBuf,
        /// What is wrong with it.
        problem: &'static str,
    },
    /// A fetched tool or data file is in neither its `ORR_<ITEM>` variable, `ORR_TOOLS` nor
    /// a `.tools` directory above the crate.
    #[error(
        "{} not found: set {var}, or run `cargo run -p setup` to put it in .tools (ORR_TOOLS, or the nearest .tools in or above {})",
        relative.display(),
        searched_from.display()
    )]
    NotFetched {
        /// The `ORR_<ITEM>` variable that names the file.
        var: String,
        /// Its path under a tools directory.
        relative: PathBuf,
        /// The directory the search for `.tools` started from.
        searched_from: PathBuf,
    },
    /// `VULKAN_SDK` is unset.
    #[error(
        "VULKAN_SDK is unset; orr compiles its kernels with the Slang of Vulkan SDK {VULKAN_SDK_VERSION}: install it and set VULKAN_SDK to its root (on macOS, source its setup-env.sh)"
    )]
    NoVulkanSdk,
    /// The Vulkan SDK in `VULKAN_SDK` has no Slang library.
    #[error(
        "the Vulkan SDK at {} has no Slang library; orr needs Vulkan SDK {VULKAN_SDK_VERSION} with its Slang",
        sdk.display()
    )]
    NoSlang {
        /// The SDK root.
        sdk: PathBuf,
    },
    /// The SDK's Slang library could not be loaded, or lacks a function of the Slang orr needs.
    #[error(
        "cannot load the Slang library at {}: {}; orr needs exactly Slang {SLANG_VERSION}, from Vulkan SDK {VULKAN_SDK_VERSION}",
        path.display(),
        load_reason(source)
    )]
    LibraryLoad {
        /// The library's path.
        path: PathBuf,
        /// Why it did not load.
        source: libloading::Error,
    },
    /// The Slang library reports a version other than the one orr needs.
    #[error(
        "Slang library at {} is version {found:?}; orr needs exactly {SLANG_VERSION}: set VULKAN_SDK to Vulkan SDK {VULKAN_SDK_VERSION}",
        path.display()
    )]
    SlangVersion {
        /// The library's path.
        path: PathBuf,
        /// The version it reports.
        found: String,
    },
    /// The Metal compiler of the target's SDK did not report its version.
    #[error("{0}")]
    MetalCompiler(String),
    /// The build runs outside cargo: `CARGO_MANIFEST_DIR` is unset.
    #[error(
        "CARGO_MANIFEST_DIR is unset; orr_shaders::build runs from a cargo build script or test"
    )]
    NoManifestDir,
    /// [`Build::dep`] or [`publish_union`] names a crate that publishes nothing: it is not a
    /// direct dependency, or has no such `links` value.
    #[error("{var} is unset; the build needs a direct dependency that publishes it")]
    NoDep {
        /// The variable the dependency's build script would set.
        var: String,
    },
    /// `OUT_DIR` is unset and [`Build::out_dir`] was not called.
    #[error("OUT_DIR is unset; run from a build script or call Build::out_dir")]
    NoOutDir,
    /// A file could not be read or written.
    #[error("{}: {source}", path.display())]
    Io {
        /// The file.
        path: PathBuf,
        /// What failed.
        source: io::Error,
    },
    /// The Slang library failed outside compiling source.
    #[error("{module}: {message}")]
    Slang {
        /// The module Slang was working on.
        module: String,
        /// Slang's message.
        message: String,
    },
    /// Slang rejected the module; warnings count as errors.
    #[error("{module} failed to compile:\n{diagnostics}")]
    Compile {
        /// The module.
        module: String,
        /// Slang's diagnostics.
        diagnostics: String,
    },
    /// The module uses a type the build cannot map to Rust, or reflection and SPIR-V
    /// disagree about it.
    #[error("{module}: {message}")]
    Reflection {
        /// The module.
        module: String,
        /// What the type is and why it does not map.
        message: String,
    },
    /// Generated Rust cannot reproduce the SPIR-V layout.
    #[error("{module}: layout mismatch in struct {structure}, field {field}: {message}")]
    Layout {
        /// The module.
        module: String,
        /// The Slang struct.
        structure: String,
        /// The field whose place or size differs.
        field: String,
        /// How it differs.
        message: String,
    },
    /// Two modules of one crate define the same struct name with different layouts.
    #[error("struct {name} differs between modules {first} and {second}")]
    StructConflict {
        /// The struct's name.
        name: String,
        /// The module that defined it first.
        first: String,
        /// The module whose definition differs.
        second: String,
    },
    /// The [`Build::link`] calls or a link-points file are invalid.
    #[error("{message}")]
    Link {
        /// What is wrong.
        message: String,
    },
    /// Two directories are mounted at one virtual path: two roots have one prefix.
    #[error("{at} is both {} and {}", first.display(), second.display())]
    Mount {
        /// The virtual path.
        at: String,
        /// The first directory mounted there.
        first: PathBuf,
        /// The second.
        second: PathBuf,
    },
    /// A build manifest could not be read, or does not list a module.
    #[error("{}: {message}", path.display())]
    Manifest {
        /// The manifest's path.
        path: PathBuf,
        /// What is wrong.
        message: String,
    },
    /// One or more lints failed.
    #[error("{}", lint_lines(.0))]
    Lints(Vec<LintError>),
}

/// A tool or data file that `cargo run -p setup` fetches: the path in `var` (`ORR_<ITEM>`)
/// when set, else `relative` under `ORR_TOOLS`, else under the nearest `.tools` in or above
/// `CARGO_MANIFEST_DIR`. The variables must hold absolute paths. Prints the `rerun-if` lines
/// for the variables and the path found.
#[allow(clippy::print_stdout)]
pub fn fetched(var: &str, relative: impl AsRef<Path>) -> Result<PathBuf, Error> {
    let relative = relative.as_ref();
    println!("cargo::rerun-if-env-changed={var}");
    println!("cargo::rerun-if-env-changed=ORR_TOOLS");
    let start = env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .ok_or(Error::NoManifestDir)?;
    let found = if let Some(path) = existing_var(var)? {
        Some(path)
    } else if let Some(tools) = absolute_var("ORR_TOOLS")? {
        Some(tools.join(relative)).filter(|p| p.exists())
    } else {
        start
            .ancestors()
            .map(|d| d.join(".tools").join(relative))
            .find(|p| p.exists())
    };
    let path = found.ok_or_else(|| Error::NotFetched {
        var: var.to_owned(),
        relative: relative.to_owned(),
        searched_from: start,
    })?;
    println!("cargo::rerun-if-changed={}", path.display());
    Ok(path)
}

/// The path in the variable `name`, when set and not empty, which must be absolute: build scripts
/// run in their own crate's directory, so a relative path would name a different place for each
/// crate.
fn absolute_var(name: &str) -> Result<Option<PathBuf>, Error> {
    match env::var_os(name).filter(|v| !v.is_empty()) {
        Some(v) if !Path::new(&v).is_absolute() => Err(Error::BadPath {
            var: name.to_owned(),
            path: v.into(),
            problem: "is not an absolute path",
        }),
        v => Ok(v.map(PathBuf::from)),
    }
}

/// As [`absolute_var`], and the path must exist.
fn existing_var(name: &str) -> Result<Option<PathBuf>, Error> {
    match absolute_var(name)? {
        Some(path) if !path.exists() => Err(Error::BadPath {
            var: name.to_owned(),
            path,
            problem: "does not exist",
        }),
        v => Ok(v),
    }
}

fn lint_lines(lints: &[LintError]) -> String {
    lints
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}
