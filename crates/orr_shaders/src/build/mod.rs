//! Build-script support: reads a crate's Slang kernels with the pinned Slang in process,
//! checks layouts and lints, and generates Rust; and compiles the kernels' code.

mod api;
mod code;
mod codegen;
mod compile;
mod cpu;
mod doc;
mod editor;
mod interfaces;
mod layout;
mod link;
mod lint;
mod locate;
mod metal;
mod metal_pipeline;
mod model;
mod paths;
mod portable;
#[cfg(feature = "hot-reload")]
mod reload;
mod roots;
mod slang;
mod spirv;
mod sys;
mod toolchain;
mod vfs;

pub use api::{ApiDecl, ApiModule, SlangApi};
pub(crate) use code::{compile_variant, source_key};
pub use compile::{
    Build, MANIFEST_VAR_PREFIX, Manifest, ManifestModule, Output, concurrently, publish_union,
};
pub use cpu::CpuLibrary;
pub use editor::Editor;
pub use link::LinkPoint;
pub use lint::{Lint, LintError};
use locate::{GET_SLANG, SLANG_VERSION};
pub use paths::real as real_path;
#[cfg(feature = "hot-reload")]
pub use reload::{Reload, Watcher};
use toolchain::{SLANG_STD, SLANGC_OPTIONS};

use std::io;
use std::path::PathBuf;

/// libloading's own message names only the call that failed; the OS's reason is its source.
fn load_reason(e: &libloading::Error) -> String {
    use std::error::Error;
    e.source()
        .map_or_else(|| e.to_string(), |reason| format!("{e}: {reason}"))
}

/// A build failure.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// `SLANG_DIR` or `VULKAN_SDK` holds a path that is not absolute, does not exist, or holds no
    /// Slang.
    #[error("{variable} is {}, which {problem}", path.display())]
    BadSlangDir {
        /// The variable.
        variable: &'static str,
        /// Its value.
        path: PathBuf,
        /// What is wrong with it.
        problem: &'static str,
    },
    /// Neither `SLANG_DIR` nor `VULKAN_SDK` is set.
    #[error("SLANG_DIR is unset; orr compiles its kernels with Slang {SLANG_VERSION}: {GET_SLANG}")]
    NoSlang,
    /// The Slang library could not be loaded, or lacks a function of the Slang orr needs.
    #[error(
        "cannot load the Slang library at {}: {}; orr needs exactly Slang {SLANG_VERSION}",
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
        "Slang library at {} is version {found:?}; orr needs exactly {SLANG_VERSION}: {GET_SLANG}",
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
    /// [`Build::kernels_of`] names a folder that no dependency's Slang has.
    #[error(
        "no shader root has a folder of modules {0}; it is a dependency's, given by Build::dep"
    )]
    NoModules(String),
    /// `OUT_DIR` is unset and [`Build::out_dir`] was given no absolute path.
    #[error("OUT_DIR is unset; run from a build script or give Build::out_dir an absolute path")]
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
    /// Two files or directories have one name: two roots have one prefix, or a root's prefix names a
    /// kernel or directory of another root.
    #[error("{at} is both {} and {}", first.display(), second.display())]
    Mount {
        /// The name, as a path.
        at: String,
        /// The first with it.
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

fn lint_lines(lints: &[LintError]) -> String {
    lints
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}
