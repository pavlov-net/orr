use std::collections::BTreeSet;
use std::env;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use super::Error;
use super::compile::{canonical, out_dir, read, required, write};
use super::interfaces::Sources;
use super::link::{self, Link, Linker};
use super::paths::in_package;
use super::roots::{self, Mounts, Root, Target};
use super::slang::GlobalSession;
use super::vfs::Reads;
use crate::LinkPoint;

/// Options of the C++ session; include roots follow.
const OPTIONS: &[&str] = &[
    "-std",
    "2026",
    "-target",
    "cpp",
    "-matrix-layout-row-major",
    "-warnings-as-errors",
    "all",
];

/// Compiles Slang modules for the CPU and links them into the crate as a static library,
/// so tests can call shader code. Used from `build.rs`.
///
/// Functions marked `export __extern_cpp` are callable from Rust through `extern "C"` with
/// C types (`float`, `uint32_t`, pointers to `#[repr(C)]` data). Matrices are row-major,
/// as on the GPU. Results differ from the GPU in FMA contraction, denormals and
/// transcendental precision, so CPU tests compare against references and GPU tests compare
/// against the CPU.
///
/// ```no_run
/// orr_shaders::build::CpuLibrary::new()
///     .source("slang/packing.slang")
///     .compile("shader_cpu")
///     .unwrap_or_else(|e| panic!("{e}"));
/// ```
///
/// Relative paths of sources are under the package, as [`Build`](super::Build)'s are.
#[derive(Default)]
pub struct CpuLibrary {
    sources: Vec<PathBuf>,
    includes: Vec<Root>,
    deps: Vec<String>,
    defines: Vec<String>,
    links: Vec<Link>,
    out_dir: Option<PathBuf>,
}

impl CpuLibrary {
    /// A library of no modules yet.
    pub fn new() -> Self {
        Self::default()
    }

    /// One more module to compile.
    pub fn source(mut self, path: impl AsRef<Path>) -> Self {
        self.sources.push(in_package(path.as_ref()));
        self
    }

    /// One more import root. `orr_shaders`' and `orr_color`'s Slang roots are always present.
    pub fn include(mut self, dir: impl AsRef<Path>) -> Self {
        self.includes.push(Root::plain(in_package(dir.as_ref())));
        self
    }

    /// One more import root whose modules are imported as `<prefix>.<path>`.
    pub fn include_as(mut self, prefix: &str, dir: impl AsRef<Path>) -> Self {
        self.includes
            .push(Root::prefixed(prefix, in_package(dir.as_ref())));
        self
    }

    /// The shader roots the direct dependency with `links = "<links>"` publishes, as
    /// [`Build::dep`](super::Build::dep) reads them. Repeatable.
    pub fn dep(mut self, links: &str) -> Self {
        self.deps.push(links.to_owned());
        self
    }

    /// Defines a preprocessor macro for every source, as `-D name=value`.
    pub fn define(mut self, name: &str, value: &str) -> Self {
        self.defines.push(format!("{name}={value}"));
        self
    }

    /// Links Slang type `ty` from the module named `module` of an import root into every source
    /// that uses `point`, with the same generated module and ids as
    /// [`Build::link`](super::Build::link).
    pub fn link(mut self, point: LinkPoint, name: &str, module: &str, ty: &str) -> Self {
        self.links.push(Link::new(point, name, module, ty));
        self
    }

    /// Writes the C++ here instead of `OUT_DIR`. A relative path is under `OUT_DIR`.
    pub fn out_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.out_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Emits one C++ file for all sources (Slang's C++ prelude inlined) with the pinned Slang, as
    /// [`Build::compile`](super::Build::compile) locates it, compiles the file into the static
    /// library `name` and links it into the crate. Prints `rerun-if-changed` lines for every
    /// Slang input.
    pub fn compile(self, name: &str) -> Result<(), Error> {
        let lib = super::toolchain::load()?;
        let manifest = env::var_os("CARGO_MANIFEST_DIR")
            .map(PathBuf::from)
            .ok_or(Error::NoManifestDir)?;
        let out_dir = out_dir(self.out_dir.as_deref())?;
        let mut includes = self.includes;
        for dep in &self.deps {
            includes.extend(roots::parse_list(&required(dep, "SHADER_DIRS")?));
        }
        let mut import_roots = Vec::new();
        for root in &includes {
            let root = root.canonical()?;
            if !import_roots.contains(&root) {
                import_roots.push(root);
            }
        }
        import_roots.extend(roots::library()?);
        let crate_dir = canonical(&manifest)?;
        let mounts = Arc::new(Mounts::new(
            &import_roots,
            &[("crate", &crate_dir), ("out", &out_dir)],
        )?);
        let links = link::resolve(&self.links, &mounts, Target::Cpu, None)?;
        let mut options: Vec<String> = OPTIONS.iter().map(|s| (*s).to_owned()).collect();
        for path in mounts.search_paths() {
            options.extend(["-I".to_owned(), path]);
        }
        for define in &self.defines {
            options.extend(["-D".to_owned(), define.clone()]);
        }
        let slang_err = |message: String| Error::Slang {
            module: name.to_owned(),
            message,
        };
        let compile_err = |diagnostics: String| Error::Compile {
            module: name.to_owned(),
            diagnostics,
        };
        let global = GlobalSession::new(&lib).map_err(slang_err)?;
        let session = global
            .session(&options, Target::Cpu, &Reads::new(&mounts))
            .map_err(slang_err)?;
        let sources = Sources::new(&mounts);
        let mut modules = Vec::new();
        let mut inputs = Vec::new();
        let mut points = BTreeSet::new();
        for source in &self.sources {
            let path = canonical(source)?;
            let text = read(&path)?;
            let at = mounts.reach(&path).ok_or_else(|| {
                let path = path.display();
                slang_err(format!(
                    "{path} is in no directory the build reads modules from"
                ))
            })??;
            let stem = path
                .file_stem()
                .map_or_default(|s| s.to_string_lossy().into_owned());
            let module = session
                .load(&stem, &session.path(&at), &text)
                .map_err(compile_err)?;
            inputs.extend(module.dependencies());
            modules.push(module);
            if !links.is_empty() {
                points.extend(sources.points(&[Target::Cpu], [&at]));
            }
        }
        let modules_dir = out_dir.join(format!("{name}-link"));
        let mut linker = Linker::new(&links, &sources, &[Target::Cpu], &modules_dir);
        for m in linker.modules(&points)?.0 {
            let module = session
                .load(&m.module, &session.path(&m.path), &m.source)
                .map_err(compile_err)?;
            link::check_overrides(&session, &m).map_err(|message| Error::Link { message })?;
            inputs.extend(module.dependencies());
            modules.push(module);
        }
        let Some((first, rest)) = modules.split_first() else {
            return Err(slang_err("no sources".to_owned()));
        };
        let program = session.link(first, rest, |_| None).map_err(compile_err)?;
        let cpp = program.text().map_err(compile_err)?;
        if cpp.contains("KernelContext") {
            return Err(slang_err(
                "the exported functions read global shader parameters (specialization constants, \
                 resources or uniforms), which the C++ target passes as an extra KernelContext \
                 argument that `extern \"C\"` callers cannot supply"
                    .to_owned(),
            ));
        }
        let cpp_path = out_dir.join(format!("{name}.cpp"));
        write(&cpp_path, cpp.as_bytes())?;

        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .warnings(false)
            // Tests compare this code to Rust bit for bit, and Clang fuses `a * b + c` on Arm.
            .flag_if_supported("-ffp-contract=off")
            .file(&cpp_path)
            .try_compile(name)
            .map_err(|e| Error::Slang {
                module: name.to_owned(),
                message: format!("C++ compile of {} failed: {e}", cpp_path.display()),
            })?;

        inputs.sort();
        inputs.dedup();
        #[allow(clippy::print_stdout)]
        for input in inputs {
            println!("cargo::rerun-if-changed={}", mounts.file(&input).display());
        }
        Ok(())
    }
}
