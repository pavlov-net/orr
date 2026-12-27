//! Hot reload: compiles watched modules again from source when their inputs change, or when a
//! path their compiles asked about resolves to another file, as a program compiles a module the
//! store lacks, into the kernel store if the program names one.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use std::{fs, ptr};

use super::code;
use super::compile::{self, Manifest, ManifestModule};
use super::roots::{Mounts, Source, Target};
use crate::{Code, KernelError, ShaderModule, Variant};

/// Watches the inputs of modules and compiles a module's code of one variant again when one of
/// them changes. Owns no thread: [`scan`] compiles on the calling thread. Needs the `hot-reload`
/// feature.
///
/// [`scan`]: Self::scan
pub struct Watcher {
    variant: Variant,
    modules: Vec<Watched>,
    lookups: Vec<Lookups>,
}

/// What the paths the compiles of one build's own or linked modules asked about resolve to.
/// Their sessions are shared, so a module's compile can ask about paths only another module's
/// reads: a change recompiles every module of the build.
struct Lookups {
    manifest: &'static str,
    linked: bool,
    mounts: Arc<Mounts>,
    resolved: BTreeMap<(Target, String), Option<Source>>,
}

impl Lookups {
    /// Resolves every path again. Whether one resolves to another file than it did.
    fn changed(&mut self) -> bool {
        let mut changed = false;
        for ((target, path), found) in &mut self.resolved {
            let now = self.mounts.find(path, *target);
            if now != *found {
                *found = now;
                changed = true;
            }
        }
        changed
    }
}

struct Watched {
    module: &'static ShaderModule,
    manifest: Arc<Manifest>,
    /// The module's entry in `manifest.modules`.
    index: usize,
    /// Its build's [`Lookups`] in the watcher's.
    lookups: usize,
    inputs: Vec<PathBuf>,
    /// The write time of each input when it was last compiled or first watched.
    stamps: Vec<Option<SystemTime>>,
    /// The code the module's pipelines run until a reload replaces it.
    built: &'static Code,
    /// The code of the last reload.
    reloaded: Option<Arc<Code>>,
}

/// One recompiled module.
pub enum Reload {
    /// New code for the module, whose entry points and interface are unchanged.
    Module {
        /// The module.
        module: &'static ShaderModule,
        /// Its new code, of the watcher's variant.
        code: Arc<Code>,
    },
    /// The module failed to compile, with Slang's file and line, or its entry points,
    /// interface or constants changed, which needs a rebuild. Its pipelines keep the old code.
    Rejected {
        /// The module.
        module: &'static ShaderModule,
        /// Slang's diagnostics, or what changed.
        reason: String,
    },
}

impl Reload {
    /// The module this is about.
    pub fn module(&self) -> &'static ShaderModule {
        match self {
            Self::Module { module, .. } | Self::Rejected { module, .. } => module,
        }
    }
}

impl fmt::Debug for Reload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Module { module, code } => write!(
                f,
                "Module({}, {} words, {:#018x})",
                module.name,
                code.spirv.len(),
                code.id
            ),
            Self::Rejected { module, reason } => write!(f, "Rejected({}: {reason})", module.name),
        }
    }
}

impl Watcher {
    /// A watcher that compiles `variant`, the one the watched modules' pipelines run.
    pub fn new(variant: Variant) -> Self {
        Self {
            variant,
            modules: Vec::new(),
            lookups: Vec::new(),
        }
    }

    /// Watches every input of `module` as its build manifest lists them, from its code of the
    /// watcher's variant, which this compiles if no kernel store has it. Idempotent.
    pub fn watch(&mut self, module: &'static ShaderModule) -> Result<(), KernelError> {
        if self.modules.iter().any(|w| ptr::eq(w.module, module)) {
            return Ok(());
        }
        let (manifest, index) = Manifest::of(module, self.variant)?;
        let built = module.code(self.variant)?;
        let entry = &manifest.modules[index];
        let lookups = match self
            .lookups
            .iter()
            .position(|l| l.manifest == module.manifest && l.linked == entry.linked)
        {
            Some(at) => at,
            None => {
                let resolved = compile::build_resolutions(module.manifest.as_ref(), entry.linked)
                    .map_err(|e| KernelError::Io {
                    path: module.manifest.into(),
                    message: e.to_string(),
                })?;
                self.lookups.push(Lookups {
                    manifest: module.manifest,
                    linked: entry.linked,
                    mounts: Arc::clone(&manifest.recipe(entry).mounts),
                    resolved: resolved
                        .into_iter()
                        .map(|(target, path, found)| ((target, path), found))
                        .collect(),
                });
                self.lookups.len() - 1
            }
        };
        let inputs = files(&manifest, entry, &entry.inputs);
        self.modules.push(Watched {
            module,
            stamps: inputs.iter().map(|p| stamp(p)).collect(),
            inputs,
            manifest,
            index,
            lookups,
            built,
            reloaded: None,
        });
        Ok(())
    }

    /// Blocking. Reads the write time of every watched input and resolves every path the
    /// compiles asked about, compiles the modules whose inputs changed or whose paths resolve
    /// to other files and returns one result per module that compiled to new code or was
    /// rejected. Runs as a loading job, never on the render thread.
    pub fn scan(&mut self) -> Vec<Reload> {
        let moved: Vec<bool> = self.lookups.iter_mut().map(Lookups::changed).collect();
        let mut seen: HashMap<PathBuf, Option<SystemTime>> = HashMap::new();
        let mut now = |p: &Path| *seen.entry(p.to_path_buf()).or_insert_with(|| stamp(p));
        let mut out = Vec::new();
        for i in 0..self.modules.len() {
            let w = &mut self.modules[i];
            let stamps: Vec<_> = w.inputs.iter().map(|p| now(p)).collect();
            if stamps == w.stamps && !moved[w.lookups] {
                continue;
            }
            w.stamps = stamps;
            let module = w.module;
            match self.recompile(i, &mut now) {
                Ok(Some(code)) => out.push(Reload::Module { module, code }),
                Ok(None) => {}
                Err(reason) => out.push(Reload::Rejected { module, reason }),
            }
        }
        out
    }

    /// Compiles the `i`th module again from source, into the kernel store if there is one. `None`
    /// when the code is what its pipelines run.
    fn recompile(
        &mut self,
        i: usize,
        now: &mut impl FnMut(&Path) -> Option<SystemTime>,
    ) -> Result<Option<Arc<Code>>, String> {
        let variant = self.variant;
        let w = &mut self.modules[i];
        let manifest = Arc::clone(&w.manifest);
        let fresh = code::compile_code(
            &manifest,
            &manifest.modules[w.index],
            variant,
            crate::kernel_store().as_deref(),
        )?;
        self.lookups[w.lookups].resolved.extend(
            fresh
                .resolved
                .into_iter()
                .map(|(target, path, found)| ((target, path), found)),
        );
        w.inputs = files(&manifest, &manifest.modules[w.index], &fresh.inputs);
        w.stamps = w.inputs.iter().map(|p| now(p)).collect();
        if runs_alike(w.reloaded.as_deref().unwrap_or(w.built), &fresh.code) {
            return Ok(None);
        }
        if let Some(store) = crate::kernel_store() {
            crate::kernel::put(&store, &fresh.key, &fresh.code).map_err(|e| e.to_string())?;
        }
        let code = Arc::new(fresh.code);
        w.reloaded = Some(Arc::clone(&code));
        Ok(Some(code))
    }
}

/// Whether pipelines from `a` and `b` run the same: their SPIR-V and Metal libraries match.
fn runs_alike(a: &Code, b: &Code) -> bool {
    a.spirv == b.spirv
        && a.metallib == b.metallib
        && a.metallib_fragment == b.metallib_fragment
        && a.metallib_stages == b.metallib_stages
}

fn files(manifest: &Manifest, module: &ManifestModule, sources: &[Source]) -> Vec<PathBuf> {
    let mounts = &manifest.recipe(module).mounts;
    sources.iter().map(|s| mounts.file(s)).collect()
}

fn stamp(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}
