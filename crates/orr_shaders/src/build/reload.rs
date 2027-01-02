//! Hot reload: compiles watched modules again from source when their inputs change, or when a
//! path their compiles asked about resolves to another file, as a program compiles a module the
//! store lacks, into the kernel store if the program names one.

use std::collections::{BTreeMap, HashMap};
use std::ffi::OsString;
use std::fmt;
use std::fs::FileType;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use std::{fs, io, ptr};

use super::code;
use super::compile::{self, Manifest, ManifestModule};
use super::roots::{Mounts, Source, Target};
use super::vfs::Resolved;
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
    /// The directories that decide that, as they were when every path was last resolved. Empty when
    /// paths have come since.
    directories: BTreeMap<PathBuf, Arc<Listing>>,
}

impl Lookups {
    /// Resolves every path again if a directory that decides it differs, as `list` gives them.
    /// Whether one resolves to another file than it did.
    fn changed(&mut self, list: &mut impl FnMut(&Path) -> Arc<Listing>) -> bool {
        let same = |(dir, was): (&PathBuf, &Arc<Listing>)| list(dir) == *was;
        if !self.directories.is_empty() && self.directories.iter().all(same) {
            return false;
        }
        let paths = self.resolved.keys().map(|(_, path)| path.as_str());
        let directories = self.mounts.directories(paths).into_iter();
        self.directories = directories.map(|dir| (dir.clone(), list(&dir))).collect();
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

    /// Adds what a compile's paths resolved to. One that resolves otherwise by now is left for the
    /// next scan to find, as other modules may ask about it.
    fn add(&mut self, resolved: Vec<Resolved>) {
        self.directories.clear();
        for (target, path, found) in resolved {
            self.resolved.entry((target, path)).or_insert(found);
        }
    }
}

/// What paths in a directory resolve by: the type of each entry, or of what a link leads to, None
/// for one that leads nowhere. None for a directory that can't be read.
type Listing = Option<BTreeMap<OsString, Option<FileType>>>;

fn listing(dir: &Path) -> Listing {
    let named = |entry: io::Result<fs::DirEntry>| {
        let entry = entry?;
        let own = entry.file_type()?;
        let kind = if own.is_symlink() {
            fs::metadata(entry.path()).ok().map(|m| m.file_type())
        } else {
            Some(own)
        };
        Ok((entry.file_name(), kind))
    };
    let names: io::Result<_> = fs::read_dir(dir).and_then(|all| all.map(named).collect());
    names.ok()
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
    /// The key of the code the module's pipelines run until a reload replaces it.
    built: [u8; 32],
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
            Self::Module { module, code } => {
                write!(f, "Module({}, {:#018x})", module.name, code.id)
            }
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

    /// Watches every input of `module` as its build manifest lists them. Compiles nothing.
    /// Idempotent.
    pub fn watch(&mut self, module: &'static ShaderModule) -> Result<(), KernelError> {
        if self.modules.iter().any(|w| ptr::eq(w.module, module)) {
            return Ok(());
        }
        let (manifest, index) = Manifest::of(module, self.variant)?;
        let built = module.variant_key(self.variant)?;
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
                    directories: BTreeMap::new(),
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

    /// Blocking. Reads the write time of every watched input and lists the directories that decide
    /// what the paths the compiles asked about resolve to, compiles the modules whose inputs
    /// changed or whose paths resolve to other files and returns one result per module that
    /// compiled to new code or was rejected. Runs as a loading job, never on the render thread.
    pub fn scan(&mut self) -> Vec<Reload> {
        let mut listed: HashMap<PathBuf, Arc<Listing>> = HashMap::new();
        let mut list = |dir: &Path| {
            let entry = listed.entry(dir.to_path_buf());
            Arc::clone(entry.or_insert_with(|| Arc::new(listing(dir))))
        };
        let moved: Vec<bool> = (self.lookups.iter_mut())
            .map(|l| l.changed(&mut list))
            .collect();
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
        let module = &manifest.modules[w.index];
        let store = crate::kernel_store();
        let fresh = match code::compile_code(&manifest, module, variant, store.as_deref()) {
            Ok(fresh) => fresh,
            Err(rejected) => {
                // The mistake may be in a file that the module did not import before.
                let found = rejected
                    .resolved
                    .iter()
                    .filter_map(|(_, _, found)| found.as_ref());
                w.inputs.extend(files(&manifest, module, found));
                w.inputs.sort();
                w.inputs.dedup();
                w.stamps = w.inputs.iter().map(|p| now(p)).collect();
                self.lookups[w.lookups].add(rejected.resolved);
                return Err(rejected.message);
            }
        };
        self.lookups[w.lookups].add(fresh.resolved);
        w.inputs = files(&manifest, module, &fresh.inputs);
        w.stamps = w.inputs.iter().map(|p| now(p)).collect();
        let mut code = fresh.code;
        if let Some(store) = store {
            crate::kernel::put(&store, &fresh.key, &code).map_err(|e| e.to_string())?;
            code = code.kept();
        }
        // Pipelines take the build's code from the same place. If none has yet, that is now the
        // code of the sources as they are.
        let runs = match &w.reloaded {
            Some(code) => Some(&**code),
            None => w.module.code_of(variant, &w.built).ok(),
        };
        if runs.is_some_and(|runs| runs_alike(runs, &code)) {
            return Ok(None);
        }
        let code = Arc::new(code);
        w.reloaded = Some(Arc::clone(&code));
        Ok(Some(code))
    }
}

/// Whether pipelines from `a` and `b` run the same: their Metal libraries match, and their SPIR-V
/// where pipelines take it.
fn runs_alike(a: &Code, b: &Code) -> bool {
    (a.runs_libraries() || a.spirv == b.spirv)
        && a.metallib == b.metallib
        && a.metallib_fragment == b.metallib_fragment
        && a.metallib_stages == b.metallib_stages
}

fn files<'a>(
    manifest: &Manifest,
    module: &ManifestModule,
    sources: impl IntoIterator<Item = &'a Source>,
) -> Vec<PathBuf> {
    let mounts = &manifest.recipe(module).mounts;
    sources.into_iter().map(|s| mounts.file(s)).collect()
}

fn stamp(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}

#[cfg(test)]
mod tests {
    use super::super::paths::real;
    use super::super::roots::Root;
    use super::*;

    /// The place of a module that no compile found, in a directory that isn't there yet.
    #[test]
    fn a_path_resolves_again_when_a_directory_on_its_way_changes() {
        let dir = std::env::temp_dir().join(format!("orr-reload-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let dir = real(&dir);
        let mounts = Mounts::new(&[Root::prefixed("dep", &dir)], &[]).unwrap();
        let path = "/dep/a/b.slang".to_owned();
        let mut lookups = Lookups {
            manifest: "",
            linked: false,
            mounts: Arc::new(mounts),
            resolved: BTreeMap::from([((Target::Spirv, path), None)]),
            directories: BTreeMap::new(),
        };
        let mut changed = || lookups.changed(&mut |dir| Arc::new(listing(dir)));
        assert!(!changed());
        let within = dir.join("a");
        fs::create_dir(&within).unwrap();
        assert!(!changed());
        for file in ["b.slang", "b.spirv.slang"] {
            fs::write(within.join(file), "").unwrap();
            assert!(changed(), "{file}");
            assert!(!changed(), "{file}");
        }
        fs::remove_dir_all(&within).unwrap();
        assert!(changed());
        assert!(!changed());
        fs::remove_dir_all(&dir).unwrap();
    }
}
