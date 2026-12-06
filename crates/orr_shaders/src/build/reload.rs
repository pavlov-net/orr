//! Hot reload: recompiles watched modules from source when their inputs change.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use std::{fs, ptr};

use super::compile::{self, Manifest, Settings, Unit};
use super::link::LinkModule;
use super::roots::Target;
use super::slang::{GlobalSession, Library};
use super::{Error, toolchain};
use crate::ShaderModule;

/// Watches the inputs of compiled-in modules and recompiles a module when one of them
/// changes, with the options its build manifest records. Owns no thread: [`scan`] compiles
/// on the calling thread.
///
/// [`scan`]: Self::scan
#[derive(Default)]
pub struct Watcher {
    manifests: HashMap<&'static str, Arc<Manifest>>,
    modules: Vec<Watched>,
    lib: Option<Arc<Library>>,
}

struct Watched {
    module: &'static ShaderModule,
    manifest: Arc<Manifest>,
    /// The module's entry in `manifest.modules`.
    index: usize,
    inputs: Vec<PathBuf>,
    /// The write time of each input when it was last compiled or first watched.
    stamps: Vec<Option<SystemTime>>,
    /// The hash of the SPIR-V the module's pipelines run.
    hash: u64,
}

/// One recompiled module.
pub enum Reload {
    /// New SPIR-V for `module`, whose entry points and interface are unchanged. Its debug
    /// info is embedded. With the Metal libraries built from it, as
    /// [`ShaderModule::metallib`], [`ShaderModule::metallib_fragment`] and
    /// [`ShaderModule::metallib_stages`], when the module's build made them; empty otherwise.
    Module {
        module: &'static ShaderModule,
        spirv: Arc<[u32]>,
        metallib: Arc<[u8]>,
        metallib_fragment: Arc<[u8]>,
        metallib_stages: Arc<[u8]>,
        hash: u64,
    },
    /// The module failed to compile, with Slang's file and line, or its entry points or
    /// interface changed, which needs a rebuild. Its pipelines keep the old SPIR-V.
    Rejected {
        module: &'static ShaderModule,
        reason: String,
    },
}

impl Reload {
    pub fn module(&self) -> &'static ShaderModule {
        match self {
            Self::Module { module, .. } | Self::Rejected { module, .. } => module,
        }
    }
}

impl fmt::Debug for Reload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Module {
                module,
                spirv,
                hash,
                ..
            } => write!(
                f,
                "Module({}, {} words, {hash:#018x})",
                module.name,
                spirv.len()
            ),
            Self::Rejected { module, reason } => write!(f, "Rejected({}: {reason})", module.name),
        }
    }
}

impl Watcher {
    pub fn new() -> Self {
        Self::default()
    }

    /// Watches every input of `module` as its build manifest lists them. Idempotent.
    pub fn watch(&mut self, module: &'static ShaderModule) -> Result<(), Error> {
        if self.modules.iter().any(|w| ptr::eq(w.module, module)) {
            return Ok(());
        }
        let manifest = match self.manifests.get(module.manifest) {
            Some(m) => Arc::clone(m),
            None => {
                let m = Arc::new(read_manifest(Path::new(module.manifest))?);
                self.manifests.insert(module.manifest, Arc::clone(&m));
                m
            }
        };
        let index = find(&manifest, module).ok_or_else(|| Error::Manifest {
            path: module.manifest.into(),
            message: format!("lists no module {}", module.name),
        })?;
        let inputs = manifest.modules[index].inputs.clone();
        self.modules.push(Watched {
            module,
            stamps: inputs.iter().map(|p| stamp(p)).collect(),
            inputs,
            manifest,
            index,
            hash: module.hash,
        });
        Ok(())
    }

    /// Blocking. Reads the write time of every watched input, recompiles the modules whose
    /// inputs changed and returns one result per module that compiled to new SPIR-V or
    /// was rejected. Runs as a loading job, never on the render thread.
    pub fn scan(&mut self) -> Vec<Reload> {
        let mut seen: HashMap<PathBuf, Option<SystemTime>> = HashMap::new();
        let mut now = |p: &Path| *seen.entry(p.to_path_buf()).or_insert_with(|| stamp(p));
        let mut changed = Vec::new();
        for (i, w) in self.modules.iter_mut().enumerate() {
            let stamps: Vec<_> = w.inputs.iter().map(|p| now(p)).collect();
            if stamps != w.stamps {
                w.stamps = stamps;
                changed.push(i);
            }
        }
        if changed.is_empty() {
            return Vec::new();
        }
        let library = self.modules[changed[0]].manifest.library.clone();
        let global = self.session(&library);
        let mut out = Vec::new();
        for i in changed {
            let w = &mut self.modules[i];
            let result = match &global {
                Ok(global) => recompile(global, w, &mut now),
                Err(reason) => Err(reason.clone()),
            };
            match result {
                Ok(Some(reload)) => out.push(reload),
                Ok(None) => {}
                Err(reason) => out.push(Reload::Rejected {
                    module: w.module,
                    reason,
                }),
            }
        }
        out
    }

    /// A global session over the Slang library at `path`, loaded once.
    fn session(&mut self, path: &Path) -> Result<GlobalSession, String> {
        let lib = match &self.lib {
            Some(lib) => Arc::clone(lib),
            None => {
                let lib = toolchain::load_library(path).map_err(|e| e.to_string())?;
                self.lib = Some(Arc::clone(&lib));
                lib
            }
        };
        GlobalSession::new(lib)
    }
}

/// Compiles `w` again from source. `None` when the SPIR-V is what its pipelines run.
fn recompile(
    global: &GlobalSession,
    w: &mut Watched,
    now: &mut impl FnMut(&Path) -> Option<SystemTime>,
) -> Result<Option<Reload>, String> {
    let manifest = &*w.manifest;
    let entry = &manifest.modules[w.index];
    let (mut options, mounts, metal_options) = if entry.linked {
        (
            manifest.linked_options.clone(),
            &manifest.linked_mounts,
            &manifest.linked_metal_options,
        )
    } else {
        (
            manifest.options.clone(),
            &manifest.mounts,
            &manifest.metal_options,
        )
    };
    let mounts = Arc::new(mounts.clone());
    options.retain(|o| o != "-separate-debug-info");
    let session = global.session(&options, &mounts, Target::Spirv)?;
    let read = |path: &Path| compile::read(path).map_err(|e| e.to_string());
    let source = read(&entry.kernel)?;
    let links = entry
        .links
        .iter()
        .map(|l| {
            Ok(LinkModule {
                module: l.module.clone(),
                path: l.path.clone(),
                source: read(&l.path)?,
                point: l.point,
                types: l.types.clone(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let settings = Settings {
        tool: "",
        options: &options,
        metal: metal_options.as_deref(),
        metal_sdk: manifest.metal_sdk.as_deref(),
        asserts: manifest.asserts,
        debug: manifest.debug,
        separate_debug: false,
        fp_precise: options
            .windows(2)
            .any(|w| w[0] == "-fp-mode" && w[1] == "precise"),
        omm: manifest.omm,
        neural: manifest.neural,
        mounts: &mounts,
    };
    let unit = Unit {
        name: &entry.name,
        module: &entry.module,
        path: &entry.kernel,
        source: &source,
        links: &links,
    };
    let compiled =
        compile::compile_kernel(&session, &settings, &unit).map_err(|e| e.to_string())?;
    w.stamps = compiled.inputs.iter().map(|p| now(p)).collect();
    w.inputs = compiled.inputs;

    let module = w.module;
    let entries = &compiled.model.entries;
    let same_entries = entries.len() == module.entry_points.len()
        && module.entry_points.iter().all(|e| {
            entries.iter().any(|n| {
                n.name.as_bytes() == e.name.to_bytes()
                    && n.stage == e.stage
                    && n.workgroup == e.workgroup
            })
        });
    if !same_entries {
        return Err(format!(
            "{}: rebuild required: its entry points, stages or workgroup sizes changed",
            module.name
        ));
    }
    let interface = compile::interface_hash(&compiled.model);
    if let Some(e) = module
        .entry_points
        .iter()
        .find(|e| e.interface != interface)
    {
        return Err(format!(
            "{}: rebuild required: the root layout or specialization constants of {:?} changed",
            module.name, e.name
        ));
    }
    if compiled.emitted.omm != module.omm {
        return Err(format!(
            "{}: rebuild required: whether it uses opacity micromaps changed",
            module.name
        ));
    }
    let hash = compile::hash64(bytemuck::cast_slice(&compiled.words));
    if hash == w.hash {
        return Ok(None);
    }
    let (metallib, metallib_fragment, metallib_stages) = match settings.metal {
        Some(metal_options) => {
            let session = global.session(metal_options, &mounts, Target::Metal)?;
            // Beside the build's own MSL and libraries, which the binary embeds.
            let spv = entry.spv.with_extension("reload.spv");
            let (issues, libs) = compile::metal_issues(
                &session,
                &settings,
                &compiled.model,
                &unit,
                &spv,
                &mut Vec::new(),
            )
            .map_err(|e| e.to_string())?;
            if !issues.is_empty() {
                return Err(format!("{}: {}", module.name, issues.join("\n")));
            }
            let renamed = module.entry_points.iter().find(|e| {
                let name = e.name.to_str().unwrap_or("");
                libs.names
                    .get(name)
                    .map_or_default(String::as_str)
                    .as_bytes()
                    != e.metal_name.to_bytes()
            });
            if let Some(e) = renamed {
                return Err(format!(
                    "{}: rebuild required: the Metal function of {:?} changed",
                    module.name, e.name
                ));
            }
            let lib = |path: &Option<PathBuf>| match path {
                Some(p) => fs::read(p)
                    .map(Arc::from)
                    .map_err(|e| format!("{}: {e}", p.display())),
                None => Ok(Arc::from([])),
            };
            (lib(&libs.lib)?, lib(&libs.fragment)?, lib(&libs.stages)?)
        }
        None => (Arc::from([]), Arc::from([]), Arc::from([])),
    };
    w.hash = hash;
    Ok(Some(Reload::Module {
        module,
        spirv: compiled.words.into(),
        metallib,
        metallib_fragment,
        metallib_stages,
        hash,
    }))
}

fn read_manifest(path: &Path) -> Result<Manifest, Error> {
    let bytes = fs::read(path).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })?;
    serde_json::from_slice(&bytes).map_err(|e| Error::Manifest {
        path: path.to_path_buf(),
        message: e.to_string(),
    })
}

/// The manifest entry of `module`: by name, and by hash where a build lists a kernel
/// both as its own and linked.
fn find(manifest: &Manifest, module: &ShaderModule) -> Option<usize> {
    let named: Vec<usize> = (0..manifest.modules.len())
        .filter(|&i| manifest.modules[i].name == module.name)
        .collect();
    match named[..] {
        [i] => Some(i),
        _ => named
            .into_iter()
            .find(|&i| manifest.modules[i].hash == module.hash),
    }
}

fn stamp(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}
