//! Hot reload: compiles watched modules again from source when their inputs change, as a
//! program compiles a module the store lacks, but from the sources as they are now.

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;
use std::{fs, ptr};

use super::code;
use super::compile::Manifest;
use crate::{Code, KernelError, ShaderModule, Variant};

/// Watches the inputs of modules and compiles a module's code of one variant again when one of
/// them changes. Owns no thread: [`scan`] compiles on the calling thread.
///
/// [`scan`]: Self::scan
pub struct Watcher {
    variant: Variant,
    modules: Vec<Watched>,
}

struct Watched {
    module: &'static ShaderModule,
    manifest: Arc<Manifest>,
    /// The module's entry in `manifest.modules`.
    index: usize,
    inputs: Vec<PathBuf>,
    /// The write time of each input when it was last compiled or first watched.
    stamps: Vec<Option<SystemTime>>,
    /// The [`content_id`] of the code the module's pipelines run.
    hash: u64,
}

/// One recompiled module.
pub enum Reload {
    /// New code for `module`, whose entry points and interface are unchanged.
    Module {
        module: &'static ShaderModule,
        code: Arc<Code>,
    },
    /// The module failed to compile, with Slang's file and line, or its entry points or
    /// interface changed, which needs a rebuild. Its pipelines keep the old code.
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
        }
    }

    /// Watches every input of `module` as its build manifest lists them, from its code of the
    /// watcher's variant, which this compiles if no kernel store has it. Idempotent.
    pub fn watch(&mut self, module: &'static ShaderModule) -> Result<(), KernelError> {
        if self.modules.iter().any(|w| ptr::eq(w.module, module)) {
            return Ok(());
        }
        let manifest = code::manifest(module.manifest).map_err(|e| KernelError::Io {
            path: module.manifest.into(),
            message: e.to_string(),
        })?;
        let index = manifest
            .modules
            .iter()
            .position(|m| m.name == module.name && m.key == module.key)
            .ok_or_else(|| KernelError::Compile {
                module: module.name.to_owned(),
                message: format!(
                    "the build manifest {} lists no such module; rebuild",
                    module.manifest
                ),
            })?;
        let hash = content_id(module.code(self.variant)?);
        let inputs = manifest.modules[index].inputs.clone();
        self.modules.push(Watched {
            module,
            stamps: inputs.iter().map(|p| stamp(p)).collect(),
            inputs,
            manifest,
            index,
            hash,
        });
        Ok(())
    }

    /// Blocking. Reads the write time of every watched input, compiles the modules whose
    /// inputs changed and returns one result per module that compiled to new code or was
    /// rejected. Runs as a loading job, never on the render thread.
    pub fn scan(&mut self) -> Vec<Reload> {
        let mut seen: Vec<(PathBuf, Option<SystemTime>)> = Vec::new();
        let mut now = |p: &Path| match seen.iter().find(|(s, _)| s == p) {
            Some((_, t)) => *t,
            None => {
                let t = stamp(p);
                seen.push((p.to_path_buf(), t));
                t
            }
        };
        let mut out = Vec::new();
        for i in 0..self.modules.len() {
            let w = &mut self.modules[i];
            let stamps: Vec<_> = w.inputs.iter().map(|p| now(p)).collect();
            if stamps == w.stamps {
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

    /// Compiles the `i`th module again from source. `None` when the code is what its pipelines
    /// run.
    fn recompile(
        &mut self,
        i: usize,
        now: &mut impl FnMut(&Path) -> Option<SystemTime>,
    ) -> Result<Option<Arc<Code>>, String> {
        let variant = self.variant;
        let w = &mut self.modules[i];
        let manifest = Arc::clone(&w.manifest);
        let entry = &manifest.modules[w.index];
        let code::Fresh {
            mut code,
            inputs,
            model,
            ..
        } = code::compile_code(&manifest, entry, variant)?;
        w.stamps = inputs.iter().map(|p| now(p)).collect();
        w.inputs = inputs;

        let module = w.module;
        let same_entries = model.entries.len() == module.entry_points.len()
            && module.entry_points.iter().all(|e| {
                model.entries.iter().any(|n| {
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
        let hash = content_id(&code);
        if hash == w.hash {
            return Ok(None);
        }
        w.hash = hash;
        code.id = hash;
        Ok(Some(Arc::new(code)))
    }
}

/// A hash of what pipelines run of `code`: its SPIR-V and Metal libraries.
fn content_id(code: &Code) -> u64 {
    let mut id = blake3::Hasher::new();
    for bytes in [
        bytemuck::cast_slice(&code.spirv),
        &*code.metallib,
        &*code.metallib_fragment,
        &*code.metallib_stages,
    ] {
        id.update(&(bytes.len() as u64).to_le_bytes());
        id.update(bytes);
    }
    u64::from_le_bytes(id.finalize().as_bytes()[..8].try_into().expect("8 bytes"))
}

fn stamp(path: &Path) -> Option<SystemTime> {
    fs::metadata(path).and_then(|m| m.modified()).ok()
}
