//! A module's interface and its code: what a build script reads of each kernel, and one variant
//! of its code, which a program compiles on a store miss, `xtask kernels` compiles ahead and
//! hot reload compiles again.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::{env, fs};

use super::compile::{
    LinkFile, Manifest, ManifestModule, Recipe, canonical_lossy, entry_symbol, file_hash,
    interface_hash, module_key, read,
};
use super::link::{self, LinkModule};
use super::lint::{self, Lint};
use super::model::{self, Emitted, Model};
use super::roots::Target;
use super::slang::{GlobalSession, Library, Module, Session};
use super::{Error, metal, metal_pipeline, spirv, toolchain};
use crate::{Code, DebugInfo, KernelError, ShaderModule, Variant};

/// The variant a build script reads interfaces with: every variant has the same interface, and
/// this one links no constant.
pub(super) const INTERFACE: Variant = Variant {
    micromaps: false,
    cooperative_vectors: false,
    asserts: false,
    debug: DebugInfo::Off,
};

/// One kernel file: its source and the link modules composed with it.
pub(super) struct Unit<'a> {
    pub(super) name: &'a str,
    /// The kernel's module name as dependents import it, which names its entry points in the
    /// compiled code.
    pub(super) module: &'a str,
    pub(super) path: &'a Path,
    pub(super) source: &'a str,
    pub(super) links: &'a [LinkModule],
}

impl Unit<'_> {
    fn load(&self, session: &Session, source: &str) -> Result<Module, String> {
        session.load_as(&self.name.replace('/', "."), self.path, self.source, source)
    }
}

/// A session per target of one recipe and variant, which every kernel a thread compiles with
/// them shares: a module that kernels import parses once per thread, not once per kernel.
pub(super) struct Sessions {
    pub(super) spirv: Session,
    pub(super) metal: Option<Session>,
}

impl Sessions {
    pub(super) fn new(
        global: &GlobalSession,
        recipe: &Recipe,
        variant: Variant,
    ) -> Result<Self, String> {
        Ok(Self {
            spirv: global.session(&recipe.options(variant), &recipe.mounts, Target::Spirv)?,
            metal: recipe
                .metal
                .as_ref()
                .map(|o| global.session(o, &recipe.mounts, Target::Metal))
                .transpose()?,
        })
    }

    pub(super) fn all(&self) -> impl Iterator<Item = &Session> {
        std::iter::once(&self.spirv).chain(&self.metal)
    }

    /// Whether the modules the sessions hold are what parsing the sources now would give.
    fn current(&self) -> bool {
        self.all().all(Session::current)
    }

    /// The hash of what the sessions were given as the file at `path`.
    pub(super) fn served(&self, path: &Path) -> Option<blake3::Hash> {
        self.all().find_map(|s| s.reads().served(path))
    }
}

/// The interface of `unit` read from reflection, with no code generated; every file compiling
/// its code reads; and what the MSL check finds without code.
pub(super) fn interface(
    sessions: &Sessions,
    unit: &Unit<'_>,
) -> Result<(Model, Vec<PathBuf>, Vec<String>), Error> {
    let session = &sessions.spirv;
    let compile_err = |diagnostics: String| Error::Compile {
        module: unit.name.to_owned(),
        diagnostics,
    };
    let module = unit.load(session, unit.source).map_err(compile_err)?;
    let extra = link_modules(session, INTERFACE, true, unit.links).map_err(compile_err)?;
    for l in unit.links {
        link::check_overrides(session, l).map_err(|message| Error::Link { message })?;
    }
    let program = session
        .link(&module, &extra, |e| Some(entry_symbol(unit.module, e)))
        .map_err(compile_err)?;
    let layout = program.layout().map_err(compile_err)?;
    let model = model::interface(session, layout).map_err(|message| Error::Reflection {
        module: unit.name.to_owned(),
        message,
    })?;
    let mut inputs = dependencies(&module, &extra, unit);
    let mut issues = Vec::new();
    if let Some(metal) = &sessions.metal {
        // The Metal session reads Metal forms the kernel's own compile never reads. A plan or
        // load that fails fails alike in every compile, which then makes no Metal code.
        match MetalPlan::new(&model) {
            Ok(Some(plan)) => {
                let text = plan.text(unit.source);
                let loaded = unit.load(metal, &text).and_then(|module| {
                    let extra = link_modules(metal, INTERFACE, false, unit.links)?;
                    Ok(dependencies(&module, &extra, unit))
                });
                match loaded {
                    Ok(deps) => {
                        inputs.extend(deps);
                        inputs.sort();
                        inputs.dedup();
                    }
                    Err(diagnostics) => {
                        issues.push(format!("Metal emission failed:\n{diagnostics}"));
                    }
                }
            }
            Ok(None) => {}
            Err(e) => issues.push(e),
        }
    }
    Ok((model, inputs, issues))
}

/// Every file `module` and the job's link modules among `extra` read, sorted.
fn dependencies(module: &Module, extra: &[Module], unit: &Unit<'_>) -> Vec<PathBuf> {
    let mut inputs: Vec<PathBuf> = module
        .dependencies()
        .into_iter()
        .chain(
            extra[extra.len() - unit.links.len()..]
                .iter()
                .flat_map(Module::dependencies),
        )
        .map(|p| canonical_lossy(&p))
        .collect();
    inputs.sort();
    inputs.dedup();
    inputs
}

/// A compiled kernel.
pub(super) struct Compiled {
    /// With separated debug info: stripped, its strings restored.
    pub(super) words: Vec<u32>,
    /// The separated debug info, with [`DebugInfo::Separate`].
    debug: Option<Vec<u32>>,
    /// The interface, which the SPIR-V agrees with.
    pub(super) model: Model,
    pub(super) emitted: Emitted,
    /// Every file the kernel and its link modules read.
    pub(super) inputs: Vec<PathBuf>,
}

/// Compiles `variant` of `unit` in `session`, which holds the recipe's options for it, and
/// checks the code against the interface.
pub(super) fn compile_kernel(
    session: &Session,
    variant: Variant,
    unit: &Unit<'_>,
) -> Result<Compiled, Error> {
    let compile_err = |diagnostics: String| Error::Compile {
        module: unit.name.to_owned(),
        diagnostics,
    };
    let module = unit.load(session, unit.source).map_err(compile_err)?;
    let extra = link_modules(session, variant, true, unit.links).map_err(compile_err)?;
    let program = session
        .link(&module, &extra, |e| Some(entry_symbol(unit.module, e)))
        .map_err(compile_err)?;
    // A stripped module has no names, which the model reads; the sidecar is the whole
    // module.
    let (words, mut debug) = if variant.debug == DebugInfo::Separate {
        let (stripped, debug) = program.spirv_separated().map_err(compile_err)?;
        (spirv::restore_strings(stripped, &debug), Some(debug))
    } else {
        (program.spirv().map_err(compile_err)?, None)
    };
    let mut words =
        spirv::drop_opaque_undefs(spirv::mark_hit_object_records(words, debug.as_deref()));
    if variant.micromaps {
        words = spirv::add_omm_mode(words);
        debug = debug.map(spirv::add_omm_mode);
    }
    session.lib.validate_spirv(&words).map_err(compile_err)?;
    let layout = program.layout().map_err(compile_err)?;
    let reflection = |message| Error::Reflection {
        module: unit.name.to_owned(),
        message,
    };
    let model = model::interface(session, layout).map_err(reflection)?;
    let named = debug.as_deref().unwrap_or(&words);
    let emitted = model::check(session, layout, named, &model).map_err(reflection)?;
    let inputs = dependencies(&module, &extra, unit);
    Ok(Compiled {
        words,
        debug,
        model,
        emitted,
        inputs,
    })
}

/// The modules composed with a kernel besides its own: `ASSERTS = true` with asserts; for
/// `spirv`, `MICROMAPS = true` and `COOPERATIVE_VECTORS = true` with micromaps and cooperative
/// vectors, which Metal never has; and the job's link modules.
fn link_modules(
    session: &Session,
    variant: Variant,
    spirv: bool,
    links: &[LinkModule],
) -> Result<Vec<Module>, String> {
    let exports = [
        ("orr_asserts", "ASSERTS", variant.asserts),
        ("orr_micromaps", "MICROMAPS", spirv && variant.micromaps),
        (
            "orr_cooperative_vectors",
            "COOPERATIVE_VECTORS",
            spirv && variant.cooperative_vectors,
        ),
    ];
    let mut out = Vec::new();
    for (name, constant, on) in exports {
        if on {
            out.push(session.load_at(
                name,
                &format!("/@orr_shaders/{name}.slang"),
                &format!("export static const bool {constant} = true;\n"),
            )?);
        }
    }
    for l in links {
        out.push(session.load(&l.module, &l.path, &l.source)?);
    }
    Ok(out)
}

/// The Metal programs of a module: the compute form of its ray tracing entries
/// (`metal_pipeline`) and the groups of entries each program holds.
struct MetalPlan {
    generated: Option<metal_pipeline::Generated>,
    /// The extension of each program's MSL and its entries.
    groups: Vec<(&'static str, BTreeSet<String>)>,
}

impl MetalPlan {
    /// `None` for a module with no entry Metal runs; an error is an MSL check failure.
    fn new(model: &Model) -> Result<Option<Self>, String> {
        let generated = metal_pipeline::generate(model)?;
        let entries = |pixel: bool| -> BTreeSet<String> {
            let mut out: BTreeSet<String> = model
                .entries
                .iter()
                .filter(|e| !e.stage.ray_tracing() && (e.stage == crate::Stage::Pixel) == pixel)
                .map(|e| e.name.clone())
                .collect();
            if !pixel {
                out.extend(
                    model
                        .entries
                        .iter()
                        .filter(|e| e.stage == crate::Stage::RayGen)
                        .map(|e| metal_pipeline::launch_kernel(&e.name)),
                );
            }
            out
        };
        let stages = generated.as_ref().is_some_and(|g| g.stages);
        let groups: Vec<(&'static str, BTreeSet<String>)> = [
            ("metal", entries(false)),
            ("fragment.metal", entries(true)),
            (
                "stages.metal",
                if stages {
                    BTreeSet::from([metal_pipeline::KEEP_KERNEL.to_owned()])
                } else {
                    BTreeSet::new()
                },
            ),
        ]
        .into_iter()
        .filter(|(_, e)| !e.is_empty())
        .collect();
        Ok((!groups.is_empty()).then_some(Self { generated, groups }))
    }

    /// The kernel source the Metal session loads.
    fn text(&self, source: &str) -> String {
        let mut text = metal::without_ray_tracing(source);
        if let Some(g) = &self.generated {
            text.push_str(&g.slang);
        }
        text
    }
}

/// A module's Metal libraries and its entries' Metal function names.
#[derive(Default)]
pub(super) struct MetalLibs {
    /// The compute, task and mesh entries'.
    pub(super) lib: Vec<u8>,
    /// The pixel entries'.
    pub(super) fragment: Vec<u8>,
    /// The ray tracing stages' but the raygens', whose launch kernels are in `lib`.
    pub(super) stages: Vec<u8>,
    /// Entry name to Metal function name: a raygen's launch kernel, and the function of any
    /// other ray tracing stage (`metal_pipeline::wrap`).
    pub(super) names: BTreeMap<String, String>,
}

/// Loads `unit` once more into the Metal `session`, with the compute form of its ray tracing
/// entries, compiles it to MSL and returns what the MSL check finds, with the Metal libraries
/// when the recipe makes them and nothing was found. Writes the MSL into `scratch`: `.metal` for
/// the compute, mesh and launch kernels, `.fragment.metal` for the pixel entries and
/// `.stages.metal` for the other ray tracing stages, each defining `ORR_INTERSECTION_TAGS`
/// (`abi::METAL_INTERSECTION_TAGS`) and `ORR_HIT_PREFIX` (`abi::METAL_HIT_PREFIX`) first. A
/// fragment function that reads a global gets every global of its program, `groupshared` ones
/// too, which Metal rejects there; and the stages, which Metal runs as functions without
/// threadgroup memory, are kept apart from the launch kernels, whose reorders use it. `inputs`
/// gets the files the Metal session reads, which can be Metal forms the kernel's own compile
/// never reads.
pub(super) fn metal_issues(
    session: &Session,
    recipe: &Recipe,
    variant: Variant,
    model: &Model,
    unit: &Unit<'_>,
    scratch: &Path,
    inputs: &mut Vec<PathBuf>,
) -> Result<(Vec<String>, MetalLibs), Error> {
    let plan = match MetalPlan::new(model) {
        Ok(Some(plan)) => plan,
        Ok(None) => return Ok((Vec::new(), MetalLibs::default())),
        Err(e) => return Ok((vec![e], MetalLibs::default())),
    };
    let text = plan.text(unit.source);
    let compiled = (|| {
        let module = unit.load(session, &text)?;
        let extra = link_modules(session, variant, false, unit.links)?;
        inputs.extend(dependencies(&module, &extra, unit));
        plan.groups
            .iter()
            .map(|(extension, entries)| {
                let program = session.link(&module, &extra, |e| {
                    entries
                        .contains(e)
                        .then(|| metal::symbol(&entry_symbol(unit.module, e)))
                })?;
                Ok::<_, String>((*extension, program.text()?, program))
            })
            .collect::<Result<Vec<_>, String>>()
    })();
    let programs = match compiled {
        Ok(r) => r,
        Err(diagnostics) => {
            let issue = format!("Metal emission failed:\n{diagnostics}");
            return Ok((vec![issue], MetalLibs::default()));
        }
    };
    let mut issues = Vec::new();
    let mut declared = Vec::new();
    let mut libs = MetalLibs::default();
    let mut precise = metal::PreciseBlocks::new();
    // `#line` directives name virtual paths; the kernel's text is the one the session loaded.
    let mounts = &recipe.mounts;
    let mut in_memory = |path: &str| {
        let real = mounts.real_path(path, Target::Metal)?;
        if real == unit.path {
            return Some(text.clone());
        }
        session.reads().text(&real)
    };
    let msl_path = |extension: &str| scratch.join(format!("kernel.{extension}"));
    for (extension, msl, _) in &programs {
        let msl = match metal::multi_level(msl).and_then(|msl| {
            metal::precise_scopes(&msl, !recipe.fp_precise, &mut precise, &mut in_memory)
        }) {
            Ok(msl) => metal::primitive_culled(&msl),
            Err(e) => {
                issues.push(format!("{} ({extension}): {e}", unit.name));
                continue;
            }
        };
        let msl = if *extension == "stages.metal" {
            let symbol = |e: &str| metal::symbol(&entry_symbol(unit.module, e));
            match metal_pipeline::wrap(&msl, model, symbol) {
                Ok((msl, names)) => {
                    libs.names.extend(names);
                    msl
                }
                Err(e) => {
                    issues.push(format!("{}: {e}", unit.name));
                    continue;
                }
            }
        } else {
            msl
        };
        let msl = format!("{}{msl}", crate::abi::metal_defines());
        super::compile::write(&msl_path(extension), msl.as_bytes())?;
        issues.extend(metal::msl_issues(&msl));
        declared.extend(metal::entry_names(&msl));
    }
    // The root and its pointees are the same in every program.
    match programs[0].2.layout() {
        Ok(layout) => issues.extend(metal::layout_issues(&session.lib.api, layout, model)),
        Err(diagnostics) => issues.push(format!("no Metal layout: {diagnostics}")),
    }
    for e in &model.entries {
        if e.stage.ray_tracing() && e.stage != crate::Stage::RayGen {
            if !libs.names.contains_key(&e.name) && issues.is_empty() {
                issues.push(format!("entry {} has no function in the MSL", e.name));
            }
            continue;
        }
        let kernel = if e.stage == crate::Stage::RayGen {
            metal_pipeline::launch_kernel(&e.name)
        } else {
            e.name.clone()
        };
        match metal::metal_name(
            &metal::symbol(&entry_symbol(unit.module, &kernel)),
            &declared,
        ) {
            Some(name) => {
                libs.names.insert(e.name.clone(), name.to_owned());
            }
            None => issues.push(format!("entry {} has no function in the MSL", e.name)),
        }
    }
    if !issues.is_empty() {
        return Ok((issues, MetalLibs::default()));
    }
    let Some(sdk) = &recipe.metal_sdk else {
        return Ok((issues, libs));
    };
    for (extension, _, _) in &programs {
        let msl = msl_path(extension);
        let lib = msl.with_extension("metallib");
        let built = metal::compile_library(&msl, &lib, &sdk.name, variant.debug != DebugInfo::Off)
            .and_then(|()| fs::read(&lib).map_err(|e| format!("{}: {e}", lib.display())));
        match built {
            Ok(bytes) if *extension == "metal" => libs.lib = bytes,
            Ok(bytes) if *extension == "stages.metal" => libs.stages = bytes,
            Ok(bytes) => libs.fragment = bytes,
            Err(e) => issues.push(e),
        }
    }
    if !issues.is_empty() {
        return Ok((issues, MetalLibs::default()));
    }
    Ok((issues, libs))
}

/// A global session over a Slang library and the sessions of the recipe and variant the thread
/// compiled with last. Sessions hold the global session's objects, so they go first.
pub(super) struct Compiler {
    sessions: Option<(([u8; 32], Variant), Sessions)>,
    global: GlobalSession,
}

/// A module's code compiled from its sources.
pub(super) struct Fresh {
    pub(super) code: Code,
    /// Every file compiling it read.
    #[cfg_attr(
        not(feature = "hot-reload"),
        expect(dead_code, reason = "hot reload reads it")
    )]
    pub(super) inputs: Vec<PathBuf>,
    #[cfg_attr(
        not(feature = "hot-reload"),
        expect(dead_code, reason = "hot reload reads it")
    )]
    pub(super) model: Model,
    /// The module key of what it compiled: the files as the sessions read them.
    pub(super) key: String,
}

impl Compiler {
    pub(super) fn new(lib: Arc<Library>) -> Result<Self, String> {
        Ok(Self {
            sessions: None,
            global: GlobalSession::new(lib)?,
        })
    }

    /// Compiles `variant` of `entry` with `recipe`, in the thread's sessions while they hold
    /// what parsing the sources now would give.
    fn compile(
        &mut self,
        recipe: &Recipe,
        entry: &ManifestModule,
        variant: Variant,
    ) -> Result<Fresh, String> {
        let json = serde_json::to_vec(recipe).map_err(|e| e.to_string())?;
        let id = (*blake3::hash(&json).as_bytes(), variant);
        loop {
            if self
                .sessions
                .as_ref()
                .is_none_or(|(i, s)| *i != id || !s.current())
            {
                self.sessions = None;
                self.sessions = Some((id, Sessions::new(&self.global, recipe, variant)?));
            }
            let (_, sessions) = self.sessions.as_ref().expect("set above");
            let compiled = compile_in(sessions, recipe, entry, variant);
            // A failed compile can leave a module half loaded. A file that changed while the
            // sessions read it leaves them with modules of both texts, which no key names.
            let mixed = sessions.all().any(|s| s.reads().mixed());
            if compiled.is_err() || mixed {
                self.sessions = None;
            }
            if !mixed {
                return compiled;
            }
        }
    }
}

/// `variant` of `manifest`'s module `entry`, compiled from its sources as they are now on the
/// thread's compiler. Fails on any lint of the code the recipe does not allow, and when the
/// interface differs from the build's.
pub(super) fn compile_code(
    manifest: &Manifest,
    entry: &ManifestModule,
    variant: Variant,
) -> Result<Fresh, String> {
    COMPILER.with_borrow_mut(|slot| {
        if slot
            .as_ref()
            .is_none_or(|(path, _)| *path != manifest.library)
        {
            let lib = toolchain::load_library(&manifest.library).map_err(|e| e.to_string())?;
            *slot = Some((manifest.library.clone(), Compiler::new(lib)?));
        }
        let (_, compiler) = slot.as_mut().expect("set above");
        compiler.compile(manifest.recipe(entry), entry, variant)
    })
}

/// [`compile_code`] in `sessions`.
fn compile_in(
    sessions: &Sessions,
    recipe: &Recipe,
    entry: &ManifestModule,
    variant: Variant,
) -> Result<Fresh, String> {
    let source = read(&entry.kernel).map_err(|e| e.to_string())?;
    let links = entry
        .links
        .iter()
        .map(|l: &LinkFile| {
            Ok(LinkModule {
                module: l.module.clone(),
                path: l.path.clone(),
                source: read(&l.path).map_err(|e| e.to_string())?,
                point: l.point,
                types: l.types.clone(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let unit = Unit {
        name: &entry.name,
        module: &entry.module,
        path: &entry.kernel,
        source: &source,
        links: &links,
    };
    let compiled = compile_kernel(&sessions.spirv, variant, &unit).map_err(|e| e.to_string())?;
    if interface_hash(&compiled.model) != entry.interface {
        return Err(format!(
            "its interface with {variant} differs from the build's; rebuild"
        ));
    }
    let mut inputs = compiled.inputs;
    let mut lints = lint::emitted_lints(&entry.name, &compiled.emitted);
    let mut libs = MetalLibs::default();
    if let Some(metal) = &sessions.metal {
        let scratch = scratch_dir().map_err(|e| e.to_string())?;
        let checked = metal_issues(
            metal,
            recipe,
            variant,
            &compiled.model,
            &unit,
            &scratch,
            &mut inputs,
        );
        // The MSL and libraries are read; a failed removal leaves files in the temp directory.
        let _ = fs::remove_dir_all(&scratch);
        let (issues, metal_libs) = checked.map_err(|e| e.to_string())?;
        lints.extend(issues.into_iter().map(|message| lint::LintError {
            lint: Lint::Metal,
            module: entry.name.clone(),
            message,
        }));
        libs = metal_libs;
    }
    lints.retain(|l| !recipe.allowed.contains(&l.lint));
    if !lints.is_empty() {
        return Err(Error::Lints(lints).to_string());
    }
    inputs.sort();
    inputs.dedup();
    let key = module_key(recipe, entry, &inputs, |p| sessions.served(p))
        .ok_or("an input is under no mount, or the sessions never read it")?;
    let code = Code {
        spirv: compiled.words.into(),
        debug: compiled.debug.unwrap_or_default().into(),
        metallib: libs.lib.into(),
        metallib_fragment: libs.fragment.into(),
        metallib_stages: libs.stages.into(),
        metal_names: libs.names.into_iter().collect(),
        omm: compiled.emitted.omm,
        id: 0,
    };
    Ok(Fresh {
        code,
        inputs,
        model: compiled.model,
        key,
    })
}

/// A new directory for one compile's MSL and Metal libraries.
fn scratch_dir() -> std::io::Result<PathBuf> {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    let dir = env::temp_dir().join(format!(
        "orr-kernel-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Every manifest this process read, by path.
static MANIFESTS: Mutex<Option<HashMap<String, Arc<Manifest>>>> = Mutex::new(None);

thread_local! {
    /// The thread's compiler, by the path of the Slang library its manifests name.
    static COMPILER: RefCell<Option<(PathBuf, Compiler)>> = const { RefCell::new(None) };
}

/// The manifest at `path`, read once.
pub(super) fn manifest(path: &str) -> Result<Arc<Manifest>, Error> {
    let mut manifests = MANIFESTS.lock().expect("manifests");
    let manifests = manifests.get_or_insert_default();
    if let Some(m) = manifests.get(path) {
        return Ok(Arc::clone(m));
    }
    let m = Arc::new(Manifest::read(Path::new(path))?);
    manifests.insert(path.to_owned(), Arc::clone(&m));
    Ok(m)
}

/// `variant` of `module`, which the kernel store in `dir` lacks from the build's sources,
/// compiled into it. A program moved from where it was built has no manifest, and compiles
/// nothing.
pub(crate) fn compile_variant(
    dir: &Path,
    module: &'static ShaderModule,
    variant: Variant,
) -> Result<Code, KernelError> {
    let manifest = manifest(module.manifest).map_err(|e| match e {
        Error::Io { source, .. } if source.kind() == std::io::ErrorKind::NotFound => {
            KernelError::Missing {
                module: module.name.to_owned(),
                variant,
            }
        }
        e => KernelError::Io {
            path: module.manifest.into(),
            message: e.to_string(),
        },
    })?;
    let entry = manifest
        .module(module)
        .ok_or_else(|| KernelError::Compile {
            module: module.name.to_owned(),
            message: format!(
                "the build manifest {} lists no such module; rebuild",
                module.manifest
            ),
        })?;
    stored_code(dir, &manifest, entry, variant)
}

/// `variant` of `entry`, a module of `manifest`, from the kernel store in `dir`, else compiled
/// into it. Found by the module's key while its sources are the build's, else by the key of the
/// sources as they are now; stored by the key of the sources the compile read.
pub(super) fn stored_code(
    dir: &Path,
    manifest: &Manifest,
    entry: &ManifestModule,
    variant: Variant,
) -> Result<Code, KernelError> {
    // With an input gone there is no key of the sources now, and the build's names the lock.
    let key = module_key(manifest.recipe(entry), entry, &entry.inputs, file_hash)
        .unwrap_or_else(|| entry.key.clone());
    crate::kernel::stored(dir, &variant.key(&key), || {
        let fresh =
            compile_code(manifest, entry, variant).map_err(|message| KernelError::Compile {
                module: entry.name.clone(),
                message,
            })?;
        Ok((fresh.code, variant.key(&fresh.key)))
    })
}
