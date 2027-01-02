//! A module's interface and its code: what a build script reads of each kernel, and one variant
//! of its code, which a program compiles on a store miss, `xtask kernels` compiles ahead and
//! hot reload compiles again.

use std::cell::Cell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};
use std::{env, fs, iter};

use super::compile::{
    LinkFile, Manifest, ManifestModule, Recipe, entry_symbol, module_key, rust_hash,
};
use super::interfaces::{Closures, Interfaces, Kept, Sources};
use super::link::{self, LinkModule};
use super::lint::{self, Lint};
use super::model::{self, Emitted, Model};
use super::roots::{Source, Target};
use super::slang::{GlobalSession, Module, Program, Session};
use super::vfs::Reads;
use super::{Error, metal, metal_pipeline, portable, spirv, toolchain};
use crate::store::Key;
use crate::{Code, DebugInfo, KernelError, ShaderModule, StageCalls, Variant};

/// One kernel file: its source and the link modules composed with it.
pub(super) struct Unit<'a> {
    pub(super) name: &'a str,
    /// The kernel's module name as dependents import it, which names its entry points in the
    /// compiled code.
    pub(super) module: &'a str,
    pub(super) path: &'a Source,
    pub(super) source: &'a str,
    pub(super) links: &'a [LinkModule],
}

impl Unit<'_> {
    fn load(&self, session: &Session, source: &str) -> Result<Module, String> {
        session.load(self.module, &session.path(self.path), source)
    }
}

/// A session per target of one recipe and what [`parsed_for`] keeps of a variant, which every kernel
/// a thread compiles with them shares: a module that kernels import parses once per thread, not
/// once per kernel.
pub(super) struct Sessions {
    pub(super) spirv: Session,
    /// For the portable form of modules with ray tracing entries; none with
    /// [`Variant::cluster_structures`].
    portable: Option<Session>,
    pub(super) metal: Option<Session>,
}

impl Sessions {
    pub(super) fn new(
        global: &GlobalSession,
        recipe: &Recipe,
        variant: Variant,
        reads: &Arc<Mutex<Reads>>,
    ) -> Result<Self, String> {
        Ok(Self {
            spirv: global.session(&recipe.options(variant), Target::Spirv, reads)?,
            portable: (!variant.cluster_structures)
                .then(|| {
                    let options = recipe.options(variant);
                    global.session(&options, Target::Portable, reads)
                })
                .transpose()?,
            metal: recipe
                .metal
                .as_ref()
                .map(|o| global.session(o, Target::Metal, reads))
                .transpose()?,
        })
    }

    pub(super) fn reads(&self) -> std::sync::MutexGuard<'_, Reads> {
        self.spirv.reads()
    }

    /// Each target's.
    pub(super) fn all(&self) -> Vec<&Session> {
        iter::once(&self.spirv)
            .chain(&self.portable)
            .chain(&self.metal)
            .collect()
    }

    /// The global session they were made from.
    pub(super) fn global(&self) -> &GlobalSession {
        self.spirv.global()
    }

    /// Whether a module came serialized, not from its source.
    pub(super) fn serialized(&self) -> bool {
        self.all().into_iter().any(Session::serialized)
    }
}

/// The interface of `unit` read from reflection, with no code generated; every file compiling
/// its code reads; and what the MSL check finds without code. The sessions load the modules that
/// `kept` has of those in `reads`, and leave the others there.
pub(super) fn interface(
    sessions: &Sessions,
    unit: &Unit<'_>,
    kept: &Kept<'_>,
    reads: &Closures,
) -> Result<(Model, Vec<Source>, Vec<String>), Error> {
    let session = &sessions.spirv;
    let compile_err = |diagnostics: String| Error::Compile {
        module: unit.name.to_owned(),
        diagnostics,
    };
    kept.load(session, reads);
    let module = unit.load(session, unit.source).map_err(compile_err)?;
    let extra = link_modules(session, Variant::PLAIN, true, unit.links).map_err(compile_err)?;
    kept.keep(session, reads);
    for l in unit.links {
        link::check_overrides(session, l).map_err(|message| Error::Link { message })?;
    }
    let program = session
        .link(&module, &extra, |e| Some(entry_symbol(unit.module, e)))
        .map_err(compile_err)?;
    let layout = program.layout().map_err(compile_err)?;
    let mut inputs = dependencies(&module, &extra, unit);
    let decls = model::declarations(session, &module, &extra, &inputs);
    let model = model::interface(session, layout, &decls).map_err(|message| Error::Reflection {
        module: unit.name.to_owned(),
        message,
    })?;
    if let Some(session) = &sessions.portable {
        kept.load(session, reads);
        if let Some(loaded) = Portable::load(session, Variant::PLAIN, unit, &model)? {
            kept.keep(session, reads);
            inputs.extend(loaded.inputs);
            inputs.sort();
            inputs.dedup();
        }
    }
    let mut issues = Vec::new();
    if let Some(metal) = &sessions.metal {
        // The Metal session reads Metal forms the kernel's own compile never reads. A plan or
        // load that fails fails alike in every compile, which then makes no Metal code.
        match MetalPlan::new(&model) {
            Ok(Some(plan)) => {
                kept.load(metal, reads);
                match MetalUnit::load(metal, &plan, Variant::PLAIN, unit) {
                    Ok(loaded) => {
                        kept.keep(metal, reads);
                        inputs.extend(loaded.inputs);
                        inputs.sort();
                        inputs.dedup();
                    }
                    Err(issue) => issues.push(issue),
                }
            }
            Ok(None) => {}
            Err(e) => issues.push(e),
        }
    }
    Ok((model, inputs, issues))
}

/// Every file `module` and the job's link modules among `extra` read, sorted.
fn dependencies(module: &Module, extra: &[Module], unit: &Unit<'_>) -> Vec<Source> {
    let mut inputs: Vec<Source> = module
        .dependencies()
        .into_iter()
        .chain(
            extra[extra.len() - unit.links.len()..]
                .iter()
                .flat_map(Module::dependencies),
        )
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
    pub(super) inputs: Vec<Source>,
}

/// A module with ray tracing entries in its portable form ([`portable`]), loaded and linked.
struct Portable<'a> {
    session: &'a Session,
    program: Program,
    module: Module,
    extra: Vec<Module>,
    /// Every file it reads.
    inputs: Vec<Source>,
}

impl<'a> Portable<'a> {
    /// `None` for a module that has no portable form. `model` is the module's interface.
    fn load(
        session: &'a Session,
        variant: Variant,
        unit: &Unit<'_>,
        model: &Model,
    ) -> Result<Option<Self>, Error> {
        let compile_err = |diagnostics: String| Error::Compile {
            module: unit.name.to_owned(),
            diagnostics: format!("in its form for devices without hit objects:\n{diagnostics}"),
        };
        let Some(text) = portable::text(unit.source, model).map_err(compile_err)? else {
            return Ok(None);
        };
        let module = unit.load(session, &text).map_err(compile_err)?;
        let extra = link_modules(session, variant, true, unit.links).map_err(compile_err)?;
        let program = session
            .link(&module, &extra, |e| {
                Some(portable::spirv_name(e, |e| entry_symbol(unit.module, e)))
            })
            .map_err(compile_err)?;
        Ok(Some(Self {
            session,
            program,
            inputs: dependencies(&module, &extra, unit),
            module,
            extra,
        }))
    }
}

/// Compiles `variant` of `unit` in `sessions`, which hold the recipe's options for it, and
/// checks the code against the interface. The sessions load the modules that `kept` has and leave
/// the others there.
pub(super) fn compile_kernel(
    sessions: &Sessions,
    variant: Variant,
    unit: &Unit<'_>,
    kept: Option<(&Kept<'_>, &Closures)>,
) -> Result<Compiled, Error> {
    let compile_err = |diagnostics: String| Error::Compile {
        module: unit.name.to_owned(),
        diagnostics,
    };
    let reflection = |message| Error::Reflection {
        module: unit.name.to_owned(),
        message,
    };
    let interface = |session, program: &Program, module, extra: &[Module], inputs: &[Source]| {
        let layout = program.layout().map_err(compile_err)?;
        let decls = model::declarations(session, module, extra, inputs);
        let model = model::interface(session, layout, &decls).map_err(reflection)?;
        Ok::<_, Error>((layout, decls, model))
    };
    let load_kept = |session| {
        if let Some((kept, reads)) = kept {
            kept.load(session, reads);
        }
    };
    let keep = |session| {
        if let Some((kept, reads)) = kept {
            kept.keep(session, reads);
        }
    };
    let session = &sessions.spirv;
    load_kept(session);
    let module = unit.load(session, unit.source).map_err(compile_err)?;
    let extra = link_modules(session, variant, true, unit.links).map_err(compile_err)?;
    keep(session);
    let program = session
        .link(&module, &extra, |e| Some(entry_symbol(unit.module, e)))
        .map_err(compile_err)?;
    let mut inputs = dependencies(&module, &extra, unit);
    let (layout, decls, model) = interface(session, &program, &module, &extra, &inputs)?;
    let portable = match &sessions.portable {
        Some(session) => {
            load_kept(session);
            let loaded = Portable::load(session, variant, unit, &model)?;
            if loaded.is_some() {
                keep(session);
            }
            loaded
        }
        None => None,
    };
    let program = portable.as_ref().map_or(&program, |p| &p.program);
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
    let named = debug.as_deref().unwrap_or(&words);
    let emitted = match portable {
        None => model::check(session, layout, named, &model, &decls),
        // Its entries are wrappers, whose interface is their own.
        Some(p) => {
            let (layout, decls, own) =
                interface(p.session, &p.program, &p.module, &p.extra, &p.inputs)?;
            let emitted = model::check(p.session, layout, named, &own, &decls);
            inputs.extend(p.inputs);
            inputs.sort();
            inputs.dedup();
            emitted
        }
    }
    .map_err(reflection)?;
    Ok(Compiled {
        words,
        debug,
        model,
        emitted,
        inputs,
    })
}

/// The modules composed with a kernel besides its own: `ASSERTS = true` with asserts; for
/// `spirv`, `MICROMAPS = true`, `COOPERATIVE_VECTORS = true`, `COOPERATIVE_VECTOR_TRAINING = true`,
/// `CLUSTER_STRUCTURES = true` and `FLOAT_ATOMIC_ADD = true` with the features of those names, which Metal code never reads; and
/// the job's link modules.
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
        (
            "orr_cooperative_vector_training",
            "COOPERATIVE_VECTOR_TRAINING",
            spirv && variant.cooperative_vector_training,
        ),
        (
            "orr_cluster_structures",
            "CLUSTER_STRUCTURES",
            spirv && variant.cluster_structures,
        ),
        (
            "orr_float_atomic_add",
            "FLOAT_ATOMIC_ADD",
            spirv && variant.float_atomic_add,
        ),
    ];
    let mut out = Vec::new();
    for (name, constant, on) in exports {
        if on {
            out.push(session.load(
                name,
                &format!("/@orr_shaders/{name}.slang"),
                &format!("export static const bool {constant} = true;\n"),
            )?);
        }
    }
    for l in links {
        let source = session.reads().text(&l.path)?;
        out.push(session.load(&l.module, &session.path(&l.path), &source)?);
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

/// A kernel loaded into a Metal session in the form a [`MetalPlan`] gives it.
struct MetalUnit {
    /// The source the session loaded.
    text: String,
    module: Module,
    /// The modules linked with it ([`link_modules`]).
    extra: Vec<Module>,
    /// Every file they read.
    inputs: Vec<Source>,
}

impl MetalUnit {
    /// Fails with the issue a failed load is.
    fn load(
        session: &Session,
        plan: &MetalPlan,
        variant: Variant,
        unit: &Unit<'_>,
    ) -> Result<Self, String> {
        let text = plan.text(unit.source);
        let loaded = unit.load(session, &text).and_then(|module| {
            let extra = link_modules(session, variant, false, unit.links)?;
            Ok((module, extra))
        });
        let (module, extra) =
            loaded.map_err(|diagnostics| format!("Metal emission failed:\n{diagnostics}"))?;
        Ok(Self {
            inputs: dependencies(&module, &extra, unit),
            text,
            module,
            extra,
        })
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
    /// Entry name to what the function of a ray tracing entry runs.
    pub(super) calls: BTreeMap<String, StageCalls>,
}

/// The Metal libraries of `unit` when the recipe makes them, else none, or the issues the MSL
/// check finds. Loads `unit` once more into the Metal `session`, with the compute form of its ray
/// tracing entries, and compiles it to MSL in `scratch`: `.metal` for the compute, mesh and
/// launch kernels, `.fragment.metal` for the pixel entries and `.stages.metal` for the other ray
/// tracing stages, each defining `ORR_INTERSECTION_TAGS` (`abi::METAL_INTERSECTION_TAGS`) first. A fragment function that reads a global
/// gets every global of its program, `groupshared` ones too, which Metal rejects there; and the
/// stages, which Metal runs as functions without threadgroup memory, are kept apart from the
/// launch kernels, whose reorders use it. `inputs` gets the files the Metal session reads, which
/// can be Metal forms the kernel's own compile never reads.
fn metal_code(
    session: &Session,
    recipe: &Recipe,
    variant: Variant,
    model: &Model,
    unit: &Unit<'_>,
    scratch: &Path,
    inputs: &mut Vec<Source>,
) -> Result<Result<MetalLibs, Vec<String>>, Error> {
    let plan = match MetalPlan::new(model) {
        Ok(Some(plan)) => plan,
        Ok(None) => return Ok(Ok(MetalLibs::default())),
        Err(e) => return Ok(Err(vec![e])),
    };
    let loaded = MetalUnit::load(session, &plan, variant, unit).and_then(|loaded| {
        let programs = plan
            .groups
            .iter()
            .map(|(extension, entries)| {
                let program = session.link(&loaded.module, &loaded.extra, |e| {
                    entries
                        .contains(e)
                        .then(|| metal::symbol(&entry_symbol(unit.module, e)))
                })?;
                Ok((*extension, program.text()?, program))
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(|diagnostics| format!("Metal emission failed:\n{diagnostics}"))?;
        Ok((loaded, programs))
    });
    let (
        MetalUnit {
            text, inputs: read, ..
        },
        programs,
    ) = match loaded {
        Ok(r) => r,
        Err(issue) => return Ok(Err(vec![issue])),
    };
    inputs.extend(read);
    let mut issues = Vec::new();
    let mut declared = Vec::new();
    let mut libs = MetalLibs::default();
    let mut precise = metal::PreciseBlocks::new();
    // `#line` directives name virtual paths; the kernel's text is the one the session loaded.
    let mounts = &recipe.mounts;
    let mut in_memory = |path: &str| {
        let source = mounts.find(path, Target::Metal)?;
        if source == *unit.path {
            return Some(text.clone());
        }
        session.reads().text(&source).ok()
    };
    let msl_path = |extension: &str| scratch.join(format!("kernel.{extension}"));
    let ray_tracing = model.entries.iter().any(|e| e.stage.ray_tracing());
    let mut emitted = Vec::new();
    // The root and its pointees, and the launch block, are the same in every program.
    let mut launch_asserts = String::new();
    match programs[0].2.layout() {
        Ok(layout) => {
            issues.extend(metal::layout_issues(&session.lib.api, layout, model));
            match metal::launch_asserts(&session.lib.api, layout) {
                Ok(asserts) => launch_asserts = asserts,
                Err(e) => issues.push(e),
            }
        }
        Err(diagnostics) => issues.push(format!("no Metal layout: {diagnostics}")),
    }
    for (extension, msl, _) in &programs {
        let mut passes = || {
            let msl = metal::precise_scopes(msl, recipe.fp_precise, &mut precise, &mut in_memory)?;
            let msl = metal::primitive_culled(&msl);
            if *extension == "stages.metal" {
                let symbol = |e: &str| metal::symbol(&entry_symbol(unit.module, e));
                let (msl, names) = metal_pipeline::wrap(&msl, model, symbol)?;
                libs.names.extend(names);
                Ok(msl)
            } else if plan.generated.is_some() {
                Ok(metal::inlined(&msl, false))
            } else {
                Ok::<_, String>(msl)
            }
        };
        let msl = match passes() {
            Ok(msl) => msl,
            Err(e) => {
                issues.push(format!("{} ({extension}): {e}", unit.name));
                continue;
            }
        };
        let traces = if msl.contains("orr_ray_") {
            format!("{}{launch_asserts}", crate::abi::METAL_TRACE)
        } else {
            String::new()
        };
        let msl = format!("{}{traces}{msl}", crate::abi::metal_defines());
        super::compile::write(&msl_path(extension), msl.as_bytes())?;
        issues.extend(metal::msl_issues(&msl));
        declared.extend(metal::entry_names(&msl));
        if ray_tracing && *extension != "fragment.metal" {
            emitted.push(msl);
        }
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
    // What each ray tracing entry's function runs, which a pipeline's stack follows from. The
    // SPIR-V compile refuses a call or trace in an any-hit or intersection stage, but not one
    // that only the compute form holds.
    if issues.is_empty() && ray_tracing {
        match (emitted.iter())
            .map(|msl| metal_pipeline::Functions::new(msl))
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(programs) => {
                for e in model.entries.iter().filter(|e| e.stage.ray_tracing()) {
                    let function = &libs.names[&e.name];
                    let Some(calls) = programs.iter().find_map(|p| p.stage_calls(function)) else {
                        issues.push(format!("the MSL has no body of {function}"));
                        continue;
                    };
                    let nothing = calls.callables.as_deref() == Some(&[]);
                    let runs = calls.traces || calls.invokes || !nothing;
                    if runs && !(e.stage == crate::Stage::RayGen || e.stage.called()) {
                        issues.push(format!(
                            "{} calls, traces or invokes, which no any-hit or intersection \
                             stage may",
                            e.name
                        ));
                    }
                    if e.stage == crate::Stage::Callable && calls.callables.is_none() {
                        issues.push(format!(
                            "callable {} calls a callable by an index that is no literal, which \
                             may be its own: Metal keeps stack for the deepest chain of calls",
                            e.name
                        ));
                    }
                    libs.calls.insert(e.name.clone(), calls);
                }
            }
            Err(e) => issues.push(format!("{}: {e}", unit.name)),
        }
    }
    drop(emitted);
    if !issues.is_empty() {
        return Ok(Err(issues));
    }
    let Some(sdk) = &recipe.metal_sdk else {
        return Ok(Ok(libs));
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
        return Ok(Err(issues));
    }
    Ok(Ok(libs))
}

/// The sessions of a Slang library, recipe and variant, as [`parsed_for`] has it, and the sources
/// they read.
struct Held {
    id: (PathBuf, [u8; 32], Variant),
    sessions: Sessions,
    sources: Sources,
}

/// What of `variant` the sessions depend on. [`link_modules`] sets the rest, so variants that differ
/// only in that share the modules a session parsed.
fn parsed_for(variant: Variant) -> Variant {
    Variant {
        debug: variant.debug,
        cluster_structures: variant.cluster_structures,
        ..Variant::PLAIN
    }
}

/// A module's code compiled from its sources.
pub(super) struct Fresh {
    /// Named by its variant key ([`Code::id`]).
    pub(super) code: Code,
    /// Every file compiling it read.
    #[cfg_attr(
        not(feature = "hot-reload"),
        expect(dead_code, reason = "hot reload reads it")
    )]
    pub(super) inputs: Vec<Source>,
    /// The variant key of what it compiled: the files as the sessions read them, with those that
    /// only the build read.
    pub(super) key: Key,
    /// What every path the sessions asked about resolved to.
    #[cfg(feature = "hot-reload")]
    pub(super) resolved: Vec<super::vfs::Resolved>,
}

/// Why a module has no code from its sources.
pub(super) struct Rejected {
    pub(super) message: String,
    /// What every path the sessions asked about resolved to, for this module and those before it.
    #[cfg(feature = "hot-reload")]
    pub(super) resolved: Vec<super::vfs::Resolved>,
}

/// Before the sessions read anything.
impl From<String> for Rejected {
    fn from(message: String) -> Self {
        Self {
            message,
            #[cfg(feature = "hot-reload")]
            resolved: Vec::new(),
        }
    }
}

impl Held {
    fn open(
        global: &GlobalSession,
        id: (PathBuf, [u8; 32], Variant),
        recipe: &Recipe,
    ) -> Result<Self, String> {
        let sources = Sources::new(&recipe.mounts);
        Ok(Self {
            sessions: Sessions::new(global, recipe, id.2, &sources.reads)?,
            id,
            sources,
        })
    }
}

/// `variant` of `manifest`'s module `entry`, compiled from its sources as they are now in the
/// thread's sessions while they hold what parsing those would give, with the modules it imports
/// from the kernel store in `store` and those it lacks kept there. Fails on any lint of the code
/// the recipe does not allow, and when the Rust of the module would differ from the build's.
pub(super) fn compile_code(
    manifest: &Manifest,
    entry: &ManifestModule,
    variant: Variant,
    store: Option<&Path>,
) -> Result<Fresh, Rejected> {
    let recipe = manifest.recipe(entry);
    let json = serde_json::to_vec(recipe).map_err(|e| e.to_string())?;
    let id = (
        manifest.library.clone(),
        *blake3::hash(&json).as_bytes(),
        parsed_for(variant),
    );
    let held = HELD.take().filter(|h| h.id == id && h.sources.current());
    let mut held = match held {
        Some(held) => held,
        None => {
            let lib = toolchain::load_library(&manifest.library).map_err(|e| e.to_string())?;
            Held::open(&GlobalSession::new(&lib)?, id, recipe)?
        }
    };
    let fresh =
        compile_in(&mut held, recipe, entry, variant, store).map_err(|message| Rejected {
            message,
            #[cfg(feature = "hot-reload")]
            resolved: held.sources.resolved(),
        })?;
    // A failed compile can leave a module half loaded, so only these are used again.
    HELD.set(Some(held));
    Ok(fresh)
}

/// [`compile_code`] in the sessions of `held`.
fn compile_in(
    held: &mut Held,
    recipe: &Recipe,
    entry: &ManifestModule,
    variant: Variant,
    store: Option<&Path>,
) -> Result<Fresh, String> {
    let sessions = &held.sessions;
    let source = sessions.reads().text(&entry.kernel)?;
    let links = entry
        .links
        .iter()
        .map(|l: &LinkFile| {
            Ok(LinkModule {
                module: l.module.clone(),
                path: l.path.clone(),
                source: sessions.reads().text(&l.path)?,
                point: l.point,
                types: l.types.clone(),
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let read = iter::once(&entry.kernel).chain(links.iter().map(|l| &l.path));
    if !held
        .sources
        .points(&Target::KERNEL, read)
        .is_subset(&entry.points)
    {
        return Err(
            "rebuild required: it uses a link point that it did not at the build".to_owned(),
        );
    }
    let unit = Unit {
        name: &entry.name,
        module: &entry.module,
        path: &entry.kernel,
        source: &source,
        links: &links,
    };
    let interfaces = store.map(Interfaces::in_store);
    // Modules hold the debug info of the variant they were parsed for.
    let parsed_with = Recipe {
        options: recipe.options(held.id.2),
        ..recipe.clone()
    };
    let kept = interfaces
        .as_ref()
        .map(|i| Kept::new(&parsed_with, &held.sources, i));
    let reads = kept.as_ref().map(|k| k.closures(&entry.kernel, &links));
    let mut compiled = compile_kernel(sessions, variant, &unit, kept.as_ref().zip(reads.as_ref()));
    if compiled.is_err() && sessions.serialized() {
        // Slang can't say where in a module that came serialized a declaration stands, which its
        // errors do.
        *held = Held::open(sessions.global(), held.id.clone(), recipe)?;
        compiled = compile_kernel(&held.sessions, variant, &unit, None);
    }
    let sessions = &held.sessions;
    let compiled = compiled.map_err(|e| e.to_string())?;
    if rust_hash(&compiled.model) != entry.rust {
        return Err(format!(
            "rebuild required: its interface, constants or entry points with {variant} differ from the build's"
        ));
    }
    let mut inputs = compiled.inputs;
    let mut lints = lint::emitted_lints(&entry.name, &compiled.emitted);
    let mut libs = MetalLibs::default();
    // The Metal session parses every module: MSL names the source lines of its code, which
    // `metal::precise_scopes` reads, and one that came serialized has none.
    if let Some(metal) = &sessions.metal {
        let scratch = scratch_dir().map_err(|e| e.to_string())?;
        let checked = metal_code(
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
        match checked.map_err(|e| e.to_string())? {
            Ok(metal_libs) => libs = metal_libs,
            Err(issues) => lints.extend(issues.into_iter().map(|message| lint::LintError {
                lint: Lint::Metal,
                module: entry.name.clone(),
                message,
            })),
        }
    }
    lints.retain(|l| !recipe.allowed.contains(&l.lint));
    if !lints.is_empty() {
        return Err(Error::Lints(lints).to_string());
    }
    inputs.sort();
    inputs.dedup();
    let mut reads = sessions.reads();
    // [`stored_code`] looks for the key of all the build read, which may be more than this variant
    // does, such as the portable form.
    let mut keyed = inputs.clone();
    keyed.extend(
        entry
            .inputs
            .iter()
            .filter(|p| reads.bytes(p).is_ok())
            .cloned(),
    );
    let hashes = reads
        .hashes(&keyed)
        .ok_or("the sessions never read an input")?;
    let key = variant.key(&module_key(recipe, entry, &hashes));
    drop(reads);
    let code = Code {
        spirv: compiled.words.into(),
        debug: compiled.debug.unwrap_or_default().into(),
        metallib: libs.lib.into(),
        metallib_fragment: libs.fragment.into(),
        metallib_stages: libs.stages.into(),
        metal_names: libs.names,
        stage_calls: libs.calls,
        omm: compiled.emitted.omm,
        id: crate::store::id(&key),
    };
    Ok(Fresh {
        code,
        inputs,
        key,
        #[cfg(feature = "hot-reload")]
        resolved: held.sources.resolved(),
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
    /// The sessions the thread compiled with last.
    static HELD: Cell<Option<Held>> = const { Cell::new(None) };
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

/// The variant key of `module`, whose build left its key out, from its sources.
pub(crate) fn source_key(
    module: &'static ShaderModule,
    variant: Variant,
) -> Result<[u8; 32], KernelError> {
    let (manifest, index) = Manifest::of(module, variant)?;
    Ok(variant.key(&manifest.key(&manifest.modules[index])))
}

/// The variant key of `module` from its sources as they are now.
pub(crate) fn source_key_now(
    module: &'static ShaderModule,
    variant: Variant,
) -> Result<[u8; 32], KernelError> {
    let (manifest, index) = Manifest::of(module, variant)?;
    Ok(variant.key(&manifest.key_now(&manifest.modules[index])))
}

/// `variant` of `module`, which the kernel store in `dir` lacks from the build's sources,
/// compiled into it, or only in memory without a store.
pub(crate) fn compile_variant(
    dir: Option<&Path>,
    module: &'static ShaderModule,
    variant: Variant,
) -> Result<Code, KernelError> {
    let (manifest, index) = Manifest::of(module, variant)?;
    let entry = &manifest.modules[index];
    match dir {
        Some(dir) => stored_code(dir, &manifest, entry, variant),
        None => manifest.compile(entry, variant),
    }
}

/// `variant` of `entry`, a module of `manifest`, from the kernel store in `dir`, else compiled
/// into it. Found by the key of the sources as they are now; stored by the key of the sources the
/// compile and the build read.
pub(super) fn stored_code(
    dir: &Path,
    manifest: &Manifest,
    entry: &ManifestModule,
    variant: Variant,
) -> Result<Code, KernelError> {
    let key = manifest.key_now(entry);
    crate::kernel::stored(dir, &variant.key(&key), || {
        let fresh = compile_code(manifest, entry, variant, Some(dir)).map_err(|rejected| {
            KernelError::Compile {
                module: entry.name.clone(),
                message: rejected.message,
            }
        })?;
        Ok((fresh.code, fresh.key))
    })
}
