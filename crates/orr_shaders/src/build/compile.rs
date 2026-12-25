use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::mem::DropGuard;
use std::num::NonZero;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::Instant;
use std::{env, fs, thread};

use jobserver::{Acquired, Client};
use serde::{Deserialize, Serialize};

use super::code::{self, Sessions, Unit};
use super::codegen::{self, Kernel, Owner, Shared, SharedType, Vis};
use super::interfaces::{Closures, Interfaces, Kept, Sources, part};
use super::layout::{Plan, Planner};
use super::link::{self, KernelPoints, Link, LinkModule, LinkPoint, LinkPoints};
use super::lint::{self, Lint, LintError};
use super::model::{HostConst, Model, StructDef, Ty};
use super::paths::{portable, real};
use super::roots::{self, Mounts, Root, Target};
use super::slang::{GlobalSession, Library};
use super::vfs::Resolved;
use super::{Error, SLANG_VERSION, SLANGC_OPTIONS, metal};
use crate::{Code, DebugInfo, KernelError, ShaderModule, Variant};

/// The compiler's sources, hashed: every key changes with them.
pub(super) const TOOL: &str = include_str!(concat!(env!("OUT_DIR"), "/tool.txt"));

/// Reads a crate's Slang kernels and generates Rust for their interfaces. Used from `build.rs`.
/// The kernels' code is compiled apart, per [`Variant`], when a program first asks for it
/// ([`ShaderModule::code`]) or ahead by `xtask kernels`.
///
/// ```no_run
/// # fn main() -> Result<(), orr_shaders::build::Error> {
/// let src = std::path::PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap()).join("src");
/// orr_shaders::build::Build::new()?.kernels(&src).compile()?;
/// # Ok(())
/// # }
/// ```
///
/// and in the crate: `mod shaders { include!(concat!(env!("OUT_DIR"), "/orr_shaders.rs")); }`.
pub struct Build {
    lib: Arc<Library>,
    kernels: Option<PathBuf>,
    kernels_of: Option<String>,
    prefix: Option<String>,
    includes: Vec<Root>,
    stand_ins: Vec<Root>,
    deps: Vec<String>,
    externs: BTreeMap<String, String>,
    fp_precise: bool,
    metal_check: bool,
    /// The SDK of the Apple target, whose Metal compiler the MSL check also builds each
    /// module's Metal libraries with.
    metal_sdk: Option<&'static str>,
    allowed: BTreeSet<Lint>,
    out_dir: Option<PathBuf>,
    link_points: Vec<PathBuf>,
    links: Vec<Link>,
    type_maps: Vec<PathBuf>,
    publish_types: Option<String>,
}

/// What [`Build::compile`] produced.
#[derive(Debug)]
pub struct Output {
    /// The crate's shader root followed by every root it was given but the
    /// [`Build::stand_in`]s, `;`-separated, each `<prefix>=<dir>` or `<dir>`. [`Build::compile`] prints it as
    /// `cargo::metadata=shader_dirs`.
    pub shader_dirs: String,
    /// The modules whose interfaces this run read, linked kernels as `linked/<kernel>`; the
    /// others were up to date.
    pub compiled: Vec<String>,
    /// The build manifest: every module with its inputs and how to compile it.
    pub manifest: PathBuf,
    /// `link_points.json`: the kernels of this build and of every file given to
    /// [`Build::link_points`] that declare a link point. [`Build::compile`] prints it as
    /// `cargo::metadata=link_points`.
    pub link_points: PathBuf,
}

impl Build {
    /// Locates and version-checks the pinned Slang.
    pub fn new() -> Result<Self, Error> {
        let metal_sdk = metal::target_sdk();
        Ok(Self {
            lib: super::toolchain::load()?,
            kernels: None,
            kernels_of: None,
            prefix: None,
            includes: Vec::new(),
            stand_ins: Vec::new(),
            deps: Vec::new(),
            externs: BTreeMap::new(),
            fp_precise: false,
            metal_check: env::var_os("ORR_METAL_CHECK")
                .map_or_else(|| metal_sdk.is_some(), |v| v == "1"),
            metal_sdk,
            allowed: BTreeSet::new(),
            out_dir: None,
            link_points: Vec::new(),
            links: Vec::new(),
            type_maps: Vec::new(),
            publish_types: None,
        })
    }

    /// The crate's shader root. Every `.slang` file under it that contains `[shader(`
    /// becomes one module. The crate's files import each other, and dependents import them,
    /// as `<crate>.<path>`: `src/media/froxel.slang` under `orr_lighting` is
    /// `orr_lighting.media.froxel`, and `<crate>` has `_` where the package name has `-`.
    pub fn kernels(mut self, root: impl AsRef<Path>) -> Self {
        self.kernels = Some(root.as_ref().to_path_buf());
        self
    }

    /// Compiles the kernels of a dependency's folder of modules, which its Slang imports as
    /// `<module>.<path>`, in place of the crate's own [`kernels`](Self::kernels): those of a
    /// crate that leaves some modules to each dependent, over the dependent's own
    /// ([`stand_in`](Self::stand_in)). The dependency is one this build calls
    /// [`dep`](Self::dep) for.
    pub fn kernels_of(mut self, module: &str) -> Self {
        self.kernels_of = Some(module.to_owned());
        self
    }

    /// The name [`kernels`](Self::kernels)' root is imported under, instead of the package name.
    pub fn prefix(mut self, prefix: &str) -> Self {
        self.prefix = Some(prefix.to_owned());
        self
    }

    /// One more import root whose modules are imported by their path under it.
    /// `orr_shaders`' and `orr_color`'s Slang roots are always present.
    pub fn include(mut self, dir: impl AsRef<Path>) -> Self {
        self.includes.push(Root::plain(dir.as_ref()));
        self
    }

    /// One more import root whose modules are imported as `<prefix>.<path>`.
    pub fn include_as(mut self, prefix: &str, dir: impl AsRef<Path>) -> Self {
        self.includes.push(Root::prefixed(prefix, dir.as_ref()));
        self
    }

    /// An import root like [`include_as`](Self::include_as)'s that this build alone sees: it
    /// stands in for modules every dependent writes its own of. It is not published, so a
    /// dependent gives its own directory the same `prefix` and compiles the kernels that import
    /// them with [`kernels_of`](Self::kernels_of).
    pub fn stand_in(mut self, prefix: &str, dir: impl AsRef<Path>) -> Self {
        self.stand_ins.push(Root::prefixed(prefix, dir.as_ref()));
        self
    }

    /// Every root in a `DEP_*_SHADER_DIRS` value (`;`-separated).
    pub fn roots(mut self, list: &str) -> Self {
        self.includes.extend(roots::parse_list(list));
        self
    }

    /// Everything the direct dependency with `links = "<links>"` publishes: its shader roots,
    /// the Rust types of its Slang structs, as [`types`](Self::types) maps them, and its link
    /// points, as [`link_points`](Self::link_points) reads them. A dependency's types and
    /// link points are optional. Repeatable.
    pub fn dep(mut self, links: &str) -> Self {
        self.deps.push(links.to_owned());
        self
    }

    /// Every `link_points.json` in a `DEP_*_LINK_POINTS` value (`;`-separated): the kernels
    /// that [`link`](Self::link) compiles. Repeatable.
    pub fn link_points(mut self, list: &str) -> Self {
        self.link_points
            .extend(list.split(';').filter(|s| !s.is_empty()).map(PathBuf::from));
        self
    }

    /// Links Slang type `ty` from the module named `module` into every kernel of the
    /// [`link_points`](Self::link_points) files that declares `point`. The name is found under
    /// this build's roots, so a dependency's module needs only the dependency's
    /// [`dep`](Self::dep) (`.dep("orr_atmosphere")` for `"orr_atmosphere.atmosphere"`), and a
    /// crate's own module the [`include`](Self::include) or [`include_as`](Self::include_as) of
    /// its directory. `module` declares `ty` `public`, not only re-exports it as a crate's
    /// `lib.slang` does: a generated module imports it by name.
    ///
    /// Each such kernel is compiled once more with a generated module that exports the
    /// kernel's `extern struct`, and goes into `KERNELS` in `orr_kernels.rs`. Surfaces,
    /// displacements and drawn geometry become one `switch` each on the input's id: ids run
    /// from 1 in call order, id 0 and unknown ids call the default type, and `orr_kernels.rs`
    /// holds the ids as `surface::<NAME>`, `displacement::<NAME>` and `drawn::<NAME>`.
    /// Environment and medium take one call each at most.
    pub fn link(mut self, point: LinkPoint, name: &str, module: &str, ty: &str) -> Self {
        self.links.push(Link::new(point, name, module, ty));
        self
    }

    /// Uses an existing `#[repr(C)]` Rust type for a Slang struct instead of generating
    /// one; the generated code asserts its size and field offsets.
    pub fn extern_type(mut self, slang_name: &str, rust_path: &str) -> Self {
        self.externs
            .insert(slang_name.to_owned(), rust_path.to_owned());
        self
    }

    /// Maps every struct of each `types.json` in a `DEP_*_TYPES` value (`;`-separated) to
    /// the Rust type a dependency published for it, as [`extern_type`](Self::extern_type)
    /// does. An [`extern_type`](Self::extern_type) call for the same struct wins. Repeatable.
    pub fn types(mut self, list: &str) -> Self {
        self.type_maps
            .extend(list.split(';').filter(|s| !s.is_empty()).map(PathBuf::from));
        self
    }

    /// Publishes this crate's Rust types for its Slang structs to dependents, which read them with
    /// [`types`](Self::types). `path` names the module dependents find them in, the crate root
    /// (`::my_crate`): the generated structs must be re-exported there, as must every
    /// [`extern_type`](Self::extern_type) path starting with `crate::`, which is published under
    /// it. Mapped types from [`types`](Self::types) are published too, so a dependent of this crate
    /// needs no other map.
    pub fn publish_types(mut self, path: &str) -> Self {
        self.publish_types = Some(path.trim_end_matches("::").to_owned());
        self
    }

    /// `-fp-mode precise`, for entry-parity test kernels.
    pub fn fp_precise(mut self, on: bool) -> Self {
        self.fp_precise = on;
        self
    }

    /// Also compiles each module's compute and graphics entries to MSL and checks them
    /// ([`Lint::Metal`]) when compiling its code. Defaults to on when `ORR_METAL_CHECK=1`, and
    /// for Apple targets unless `ORR_METAL_CHECK=0`. For Apple targets Xcode's Metal compiler
    /// also builds the MSL into the Metal libraries of the code ([`crate::Code::metallib`]),
    /// which code built without the check lacks.
    pub fn metal_check(mut self, on: bool) -> Self {
        self.metal_check = on;
        self
    }

    /// Turns a lint off for this build, and for the code of its modules.
    pub fn allow(mut self, lint: Lint) -> Self {
        self.allowed.insert(lint);
        self
    }

    /// Writes outputs here instead of `OUT_DIR`.
    pub fn out_dir(mut self, dir: impl AsRef<Path>) -> Self {
        self.out_dir = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Reads the interfaces of changed modules in parallel, checks layouts and the lints that
    /// need no code, and writes `orr_shaders.rs`, `shaders.manifest.json` and
    /// `link_points.json` to the output directory. With [`link`](Self::link) calls it also
    /// reads the linked kernels; `orr_kernels.rs` holds their `KERNELS` set, empty without
    /// links. Prints `rerun-if-changed` lines and `cargo::metadata=link_points`.
    pub fn compile(mut self) -> Result<Output, Error> {
        let started = Instant::now();
        for dep in std::mem::take(&mut self.deps) {
            let var = |what: &str| env::var(dep_var(&dep, what));
            self = self.roots(&required(&dep, "SHADER_DIRS")?);
            if let Ok(types) = var("TYPES") {
                self = self.types(&types);
            }
            if let Ok(points) = var("LINK_POINTS") {
                self = self.link_points(&points);
            }
        }
        for path in &self.type_maps {
            for (slang, rust) in read_types(path)? {
                self.externs.entry(slang).or_insert(rust);
            }
        }
        if let Some(module) = self.kernels_of.take() {
            let dir = self
                .includes
                .iter()
                .find_map(|root| root.folder(&module))
                .ok_or_else(|| Error::NoModules(module.clone()))?;
            self.kernels = Some(dir);
            self.prefix = Some(module);
        }
        let out_dir = out_dir(self.out_dir.as_deref())?;
        let own_root = self.kernels.as_deref().map(canonical).transpose()?;
        let prefix = self
            .prefix
            .clone()
            .or_else(|| Some(env::var("CARGO_PKG_NAME").ok()?.replace('-', "_")));
        let mut roots: Vec<Root> = own_root
            .iter()
            .map(|dir| Root {
                prefix: prefix.clone(),
                dir: dir.clone(),
            })
            .collect();
        for root in &self.includes {
            let root = root.canonical()?;
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
        let shader_dirs = roots::format_list(&roots);
        for root in &self.stand_ins {
            roots.push(root.canonical()?);
        }
        roots.extend(roots::library()?);
        let mounts = Arc::new(Mounts::new(&roots, &[("out", &out_dir)])?);

        let mut listed = LinkPoints::default();
        for path in &self.link_points {
            listed.merge(LinkPoints::read(path)?);
        }
        // The linked kernels compile with their own roots too, and a linked module is found
        // the way their imports find it.
        let mut linked = None;
        if !self.links.is_empty() {
            let mut linked_roots = roots.clone();
            for root in listed.kernels.iter().map(|k| &k.root) {
                if !linked_roots.contains(root) {
                    linked_roots.push(root.clone());
                }
            }
            let linked_mounts = Arc::new(Mounts::new(&linked_roots, &[("out", &out_dir)])?);
            let links = link::resolve(
                &self.links,
                &linked_mounts,
                Target::Spirv,
                self.metal_check.then_some(Target::Metal),
            )?;
            linked = Some((links, linked_mounts));
        }

        let mut kernels = Vec::new();
        let mut own_points = LinkPoints::default();
        if let Some(root) = &own_root {
            kernels = find_kernels(root)?;
            for (name, path) in &kernels {
                let points = link::declared(&read(path)?);
                if !points.is_empty() {
                    own_points.kernels.push(KernelPoints {
                        name: name.clone(),
                        path: path.clone(),
                        root: Root {
                            prefix: prefix.clone(),
                            dir: root.clone(),
                        },
                        points,
                    });
                }
            }
        }

        let interfaces = Interfaces::new(out_dir.join("interfaces"));
        let jobs = kernels
            .into_iter()
            .map(|(name, path)| Job {
                module: qualified(prefix.as_deref(), &name),
                name,
                path,
                links: Vec::new(),
            })
            .collect();
        let recipe = self.recipe(&mounts)?;
        let Run {
            modules,
            mut compiled,
        } = self.run(&recipe, jobs, &interfaces, &out_dir.join(RESOLVED[0]))?;

        // The listed kernels compiled once more with the linked types.
        let mut linked_modules = BTreeMap::new();
        let mut linked_recipe = recipe.clone();
        if let Some((links, linked_mounts)) = &linked {
            let jobs = linked_jobs(links, &listed, &out_dir)?;
            linked_recipe = self.recipe(linked_mounts)?;
            let run = self.run(
                &linked_recipe,
                jobs,
                &interfaces,
                &out_dir.join(RESOLVED[1]),
            )?;
            linked_modules = run.modules;
            compiled.extend(run.compiled.into_iter().map(|n| format!("linked/{n}")));
        }
        let links = linked.map_or_default(|(links, _)| links);
        if let Some(why) = interfaces.finish() {
            #[allow(clippy::print_stdout)]
            {
                println!("cargo::warning=orr_shaders: the next build is slower, as {why}");
            }
        }

        let mut lints = lint::duplicate_imports(&roots);
        for (name, record) in modules.iter().chain(&linked_modules) {
            lints.extend(record.metal.iter().map(|message| LintError {
                lint: Lint::Metal,
                module: name.clone(),
                message: message.clone(),
            }));
        }
        let mut seen_files = BTreeSet::new();
        for record in modules.values().chain(linked_modules.values()) {
            for input in &record.inputs {
                if seen_files.insert(input.clone())
                    && let Ok(src) = fs::read_to_string(input)
                {
                    lints.extend(lint::source_lints(input, &src));
                }
            }
        }

        // Owners, then sizes merged across modules for every shared struct.
        let mut owners: HashMap<String, HashMap<String, Owner>> = HashMap::new();
        let mut shared_defs: BTreeMap<String, (StructDef, String)> = BTreeMap::new();
        for (name, record) in &modules {
            let mut module_owners = HashMap::new();
            let kernel_file = real(&record.kernel);
            for (s, def) in &record.model.structs {
                let owner = if let Some(path) = self.externs.get(s) {
                    Owner::Extern(path.clone())
                } else {
                    match def.file.as_deref().map(real) {
                        Some(file) if file == kernel_file => Owner::Kernel,
                        Some(file) if own_root.as_ref().is_some_and(|r| file.starts_with(r)) => {
                            Owner::Types
                        }
                        None => Owner::Types,
                        Some(file) => {
                            let root = roots.iter().find(|r| file.starts_with(&r.dir));
                            lints.push(LintError {
                                lint: Lint::Ownership,
                                module: name.clone(),
                                message: format!(
                                    "struct {s} is declared in {} under {}; map it with .extern_type({s:?}, \"<crate>::<path>::{}\")",
                                    file.display(),
                                    root.map_or_else(|| "no shader root".to_owned(), |r| format!("shader root {}", r.dir.display())),
                                    codegen::rust_name(s)
                                ),
                            });
                            Owner::Types
                        }
                    }
                };
                if owner != Owner::Kernel {
                    merge_shared(&mut shared_defs, s, def, name)?;
                }
                module_owners.insert(s.clone(), owner);
            }
            owners.insert(name.clone(), module_owners);
        }

        // The `[Host]` constants of every module the kernels load, of this crate's shader root
        // and the roots it builds with, which every module that loads one reports alike, by the
        // generated module that holds them.
        let mut consts: BTreeMap<(String, String), &HostConst> = BTreeMap::new();
        for (name, record) in &modules {
            for c in &record.model.consts {
                let Some(path) = const_module(own_root.as_deref(), &roots, &c.file) else {
                    lints.push(LintError {
                        lint: Lint::HostConst,
                        module: name.clone(),
                        message: format!(
                            "[Host] constant {} is in {}, under no shader root",
                            c.name,
                            c.file.display()
                        ),
                    });
                    continue;
                };
                match consts.get(&(path.clone(), c.name.clone())) {
                    Some(seen) if seen.value != c.value || seen.scalar != c.scalar => {
                        lints.push(LintError {
                            lint: Lint::HostConst,
                            module: name.clone(),
                            message: format!(
                                "[Host] constant {} is {} in {} and {} in {}",
                                c.name,
                                seen.value,
                                seen.file.display(),
                                c.value,
                                c.file.display()
                            ),
                        });
                    }
                    Some(_) => {}
                    None => {
                        consts.insert((path, c.name.clone()), c);
                    }
                }
            }
        }

        let mut plans: HashMap<String, HashMap<String, Plan>> = HashMap::new();
        let mut models: HashMap<String, Model> = HashMap::new();
        for (name, record) in &modules {
            let mut model = record.model.clone();
            for (s, def) in model.structs.iter_mut() {
                if let Some((shared, _)) = shared_defs.get(s) {
                    def.size = shared.size;
                }
            }
            let module_plans = plan(name, &model)?;
            lints.extend(lint::model_lints(name, &model, &module_plans));
            plans.insert(name.clone(), module_plans);
            models.insert(name.clone(), model);
        }
        let mut linked_plans: HashMap<String, HashMap<String, Plan>> = HashMap::new();
        for (name, record) in &linked_modules {
            let module_plans = plan(name, &record.model)?;
            lints.extend(lint::model_lints(name, &record.model, &module_plans));
            linked_plans.insert(name.clone(), module_plans);
        }

        lints.retain(|l| !self.allowed.contains(&l.lint));
        if !lints.is_empty() {
            return Err(Error::Lints(lints));
        }

        let shared_plans = Planner::new(
            &shared_defs
                .iter()
                .map(|(k, (d, _))| (k.clone(), d.clone()))
                .collect(),
        )
        .plan_all()
        .map_err(|m| Error::Layout {
            module: shared_defs
                .get(&m.structure)
                .map_or_else(String::new, |(_, module)| module.clone()),
            structure: m.structure,
            field: m.field,
            message: m.message,
        })?;
        let own = own_root.as_ref().map(|dir| Root {
            prefix: prefix.clone(),
            dir: dir.clone(),
        });
        let api = own
            .as_ref()
            .map(Root::api_modules)
            .transpose()?
            .unwrap_or_default();
        let module_of = |file: &Path| own.as_ref().and_then(|r| r.module_name(file));
        let mut shared = Shared {
            types: BTreeMap::new(),
            externs: BTreeMap::new(),
            consts: BTreeMap::new(),
        };
        for ((path, _), c) in consts {
            shared.consts.entry(path).or_default().push(c);
        }
        for (s, (def, _)) in &shared_defs {
            let plan = &shared_plans[s];
            match self.externs.get(s) {
                Some(path) => {
                    shared.externs.insert(s.clone(), (def, plan, path.clone()));
                }
                None => {
                    let module = def.file.as_deref().and_then(|f| module_of(&real(f)));
                    // A struct whose declaration the program's files don't hold is no struct
                    // of the crate's to narrow.
                    let vis = match &module {
                        _ if def.file.is_some() && !def.public => Vis::Crate,
                        Some(m) if api.contains(m) => Vis::Api,
                        _ => Vis::Hidden,
                    };
                    shared.types.insert(
                        s.clone(),
                        SharedType {
                            def,
                            plan,
                            vis,
                            module,
                        },
                    );
                }
            }
        }

        let manifest_path = out_dir.join("shaders.manifest.json");
        let keys = env::var(KEYS_VAR).as_deref() != Ok("0");
        let mut kernels_out = Vec::new();
        for (name, record) in &modules {
            let model = &models[name];
            kernels_out.push(Kernel {
                name,
                module: &record.module,
                key: keys.then_some(record.key.as_str()),
                linked: false,
                // From the module's own model, as a compile of the module alone computes it.
                interface: interface_hash(&record.model),
                rust: rust_hash(&record.model),
                model,
                owners: &owners[name],
                plans: &plans[name],
            });
        }
        let manifest_name = portable(&manifest_path);
        let rust = codegen::generate(&kernels_out, &shared, &manifest_name);
        write(&out_dir.join("orr_shaders.rs"), rust.as_bytes())?;

        let no_owners = HashMap::new();
        let linked_out: Vec<Kernel<'_>> = linked_modules
            .iter()
            .map(|(name, record)| Kernel {
                name,
                module: &record.module,
                key: keys.then_some(record.key.as_str()),
                linked: true,
                interface: interface_hash(&record.model),
                rust: rust_hash(&record.model),
                model: &record.model,
                owners: &no_owners,
                plans: &linked_plans[name],
            })
            .collect();
        let rust = codegen::kernel_set(&linked_out, &links, &manifest_name);
        write(&out_dir.join("orr_kernels.rs"), rust.as_bytes())?;

        let manifest = Manifest {
            slang: SLANG_VERSION.to_owned(),
            library: self.lib.path.clone(),
            recipe,
            linked_recipe,
            hashes: OnceLock::new(),
            modules: modules
                .iter()
                .map(|(name, r)| (name, r, false))
                .chain(linked_modules.iter().map(|(name, r)| (name, r, true)))
                .map(|(name, r, linked)| ManifestModule {
                    name: name.clone(),
                    module: r.module.clone(),
                    kernel: r.kernel.clone(),
                    linked,
                    rust: rust_hash(&r.model),
                    key: OnceLock::new(),
                    inputs: r.inputs.clone(),
                    links: r.links.clone(),
                })
                .collect(),
        };
        write(
            &manifest_path,
            serde_json::to_string_pretty(&manifest)
                .expect("the manifest serializes")
                .as_bytes(),
        )?;

        let link_points_path = out_dir.join("link_points.json");
        own_points.merge(listed);
        write(
            &link_points_path,
            serde_json::to_string_pretty(&own_points)
                .expect("link points serialize")
                .as_bytes(),
        )?;

        let types_path = match &self.publish_types {
            Some(module) => {
                let mut published: BTreeMap<String, String> = self
                    .externs
                    .iter()
                    .map(|(slang, rust)| {
                        let rust = match rust.strip_prefix("crate::") {
                            Some(rest) => format!("{module}::{rest}"),
                            None => rust.clone(),
                        };
                        (slang.clone(), rust)
                    })
                    .collect();
                for (slang, t) in &shared.types {
                    if t.vis != Vis::Crate {
                        published.insert(
                            slang.clone(),
                            format!("{module}::{}", codegen::rust_name(slang)),
                        );
                    }
                }
                let path = out_dir.join("types.json");
                write_types(&path, &published)?;
                Some(path)
            }
            None => None,
        };

        let mut watched: Vec<PathBuf> = roots.into_iter().map(|r| r.dir).collect();
        watched.extend(self.link_points.iter().cloned());
        watched.extend(links.iter().map(|l| l.file.clone()));
        watched.extend(self.type_maps.iter().cloned());
        print_cargo(
            &shader_dirs,
            &watched,
            modules.values().chain(linked_modules.values()),
            &link_points_path,
            types_path.as_deref(),
            &manifest_path,
        );
        if env::var_os("ORR_SHADER_TIMINGS").is_some() {
            #[allow(clippy::print_stdout)]
            {
                println!(
                    "cargo::warning=orr_shaders: {} of {} modules compiled in {:.2} s",
                    compiled.len(),
                    modules.len() + linked_modules.len(),
                    started.elapsed().as_secs_f64()
                );
            }
        }
        Ok(Output {
            shader_dirs,
            compiled,
            manifest: manifest_path,
            link_points: link_points_path,
        })
    }

    /// Reads the interfaces of `jobs` that `interfaces` has no entry for, and writes to `resolved`
    /// what every path their sessions may ask about resolves to.
    fn run(
        &self,
        recipe: &Recipe,
        jobs: Vec<Job>,
        interfaces: &Interfaces,
        resolved: &Path,
    ) -> Result<Run, Error> {
        let sources = Sources::new(&recipe.mounts);
        let kept = Kept::new(recipe, &sources, interfaces);
        let mut modules = BTreeMap::new();
        let mut todo = Vec::new();
        for job in jobs {
            let reads = kept.closures(&job.path, &job.links);
            let key = record_key(recipe, &job, &sources, &reads);
            match key.and_then(|key| interfaces.get(&recipe.mounts, &key)) {
                Some((record, _)) => {
                    kept.use_modules(&reads);
                    modules.insert(job.name, record);
                }
                None => todo.push((job, reads, key)),
            }
        }
        let compiled = todo.iter().map(|(j, ..)| j.name.clone()).collect();
        let read = read_all(&self.lib, &kept, todo);
        write(
            resolved,
            &serde_json::to_vec(&Resolutions(sources.resolved())).expect("paths serialize"),
        )?;
        modules.extend(read?);
        Ok(Run { modules, compiled })
    }

    /// How the build compiles the code of modules whose sessions read through `mounts`.
    fn recipe(&self, mounts: &Arc<Mounts>) -> Result<Recipe, Error> {
        let mut options = options(mounts);
        if self.fp_precise {
            options.extend(["-fp-mode".into(), "precise".into()]);
        }
        let metal_sdk = match self.metal_sdk.filter(|_| self.metal_check) {
            Some(name) => Some(MetalSdk {
                name: name.to_owned(),
                compiler: metal::compiler_version(name).map_err(Error::MetalCompiler)?,
            }),
            None => None,
        };
        Ok(Recipe {
            options,
            metal: self
                .metal_check
                .then(|| metal_session_options(&mounts.search_paths())),
            metal_sdk,
            fp_precise: self.fp_precise,
            mounts: Arc::clone(mounts),
            allowed: self
                .allowed
                .iter()
                .copied()
                .filter(|l| l.on_code())
                .collect(),
        })
    }
}

/// The files beside the manifest that hold what every path the build's sessions may ask about
/// resolved to: for its own modules, then for the linked ones.
const RESOLVED: [&str; 2] = ["orr_shaders.resolved.json", "linked.resolved.json"];

/// What those files hold.
#[derive(Serialize, Deserialize)]
#[serde(transparent)]
struct Resolutions(#[serde(with = "super::paths::serde")] Vec<Resolved>);

/// What every path the sessions of the build that wrote the manifest at `manifest` may ask about
/// resolved to, for its `linked` modules or its own.
#[cfg(feature = "hot-reload")]
pub(super) fn build_resolutions(manifest: &Path, linked: bool) -> Result<Vec<Resolved>, Error> {
    let path = manifest.with_file_name(RESOLVED[usize::from(linked)]);
    let paths: Resolutions = serde_json::from_str(&read(&path)?).map_err(|e| Error::Io {
        path,
        source: std::io::Error::other(e),
    })?;
    Ok(paths.0)
}

/// The environment variable that holds what the dependency with `links = "<links>"` published.
fn dep_var(links: &str, what: &str) -> String {
    format!("DEP_{}_{what}", links.to_uppercase().replace('-', "_"))
}

/// What the dependency with the `links` value `links` publishes as `what`.
pub(super) fn required(links: &str, what: &str) -> Result<String, Error> {
    let var = dep_var(links, what);
    env::var(&var).map_err(|_| Error::NoDep { var })
}

fn metal_session_options(search: &[String]) -> Vec<String> {
    let mut o: Vec<String> = metal::OPTIONS.iter().map(|s| (*s).to_owned()).collect();
    for path in search {
        o.extend(["-I".to_owned(), path.clone()]);
    }
    o
}

/// One job per listed kernel that declares a linked point, with its generated link
/// modules.
fn linked_jobs(links: &[Link], listed: &LinkPoints, out_dir: &Path) -> Result<Vec<Job>, Error> {
    let declared: BTreeSet<LinkPoint> = listed
        .kernels
        .iter()
        .flat_map(|k| k.points.iter().map(|d| d.point))
        .collect();
    if let Some(l) = links.iter().find(|l| !declared.contains(&l.point)) {
        return Err(Error::Link {
            message: format!(
                "the {} point is linked, but no kernel in the link-points files declares it \
                 (they list {} kernels); name the renderer's crate with Build::dep, or pass its \
                 link points to Build::link_points",
                l.point.label(),
                listed.kernels.len()
            ),
        });
    }
    let modules_dir = out_dir.join("orr_shaders").join("link");
    let mut generated: BTreeMap<&link::Declared, Option<LinkModule>> = BTreeMap::new();
    let mut jobs: Vec<Job> = Vec::new();
    for k in &listed.kernels {
        let mut modules = Vec::new();
        for decl in &k.points {
            if !generated.contains_key(decl) {
                generated.insert(decl, link::write_module(decl, links, &modules_dir)?);
            }
            modules.extend(generated[decl].clone());
        }
        if modules.is_empty() {
            continue;
        }
        if jobs.iter().any(|j| j.name == k.name) {
            return Err(Error::Link {
                message: format!("two link-points files list a kernel named {}", k.name),
            });
        }
        jobs.push(Job {
            name: k.name.clone(),
            module: qualified(k.root.prefix.as_deref(), &k.name),
            path: k.path.clone(),
            links: modules,
        });
    }
    Ok(jobs)
}

/// The layout plans of every struct of a module.
fn plan(name: &str, model: &Model) -> Result<HashMap<String, Plan>, Error> {
    Planner::new(&model.structs)
        .plan_all()
        .map_err(|m| Error::Layout {
            module: name.to_owned(),
            structure: m.structure,
            field: m.field,
            message: m.message,
        })
}

/// `shaders.manifest.json`: every module of a build with what compiling its code takes.
/// [`Output::manifest`] names it, and every [`ShaderModule::manifest`] of the build. It holds
/// nothing of the sources but their paths and interfaces, so an edit that changes no interface
/// leaves it as it was.
#[derive(Serialize, Deserialize)]
pub struct Manifest {
    pub(super) slang: String,
    /// The Slang library the build loaded.
    #[serde(with = "super::paths::serde")]
    pub(super) library: PathBuf,
    /// How the crate's own kernels compile.
    pub(super) recipe: Recipe,
    /// How the linked kernels compile.
    pub(super) linked_recipe: Recipe,
    pub(super) modules: Vec<ManifestModule>,
    /// The content of every module's inputs when [`Self::key`] first read them.
    #[serde(skip)]
    hashes: OnceLock<HashMap<PathBuf, blake3::Hash>>,
}

impl Manifest {
    /// Reads the manifest at `path`, as [`ShaderModule::manifest`] names it.
    pub fn read(path: &Path) -> Result<Self, Error> {
        serde_json::from_str(&read(path)?).map_err(|e| Error::Manifest {
            path: path.to_path_buf(),
            message: e.to_string(),
        })
    }

    /// Every module of the build: its own kernels, then its linked kernels.
    pub fn modules(&self) -> &[ManifestModule] {
        &self.modules
    }

    /// Compiles `variant` of `module`, one of [`Self::modules`], from its sources as they are
    /// now, from which the build would generate the same Rust. Its [`Code::id`] is the first bytes
    /// of the [`Variant::key`] of what it compiled.
    ///
    /// [`Code::id`]: crate::Code::id
    pub fn compile(&self, module: &ManifestModule, variant: Variant) -> Result<Code, KernelError> {
        code::compile_code(self, module, variant, None)
            .map(|fresh| fresh.code)
            .map_err(|message| KernelError::Compile {
                module: module.name.clone(),
                message,
            })
    }

    /// The code of `variant` of `module` from the kernel store in `dir`, else as
    /// [`Self::compile`] makes it, which this writes there: what a program does with code no
    /// store has.
    pub fn code(
        &self,
        dir: &Path,
        module: &ManifestModule,
        variant: Variant,
    ) -> Result<Code, KernelError> {
        code::stored_code(dir, self, module, variant)
    }

    /// The key of `module`, one of [`Self::modules`], as [`ShaderModule::key`], from its sources
    /// as they were when this manifest first gave a key.
    pub fn key(&self, module: &ManifestModule) -> Result<String, KernelError> {
        if let Some(key) = module.key.get() {
            return Ok(key.clone());
        }
        let hashes = self.hashes.get_or_init(|| {
            let inputs: BTreeSet<&PathBuf> = self.modules.iter().flat_map(|m| &m.inputs).collect();
            inputs
                .into_iter()
                .filter_map(|p| Some((p.clone(), file_hash(p)?)))
                .collect()
        });
        let key = self.key_of(module, |p| hashes.get(p).copied())?;
        Ok(module.key.get_or_init(|| key).clone())
    }

    /// [`Self::key`] from the sources as they are now.
    pub(super) fn key_now(&self, module: &ManifestModule) -> Result<String, KernelError> {
        self.key_of(module, file_hash)
    }

    fn key_of(
        &self,
        module: &ManifestModule,
        hash: impl Fn(&Path) -> Option<blake3::Hash>,
    ) -> Result<String, KernelError> {
        // An edit can drop an import and delete its file.
        let there: BTreeMap<PathBuf, blake3::Hash> = module
            .inputs
            .iter()
            .filter_map(|p| Some((p.clone(), hash(p)?)))
            .collect();
        let inputs: Vec<PathBuf> = there.keys().cloned().collect();
        module_key(self.recipe(module), module, &inputs, |p| {
            there.get(p).copied()
        })
        .ok_or_else(|| KernelError::Compile {
            module: module.name.clone(),
            message: format!("{} is under no shader root", module.kernel.display()),
        })
    }

    /// The index of `module`'s entry. A build can list a kernel both as its own and linked, and a
    /// later build than the program's may have generated other Rust.
    fn position(&self, module: &ShaderModule) -> Option<usize> {
        self.modules.iter().position(|m| {
            m.name == module.name && m.linked == module.linked && m.rust == module.rust
        })
    }

    /// The manifest that lists `module`, read once, and the index of its entry. A program
    /// moved from where it was built has none, and its code of `variant` is missing.
    pub(super) fn of(
        module: &'static ShaderModule,
        variant: Variant,
    ) -> Result<(Arc<Self>, usize), KernelError> {
        let manifest = code::manifest(module.manifest).map_err(|e| match e {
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
        let index = manifest
            .position(module)
            .ok_or_else(|| KernelError::Compile {
                module: module.name.to_owned(),
                message: format!(
                    "the build manifest {} lists no such module; rebuild",
                    module.manifest
                ),
            })?;
        Ok((manifest, index))
    }

    pub(super) fn recipe(&self, module: &ManifestModule) -> &Recipe {
        if module.linked {
            &self.linked_recipe
        } else {
            &self.recipe
        }
    }
}

/// A module of a [`Manifest`].
#[derive(Serialize, Deserialize)]
pub struct ManifestModule {
    pub(super) name: String,
    /// The kernel's module name as dependents import it.
    pub(super) module: String,
    #[serde(with = "super::paths::serde")]
    pub(super) kernel: PathBuf,
    /// Compiled with this build's linked types; goes into `KERNELS`.
    pub(super) linked: bool,
    /// [`rust_hash`] of the module, which every variant of its code has.
    pub(super) rust: u64,
    /// What [`Manifest::key`] gave.
    #[serde(skip)]
    key: OnceLock<String>,
    /// Every file compiling the module reads.
    #[serde(with = "super::paths::serde")]
    pub(super) inputs: Vec<PathBuf>,
    /// The generated link modules composed with the kernel.
    pub(super) links: Vec<LinkFile>,
}

impl ManifestModule {
    /// The module's name, as [`ShaderModule::name`].
    pub fn name(&self) -> &str {
        &self.name
    }

    /// A kernel compiled with the build's linked types, which its `KERNELS` holds.
    pub fn linked(&self) -> bool {
        self.linked
    }
}

/// How a build compiles its modules' code, but the variant.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct Recipe {
    /// The kernel session's options, without the debug info a variant adds.
    pub(super) options: Vec<String>,
    /// The Metal session's options when the MSL check runs.
    pub(super) metal: Option<Vec<String>>,
    /// The SDK whose Metal compiler also builds Metal libraries.
    pub(super) metal_sdk: Option<MetalSdk>,
    /// `options` hold `-fp-mode precise`, so Metal libraries keep all arithmetic as written.
    pub(super) fp_precise: bool,
    /// What the sessions read sources through.
    pub(super) mounts: Arc<Mounts>,
    /// The lints on code ([`Lint::on_code`]) the build turns off.
    pub(super) allowed: Vec<Lint>,
}

impl Recipe {
    /// The kernel session's options for `variant`.
    pub(super) fn options(&self, variant: Variant) -> Vec<String> {
        let mut options = self.options.clone();
        match variant.debug {
            DebugInfo::Off => {}
            DebugInfo::Lines => options.extend(["-g1".into(), "-debug-info-include-source".into()]),
            DebugInfo::Embedded => options.push("-g2".into()),
            DebugInfo::Separate => {
                options.extend(["-g2".into(), "-separate-debug-info".into()]);
            }
        }
        options
    }
}

/// An Apple SDK and the version its Metal compiler reports.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct MetalSdk {
    pub(super) name: String,
    pub(super) compiler: String,
}

/// A generated link module as the manifest lists it.
#[derive(Clone, Serialize, Deserialize)]
pub(super) struct LinkFile {
    pub(super) module: String,
    #[serde(with = "super::paths::serde")]
    pub(super) path: PathBuf,
    pub(super) point: LinkPoint,
    /// The linked types, each with its module's file and what it declares.
    #[serde(with = "super::paths::serde")]
    pub(super) types: Vec<(String, PathBuf, u32)>,
}

/// One module's interface as [`Interfaces`] keep it.
#[derive(Clone, Serialize, Deserialize)]
struct Record {
    key: String,
    #[serde(with = "super::paths::serde")]
    kernel: PathBuf,
    module: String,
    #[serde(with = "super::paths::serde")]
    inputs: Vec<PathBuf>,
    links: Vec<LinkFile>,
    model: Model,
    /// What the MSL check finds without code; empty when it passed or did not run.
    metal: Vec<String>,
}

/// The modules of one recipe.
struct Run {
    modules: BTreeMap<String, Record>,
    /// The names of those whose interfaces this run read; the others were up to date.
    compiled: Vec<String>,
}

/// `name` (`a/b`) as a module name under `prefix`: `<prefix>.a.b`.
fn qualified(prefix: Option<&str>, name: &str) -> String {
    let path = name.replace('/', ".");
    prefix.map_or_else(|| path.clone(), |p| format!("{p}.{path}"))
}

/// The name the entry point `entry` of the kernel module `module` has in the compiled code,
/// which profilers and capture tools show for it: `module` for `main`, else `<module>.<entry>`.
pub(super) fn entry_symbol(module: &str, entry: &str) -> String {
    if entry == "main" {
        module.to_owned()
    } else {
        format!("{module}.{entry}")
    }
}

/// The work of compiling one kernel file.
struct Job {
    name: String,
    /// The kernel's module name as dependents import it, `<prefix>.<path>`.
    module: String,
    path: PathBuf,
    /// Generated link modules composed with the kernel.
    links: Vec<LinkModule>,
}

/// The prefix of the variables that name a build script's manifests to tools reading cargo's
/// JSON messages, which list them as the script's `env`: one per [`Build::compile`] the script
/// runs.
pub const MANIFEST_VAR_PREFIX: &str = "ORR_KERNEL_MANIFEST_";

/// `0` in this leaves [`ShaderModule::key`] out of the generated Rust, which then changes only
/// with an interface: for a build system that compiles Rust again only when its files change.
/// Cargo compiles a crate again whenever its build script ran.
const KEYS_VAR: &str = "ORR_KERNEL_KEYS";

fn print_cargo<'a>(
    shader_dirs: &str,
    watched: &[PathBuf],
    modules: impl Iterator<Item = &'a Record>,
    link_points: &Path,
    types: Option<&Path>,
    manifest: &Path,
) {
    let mut lines: BTreeSet<PathBuf> = watched.iter().cloned().collect();
    for m in modules {
        lines.extend(m.inputs.iter().cloned());
    }
    #[allow(clippy::print_stdout)]
    {
        println!("cargo::metadata=shader_dirs={shader_dirs}");
        println!(
            "cargo::metadata=link_points={}",
            portable(link_points).display()
        );
        let path = portable(manifest);
        let path = path.to_string_lossy();
        let id = &blake3::hash(path.as_bytes()).to_hex()[..16];
        println!("cargo::rustc-env={MANIFEST_VAR_PREFIX}{id}={path}");
        if let Some(types) = types {
            println!("cargo::metadata=types={}", portable(types).display());
        }
        for l in lines {
            println!("cargo::rerun-if-changed={}", l.display());
        }
        for var in ["ORR_METAL_CHECK", "ORR_SHADER_TIMINGS", KEYS_VAR] {
            println!("cargo::rerun-if-env-changed={var}");
        }
    }
}

/// The generated module that holds the `[Host]` constants of `file`: its path under the crate's
/// own root, as its kernels are named, else its module name under the root it lies in.
fn const_module(own_root: Option<&Path>, roots: &[Root], file: &Path) -> Option<String> {
    let file = real(file);
    if let Some(parts) = own_root.and_then(|r| roots::module_parts(r, &file)) {
        return Some(parts.join("/"));
    }
    roots.iter().find_map(|r| match r.module_name(&file) {
        Some(name) => Some(name.replace('.', "/")),
        None if r.prefix.is_none() => roots::module_parts(&r.dir, &file).map(|p| p.join("/")),
        None => None,
    })
}

fn merge_shared(
    shared: &mut BTreeMap<String, (StructDef, String)>,
    name: &str,
    def: &StructDef,
    module: &str,
) -> Result<(), Error> {
    match shared.get_mut(name) {
        None => {
            shared.insert(name.to_owned(), (def.clone(), module.to_owned()));
        }
        Some((existing, first)) => {
            let same_fields = existing.fields == def.fields;
            let sizes_agree = match (existing.size, def.size) {
                (Some(a), Some(b)) => a == b,
                _ => true,
            };
            if !same_fields || !sizes_agree {
                return Err(Error::StructConflict {
                    name: name.to_owned(),
                    first: first.clone(),
                    second: module.to_owned(),
                });
            }
            existing.size = existing.size.or(def.size);
        }
    }
    Ok(())
}

/// Every `.slang` file under `root` that declares an entry point, by its path under the
/// root without extension.
fn find_kernels(root: &Path) -> Result<Vec<(String, PathBuf)>, Error> {
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = fs::read_dir(&dir).map_err(|source| Error::Io {
            path: dir.clone(),
            source,
        })?;
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.is_dir() {
                stack.push(path);
            } else if path.extension().is_some_and(|e| e == "slang") && !roots::is_form(&path) {
                let src = fs::read_to_string(&path).map_err(|source| Error::Io {
                    path: path.clone(),
                    source,
                })?;
                if src.contains("[shader(") {
                    let name = roots::module_parts(root, &path)
                        .expect("walked from root")
                        .join("/");
                    out.push((name, path));
                }
            }
        }
    }
    out.sort();
    Ok(out)
}

/// The key of `module` with `inputs`, each file's content hashed by `hash`
/// ([`ShaderModule::key`]). `None` when an input is missing or in no mounted directory.
pub(super) fn module_key(
    recipe: &Recipe,
    module: &ManifestModule,
    inputs: &[PathBuf],
    hash: impl Fn(&Path) -> Option<blake3::Hash>,
) -> Option<String> {
    let links: Vec<&str> = module.links.iter().map(|l| l.module.as_str()).collect();
    key(
        recipe,
        &module.kernel,
        &module.module,
        &links,
        module.rust,
        inputs,
        hash,
    )
}

/// The hash of the file at `path` as it is now.
pub(super) fn file_hash(path: &Path) -> Option<blake3::Hash> {
    fs::read(path).ok().map(|bytes| blake3::hash(&bytes))
}

/// Names a module's code by everything compiling it reads: the compiler, the recipe, the
/// kernel, its links, `rust` ([`rust_hash`]) and, by virtual path, each file of `inputs` as
/// `hash` gives its content. With `rust` in it, a program finds no code of sources that its own
/// Rust no longer agrees with.
fn key(
    recipe: &Recipe,
    kernel: &Path,
    module: &str,
    links: &[&str],
    rust: u64,
    inputs: &[PathBuf],
    hash: impl Fn(&Path) -> Option<blake3::Hash>,
) -> Option<String> {
    let mut h = kernel_hasher(recipe, kernel, module, links)?;
    part(&mut h, &rust.to_le_bytes());
    part(&mut h, b"inputs");
    // In the order of the virtual paths: a program may find the files in other directories than
    // the build did, where their own paths sort differently.
    let inputs: BTreeMap<String, blake3::Hash> = inputs
        .iter()
        .map(|input| Some((recipe.mounts.virtual_path(input)?, hash(input)?)))
        .collect::<Option<_>>()?;
    for (path, hash) in &inputs {
        part(&mut h, path.as_bytes());
        part(&mut h, hash.as_bytes());
    }
    Some(h.finalize().to_hex().to_string())
}

/// Of what [`key`] hashes, all but the inputs.
fn kernel_hasher(
    recipe: &Recipe,
    kernel: &Path,
    module: &str,
    links: &[&str],
) -> Option<blake3::Hasher> {
    let mut h = blake3::Hasher::new();
    let mut part = |bytes: &[u8]| part(&mut h, bytes);
    part(TOOL.as_bytes());
    part(SLANG_VERSION.as_bytes());
    for o in &recipe.options {
        part(o.as_bytes());
    }
    if let Some(metal) = &recipe.metal {
        part(b"+metal");
        for o in metal {
            part(o.as_bytes());
        }
    }
    if let Some(sdk) = &recipe.metal_sdk {
        part(b"+metallib");
        part(sdk.name.as_bytes());
        part(sdk.compiler.as_bytes());
    }
    for lint in &recipe.allowed {
        part(format!("-{lint:?}").as_bytes());
    }
    // Prefixed mounts are in no option, and an import's file depends on them. Paths are
    // virtual, so a key does not depend on where the sources are.
    for at in recipe.mounts.layout() {
        part(at.as_bytes());
    }
    part(recipe.mounts.virtual_path(kernel)?.as_bytes());
    part(module.as_bytes());
    for l in links {
        part(l.as_bytes());
    }
    Some(h)
}

/// Names what reading the interface of `job`'s kernel gives, by everything it `reads`.
fn record_key(
    recipe: &Recipe,
    job: &Job,
    sources: &Sources,
    reads: &Closures,
) -> Option<blake3::Hash> {
    let links: Vec<&str> = job.links.iter().map(|l| l.module.as_str()).collect();
    let mut h = kernel_hasher(recipe, &job.path, &job.module, &links)?;
    // What the record says of the links that is not in their text.
    for l in &job.links {
        part(&mut h, l.point.label().as_bytes());
        for (ty, file, declares) in &l.types {
            part(&mut h, ty.as_bytes());
            part(&mut h, recipe.mounts.virtual_path(file)?.as_bytes());
            part(&mut h, &declares.to_le_bytes());
        }
    }
    for (target, closure) in reads.all() {
        part(&mut h, target.extension().as_bytes());
        sources.hash(target, closure, &mut h)?;
    }
    Some(h.finalize())
}

/// A kernel whose interface is to be read, what that reads, and the name of its entry.
type Todo = (Job, Closures, Option<blake3::Hash>);

/// Reads the interfaces of `jobs` in parallel.
fn read_all(
    lib: &Arc<Library>,
    kept: &Kept<'_>,
    jobs: Vec<Todo>,
) -> Result<BTreeMap<String, Record>, Error> {
    let max = jobs.len();
    if max == 0 {
        return Ok(BTreeMap::new());
    }
    let queue = Mutex::new(jobs);
    let results = Mutex::new(Vec::new());
    let work = || {
        let mut sessions = None;
        loop {
            let Some((job, reads, key)) = queue.lock().expect("queue").pop() else {
                break;
            };
            let result = read_one(lib, &mut sessions, kept, &job, &reads);
            // What Slang says of a Metal form names this checkout's files.
            if let Ok(record) = &result
                && record.metal.is_empty()
                && let Some(key) = key
                && let Some(sessions) = &sessions
                && kept.covers(&job.name, &reads, &sessions.all(), &record.inputs)
            {
                kept.interfaces.put(&kept.recipe.mounts, &key, record, &[]);
            }
            results.lock().expect("results").push((job.name, result));
        }
    };
    thread::scope(|scope| match parallelism() {
        Parallelism::Threads(n) => {
            for _ in 1..n.min(max) {
                scope.spawn(work);
            }
            work();
        }
        Parallelism::Jobserver(client) => spawn_with_tokens(scope, client, max, work),
    });
    let mut out = BTreeMap::new();
    let mut results = results.into_inner().expect("results");
    results.sort_by(|a, b| a.0.cmp(&b.0));
    for (name, result) in results {
        out.insert(name, result?);
    }
    Ok(out)
}

/// Runs `tasks` at once, as many as cargo's jobserver allows, and returns their results in
/// order. Each task holds one of cargo's job tokens, so the [`Build::compile`] calls in them
/// keep their modules within cargo's `-j` limit together, as one call does alone. Without a
/// jobserver they run one at a time.
pub fn concurrently<T: Send>(tasks: Vec<impl FnOnce() -> T + Send>) -> Vec<T> {
    let Parallelism::Jobserver(client) = parallelism() else {
        // Each task's compiles take every thread there is, so the tasks run one at a time.
        return tasks.into_iter().map(|task| task()).collect();
    };
    let max = tasks.len();
    let queue = Mutex::new(tasks.into_iter().enumerate().collect::<Vec<_>>());
    let results = Mutex::new(Vec::with_capacity(max));
    let work = || {
        loop {
            let Some((i, task)) = queue.lock().expect("queue").pop() else {
                break;
            };
            let result = task();
            results.lock().expect("results").push((i, result));
        }
    };
    thread::scope(|scope| spawn_with_tokens(scope, client, max, work));
    let mut results = results.into_inner().expect("results");
    results.sort_by_key(|(i, _)| *i);
    results.into_iter().map(|(_, result)| result).collect()
}

enum Parallelism {
    Threads(usize),
    /// Cargo's jobserver, so the modules of every build script share cargo's `-j` limit.
    Jobserver(Client),
}

/// In a build script (cargo sets `NUM_JOBS` only there), cargo's jobserver or else
/// `NUM_JOBS` threads; elsewhere one thread per core.
fn parallelism() -> Parallelism {
    let Ok(jobs) = env::var("NUM_JOBS") else {
        return Parallelism::Threads(thread::available_parallelism().map_or(1, NonZero::get));
    };
    // SAFETY: `from_env` duplicates the descriptors (or opens the fifo or semaphore) named in
    // CARGO_MAKEFLAGS, which this process leaves as cargo passed them.
    match unsafe { Client::from_env() } {
        Some(client) => Parallelism::Jobserver(client),
        None => Parallelism::Threads(jobs.parse().map_or(1, NonZero::<usize>::get)),
    }
}

/// Runs `work` on up to `max` threads: one on the caller's token, the build script's implicit
/// one or a [`concurrently`] task's, and one more for each token cargo hands out before the
/// jobs run out.
fn spawn_with_tokens<'scope>(
    scope: &'scope thread::Scope<'scope, '_>,
    client: Client,
    max: usize,
    work: impl FnOnce() + Copy + Send + 'scope,
) {
    let (tx, rx) = mpsc::channel();
    let spawn = |token: Option<Acquired>| {
        // Tells the dispatcher that a worker found the queue empty, also when it panics.
        let done = DropGuard::new(tx.clone(), |tx: mpsc::Sender<Option<Acquired>>| {
            let _ = tx.send(None);
        });
        scope.spawn(move || {
            let _done = done;
            let _token = token;
            work();
        });
    };
    spawn(None);
    let tokens = tx.clone();
    let Ok(helper) = client.into_helper_thread(move |token| {
        if let Ok(token) = token {
            let _ = tokens.send(Some(token));
        }
    }) else {
        return;
    };
    for _ in 1..max {
        helper.request_token();
    }
    while let Ok(Some(token)) = rx.recv() {
        spawn(Some(token));
    }
}

fn read_one(
    lib: &Arc<Library>,
    slot: &mut Option<Sessions>,
    kept: &Kept<'_>,
    job: &Job,
    reads: &Closures,
) -> Result<Record, Error> {
    let recipe = kept.recipe;
    let (name, path) = (job.name.as_str(), job.path.as_path());
    let slang_err = |message: String| Error::Slang {
        module: name.to_owned(),
        message,
    };
    let open = |global: &GlobalSession| {
        Sessions::new(global, recipe, Variant::PLAIN, &kept.sources.reads).map_err(slang_err)
    };
    let sessions = match slot {
        Some(sessions) => sessions,
        None => slot.insert(open(&GlobalSession::new(lib).map_err(slang_err)?)?),
    };
    let source = sessions.reads().text(path).map_err(slang_err)?;
    let unit = Unit {
        name,
        module: &job.module,
        path,
        source: &source,
        links: &job.links,
    };
    let started = Instant::now();
    let mut read = code::interface(sessions, &unit, kept, reads);
    let failed = read.as_ref().map_or(true, |(.., metal)| !metal.is_empty());
    if failed && sessions.serialized() {
        // Slang can't say where in a module that came serialized a declaration stands, which its
        // errors do.
        *sessions = open(sessions.global())?;
        read = code::interface(sessions, &unit, kept, &Closures::default());
    }
    let (model, inputs, metal) = read?;
    let links: Vec<&str> = job.links.iter().map(|l| l.module.as_str()).collect();
    let reads = kept.sources.reads.lock().expect("reads");
    let rust = rust_hash(&model);
    let key = key(recipe, path, &job.module, &links, rust, &inputs, |p| {
        reads.hash(p)
    })
    .ok_or_else(|| slang_err("an input is under no mount, or no session read it".into()))?;
    if env::var_os("ORR_SHADER_TIMINGS").is_some() {
        #[allow(clippy::print_stdout)]
        {
            println!(
                "cargo::warning=orr_shaders: {name} interface {:.2} s, {} links",
                started.elapsed().as_secs_f64(),
                job.links.len()
            );
        }
    }
    Ok(Record {
        key,
        kernel: path.to_path_buf(),
        module: job.module.clone(),
        inputs,
        links: job
            .links
            .iter()
            .map(|l| LinkFile {
                module: l.module.clone(),
                path: l.path.clone(),
                point: l.point,
                types: l.types.clone(),
            })
            .collect(),
        model,
        metal,
    })
}

/// The interface of a module's entry points: the root's layout, through pointees, the
/// specialization constants' ids and types, and each entry's shader record size. Names do not
/// count.
pub(super) fn interface_hash(model: &Model) -> u64 {
    hash64(interface_text(model, false).as_bytes())
}

/// Everything of a module that the Rust generated for it has to agree with: its interface with
/// the names of the root's fields and the constants, the `[Host]` constants' values, and the
/// entry points' names, stages and workgroup sizes.
pub(super) fn rust_hash(model: &Model) -> u64 {
    let mut text = interface_text(model, true);
    for s in &model.spec {
        text.push_str(&format!("|{}={}", s.name, s.default));
    }
    let entries = model
        .entries
        .iter()
        .map(|e| format!("|{} {:?} {:?}", e.name, e.stage, e.workgroup));
    let consts = model
        .consts
        .iter()
        .map(|c| format!("|{} {:?} {}", c.name, c.scalar, c.value));
    let mut rest: Vec<String> = entries.chain(consts).collect();
    // A file two kernels include gives its constants once for each the session loaded.
    rest.sort();
    rest.dedup();
    text.extend(rest);
    hash64(text.as_bytes())
}

fn interface_text(model: &Model, names: bool) -> String {
    fn walk(ty: &Ty, model: &Model, names: bool, seen: &mut Vec<String>, out: &mut String) {
        match ty {
            Ty::Struct(name) => {
                if let Some(i) = seen.iter().position(|s| s == name) {
                    out.push_str(&format!("^{i}"));
                    return;
                }
                seen.push(name.clone());
                let def = &model.structs[name];
                out.push_str(&format!("{{{:?}", def.size));
                for f in &def.fields {
                    if names {
                        out.push_str(&f.name);
                    }
                    out.push_str(&format!("@{}:", f.offset));
                    walk(&f.ty, model, names, seen, out);
                }
                out.push('}');
            }
            Ty::Pointer(p) => {
                out.push('*');
                walk(p, model, names, seen, out);
            }
            Ty::Array {
                element,
                len,
                stride,
            } => {
                out.push_str(&format!("[{len};{stride}]"));
                walk(element, model, names, seen, out);
            }
            other => out.push_str(&format!("{other:?}")),
        }
    }
    let mut text = format!("inline {}|", model.inline_root);
    if let Some(root) = &model.root {
        let root = Ty::Struct(root.clone());
        walk(&root, model, names, &mut Vec::new(), &mut text);
    }
    for s in &model.spec {
        text.push_str(&format!("|{}:{:?}", s.id, s.scalar));
    }
    for e in model.entries.iter().filter(|e| e.record_bytes > 0) {
        text.push_str(&format!("|record {}", e.record_bytes));
    }
    text
}

pub(super) fn hash64(bytes: &[u8]) -> u64 {
    let h = blake3::hash(bytes);
    u64::from_le_bytes(h.as_bytes()[..8].try_into().expect("8 bytes"))
}

/// `dir`, else `OUT_DIR`: the build's output directory, created: sessions mount it.
pub(super) fn out_dir(dir: Option<&Path>) -> Result<PathBuf, Error> {
    let dir = match dir {
        Some(d) => d.to_path_buf(),
        None => env::var_os("OUT_DIR")
            .map(PathBuf::from)
            .ok_or(Error::NoOutDir)?,
    };
    fs::create_dir_all(&dir).map_err(|source| Error::Io {
        path: dir.clone(),
        source,
    })?;
    canonical(&dir)
}

pub(super) fn write(path: &Path, bytes: &[u8]) -> Result<(), Error> {
    let io = |source| Error::Io {
        path: path.to_path_buf(),
        source,
    };
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io)?;
    }
    if fs::read(path).is_ok_and(|old| old == bytes) {
        return Ok(());
    }
    fs::write(path, bytes).map_err(io)
}

pub(super) fn canonical(path: &Path) -> Result<PathBuf, Error> {
    let real = real(path);
    match fs::metadata(&real) {
        Ok(_) => Ok(real),
        Err(source) => Err(Error::Io { path: real, source }),
    }
}

/// A `types.json`: Slang struct name to Rust path.
fn read_types(path: &Path) -> Result<BTreeMap<String, String>, Error> {
    serde_json::from_str(&read(path)?).map_err(|e| Error::Manifest {
        path: path.to_path_buf(),
        message: format!("not a types file: {e}"),
    })
}

fn write_types(path: &Path, types: &BTreeMap<String, String>) -> Result<(), Error> {
    write(
        path,
        serde_json::to_string_pretty(types)
            .expect("types serialize")
            .as_bytes(),
    )
}

/// Publishes the union of what the direct dependencies with the `links` values `deps` publish,
/// for a crate that re-exports them, so its dependents read one dependency. Each `(from, to)`
/// of `moved` rewrites a type's Rust path under `from` (`::dep`) to `to` (`::my_crate::dep`).
pub fn publish_union(deps: &[&str], moved: &[(&str, &str)]) -> Result<(), Error> {
    let mut roots: Vec<Root> = Vec::new();
    let mut points = Vec::new();
    let mut types = BTreeMap::new();
    for &dep in deps {
        for root in roots::parse_list(&required(dep, "SHADER_DIRS")?) {
            if !roots.contains(&root) {
                roots.push(root);
            }
        }
        points.push(required(dep, "LINK_POINTS")?);
        let list = required(dep, "TYPES")?;
        for path in list.split(';').filter(|s| !s.is_empty()).map(Path::new) {
            for (slang, rust) in read_types(path)? {
                let rust = moved
                    .iter()
                    .find_map(|(from, to)| {
                        let rest = rust.strip_prefix(from.trim_end_matches("::"))?;
                        rest.starts_with("::")
                            .then(|| format!("{}{rest}", to.trim_end_matches("::")))
                    })
                    .unwrap_or(rust);
                types.insert(slang, rust);
            }
            #[allow(clippy::print_stdout)]
            {
                println!("cargo::rerun-if-changed={}", path.display());
            }
        }
    }
    let path = out_dir(None)?.join("types.json");
    write_types(&path, &types)?;
    #[allow(clippy::print_stdout)]
    {
        println!("cargo::metadata=shader_dirs={}", roots::format_list(&roots));
        println!("cargo::metadata=link_points={}", points.join(";"));
        println!("cargo::metadata=types={}", portable(&path).display());
    }
    Ok(())
}

pub(super) fn read(path: &Path) -> Result<String, Error> {
    fs::read_to_string(real(path)).map_err(|source| Error::Io {
        path: path.to_path_buf(),
        source,
    })
}

/// What of the options of `recipe`'s sessions for `target` says how they parse a module: all but
/// the search paths, which only find its imports.
pub(super) fn module_options(recipe: &Recipe, target: Target) -> Vec<&str> {
    let options = match target {
        Target::Metal => recipe.metal.as_deref().unwrap_or_default(),
        _ => &recipe.options,
    };
    let mut out = Vec::new();
    let mut options = options.iter();
    while let Some(option) = options.next() {
        if option == "-I" {
            options.next();
        } else {
            out.push(option.as_str());
        }
    }
    out
}

/// The options every session that reads through `mounts` parses with.
pub(super) fn options(mounts: &Mounts) -> Vec<String> {
    let mut options: Vec<String> = SLANGC_OPTIONS.iter().map(|s| (*s).to_owned()).collect();
    for path in mounts.search_paths() {
        options.extend(["-I".to_owned(), path]);
    }
    options
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program that finds a kernel's sources in other directories than its build did, where
    /// they sort differently, looks for its code by the build's key.
    #[test]
    fn a_key_is_the_same_wherever_the_sources_are() {
        let keys = [["a", "b"], ["b", "a"]].map(|names| {
            let [lib, own] = names.map(|name| env::temp_dir().join(name));
            let mounts = Mounts::new(&[], &[("lib", &lib), ("own", &own)]).unwrap();
            let recipe = Recipe {
                options: Vec::new(),
                metal: None,
                metal_sdk: None,
                fp_precise: false,
                mounts: Arc::new(mounts),
                allowed: Vec::new(),
            };
            let kernel = own.join("kernel.slang");
            let mut inputs = vec![lib.join("used.slang"), kernel.clone()];
            inputs.sort();
            let hash = |p: &Path| Some(blake3::hash(p.file_name()?.as_encoded_bytes()));
            key(&recipe, &kernel, "kernel", &[], 0, &inputs, hash).unwrap()
        });
        assert_eq!(keys[0], keys[1]);
    }
}
