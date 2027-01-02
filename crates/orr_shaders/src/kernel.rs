//! A module's code. It is named by content: [`ShaderModule::key`] hashes everything compiling the
//! module reads. Each [`Variant`] of the code is found by that key and the variant in the stores [`add_store`] adds, else in the kernel store ([`kernel_store`]) if the
//! program names one, else compiled from the module's sources (with the `build` feature) into
//! that store, or only into memory where there is none.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::ffi::CStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::ShaderModule;
use crate::store::{self, Entry, Key};

// `DEFAULT_DEBUG` and `DEFAULT_ASSERTS`, from the profile build.rs ran in.
include!(concat!(env!("OUT_DIR"), "/defaults.rs"));

/// How much debug info a module's SPIR-V carries, and where.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DebugInfo {
    /// No debug info.
    Off,
    /// Line tables (`-g1`) and the source text (`OpSource`), which a profiler maps samples to
    /// source lines with; no variables, types or scopes. Slang optimizes less around the line
    /// instructions and keeps some locals in memory, so the code differs slightly from an
    /// [`Self::Off`] variant's.
    Lines,
    /// In the SPIR-V (`-g2`). The code differs from an [`Self::Off`] variant's, as with
    /// [`Self::Lines`].
    Embedded,
    /// Apart from it (`-g2 -separate-debug-info`), in [`Code::debug`]: the module is stripped but
    /// keeps its `DebugBuildIdentifier`, the form Aftermath maps crash dumps through. The code
    /// differs from an [`Self::Off`] variant's, as with [`Self::Lines`].
    Separate,
}

impl DebugInfo {
    /// `off`, `lines`, `embedded` or `separate`.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "off" => Self::Off,
            "lines" => Self::Lines,
            "embedded" => Self::Embedded,
            "separate" => Self::Separate,
            _ => return None,
        })
    }

    /// The name [`Self::parse`] takes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Lines => "lines",
            Self::Embedded => "embedded",
            Self::Separate => "separate",
        }
    }
}

/// What a module's code is compiled with besides its sources. Every variant of a module has the
/// module's entry points and interface.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct Variant {
    /// Links `orr_shaders.features`' `MICROMAPS = true`, so
    /// `RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE` reaches the rays, and declares the micromap
    /// execution mode on every entry point that reaches a ray query. Pipelines from code that
    /// uses either need a device with micromaps. Without, alpha-tested geometry is tested in the
    /// candidate loop. Metal code reads what micromaps there are in either variant.
    pub micromaps: bool,
    /// Links `orr_shaders.features`' `COOPERATIVE_VECTORS = true`, so kernels that sample
    /// materials decode neural texture sets with cooperative vectors, which pipelines from them
    /// need. Metal code has none.
    pub cooperative_vectors: bool,
    /// Links `orr_shaders.features`' `COOPERATIVE_VECTOR_TRAINING = true`, so networks that learn
    /// while frames render run and learn with cooperative vectors, which pipelines from them need
    /// `cooperativeVectorTraining` for. Without, they run on plain math, or on Metal's matrix unit.
    pub cooperative_vector_training: bool,
    /// Links `orr_shaders.features`' `CLUSTER_STRUCTURES = true`, so traces read the clusters of
    /// the device's own cluster acceleration structures, which pipelines from them need. Without,
    /// they find them through the tables orr_gpu keeps beside plain structures, and ray tracing
    /// pipelines take no hit objects, which the devices with the structures have. Metal code finds
    /// them in the data of its triangles in either variant.
    pub cluster_structures: bool,
    /// Links `orr_shaders.features`' `FLOAT_ATOMIC_ADD = true`, so `atomic_add_f32` is one atomic,
    /// and pipelines from code that calls it need a device with `shaderBufferFloat32AtomicAdd`.
    /// Without, it exchanges the sum in until no other thread came between. Metal code has the
    /// atomic in either variant.
    pub float_atomic_add: bool,
    /// Links `orr_shaders.debug`'s `ASSERTS = true`, so `orr_assert` and checks such as
    /// `Tlas.get()` on address 0 abort. Pipelines from code that aborts need a device with
    /// `shaderAbort`.
    pub asserts: bool,
    /// The debug info the code carries.
    pub debug: DebugInfo,
}

impl Variant {
    /// Code with nothing a device must support and no debug info. Every variant has its
    /// interface, which build scripts read with this one.
    pub const PLAIN: Self = Self {
        micromaps: false,
        cooperative_vectors: false,
        cooperative_vector_training: false,
        cluster_structures: false,
        float_atomic_add: false,
        asserts: false,
        debug: DebugInfo::Off,
    };

    /// What the process asks for before a device leaves out what it lacks: micromaps, cooperative
    /// vectors, cluster structures and atomic float adds, asserts unless the profile is `release`,
    /// and line tables when the Rust code has debug info, as in dev builds and the workspace's
    /// `profiling` profile. `ORR_SHADER_OMM`, `ORR_SHADER_NEURAL`, `ORR_SHADER_CLUSTERS`,
    /// `ORR_SHADER_FLOAT_ADD` and `ORR_SHADER_ASSERTS` (`0` or `1`) and `ORR_SHADER_DEBUG_INFO`
    /// (`off`, `lines`, `embedded` or `separate`) override them.
    pub fn requested() -> Result<Self, KernelError> {
        let flag = |var: &str, default: bool| match std::env::var(var).as_deref() {
            Err(_) => Ok(default),
            Ok("1") => Ok(true),
            Ok("0") => Ok(false),
            Ok(other) => Err(KernelError::Variable {
                var: var.to_owned(),
                value: other.to_owned(),
            }),
        };
        let debug_var = std::env::var("ORR_SHADER_DEBUG_INFO").ok();
        let debug = debug_var.as_deref().unwrap_or(DEFAULT_DEBUG);
        let neural = flag("ORR_SHADER_NEURAL", true)?;
        Ok(Self {
            micromaps: flag("ORR_SHADER_OMM", true)?,
            cooperative_vectors: neural,
            cooperative_vector_training: neural,
            cluster_structures: flag("ORR_SHADER_CLUSTERS", true)?,
            float_atomic_add: flag("ORR_SHADER_FLOAT_ADD", true)?,
            asserts: flag("ORR_SHADER_ASSERTS", DEFAULT_ASSERTS)?,
            debug: DebugInfo::parse(debug).ok_or_else(|| KernelError::Variable {
                var: "ORR_SHADER_DEBUG_INFO".to_owned(),
                value: debug.to_owned(),
            })?,
        })
    }

    /// This variant on a device that has only the features `device` has: the others left out.
    /// `device`'s debug info says nothing.
    pub fn narrowed(self, device: Self) -> Self {
        Self {
            micromaps: self.micromaps && device.micromaps,
            cooperative_vectors: self.cooperative_vectors && device.cooperative_vectors,
            cooperative_vector_training: self.cooperative_vector_training
                && device.cooperative_vector_training,
            cluster_structures: self.cluster_structures && device.cluster_structures,
            float_atomic_add: self.float_atomic_add && device.float_atomic_add,
            asserts: self.asserts && device.asserts,
            debug: self.debug,
        }
    }

    /// This variant on a Metal device, whose backend emulates micromaps. Metal has no cooperative
    /// vectors, cluster structures or shader aborts.
    pub fn on_metal(self) -> Self {
        self.narrowed(Self {
            micromaps: true,
            ..Self::PLAIN
        })
    }

    /// The variant's part of a variant key.
    pub(crate) fn tag(self) -> [u8; 7] {
        [
            u8::from(self.micromaps),
            u8::from(self.cooperative_vectors),
            u8::from(self.cooperative_vector_training),
            u8::from(self.cluster_structures),
            u8::from(self.float_atomic_add),
            u8::from(self.asserts),
            self.debug as u8,
        ]
    }

    /// The key of this variant of the module whose key is `module_key`.
    pub fn key(self, module_key: &str) -> [u8; 32] {
        let mut h = blake3::Hasher::new();
        h.update(module_key.as_bytes());
        h.update(&[0]);
        h.update(&self.tag());
        *h.finalize().as_bytes()
    }
}

impl fmt::Display for Variant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let on = |b: bool| if b { "on" } else { "off" };
        write!(
            f,
            "micromaps {}, cooperative vectors {}, training them {}, cluster structures {}, atomic float adds {}, asserts {}, debug info {}",
            on(self.micromaps),
            on(self.cooperative_vectors),
            on(self.cooperative_vector_training),
            on(self.cluster_structures),
            on(self.float_atomic_add),
            on(self.asserts),
            self.debug.name()
        )
    }
}

/// What a ray tracing entry runs of its pipeline's other stages, as the compute form of its code
/// says (`orr_shaders.pipeline` on Metal): every call, trace and invoke the code holds, also one
/// no launch reaches. An any-hit or intersection entry runs none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageCalls {
    /// The callable records it calls, by index and in order; `None` where the code writes an
    /// index as no literal, so it may call any.
    pub callables: Option<Vec<u32>>,
    /// It traces rays, which run intersection and any-hit stages.
    pub traces: bool,
    /// It runs closest-hit and miss stages, by invoking what a trace found or by a trace that
    /// runs them itself.
    pub invokes: bool,
}

/// One variant of a module's code.
#[derive(Clone, Debug)]
pub struct Code {
    /// The SPIR-V words. Empty in [`ShaderModule::code`] on Apple targets, where pipelines take
    /// the Metal libraries, if a kernel store holds them: [`ShaderModule::whole_code`] has them.
    pub spirv: Box<[u32]>,
    /// The separated debug info of [`Self::spirv`] ([`DebugInfo::Separate`]); empty otherwise, and
    /// where that is.
    pub debug: Box<[u32]>,
    /// The Metal library of the compute, task and mesh entries; empty unless the module's build
    /// makes Metal libraries (for Apple targets with the MSL check on).
    pub metallib: Box<[u8]>,
    /// The Metal library of the pixel entries, which Metal needs apart from the others.
    pub metallib_fragment: Box<[u8]>,
    /// The Metal library of the ray tracing stages but the raygens: their `[[visible]]` and
    /// intersection functions, apart from the launch kernels in [`Self::metallib`].
    pub metallib_stages: Box<[u8]>,
    /// Each entry's function in the Metal libraries, by entry name: [`EntryPoint::spirv_name`]
    /// with `_` for `.`, which Slang may rename further (with a `_0` suffix). A raygen's is its
    /// launch kernel's, in [`Self::metallib`]; another ray tracing stage's is its function in
    /// [`Self::metallib_stages`]: `[[visible]]` for a closest-hit, miss or callable, a triangle
    /// intersection function for an any-hit, and for an intersection a bounding-box one,
    /// beside which `<function>__<any-hit entry>` runs an any-hit of the module that takes no
    /// triangle attributes on its report. Empty without libraries.
    ///
    /// [`EntryPoint::spirv_name`]: crate::EntryPoint::spirv_name
    pub metal_names: BTreeMap<String, String>,
    /// What each ray tracing entry with a Metal function runs of its pipeline's other stages, by
    /// entry name.
    pub stage_calls: BTreeMap<String, StageCalls>,
    /// The code declares a micromap capability, for the ray flag or the execution mode, so its
    /// pipelines need a device with micromaps.
    pub omm: bool,
    /// Names the code: the first 8 bytes of its variant key.
    pub id: u64,
}

impl Code {
    /// What the Metal function of the entry named `entry` runs of its pipeline's other stages.
    pub fn stage_calls(&self, entry: &CStr) -> Option<&StageCalls> {
        self.stage_calls.get(entry.to_str().ok()?)
    }

    /// The Metal function of the entry named `entry`.
    pub fn metal_name(&self, entry: &CStr) -> Option<&str> {
        self.metal_names
            .get(entry.to_str().ok()?)
            .map(String::as_str)
    }

    /// Whether pipelines take the Metal libraries and nothing else of the code.
    pub(crate) fn runs_libraries(&self) -> bool {
        let libraries = [
            &self.metallib,
            &self.metallib_fragment,
            &self.metallib_stages,
        ];
        cfg!(target_vendor = "apple") && libraries.iter().any(|l| !l.is_empty())
    }

    /// The code as a process keeps it where a kernel store holds all of it: what pipelines take.
    pub(crate) fn kept(self) -> Self {
        if !self.runs_libraries() {
            return self;
        }
        Self {
            spirv: Box::new([]),
            debug: Box::new([]),
            ..self
        }
    }
}

/// Why a module's code is not to be had.
#[derive(Clone, Debug)]
pub enum KernelError {
    /// No store has the variant, and the process cannot compile it.
    Missing {
        /// The module's name.
        module: String,
        /// The variant asked for.
        variant: Variant,
    },
    /// A store entry, its lock or the build manifest could not be read or written, or an entry
    /// that cannot be replaced is damaged.
    Io {
        /// The file.
        path: PathBuf,
        /// What failed.
        message: String,
    },
    /// Compiling the variant failed, it broke a lint, or its sources take a rebuild.
    Compile {
        /// The module's name.
        module: String,
        /// What failed.
        message: String,
    },
    /// An `ORR_SHADER_*` variable holds a value it does not take.
    Variable {
        /// The variable's name.
        var: String,
        /// The value it holds.
        value: String,
    },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { module, variant } => write!(
                f,
                "kernel {module} ({variant}) is in no kernel store, and this process does not compile kernels: add a store that holds it (`orr_shaders::add_store`), or build with orr_gpu's compile-kernels feature on the machine that built this program"
            ),
            Self::Io { path, message } => write!(f, "{}: {message}", path.display()),
            Self::Compile { module, message } => write!(f, "kernel {module}: {message}"),
            Self::Variable { var, value } => {
                write!(f, "{var} is {value:?}, which it does not take")
            }
        }
    }
}

impl std::error::Error for KernelError {}

type Slot = Arc<OnceLock<Result<&'static Code, KernelError>>>;

/// Every variant this process has asked for, by variant key.
static CODE: Mutex<Option<HashMap<Key, Slot>>> = Mutex::new(None);

/// The stores [`add_store`] adds, searched in order.
static STORES: RwLock<Vec<PathBuf>> = RwLock::new(Vec::new());

/// Searches the store in `dir` for code before the kernel store, and never writes to it: code
/// a program ships with, which `xtask kernels --store` compiles.
pub fn add_store(dir: &Path) {
    STORES.write().expect("stores").push(dir.to_path_buf());
}

/// The directory [`set_kernel_store`] names.
static KERNEL_STORE: RwLock<Option<PathBuf>> = RwLock::new(None);

/// Names the kernel store: the directory code a process compiles is kept in, and read from after
/// the stores [`add_store`] adds. `ORR_KERNEL_STORE` takes its place when set. Without either,
/// code compiles in memory and nothing is kept. Call it before the first [`ShaderModule::code`].
/// A build script given `ORR_KERNEL_STORE` keeps there what it reads of its kernels too, for the
/// builds of every checkout.
pub fn set_kernel_store(dir: &Path) {
    *KERNEL_STORE.write().expect("kernel store") = Some(dir.to_path_buf());
}

/// The kernel store: `ORR_KERNEL_STORE`, else what [`set_kernel_store`] named, else none.
pub fn kernel_store() -> Option<PathBuf> {
    std::env::var_os("ORR_KERNEL_STORE")
        .filter(|dir| !dir.is_empty())
        .map(PathBuf::from)
        .or_else(|| KERNEL_STORE.read().expect("kernel store").clone())
}

/// Marks the entry at `path`, which code was just read from, as used, for [`trim_kernel_store`].
fn mark_used(path: &Path) {
    // A failure, as when another process replaced the entry meanwhile, only leaves the entry
    // looking older to a trim.
    let _ = crate::lru::mark_used(path);
}

/// Removes the entries of the kernel store at `dir` that nothing has read or written for longer
/// than `max_age`, then those used longest ago until the rest hold at most `max_bytes`. A missing
/// `dir` is an empty store. A file the OS won't remove, as Windows won't one another process
/// holds open, stays; one removed while another process uses the store only compiles again there.
pub fn trim_kernel_store(
    dir: &Path,
    max_age: std::time::Duration,
    max_bytes: u64,
) -> Result<(), KernelError> {
    let files = store::files(dir).map_err(|e| KernelError::Io {
        path: dir.to_path_buf(),
        message: e.to_string(),
    })?;
    crate::lru::trim(files, max_age, max_bytes);
    Ok(())
}

impl ShaderModule {
    /// The module's code of `variant`, from a store or a compile. Blocking; a compile takes
    /// seconds to minutes.
    pub fn code(&'static self, variant: Variant) -> Result<&'static Code, KernelError> {
        self.code_of(variant, &self.variant_key(variant)?)
    }

    /// [`Self::code`] with its [`Code::spirv`], which is read again from the kernel store where
    /// the process keeps none.
    pub fn whole_code(&'static self, variant: Variant) -> Result<Cow<'static, Code>, KernelError> {
        let code = self.code(variant)?;
        if code.spirv.is_empty() {
            let (whole, _) = find(self, variant, &self.variant_key(variant)?)?;
            Ok(Cow::Owned(whole))
        } else {
            Ok(Cow::Borrowed(code))
        }
    }

    /// [`Self::code`] where it takes no compile: this process has it, or a store does.
    pub fn stored_code(
        &'static self,
        variant: Variant,
    ) -> Result<Option<&'static Code>, KernelError> {
        let key = self.variant_key(variant)?;
        let slot = slot(&key);
        if slot.get().is_none() {
            let code = match in_stores(&key)? {
                None => edited_in_store(self, variant)?,
                code => code,
            };
            let Some(code) = code else {
                return Ok(None);
            };
            slot.get_or_init(|| Ok(Box::leak(Box::new(code.kept()))));
        }
        slot.get().expect("set above").clone().map(Some)
    }

    /// The key that names the module's code of `variant`, from its sources as they are now where
    /// the build left it out.
    pub fn variant_key(&'static self, variant: Variant) -> Result<[u8; 32], KernelError> {
        match self.key {
            Some(key) => Ok(variant.key(key)),
            None => source_key(self, variant),
        }
    }

    /// [`Self::code`], whose [`Self::variant_key`] is `key`.
    pub(crate) fn code_of(
        &'static self,
        variant: Variant,
        key: &Key,
    ) -> Result<&'static Code, KernelError> {
        slot(key)
            .get_or_init(|| {
                let (whole, stored) = find(self, variant, key)?;
                // Without a store its SPIR-V would take another compile.
                let code = if stored { whole.kept() } else { whole };
                Ok(&*Box::leak(Box::new(code)))
            })
            .clone()
    }
}

/// This process's place for the code of `key`.
fn slot(key: &Key) -> Slot {
    let mut code = CODE.lock().expect("code");
    Arc::clone(code.get_or_insert_default().entry(*key).or_default())
}

/// The variant key of a module whose build left its key out.
fn source_key(module: &'static ShaderModule, variant: Variant) -> Result<Key, KernelError> {
    #[cfg(feature = "build")]
    {
        crate::build::source_key(module, variant)
    }
    #[cfg(not(feature = "build"))]
    Err(KernelError::Missing {
        module: module.name.to_owned(),
        variant,
    })
}

/// The code of `key` that a store holds.
fn in_stores(key: &Key) -> Result<Option<Code>, KernelError> {
    for dir in STORES.read().expect("stores").iter() {
        let path = store::entry_path(dir, key);
        match store::read_entry(&path, key)? {
            Entry::Code(code) => return Ok(Some(code)),
            Entry::None => {}
            Entry::Damaged(message) => return Err(KernelError::Io { path, message }),
        }
    }
    if let Some(dir) = kernel_store() {
        let path = store::entry_path(&dir, key);
        match store::read_entry(&path, key)? {
            Entry::Code(code) => {
                mark_used(&path);
                return Ok(Some(code));
            }
            // With the build, a damaged entry is compiled again and replaced.
            #[cfg(not(feature = "build"))]
            Entry::Damaged(message) => return Err(KernelError::Io { path, message }),
            _ => {}
        }
    }
    Ok(None)
}

/// The code that the kernel store holds of `module`'s sources as they are now, which a compile
/// takes where they changed since the build.
fn edited_in_store(
    module: &'static ShaderModule,
    variant: Variant,
) -> Result<Option<Code>, KernelError> {
    #[cfg(feature = "build")]
    return in_stores(&crate::build::source_key_now(module, variant)?);
    #[cfg(not(feature = "build"))]
    {
        let _ = (module, variant);
        Ok(None)
    }
}

/// The whole code of `module` in `variant`, whose variant key is `key`, and whether a store holds
/// it.
fn find(
    module: &'static ShaderModule,
    variant: Variant,
    key: &Key,
) -> Result<(Code, bool), KernelError> {
    if let Some(code) = in_stores(key)? {
        return Ok((code, true));
    }
    #[cfg(feature = "build")]
    {
        let dir = kernel_store();
        if dir.is_none() {
            static WARNED: std::sync::Once = std::sync::Once::new();
            WARNED.call_once(|| {
                log::warn!(
                    "no kernel store is named (set_kernel_store or ORR_KERNEL_STORE): kernel code \
                     compiled now is not kept, and compiles again on the next launch"
                );
            });
        }
        let code = crate::build::compile_variant(dir.as_deref(), module, variant)?;
        Ok((code, dir.is_some()))
    }
    #[cfg(not(feature = "build"))]
    Err(KernelError::Missing {
        module: module.name.to_owned(),
        variant,
    })
}

/// The code of variant key `key` from the store in `dir`, else from `compile`, which gives the
/// variant key of what it compiled, under which this writes it, unless another process wrote
/// `key` while this one waited for its lock.
#[cfg(feature = "build")]
pub(crate) fn stored(
    dir: &Path,
    key: &Key,
    compile: impl FnOnce() -> Result<(Code, Key), KernelError>,
) -> Result<Code, KernelError> {
    let io = |p: &Path, e: std::io::Error| KernelError::Io {
        path: p.to_path_buf(),
        message: e.to_string(),
    };
    let path = store::entry_path(dir, key);
    if let Entry::Code(code) = store::read_entry(&path, key)? {
        mark_used(&path);
        return Ok(code);
    }
    let lock_path = store::lock_path(&path);
    std::fs::create_dir_all(lock_path.parent().expect("an entry is in a directory"))
        .map_err(|e| io(&lock_path, e))?;
    let lock = std::fs::File::create(&lock_path).map_err(|e| io(&lock_path, e))?;
    lock.lock().map_err(|e| io(&lock_path, e))?;
    // A damaged entry is compiled again and replaced.
    if let Entry::Code(code) = store::read_entry(&path, key)? {
        return Ok(code);
    }
    let (code, compiled) = compile()?;
    put(dir, &compiled, &code)?;
    Ok(code)
}

/// Writes `code`, the code of variant key `key`, to the store in `dir`.
#[cfg(feature = "build")]
pub(crate) fn put(dir: &Path, key: &Key, code: &Code) -> Result<(), KernelError> {
    let path = store::entry_path(dir, key);
    store::write_entry(&path, &store::encode(code)).map_err(|e| KernelError::Io {
        path,
        message: e.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use std::fs::{self, File};
    use std::time::{Duration, SystemTime};

    use super::*;

    const DAY: Duration = Duration::from_secs(86_400);

    /// A trim removes the store's old entries and their locks, and nothing else in its folder.
    #[test]
    fn a_trim_removes_only_the_stores_files() {
        let dir = std::env::temp_dir().join(format!("orr-kernel-trim-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let entry = store::entry_path(&dir, &[7; 32]);
        let lock = store::lock_path(&entry);
        let shard = entry.parent().unwrap();
        let foreign = [
            dir.join("notes.txt"),
            shard.join("notes.txt"),
            dir.join("shaders").join("a.orrk"),
        ];
        for path in [&entry, &lock].into_iter().chain(&foreign) {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            let file = File::create(path).unwrap();
            file.set_modified(SystemTime::now() - 40 * DAY).unwrap();
        }

        trim_kernel_store(&dir, 30 * DAY, u64::MAX).unwrap();
        assert!(!entry.exists() && !lock.exists());
        assert!(foreign.iter().all(|path| path.exists()));
        fs::remove_dir_all(&dir).unwrap();
    }
}
