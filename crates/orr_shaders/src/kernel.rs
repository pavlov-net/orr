//! A module's code. The build names it by content: [`ShaderModule::key`] hashes everything
//! compiling the module reads. Each [`Variant`] of the code is found by that key and the
//! variant in a pack, else in the store, else compiled from the module's sources (with the
//! `build` feature) into the store.

use std::collections::HashMap;
use std::ffi::CStr;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use crate::ShaderModule;
use crate::store::{self, Key, Pack};

/// How much debug info a module's SPIR-V carries, and where.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DebugInfo {
    Off,
    /// Line tables (`-g1`) and the source text (`OpSource`), which a profiler maps samples to
    /// source lines with; no variables, types or scopes. Slang optimizes less around the line
    /// instructions and keeps some locals in memory, so the code differs slightly from an `Off`
    /// variant's.
    Lines,
    /// In the SPIR-V (`-g2`). The code differs from an `Off` variant's, as with `Lines`.
    Embedded,
    /// Apart from it (`-g2 -separate-debug-info`), in [`Code::debug`]: the module is stripped but
    /// keeps its `DebugBuildIdentifier`, the form Aftermath maps crash dumps through. The code
    /// differs from an `Off` variant's, as with `Lines`.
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
    /// candidate loop. Metal code has no micromaps.
    pub micromaps: bool,
    /// Links `orr_shaders.features`' `COOPERATIVE_VECTORS = true`, so kernels that sample
    /// materials decode neural texture sets with cooperative vectors, which pipelines from them
    /// need. Metal code has none.
    pub cooperative_vectors: bool,
    /// Links `orr_shaders.debug`'s `ASSERTS = true`, so `orr_assert` and checks such as
    /// `Tlas.get()` on address 0 abort. Pipelines from code that aborts need a device with
    /// `shaderAbort`.
    pub asserts: bool,
    pub debug: DebugInfo,
}

impl Variant {
    /// What the process asks for before a device leaves out what it lacks: micromaps and
    /// cooperative vectors, asserts unless the profile is `release`, and line tables when the
    /// Rust code has debug info, as in dev builds and the workspace's `profiling` profile.
    /// `ORR_SHADER_OMM`, `ORR_SHADER_NEURAL` and `ORR_SHADER_ASSERTS` (`0` or `1`) and
    /// `ORR_SHADER_DEBUG_INFO` (`off`, `lines`, `embedded` or `separate`) override them.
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
        let debug = debug_var
            .as_deref()
            .unwrap_or(env!("ORR_SHADERS_DEFAULT_DEBUG"));
        Ok(Self {
            micromaps: flag("ORR_SHADER_OMM", true)?,
            cooperative_vectors: flag("ORR_SHADER_NEURAL", true)?,
            asserts: flag(
                "ORR_SHADER_ASSERTS",
                env!("ORR_SHADERS_DEFAULT_ASSERTS") == "1",
            )?,
            debug: DebugInfo::parse(debug).ok_or_else(|| KernelError::Variable {
                var: "ORR_SHADER_DEBUG_INFO".to_owned(),
                value: debug.to_owned(),
            })?,
        })
    }

    /// The variant's part of a variant key.
    pub(crate) fn tag(self) -> [u8; 4] {
        [
            u8::from(self.micromaps),
            u8::from(self.cooperative_vectors),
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
            "micromaps {}, cooperative vectors {}, asserts {}, debug info {}",
            on(self.micromaps),
            on(self.cooperative_vectors),
            on(self.asserts),
            self.debug.name()
        )
    }
}

/// One variant of a module's code.
#[derive(Debug)]
pub struct Code {
    pub spirv: Box<[u32]>,
    /// The separated debug info of `spirv` ([`DebugInfo::Separate`]); empty otherwise.
    pub debug: Box<[u32]>,
    /// The Metal library of the compute, task and mesh entries; empty unless the module's build
    /// makes Metal libraries (for Apple targets with the MSL check on).
    pub metallib: Box<[u8]>,
    /// The Metal library of the pixel entries, which Metal needs apart from the others.
    pub metallib_fragment: Box<[u8]>,
    /// The Metal library of the ray tracing stages but the raygens: their `[[visible]]` and
    /// intersection functions, apart from the launch kernels in `metallib`.
    pub metallib_stages: Box<[u8]>,
    /// Each entry's function in the Metal libraries, by entry name: `spirv_name` with `_` for
    /// `.`, which Slang may rename further (with a `_0` suffix). A raygen's is its launch
    /// kernel's, in `metallib`; another ray tracing stage's is its function in
    /// `metallib_stages`: `[[visible]]` for a closest-hit, miss or callable, a triangle
    /// intersection function for an any-hit, and for an intersection a bounding-box one,
    /// beside which `<function>__<any-hit entry>` runs an any-hit of the module that takes no
    /// triangle attributes on its report. Empty without libraries.
    pub metal_names: Vec<(String, String)>,
    /// The code declares a micromap capability, for the ray flag or the execution mode, so its
    /// pipelines need a device with micromaps.
    pub omm: bool,
    /// Names the code: the first 8 bytes of its variant key.
    pub id: u64,
}

impl Code {
    /// The Metal function of the entry named `entry`.
    pub fn metal_name(&self, entry: &CStr) -> Option<&str> {
        self.metal_names
            .iter()
            .find(|(e, _)| e.as_bytes() == entry.to_bytes())
            .map(|(_, f)| f.as_str())
    }
}

/// Why a module's code is not to be had.
#[derive(Clone, Debug)]
pub enum KernelError {
    /// No pack holds the variant, the store has none, and the process cannot compile it.
    Missing { module: String, variant: Variant },
    /// Neither `ORR_KERNEL_STORE` nor a user cache directory is set.
    NoStore,
    /// A store entry or pack could not be read or written.
    Io { path: PathBuf, message: String },
    /// The module's sources changed since the build made its interface, which its Rust code is
    /// built against.
    Stale { module: String },
    /// Compiling the variant failed, or it broke a lint.
    Compile { module: String, message: String },
    /// An `ORR_SHADER_*` variable holds a value it does not take.
    Variable { var: String, value: String },
}

impl fmt::Display for KernelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { module, variant } => write!(
                f,
                "kernel {module} ({variant}) is in no kernel pack and not in the kernel store, and this process does not compile kernels: add a pack that holds it (`add_pack` or ORR_KERNEL_PACKS), or enable orr_gpu's compile-kernels feature"
            ),
            Self::NoStore => write!(
                f,
                "no kernel store: set ORR_KERNEL_STORE, or HOME (LOCALAPPDATA on Windows)"
            ),
            Self::Io { path, message } => write!(f, "{}: {message}", path.display()),
            Self::Stale { module } => write!(
                f,
                "kernel {module}: its sources changed since the build; rebuild"
            ),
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

/// The packs [`add_pack`] and `ORR_KERNEL_PACKS` add, searched in order.
static PACKS: RwLock<Vec<Pack>> = RwLock::new(Vec::new());
static ENV_PACKS: OnceLock<Result<(), KernelError>> = OnceLock::new();

/// Searches the pack at `path` for code before the store.
pub fn add_pack(path: &Path) -> Result<(), KernelError> {
    let pack = Pack::open(path).map_err(|message| KernelError::Io {
        path: path.to_path_buf(),
        message,
    })?;
    PACKS.write().expect("packs").push(pack);
    Ok(())
}

impl ShaderModule {
    /// The module's code of `variant`, from a pack, the store or a compile. Blocking; a compile
    /// takes seconds to minutes.
    pub fn code(&'static self, variant: Variant) -> Result<&'static Code, KernelError> {
        let key = variant.key(self.key);
        let slot = Arc::clone(
            CODE.lock()
                .expect("code")
                .get_or_insert_default()
                .entry(key)
                .or_default(),
        );
        slot.get_or_init(|| find(self, variant, &key).map(|code| &*Box::leak(Box::new(code))))
            .clone()
    }
}

fn find(module: &'static ShaderModule, variant: Variant, key: &Key) -> Result<Code, KernelError> {
    let id = store::id(key);
    ENV_PACKS
        .get_or_init(|| {
            let list = std::env::var_os("ORR_KERNEL_PACKS").unwrap_or_default();
            std::env::split_paths(&list)
                .filter(|p| !p.as_os_str().is_empty())
                .try_for_each(|p| add_pack(&p))
        })
        .clone()?;
    for pack in PACKS.read().expect("packs").iter() {
        if let Some(bytes) = pack.get(key) {
            return bytes
                .and_then(|bytes| store::decode(&bytes, id))
                .map_err(|message| KernelError::Io {
                    path: pack.path.clone(),
                    message: format!("entry {}: {message}", store::hex(key)),
                });
        }
    }
    #[cfg(feature = "build")]
    {
        stored(key, || crate::build::compile_variant(module, variant))
    }
    #[cfg(not(feature = "build"))]
    {
        match read_entry(&store::entry_path(&store::dir()?, key), id)? {
            Some(code) => Ok(code),
            None => Err(KernelError::Missing {
                module: module.name.to_owned(),
                variant,
            }),
        }
    }
}

/// The store entry at `path`, if there is one.
fn read_entry(path: &Path, id: u64) -> Result<Option<Code>, KernelError> {
    let io = |message: String| KernelError::Io {
        path: path.to_path_buf(),
        message,
    };
    match std::fs::read(path) {
        Ok(bytes) => store::decode(&bytes, id)
            .map(Some)
            .map_err(|m| io(format!("{m}; delete it to compile it again"))),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(io(e.to_string())),
    }
}

/// The code of variant key `key` from the store, else from `compile`, which this writes to the
/// store unless another process did while this one waited for the entry's lock.
#[cfg(feature = "build")]
pub(crate) fn stored(
    key: &Key,
    compile: impl FnOnce() -> Result<Code, KernelError>,
) -> Result<Code, KernelError> {
    let io = |p: &Path, e: std::io::Error| KernelError::Io {
        path: p.to_path_buf(),
        message: e.to_string(),
    };
    let path = store::entry_path(&store::dir()?, key);
    let id = store::id(key);
    if let Some(code) = read_entry(&path, id)? {
        return Ok(code);
    }
    let lock_path = path.with_extension("lock");
    std::fs::create_dir_all(lock_path.parent().expect("an entry is in a directory"))
        .map_err(|e| io(&lock_path, e))?;
    let lock = std::fs::File::create(&lock_path).map_err(|e| io(&lock_path, e))?;
    lock.lock().map_err(|e| io(&lock_path, e))?;
    if let Some(code) = read_entry(&path, id)? {
        return Ok(code);
    }
    let code = compile()?;
    store::write_entry(&path, &store::encode(&code)).map_err(|e| io(&path, e))?;
    Ok(code)
}
