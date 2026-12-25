//! The Slang library in process: global sessions, sessions, modules and linked programs.
//!
//! bindgen generates no vtables for interfaces that derive from another, so the methods the
//! build calls are listed here in `slang.h` declaration order. Unused slots are padding.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::mem;
use std::path::{Path, PathBuf};
use std::ptr::{self, NonNull};
use std::rc::Rc;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::model::{self, ModuleDecls};
use super::roots::{Mounts, Target};
use super::sys;
use super::vfs::{self, Reads, View};

pub(super) type Result_ = sys::SlangResult;

#[repr(C)]
pub(super) struct UnknownVtbl {
    pub(super) query_interface:
        unsafe extern "system" fn(*mut c_void, *const sys::SlangUUID, *mut *mut c_void) -> Result_,
    pub(super) add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    pub(super) release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
pub(super) struct BlobVtbl {
    pub(super) unknown: UnknownVtbl,
    pub(super) get_buffer_pointer: unsafe extern "system" fn(*mut c_void) -> *const c_void,
    pub(super) get_buffer_size: unsafe extern "system" fn(*mut c_void) -> usize,
}

#[repr(C)]
struct GlobalSessionVtbl {
    unknown: UnknownVtbl,
    create_session: unsafe extern "system" fn(
        *mut c_void,
        *const sys::slang_SessionDesc,
        *mut *mut c_void,
    ) -> Result_,
    // findProfile
    _unused0: usize,
    set_downstream_compiler_path:
        unsafe extern "system" fn(*mut c_void, sys::SlangPassThrough, *const c_char),
    // setDownstreamCompilerPrelude .. setSPIRVCoreGrammar
    _unused1: [usize; 21],
    parse_command_line_arguments: unsafe extern "system" fn(
        *mut c_void,
        c_int,
        *const *const c_char,
        *mut sys::slang_SessionDesc,
        *mut *mut c_void,
    ) -> Result_,
}

#[repr(C)]
struct SessionVtbl {
    unknown: UnknownVtbl,
    // getGlobalSession, loadModule, loadModuleFromSource
    _unused0: [usize; 3],
    create_composite_component_type: unsafe extern "system" fn(
        *mut c_void,
        *const *mut c_void,
        sys::SlangInt,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Result_,
    // specializeType .. createTypeConformanceComponentType
    _unused1: [usize; 9],
    load_module_from_ir_blob: unsafe extern "system" fn(
        *mut c_void,
        *const c_char,
        *const c_char,
        *mut c_void,
        *mut *mut c_void,
    ) -> *mut c_void,
    get_loaded_module_count: unsafe extern "system" fn(*mut c_void) -> sys::SlangInt,
    get_loaded_module: unsafe extern "system" fn(*mut c_void, sys::SlangInt) -> *mut c_void,
    // isBinaryModuleUpToDate
    _unused2: usize,
    load_module_from_source_string: unsafe extern "system" fn(
        *mut c_void,
        *const c_char,
        *const c_char,
        *const c_char,
        *mut *mut c_void,
    ) -> *mut c_void,
    // getDynamicObjectRTTIBytes, loadModuleInfoFromIRBlob
    _unused3: [usize; 2],
    get_decl_source_location: unsafe extern "system" fn(
        *mut c_void,
        *mut sys::SlangReflectionDecl,
        *mut sys::slang_SourceLocation,
    ) -> Result_,
}

#[repr(C)]
struct ComponentTypeVtbl {
    unknown: UnknownVtbl,
    // getSession
    _unused0: usize,
    get_layout:
        unsafe extern "system" fn(*mut c_void, sys::SlangInt, *mut *mut c_void) -> *mut c_void,
    // getSpecializationParamCount .. specialize
    _unused1: [usize; 5],
    link: unsafe extern "system" fn(*mut c_void, *mut *mut c_void, *mut *mut c_void) -> Result_,
    // getEntryPointHostCallable
    _unused2: usize,
    rename_entry_point:
        unsafe extern "system" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Result_,
    // linkWithOptions
    _unused3: usize,
    get_target_code: unsafe extern "system" fn(
        *mut c_void,
        sys::SlangInt,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Result_,
    // getTargetMetadata, getEntryPointMetadata
    _unused4: [usize; 2],
}

#[repr(C)]
struct ComponentType2Vtbl {
    unknown: UnknownVtbl,
    get_target_compile_result: unsafe extern "system" fn(
        *mut c_void,
        sys::SlangInt,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> Result_,
}

/// What follows a source's path in that of its serialized module.
const SERIALIZED: &str = "-module";

/// `IComponentType2`'s interface id.
const COMPONENT_TYPE2: sys::SlangUUID = sys::SlangUUID {
    data1: 0x9c2a_4b3d,
    data2: 0x7f68,
    data3: 0x4e91,
    data4: [0xa5, 0x2c, 0x8b, 0x19, 0x3e, 0x45, 0x7a, 0x9f],
};

#[repr(C)]
struct CompileResultVtbl {
    unknown: UnknownVtbl,
    // castAs
    _unused0: usize,
    get_item_count: unsafe extern "system" fn(*mut c_void) -> u32,
    get_item_data: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> Result_,
}

#[repr(C)]
struct EntryPointVtbl {
    component: ComponentTypeVtbl,
    get_function_reflection:
        unsafe extern "system" fn(*mut c_void) -> *mut sys::SlangReflectionFunction,
}

#[repr(C)]
struct ModuleVtbl {
    component: ComponentTypeVtbl,
    // findEntryPointByName
    _unused0: usize,
    get_defined_entry_point_count: unsafe extern "system" fn(*mut c_void) -> i32,
    get_defined_entry_point:
        unsafe extern "system" fn(*mut c_void, i32, *mut *mut c_void) -> Result_,
    serialize: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> Result_,
    // writeToFile
    _unused1: usize,
    get_name: unsafe extern "system" fn(*mut c_void) -> *const c_char,
    get_file_path: unsafe extern "system" fn(*mut c_void) -> *const c_char,
    // getUniqueIdentity, findAndCheckEntryPoint
    _unused2: [usize; 2],
    get_dependency_file_count: unsafe extern "system" fn(*mut c_void) -> i32,
    get_dependency_file_path: unsafe extern "system" fn(*mut c_void, i32) -> *const c_char,
    get_module_reflection: unsafe extern "system" fn(*mut c_void) -> *mut sys::SlangReflectionDecl,
}

/// An owned COM reference.
struct Com(NonNull<c_void>);

impl Com {
    /// Takes ownership of a reference returned through an out parameter.
    fn from_raw(p: *mut c_void) -> Option<Self> {
        NonNull::new(p).map(Self)
    }

    /// Adds a reference to an object returned without one.
    fn borrowed(p: *mut c_void) -> Option<Self> {
        let com = NonNull::new(p).map(Self)?;
        // SAFETY: every Slang interface starts with the ISlangUnknown vtable.
        unsafe { (com.vtbl::<UnknownVtbl>().add_ref)(com.as_ptr()) };
        Some(com)
    }

    fn as_ptr(&self) -> *mut c_void {
        self.0.as_ptr()
    }

    /// # Safety
    /// `V` must be a prefix of the object's vtable.
    unsafe fn vtbl<V>(&self) -> &V {
        // SAFETY: a COM object's first word points at its vtable; the caller picks `V`.
        unsafe { &**self.0.as_ptr().cast::<*const V>() }
    }
}

impl Drop for Com {
    fn drop(&mut self) {
        // SAFETY: every Slang interface starts with the ISlangUnknown vtable.
        unsafe { (self.vtbl::<UnknownVtbl>().release)(self.as_ptr()) };
    }
}

fn blob_bytes(blob: &Com) -> &[u8] {
    // SAFETY: `blob` is an ISlangBlob, which owns its buffer for its lifetime.
    unsafe {
        let v = blob.vtbl::<BlobVtbl>();
        let ptr = (v.get_buffer_pointer)(blob.as_ptr());
        let len = (v.get_buffer_size)(blob.as_ptr());
        if ptr.is_null() || len == 0 {
            &[]
        } else {
            std::slice::from_raw_parts(ptr.cast(), len)
        }
    }
}

/// The text of an owned blob (diagnostics, names), which this releases.
pub(super) fn blob_text(blob: *mut c_void) -> String {
    Com::from_raw(blob).map_or_default(|b| {
        String::from_utf8_lossy(blob_bytes(&b))
            .trim_end_matches('\0')
            .trim()
            .to_owned()
    })
}

fn words(bytes: &[u8]) -> Result<Vec<u32>, String> {
    if !bytes.len().is_multiple_of(4) {
        return Err(format!(
            "SPIR-V of {} bytes is not whole words",
            bytes.len()
        ));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|w| u32::from_le_bytes(*w))
        .collect())
}

fn failed(r: Result_) -> bool {
    r < 0
}

unsafe fn c_str<'a>(p: *const c_char) -> Option<&'a str> {
    // SAFETY: the caller passes a null or nul-terminated string that outlives 'a.
    (!p.is_null())
        .then(|| unsafe { CStr::from_ptr(p) }.to_str().ok())
        .flatten()
}

/// The loaded library and its exported functions.
pub(super) struct Library {
    pub(super) api: sys::SlangLib,
    /// The file the library was loaded from.
    pub(crate) path: PathBuf,
    /// The directory holding the library and the downstream libraries it loads by name.
    dir: CString,
    validator: OnceLock<Result<Validator, String>>,
}

/// The SPIR-V validator of the Slang install's slang-glslang library: the SPIRV-Tools build and
/// options (Vulkan 1.4, scalar block layout) of Slang's own `-validate-with-downstream-compiler`
/// check.
struct Validator {
    validate: unsafe extern "C" fn(*const u32, c_int) -> bool,
    _library: libloading::Library,
}

impl Library {
    pub(super) fn load(path: &Path) -> Result<Arc<Self>, libloading::Error> {
        let library: libloading::Library = cfg_select! {
            // SAFETY: loading the Slang library runs no initializers with preconditions;
            // altered search path makes its sibling DLLs resolve from its own directory.
            windows => unsafe {
                libloading::os::windows::Library::load_with_flags(
                    path,
                    libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH,
                )?
            }
            .into(),
            // SAFETY: as above.
            _ => unsafe { libloading::Library::new(path)? },
        };
        // SAFETY: the symbols are declared with the signatures of the pinned slang.h.
        let api = unsafe { sys::SlangLib::from_library(library)? };
        let dir = path.parent().unwrap_or_else(|| Path::new("."));
        let dir = CString::new(dir.to_string_lossy().as_bytes()).expect("path has no nul");
        Ok(Arc::new(Self {
            api,
            path: path.to_path_buf(),
            dir,
            validator: OnceLock::new(),
        }))
    }

    /// Validates a finished module. Slang validates its own output before its optimizer runs
    /// and never after, so the optimizer's output and the build's own passes over it are
    /// checked only here. SPIRV-Tools prints the errors to stderr.
    pub(super) fn validate_spirv(&self, words: &[u32]) -> Result<(), String> {
        let validator = self
            .validator
            .get_or_init(|| self.load_validator())
            .as_ref()
            .map_err(Clone::clone)?;
        let count = c_int::try_from(words.len()).map_err(|_| "the module is too large")?;
        // SAFETY: the function reads `count` words from `words` and keeps no pointer.
        if unsafe { (validator.validate)(words.as_ptr(), count) } {
            Ok(())
        } else {
            Err("spirv-val rejected the final SPIR-V; its errors are on stderr".to_owned())
        }
    }

    fn load_validator(&self) -> Result<Validator, String> {
        // Slang names it with the numeric part of its version on Linux and macOS, as it looks
        // for it itself.
        let dir = self.path.parent().unwrap_or_else(|| Path::new("."));
        let path = if cfg!(windows) {
            Some(dir.join("slang-glslang.dll"))
        } else {
            let tag = self.build_tag();
            let numeric = tag.trim().split('-').next().unwrap_or_default();
            super::locate::shared_library(dir, &format!("libslang-glslang-{numeric}"))
        }
        .ok_or_else(|| format!("no slang-glslang library beside {}", self.path.display()))?;
        let library: libloading::Library = cfg_select! {
            // SAFETY: as for the Slang library; Slang loads the same file for its own check.
            windows => unsafe {
                libloading::os::windows::Library::load_with_flags(
                    &path,
                    libloading::os::windows::LOAD_WITH_ALTERED_SEARCH_PATH,
                )
            }
            .map(Into::into),
            // SAFETY: as above.
            _ => unsafe { libloading::Library::new(&path) },
        }
        .map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        // SAFETY: slang-glslang.cpp declares `bool glslang_validateSPIRV(const uint32_t*
        // contents, int contentsSize)`, the size in words.
        let validate = unsafe {
            *library
                .get::<unsafe extern "C" fn(*const u32, c_int) -> bool>(b"glslang_validateSPIRV\0")
                .map_err(|e| format!("{}: {e}", path.display()))?
        };
        Ok(Validator {
            validate,
            _library: library,
        })
    }

    pub(super) fn build_tag(&self) -> String {
        // SAFETY: returns a static string.
        unsafe { c_str(self.api.spGetBuildTagString()) }
            .unwrap_or_default()
            .to_owned()
    }
}

/// A global session no other thread uses, which goes back to [`IDLE`] when the last of it, of its
/// sessions and of their modules and programs is dropped.
#[derive(Clone)]
pub(super) struct GlobalSession(Rc<Lease>);

struct Lease(Option<Global>);

/// The last global session nothing uses. Making one loads Slang's core module, which takes longer
/// than most kernels, but one also holds over 150 MB, so no more than this stay.
static IDLE: Mutex<Option<Global>> = Mutex::new(None);

struct Global {
    com: Com,
    lib: Arc<Library>,
}

// SAFETY: Slang's global sessions and the objects made from them may move between threads that
// use them one at a time. A `Global` is in `IDLE` or in one `Lease`, which nothing sends to
// another thread and which every object made from it holds.
unsafe impl Send for Global {}

impl Global {
    fn new(lib: Arc<Library>) -> Result<Self, String> {
        let desc = sys::SlangGlobalSessionDesc {
            structureSize: size_of::<sys::SlangGlobalSessionDesc>() as u32,
            apiVersion: 0,
            ..Default::default()
        };
        let mut out: *mut c_void = ptr::null_mut();
        // SAFETY: desc is a valid SlangGlobalSessionDesc; out receives one reference.
        let r = unsafe {
            lib.api
                .slang_createGlobalSession2(&raw const desc, (&raw mut out).cast())
        };
        let com = match Com::from_raw(out) {
            Some(com) if !failed(r) => com,
            _ => return Err(format!("slang_createGlobalSession2 failed: {r:#x}")),
        };
        // Slang loads its SPIR-V tools by file name, which can find another Slang's copy
        // on the search path; pin them to the ones beside the library.
        use sys::SlangPassThrough as P;
        for tool in [
            P::SLANG_PASS_THROUGH_GLSLANG,
            P::SLANG_PASS_THROUGH_SPIRV_OPT,
            P::SLANG_PASS_THROUGH_SPIRV_DIS,
            P::SLANG_PASS_THROUGH_SPIRV_LINK,
        ] {
            // SAFETY: the vtable is IGlobalSession's; the path outlives the call.
            unsafe {
                (com.vtbl::<GlobalSessionVtbl>().set_downstream_compiler_path)(
                    com.as_ptr(),
                    tool,
                    lib.dir.as_ptr(),
                );
            }
        }
        Ok(Self { com, lib })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        // Frees the one before it with the lock released.
        let _before = mem::replace(&mut *IDLE.lock().expect("idle"), self.0.take());
    }
}

impl GlobalSession {
    /// One of `lib`, made if none is idle.
    pub(super) fn new(lib: &Arc<Library>) -> Result<Self, String> {
        let idle = (IDLE.lock().expect("idle")).take_if(|g| g.lib.path == lib.path);
        let global = match idle {
            Some(global) => global,
            None => Global::new(Arc::clone(lib))?,
        };
        Ok(Self(Rc::new(Lease(Some(global)))))
    }

    fn global(&self) -> &Global {
        self.0.0.as_ref().expect("held until the drop")
    }

    /// A session configured by slangc command-line options that reads sources through
    /// `mounts` for `target`, whose search paths the options name, and records what it reads
    /// in `reads`.
    pub(super) fn session(
        &self,
        args: &[String],
        mounts: &Arc<Mounts>,
        target: Target,
        reads: &Arc<Mutex<Reads>>,
    ) -> Result<Session, String> {
        self.session_with(args, mounts, target, false, Arc::clone(reads))
    }

    /// A session whose targets emit every `export`ed function, entry point or not: what
    /// slangc does for a source target given no entry points.
    pub(super) fn whole_program_session(
        &self,
        args: &[String],
        mounts: &Arc<Mounts>,
        target: Target,
    ) -> Result<Session, String> {
        self.session_with(args, mounts, target, true, Arc::default())
    }

    fn session_with(
        &self,
        args: &[String],
        mounts: &Arc<Mounts>,
        target: Target,
        whole_program: bool,
        reads: Arc<Mutex<Reads>>,
    ) -> Result<Session, String> {
        let args: Vec<CString> = args
            .iter()
            .map(|a| CString::new(a.as_str()).expect("no nul in compiler options"))
            .collect();
        let argv: Vec<*const c_char> = args.iter().map(|a| a.as_ptr()).collect();
        // SAFETY: the vtable is IGlobalSession's; argv outlives both calls, and the aux
        // allocation keeps the parsed desc's data alive until createSession returns.
        unsafe {
            let Global { com, lib } = self.global();
            let v = com.vtbl::<GlobalSessionVtbl>();
            let mut desc = sys::slang_SessionDesc {
                structureSize: size_of::<sys::slang_SessionDesc>(),
                ..Default::default()
            };
            let mut aux = ptr::null_mut();
            let r = (v.parse_command_line_arguments)(
                com.as_ptr(),
                argv.len() as c_int,
                argv.as_ptr(),
                &raw mut desc,
                &raw mut aux,
            );
            let _aux = Com::from_raw(aux);
            if failed(r) {
                return Err(format!("Slang rejected the options {args:?}: {r:#x}"));
            }
            let mut targets = Vec::new();
            if whole_program && !desc.targets.is_null() {
                targets.extend_from_slice(std::slice::from_raw_parts(
                    desc.targets,
                    desc.targetCount as usize,
                ));
                for t in &mut targets {
                    t.flags |=
                        sys::SLANG_TARGET_FLAG_GENERATE_WHOLE_PROGRAM.0 as sys::SlangTargetFlags;
                }
                desc.targets = targets.as_ptr();
            }
            let asked = Arc::default();
            let view = View {
                mounts: Arc::clone(mounts),
                target,
                reads: Arc::clone(&reads),
                asked: Arc::clone(&asked),
            };
            // The session takes its own reference.
            let file_system = Com::from_raw(vfs::file_system(view)).expect("a new object");
            desc.fileSystem = file_system.as_ptr().cast();
            let mut out = ptr::null_mut();
            let r = (v.create_session)(com.as_ptr(), &raw const desc, &raw mut out);
            match Com::from_raw(out) {
                Some(com) if !failed(r) => Ok(Session {
                    com,
                    reads,
                    asked,
                    lib: Arc::clone(lib),
                    paths: Rc::new(Paths {
                        mounts: Arc::clone(mounts),
                        target,
                        global: self.clone(),
                    }),
                    loaded: RefCell::default(),
                    decls: RefCell::default(),
                    offered: RefCell::default(),
                    serialized: Cell::default(),
                }),
                _ => Err(format!("createSession failed: {r:#x}")),
            }
        }
    }
}

/// A session holds the modules loaded into it, which every later compile in it imports
/// without parsing them again.
pub(super) struct Session {
    com: Com,
    /// What its file system read.
    reads: Arc<Mutex<Reads>>,
    asked: Arc<Mutex<HashSet<String>>>,
    pub(super) lib: Arc<Library>,
    paths: Rc<Paths>,
    /// By name, with the virtual path and source each was loaded from.
    loaded: RefCell<HashMap<String, (String, String, Module)>>,
    /// What each module declares, by the module's name.
    decls: RefCell<HashMap<String, Rc<ModuleDecls>>>,
    /// The names of the modules [`Self::parsed`] gave or that came serialized.
    offered: RefCell<HashSet<String>>,
    serialized: Cell<bool>,
}

/// The mounts a session reads through, which map the virtual paths of what it gives back to
/// real ones.
struct Paths {
    mounts: Arc<Mounts>,
    target: Target,
    /// What holds these paths is dropped before the global session is another's.
    global: GlobalSession,
}

impl Paths {
    fn real(&self, path: &str) -> PathBuf {
        self.mounts
            .real_path(path, self.target)
            .unwrap_or_else(|| PathBuf::from(path))
    }

    fn text(&self, text: &str) -> String {
        self.mounts.realize_text(text, self.target)
    }
}

/// A module loaded into a session.
pub(super) struct Module {
    com: Com,
    paths: Rc<Paths>,
}

impl Clone for Module {
    fn clone(&self) -> Self {
        Self {
            com: Com::borrowed(self.com.as_ptr()).expect("a loaded module is not null"),
            paths: Rc::clone(&self.paths),
        }
    }
}

/// A linked program: one module and all its entry points.
pub(crate) struct Program {
    com: Com,
    paths: Rc<Paths>,
}

impl Session {
    /// What the session read, which the sessions it was made with share.
    pub(super) fn reads(&self) -> MutexGuard<'_, Reads> {
        self.reads.lock().expect("reads")
    }

    /// Loads a module from `source`, the text of the file at `path` or one made from it, which
    /// must be under a mount, or returns the one this session loaded under `name`, which must
    /// have come from the same path and source. Errors carry Slang's diagnostics.
    pub(super) fn load(&self, name: &str, path: &Path, source: &str) -> Result<Module, String> {
        let at = self.paths.mounts.virtual_path(path).ok_or_else(|| {
            format!(
                "{} is in no directory the build reads modules from",
                path.display()
            )
        })?;
        self.load_at(name, &at, source)
    }

    /// Loads a module from source at the virtual path `at`, or returns the one this session
    /// loaded under `name`, which must have come from the same path and source.
    pub(super) fn load_at(&self, name: &str, at: &str, source: &str) -> Result<Module, String> {
        if let Some((p, s, module)) = self.loaded.borrow().get(name) {
            if p != at || s != source {
                return Err(format!(
                    "module {name} loads from {p} and from {at} with other source in one session"
                ));
            }
            return Ok(module.clone());
        }
        let module = self.load_new(name, at, source)?;
        self.loaded.borrow_mut().insert(
            name.to_owned(),
            (at.to_owned(), source.to_owned(), module.clone()),
        );
        Ok(module)
    }

    /// The global session it was made from.
    pub(super) fn global(&self) -> &GlobalSession {
        &self.paths.global
    }

    /// What the session compiles to.
    pub(super) fn target(&self) -> Target {
        self.paths.target
    }

    /// Whether the session has the module that imports name `name` (`a/b`).
    pub(super) fn holds(&self, name: &str) -> bool {
        self.offered.borrow().contains(name)
    }

    /// The first virtual path the session asked about, reading sources, that `known` isn't true of.
    pub(super) fn asked(&self, known: impl Fn(&str) -> bool) -> Option<String> {
        let asked = self.asked.lock().expect("asked");
        asked.iter().find(|path| !known(path)).cloned()
    }

    /// Whether a module came from [`Self::load_serialized`].
    pub(super) fn serialized(&self) -> bool {
        self.serialized.get()
    }

    /// Loads the module `name` (`a/b`) of the source at the virtual path `at` from the `bytes` of
    /// [`Module::serialize`], whose declarations are `decls`. Later imports of `name` get it, but
    /// where a declaration of it stands Slang can't say. Loads nothing when Slang refuses `bytes`.
    /// Slang looks for the files `bytes` were parsed from, which is no lookup of the sources'
    /// and not in [`Self::asked`].
    pub(super) fn load_serialized(&self, name: &str, at: &str, bytes: &[u8], decls: ModuleDecls) {
        let name_c = CString::new(name).expect("module names have no nul");
        // Slang takes the file at this path to hold the bytes.
        let at = CString::new(format!("{at}{SERIALIZED}")).expect("path has no nul");
        let blob = Com::from_raw(vfs::blob(bytes.to_vec())).expect("a new object");
        let asked = self.asked.lock().expect("asked").clone();
        let mut diag = ptr::null_mut();
        // SAFETY: the vtable is ISession's; the strings outlive the call, and the session takes
        // its own reference to the blob.
        let module = unsafe {
            (self.com.vtbl::<SessionVtbl>().load_module_from_ir_blob)(
                self.com.as_ptr(),
                name_c.as_ptr(),
                at.as_ptr(),
                blob.as_ptr(),
                &raw mut diag,
            )
        };
        drop(Com::from_raw(diag));
        if !module.is_null() {
            *self.asked.lock().expect("asked") = asked;
            self.decls
                .borrow_mut()
                .insert(name.to_owned(), Rc::new(decls));
            self.offered.borrow_mut().insert(name.to_owned());
            self.serialized.set(true);
        }
    }

    /// The modules the session parsed since the last call, by name.
    pub(super) fn parsed(&self) -> Vec<(String, Module)> {
        let mut offered = self.offered.borrow_mut();
        self.loaded_modules()
            .into_iter()
            .map(|m| (m.name(), m))
            .filter(|(name, _)| offered.insert(name.clone()))
            .collect()
    }

    /// What `module`, one the session loaded, declares.
    pub(super) fn decls(&self, module: &Module) -> Rc<ModuleDecls> {
        let name = module.name();
        if let Some(decls) = self.decls.borrow().get(&name) {
            return Rc::clone(decls);
        }
        let decls = Rc::new(model::module_decls(self, module));
        self.decls.borrow_mut().insert(name, Rc::clone(&decls));
        decls
    }

    fn load_new(&self, name: &str, at: &str, source: &str) -> Result<Module, String> {
        let name = CString::new(name).expect("module names have no nul");
        let path_c = CString::new(at).expect("path has no nul");
        let source = CString::new(source).map_err(|_| "source contains a nul byte".to_owned())?;
        let mut diag = ptr::null_mut();
        // SAFETY: the vtable is ISession's; the strings outlive the call.
        let module = unsafe {
            (self
                .com
                .vtbl::<SessionVtbl>()
                .load_module_from_source_string)(
                self.com.as_ptr(),
                name.as_ptr(),
                path_c.as_ptr(),
                source.as_ptr(),
                &raw mut diag,
            )
        };
        let text = self.paths.text(&blob_text(diag));
        // The session owns loaded modules; the build keeps its own reference.
        match Com::borrowed(module) {
            Some(com) => Ok(Module {
                com,
                paths: Rc::clone(&self.paths),
            }),
            None => Err(text),
        }
    }

    /// Composes the module, the entry points it defines that `name` names, each under the name
    /// it gives, and `extra` modules, and links the result. `name` returns `None` for an entry
    /// left out.
    pub(crate) fn link(
        &self,
        module: &Module,
        extra: &[Module],
        name: impl Fn(&str) -> Option<String>,
    ) -> Result<Program, String> {
        let mut parts = vec![module.com.as_ptr()];
        parts.extend(extra.iter().map(|m| m.com.as_ptr()));
        let mut entries = Vec::new();
        // SAFETY: the vtables are IModule's, IEntryPoint's and ISession's; out parameters
        // receive owned references.
        unsafe {
            let mv = module.com.vtbl::<ModuleVtbl>();
            for i in 0..(mv.get_defined_entry_point_count)(module.com.as_ptr()) {
                let mut ep = ptr::null_mut();
                let r = (mv.get_defined_entry_point)(module.com.as_ptr(), i, &raw mut ep);
                let ep = Com::from_raw(ep)
                    .filter(|_| !failed(r))
                    .ok_or("getDefinedEntryPoint failed")?;
                let function = (ep.vtbl::<EntryPointVtbl>().get_function_reflection)(ep.as_ptr());
                let source =
                    c_str(self.lib.api.spReflectionFunction_GetName(function)).unwrap_or("");
                let Some(symbol) = name(source) else {
                    continue;
                };
                let ep = if symbol == source {
                    ep
                } else {
                    let symbol = CString::new(symbol).expect("entry names have no nul");
                    let mut renamed = ptr::null_mut();
                    let r = (ep.vtbl::<ComponentTypeVtbl>().rename_entry_point)(
                        ep.as_ptr(),
                        symbol.as_ptr(),
                        &raw mut renamed,
                    );
                    Com::from_raw(renamed)
                        .filter(|_| !failed(r))
                        .ok_or_else(|| format!("renameEntryPoint({symbol:?}) failed: {r:#x}"))?
                };
                parts.push(ep.as_ptr());
                entries.push(ep);
            }
            let sv = self.com.vtbl::<SessionVtbl>();
            let mut composite = ptr::null_mut();
            let mut diag = ptr::null_mut();
            let r = (sv.create_composite_component_type)(
                self.com.as_ptr(),
                parts.as_ptr(),
                parts.len() as sys::SlangInt,
                &raw mut composite,
                &raw mut diag,
            );
            let text = self.paths.text(&blob_text(diag));
            let composite = Com::from_raw(composite)
                .filter(|_| !failed(r))
                .ok_or(text)?;
            let mut linked = ptr::null_mut();
            let mut diag = ptr::null_mut();
            let r = (composite.vtbl::<ComponentTypeVtbl>().link)(
                composite.as_ptr(),
                &raw mut linked,
                &raw mut diag,
            );
            let text = self.paths.text(&blob_text(diag));
            let com = Com::from_raw(linked).filter(|_| !failed(r)).ok_or(text)?;
            Ok(Program {
                com,
                paths: Rc::clone(&self.paths),
            })
        }
    }

    /// Every module loaded into the session, the kernel and everything it imports.
    pub(super) fn loaded_modules(&self) -> Vec<Module> {
        // SAFETY: the vtable is ISession's; returned modules are owned by the session.
        unsafe {
            let v = self.com.vtbl::<SessionVtbl>();
            (0..(v.get_loaded_module_count)(self.com.as_ptr()))
                .filter_map(|i| Com::borrowed((v.get_loaded_module)(self.com.as_ptr(), i)))
                .map(|com| Module {
                    com,
                    paths: Rc::clone(&self.paths),
                })
                .collect()
        }
    }

    /// The file, line and column (1-based) of `decl`'s name.
    pub(super) fn decl_location(
        &self,
        decl: *mut sys::SlangReflectionDecl,
    ) -> Option<(PathBuf, u32, u32)> {
        let mut loc = sys::slang_SourceLocation::default();
        // SAFETY: the vtable is ISession's; `decl` comes from a module of this session.
        unsafe {
            let r = (self.com.vtbl::<SessionVtbl>().get_decl_source_location)(
                self.com.as_ptr(),
                decl,
                &raw mut loc,
            );
            if failed(r) {
                return None;
            }
            c_str(loc.filePath).map(|p| {
                (
                    self.paths.real(p),
                    loc.line.max(0) as u32,
                    loc.column.max(0) as u32,
                )
            })
        }
    }
}

impl Module {
    /// The name it was loaded under: `a/b` for one an import `a.b` loaded.
    pub(super) fn name(&self) -> String {
        // SAFETY: the vtable is IModule's; the name lives as long as the module.
        unsafe { c_str((self.com.vtbl::<ModuleVtbl>().get_name)(self.com.as_ptr())) }
            .unwrap_or_default()
            .to_owned()
    }

    /// Its source file.
    pub(super) fn file(&self) -> Option<PathBuf> {
        // SAFETY: the vtable is IModule's; the path lives as long as the module.
        let at = unsafe {
            c_str((self.com.vtbl::<ModuleVtbl>().get_file_path)(
                self.com.as_ptr(),
            ))
        }?;
        Some(self.paths.real(at.strip_suffix(SERIALIZED).unwrap_or(at)))
    }

    /// Its checked declarations and code, for [`Session::load_serialized`]: all of it but where in
    /// the source each declaration stands.
    pub(super) fn serialize(&self) -> Option<Vec<u8>> {
        let mut out = ptr::null_mut();
        // SAFETY: the vtable is IModule's; the out parameter receives an owned reference.
        let r =
            unsafe { (self.com.vtbl::<ModuleVtbl>().serialize)(self.com.as_ptr(), &raw mut out) };
        let out = Com::from_raw(out)?;
        (!failed(r)).then(|| blob_bytes(&out).to_vec())
    }

    /// The files this module was built from, its includes and imports among them.
    pub(super) fn dependencies(&self) -> Vec<PathBuf> {
        // SAFETY: the vtable is IModule's; paths live as long as the module.
        unsafe {
            let v = self.com.vtbl::<ModuleVtbl>();
            (0..(v.get_dependency_file_count)(self.com.as_ptr()))
                .filter_map(|i| c_str((v.get_dependency_file_path)(self.com.as_ptr(), i)))
                .map(|p| self.paths.real(p))
                .collect()
        }
    }

    pub(super) fn reflection(&self) -> *mut sys::SlangReflectionDecl {
        // SAFETY: the vtable is IModule's.
        unsafe { (self.com.vtbl::<ModuleVtbl>().get_module_reflection)(self.com.as_ptr()) }
    }
}

impl Program {
    /// The code of the session's one target.
    fn code(&self) -> Result<Com, String> {
        let mut code = ptr::null_mut();
        let mut diag = ptr::null_mut();
        // SAFETY: the vtable is IComponentType's.
        let r = unsafe {
            (self.com.vtbl::<ComponentTypeVtbl>().get_target_code)(
                self.com.as_ptr(),
                0,
                &raw mut code,
                &raw mut diag,
            )
        };
        let text = self.paths.text(&blob_text(diag));
        Com::from_raw(code).filter(|_| !failed(r)).ok_or(text)
    }

    /// The target code as text, for source targets.
    pub(crate) fn text(&self) -> Result<String, String> {
        Ok(String::from_utf8_lossy(blob_bytes(&self.code()?))
            .trim_end_matches('\0')
            .to_owned())
    }

    /// The SPIR-V of the session's one target.
    pub(super) fn spirv(&self) -> Result<Vec<u32>, String> {
        words(blob_bytes(&self.code()?))
    }

    /// The stripped SPIR-V and its separated debug info, for sessions built with
    /// `-separate-debug-info`.
    pub(super) fn spirv_separated(&self) -> Result<(Vec<u32>, Vec<u32>), String> {
        // SAFETY: the vtables are ISlangUnknown's, IComponentType2's and
        // ICompileResult's; out parameters receive owned references.
        unsafe {
            let mut two = ptr::null_mut();
            let r = (self.com.vtbl::<UnknownVtbl>().query_interface)(
                self.com.as_ptr(),
                &COMPONENT_TYPE2,
                &raw mut two,
            );
            let two = Com::from_raw(two)
                .filter(|_| !failed(r))
                .ok_or("the program has no IComponentType2")?;
            let mut result = ptr::null_mut();
            let mut diag = ptr::null_mut();
            let r = (two.vtbl::<ComponentType2Vtbl>().get_target_compile_result)(
                two.as_ptr(),
                0,
                &raw mut result,
                &raw mut diag,
            );
            let text = self.paths.text(&blob_text(diag));
            let result = Com::from_raw(result).filter(|_| !failed(r)).ok_or(text)?;
            let v = result.vtbl::<CompileResultVtbl>();
            let count = (v.get_item_count)(result.as_ptr());
            if count != 2 {
                return Err(format!(
                    "separate debug info gave {count} outputs, not stripped SPIR-V and debug info"
                ));
            }
            let item = |i| {
                let mut blob = ptr::null_mut();
                let r = (v.get_item_data)(result.as_ptr(), i, &raw mut blob);
                let blob = Com::from_raw(blob)
                    .filter(|_| !failed(r))
                    .ok_or_else(|| format!("getItemData({i}) failed: {r:#x}"))?;
                words(blob_bytes(&blob))
            };
            Ok((item(0)?, item(1)?))
        }
    }

    /// The program layout of the session's one target; valid while the program lives.
    pub(super) fn layout(&self) -> Result<*mut sys::SlangReflection, String> {
        let mut diag = ptr::null_mut();
        // SAFETY: the vtable is IComponentType's.
        let layout = unsafe {
            (self.com.vtbl::<ComponentTypeVtbl>().get_layout)(self.com.as_ptr(), 0, &raw mut diag)
        };
        let text = self.paths.text(&blob_text(diag));
        if layout.is_null() {
            Err(text)
        } else {
            Ok(layout.cast())
        }
    }
}

#[cfg(test)]
mod tests {
    /// The validator is reached with the module's length in words, and reports a module
    /// that one missing instruction makes invalid.
    #[test]
    fn validate_spirv_rejects_an_invalid_module() {
        let lib = super::super::toolchain::load().unwrap_or_else(|e| panic!("{e}"));
        // A compute entry point that returns; without its OpReturn, the block is unterminated.
        let valid = [
            0x0723_0203,
            0x0001_0600,
            0x0007_0000,
            0x0000_0005,
            0x0000_0000,
            0x0002_0011,
            0x0000_0001,
            0x0003_000e,
            0x0000_0000,
            0x0000_0001,
            0x0005_000f,
            0x0000_0005,
            0x0000_0001,
            0x6e69_616d,
            0x0000_0000,
            0x0006_0010,
            0x0000_0001,
            0x0000_0011,
            0x0000_0001,
            0x0000_0001,
            0x0000_0001,
            0x0002_0013,
            0x0000_0002,
            0x0003_0021,
            0x0000_0003,
            0x0000_0002,
            0x0005_0036,
            0x0000_0002,
            0x0000_0001,
            0x0000_0000,
            0x0000_0003,
            0x0002_00f8,
            0x0000_0004,
            0x0001_00fd,
            0x0001_0038,
        ];
        assert_eq!(lib.validate_spirv(&valid), Ok(()));
        let unterminated: Vec<u32> = valid.into_iter().filter(|&w| w != 0x0001_00fd).collect();
        assert!(lib.validate_spirv(&unterminated).is_err());
    }
}
