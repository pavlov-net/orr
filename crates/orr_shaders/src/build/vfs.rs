//! The file system a session reads sources through: [`Mounts`] for one target, as the
//! `ISlangFileSystemExt` that Slang calls. Every path it gives or takes is virtual.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::ffi::{CStr, c_char, c_void};
use std::fs;
use std::ptr;
use std::sync::atomic::{AtomicU32, Ordering, fence};
use std::sync::{Arc, Mutex};

use super::compile::file_hash;
use super::roots::{Mounts, Source, Target, simplify};
use super::slang::{BlobVtbl, Result_, UnknownVtbl};
use super::sys;

const OK: Result_ = 0;
const E_NOT_IMPLEMENTED: Result_ = 0x8000_4001_u32 as i32;
const E_NO_INTERFACE: Result_ = 0x8000_4002_u32 as i32;
const E_INVALID_ARG: Result_ = 0x8007_0057_u32 as i32;
const E_NOT_FOUND: Result_ = 0x8200_0005_u32 as i32;

const fn uuid(data1: u32, data2: u16, data3: u16, data4: [u8; 8]) -> sys::SlangUUID {
    sys::SlangUUID {
        data1,
        data2,
        data3,
        data4,
    }
}

const UNKNOWN: sys::SlangUUID = uuid(0, 0, 0, [0xc0, 0, 0, 0, 0, 0, 0, 0x46]);
const CASTABLE: sys::SlangUUID = uuid(
    0x87ed_e0e1,
    0x4852,
    0x44b0,
    [0x8b, 0xf2, 0xcb, 0x31, 0x87, 0x4d, 0xe2, 0x39],
);
const BLOB: sys::SlangUUID = uuid(
    0x8ba5_fb08,
    0x5195,
    0x40e2,
    [0xac, 0x58, 0x0d, 0x98, 0x9c, 0x3a, 0x01, 0x02],
);
const FILE_SYSTEM: sys::SlangUUID = uuid(
    0x003a_09fc,
    0x3a4d,
    0x4ba0,
    [0xad, 0x60, 0x1f, 0xd8, 0x63, 0xa9, 0x15, 0xab],
);
const FILE_SYSTEM_EXT: sys::SlangUUID = uuid(
    0x5fb6_32d2,
    0x979d,
    0x4481,
    [0x9f, 0xee, 0x66, 0x3c, 0x3f, 0x14, 0x49, 0xe1],
);

fn same(a: &sys::SlangUUID, b: &sys::SlangUUID) -> bool {
    (a.data1, a.data2, a.data3, a.data4) == (b.data1, b.data2, b.data3, b.data4)
}

/// A COM object owned by its references: the last `release` frees it.
#[repr(C)]
struct Object<V: 'static, T> {
    vtbl: &'static V,
    refs: AtomicU32,
    value: T,
}

impl<V, T> Object<V, T> {
    /// A new object holding one reference.
    fn into_raw(vtbl: &'static V, value: T) -> *mut c_void {
        Box::into_raw(Box::new(Self {
            vtbl,
            refs: AtomicU32::new(1),
            value,
        }))
        .cast()
    }

    /// # Safety
    /// `this` is a live object of this type.
    unsafe fn value<'a>(this: *mut c_void) -> &'a T {
        // SAFETY: the caller's.
        unsafe { &(*this.cast::<Self>()).value }
    }

    unsafe extern "system" fn add_ref(this: *mut c_void) -> u32 {
        // SAFETY: Slang calls this on a live object it holds a reference to.
        unsafe { (*this.cast::<Self>()).refs.fetch_add(1, Ordering::Relaxed) + 1 }
    }

    unsafe extern "system" fn release(this: *mut c_void) -> u32 {
        // SAFETY: Slang gives up one of its references; the last frees the box `into_raw` made.
        unsafe {
            let left = (*this.cast::<Self>()).refs.fetch_sub(1, Ordering::Release) - 1;
            if left == 0 {
                fence(Ordering::Acquire);
                drop(Box::from_raw(this.cast::<Self>()));
            }
            left
        }
    }

    /// `queryInterface` for an object of the interfaces `ids`.
    ///
    /// # Safety
    /// Slang's: `this` is live, `id` valid and `out` writable.
    unsafe fn query(
        this: *mut c_void,
        id: *const sys::SlangUUID,
        out: *mut *mut c_void,
        ids: &[sys::SlangUUID],
    ) -> Result_ {
        // SAFETY: the caller's.
        unsafe {
            if ids.iter().any(|k| same(k, &*id)) {
                Self::add_ref(this);
                *out = this;
                OK
            } else {
                *out = ptr::null_mut();
                E_NO_INTERFACE
            }
        }
    }
}

/// A blob's bytes, and how many of them it reports: a string's blob holds a nul after them.
struct Bytes {
    bytes: Box<[u8]>,
    len: usize,
}

type Blob = Object<BlobVtbl, Bytes>;

static BLOB_VTBL: BlobVtbl = BlobVtbl {
    unknown: UnknownVtbl {
        query_interface: blob_query,
        add_ref: Blob::add_ref,
        release: Blob::release,
    },
    get_buffer_pointer: blob_pointer,
    get_buffer_size: blob_size,
};

unsafe extern "system" fn blob_query(
    this: *mut c_void,
    id: *const sys::SlangUUID,
    out: *mut *mut c_void,
) -> Result_ {
    // SAFETY: Slang's arguments.
    unsafe { Blob::query(this, id, out, &[UNKNOWN, BLOB]) }
}

unsafe extern "system" fn blob_pointer(this: *mut c_void) -> *const c_void {
    // SAFETY: Slang calls this on a live blob.
    unsafe { Blob::value(this) }.bytes.as_ptr().cast()
}

unsafe extern "system" fn blob_size(this: *mut c_void) -> usize {
    // SAFETY: Slang calls this on a live blob.
    unsafe { Blob::value(this) }.len
}

/// A new blob of `bytes`, holding one reference.
pub(super) fn blob(bytes: Vec<u8>) -> *mut c_void {
    let len = bytes.len();
    Blob::into_raw(
        &BLOB_VTBL,
        Bytes {
            bytes: bytes.into(),
            len,
        },
    )
}

/// Puts a new blob of `bytes` in `out`.
///
/// # Safety
/// `out` is writable.
unsafe fn give_bytes(bytes: Vec<u8>, out: *mut *mut c_void) -> Result_ {
    // SAFETY: the caller's.
    unsafe { *out = blob(bytes) };
    OK
}

/// Puts a new blob of `text`, nul-terminated as Slang reads strings, in `out`.
///
/// # Safety
/// `out` is writable.
unsafe fn give_text(text: &str, out: *mut *mut c_void) -> Result_ {
    let mut bytes = Vec::with_capacity(text.len() + 1);
    bytes.extend_from_slice(text.as_bytes());
    bytes.push(0);
    // SAFETY: the caller's.
    unsafe {
        *out = Blob::into_raw(
            &BLOB_VTBL,
            Bytes {
                bytes: bytes.into(),
                len: text.len(),
            },
        );
    }
    OK
}

#[repr(C)]
struct FileSystemVtbl {
    unknown: UnknownVtbl,
    cast_as: unsafe extern "system" fn(*mut c_void, *const sys::SlangUUID) -> *mut c_void,
    load_file: unsafe extern "system" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Result_,
    get_file_unique_identity:
        unsafe extern "system" fn(*mut c_void, *const c_char, *mut *mut c_void) -> Result_,
    calc_combined_path: unsafe extern "system" fn(
        *mut c_void,
        sys::SlangPathType,
        *const c_char,
        *const c_char,
        *mut *mut c_void,
    ) -> Result_,
    get_path_type:
        unsafe extern "system" fn(*mut c_void, *const c_char, *mut sys::SlangPathType) -> Result_,
    get_path:
        unsafe extern "system" fn(*mut c_void, i32, *const c_char, *mut *mut c_void) -> Result_,
    clear_cache: unsafe extern "system" fn(*mut c_void),
    enumerate_path_contents:
        unsafe extern "system" fn(*mut c_void, *const c_char, *mut c_void, *mut c_void) -> Result_,
    get_os_path_kind: unsafe extern "system" fn(*mut c_void) -> u8,
}

/// The mounts as one target's sessions see them, and what the sessions read through them.
pub(super) struct View {
    pub(super) mounts: Arc<Mounts>,
    pub(super) target: Target,
    pub(super) reads: Arc<Mutex<Reads>>,
    pub(super) asked: Arc<Mutex<Asked>>,
}

/// The virtual paths the session of a view asked about.
#[derive(Default)]
pub(super) struct Asked {
    pub(super) paths: HashSet<String>,
    /// The session loads a serialized module: what it asks about is no lookup of the sources'.
    pub(super) paused: bool,
}

impl View {
    /// The file or directory at the virtual `path`, which this records in [`Asked`].
    fn resolve(&self, path: &str) -> Option<Source> {
        let found = self.mounts.find(path, self.target);
        let path = simplify(path);
        let mut asked = self.asked.lock().expect("asked");
        // No mount holds a relative path.
        if asked.paused || !path.starts_with('/') {
            return found;
        }
        asked.paths.insert(path.clone());
        self.reads
            .lock()
            .expect("reads")
            .resolved
            .insert((self.target, path), found.clone());
        found
    }
}

/// A virtual path a session asked about, by target, and the file or directory it resolved to.
pub(super) type Resolved = (Target, String, Option<Source>);

/// What sessions read: what each virtual path they asked about resolved to, and each file as
/// they first read it, which they are given every time after. The modules they hold were
/// parsed from those files, and their imports resolved as those paths did.
pub(super) struct Reads {
    pub(super) mounts: Arc<Mounts>,
    resolved: HashMap<(Target, String), Option<Source>>,
    files: HashMap<Source, (blake3::Hash, Arc<[u8]>)>,
}

impl Reads {
    /// Of sessions that have read nothing yet.
    pub(super) fn new(mounts: &Arc<Mounts>) -> Arc<Mutex<Self>> {
        Arc::new(Mutex::new(Self {
            mounts: Arc::clone(mounts),
            resolved: HashMap::new(),
            files: HashMap::new(),
        }))
    }

    /// `source` as the sessions first read it.
    pub(super) fn bytes(&mut self, source: &Source) -> std::io::Result<Arc<[u8]>> {
        if let Some((_, bytes)) = self.files.get(source) {
            return Ok(Arc::clone(bytes));
        }
        let bytes: Arc<[u8]> = fs::read(self.mounts.file(source))?.into();
        self.files
            .insert(source.clone(), (blake3::hash(&bytes), Arc::clone(&bytes)));
        Ok(bytes)
    }

    /// The text of `source` as the sessions first read it.
    pub(super) fn text(&mut self, source: &Source) -> Result<String, String> {
        let bytes = self
            .bytes(source)
            .map_err(|e| format!("{}: {e}", self.mounts.file(source).display()))?;
        String::from_utf8(bytes.to_vec())
            .map_err(|_| format!("{} is not UTF-8", self.mounts.file(source).display()))
    }

    /// The hash of `source` as the sessions read it, if they did.
    pub(super) fn hash(&self, source: &Source) -> Option<blake3::Hash> {
        self.files.get(source).map(|(h, _)| *h)
    }

    /// Each of `sources` with that hash, if the sessions read them all.
    pub(super) fn hashes(&self, sources: &[Source]) -> Option<BTreeMap<Source, blake3::Hash>> {
        let hashes = sources.iter().map(|s| Some((s.clone(), self.hash(s)?)));
        hashes.collect()
    }

    /// Whether every path resolves, and every file holds, what the sessions read, so their
    /// modules are what parsing the sources now would give.
    pub(super) fn current(&self) -> bool {
        self.resolved
            .iter()
            .all(|((target, path), found)| self.mounts.find(path, *target) == *found)
            && self
                .files
                .iter()
                .all(|(source, (hash, _))| file_hash(&self.mounts.file(source)) == Some(*hash))
    }

    /// Each virtual path the sessions asked about and what it resolved to.
    pub(super) fn resolved(&self) -> impl Iterator<Item = Resolved> {
        self.resolved
            .iter()
            .map(|((target, path), found)| (*target, path.clone(), found.clone()))
    }
}

type FileSystem = Object<FileSystemVtbl, View>;

static FILE_SYSTEM_VTBL: FileSystemVtbl = FileSystemVtbl {
    unknown: UnknownVtbl {
        query_interface: fs_query,
        add_ref: FileSystem::add_ref,
        release: FileSystem::release,
    },
    cast_as: fs_cast_as,
    load_file: fs_load_file,
    get_file_unique_identity: fs_identity,
    calc_combined_path: fs_combine,
    get_path_type: fs_path_type,
    get_path: fs_get_path,
    clear_cache: fs_clear_cache,
    enumerate_path_contents: fs_enumerate,
    get_os_path_kind: fs_os_path_kind,
};

const FILE_SYSTEM_IDS: [sys::SlangUUID; 4] = [UNKNOWN, CASTABLE, FILE_SYSTEM, FILE_SYSTEM_EXT];

/// A new file system over `view`, holding one reference.
pub(super) fn file_system(view: View) -> *mut c_void {
    FileSystem::into_raw(&FILE_SYSTEM_VTBL, view)
}

/// # Safety
/// `p` is null or a nul-terminated string that outlives `'a`.
unsafe fn text<'a>(p: *const c_char) -> Option<&'a str> {
    // SAFETY: the caller's.
    (!p.is_null())
        .then(|| unsafe { CStr::from_ptr(p) }.to_str().ok())
        .flatten()
}

unsafe extern "system" fn fs_query(
    this: *mut c_void,
    id: *const sys::SlangUUID,
    out: *mut *mut c_void,
) -> Result_ {
    // SAFETY: Slang's arguments.
    unsafe { FileSystem::query(this, id, out, &FILE_SYSTEM_IDS) }
}

unsafe extern "system" fn fs_cast_as(this: *mut c_void, id: *const sys::SlangUUID) -> *mut c_void {
    // SAFETY: Slang passes a valid id.
    let id = unsafe { &*id };
    if FILE_SYSTEM_IDS.iter().any(|k| same(k, id)) {
        this
    } else {
        ptr::null_mut()
    }
}

unsafe extern "system" fn fs_load_file(
    this: *mut c_void,
    path: *const c_char,
    out: *mut *mut c_void,
) -> Result_ {
    // SAFETY: Slang's arguments: a live file system, a path and an out pointer.
    unsafe {
        *out = ptr::null_mut();
        let view = FileSystem::value(this);
        let Some(source) = text(path).and_then(|p| view.resolve(p)) else {
            return E_NOT_FOUND;
        };
        let read = view.reads.lock().expect("reads").bytes(&source);
        match read {
            Ok(bytes) => give_bytes(bytes.to_vec(), out),
            Err(_) => E_NOT_FOUND,
        }
    }
}

/// A virtual path names one file of a session, and its identity is its simplified spelling.
unsafe extern "system" fn fs_identity(
    _: *mut c_void,
    path: *const c_char,
    out: *mut *mut c_void,
) -> Result_ {
    // SAFETY: Slang's arguments.
    unsafe {
        match text(path) {
            Some(path) => give_text(&simplify(path), out),
            None => E_INVALID_ARG,
        }
    }
}

unsafe extern "system" fn fs_combine(
    _: *mut c_void,
    from_type: sys::SlangPathType,
    from: *const c_char,
    path: *const c_char,
    out: *mut *mut c_void,
) -> Result_ {
    // SAFETY: Slang's arguments.
    unsafe {
        let (Some(from), Some(path)) = (text(from), text(path)) else {
            return E_INVALID_ARG;
        };
        let dir = match from_type {
            sys::SlangPathType::SLANG_PATH_TYPE_DIRECTORY => from,
            sys::SlangPathType::SLANG_PATH_TYPE_FILE => {
                from.rsplit_once(['/', '\\']).map_or("", |(dir, _)| dir)
            }
            _ => return E_INVALID_ARG,
        };
        let path = simplify(path);
        let combined = if path.starts_with('/') || dir.is_empty() {
            path
        } else {
            simplify(&format!("{dir}/{path}"))
        };
        give_text(&combined, out)
    }
}

unsafe extern "system" fn fs_path_type(
    this: *mut c_void,
    path: *const c_char,
    out: *mut sys::SlangPathType,
) -> Result_ {
    // SAFETY: Slang's arguments.
    unsafe {
        let view = FileSystem::value(this);
        let Some(path) = text(path) else {
            return E_INVALID_ARG;
        };
        let kind = if view.mounts.holds_mounts(path) {
            sys::SlangPathType::SLANG_PATH_TYPE_DIRECTORY
        } else {
            match view.resolve(path) {
                Some(found) if view.mounts.file(&found).is_dir() => {
                    sys::SlangPathType::SLANG_PATH_TYPE_DIRECTORY
                }
                Some(_) => sys::SlangPathType::SLANG_PATH_TYPE_FILE,
                None => return E_NOT_FOUND,
            }
        };
        *out = kind;
        OK
    }
}

/// Every kind of path but the operating system's, which a file system of `OSPathKind::None`
/// has none of, is the simplified virtual path.
unsafe extern "system" fn fs_get_path(
    _: *mut c_void,
    kind: i32,
    path: *const c_char,
    out: *mut *mut c_void,
) -> Result_ {
    const OPERATING_SYSTEM: i32 = 3;
    // SAFETY: Slang's arguments.
    unsafe {
        match text(path) {
            _ if kind == OPERATING_SYSTEM => E_NOT_IMPLEMENTED,
            Some(path) => give_text(&simplify(path), out),
            None => E_INVALID_ARG,
        }
    }
}

unsafe extern "system" fn fs_clear_cache(_: *mut c_void) {}

unsafe extern "system" fn fs_enumerate(
    _: *mut c_void,
    _: *const c_char,
    _: *mut c_void,
    _: *mut c_void,
) -> Result_ {
    E_NOT_IMPLEMENTED
}

/// `OSPathKind::None`: no path maps to the operating system's file system.
unsafe extern "system" fn fs_os_path_kind(_: *mut c_void) -> u8 {
    0
}
