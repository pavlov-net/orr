//! The folders Metal leaves behind when a compile records its binaries.
//!
//! Metal's compiler service makes a folder `gpuarchiver-<random>` for each compile whose compiler
//! has a pipeline data set serializer. It lies in the user's cache directory, where the service
//! never removes it (macOS 27.2). Every program without a bundle identifier shares that
//! directory, and Metal doesn't say which folder a compile got. So the compile puts a [`Mark`] in
//! the name of its first function, which Metal writes into the folder's files, and [`Scratch`]
//! removes the new folder that holds the mark. None of this is documented: where Metal does it
//! differently, no folder holds the mark and none is removed.

use std::collections::HashSet;
use std::ffi::{CStr, OsStr, OsString};
use std::os::unix::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use objc2::rc::Retained;
use objc2_foundation::{NSBundle, NSCopying, NSString};
use objc2_metal::{
    MTL4BinaryFunctionDescriptor, MTL4ComputePipelineDescriptor, MTL4FunctionDescriptor,
    MTL4LibraryFunctionDescriptor, MTL4MeshRenderPipelineDescriptor, MTL4RenderPipelineDescriptor,
    MTL4SpecializedFunctionDescriptor,
};

/// Text that only one compile on this machine has: its process, the time and a count.
#[derive(Clone, Copy)]
pub(super) struct Mark([u8; Mark::LEN]);

impl Mark {
    pub(super) const LEN: usize = 32;

    pub(super) fn new() -> Self {
        static NEXT: AtomicU32 = AtomicU32::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        let nanos = now.map_or(0, |t| t.as_nanos() as u64);
        let text = format!("{:08x}{nanos:016x}{n:08x}", std::process::id());
        Self(text.as_bytes().try_into().expect("a mark's length"))
    }

    pub(super) fn from_bytes(bytes: [u8; Self::LEN]) -> Self {
        Self(bytes)
    }

    pub(super) fn as_bytes(&self) -> &[u8; Self::LEN] {
        &self.0
    }

    /// Puts the mark in the name of the first function of `desc`, which was `function`. An
    /// archive finds the function by that name only.
    pub(super) fn name(&self, desc: &dyn FirstFunction, function: &MTL4FunctionDescriptor) {
        let specialized = match function.downcast_ref::<MTL4SpecializedFunctionDescriptor>() {
            Some(s) => s.copy(),
            None => {
                let s = MTL4SpecializedFunctionDescriptor::new();
                s.setFunctionDescriptor(Some(function));
                s
            }
        };
        // Tools show the function by this name, so it starts with the function's own.
        let own = (specialized.functionDescriptor())
            .and_then(|f| f.downcast::<MTL4LibraryFunctionDescriptor>().ok())
            .and_then(|f| f.name())
            .map_or_else(String::new, |n| n.to_string());
        let name = format!("{own}_{}", String::from_utf8_lossy(&self.0));
        specialized.setSpecializedName(Some(&NSString::from_str(&name)));
        desc.set_first_function(&specialized);
    }
}

/// A descriptor of something that compiles, by the function it always has.
pub(super) trait FirstFunction {
    fn first_function(&self) -> Option<Retained<MTL4FunctionDescriptor>>;
    fn set_first_function(&self, function: &MTL4FunctionDescriptor);
}

impl FirstFunction for MTL4ComputePipelineDescriptor {
    fn first_function(&self) -> Option<Retained<MTL4FunctionDescriptor>> {
        self.computeFunctionDescriptor()
    }

    fn set_first_function(&self, function: &MTL4FunctionDescriptor) {
        self.setComputeFunctionDescriptor(Some(function));
    }
}

impl FirstFunction for MTL4BinaryFunctionDescriptor {
    fn first_function(&self) -> Option<Retained<MTL4FunctionDescriptor>> {
        Some(self.functionDescriptor())
    }

    fn set_first_function(&self, function: &MTL4FunctionDescriptor) {
        self.setFunctionDescriptor(function);
    }
}

impl FirstFunction for MTL4MeshRenderPipelineDescriptor {
    fn first_function(&self) -> Option<Retained<MTL4FunctionDescriptor>> {
        self.meshFunctionDescriptor()
    }

    fn set_first_function(&self, function: &MTL4FunctionDescriptor) {
        self.setMeshFunctionDescriptor(Some(function));
    }
}

impl FirstFunction for MTL4RenderPipelineDescriptor {
    fn first_function(&self) -> Option<Retained<MTL4FunctionDescriptor>> {
        self.vertexFunctionDescriptor()
    }

    fn set_first_function(&self, function: &MTL4FunctionDescriptor) {
        self.setVertexFunctionDescriptor(Some(function));
    }
}

/// Removes the folder of the compile with `mark` when dropped, which has to be after the
/// compile's serializer: until then Metal may read the folder again.
pub(super) struct Scratch {
    mark: Mark,
    dir: Option<PathBuf>,
    /// The folders from before the compile.
    others: HashSet<OsString>,
}

impl Scratch {
    pub(super) fn new(mark: Mark) -> Self {
        let dir = archiver_dir();
        let others = dir.iter().flat_map(|d| folders(d)).collect();
        Self { mark, dir, others }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let Some(dir) = &self.dir else { return };
        let ours = folders(dir)
            .filter(|name| !self.others.contains(name))
            .map(|name| dir.join(name))
            .find(|folder| holds(folder, self.mark.as_bytes()));
        if let Some(folder) = ours
            && let Err(e) = std::fs::remove_dir_all(&folder)
        {
            log::warn!("Metal's scratch folder {}: {e}", folder.display());
        }
    }
}

/// Where the compiler service makes this process's folders.
fn archiver_dir() -> Option<PathBuf> {
    let mut path = [0u8; libc::PATH_MAX as usize];
    // SAFETY: writes at most the given length, with a terminator.
    unsafe {
        libc::confstr(
            libc::_CS_DARWIN_USER_CACHE_DIR,
            path.as_mut_ptr().cast(),
            path.len(),
        )
    };
    let path = CStr::from_bytes_until_nul(&path).ok()?;
    if path.is_empty() {
        return None;
    }
    let mut dir = PathBuf::from(OsStr::from_bytes(path.to_bytes()));
    if let Some(id) = NSBundle::mainBundle().bundleIdentifier() {
        dir.push(id.to_string());
    }
    dir.push("com.apple.gpuarchiver");
    Some(dir)
}

/// The names of the service's folders in `dir`; none before the first compile makes it.
fn folders(dir: &Path) -> impl Iterator<Item = OsString> + use<> {
    let entries = std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries
        .map(|e| e.file_name())
        .filter(|name| name.as_bytes().starts_with(b"gpuarchiver-"))
}

/// A file in a directory of `folder` holds `mark`. Another compile may be writing the folder, or
/// removing it.
fn holds(folder: &Path, mark: &[u8]) -> bool {
    let entries = |dir: &Path| std::fs::read_dir(dir).into_iter().flatten().flatten();
    entries(folder)
        .flat_map(|d| entries(&d.path()))
        .filter_map(|f| std::fs::read(f.path()).ok())
        .any(|bytes| bytes.windows(mark.len()).any(|w| w == mark))
}
