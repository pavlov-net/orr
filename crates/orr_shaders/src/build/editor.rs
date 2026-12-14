//! What an editor's Slang language server, slangd, needs to read the workspace's modules as its
//! builds do.

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use super::compile::canonical_lossy;
use super::{Error, Manifest, SLANG_STD};

/// The roots, language version and language server of the builds whose manifests it is made
/// from. slangd takes plain search paths only, so the roots with a prefix need a directory that
/// holds each at its prefix's path, which is then one search path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Editor {
    /// Each root with a prefix: the path its prefix names (`orr_scene`, or `a/b` for `a.b`) and
    /// its directory.
    pub prefixed: Vec<(PathBuf, PathBuf)>,
    /// The prefixes that builds mount at different directories, as test crates do with their
    /// fixtures, with those directories. One search path can't give each build its own, so
    /// these have none.
    pub conflicting: Vec<(PathBuf, Vec<PathBuf>)>,
    /// The roots without a prefix, each a search path.
    pub search: Vec<PathBuf>,
    /// The language version the sessions parse, as `-std` takes it.
    pub std: &'static str,
    /// slangd of the Vulkan SDK whose Slang the builds load.
    pub slangd: PathBuf,
}

impl Editor {
    /// The union of what the builds of `manifests` mount, each directory once, but for those in
    /// `outputs`: build output, such as the copies of sources that tests edit, which an editor
    /// never opens. Fails when the builds load different Slang libraries.
    ///
    /// # Panics
    ///
    /// When `manifests` is empty.
    pub fn new(manifests: &[Manifest], outputs: &[&Path]) -> Result<Self, Error> {
        let outputs: Vec<PathBuf> = outputs.iter().map(|o| canonical_lossy(o)).collect();
        let mut dirs: BTreeMap<PathBuf, BTreeSet<PathBuf>> = BTreeMap::new();
        let mut search: Vec<PathBuf> = Vec::new();
        for m in manifests
            .iter()
            .flat_map(|m| m.recipe.mounts.iter().chain(m.linked_recipe.mounts.iter()))
            .filter(|m| !outputs.iter().any(|o| m.dir.starts_with(o)))
        {
            if m.prefixed() {
                let at = PathBuf::from(m.at.trim_start_matches('/'));
                dirs.entry(at).or_default().insert(m.dir.clone());
            } else if m.search && !search.contains(&m.dir) {
                search.push(m.dir.clone());
            }
        }
        let (prefixed, conflicting): (Vec<_>, Vec<_>) =
            dirs.into_iter().partition(|(_, dirs)| dirs.len() == 1);
        let prefixed = prefixed
            .into_iter()
            .filter_map(|(at, dirs)| Some((at, dirs.into_iter().next()?)))
            .collect();
        let conflicting = conflicting
            .into_iter()
            .map(|(at, dirs)| (at, dirs.into_iter().collect()))
            .collect();
        let library = &manifests
            .first()
            .expect("some build compiles Slang")
            .library;
        if let Some(other) = manifests.iter().find(|m| m.library != *library) {
            return Err(Error::Manifest {
                path: other.library.clone(),
                message: format!(
                    "builds load two Slang libraries: {} and {}",
                    library.display(),
                    other.library.display()
                ),
            });
        }
        Ok(Self {
            prefixed,
            conflicting,
            search,
            std: SLANG_STD,
            slangd: slangd(library),
        })
    }
}

/// slangd beside the Slang library at `library`, in the SDK's `bin/`: the library is in
/// `bin/` on Windows and `lib/` elsewhere.
fn slangd(library: &Path) -> PathBuf {
    library
        .parent()
        .and_then(Path::parent)
        .expect("the Slang library lies in its SDK's bin or lib directory")
        .join("bin")
        .join(format!("slangd{}", std::env::consts::EXE_SUFFIX))
}
