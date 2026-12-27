//! Where cooked scenes stay from run to run, since displaced ones are slow to cook.
//! Each build of the cook has a directory of its own, so a run never renders what other code
//! cooked, whether an edit raised its class's version or not.

use std::fs::{self, File};
use std::io;
use std::path::{Path, PathBuf};

use test_util::dirs::{self, STORE_AGE, STORE_BYTES};

use crate::scene;

/// Names orr_cook's compiled library, which changes with its code and that of the crates under it.
const LIBRARY_VAR: &str = "ORR_COOK_LIBRARY";

/// This build's directory, once what no run has used lately is gone from every build's.
pub(crate) fn directory() -> io::Result<PathBuf> {
    let root = dirs::store("ORR_TEST_COOK_CACHE", "test-cooks");
    trim(&root);
    // Where Bazel doesn't give it, this program stands in, which changes with more.
    let library = std::env::var_os(LIBRARY_VAR)
        .map(PathBuf::from)
        .filter(|f| f.exists());
    let code = library.map_or_else(std::env::current_exe, Ok)?;
    let dir = root.join(&scene::hash(&code)?[..16]);
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

/// Holds `dir` until it's dropped: programs that cook the same scene at once would write the same
/// files.
pub(crate) fn lock(dir: &Path) -> io::Result<File> {
    let file = File::create(dir.join("lock"))?;
    file.lock()?;
    Ok(file)
}

fn trim(root: &Path) {
    let within = |dir: &Path| fs::read_dir(dir).into_iter().flatten().flatten();
    let files = within(root)
        .flat_map(|build| within(&build.path()))
        .filter_map(|file| {
            let meta = file.metadata().ok()?;
            Some((meta.modified().ok()?, meta.len(), file.path()))
        })
        .collect();
    orr_shaders::lru::trim(files, STORE_AGE, STORE_BYTES);
    for build in within(root) {
        // Fails on one with files left.
        let _ = fs::remove_dir(build.path());
    }
}
