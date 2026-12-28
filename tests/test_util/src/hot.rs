//! Copies of compiled kernels that hot reload tests can edit the sources of.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};

use orr_shaders::ShaderModule;
use orr_shaders::build::real_path;
use serde_json::Value;

/// A build's outputs copied to a directory of the test's own, with the Slang files of one of its
/// shader roots beside them, so that a test edits neither the checkout nor what a build made.
pub struct Editable {
    /// The copy of the shader root.
    pub src: PathBuf,
    manifest: &'static str,
}

impl Editable {
    /// The build that made `module`, and its shader root that has `file`.
    pub fn new(module: &ShaderModule, file: &str) -> Self {
        let manifest = real_path(Path::new(module.manifest));
        let text = fs::read(&manifest).unwrap_or_else(|e| panic!("{}: {e}", manifest.display()));
        let mut json: Value = serde_json::from_slice(&text).expect("a manifest");
        let mut dirs: Vec<&mut Value> = json
            .as_object_mut()
            .expect("a manifest")
            .iter_mut()
            .filter(|(name, _)| ["recipe", "linked_recipe"].contains(&name.as_str()))
            .filter_map(|(_, recipe)| recipe["mounts"].as_array_mut())
            .flatten()
            .map(|mount| &mut mount["dir"])
            .collect();
        let path = |dir: &Value| PathBuf::from(dir.as_str().expect("a directory"));
        let root = dirs
            .iter()
            .map(|dir| path(dir))
            .find(|dir| real_path(dir).join(file).is_file())
            .unwrap_or_else(|| panic!("{} has no root with {file}", manifest.display()));

        // Tests of one process run at once, and several may edit the same file.
        static MADE: AtomicU32 = AtomicU32::new(0);
        let nth = MADE.fetch_add(1, Ordering::Relaxed);
        let dir = crate::dirs::scratch().join(format!("hot/{nth}"));
        let (src, out) = (dir.join("src"), dir.join("out"));
        let _ = fs::remove_dir_all(&dir);
        copy(&real_path(&root), &src);
        copy(manifest.parent().expect("the manifest's directory"), &out);
        let own = Path::new(module.manifest).parent().expect("the same");
        for dir in &mut dirs {
            let old = path(dir);
            let moved = [(root.as_path(), &src), (own, &out)]
                .into_iter()
                .find_map(|(from, to)| Some(to.join(old.strip_prefix(from).ok()?)));
            if let Some(new) = moved {
                **dir = new.to_str().expect("a UTF-8 path").into();
            }
        }
        let manifest = out.join(manifest.file_name().expect("the manifest's name"));
        fs::write(&manifest, json.to_string()).unwrap();
        let manifest = manifest.to_str().expect("a UTF-8 path").to_owned();
        Self {
            src,
            manifest: manifest.leak(),
        }
    }

    /// `module` of the build, compiled from the copies.
    pub fn module(&self, module: &ShaderModule) -> &'static ShaderModule {
        Box::leak(Box::new(ShaderModule {
            manifest: self.manifest,
            ..*module
        }))
    }
}

/// Copies the files under `from` to `to`.
fn copy(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap_or_else(|e| panic!("{}: {e}", from.display())) {
        let path = entry.unwrap().path();
        let target = to.join(path.file_name().expect("an entry's name"));
        if path.is_dir() {
            copy(&path, &target);
        } else {
            // Not fs::copy, which would keep a build output read-only.
            fs::write(&target, fs::read(&path).unwrap()).unwrap();
        }
    }
}
