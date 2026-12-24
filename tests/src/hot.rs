//! Copies of compiled kernels that hot reload tests can edit the sources of.

use std::fs;
use std::path::{Path, PathBuf};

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
        let built = manifest.parent().expect("the manifest's directory");
        let read = json(&manifest);
        let root = ["recipe", "linked_recipe"]
            .iter()
            .filter_map(|r| read[r]["mounts"].as_array())
            .flatten()
            .filter_map(|m| m["dir"].as_str())
            .find(|dir| real_path(Path::new(dir)).join(file).is_file())
            .unwrap_or_else(|| panic!("{} has no root with {file}", manifest.display()));
        let dir = test_util::dirs::scratch().join("hot").join(file);
        let (src, out) = (dir.join("src"), dir.join("out"));
        let _ = fs::remove_dir_all(&dir);
        copy(&real_path(Path::new(root)), &src, &[]);
        let own = Path::new(module.manifest).parent().expect("the same");
        copy(built, &out, &[(Path::new(root), &src), (own, &out)]);
        let manifest = out.join(manifest.file_name().expect("the manifest's name"));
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

fn json(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{}: {e}", path.display()))
}

/// Copies the files under `from` to `to`, the paths in its JSON files that are under the first of
/// a pair of `moved` put under the second.
fn copy(from: &Path, to: &Path, moved: &[(&Path, &Path)]) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap_or_else(|e| panic!("{}: {e}", from.display())) {
        let path = entry.unwrap().path();
        let target = to.join(path.file_name().expect("an entry's name"));
        if path.is_dir() {
            copy(&path, &target, moved);
        } else if !moved.is_empty() && path.extension().is_some_and(|e| e == "json") {
            let mut value = json(&path);
            rename(&mut value, moved);
            fs::write(&target, value.to_string()).unwrap();
        } else {
            // Not fs::copy, which would keep a build output read-only.
            fs::write(&target, fs::read(&path).unwrap()).unwrap();
        }
    }
}

fn rename(value: &mut Value, moved: &[(&Path, &Path)]) {
    match value {
        Value::String(s) => {
            let new = moved.iter().find_map(|(from, to)| {
                Some(to.join(Path::new(s.as_str()).strip_prefix(from).ok()?))
            });
            if let Some(new) = new {
                *s = new.to_str().expect("a UTF-8 path").to_owned();
            }
        }
        Value::Array(values) => values.iter_mut().for_each(|v| rename(v, moved)),
        Value::Object(fields) => fields.values_mut().for_each(|v| rename(v, moved)),
        _ => {}
    }
}
