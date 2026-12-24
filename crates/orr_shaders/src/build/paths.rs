//! The paths a build writes into its outputs.
//!
//! Outputs name the sources, generated modules and Slang library that compiling a kernel later
//! reads. By default they hold absolute paths. `ORR_PATH_MAP` gives the directories they are in
//! other names, relative to the directory the program runs in, so that every checkout's outputs
//! are the same bytes and a cache can share them: `<dir>=<name>` entries, `;`-separated. A path
//! is written under the first `<dir>` that holds it, and read back from the first whose file
//! exists. Without the variable, as in a program the build made, a relative path is under the
//! working directory.
//!
//! No path is resolved through symbolic links but at a `..`, so a source a build system links
//! into a directory of its own keeps its place beside the others there.

use std::env;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

/// `ORR_PATH_MAP`'s entries, in order.
fn map() -> &'static [(PathBuf, PathBuf)] {
    static MAP: OnceLock<Vec<(PathBuf, PathBuf)>> = OnceLock::new();
    MAP.get_or_init(|| {
        env::var("ORR_PATH_MAP").map_or_else(|_| Vec::new(), |entries| parse(&entries))
    })
}

fn parse(entries: &str) -> Vec<(PathBuf, PathBuf)> {
    entries
        .split(';')
        .filter_map(|entry| entry.rsplit_once('='))
        .map(|(dir, name)| (PathBuf::from(dir), PathBuf::from(name)))
        .collect()
}

/// `path` as outputs hold it.
pub(super) fn portable(path: &Path) -> PathBuf {
    rename(map(), path)
}

fn rename(map: &[(PathBuf, PathBuf)], path: &Path) -> PathBuf {
    let Some((name, rest)) = map
        .iter()
        .find_map(|(dir, name)| Some((name, path.strip_prefix(dir).ok()?)))
    else {
        return path.to_path_buf();
    };
    let parts: Vec<_> = name
        .components()
        .chain(rest.components())
        .map(|c| c.as_os_str().to_string_lossy())
        .collect();
    PathBuf::from(parts.join("/"))
}

/// The file or directory that `path` names, absolute and without `.` and `..`. `path` is one a
/// build wrote, as [`ShaderModule::manifest`](crate::ShaderModule::manifest) and the paths in the
/// manifest are, which is relative where the build system shares what it builds between checkouts.
pub fn real(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return fold(path);
    }
    mapped(path).unwrap_or_else(|| absolute(path))
}

/// The file or directory that `ORR_PATH_MAP` has `path` name, if one exists.
pub(super) fn mapped(path: &Path) -> Option<PathBuf> {
    find(map(), path)
}

fn find(map: &[(PathBuf, PathBuf)], path: &Path) -> Option<PathBuf> {
    map.iter()
        .filter_map(|(dir, name)| Some(absolute(&dir.join(path.strip_prefix(name).ok()?))))
        .find(|p| p.exists())
}

fn absolute(path: &Path) -> PathBuf {
    fold(&std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf()))
}

/// `path` without `.` and `..`: the parent of a symbolic link is that of the directory it
/// leads to.
fn fold(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                if let Ok(target) = out.read_link() {
                    let target = out
                        .parent()
                        .map_or_else(|| target.clone(), |dir| dir.join(&target));
                    out = fold(&target);
                }
                out.pop();
            }
            part => out.push(part),
        }
    }
    out
}

/// Serde's form of a path in an output: [`portable`] written, [`real`] read.
pub(super) mod serde {
    use std::path::{Path, PathBuf};

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::super::vfs;
    use super::{portable, real};

    /// A value that holds paths.
    pub(in super::super) trait Paths: Clone {
        /// It with each path as `f` gives it.
        fn map(self, f: fn(&Path) -> PathBuf) -> Self;
    }

    impl Paths for PathBuf {
        fn map(self, f: fn(&Path) -> PathBuf) -> Self {
            f(&self)
        }
    }

    impl<P: Paths> Paths for Option<P> {
        fn map(self, f: fn(&Path) -> PathBuf) -> Self {
            self.map(|p| p.map(f))
        }
    }

    impl<P: Paths> Paths for Vec<P> {
        fn map(self, f: fn(&Path) -> PathBuf) -> Self {
            self.into_iter().map(|p| p.map(f)).collect()
        }
    }

    /// A linked type, its module's file and what it declares.
    impl Paths for (String, PathBuf, u32) {
        fn map(self, f: fn(&Path) -> PathBuf) -> Self {
            (self.0, f(&self.1), self.2)
        }
    }

    impl Paths for vfs::Resolved {
        fn map(self, f: fn(&Path) -> PathBuf) -> Self {
            (self.0, self.1, self.2.map(|p| f(&p)))
        }
    }

    pub(in super::super) fn serialize<P: Paths + Serialize, S: Serializer>(
        paths: &P,
        out: S,
    ) -> Result<S::Ok, S::Error> {
        paths.clone().map(portable).serialize(out)
    }

    pub(in super::super) fn deserialize<'a, P: Paths + Deserialize<'a>, D: Deserializer<'a>>(
        from: D,
    ) -> Result<P, D::Error> {
        P::deserialize(from).map(|paths| paths.map(real))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    /// Outputs name a source alike wherever the build ran, and it is found again there.
    #[test]
    fn mapped_paths_are_found_again() {
        let dir = env::temp_dir().join(format!("orr-paths-{}", std::process::id()));
        let own = dir.join("out/crate");
        let sdk = dir.join("external/sdk");
        for d in [&own.join("src"), &sdk] {
            fs::create_dir_all(d).unwrap();
        }
        fs::write(own.join("src/a.slang"), "").unwrap();
        fs::write(sdk.join("lib"), "").unwrap();
        let map = parse(&format!(
            "{}=crates/a;{}=..;{}=",
            own.display(),
            dir.join("external").display(),
            dir.display()
        ));
        for (path, name) in [
            (own.join("src/a.slang"), "crates/a/src/a.slang"),
            (sdk.join("lib"), "../sdk/lib"),
        ] {
            assert_eq!(rename(&map, &path), Path::new(name));
            assert_eq!(find(&map, Path::new(name)), Some(path));
        }
        let elsewhere = Path::new("/elsewhere/b.slang");
        assert_eq!(rename(&map, elsewhere), elsewhere);
        assert_eq!(fold(&own.join("./../x/../../b")), dir.join("b"));
        fs::remove_dir_all(&dir).unwrap();
    }
}
