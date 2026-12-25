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

use std::cell::RefCell;
use std::env;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, OnceLock};

use super::roots::Mounts;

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

/// `dir` with a leading `~` as the user's home directory, or none if the user has none. Bazel's
/// build scripts get the kernel store so, as its cache compares their variables between users.
pub(super) fn from_home(dir: PathBuf) -> Option<PathBuf> {
    match dir.strip_prefix("~") {
        Ok(rest) => Some(env::home_dir()?.join(rest)),
        Err(_) => Some(dir),
    }
}

/// `path` as a build script names a source, under its package. Cargo runs the script there, but the
/// system may give that directory another name than `CARGO_MANIFEST_DIR`, through a symbolic link.
pub(super) fn in_package(path: &Path) -> PathBuf {
    let package = env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default();
    absolute(&Path::new(&package).join(path))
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

thread_local! {
    /// The mounts [`under`] runs with on this thread.
    static UNDER: RefCell<Option<Arc<Mounts>>> = const { RefCell::new(None) };
}

/// Runs `f`, in which [`serde`] writes and reads paths as the virtual ones of `mounts`, which no
/// checkout or program changes. A path under no mount is an error.
pub(super) fn under<T>(mounts: &Arc<Mounts>, f: impl FnOnce() -> T) -> T {
    UNDER.set(Some(Arc::clone(mounts)));
    let out = f();
    UNDER.set(None);
    out
}

/// Serde's form of a path in an output: [`portable`] written, [`real`] read, but in [`under`].
pub(super) mod serde {
    use std::path::{Path, PathBuf};

    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::super::vfs;
    use super::{UNDER, portable, real};

    /// A value that holds paths.
    pub(in super::super) trait Paths: Sized {
        /// It with each path as `f` gives it, if it gives every one.
        fn map(self, f: &dyn Fn(&Path) -> Option<PathBuf>) -> Option<Self>;
    }

    impl Paths for PathBuf {
        fn map(self, f: &dyn Fn(&Path) -> Option<PathBuf>) -> Option<Self> {
            f(&self)
        }
    }

    impl<P: Paths> Paths for Option<P> {
        fn map(self, f: &dyn Fn(&Path) -> Option<PathBuf>) -> Option<Self> {
            match self {
                Some(paths) => paths.map(f).map(Some),
                None => Some(None),
            }
        }
    }

    impl<P: Paths> Paths for Vec<P> {
        fn map(self, f: &dyn Fn(&Path) -> Option<PathBuf>) -> Option<Self> {
            self.into_iter().map(|p| p.map(f)).collect()
        }
    }

    /// A linked type, its module's file and what it declares.
    impl Paths for (String, PathBuf, u32) {
        fn map(self, f: &dyn Fn(&Path) -> Option<PathBuf>) -> Option<Self> {
            Some((self.0, f(&self.1)?, self.2))
        }
    }

    impl Paths for vfs::Resolved {
        fn map(self, f: &dyn Fn(&Path) -> Option<PathBuf>) -> Option<Self> {
            Some((self.0, self.1, Paths::map(self.2, f)?))
        }
    }

    const NO_MOUNT: &str = "a path is under no mount";

    pub(in super::super) fn serialize<P: Paths + Clone + Serialize, S: Serializer>(
        paths: &P,
        out: S,
    ) -> Result<S::Ok, S::Error> {
        let paths = paths.clone();
        UNDER
            .with_borrow(|mounts| match mounts {
                Some(mounts) => paths.map(&|path| mounts.virtual_path(path).map(PathBuf::from)),
                None => paths.map(&|path| Some(portable(path))),
            })
            .ok_or_else(|| serde::ser::Error::custom(NO_MOUNT))?
            .serialize(out)
    }

    pub(in super::super) fn deserialize<'a, P: Paths + Deserialize<'a>, D: Deserializer<'a>>(
        from: D,
    ) -> Result<P, D::Error> {
        let paths = P::deserialize(from)?;
        UNDER
            .with_borrow(|mounts| match mounts {
                Some(mounts) => paths.map(&|path| mounts.own_path(path.to_str()?)),
                None => paths.map(&|path| Some(real(path))),
            })
            .ok_or_else(|| serde::de::Error::custom(NO_MOUNT))
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    #[test]
    fn a_directory_is_found_from_home() {
        let home = env::home_dir().unwrap();
        assert_eq!(from_home("~/a/b".into()), Some(home.join("a/b")));
        for other in ["/a/~/b", "~a/b", "a"] {
            assert_eq!(from_home(other.into()), Some(other.into()));
        }
    }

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
