//! Import roots: where a dotted Slang module name is found, and where sessions see them.
//!
//! Sessions read every source through a file system that mounts each root at a virtual path:
//! a root with a prefix at the prefix's path (`a.b` at `/a/b`), so that `/`, a search path,
//! names its modules by their full names, and a root without one at `/@<its directory's name>`,
//! itself a search path. Kernels, diagnostics' keys, debug info and cache keys carry those
//! paths and no machine's.
//!
//! A root with a prefix can have a `lib.slang`, its crate's Slang API: `import <prefix>;` loads
//! it, at the virtual path `/<prefix path>.slang`, and no name imports it as `<prefix>.lib`.
//!
//! A module can have a form per target: `<path>.<target>.slang` beside `<path>.slang` takes its
//! place in that target's sessions, for a module whose types or intrinsics differ by target, as
//! `orr_shaders.pipeline`'s do.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use super::Error;
use super::compile::{canonical, read};
use super::lint;
use super::paths::{portable, real};

/// A source file by its place under its shader root's name: `/orr_scene/cull.slang` for the module
/// `orr_scene.cull`, wherever the file is. [`Mounts::file`] gives the file.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub(crate) struct Source(String);

impl Source {
    pub(crate) fn as_str(&self) -> &str {
        &self.0
    }

    /// The module's own file, of which this may be a target's form.
    pub(crate) fn own(&self) -> Self {
        form_stem(&self.0).map_or_else(|| self.clone(), |stem| Self(format!("{stem}.slang")))
    }
}

/// `name` without its extension, when that is a target's form's.
fn form_stem(name: &str) -> Option<&str> {
    Target::ALL
        .iter()
        .find_map(|t| name.strip_suffix(t.extension())?.strip_suffix('.'))
}

/// What a session compiles to, which picks the form of a module that has one per target.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) enum Target {
    Spirv,
    /// SPIR-V for devices without cluster structures and hit objects (`portable`).
    Portable,
    Metal,
    Cpu,
}

impl Target {
    const ALL: [Self; 4] = [Self::Spirv, Self::Portable, Self::Metal, Self::Cpu];

    /// Those a kernel's code is for.
    pub(crate) const KERNEL: [Self; 3] = [Self::Spirv, Self::Portable, Self::Metal];

    /// The extension of a module's form for this target.
    pub(crate) fn extension(self) -> &'static str {
        match self {
            Self::Spirv => "spirv.slang",
            Self::Portable => "portable.slang",
            Self::Metal => "metal.slang",
            Self::Cpu => "cpu.slang",
        }
    }
}

/// A directory of Slang modules. With a prefix, `<prefix>.<path>` names `<dir>/<path>.slang`;
/// without, `<path>` does.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub(crate) struct Root {
    pub(crate) prefix: Option<String>,
    #[serde(with = "super::paths::serde")]
    pub(crate) dir: PathBuf,
}

impl Root {
    pub(crate) fn plain(dir: impl Into<PathBuf>) -> Self {
        Self {
            prefix: None,
            dir: dir.into(),
        }
    }

    pub(crate) fn prefixed(prefix: &str, dir: impl Into<PathBuf>) -> Self {
        Self {
            prefix: Some(prefix.to_owned()),
            dir: dir.into(),
        }
    }

    /// This root with its directory canonical.
    pub(crate) fn canonical(&self) -> Result<Self, Error> {
        Ok(Self {
            prefix: self.prefix.clone(),
            dir: canonical(&self.dir)?,
        })
    }

    /// An entry of a `DEP_*_SHADER_DIRS` value: `<prefix>=<dir>` or `<dir>`. An `=` after
    /// anything but a module name is part of a directory.
    fn parse(entry: &str) -> Self {
        let is_name = |s: &str| {
            !s.is_empty()
                && s.chars()
                    .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '.')
        };
        match entry.split_once('=') {
            Some((prefix, dir)) if is_name(prefix) => Self::prefixed(prefix, dir),
            _ => Self::plain(entry),
        }
    }

    /// This root as a `DEP_*_SHADER_DIRS` entry.
    pub(crate) fn entry(&self) -> String {
        match &self.prefix {
            Some(prefix) => format!("{prefix}={}", portable(&self.dir).display()),
            None => portable(&self.dir).display().to_string(),
        }
    }

    /// The file this root gives `name` for `target`, if it exists.
    fn file(&self, name: &str, target: Target) -> Option<PathBuf> {
        let rest = match &self.prefix {
            Some(prefix) if name == prefix => return form(&self.dir.join(LIB), target),
            Some(prefix) => match name.strip_prefix(prefix.as_str())?.strip_prefix('.')? {
                LIB_NAME => return None,
                rest => rest,
            },
            None => name,
        };
        form(
            &self
                .dir
                .join(PathBuf::from_iter(rest.split('.')))
                .with_extension("slang"),
            target,
        )
    }

    /// The module name of the file at `path` under this root, or of the module it is a target's
    /// form of, when the root has a prefix.
    pub(crate) fn module_name(&self, path: &Path) -> Option<String> {
        let prefix = self.prefix.as_deref()?;
        let parts = module_parts(&self.dir, path)?;
        if parts == [LIB_NAME] {
            return Some(prefix.to_owned());
        }
        Some(format!("{prefix}.{}", parts.join(".")))
    }

    /// The modules of the root's crate API: its `lib.slang`, what that `__exported import`s, and
    /// what each of those of the root's own modules `__exported import`s in turn, in any target's
    /// form. Empty for a root without a prefix.
    pub(crate) fn api_modules(&self) -> Result<BTreeSet<String>, Error> {
        let mut api = BTreeSet::new();
        let Some(prefix) = self.prefix.as_deref() else {
            return Ok(api);
        };
        api.insert(prefix.to_owned());
        let mut pending = vec![prefix.to_owned()];
        while let Some(name) = pending.pop() {
            let files: BTreeSet<PathBuf> = Target::ALL
                .iter()
                .filter_map(|&t| self.file(&name, t))
                .collect();
            for path in files {
                for import in exported_imports(&read(&path)?) {
                    let own = import
                        .strip_prefix(prefix)
                        .is_some_and(|rest| rest.starts_with('.'));
                    if own && api.insert(import.clone()) {
                        pending.push(import);
                    }
                }
            }
        }
        Ok(api)
    }
}

/// The modules a module's source `text` `__exported import`s, in order.
pub(crate) fn exported_imports(text: &str) -> Vec<String> {
    lint::without_comments(text)
        .split([';', '\n'])
        .filter_map(|statement| {
            let words: Vec<&str> = statement.split_whitespace().collect();
            let ["__exported", "import", import] = words[..] else {
                return None;
            };
            Some(import.to_owned())
        })
        .collect()
}

/// The path components of the module of the file at `path` under `dir`, without extension, or
/// of the module it is a target's form of.
pub(crate) fn module_parts(dir: &Path, path: &Path) -> Option<Vec<String>> {
    let rest = own_file(path).strip_prefix(dir).ok()?.with_extension("");
    Some(
        rest.components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect(),
    )
}

/// The file of a prefixed root's crate API, beside its `lib.rs`.
const LIB: &str = "lib.slang";
/// Its stem.
const LIB_NAME: &str = "lib";

/// The file that `path`, a `.slang` file, is in `target`'s sessions: its form for the target
/// when it has one, else itself, if that exists.
pub(crate) fn form(path: &Path, target: Target) -> Option<PathBuf> {
    let own = path
        .extension()
        .is_some_and(|e| e == "slang")
        .then(|| path.with_extension(target.extension()))
        .filter(|p| p.is_file());
    own.or_else(|| path.is_file().then(|| path.to_path_buf()))
}

/// Whether `suffix` follows `lib` in the name of a prefixed root's `lib.slang` (`.slang`) or of
/// a target's form of it (`.<target>.slang`).
fn lib_suffix(suffix: &str) -> bool {
    suffix == ".slang"
        || suffix
            .strip_prefix('.')
            .is_some_and(|e| Target::ALL.iter().any(|t| t.extension() == e))
}

/// Whether `path` is a module's form for a target, not a module of its own.
pub(crate) fn is_form(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| form_stem(&n.to_string_lossy()).is_some())
}

/// A directory as sessions see it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Mount {
    /// The virtual path: `/` and `/`-separated names.
    pub(crate) at: String,
    #[serde(with = "super::paths::serde")]
    pub(crate) dir: PathBuf,
    /// A search path of the sessions.
    pub(crate) search: bool,
}

impl Mount {
    /// Whether a root with a prefix is mounted here, not one without or a directory the build
    /// loads modules from by path.
    pub(crate) fn prefixed(&self) -> bool {
        !self.at.starts_with("/@")
    }

    /// The path of `rest`, `/`-separated names under this mount, in the platform's own form, as
    /// every other path of the same file has it.
    fn file(&self, rest: &str) -> PathBuf {
        self.dir.join(PathBuf::from_iter(rest.split('/')))
    }
}

/// The virtual file system of a build's sessions.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct Mounts(Vec<Mount>);

impl Mounts {
    pub(crate) fn iter(&self) -> impl Iterator<Item = &Mount> {
        self.0.iter()
    }

    /// `/@<name>` for each of `extra`, directories the build loads modules from by path, then
    /// the mounts of `roots`. Directories are canonical.
    pub(crate) fn new(roots: &[Root], extra: &[(&str, &Path)]) -> Result<Self, Error> {
        fn add(mounts: &mut Vec<Mount>, at: String, dir: &Path, search: bool) -> Result<(), Error> {
            match mounts.iter().find(|m| m.at == at) {
                Some(m) if m.dir == dir => Ok(()),
                Some(m) => Err(Error::Mount {
                    at,
                    first: m.dir.clone(),
                    second: dir.to_path_buf(),
                }),
                None => {
                    mounts.push(Mount {
                        at,
                        dir: dir.to_path_buf(),
                        search,
                    });
                    Ok(())
                }
            }
        }
        let mut mounts = Vec::new();
        for (name, dir) in extra {
            add(&mut mounts, format!("/@{name}"), dir, false)?;
        }
        for root in roots {
            match &root.prefix {
                Some(prefix) => add(
                    &mut mounts,
                    format!("/{}", prefix.replace('.', "/")),
                    &root.dir,
                    false,
                )?,
                None => {
                    let name = root.dir.file_name().map_or_default(|n| n.to_string_lossy());
                    let taken = |at: &str| mounts.iter().any(|m| m.at == at && m.dir != root.dir);
                    let at = (1..)
                        .map(|n| match n {
                            1 => format!("/@{name}"),
                            n => format!("/@{name}~{n}"),
                        })
                        .find(|at| !taken(at))
                        .expect("some suffix is free");
                    add(&mut mounts, at, &root.dir, true)?;
                }
            }
        }
        Ok(Self(mounts))
    }

    /// The virtual paths of the mounts and whether each is searched, which with the files
    /// under them decide what every import loads.
    pub(crate) fn layout(&self) -> Vec<String> {
        self.0
            .iter()
            .map(|m| format!("{}{}", m.at, if m.search { " +search" } else { "" }))
            .collect()
    }

    /// The sessions' search paths: `/` when a root has a prefix, then the mounts of the roots
    /// without one.
    pub(crate) fn search_paths(&self) -> Vec<String> {
        let prefixed = self.0.iter().any(Mount::prefixed);
        prefixed
            .then(|| "/".to_owned())
            .into_iter()
            .chain(self.0.iter().filter(|m| m.search).map(|m| m.at.clone()))
            .collect()
    }

    /// The file an import of module `name` loads in `target`'s sessions when nothing beside the
    /// importer has it: the first the search paths give, in order.
    pub(crate) fn module(&self, name: &str, target: Target) -> Option<Source> {
        let rest = name.replace('.', "/");
        self.search_paths()
            .iter()
            .filter_map(|at| self.find(&format!("{at}/{rest}.slang"), target))
            .find(|s| self.file(s).is_file())
    }

    /// The file at `path`, or the directory. None for one sessions can't reach, as it is under no
    /// mount or another file has its name.
    pub(crate) fn source(&self, path: &Path) -> Option<Source> {
        self.reach(path)?.ok()
    }

    /// [`Self::source`], with an error for a file whose name another file has: under the longest
    /// directory that holds it, unless only another gives it a name of its own.
    pub(crate) fn reach(&self, path: &Path) -> Option<Result<Source, Error>> {
        let path = real(path);
        let mut names: Vec<(&Mount, &Path)> = self
            .0
            .iter()
            .filter_map(|m| Some((m, path.strip_prefix(&m.dir).ok()?)))
            .collect();
        names.sort_by_key(|(_, rest)| rest.as_os_str().len());
        let mut clash = None;
        for (m, rest) in names {
            let mut source = Source(m.at.clone());
            for c in rest.components() {
                source.0.push('/');
                source.0.push_str(&c.as_os_str().to_string_lossy());
            }
            let file = self
                .lib_path(&self.import_path(&source))
                .filter(|lib| lib.is_file())
                .unwrap_or_else(|| self.file(&source));
            if file == path {
                return Some(Ok(source));
            }
            clash.get_or_insert_with(|| Error::Mount {
                at: source.0,
                first: path.clone(),
                second: file,
            });
        }
        clash.map(Err)
    }

    /// The kernel at `path`, which is under a mount.
    pub(crate) fn kernel(&self, path: &Path) -> Result<Source, Error> {
        self.reach(path).expect("a kernel's root is mounted")
    }

    /// The virtual path sessions have `source` at, which is its name but for a crate API's.
    pub(crate) fn import_path(&self, source: &Source) -> String {
        let path = source.as_str();
        self.split(path)
            .filter(|(m, _)| m.prefixed())
            .and_then(|(m, rest)| {
                let suffix = rest.strip_prefix('/')?.strip_prefix(LIB_NAME)?;
                lib_suffix(suffix).then(|| format!("{}{suffix}", m.at))
            })
            .unwrap_or_else(|| path.to_owned())
    }

    /// The mount and the rest of the simplified virtual `path` under it, longest mount first.
    fn split<'a>(&'a self, path: &'a str) -> Option<(&'a Mount, &'a str)> {
        self.0
            .iter()
            .filter_map(|m| {
                let rest = path.strip_prefix(m.at.as_str())?;
                (rest.is_empty() || rest.starts_with('/')).then_some((m, rest))
            })
            .max_by_key(|(m, _)| m.at.len())
    }

    /// The file or directory that the virtual `path` is for `target`'s sessions, when it exists.
    pub(crate) fn find(&self, path: &str, target: Target) -> Option<Source> {
        self.source(&self.real_path(path, target)?)
    }

    /// Where that is.
    fn real_path(&self, path: &str, target: Target) -> Option<PathBuf> {
        let path = simplify(path);
        let lib = self.lib_path(&path).and_then(|p| form(&p, target));
        if lib.is_some() {
            return lib;
        }
        let (m, rest) = self.split(&path)?;
        let rest = rest.trim_start_matches('/');
        if m.prefixed() && rest.strip_prefix(LIB_NAME).is_some_and(lib_suffix) {
            return None;
        }
        let real = m.file(rest);
        if real.is_dir() {
            Some(real)
        } else {
            form(&real, target)
        }
    }

    /// The directories whose entries decide what [`Self::find`] gives for the virtual `paths`:
    /// every mount's own, and the one that each path's place is in.
    pub(crate) fn directories<'a>(
        &self,
        paths: impl IntoIterator<Item = &'a str>,
    ) -> BTreeSet<PathBuf> {
        let places = paths.into_iter().filter_map(|path| {
            let path = simplify(path);
            let (m, rest) = self.split(&path)?;
            let place = m.file(rest.trim_start_matches('/'));
            let dir = place.parent()?;
            dir.starts_with(&m.dir).then(|| dir.to_path_buf())
        });
        let own = self.0.iter().map(|m| m.dir.clone());
        own.chain(places).collect()
    }

    /// Where the crate API that the simplified virtual `path` may name is.
    fn lib_path(&self, path: &str) -> Option<PathBuf> {
        self.0.iter().filter(|m| m.prefixed()).find_map(|m| {
            let suffix = path.strip_prefix(m.at.as_str()).filter(|s| lib_suffix(s))?;
            Some(m.dir.join(format!("{LIB_NAME}{suffix}")))
        })
    }

    /// Where `source` is, or its own name for one under no mount, where no file is.
    pub(crate) fn file(&self, source: &Source) -> PathBuf {
        let path = source.as_str();
        self.split(path).map_or_else(
            || path.into(),
            |(m, rest)| m.file(rest.trim_start_matches('/')),
        )
    }

    /// The source that a path Slang gives back names, which `target`'s sessions loaded.
    pub(crate) fn loaded(&self, path: &str, target: Target) -> Source {
        self.find(path, target)
            .unwrap_or_else(|| Source(path.to_owned()))
    }

    /// Whether the virtual `path` is a directory that holds mounts but is none itself.
    pub(crate) fn holds_mounts(&self, path: &str) -> bool {
        let path = simplify(path);
        let dir = path.trim_end_matches('/');
        self.0
            .iter()
            .any(|m| m.at.strip_prefix(dir).is_some_and(|r| r.starts_with('/')))
    }

    /// `text` with each line that starts with a virtual path to a file, as Slang's diagnostics
    /// do, starting with its real path instead.
    pub(crate) fn realize_text(&self, text: &str, target: Target) -> String {
        let mut out = String::with_capacity(text.len());
        for line in text.split_inclusive('\n') {
            let path = line.split(['(', ':']).next().unwrap_or_default();
            match self
                .real_path(path, target)
                .filter(|_| path.starts_with('/'))
            {
                Some(real) => {
                    out.push_str(&real.display().to_string());
                    out.push_str(&line[path.len()..]);
                }
                None => out.push_str(line),
            }
        }
        out
    }
}

/// `path` with `/` separators and `.` and `x/..` segments collapsed, as Slang's
/// `PathKind::Simplified` spells paths: `.` when nothing is left of a relative path. On Windows, a
/// module that Slang serializes can hold its virtual path with the current directory's drive in
/// front, which this drops: `c:\a\b.slang` is `/a/b.slang`.
pub(crate) fn simplify(path: &str) -> String {
    let path = path.replace('\\', "/");
    let path = match path.as_bytes() {
        [drive, b':', b'/', ..] if drive.is_ascii_alphabetic() => &path[2..],
        _ => &path,
    };
    let absolute = path.starts_with('/');
    let mut parts: Vec<&str> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." if parts.last().is_some_and(|l| *l != "..") => {
                parts.pop();
            }
            ".." if absolute => {}
            s => parts.push(s),
        }
    }
    let joined = parts.join("/");
    match (absolute, joined.is_empty()) {
        (true, _) => format!("/{joined}"),
        (false, true) => ".".to_owned(),
        (false, false) => joined,
    }
}

/// The directory of orr_shaders' Slang modules, imported as `orr_shaders.<name>`.
pub(super) const LIB_DIR: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/src");

/// The roots of every build: orr_color's and orr_shaders' modules, and orr_shaders' headers, whose
/// directory holds nothing else so that the search paths give no module a name without its prefix.
pub(crate) fn library() -> Result<[Root; 3], Error> {
    Ok([
        Root::prefixed("orr_color", orr_color::SHADER_DIR).canonical()?,
        Root::prefixed("orr_shaders", LIB_DIR).canonical()?,
        Root::plain(Path::new(LIB_DIR).join("include")).canonical()?,
    ])
}

/// The roots of a `DEP_*_SHADER_DIRS` value (`;`-separated).
pub(crate) fn parse_list(list: &str) -> impl Iterator<Item = Root> + '_ {
    list.split(';').filter(|s| !s.is_empty()).map(Root::parse)
}

/// `roots` as a `DEP_*_SHADER_DIRS` value.
pub(crate) fn format_list(roots: &[Root]) -> String {
    roots.iter().map(Root::entry).collect::<Vec<_>>().join(";")
}

/// The module's own file of `path`, which may be a target's form of it.
fn own_file(path: &Path) -> PathBuf {
    let name = path.file_name().map(|n| n.to_string_lossy());
    match name.as_deref().and_then(form_stem) {
        Some(stem) => path.with_file_name(format!("{stem}.slang")),
        None => path.to_path_buf(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn root_entries_round_trip() {
        let entries = "orr_scene=C:\\a=b\\src;C:\\b=c\\shaders;/c/d=e/shaders";
        let roots: Vec<_> = parse_list(entries).collect();
        assert_eq!(roots[0].prefix.as_deref(), Some("orr_scene"));
        assert_eq!(roots[0].dir, PathBuf::from("C:\\a=b\\src"));
        assert_eq!(roots[1].prefix, None);
        assert_eq!(roots[2].prefix, None);
        assert_eq!(format_list(&roots), entries);
    }

    /// Slang on Windows writes such a path into a module it serializes, and a session that loads
    /// the module then asks for the file by it.
    #[test]
    fn a_virtual_path_with_a_drive_is_the_same_file() {
        let dir = std::env::temp_dir().join(format!("orr-roots-drive-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir = real(&dir);
        std::fs::write(dir.join("math.slang"), "").unwrap();
        let mounts = Mounts::new(&[Root::prefixed("dep", &dir)], &[]).unwrap();
        let found = mounts.find("/dep/math.slang", Target::Cpu);
        assert!(found.is_some());
        for path in [r"c:\dep\math.slang", "C:/dep/math.slang"] {
            assert_eq!(mounts.find(path, Target::Cpu), found, "{path}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_lib_and_its_forms_map_to_the_prefix_and_back() {
        let dir = std::env::temp_dir().join(format!("orr-roots-lib-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let dir = real(&dir);
        for f in ["lib.slang", "lib.spirv.slang"] {
            std::fs::write(dir.join(f), "").unwrap();
        }
        let roots = [Root::prefixed("dep", &dir)];
        let mounts = Mounts::new(&roots, &[]).unwrap();
        for (f, at) in [
            ("lib.slang", "/dep.slang"),
            ("lib.spirv.slang", "/dep.spirv.slang"),
        ] {
            let source = mounts.source(&dir.join(f)).unwrap();
            assert_eq!(source.as_str(), format!("/dep/{f}"));
            assert_eq!(mounts.import_path(&source), at);
            assert_eq!(mounts.file(&source), dir.join(f));
            assert_eq!(mounts.real_path(at, Target::Cpu), Some(dir.join(f)));
        }
        assert_eq!(mounts.real_path("/dep/lib.slang", Target::Cpu), None);

        // A nested prefix has the names under it, and its own once it has a lib.
        let nested = dir.join("nested");
        std::fs::create_dir_all(&nested).unwrap();
        std::fs::create_dir_all(dir.join("other")).unwrap();
        for f in ["nested.slang", "nested/x.slang", "other/x.slang"] {
            std::fs::write(dir.join(f), "").unwrap();
        }
        let roots = [
            Root::prefixed("dep", &dir),
            Root::prefixed("dep.nested", dir.join("other")),
        ];
        let mounts = Mounts::new(&roots, &[]).unwrap();
        let find = || mounts.find("/dep/nested.slang", Target::Cpu).unwrap();
        let outer = find();
        assert_eq!(mounts.file(&outer), dir.join("nested.slang"));
        assert!(mounts.kernel(&dir.join("nested.slang")).is_ok());
        assert!(mounts.kernel(&dir.join("nested/x.slang")).is_err());
        assert!(mounts.kernel(&dir.join("other/x.slang")).is_ok());
        std::fs::write(dir.join("other/lib.slang"), "").unwrap();
        assert_eq!(mounts.file(&find()), dir.join("other/lib.slang"));
        assert_ne!(find(), outer);
        assert!(mounts.kernel(&dir.join("nested.slang")).is_err());

        // A directory under two names has the one that no other mount shadows.
        let roots = [
            Root::prefixed("dep", &dir),
            Root::plain(&dir),
            Root::prefixed("dep.nested", dir.join("other")),
        ];
        let mounts = Mounts::new(&roots, &[]).unwrap();
        let found = mounts.module("nested.x", Target::Cpu).unwrap();
        assert_eq!(mounts.file(&found), dir.join("nested/x.slang"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
