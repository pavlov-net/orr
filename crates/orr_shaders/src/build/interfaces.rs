//! What reading the interfaces of a build's kernels keeps for later builds: an entry per kernel,
//! and one per module that kernels import, which Slang loads faster than it parses the source.
//! Compiling a kernel's code keeps and loads the modules too.
//!
//! The kernel store holds them, so that builds in every checkout share them, or the build's own
//! output directory when no store is named. An entry's name is a hash of everything that reading
//! the interface reads, found from the imports in the sources' text before Slang runs. An entry
//! is kept only when Slang read no other file and looked for none this did not look for.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::iter;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::Serialize;
use serde::de::DeserializeOwned;

use super::compile::{Recipe, TOOL, module_options};
use super::link::LinkModule;
use super::lint;
use super::locate::SLANG_VERSION;
use super::paths::{self, real};
use super::portable;
use super::roots::{Mounts, Target, simplify};
use super::slang::Session;
use super::vfs::{Reads, Resolved};
use crate::store;

/// A statement by which a source file reads another.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Statement {
    /// `import a.b;`, as the file name Slang gives it without an extension: `a/b`.
    Module(String),
    /// `#include`, `import "a.slang"` and the like: a file name.
    File(String),
}

/// The statements of a source `text` by which it reads other files, those in inactive
/// preprocessor branches among them.
fn statements(text: &str) -> Vec<Statement> {
    let code = lint::without_comments(text);
    let mut out = Vec::new();
    for line in code.lines() {
        let Some(rest) = line.trim_start().strip_prefix('#') else {
            continue;
        };
        let Some(name) = rest.trim_start().strip_prefix("include") else {
            continue;
        };
        let name = name.trim();
        let name = name
            .strip_prefix('"')
            .and_then(|n| n.split_once('"'))
            .or_else(|| name.strip_prefix('<').and_then(|n| n.split_once('>')));
        out.extend(name.map(|(name, _)| Statement::File(name.to_owned())));
    }
    let is_word = |c: char| c.is_alphanumeric() || c == '_';
    for keyword in ["import", "__import", "__include", "implementing"] {
        for (at, _) in code.match_indices(keyword) {
            let rest = &code[at + keyword.len()..];
            if code[..at].ends_with(is_word) || rest.starts_with(is_word) {
                continue;
            }
            let Some((name, _)) = rest.split_once(';') else {
                continue;
            };
            let name = name.trim();
            if let Some(name) = name.strip_prefix('"').and_then(|n| n.strip_suffix('"')) {
                out.push(Statement::File(name.to_owned()));
            } else if !name.is_empty() && name.chars().all(|c| is_word(c) || " .\n\r\t".contains(c))
            {
                let parts: Vec<&str> = name.split('.').map(str::trim).collect();
                out.push(Statement::Module(parts.join("/")));
            }
        }
    }
    out
}

/// A source file, and the virtual path it is read at: one of several where its directory is
/// mounted more than once, each with other files beside it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct Source {
    at: String,
    file: PathBuf,
}

/// Every file that sources read, found from their text.
#[derive(Default)]
pub(super) struct Closure {
    /// The files, the first ones among them.
    sources: BTreeSet<Source>,
    /// The modules imported by name, each after those it imports.
    modules: Vec<Import>,
}

impl Closure {
    fn files(&self) -> impl Iterator<Item = &Path> {
        self.sources.iter().map(|s| s.file.as_path())
    }
}

/// A module as imports name it, `a/b`, and its file.
struct Import {
    name: String,
    source: Source,
}

/// What the text of a build's sources says of the files they read.
pub(super) struct Sources {
    mounts: Arc<Mounts>,
    /// What the build's sessions read, so that an entry's name holds the text they parsed.
    pub(super) reads: Arc<Mutex<Reads>>,
    /// Each virtual path a session may ask about, and what it resolves to.
    looked: Mutex<HashMap<(Target, String), Option<PathBuf>>>,
    /// Each file's statements, which every target's sessions read alike.
    statements: Mutex<HashMap<PathBuf, Arc<[Statement]>>>,
    texts: Mutex<HashMap<(Target, Source), Arc<Text>>>,
}

/// What a source file says.
struct Text {
    /// The files its statements name, those that exist.
    named: Vec<(Statement, Source)>,
    /// A hash of its virtual path, its content, and each statement's name with the virtual path
    /// of the file that is. `None` when it can't be read.
    hash: Option<blake3::Hash>,
}

impl Sources {
    pub(super) fn new(mounts: &Arc<Mounts>) -> Self {
        Self {
            mounts: Arc::clone(mounts),
            reads: Arc::default(),
            looked: Mutex::default(),
            statements: Mutex::default(),
            texts: Mutex::default(),
        }
    }

    /// The virtual paths the sessions of a build asked about or may, and what each resolves to.
    pub(super) fn resolved(&self) -> Vec<Resolved> {
        let mut out: Vec<Resolved> = self.reads.lock().expect("reads").resolved().collect();
        let looked = self.looked.lock().expect("looked");
        out.extend(
            looked
                .iter()
                .map(|((target, path), real)| (*target, path.clone(), real.clone())),
        );
        out.sort();
        out.dedup();
        out
    }

    /// Whether the modules the sessions hold, parsed or loaded, are what parsing the sources now
    /// would give.
    pub(super) fn current(&self) -> bool {
        let looked = self.looked.lock().expect("looked");
        self.reads.lock().expect("reads").current(&self.mounts)
            && looked
                .iter()
                .all(|((target, path), real)| self.mounts.real_path(path, *target) == *real)
    }

    /// The first path `session` asked about that [`Self::closure`] did not look for.
    fn missed(&self, session: &Session) -> Option<String> {
        let looked = self.looked.lock().expect("looked");
        let target = session.target();
        session.asked(|path| looked.contains_key(&(target, path.to_owned())))
    }

    /// The file at the virtual `path` in `target`'s sessions.
    fn look(&self, target: Target, path: &str) -> Option<Source> {
        let at = simplify(path);
        let file = self
            .looked
            .lock()
            .expect("looked")
            .entry((target, at.clone()))
            .or_insert_with_key(|(_, path)| self.mounts.real_path(path, target))
            .clone()
            .filter(|p| p.is_file())?;
        Some(Source { at, file })
    }

    /// The file at `file` as sessions load it by itself. `None` for one under no mount, which they
    /// refuse.
    fn source(&self, file: &Path) -> Option<Source> {
        Some(Source {
            at: self.mounts.virtual_path(file)?,
            file: file.to_path_buf(),
        })
    }

    /// Where Slang searches for a file that the one at the virtual path `from` names.
    fn dirs(&self, from: &str) -> Vec<String> {
        let own = from.rsplit_once('/').map_or("", |(dir, _)| dir).to_owned();
        iter::once(own).chain(self.mounts.search_paths()).collect()
    }

    /// The file `statement` in the file at the virtual path `from` names, searched for as
    /// Slang does: beside `from`, then in the search paths.
    fn find(&self, target: Target, from: &str, statement: &Statement) -> Option<Source> {
        let dirs = self.dirs(from);
        let search = |file: &str| {
            if file.starts_with('/') {
                return self.look(target, file);
            }
            dirs.iter()
                .find_map(|dir| self.look(target, &format!("{dir}/{file}")))
        };
        match statement {
            Statement::File(name) => search(name),
            // Slang also takes `a-b` for `a_b`, and looks for compiled modules first.
            Statement::Module(name) => {
                let names = [name.clone(), name.replace('_', "-")];
                ["slang-module", "slang", "slang.md"]
                    .iter()
                    .flat_map(|ext| names.iter().map(move |name| format!("{name}.{ext}")))
                    .find_map(|file| search(&file))
            }
        }
    }

    fn text(&self, target: Target, source: &Source) -> Arc<Text> {
        let id = (target, source.clone());
        if let Some(text) = self.texts.lock().expect("texts").get(&id) {
            return Arc::clone(text);
        }
        let text = Arc::new(self.new_text(target, source).unwrap_or(Text {
            named: Vec::new(),
            hash: None,
        }));
        self.texts
            .lock()
            .expect("texts")
            .insert(id, Arc::clone(&text));
        text
    }

    /// `None` for a file that can't be read, of which Slang says why.
    fn new_text(&self, target: Target, Source { at: from, file }: &Source) -> Option<Text> {
        let (text, content) = {
            let mut reads = self.reads.lock().expect("reads");
            (reads.text(file).ok()?, reads.hash(file)?)
        };
        let mut h = blake3::Hasher::new();
        part(&mut h, from.as_bytes());
        part(&mut h, content.as_bytes());
        let mut named = Vec::new();
        let all = Arc::clone(
            self.statements
                .lock()
                .expect("statements")
                .entry(file.clone())
                .or_insert_with(|| statements(&text).into()),
        );
        for statement in all.iter() {
            let found = self.find(target, from, statement);
            let (Statement::Module(name) | Statement::File(name)) = statement;
            part(&mut h, name.as_bytes());
            part(
                &mut h,
                found.as_ref().map_or("", |f| f.at.as_str()).as_bytes(),
            );
            named.extend(found.map(|found| (statement.clone(), found)));
        }
        Some(Text {
            named,
            hash: Some(h.finalize()),
        })
    }

    /// Every file that `target`'s sessions read for `sources`.
    fn closure(&self, target: Target, sources: impl IntoIterator<Item = Source>) -> Closure {
        let mut out = Closure::default();
        for source in sources {
            self.visit(target, &source, &mut out);
        }
        out
    }

    fn visit(&self, target: Target, source: &Source, out: &mut Closure) {
        if !out.sources.insert(source.clone()) {
            return;
        }
        for (statement, found) in &self.text(target, source).named {
            self.follow(target, statement, found, out);
        }
    }

    /// Adds what `statement`, which names the file `found`, has a source read.
    fn follow(&self, target: Target, statement: &Statement, found: &Source, out: &mut Closure) {
        if !out.sources.contains(found) {
            self.visit(target, found, out);
        }
        if let Statement::Module(name) = statement
            && !out.modules.iter().any(|m| m.name == *name)
        {
            out.modules.push(Import {
                name: name.clone(),
                source: found.clone(),
            });
        }
    }

    /// Every file that the portable form of `kernel` reads, linked with the sources `links`;
    /// `None` for a kernel that has no such form.
    fn portable(&self, kernel: Source, links: impl IntoIterator<Item = Source>) -> Option<Closure> {
        let text = self.reads.lock().expect("reads").text(&kernel.file).ok()?;
        if !portable::applies(&text) {
            return None;
        }
        let target = Target::Portable;
        let import = Statement::Module(portable::IMPORT.replace('.', "/"));
        let found = self.find(target, &kernel.at, &import);
        let mut out = self.closure(target, iter::once(kernel).chain(links));
        if let Some(found) = found {
            self.follow(target, &import, &found, &mut out);
        }
        Some(out)
    }

    /// Hashes the files of `target`'s `closure` and what their statements name into `h`. `None`
    /// when a file can't be read.
    pub(super) fn hash(
        &self,
        target: Target,
        closure: &Closure,
        h: &mut blake3::Hasher,
    ) -> Option<()> {
        for source in &closure.sources {
            part(h, self.text(target, source).hash?.as_bytes());
        }
        Some(())
    }
}

/// Hashes `bytes` into `h`, apart from what comes before and after.
pub(super) fn part(h: &mut blake3::Hasher, bytes: &[u8]) {
    h.update(&(bytes.len() as u64).to_le_bytes());
    h.update(bytes);
}

/// The entries of one build.
pub(super) struct Interfaces {
    dir: PathBuf,
    /// No other build uses `dir`.
    own: bool,
    /// The entries this build read or wrote.
    used: Mutex<HashSet<PathBuf>>,
    wrote: AtomicBool,
    /// Why the first entry that could not be kept was not.
    failed: Mutex<Option<String>>,
}

/// How long a build leaves an entry of the kernel store that nothing uses, and how much they may
/// hold together.
const MAX_AGE: Duration = Duration::from_secs(7 * 24 * 60 * 60);
const MAX_BYTES: u64 = 4 << 30;

impl Interfaces {
    /// Those in the kernel store, or in `dir`, the build's own directory for them, when none is
    /// named.
    pub(super) fn new(dir: PathBuf) -> Self {
        match crate::kernel_store().and_then(paths::from_home) {
            Some(shared) => Self::in_store(&shared),
            None => Self {
                own: true,
                ..Self::in_store(&dir)
            },
        }
    }

    /// Those in the kernel store in `dir`.
    pub(super) fn in_store(dir: &Path) -> Self {
        Self {
            dir: dir.to_path_buf(),
            own: false,
            used: Mutex::default(),
            wrote: AtomicBool::new(false),
            failed: Mutex::default(),
        }
    }

    fn path(&self, key: &blake3::Hash) -> PathBuf {
        let path = store::interface_path(&self.dir, key.as_bytes());
        self.used.lock().expect("used").insert(path.clone());
        path
    }

    /// The entry of `key`: what its writer said of it, with paths under `mounts`, and its bytes.
    /// One that does not decode is made again and replaced.
    pub(super) fn get<T: DeserializeOwned>(
        &self,
        mounts: &Arc<Mounts>,
        key: &blake3::Hash,
    ) -> Option<(T, Vec<u8>)> {
        let path = self.path(key);
        let (about, bytes) = store::read_interface(&path)?;
        let about = paths::under(mounts, || serde_json::from_slice(&about)).ok()?;
        if !self.own {
            // A failure only leaves the entry looking older to a trim.
            let _ = crate::lru::mark_used(&path);
        }
        Some((about, bytes))
    }

    /// Keeps the entry of `key`, unless `about` names a file under no mount.
    pub(super) fn put<T: Serialize>(
        &self,
        mounts: &Arc<Mounts>,
        key: &blake3::Hash,
        about: &T,
        bytes: &[u8],
    ) {
        let Ok(about) = paths::under(mounts, || serde_json::to_vec(about)) else {
            return;
        };
        let path = self.path(key);
        self.wrote.store(true, Ordering::Relaxed);
        if let Err(e) = store::write_interface(&path, &about, bytes) {
            self.fail(|| format!("{}: {e}", path.display()));
        }
    }

    fn fail(&self, why: impl FnOnce() -> String) {
        self.failed.lock().expect("failed").get_or_insert_with(why);
    }

    /// Ends the build: removes what it did not use from a directory of its own, or what no build
    /// has used lately from the kernel store, and gives why an entry could not be kept, which
    /// only makes the next build slower.
    pub(super) fn finish(self) -> Option<String> {
        // What can't be listed or removed is only space.
        if self.own {
            let used = self.used.into_inner().expect("used");
            for (_, _, path) in store::files(&self.dir).unwrap_or_default() {
                if !used.contains(&path) {
                    let _ = fs::remove_file(path);
                }
            }
        } else if self.wrote.into_inner() {
            // The code in the store is its owner's to trim.
            let mut files = store::files(&self.dir).unwrap_or_default();
            files.retain(|(_, _, path)| store::is_interface(path));
            crate::lru::trim(files, MAX_AGE, MAX_BYTES);
        }
        self.failed.into_inner().expect("failed")
    }
}

/// What the sessions of a kernel read, for each target that has one.
#[derive(Default)]
pub(super) struct Closures {
    pub(super) spirv: Closure,
    pub(super) portable: Option<Closure>,
    pub(super) metal: Option<Closure>,
}

impl Closures {
    fn of(&self, target: Target) -> Option<&Closure> {
        match target {
            Target::Metal => self.metal.as_ref(),
            Target::Portable => self.portable.as_ref(),
            Target::Spirv | Target::Cpu => Some(&self.spirv),
        }
    }

    /// Each target's.
    pub(super) fn all(&self) -> impl Iterator<Item = (Target, &Closure)> {
        [Target::Spirv, Target::Portable, Target::Metal]
            .into_iter()
            .filter_map(|target| Some((target, self.of(target)?)))
    }
}

/// The modules of one recipe that kernels import, which sessions load from the build's entries
/// and leave there.
pub(super) struct Kept<'a> {
    pub(super) recipe: &'a Recipe,
    pub(super) sources: &'a Sources,
    pub(super) interfaces: &'a Interfaces,
    keys: Mutex<HashMap<(Target, Source), Option<blake3::Hash>>>,
    /// The entries one of the sessions keeps, for the others to leave.
    claimed: Mutex<HashSet<blake3::Hash>>,
}

impl<'a> Kept<'a> {
    pub(super) fn new(
        recipe: &'a Recipe,
        sources: &'a Sources,
        interfaces: &'a Interfaces,
    ) -> Self {
        Self {
            recipe,
            sources,
            interfaces,
            keys: Mutex::default(),
            claimed: Mutex::default(),
        }
    }

    /// What the sessions of the kernel at `kernel` read, linked with `links`.
    pub(super) fn closures(&self, kernel: &Path, links: &[LinkModule]) -> Closures {
        let kernel = self.sources.source(kernel);
        let links = links.iter().filter_map(|l| self.sources.source(&l.path));
        let of = |target| {
            let sources = kernel.clone().into_iter().chain(links.clone());
            self.sources.closure(target, sources)
        };
        Closures {
            spirv: of(Target::Spirv),
            portable: (kernel.clone()).and_then(|k| self.sources.portable(k, links.clone())),
            metal: self.recipe.metal.is_some().then(|| of(Target::Metal)),
        }
    }

    /// Whether an entry named by `reads` stands for what `session` read of the kernel `name`,
    /// which is `inputs`. One that doesn't would be found again after an edit to what it lacks.
    pub(super) fn covers(
        &self,
        name: &str,
        reads: &Closures,
        sessions: &[&Session],
        inputs: &[PathBuf],
    ) -> bool {
        let files: HashSet<&Path> = reads.all().flat_map(|(_, c)| c.files()).collect();
        let unread = inputs.iter().find(|file| !files.contains(file.as_path()));
        let missed = unread
            .map(|file| file.display().to_string())
            .or_else(|| sessions.iter().find_map(|s| self.sources.missed(s)));
        if let Some(missed) = &missed {
            self.interfaces.fail(|| {
                format!("Slang looked for {missed} for {name}, which no import in the text names")
            });
        }
        missed.is_none()
    }

    /// Counts the entries of the modules in `reads` as used by this build.
    pub(super) fn use_modules(&self, reads: &Closures) {
        if !self.interfaces.own {
            return;
        }
        for (target, closure) in reads.all() {
            for module in &closure.modules {
                if let Some(key) = self.key(target, &module.source) {
                    self.interfaces.path(&key);
                }
            }
        }
    }

    /// Names what loading the module `source` gives a session of `target`.
    fn key(&self, target: Target, source: &Source) -> Option<blake3::Hash> {
        let id = (target, source.clone());
        if let Some(key) = self.keys.lock().expect("keys").get(&id) {
            return *key;
        }
        let key = self.new_key(target, source);
        self.keys.lock().expect("keys").insert(id, key);
        key
    }

    fn new_key(&self, target: Target, source: &Source) -> Option<blake3::Hash> {
        let mut h = blake3::Hasher::new();
        // Sessions for either form of SPIR-V parse a module alike when the files it reads have no
        // portable form, which `closure`'s hash tells.
        let parsed_for = match target {
            Target::Portable => Target::Spirv,
            target => target,
        };
        for s in [TOOL, SLANG_VERSION, parsed_for.extension()] {
            part(&mut h, s.as_bytes());
        }
        for option in module_options(self.recipe, target) {
            part(&mut h, option.as_bytes());
        }
        part(&mut h, source.at.as_bytes());
        let closure = self.sources.closure(target, [source.clone()]);
        self.sources.hash(target, &closure, &mut h)?;
        Some(h.finalize())
    }

    /// Loads into `session` the modules of `reads` that there are entries for.
    pub(super) fn load(&self, session: &Session, reads: &Closures) {
        let target = session.target();
        for module in reads.of(target).iter().flat_map(|c| &c.modules) {
            if !session.holds(&module.name)
                && let Some(key) = self.key(target, &module.source)
                && let Some((decls, bytes)) = self.interfaces.get(&self.recipe.mounts, &key)
            {
                // Slang parses the source of one it refuses.
                session.load_serialized(&module.name, &module.source.at, &bytes, decls);
            }
        }
    }

    /// Keeps the modules of `reads` that `session` parsed.
    pub(super) fn keep(&self, session: &Session, reads: &Closures) {
        let target = session.target();
        let parsed = session.parsed();
        let Some(reads) = reads.of(target) else {
            return;
        };
        if self.sources.missed(session).is_some() {
            return;
        }
        for (name, module) in parsed {
            let Some(import) = reads.modules.iter().find(|m| m.name == name) else {
                continue;
            };
            let closure = self.sources.closure(target, [import.source.clone()]);
            let files: HashSet<&Path> = closure.files().collect();
            let covered = module
                .dependencies()
                .iter()
                .all(|file| files.contains(real(file).as_path()));
            let decls = session.decls(&module);
            if covered
                && decls.errors.is_empty()
                && let Some(key) = self.key(target, &import.source)
                && self.claimed.lock().expect("claimed").insert(key)
                && let Some(bytes) = module.serialize()
            {
                self.interfaces
                    .put(&self.recipe.mounts, &key, &*decls, &bytes);
            }
        }
    }
}
