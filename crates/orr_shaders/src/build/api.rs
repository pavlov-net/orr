//! Crates' Slang APIs as data, for their reference pages: every module a crate's `lib.slang`
//! exports, with the public declarations in each and their members, docs and declarations as
//! the source writes them. Slang's reflection of the crate's `lib.slang`, loaded as its build
//! loads modules, says which declarations there are and where; the text there gives each one's
//! doc (`doc`), visibility and declaration.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde::Serialize;

use super::compile::{Manifest, options};
use super::model::{children, text};
use super::roots::{self, Mounts, Source, Target, exported_imports};
use super::slang::{GlobalSession, Session};
use super::vfs::Reads;
use super::{Error, doc, sys, toolchain};

/// The Slang APIs of a set of crates.
#[derive(Debug, Serialize)]
pub struct SlangApi {
    /// Each crate's `lib.slang`, named by the crate's prefix, and every module they export, by
    /// name.
    pub modules: Vec<ApiModule>,
}

/// A module of a crate's Slang API.
#[derive(Debug, Serialize)]
pub struct ApiModule {
    /// Its full name, such as `orr_scene.hit`; a crate's `lib.slang` has the crate's prefix.
    pub name: String,
    /// Its file.
    pub file: PathBuf,
    /// The doc comment on its `module` declaration.
    pub doc: Option<String>,
    /// The modules it `__exported import`s, whose public declarations its importers see too.
    pub exports: Vec<String>,
    /// Its public declarations, in source order.
    pub decls: Vec<ApiDecl>,
}

/// A public declaration, or a member of one that its importers see.
#[derive(Debug, Serialize)]
pub struct ApiDecl {
    /// Its name.
    pub name: String,
    /// What it declares: `struct`, `class`, `interface`, `enum`, `case`, `typealias`,
    /// `function`, `init`, `subscript`, `property`, `associatedtype`, `constant`, `variable`
    /// or `field`.
    pub kind: &'static str,
    /// The 1-based line of its name.
    pub line: u32,
    /// Its declaration as the source writes it, up to its body: its attribute lines, then the
    /// rest on one line with comments left out and spaces collapsed. A value that spans lines
    /// is left out.
    pub declaration: String,
    /// Whether a body follows its declaration, as a function's code or a type's members. An
    /// interface's requirement with a body has a default.
    pub body: bool,
    /// Its doc comment, as Markdown.
    pub doc: Option<String>,
    /// The members of a type.
    pub members: Vec<ApiDecl>,
}

impl SlangApi {
    /// Reads the API of each crate of `crates`: a prefix whose root holds a `lib.slang`, and
    /// the manifest of the crate's build, whose sessions load modules as the crate's kernels
    /// do. A crate whose build compiles no Slang has no manifest; it can import only the roots
    /// every build has, and its API is read through those.
    pub fn read(crates: &[(&str, Option<&Path>)]) -> Result<Self, Error> {
        let global = GlobalSession::new(&toolchain::load()?).map_err(|e| failed("Slang", e))?;
        let library = {
            let mounts = Arc::new(Mounts::new(&roots::library()?, &[])?);
            (options(&mounts), mounts)
        };
        let mut modules = Vec::new();
        let mut seen = BTreeSet::new();
        for &(prefix, manifest) in crates {
            let manifest = manifest.map(Manifest::read).transpose()?;
            let (options, mounts) = manifest.as_ref().map_or((&library.0, &library.1), |m| {
                (&m.recipe.options, &m.recipe.mounts)
            });
            let session = global
                .session(options, Target::Spirv, &Reads::new(mounts))
                .map_err(|e| failed(prefix, e))?;
            session
                .load(
                    "orr_slang_api",
                    "/orr_slang_api.slang",
                    &format!("import {prefix};\n"),
                )
                .map_err(|diagnostics| Error::Compile {
                    module: prefix.to_owned(),
                    diagnostics,
                })?;
            let loaded: HashMap<Source, _> = session
                .loaded_modules()
                .iter()
                .filter_map(|m| {
                    let decl = m.reflection();
                    let (source, ..) = session.decl_location(decl)?;
                    Some((source, decl))
                })
                .collect();
            // The crate's `lib.slang`, then what it exports, each once.
            let mut pending = vec![prefix.to_owned()];
            // A crate an earlier crate exports is read already.
            if !seen.insert(prefix.to_owned()) {
                continue;
            }
            while let Some(name) = pending.pop() {
                let source = mounts
                    .module(&name, Target::Spirv)
                    .ok_or_else(|| failed(prefix, format!("no file holds module {name}")))?;
                let decl = *loaded
                    .get(&source)
                    .ok_or_else(|| failed(prefix, format!("{name} is not loaded")))?;
                let module = Reader::new(&session, source)?.module(&name, decl)?;
                for e in &module.exports {
                    if seen.insert(e.clone()) {
                        pending.push(e.clone());
                    }
                }
                modules.push(module);
            }
        }
        modules.sort_by(|a, b| a.name.cmp(&b.name));
        Ok(Self { modules })
    }

    /// Each module and declaration without a doc comment, as `<file>:<line>: <what>`. A
    /// module's doc is on its `module` declaration.
    pub fn undocumented(&self) -> Vec<String> {
        fn walk(out: &mut Vec<String>, m: &ApiModule, path: &str, decls: &[ApiDecl]) {
            for d in decls {
                let at = if path.is_empty() {
                    d.name.clone()
                } else {
                    format!("{path}.{}", d.name)
                };
                if d.doc.is_none() {
                    out.push(format!(
                        "{}:{}: {} {at} in {}",
                        m.file.display(),
                        d.line,
                        d.kind,
                        m.name
                    ));
                }
                walk(out, m, &at, &d.members);
            }
        }
        let mut out = Vec::new();
        for m in &self.modules {
            if m.doc.is_none() {
                out.push(format!("{}: module {}", m.file.display(), m.name));
            }
            walk(&mut out, m, "", &m.decls);
        }
        out
    }
}

fn failed(module: &str, message: String) -> Error {
    Error::Slang {
        module: module.to_owned(),
        message,
    }
}

/// Keywords that say what a declaration is, before its name, and the kind each gives it.
const KINDS: &[(&str, &str)] = &[
    ("struct", "struct"),
    ("class", "class"),
    ("interface", "interface"),
    ("enum", "enum"),
    ("typealias", "typealias"),
    ("typedef", "typealias"),
    ("namespace", "namespace"),
    ("property", "property"),
    ("__init", "init"),
    ("__subscript", "subscript"),
    ("associatedtype", "associatedtype"),
    ("import", "import"),
    ("implementing", "import"),
    ("__include", "import"),
];

/// What holds a declaration, which its visibility and kind depend on.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Parent {
    Module,
    Type,
    Enum,
}

/// Reads a module's declarations from its reflection and the text of its file.
struct Reader<'a> {
    session: &'a Session,
    source: Source,
    file: PathBuf,
    text: String,
    lines: Vec<String>,
    /// The byte offset of each line's start.
    starts: Vec<usize>,
}

impl<'a> Reader<'a> {
    fn new(session: &'a Session, source: Source) -> Result<Self, Error> {
        let file = session.file(&source);
        // The text Slang parsed, which its locations index.
        let text = session
            .reads()
            .text(&source)
            .map_err(|e| failed(&file.display().to_string(), e))?;
        let lines = text.lines().map(str::to_owned).collect();
        let starts = std::iter::once(0)
            .chain(text.match_indices('\n').map(|(i, _)| i + 1))
            .collect();
        Ok(Self {
            session,
            source,
            file,
            text,
            lines,
            starts,
        })
    }

    fn module(&self, name: &str, decl: *mut sys::SlangReflectionDecl) -> Result<ApiModule, Error> {
        let mut doc = None;
        let decls = self.members(decl, Parent::Module, &mut doc)?;
        Ok(ApiModule {
            name: name.to_owned(),
            file: self.file.clone(),
            doc,
            exports: exported_imports(&self.text),
            decls,
        })
    }

    fn error(&self, line: u32, message: impl std::fmt::Display) -> Error {
        failed(
            &format!("{}:{line}", self.file.display()),
            message.to_string(),
        )
    }

    /// The members of `parent_decl` its importers see. In a module they are those marked
    /// `public`; in a type, those not marked `private` or `internal`, as members take their
    /// type's visibility. The `module` declaration's doc goes to `module_doc`.
    fn members(
        &self,
        parent_decl: *mut sys::SlangReflectionDecl,
        parent: Parent,
        module_doc: &mut Option<String>,
    ) -> Result<Vec<ApiDecl>, Error> {
        use sys::SlangDeclKind as K;
        let api = &self.session.lib.api;
        let mut out = Vec::new();
        // SAFETY: decls come from modules of the live session.
        for (decl, kind) in unsafe { children(self.session, parent_decl) } {
            // SAFETY: as above.
            let name = unsafe { text(api.spReflectionDecl_getName(decl)) };
            // An extension has no location, nor do some of Slang's own declarations, nor what a
            // macro declares.
            let Some((source, line, column)) = self
                .session
                .decl_location(decl)
                .filter(|&(_, line, column)| line > 0 && column > 0)
            else {
                if !synthesized(&name) {
                    return Err(failed(
                        &self.file.display().to_string(),
                        format!("{name} has no place in the source, as a macro's declaration"),
                    ));
                }
                self.extension(decl)?;
                continue;
            };
            if source != self.source {
                return Err(self.error(
                    line,
                    format!(
                        "{name} is declared in {}, which this reader doesn't follow",
                        self.session.file(&source).display()
                    ),
                ));
            }
            // Slang counts columns in code points.
            let line_start = self.starts[line as usize - 1];
            let at = line_start
                + self.text[line_start..]
                    .char_indices()
                    .nth(column as usize - 1)
                    .map_or(0, |(i, _)| i);
            let found = &self.text[at..];
            let first = &found[..found
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(found.len())];
            // The `module` declaration is located at its keyword.
            if first == "module" && name != "module" {
                *module_doc = doc::doc_at(&self.lines, line);
                continue;
            }
            // `__init` (`$init`) and `__subscript` are located at their keyword, an operator at
            // its symbol. Slang adds declarations of its own at another declaration's name: a
            // struct's default `$init`, an interface's `This`, a requirement's default body
            // (`x$defaultImpl`), an attribute's declaration (`Host` at `HostAttribute`),
            // unnamed ones for derivatives. Any other mismatch is a declaration this reader
            // would miss.
            let at_keyword = KINDS.iter().any(|(k, _)| *k == first);
            let name = match name {
                _ if name.starts_with('$') && at_keyword => String::new(),
                _ if name == first => name,
                _ if synthesized(&name)
                    || first.strip_suffix("Attribute") == Some(name.as_str()) =>
                {
                    continue;
                }
                _ if first.is_empty() && self.text[..at].trim_end().ends_with("operator") => {
                    format!("operator{name}")
                }
                _ => {
                    return Err(self.error(
                        line,
                        format!(
                            "Slang locates {name:?} at {first:?}, which this reader doesn't know"
                        ),
                    ));
                }
            };
            let head = self.head(line, at, parent == Parent::Enum)?;
            // A declaration with no name, as `__init`, is located at its keyword.
            let upto = head.name + if name.is_empty() { first.len() } else { 0 };
            let before = words(&head.text[..upto]);
            let keyword = before
                .iter()
                .rev()
                .find_map(|w| KINDS.iter().find(|(k, _)| k == w).map(|&(_, kind)| kind));
            let kind = match (kind, keyword) {
                (_, Some("import")) => continue,
                (K::SLANG_DECL_KIND_STRUCT, _) => keyword.unwrap_or("struct"),
                (K::SLANG_DECL_KIND_FUNC, Some(k @ ("init" | "subscript"))) => k,
                (K::SLANG_DECL_KIND_FUNC, _) => "function",
                (K::SLANG_DECL_KIND_VARIABLE, _) if before.contains(&"const") => "constant",
                (K::SLANG_DECL_KIND_VARIABLE, _)
                    if parent == Parent::Module || before.contains(&"static") =>
                {
                    "variable"
                }
                (K::SLANG_DECL_KIND_VARIABLE, _) => "field",
                (K::SLANG_DECL_KIND_ENUM, _) => "enum",
                (K::SLANG_DECL_KIND_NAMESPACE, _) => "namespace",
                (_, Some(k)) => k,
                _ if parent == Parent::Enum => "case",
                _ => {
                    return Err(self.error(
                        line,
                        format!(
                            "{name:?} is a declaration this reader doesn't know: {}",
                            head.text
                        ),
                    ));
                }
            };
            let visibility = before
                .iter()
                .rev()
                .find(|w| matches!(**w, "public" | "internal" | "private"))
                .copied();
            if kind == "namespace" {
                // Its members are seen where marked `public`, whatever its own visibility.
                if let Some(m) = self.members(decl, Parent::Module, &mut None)?.first() {
                    return Err(self.error(
                        m.line,
                        format!("the reference pages don't show {}, in a namespace", m.name),
                    ));
                }
                continue;
            }
            let seen = match parent {
                Parent::Module => visibility == Some("public"),
                Parent::Type | Parent::Enum => !matches!(visibility, Some("private" | "internal")),
            };
            if !seen {
                continue;
            }

            let inner = match kind {
                "struct" | "class" | "interface" => Some(Parent::Type),
                "enum" => Some(Parent::Enum),
                _ => None,
            };
            let members = match inner {
                Some(inner) => self.members(decl, inner, module_doc)?,
                None => Vec::new(),
            };
            out.push(ApiDecl {
                name,
                kind,
                line,
                declaration: head.declaration(kind),
                body: self.text.as_bytes().get(head.end) == Some(&b'{'),
                doc: doc::doc_at(&self.lines, line),
                members,
            });
        }
        Ok(out)
    }

    /// Fails when importers see a member of the extension `decl`, which the pages don't show:
    /// a `public extension`'s members take its visibility, and another's are internal, as
    /// Slang rejects `public` there.
    fn extension(&self, decl: *mut sys::SlangReflectionDecl) -> Result<(), Error> {
        let members = self.members(decl, Parent::Type, &mut None)?;
        let Some(first) = members.first() else {
            return Ok(());
        };
        // The extension has no location: its keyword is the last before its first member.
        let upto = self
            .starts
            .get(first.line as usize)
            .copied()
            .unwrap_or(self.text.len());
        let public = self.text[..upto].rfind("extension").is_some_and(|e| {
            let line_start = self.text[..e].rfind('\n').map_or(0, |i| i + 1);
            words(&self.text[line_start..e]).contains(&"public")
        });
        if public {
            return Err(self.error(
                first.line,
                format!(
                    "the reference pages don't show {}, a member of a public extension",
                    first.name
                ),
            ));
        }
        Ok(())
    }

    /// The byte offset of the first non-blank byte at or after `at`.
    fn skip_blank(&self, at: usize) -> usize {
        at + (self.text[at..].len() - self.text[at..].trim_start().len())
    }

    /// The head of the declaration whose name is at byte `at` on 1-based line `line`: the
    /// statement holding `at`, from its start to the `{` of its body or the `;` that ends it,
    /// or a `,` at its top level in an enum's cases (`list`), with the attribute lines above
    /// it when it starts its line. A statement that starts on an earlier line is an error, as
    /// its modifiers would go unread.
    fn head(&self, line: u32, at: usize, list: bool) -> Result<Head, Error> {
        let line_start = self.skip_blank(self.starts[line as usize - 1]);
        let mut start = line_start;
        loop {
            let mut head = self.scan(start, list);
            if head.end > at {
                if start == line_start {
                    let lines = &self.lines[..line as usize - 1];
                    // The code line above: not blank, a comment, a preprocessor line or the
                    // continuation of one.
                    let above = (0..lines.len())
                        .rev()
                        .map(|i| lines[i].trim())
                        .enumerate()
                        .find(|&(back, l)| {
                            let i = lines.len() - 1 - back;
                            let continued = i > 0 && lines[i - 1].trim_end().ends_with('\\');
                            let code = l[..l.find("//").unwrap_or(l.len())].trim();
                            !(code.is_empty() || l.starts_with('#') || continued)
                        });
                    let ends = |l: &str| {
                        let code = l[..l.find("//").unwrap_or(l.len())].trim();
                        doc::is_attribute(code)
                            || code.ends_with([';', '{', '}', ']'])
                            || l.ends_with("*/")
                            || (list && code.ends_with(','))
                    };
                    if above.is_some_and(|(_, l)| !ends(l)) {
                        return Err(self.error(
                            line,
                            "the declaration starts on an earlier line; put its name on that line",
                        ));
                    }
                    let mut i = line as usize - 1;
                    while i > 0 && doc::is_attribute(&self.lines[i - 1]) {
                        i -= 1;
                        head.attributes.insert(0, self.lines[i].trim().to_owned());
                    }
                }
                head.name = head.offsets.partition_point(|&o| o < at);
                return Ok(head);
            }
            start = self.skip_blank(head.end + 1);
        }
    }

    /// Scans a statement from byte `start`, as [`Self::head`] describes.
    fn scan(&self, start: usize, list: bool) -> Head {
        let bytes = self.text.as_bytes();
        let mut head = Head {
            text: String::new(),
            offsets: Vec::new(),
            end: bytes.len(),
            name: 0,
            value: None,
            attributes: Vec::new(),
        };
        let mut depth = 0i32;
        // Generic parameters' `<>` before any value, whose defaults aren't the value.
        let mut angle = 0i32;
        let mut value = None;
        let mut i = start;
        while i < bytes.len() {
            let rest = &self.text[i..];
            if rest.starts_with("//") {
                i += rest.find('\n').unwrap_or(rest.len());
                continue;
            }
            if rest.starts_with("/*") {
                head.text.push(' ');
                head.offsets.push(i);
                i += rest.find("*/").map_or(rest.len(), |e| e + 2);
                continue;
            }
            match bytes[i] {
                b'{' if depth == 0 && value.is_none() => break,
                // A `}` here closes what holds the declaration, as after an enum's last case.
                b';' | b'}' if depth == 0 => break,
                b'<' if depth == 0 && value.is_none() => angle += 1,
                b'>' if depth == 0 && value.is_none() && angle > 0 => angle -= 1,
                // A value's braces are an initializer list.
                b'(' | b'[' | b'{' => depth += 1,
                b')' | b']' | b'}' => depth -= 1,
                b',' if depth == 0 && list => break,
                b'=' if depth == 0
                    && angle == 0
                    && value.is_none()
                    && bytes.get(i + 1) != Some(&b'=')
                    && !matches!(head.text.as_bytes().last(), Some(b'<' | b'>' | b'!' | b'=')) =>
                {
                    value = Some(head.text.len());
                }
                b'\n' if value.is_some() => head.value = value,
                _ => {}
            }
            let ch = rest.chars().next().expect("not at the end");
            head.text.push(ch);
            head.offsets.extend(std::iter::repeat_n(i, ch.len_utf8()));
            i += ch.len_utf8();
        }
        head.end = i;
        head
    }
}

/// A declaration's head, as [`Reader::head`] finds it.
struct Head {
    /// Its text, comments left out.
    text: String,
    /// The file offset of each byte of `text`.
    offsets: Vec<usize>,
    /// The file offset of the `{`, `;`, `,` or `}` that ends it.
    end: usize,
    /// The offset in `text` of the declaration's name.
    name: usize,
    /// The offset in `text` of an `=` whose value spans lines.
    value: Option<usize>,
    /// The attribute lines above it.
    attributes: Vec<String>,
}

impl Head {
    fn declaration(&self, kind: &str) -> String {
        let text = match self.value {
            Some(v) if kind != "typealias" => &self.text[..v],
            _ => &self.text,
        };
        let mut out = self.attributes.join("\n");
        if !out.is_empty() {
            out.push('\n');
        }
        out.push_str(
            &words(text)
                .join(" ")
                .replace("( ", "(")
                .replace(" )", ")")
                .replace("[ ", "[")
                .replace(" ]", "]"),
        );
        out
    }
}

/// The whitespace-separated words of `text`.
fn words(text: &str) -> Vec<&str> {
    text.split_whitespace().collect()
}

/// Whether a declaration named `name` with no place of its own in the source is one Slang adds.
fn synthesized(name: &str) -> bool {
    name.is_empty() || name.contains('$') || name == "This"
}
