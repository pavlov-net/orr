//! Slang declarations and their visibility, read from source: the lint on redundant member
//! `public` that every build runs, and [`visibility_lints`], which keeps a workspace's `public`
//! to its API modules and to what other modules use.

use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};

use super::lint::{Lint, LintError, is_slang};
use super::roots::Root;
use super::toolchain::LANGUAGE;

/// A crate's Slang as [`visibility_lints`] reads it.
#[derive(Clone, Debug)]
pub struct SlangCrate {
    /// The name its modules are imported under.
    pub prefix: String,
    /// Its shader root.
    pub root: PathBuf,
    /// Its API modules, by their path under the root (`media.froxel`): the modules apps' own
    /// kernels import or link. Every `public` declaration in them is API.
    pub api: Vec<String>,
}

/// A top-level declaration, or one in a namespace.
#[derive(Debug)]
struct Item {
    public: bool,
    /// Empty for an extension's header or member.
    name: String,
    line: u32,
    /// A `///` comment ends on the line above its first line, or a `///<` comment follows it
    /// on one of its lines, or it is a constant on the line after a documented constant.
    doc: bool,
    /// Where a type outside the declaration can appear in it: the whole of a struct, class,
    /// enum or interface, else the text before its body or initializer.
    exposed: Range<usize>,
}

/// One file's declarations.
#[derive(Debug, Default)]
struct Scan {
    items: Vec<Item>,
    /// The lines of members of a struct, class, enum or interface that say `public`.
    member_public: Vec<u32>,
}

/// `src` with comments and string literals blanked, lines kept, and with `directives` its
/// preprocessor lines too.
pub(super) fn blank(src: &str, directives: bool) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let mut i = 0;
    let mut line_start = true;
    let clear = |out: &mut Vec<u8>, r: Range<usize>| {
        for c in &mut out[r] {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    };
    while i < b.len() {
        let start = i;
        match b[i] {
            b'/' if b.get(i + 1) == Some(&b'/') => {
                while i < b.len() && b[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if b.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                    i += 1;
                }
                i = (i + 2).min(b.len());
            }
            b'"' => {
                i += 1;
                while i < b.len() && b[i] != b'"' {
                    i += if b[i] == b'\\' { 2 } else { 1 };
                }
                i = (i + 1).min(b.len());
            }
            b'#' if line_start && directives => {
                // A directive runs on past a line that ends in `\`, and past the end of a block
                // comment it opens.
                while i < b.len() && !(b[i] == b'\n' && b[i - 1] != b'\\') {
                    if b[i] == b'/' && b.get(i + 1) == Some(&b'*') {
                        i += 2;
                        while i < b.len() && !(b[i] == b'*' && b.get(i + 1) == Some(&b'/')) {
                            i += 1;
                        }
                        i = (i + 2).min(b.len());
                    } else {
                        i += 1;
                    }
                }
            }
            c => {
                if c == b'\n' {
                    line_start = true;
                } else if !c.is_ascii_whitespace() {
                    line_start = false;
                }
                i += 1;
                continue;
            }
        }
        clear(&mut out, start..i);
    }
    String::from_utf8(out).expect("blanking replaces whole ASCII runs")
}

fn idents(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|w| w.starts_with(|c: char| c.is_ascii_alphabetic() || c == '_'))
}

/// The end of the statement or header starting at `at`: the index of its `;`, or of the `{`
/// opening its body. Braces after a top-level `=` are an initializer's; an `=` in a generic
/// parameter list is a default, and one in `==`, `<=`, `>=` or `!=` an operator's name.
fn header_end(t: &[u8], at: usize) -> (usize, bool) {
    let (mut depth, mut angle, mut init, mut i) = (0i32, 0i32, false, at);
    while i < t.len() {
        let prev = if i > at { t[i - 1] } else { b' ' };
        match t[i] {
            b'(' | b'[' => depth += 1,
            b')' | b']' => depth -= 1,
            b'<' if depth == 0 && !init && t.get(i + 1) != Some(&b'=') => angle += 1,
            b'>' if depth == 0 && !init && prev != b'-' && t.get(i + 1) != Some(&b'=') => {
                angle -= 1;
            }
            b'=' if depth == 0
                && angle <= 0
                && !matches!(prev, b'=' | b'<' | b'>' | b'!')
                && t.get(i + 1) != Some(&b'=') =>
            {
                init = true;
            }
            b'{' if init => depth += 1,
            b'}' if init => depth -= 1,
            b'{' if depth == 0 => return (i, true),
            b';' if depth == 0 => return (i, false),
            _ => {}
        }
        i += 1;
    }
    (t.len(), false)
}

/// The index past the `}` closing the body whose `{` is at `open`.
fn body_end(t: &[u8], open: usize) -> usize {
    let mut depth = 0;
    for (i, &c) in t.iter().enumerate().skip(open) {
        match c {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return i + 1;
                }
            }
            _ => {}
        }
    }
    t.len()
}

/// The index past the bracket closing the one `h` starts with.
fn past_bracket(h: &str, open: char, close: char) -> usize {
    let mut depth = 0;
    h.char_indices()
        .find(|&(_, c)| {
            depth += i32::from(c == open) - i32::from(c == close);
            depth == 0
        })
        .map_or(h.len(), |(i, _)| i + 1)
}

/// `h` past its leading attributes and `__generic<...>` parameter lists.
fn past_attributes(h: &str) -> &str {
    let mut h = h.trim_start();
    loop {
        if h.starts_with('[') {
            h = h[past_bracket(h, '[', ']')..].trim_start();
        } else if let Some(rest) = h.strip_prefix("__generic").map(str::trim_start)
            && rest.starts_with('<')
        {
            h = rest[past_bracket(rest, '<', '>')..].trim_start();
        } else {
            return h;
        }
    }
}

/// A header's modifiers, and its text from the first word after them.
fn modifiers(h: &str) -> (Vec<&str>, &str) {
    let mut found = Vec::new();
    let mut h = past_attributes(h);
    while let Some((w, rest)) = first_word(h)
        && MODIFIERS.contains(&w)
    {
        found.push(w);
        h = past_attributes(rest);
    }
    (found, h)
}

/// The first word of `h` and the text after it.
fn first_word(h: &str) -> Option<(&str, &str)> {
    let w = idents(h).next()?;
    h.starts_with(w).then(|| (w, &h[w.len()..]))
}

const MODIFIERS: &[&str] = &[
    "public",
    "internal",
    "private",
    "static",
    "const",
    "inline",
    "extern",
    "export",
    "__exported",
    "groupshared",
    "uniform",
];

enum Head {
    /// Imports, module declarations and anything else that declares no name.
    Skip,
    Type(String),
    Extension,
    Namespace,
    Other(String),
}

/// What the header `h`, past its modifiers, declares.
fn head(h: &str) -> Head {
    let Some((word, rest)) = first_word(h) else {
        return Head::Skip;
    };
    // The next word, past attributes, and with `enum class` past `class`.
    let name = |rest: &str| {
        let mut rest = past_attributes(rest);
        if word == "enum"
            && let Some(("class", after)) = first_word(rest)
        {
            rest = past_attributes(after);
        }
        first_word(rest).map_or_else(String::new, |(w, _)| w.to_owned())
    };
    match word {
        "import" | "module" | "implementing" | "__include" => Head::Skip,
        "struct" | "class" | "enum" | "interface" => Head::Type(name(rest)),
        "typealias" => Head::Other(name(rest)),
        "extension" => Head::Extension,
        "namespace" => Head::Namespace,
        _ => other_name(h).map_or(Head::Skip, Head::Other),
    }
}

/// The name of a function or variable from its header: the last word outside generic parameter
/// lists before its parameters, or before its semantic, array size, initializer or end.
fn other_name(h: &str) -> Option<String> {
    let b = h.as_bytes();
    let mut angle = 0;
    let mut outer = String::new();
    for (i, &c) in b.iter().enumerate() {
        match c {
            b'<' => {
                angle += 1;
                outer.push(' ');
            }
            b'>' => angle -= 1,
            b'(' | b'[' | b'=' if angle <= 0 => break,
            b':' if angle <= 0 && b.get(i + 1) != Some(&b':') && (i == 0 || b[i - 1] != b':') => {
                break;
            }
            _ if angle <= 0 => outer.push(char::from(c)),
            _ => {}
        }
    }
    idents(&outer).last().map(str::to_owned)
}

/// Reads one file's declarations.
struct Scanner<'a> {
    /// The file, blanked.
    text: &'a str,
    /// The file's lines as written, for comments.
    raw: Vec<&'a str>,
    /// Where each line starts in `text`.
    starts: Vec<usize>,
    out: Scan,
}

impl Scanner<'_> {
    fn line_of(&self, at: usize) -> u32 {
        self.starts.partition_point(|&s| s <= at) as u32
    }

    /// The statements in `from..to`: top-level ones, or with `members` a type's.
    fn scope(&mut self, from: usize, to: usize, members: bool) {
        let t = &self.text.as_bytes()[..to];
        // The last line of the latest top-level declaration, with whether it is documented,
        // while it is a constant.
        let mut group = None;
        let mut i = from;
        while i < to {
            if t[i].is_ascii_whitespace() || t[i] == b';' || t[i] == b',' {
                i += 1;
                continue;
            }
            let (end, body) = header_end(t, i);
            let next = if body { body_end(t, end) } else { end + 1 };
            let (mods, words) = modifiers(&self.text[i..end]);
            let kind = head(words);
            if !members {
                group = self.top(i..end, next, &mods, kind, body, group);
            } else {
                if mods.contains(&"public") {
                    let line = self.line_of(i);
                    self.out.member_public.push(line);
                }
                if let Head::Type(_) = kind
                    && body
                {
                    self.scope(end + 1, next - 1, true);
                }
            }
            i = next;
        }
    }

    /// A top-level statement whose header is `header` and which ends at `next`, after one whose
    /// constant `group` is given. Returns its own.
    fn top(
        &mut self,
        header: Range<usize>,
        next: usize,
        mods: &[&str],
        kind: Head,
        body: bool,
        group: Option<(u32, bool)>,
    ) -> Option<(u32, bool)> {
        let Range { start, end } = header;
        let line = self.line_of(start);
        let last = self.line_of(end);
        let mut doc = line >= 2 && self.raw[line as usize - 2].trim_start().starts_with("///")
            || self.raw[line as usize - 1..(last as usize).min(self.raw.len())]
                .iter()
                .any(|l| l.contains("///<"));
        let mut public = mods.contains(&"public");
        let mut group_out = None;
        let (name, exposed) = match kind {
            Head::Skip => return None,
            Head::Namespace => {
                self.scope(end + 1, next - 1, false);
                return None;
            }
            // An extension's members are not its type's and keep their own visibility. Its
            // header and its public members' signatures expose what they name.
            Head::Extension => {
                let mut signatures = Vec::new();
                signatures.push(start..end);
                if body {
                    let t = &self.text.as_bytes()[..next - 1];
                    let mut i = end + 1;
                    while i < t.len() {
                        if t[i].is_ascii_whitespace() || t[i] == b';' {
                            i += 1;
                            continue;
                        }
                        let (e, member_body) = header_end(t, i);
                        if modifiers(&self.text[i..e]).0.contains(&"public") {
                            signatures.push(i..e);
                        }
                        i = if member_body { body_end(t, e) } else { e + 1 };
                    }
                }
                public |= signatures.len() > 1;
                for exposed in signatures {
                    self.out.items.push(Item {
                        public,
                        name: String::new(),
                        line,
                        doc,
                        exposed,
                    });
                }
                return None;
            }
            Head::Type(name) => {
                if body {
                    self.scope(end + 1, next - 1, true);
                }
                (name, start..next)
            }
            Head::Other(name) => {
                // Constants on consecutive lines are one group, which the first one's comment
                // documents.
                let constant = mods.contains(&"const");
                doc |= constant
                    && group.is_some_and(|(prev_last, prev_doc)| prev_doc && prev_last + 1 == line);
                group_out = constant.then_some((last, doc));
                (name, start..end)
            }
        };
        self.out.items.push(Item {
            public,
            name,
            line,
            doc,
            exposed,
        });
        group_out
    }
}

/// The declarations of `src`, whose [`blank`]ed text is `text`.
fn scan(src: &str, text: &str) -> Scan {
    let starts = std::iter::once(0)
        .chain(text.match_indices('\n').map(|(i, _)| i + 1))
        .collect();
    let mut s = Scanner {
        text,
        raw: src.lines().collect(),
        starts,
        out: Scan::default(),
    };
    s.scope(0, text.len(), false);
    s.out
}

/// Whether `src` is Slang at the language version orr builds with: it names no other.
fn current_language(src: &str) -> bool {
    src.lines()
        .map(str::trim_start)
        .filter_map(|l| l.strip_prefix("#language"))
        .all(|l| l.split_whitespace().last() == Some(LANGUAGE))
}

/// [`Lint::MemberPublic`] over one source file.
pub(super) fn member_public(path: &Path, src: &str) -> Vec<LintError> {
    if path.extension().is_none_or(|e| e != "slang") || !current_language(src) {
        return Vec::new();
    }
    scan(src, &blank(src, true))
        .member_public
        .into_iter()
        .map(|line| LintError {
            lint: Lint::MemberPublic,
            module: format!("{}:{line}", path.display()),
            message: "a member takes its type's visibility; drop `public`".into(),
        })
        .collect()
}

/// Imports of a blanked file: each module name with whether it is `__exported`.
fn imports(text: &str) -> Vec<(bool, String)> {
    let mut out = Vec::new();
    for stmt in text.split([';', '{', '}']) {
        let mut words = idents_dotted(stmt);
        let first = words.next();
        let (exported, word) = match first {
            Some("__exported") => (true, words.next()),
            w => (false, w),
        };
        if word == Some("import")
            && let Some(name) = words.next()
        {
            out.push((exported, name.to_owned()));
        }
    }
    out
}

fn idents_dotted(text: &str) -> impl Iterator<Item = &str> {
    text.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '.'))
        .filter(|w| !w.is_empty())
}

/// A Slang source as a user of modules.
struct User<'a> {
    /// The module it is a file of, if any.
    module: Option<&'a str>,
    /// Its imports, with whether each is `__exported`.
    imports: Vec<(bool, String)>,
    /// The words it holds, those of its macros included.
    words: HashSet<String>,
    /// The modules whose declarations it can name.
    visible: HashSet<String>,
}

/// A file of a crate's module.
struct Source {
    path: PathBuf,
    module: String,
    api: bool,
    text: String,
    scan: Scan,
}

impl Source {
    /// Its named `public` declarations.
    fn public(&self) -> impl Iterator<Item = &Item> {
        self.scan
            .items
            .iter()
            .filter(|i| i.public && !i.name.is_empty())
    }

    fn at(&self, item: &Item) -> String {
        format!("{}:{}", self.path.display(), item.line)
    }
}

/// Every Slang source under `dir`: `.slang`, `.slangh` and `.h` files.
pub fn slang_sources(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else {
            continue;
        };
        for e in entries.filter_map(Result::ok) {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if is_slang(&p) {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Checks the `public` declarations of `crates` against the files of `users`, every Slang source
/// that may import them (the crates' own included):
///
/// - [`Lint::UnusedPublic`]: a top-level `public` declaration outside the API modules that no
///   other module names, and no public declaration of its own module names outside a function
///   body. A file names a module's declarations only where it imports the module, directly or
///   through `__exported import`s.
/// - [`Lint::ApiDoc`]: a top-level `public` declaration of an API module without a `///` comment
///   before it or a `///<` comment after it, and an API module that does not exist. A target's
///   form of a module (`pipeline.metal.slang`) and the module's own file share comments on the
///   declarations both have, and constants on consecutive lines share the first one's.
///
/// Files that name another language version than orr's are skipped.
pub fn visibility_lints(crates: &[SlangCrate], users: &[PathBuf]) -> Vec<LintError> {
    let mut lints = Vec::new();
    let mut sources = Vec::new();
    // Each crate file's module and text.
    let mut files: HashMap<PathBuf, (String, String)> = HashMap::new();
    for c in crates {
        let root = Root::prefixed(&c.prefix, &c.root);
        let api: BTreeSet<String> = c.api.iter().map(|m| format!("{}.{m}", c.prefix)).collect();
        let mut found = BTreeSet::new();
        for path in slang_sources(&c.root) {
            if path.extension().is_none_or(|e| e != "slang") {
                continue;
            }
            let (Some(module), Ok(src)) = (root.module_name(&path), std::fs::read_to_string(&path))
            else {
                continue;
            };
            found.insert(module.clone());
            if current_language(&src) {
                let text = blank(&src, true);
                sources.push(Source {
                    scan: scan(&src, &text),
                    api: api.contains(&module),
                    path: path.clone(),
                    module: module.clone(),
                    text,
                });
            }
            files.insert(path, (module, src));
        }
        for missing in api.difference(&found) {
            lints.push(LintError {
                lint: Lint::ApiDoc,
                module: c.root.display().to_string(),
                message: format!("API module {missing} does not exist"),
            });
        }
    }
    let text_of: HashMap<&Path, &str> = sources
        .iter()
        .map(|s| (s.path.as_path(), s.text.as_str()))
        .collect();
    let mut users: Vec<User> = users
        .iter()
        .filter_map(|path| {
            let (module, src) = match files.get(path) {
                Some((m, src)) => (Some(m.as_str()), Cow::Borrowed(src.as_str())),
                None => (None, Cow::Owned(std::fs::read_to_string(path).ok()?)),
            };
            let imports = match text_of.get(path.as_path()) {
                Some(text) => imports(text),
                None => imports(&blank(&src, true)),
            };
            Some(User {
                module,
                imports,
                // A macro's uses count where it is defined.
                words: idents(&blank(&src, false)).map(str::to_owned).collect(),
                visible: HashSet::new(),
            })
        })
        .collect();
    let mut exports: HashMap<&str, Vec<String>> = HashMap::new();
    for u in &users {
        if let Some(m) = u.module {
            let exported = u.imports.iter().filter(|(e, _)| *e).map(|(_, n)| n.clone());
            exports.entry(m).or_default().extend(exported);
        }
    }
    for u in &mut users {
        let mut stack: Vec<&str> = u.imports.iter().map(|(_, n)| n.as_str()).collect();
        while let Some(m) = stack.pop() {
            if u.visible.insert(m.to_owned()) {
                stack.extend(exports.get(m).into_iter().flatten().map(String::as_str));
            }
        }
    }
    // The files of each module that document a public declaration of each name.
    let mut documented: HashMap<(&str, &str), Vec<&Path>> = HashMap::new();
    for s in &sources {
        for item in s.public().filter(|i| i.doc) {
            let files = documented.entry((&s.module, &item.name)).or_default();
            files.push(&s.path);
        }
    }
    for s in sources.iter().filter(|s| s.api) {
        for item in s.public() {
            // Another file of the module is a target's form of it, or the module's file, which
            // a form shares comments with.
            let shared = documented
                .get(&(s.module.as_str(), item.name.as_str()))
                .is_some_and(|files| files.iter().any(|&f| f != s.path));
            if !item.doc && !shared {
                lints.push(LintError {
                    lint: Lint::ApiDoc,
                    module: s.at(item),
                    message: format!(
                        "public `{}` of an API module has no `///` comment",
                        item.name
                    ),
                });
            }
        }
    }

    // Per module, the words of each public declaration's exposed text.
    let mut exposed: HashMap<&str, Vec<(&Item, HashSet<&str>)>> = HashMap::new();
    for s in &sources {
        let list = exposed.entry(&s.module).or_default();
        for item in s.scan.items.iter().filter(|i| i.public) {
            list.push((item, idents(&s.text[item.exposed.clone()]).collect()));
        }
    }
    for s in sources.iter().filter(|s| !s.api) {
        for item in s.public() {
            // Operators are used without their name.
            let operator = item.name == "operator";
            let elsewhere = users.iter().any(|u| {
                u.module != Some(s.module.as_str())
                    && (operator || u.words.contains(&item.name))
                    && u.visible.contains(&s.module)
            });
            let exposed = exposed[s.module.as_str()].iter().any(|(other, words)| {
                !std::ptr::eq(*other, item) && words.contains(item.name.as_str())
            });
            if !elsewhere && !exposed {
                lints.push(LintError {
                    lint: Lint::UnusedPublic,
                    module: s.at(item),
                    message: format!(
                        "public `{}` is used by no other module and {} is not an API module; drop `public`",
                        item.name, s.module
                    ),
                });
            }
        }
    }
    lints
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_reads_names_docs_and_member_public() {
        let src = "\
module m;
import a.b;
/// Documented.
[ForceInline]
public float f<T : I>(T x) { return {}; }
public ConstantBuffer<L> launch : register(b3);
/// A group.
public static const float3 C = { 1, 2, 3 };
public static const uint D = 0;
#define X(a) \\
    { a }
public struct S
{
    public float x;
    struct N { public uint y; }
    float g() { return 0; }
}
public extension S
{
    public float h() { return 1; }
}
namespace n { public typealias T = S; }
__generic<U> public struct G<V = float> { public V v; }
public enum class E { A }
bool operator==(S a, S b) { return true; }
";
        let s = scan(src, &blank(src, true));
        let names: Vec<_> = s
            .items
            .iter()
            .map(|i| (i.name.as_str(), i.line, i.doc))
            .collect();
        assert_eq!(
            names,
            [
                ("f", 4, true),
                ("launch", 6, false),
                ("C", 8, true),
                ("D", 9, true),
                ("S", 12, false),
                ("", 18, false),
                ("", 18, false),
                ("T", 22, false),
                ("G", 23, false),
                ("E", 24, false),
                ("operator", 25, false)
            ]
        );
        assert_eq!(s.member_public, [14, 15, 23]);
    }
}
