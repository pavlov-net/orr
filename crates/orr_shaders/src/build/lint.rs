use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::layout::Plan;
use super::model::{Emitted, Model, Scalar, Ty};
use super::roots::{Root, Source};
use crate::Stage;
use crate::abi::MAX_INLINE_ROOT_BYTES;

/// A rule the build checks on every module. [`Build::allow`](super::Build::allow) turns
/// one off.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Lint {
    /// `root` is the only shader parameter besides specialization constants and the Metal
    /// bindings of `orr_shaders.abi`: no other globals, and no entry-point uniforms but a ray
    /// tracing entry's, which are its shader record.
    SingleRoot,
    /// Root size is a multiple of 16; members are 32/64-bit scalars, 4-vectors, matrices
    /// with 4-wide rows, heap slots, TLAS addresses and pointers, each at its native
    /// alignment.
    RootLayout,
    /// Every field starts where the previous one ends and a struct's size is the sum of
    /// its fields.
    ImplicitPadding,
    /// No `bool` in roots or records.
    Bool,
    /// Specialization constants take explicit ids (`[vk::constant_id(N)]`).
    SpecIds,
    /// `DescriptorHandle`, `getDescriptorFromHandle` and `RaytracingAccelerationStructure(`
    /// appear only in `orr_shaders.abi`.
    HeapTokens,
    /// `RayQuery` appears only in `orr_shaders.trace`.
    RayQuery,
    /// The ray tracing pipeline's intrinsics (`TraceRay`, `CallShader`, `HitObject`,
    /// `ReorderThread`, `ReportHit`, `IgnoreHit`, `DispatchRaysIndex` and the other system values
    /// of its stages) appear only in `orr_shaders.pipeline`, whose compute form stands in for
    /// them where a target has no such pipeline.
    Pipeline,
    /// Cooperative-vector names appear only in `orr_shaders.coopvec`.
    CoopVec,
    /// Every 64-bit atomic is a max whose result is unused.
    Atomic64,
    /// No pointer is stepped back by a constant (`p - 1`, `p + N - 1`): NVIDIA's driver adds the
    /// step's bytes as an unsigned 32-bit offset, 4 GiB past where the pointer should land.
    PointerStep,
    /// No word's halves are converted by two instructions, `f16tof32(w)` and `f16tof32(w >> 16)`:
    /// a kernel specialized to its scene can come out with them swapped on NVIDIA's driver.
    /// `unpackHalf2x16ToFloat(w)` takes one for both.
    SplitHalves,
    /// No instruction takes an undefined value: a variable, or a member of a struct, that is read
    /// where nothing has set it.
    Undefined,
    /// No two shader roots define the same top-level import name: a prefix, or a file or
    /// directory directly under a root without one.
    DuplicateImport,
    /// A struct is generated only by the crate whose shader root declares it; others map
    /// it with [`Build::extern_type`](super::Build::extern_type).
    Ownership,
    /// A `[Host]` constant lies under a shader root and has one value in every kernel that
    /// loads it.
    HostConst,
    /// A kernel with a ray tracing entry declares its root, if any, with `ORR_ROOT_INLINE`, whose
    /// kernels have only compute and ray tracing entries and a root of at most
    /// [`MAX_INLINE_ROOT_BYTES`](crate::abi::MAX_INLINE_ROOT_BYTES).
    InlineRoot,
    /// The module's compute and mesh-pipeline entries emit MSL, lay out roots and pointees
    /// as the SPIR-V does, and the MSL has none of the constructs Metal rejects: 64-bit
    /// fetch atomics, a ray query inside a struct, a kernel parameter without a binding.
    /// Checked only with [`Build::metal_check`](super::Build::metal_check).
    Metal,
}

impl Lint {
    /// A lint on a module's code, which compiling a variant of it checks, not the build: a
    /// build that allows one gives its modules other keys.
    pub fn on_code(self) -> bool {
        matches!(
            self,
            Self::Atomic64 | Self::PointerStep | Self::SplitHalves | Self::Undefined | Self::Metal
        )
    }
}

impl fmt::Display for Lint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(self, f)
    }
}

/// One lint failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LintError {
    /// The lint that failed.
    pub lint: Lint,
    /// The module or file it was found in.
    pub module: String,
    /// What broke it, and where.
    pub message: String,
}

impl fmt::Display for LintError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {} [{}]", self.module, self.message, self.lint)
    }
}

struct TokenRule {
    lint: Lint,
    exact: &'static [&'static str],
    prefixes: &'static [&'static str],
    /// Flagged only when followed by `(`.
    calls: &'static [&'static str],
    /// The one module of `orr_shaders` allowed to use them.
    home: Option<&'static str>,
}

const TOKEN_RULES: &[TokenRule] = &[
    TokenRule {
        lint: Lint::HeapTokens,
        exact: &["DescriptorHandle", "getDescriptorFromHandle"],
        prefixes: &[],
        calls: &["RaytracingAccelerationStructure"],
        home: Some("abi"),
    },
    TokenRule {
        lint: Lint::RayQuery,
        exact: &["RayQuery"],
        prefixes: &[],
        calls: &[],
        home: Some("trace"),
    },
    TokenRule {
        lint: Lint::Pipeline,
        exact: &[
            "ReorderThread",
            "HitObject",
            "BuiltInTriangleIntersectionAttributes",
        ],
        prefixes: &[],
        calls: &[
            "TraceRay",
            "CallShader",
            "ReportHit",
            "IgnoreHit",
            "AcceptHitAndEndSearch",
            "DispatchRaysIndex",
            "DispatchRaysDimensions",
            "RayTCurrent",
            "RayTMin",
            "RayFlags",
            "HitKind",
            "InstanceIndex",
            "InstanceID",
            "GeometryIndex",
            "PrimitiveIndex",
            "WorldRayOrigin",
            "WorldRayDirection",
            "ObjectRayOrigin",
            "ObjectRayDirection",
            "ObjectToWorld",
            "ObjectToWorld3x4",
            "ObjectToWorld4x3",
            "WorldToObject",
            "WorldToObject3x4",
            "WorldToObject4x3",
            "HitTriangleVertexPosition",
            "GetClusterID",
        ],
        home: Some("pipeline"),
    },
    TokenRule {
        lint: Lint::CoopVec,
        exact: &[],
        prefixes: &["CoopVec", "coopVec", "OpCooperativeVector"],
        calls: &[],
        home: Some("coopvec"),
    },
    TokenRule {
        lint: Lint::SpecIds,
        exact: &["SpecializationConstant", "specialization_constant"],
        prefixes: &[],
        calls: &[],
        home: None,
    },
];

/// The length of the comment or string literal `text` starts with. A literal that doesn't end on
/// its line ends with the line.
fn skipped(text: &str) -> Option<usize> {
    if text.starts_with("//") {
        return Some(text.find('\n').unwrap_or(text.len()));
    }
    if let Some(comment) = text.strip_prefix("/*") {
        return Some(comment.find("*/").map_or(text.len(), |i| i + 4));
    }
    let literal = text.strip_prefix('"')?;
    let mut escaped = false;
    let end = literal.char_indices().find_map(|(i, c)| match c {
        '\n' => Some(i),
        _ if escaped => {
            escaped = false;
            None
        }
        '\\' => {
            escaped = true;
            None
        }
        '"' => Some(i + 1),
        _ => None,
    });
    Some(end.map_or(text.len(), |i| i + 1))
}

/// `text` with a space for each comment.
pub(super) fn without_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    // Both are ASCII, which no byte of another character is.
    while let Some(at) = rest.bytes().position(|b| matches!(b, b'"' | b'/')) {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let len = skipped(rest);
        match len {
            Some(_) if rest.starts_with('/') => out.push(' '),
            _ => out.push_str(&rest[..len.unwrap_or(1)]),
        }
        rest = &rest[len.unwrap_or(1)..];
    }
    out.push_str(rest);
    out
}

/// Identifiers with their line and whether `(` follows, outside comments and strings.
pub(super) fn tokens(src: &str) -> Vec<(&str, u32, bool)> {
    let b = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    let mut line = 1;
    while i < b.len() {
        match b[i] {
            b'\n' => {
                line += 1;
                i += 1;
            }
            b'/' | b'"' if let Some(len) = skipped(&src[i..]) => {
                line += src[i..i + len].matches('\n').count() as u32;
                i += len;
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                let start = i;
                while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                    i += 1;
                }
                let mut j = i;
                while j < b.len() && (b[j] == b' ' || b[j] == b'\t') {
                    j += 1;
                }
                out.push((&src[start..i], line, b.get(j) == Some(&b'(')));
            }
            _ => i += 1,
        }
    }
    out
}

/// Token lints over `source`, the file at `path` with the text `src`.
pub(super) fn source_lints(source: &Source, path: &Path, src: &str) -> Vec<LintError> {
    let mut out = Vec::new();
    for (token, line, call) in tokens(src) {
        for rule in TOKEN_RULES {
            let hit = rule.exact.contains(&token)
                || rule.prefixes.iter().any(|p| token.starts_with(p))
                || (call && rule.calls.contains(&token));
            if !hit {
                continue;
            }
            if rule.home.is_some_and(|home| in_library(source, home)) {
                continue;
            }
            let place = match rule.home {
                Some(home) => format!("; it belongs in orr_shaders.{home}"),
                None => String::new(),
            };
            out.push(LintError {
                lint: rule.lint,
                module: format!("{}:{line}", path.display()),
                message: if rule.lint == Lint::SpecIds {
                    format!("`{token}` numbers constants implicitly; use [vk::constant_id(N)]")
                } else {
                    format!("`{token}`{place}")
                },
            });
        }
    }
    out
}

/// Whether `source` is `orr_shaders.<module>`, or a target's form of it.
fn in_library(source: &Source, module: &str) -> bool {
    source.own().as_str() == format!("/orr_shaders/{module}.slang")
}

/// Lints read from a compiled module's model and the generated layout.
pub(super) fn model_lints(
    module: &str,
    model: &Model,
    plans: &HashMap<String, Plan>,
) -> Vec<LintError> {
    let mut out = Vec::new();
    let mut push = |lint, message: String| {
        out.push(LintError {
            lint,
            module: module.to_owned(),
            message,
        });
    };
    for p in &model.stray_params {
        if p.file.as_ref().is_some_and(|f| in_library(f, "abi")) {
            continue;
        }
        let place = match &p.entry {
            Some(e) => format!("entry point {e} has uniform parameter {}", p.name),
            None => format!("global parameter {}", p.name),
        };
        push(
            Lint::SingleRoot,
            format!("{place}; `root` is the only parameter"),
        );
    }
    if model.inline_root {
        for e in &model.entries {
            if !(e.stage == Stage::Compute || e.stage.ray_tracing()) {
                push(
                    Lint::InlineRoot,
                    format!(
                        "entry point {} is a {:?} entry, which cannot use ORR_ROOT_INLINE",
                        e.name, e.stage
                    ),
                );
            }
        }
    } else if let Some(e) = model
        .entries
        .iter()
        .find(|e| model.root.is_some() && e.stage.ray_tracing())
    {
        push(
            Lint::InlineRoot,
            format!(
                "{:?} entry point {}: a kernel with ray tracing entries declares its root with ORR_ROOT_INLINE",
                e.stage, e.name
            ),
        );
    }
    if let Some(root) = &model.root {
        let def = &model.structs[root];
        let size = plans[root].size;
        if model.inline_root && size as usize > MAX_INLINE_ROOT_BYTES {
            push(
                Lint::InlineRoot,
                format!("inline root {root} is {size} bytes, over {MAX_INLINE_ROOT_BYTES}"),
            );
        }
        if !size.is_multiple_of(16) {
            push(
                Lint::RootLayout,
                format!("root {root} is {size} bytes, not a multiple of 16"),
            );
        }
        for f in &def.fields {
            match root_member_alignment(&f.ty) {
                None => push(
                    Lint::RootLayout,
                    format!(
                        "root field {} is {}; roots hold 32/64-bit scalars, 4-vectors, matrices with 4-wide rows, arrays of 16-byte ones, heap slots, Tlas and pointers",
                        f.name,
                        describe(&f.ty)
                    ),
                ),
                Some(a) if !f.offset.is_multiple_of(a) => push(
                    Lint::RootLayout,
                    format!(
                        "root field {} at offset {} is not at its native alignment {a}",
                        f.name, f.offset
                    ),
                ),
                Some(_) => {}
            }
        }
    }
    for (name, def) in &model.structs {
        for (next, bytes) in plans[name].gaps(def) {
            let place = match next {
                Some(f) => format!("before field {f}"),
                None => "at the end".to_owned(),
            };
            push(
                Lint::ImplicitPadding,
                format!(
                    "struct {name} has {bytes} bytes of implicit padding {place}; add explicit _pad fields"
                ),
            );
        }
        for f in &def.fields {
            if has_bool(&f.ty) {
                push(
                    Lint::Bool,
                    format!("struct {name} field {} is bool; use uint", f.name),
                );
            }
        }
    }
    out
}

/// The lints on what only a module's generated code says.
pub(super) fn emitted_lints(module: &str, emitted: &Emitted) -> Vec<LintError> {
    let mut out = Vec::new();
    let mut push = |lint, message: String| {
        out.push(LintError {
            lint,
            module: module.to_owned(),
            message,
        });
    };
    if emitted.negative_steps > 0 {
        push(
            Lint::PointerStep,
            format!(
                "{} pointers stepped back by a constant; fold the constants first, as in `p + (N - 1)`",
                emitted.negative_steps
            ),
        );
    }
    if emitted.split_halves > 0 {
        push(
            Lint::SplitHalves,
            format!(
                "the two halves of {} words are converted one by one; use unpackHalf2x16ToFloat",
                emitted.split_halves
            ),
        );
    }
    if !emitted.undefined.is_empty() {
        let lines: Vec<&str> = emitted.undefined.iter().map(String::as_str).collect();
        push(
            Lint::Undefined,
            format!(
                "a value that nothing has set is read, such as a variable declared without one, a \
                 member left out or a switch without a default: {}",
                lines.join(", ")
            ),
        );
    }
    for op in &emitted.bad_atomics {
        push(
            Lint::Atomic64,
            format!(
                "64-bit atomic (opcode {op}) is not a max with its result unused; use orr_shaders.atomic"
            ),
        );
    }
    out
}

fn has_bool(ty: &Ty) -> bool {
    match ty {
        Ty::Scalar(Scalar::Bool) | Ty::Vector(Scalar::Bool, _) => true,
        Ty::Array { element, .. } => has_bool(element),
        _ => false,
    }
}

/// The native alignment of an allowed root member.
fn root_member_alignment(ty: &Ty) -> Option<u32> {
    match ty {
        Ty::Scalar(s) if matches!(s.size(), 4 | 8) && *s != Scalar::Bool => Some(s.size()),
        Ty::Vector(s, 4) if matches!(s.size(), 4 | 8) && *s != Scalar::Bool => Some(4 * s.size()),
        Ty::Matrix {
            scalar, cols: 4, ..
        } if scalar.size() == 4 => Some(16),
        Ty::Handle(h) => Some(h.scalar().size()),
        Ty::Pointer(_) => Some(8),
        // Elements of 16 bytes lie as close in a uniform buffer as they do in Rust.
        Ty::Array { element, .. } if root_member_alignment(element) == Some(16) => Some(16),
        _ => None,
    }
}

fn describe(ty: &Ty) -> String {
    match ty {
        Ty::Scalar(s) => format!("{s:?}"),
        Ty::Vector(s, n) => format!("{s:?}x{n} vector"),
        Ty::Matrix { rows, cols, .. } => format!("a {rows}x{cols} matrix"),
        Ty::Array { len, .. } => format!("an array of {len}"),
        Ty::Struct(s) => format!("struct {s}"),
        Ty::Pointer(_) => "a pointer".into(),
        Ty::Handle(h) => format!("{h:?}"),
    }
}

/// Top-level import names (files and directories holding Slang) of each root.
pub(super) fn duplicate_imports(roots: &[Root]) -> Vec<LintError> {
    let mut seen: BTreeMap<String, &Path> = BTreeMap::new();
    let mut out = Vec::new();
    for Root { prefix, dir: root } in roots {
        let mut names: Vec<String> = match prefix {
            Some(prefix) => vec![prefix.clone()],
            None => std::fs::read_dir(root)
                .into_iter()
                .flatten()
                .filter_map(Result::ok)
                .filter_map(|e| {
                    let path = e.path();
                    if path.is_dir() {
                        holds_slang(&path).then(|| e.file_name().to_string_lossy().into_owned())
                    } else if is_slang(&path) {
                        path.file_stem().map(|s| s.to_string_lossy().into_owned())
                    } else {
                        None
                    }
                })
                .collect(),
        };
        names.sort();
        names.dedup();
        for name in names {
            if let Some(other) = seen.get(&name) {
                out.push(LintError {
                    lint: Lint::DuplicateImport,
                    module: root.display().to_string(),
                    message: format!(
                        "top-level import name `{name}` is also defined under {}",
                        other.display()
                    ),
                });
            } else {
                seen.insert(name, root);
            }
        }
    }
    out
}

fn is_slang(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()),
        Some("slang" | "slangh" | "h")
    )
}

fn holds_slang(dir: &Path) -> bool {
    std::fs::read_dir(dir).is_ok_and(|entries| {
        entries.filter_map(Result::ok).any(|e| {
            let p = e.path();
            if p.is_dir() {
                holds_slang(&p)
            } else {
                is_slang(&p)
            }
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_skip_comments_and_strings() {
        let src = "// RayQuery\n/* HitObject\n */ x \"RayQuery\" RaytracingAccelerationStructure (a)\nRayQuery<0> q;";
        let t = tokens(src);
        let names: Vec<_> = t.iter().map(|(n, ..)| *n).collect();
        assert_eq!(
            names,
            ["x", "RaytracingAccelerationStructure", "a", "RayQuery", "q"]
        );
        assert_eq!(t[1], ("RaytracingAccelerationStructure", 3, true));
        assert_eq!(t[3].1, 4);
    }
}
