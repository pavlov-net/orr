//! The MSL emission check: a module's compute and mesh-pipeline entries compiled for Metal,
//! their root and pointee layouts compared with the SPIR-V, and the MSL searched for
//! constructs Metal rejects. For Apple targets the MSL is also compiled into Metal libraries
//! ([`compile_library`]), which the modules' code holds.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::process::Command;

use super::model::{Model, Ty, text};
use super::sys;

/// Options of the Metal session; include roots follow.
pub(super) const OPTIONS: &[&str] = &[
    "-std",
    "2026",
    "-validate-uniformity",
    "-restrictive-capability-check",
    "-warnings-as-errors",
    "all",
    // Slang drops `precise` from MSL and warns; [`precise_scopes`] gives back what it asks for.
    "-warnings-disable",
    "56005",
    "-target",
    "metal",
    "-matrix-layout-row-major",
];

/// Every difference between the Metal layout of the root and its pointees and the SPIR-V
/// layout in `model`. `layout` must be the live Metal program layout.
pub(super) fn layout_issues(
    api: &sys::SlangLib,
    layout: *mut sys::SlangReflection,
    model: &Model,
) -> Vec<String> {
    let Some(root) = &model.root else {
        return Vec::new();
    };
    let mut walk = Walk {
        api,
        model,
        seen: HashSet::new(),
        issues: Vec::new(),
    };
    // SAFETY: `layout` is a live program layout.
    match unsafe { global_element(api, layout, "root") } {
        Some(Some(element)) => {
            // SAFETY: `element` comes from the live layout.
            unsafe { walk.structure(root, element) }
        }
        Some(None) => walk
            .issues
            .push("Metal reflection has no layout for the root".to_owned()),
        None => {}
    }
    walk.issues
}

/// Asserts that `abi::METAL_TRACE`'s `orr_launch` and `ORR_LAUNCH_BYTES` have the Metal layout of
/// the program's launch block, `metal_launch`, field by field; nothing for a program without one.
/// `layout` must be the live Metal program layout.
pub(super) fn launch_asserts(
    api: &sys::SlangLib,
    layout: *mut sys::SlangReflection,
) -> Result<String, String> {
    // SAFETY: `layout` is a live program layout; every pointer below comes from it.
    unsafe {
        let tl = match global_element(api, layout, "metal_launch") {
            None => return Ok(String::new()),
            Some(None) => return Err("Metal reflection has no layout for the launch block".into()),
            Some(Some(tl)) => tl,
        };
        let size = api.spReflectionTypeLayout_GetSize(tl, UNIFORM);
        let reflected: Vec<_> = fields(api, tl).map(|(n, o, _)| (n, o)).collect();
        let listed = crate::abi::METAL_LAUNCH_FIELDS.map(|(n, o)| (n.to_owned(), o as usize));
        if size != crate::abi::METAL_LAUNCH_BYTES as usize || reflected != listed {
            return Err(format!(
                "PipelineLaunch has {size} bytes and the fields {reflected:?} on Metal, not \
                 abi::METAL_LAUNCH_BYTES and abi::METAL_LAUNCH_FIELDS"
            ));
        }
        let mut out = format!(
            "static_assert(sizeof(orr_launch) == {size} && ORR_LAUNCH_BYTES == {size}, \
             \"orr_launch is PipelineLaunch\");\n"
        );
        for (name, offset) in reflected {
            out += &format!(
                "static_assert(__builtin_offsetof(orr_launch, {name}) == {offset}, \
                 \"orr_launch.{name} is PipelineLaunch.{name}\");\n"
            );
        }
        Ok(out)
    }
}

/// The element layout of the global buffer parameter `name`: `None` without one, `Some(None)`
/// where reflection gives it no element layout.
///
/// # Safety
///
/// `layout` must be a live program layout.
unsafe fn global_element(
    api: &sys::SlangLib,
    layout: *mut sys::SlangReflection,
    name: &str,
) -> Option<Option<*mut sys::SlangReflectionTypeLayout>> {
    // SAFETY: the caller's; every pointer below comes from `layout`.
    unsafe {
        (0..api.spReflection_GetParameterCount(layout)).find_map(|i| {
            let vl = api.spReflection_GetParameterByIndex(layout, i);
            let var = api.spReflectionVariableLayout_GetVariable(vl);
            (text(api.spReflectionVariable_GetName(var)) == name).then(|| {
                let buffer = api.spReflectionVariableLayout_GetTypeLayout(vl);
                let element = api.spReflectionTypeLayout_GetElementTypeLayout(buffer);
                (!element.is_null()).then_some(element)
            })
        })
    }
}

/// The name, Metal offset and type layout of each field of the struct layout `tl`.
///
/// # Safety
///
/// `tl` must come from a live program layout.
unsafe fn fields(
    api: &sys::SlangLib,
    tl: *mut sys::SlangReflectionTypeLayout,
) -> impl Iterator<Item = (String, usize, *mut sys::SlangReflectionTypeLayout)> {
    // SAFETY: the caller's.
    (0..unsafe { api.spReflectionTypeLayout_GetFieldCount(tl) }).map(move |i| unsafe {
        let fvl = api.spReflectionTypeLayout_GetFieldByIndex(tl, i);
        let var = api.spReflectionVariableLayout_GetVariable(fvl);
        (
            text(api.spReflectionVariable_GetName(var)),
            api.spReflectionVariableLayout_GetOffset(fvl, UNIFORM),
            api.spReflectionVariableLayout_GetTypeLayout(fvl),
        )
    })
}

struct Walk<'a> {
    api: &'a sys::SlangLib,
    model: &'a Model,
    seen: HashSet<String>,
    issues: Vec<String>,
}

const UNIFORM: sys::SlangParameterCategory =
    sys::SlangParameterCategory::SLANG_PARAMETER_CATEGORY_UNIFORM;

impl Walk<'_> {
    unsafe fn structure(&mut self, name: &str, tl: *mut sys::SlangReflectionTypeLayout) {
        if !self.seen.insert(name.to_owned()) {
            return;
        }
        let def = &self.model.structs[name];
        // SAFETY: `tl` comes from the live Metal layout.
        unsafe {
            for (field_name, metal, ftl) in fields(self.api, tl) {
                let Some(field) = def.fields.iter().find(|f| f.name == field_name) else {
                    self.issues.push(format!(
                        "struct {name} field {field_name} is in the Metal layout only"
                    ));
                    continue;
                };
                if metal != field.offset as usize {
                    self.issues.push(format!(
                        "struct {name} field {field_name} is at offset {metal} on Metal, {} in SPIR-V",
                        field.offset
                    ));
                }
                self.ty(&field.ty, ftl, name, &field_name);
            }
        }
    }

    unsafe fn ty(
        &mut self,
        ty: &Ty,
        tl: *mut sys::SlangReflectionTypeLayout,
        owner: &str,
        field: &str,
    ) {
        // SAFETY: `tl` comes from the live Metal layout.
        unsafe {
            let api = self.api;
            match ty {
                Ty::Struct(name) => self.structure(name, tl),
                Ty::Pointer(pointee) => {
                    let element = api.spReflectionTypeLayout_GetElementTypeLayout(tl);
                    if !element.is_null() {
                        self.ty(pointee, element, owner, field);
                    }
                }
                Ty::Array {
                    element, stride, ..
                } => {
                    let metal = api.spReflectionTypeLayout_GetElementStride(tl, UNIFORM);
                    if metal != *stride as usize {
                        self.issues.push(format!(
                            "struct {owner} field {field} has array stride {metal} on Metal, {stride} in SPIR-V"
                        ));
                    }
                    let inner = api.spReflectionTypeLayout_GetElementTypeLayout(tl);
                    if !inner.is_null() {
                        self.ty(element, inner, owner, field);
                    }
                }
                Ty::Matrix { .. } => {
                    let mode = api.spReflectionTypeLayout_GetMatrixLayoutMode(tl);
                    if mode != sys::SlangMatrixLayoutMode::SLANG_MATRIX_LAYOUT_ROW_MAJOR {
                        self.issues.push(format!(
                            "struct {owner} field {field} is not a row-major matrix on Metal"
                        ));
                    }
                }
                Ty::Scalar(_) | Ty::Vector(..) | Ty::Handle(_) => {}
            }
        }
    }
}

/// The includes and `using` lines `msl` starts with. What follows them leaves the standard headers'
/// inline code its own settings.
fn headers(msl: &str) -> &str {
    let len = msl
        .split_inclusive('\n')
        .take_while(|l| {
            let t = l.trim();
            t.is_empty() || t.starts_with("#include") || t.starts_with("using namespace")
        })
        .map(str::len)
        .sum();
    &msl[..len]
}

/// `msl` with each function inlined into its callers. Slang passes structs between its MSL
/// functions by address, and Metal keeps functions apart in the code a ray tracing pipeline links,
/// where a struct whose address reaches such a function takes stack in every thread that enters
/// its caller. `internal` drops each function once its callers have it, so the compiler optimizes
/// no copy that nothing calls; it takes MSL without entry functions, which nothing in it calls.
pub(super) fn inlined(msl: &str, internal: bool) -> String {
    let headers = headers(msl);
    let attributes = if internal {
        "always_inline, internal_linkage"
    } else {
        "always_inline"
    };
    format!(
        "{headers}#pragma clang attribute push(__attribute__(({attributes})), apply_to = function)\n\
         {}\n#pragma clang attribute pop\n",
        &msl[headers.len()..]
    )
}

/// What `precise` asks of the arithmetic in a scope, in MSL: no fast math, no division through
/// reciprocals and no contractions.
const PRECISE_PRAGMAS: &str = "#pragma METAL fp math_mode(safe)\n#pragma METAL fp contract(off)\n";

/// The `precise` blocks of each source file a program's `#line` directives name, which
/// [`precise_scopes`] reads once per module.
pub(super) type PreciseBlocks = HashMap<String, Vec<(u32, u32)>>;

/// `msl` with contractions across statements, as Vulkan drivers make them, but for each function
/// that holds code of a Slang function with a `precise` value: [`PRECISE_PRAGMAS`] open those, as
/// Slang drops `precise` from MSL. With `precise`, as for `-fp-mode precise`, they open the whole
/// file. Slang's `#line` directives say which source line each MSL line comes from, so code of
/// such a function is found where Slang inlined it too; the whole MSL function then keeps its
/// arithmetic as written. `source` gives the text of a file a directive names; it may lack one
/// whose name has no directory (Slang's own modules, such as `core.meta.slang`). A `#line` after
/// the pragmas keeps the lines that follow mapped.
///
/// Contraction is a file-scope pragma, not `-ffp-contract=fast`: Clang's `fast` ignores pragmas.
pub(super) fn precise_scopes(
    msl: &str,
    precise: bool,
    blocks: &mut PreciseBlocks,
    mut source: impl FnMut(&str) -> Option<String>,
) -> Result<String, String> {
    struct Block {
        open: usize,
        function: bool,
        file: Option<(String, String)>,
        resume: u32,
        precise: bool,
    }
    let prefix = headers(msl);
    if precise {
        return Ok(format!("{prefix}{PRECISE_PRAGMAS}{}", &msl[prefix.len()..]));
    }
    let lines: Vec<&str> = msl.split_inclusive('\n').collect();
    // The file of the current line, as its directive quotes it and unescaped.
    let mut file: Option<(String, String)> = None;
    let mut next = 1u32;
    let mut depth = 0i32;
    let mut block: Option<Block> = None;
    let mut scopes = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix("#line ") {
            let (n, quoted) = rest.split_once(' ').unwrap_or((rest, ""));
            next = n
                .parse()
                .map_err(|_| format!("MSL line {}: a `#line` without a number", i + 1))?;
            let quoted = quoted.trim();
            if let Some(inner) = quoted.strip_prefix('"').and_then(|q| q.strip_suffix('"')) {
                let path = inner.replace("\\\\", "\\").replace("\\\"", "\"");
                file = Some((quoted.to_owned(), path));
            }
            continue;
        }
        let here = next;
        next += 1;
        let code = t.split("//").next().unwrap_or("").trim();
        // Lines past a function's last directive count on from it, so its closing lines may
        // seem to come from the next function in the source.
        let statement = !matches!(code, "" | "{" | "}" | "return;");
        if depth > 0
            && statement
            && let Some(b) = block.as_mut().filter(|b| b.function)
            && let Some((_, path)) = &file
        {
            if !blocks.contains_key(path) {
                let text = source(path);
                if text.is_none() && path.contains(['/', '\\']) {
                    return Err(format!(
                        "MSL line {}: cannot read {path}, which may hold `precise` code",
                        i + 1
                    ));
                }
                blocks.insert(
                    path.clone(),
                    text.map_or_else(Vec::new, |s| precise_blocks(&s)),
                );
            }
            b.precise |= blocks[path]
                .iter()
                .any(|&(from, to)| (from..=to).contains(&here));
        }
        let before = depth;
        depth += brace_delta(code);
        if before == 0 && depth > 0 {
            // Structs hold no arithmetic: Slang makes methods free functions.
            let header = if code == "{" {
                lines[..i]
                    .iter()
                    .rev()
                    .map(|l| l.trim())
                    .find(|l| !l.is_empty() && !l.starts_with('#'))
                    .unwrap_or("")
            } else {
                code
            };
            block = Some(Block {
                open: i,
                function: !header.starts_with("struct "),
                file: file.clone(),
                resume: next,
                precise: false,
            });
        }
        if before > 0 && depth <= 0 {
            depth = 0;
            if let Some(b) = block.take().filter(|b| b.precise) {
                scopes.push(b);
            }
        }
    }
    if !msl.trim().is_empty()
        && !lines
            .iter()
            .any(|l| l.starts_with("#line ") && l.contains('"'))
    {
        return Err(
            "the MSL has no `#line` directives naming files, which find its `precise` code"
                .to_owned(),
        );
    }
    let mut out = String::with_capacity(msl.len() + 64 + scopes.len() * 128);
    let headers = prefix.lines().count();
    let mut scopes = scopes.into_iter().peekable();
    for (i, line) in lines.iter().enumerate() {
        if i == headers {
            out.push_str("#pragma METAL fp contract(fast)\n");
        }
        out.push_str(line);
        let Some(b) = scopes.next_if(|b| b.open == i) else {
            continue;
        };
        if line.trim() != "{" {
            return Err(format!(
                "MSL line {}: opens a function that holds `precise` code, but not with a `{{` on \
                 a line of its own, where the precise pragmas go: {}",
                i + 1,
                line.trim()
            ));
        }
        out.push_str(PRECISE_PRAGMAS);
        match &b.file {
            Some((quoted, _)) => out.push_str(&format!("#line {} {quoted}\n", b.resume)),
            None => out.push_str(&format!("#line {}\n", b.resume)),
        }
    }
    Ok(out)
}

/// The 1-based line ranges of the top-level blocks of Slang `source` that declare a `precise`
/// value, each from its first line of code after the block before it, so that its signature
/// counts. Braces that don't balance, as `#if` branches could leave, make the whole file one.
fn precise_blocks(source: &str) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut from = None;
    let mut precise = false;
    for (i, line) in source.lines().enumerate() {
        let n = i as u32 + 1;
        let code = line.split("//").next().unwrap_or("");
        if code.trim().is_empty() {
            continue;
        }
        let start = *from.get_or_insert(n);
        precise |= code
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .any(|w| w == "precise");
        let before = depth;
        depth += brace_delta(code);
        if depth < 0 {
            return vec![(1, u32::MAX)];
        }
        if before > 0 && depth == 0 || before == 0 && depth == 0 && code.contains('}') {
            if precise {
                out.push((start, n));
            }
            precise = false;
            from = None;
        }
    }
    if depth != 0 {
        return vec![(1, u32::MAX)];
    }
    out
}

const ADDRESS_SPACES: [&str; 4] = ["device", "constant", "threadgroup", "thread"];

/// Constructs in emitted MSL that Metal rejects.
pub(super) fn msl_issues(msl: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut in_struct: Option<&str> = None;
    let mut depth = 0i32;
    for (i, line) in msl.lines().enumerate() {
        let line_no = i + 1;
        let t = line.trim();
        if let Some(name) = in_struct {
            if t.contains("intersection_query") {
                out.push(format!(
                    "MSL line {line_no}: a ray query is a member of struct {name}"
                ));
            }
            depth += brace_delta(t);
            if depth <= 0 {
                in_struct = None;
            }
        } else if let Some(rest) = t.strip_prefix("struct ")
            && !t.ends_with(';')
        {
            in_struct = Some(rest.split_whitespace().next().unwrap_or(rest));
            depth = brace_delta(t);
            if t.contains('{') && depth <= 0 {
                in_struct = None;
            }
        }
        if let [space, _, pointer, ..] = t.split_whitespace().collect::<Vec<_>>()[..]
            && ADDRESS_SPACES.contains(&space)
            && pointer
                .strip_suffix('*')
                .is_some_and(|s| ADDRESS_SPACES.contains(&s))
        {
            out.push(format!(
                "MSL line {line_no}: a pointer variable with two address spaces, which Metal \
                 rejects; Slang writes them for a local pointer whose address is taken, as by \
                 an `out` parameter (return the pointer instead)"
            ));
        }
        if t.contains("atomic_fetch_")
            && ["atomic_ulong", "atomic_long", "vec<ulong", "vec<long"]
                .iter()
                .any(|w| t.contains(w))
        {
            out.push(format!(
                "MSL line {line_no}: a 64-bit fetch atomic, which Metal lacks (use orr_shaders.atomic)"
            ));
        }
    }
    for (line_no, signature) in entry_signatures(msl) {
        for p in entry_parameters(&signature).unwrap_or_default() {
            let builtin = ["mesh_grid_properties", "metal::mesh<"]
                .iter()
                .any(|b| p.trim_start().starts_with(b));
            if !p.contains("[[") && !builtin {
                out.push(format!(
                    "MSL line {line_no}: entry parameter `{}` has no binding",
                    p.trim()
                ));
            }
        }
    }
    out
}

/// The `[shader(...)]` stage names of ray tracing entries.
const RAY_TRACING_STAGES: [&str; 6] = [
    "\"raygeneration\"",
    "\"closesthit\"",
    "\"anyhit\"",
    "\"intersection\"",
    "\"miss\"",
    "\"callable\"",
];

/// `source` with the `[shader(...)]` attributes of its ray tracing entries blanked out, so a
/// Metal session, which rejects those entries when it loads a module, sees them as plain
/// functions. Line and column numbers stay the same.
pub(super) fn without_ray_tracing(source: &str) -> String {
    let mut out = source.to_owned();
    let mut from = 0;
    while let Some(i) = out[from..].find("[shader(").map(|i| i + from) {
        let rest = &out[i + "[shader(".len()..];
        let trimmed = rest.trim_start();
        let after_stage = RAY_TRACING_STAGES
            .iter()
            .find_map(|stage| trimmed.strip_prefix(stage))
            .map(str::trim_start)
            .and_then(|r| r.strip_prefix(")]"));
        match after_stage {
            Some(after) => {
                let end = out.len() - after.len();
                out.replace_range(i..end, &" ".repeat(end - i));
                from = end;
            }
            None => from = i + 1,
        }
    }
    out
}

/// The names of the entry functions `msl` declares. Slang renames some (`main` becomes
/// `main_0`), so these are the names a Metal library knows them by.
pub(super) fn entry_names(msl: &str) -> Vec<String> {
    entry_signatures(msl)
        .into_iter()
        .filter_map(|(_, s)| Some(s[..s.find('(')?].split_whitespace().last()?.to_owned()))
        .collect()
}

/// The Metal form of an entry point's compiled name: an MSL function name, with `_` for `.`.
pub(super) fn symbol(spirv: &str) -> String {
    spirv.replace('.', "_")
}

/// The Metal function name of the entry `name` among `declared`.
pub(super) fn metal_name<'a>(name: &str, declared: &'a [String]) -> Option<&'a str> {
    let renamed = format!("{name}_0");
    declared
        .iter()
        .find(|d| **d == name)
        .or_else(|| declared.iter().find(|d| **d == renamed))
        .map(String::as_str)
}

/// Each entry function's signature, from its stage attribute on, with its 1-based line.
/// Attributes such as `[[early_fragment_tests]]` can put the stage on a line of its own,
/// before the signature.
fn entry_signatures(msl: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = msl.lines().collect();
    let mut out = Vec::new();
    for (i, line) in lines.iter().enumerate() {
        if !ENTRY_STAGES.iter().any(|s| line.starts_with(s)) {
            continue;
        }
        if line.contains('(') {
            out.push((i + 1, (*line).to_owned()));
        } else if let Some(next) = lines.get(i + 1) {
            out.push((i + 2, format!("{line} {next}")));
        }
    }
    out
}

/// `msl` with the cull flag of each mesh entry's primitives marked `[[primitive_culled]]`.
/// Slang drops `SV_CullPrimitive` in MSL, leaving a plain `bool` member that Metal takes as
/// per-primitive data, so no mesh shader culled a primitive. The `bool` member without an
/// attribute of a mesh entry's primitive struct is that flag: no other primitive output is a
/// `bool`.
pub(super) fn primitive_culled(msl: &str) -> String {
    let primitives: Vec<String> = entry_signatures(msl)
        .iter()
        .filter_map(|(_, s)| {
            let args = &s[s.find("metal::mesh<")? + "metal::mesh<".len()..];
            let p = args.split(',').nth(1)?.trim();
            (p != "void").then(|| p.to_owned())
        })
        .collect();
    let mut out = String::with_capacity(msl.len() + 64);
    let mut in_primitive = false;
    for line in msl.split_inclusive('\n') {
        let t = line.trim();
        if let Some(name) = t.strip_prefix("struct ") {
            in_primitive = primitives.iter().any(|p| p == name.trim());
        } else if in_primitive && t.starts_with('}') {
            in_primitive = false;
        } else if in_primitive
            && let Some(field) = t.strip_prefix("bool ").and_then(|f| f.strip_suffix(';'))
            && !field.contains("[[")
        {
            let indent = &line[..line.len() - line.trim_start().len()];
            out.push_str(&format!("{indent}bool {field} [[primitive_culled]];\n"));
            continue;
        }
        out.push_str(line);
    }
    out
}

/// `msl` with its ray queries traversing three instancing levels: the Metal backend stands
/// in for a cluster BLAS with an instance structure over one BLAS per cluster, under the
/// TLAS. Slang has no way to ask for it. Instance IDs then take a depth: 0, the TLAS's.
/// Fails when a query or an instance ID read is left as Slang wrote it, which means Slang's
/// MSL changed shape and the rewrite needs updating.
pub(super) fn multi_level(msl: &str) -> Result<String, String> {
    let mut out = msl.replace(
        "raytracing::triangle_data, raytracing::instancing>",
        "raytracing::triangle_data, raytracing::instancing, raytracing::max_levels<3>>",
    );
    let mut reads = Vec::new();
    for access in ["candidate", "committed"] {
        for id in ["instance_id", "user_instance_id"] {
            let read = format!("get_{access}_{id}(");
            out = out.replace(&format!("{read})"), &format!("{read}0)"));
            reads.push(read);
        }
    }
    let queries = out.matches("intersection_query<").count();
    let rewritten = out.matches("raytracing::max_levels<3>>").count();
    if queries != rewritten {
        return Err(format!(
            "{} of {queries} intersection queries are not `intersection_query<raytracing::triangle_data, raytracing::instancing>`, which the multi-level rewrite expects",
            queries - rewritten.min(queries)
        ));
    }
    if let Some(read) = reads.iter().find(|r| {
        out.match_indices(r.as_str())
            .any(|(i, _)| !out[i + r.len()..].starts_with("0)"))
    }) {
        return Err(format!(
            "`{read}` takes arguments the multi-level rewrite does not expect"
        ));
    }
    Ok(out)
}

/// The SDK whose Metal compiler builds libraries for the target Cargo builds for: `None`
/// off Apple targets.
pub(super) fn target_sdk() -> Option<&'static str> {
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    if var("CARGO_CFG_TARGET_VENDOR") != "apple" {
        return None;
    }
    let sim = var("CARGO_CFG_TARGET_ABI") == "sim";
    Some(match var("CARGO_CFG_TARGET_OS").as_str() {
        "ios" if var("CARGO_CFG_TARGET_ABI") == "macabi" => "macosx",
        "ios" if sim => "iphonesimulator",
        "ios" => "iphoneos",
        "tvos" if sim => "appletvsimulator",
        "tvos" => "appletvos",
        "visionos" if sim => "xrsimulator",
        "visionos" => "xros",
        "watchos" if sim => "watchsimulator",
        "watchos" => "watchos",
        _ => "macosx",
    })
}

/// What `xcrun metal --version` reports for `sdk`, read once per process: Metal libraries
/// change with the compiler, and the store keys them by it.
pub(super) fn compiler_version(sdk: &str) -> Result<String, String> {
    static SEEN: std::sync::Mutex<Vec<(String, Result<String, String>)>> =
        std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().expect("versions");
    if let Some((_, v)) = seen.iter().find(|(s, _)| s == sdk) {
        return v.clone();
    }
    let version = Command::new("xcrun")
        .args(["-sdk", sdk, "metal", "--version"])
        .output()
        .map_err(|e| {
            format!(
                "cannot run `xcrun metal` ({e}): install Xcode 27 or later and its Metal toolchain"
            )
        })
        .and_then(|o| {
            if o.status.success() {
                Ok(String::from_utf8_lossy(&o.stdout).trim().to_owned())
            } else {
                Err(format!(
                    "`xcrun -sdk {sdk} metal --version` failed: {}",
                    String::from_utf8_lossy(&o.stderr).trim()
                ))
            }
        });
    seen.push((sdk.to_owned(), version.clone()));
    version
}

/// Compiles the MSL at `metal` into the library `out` with the Metal compiler of Xcode's
/// `sdk` ([`target_sdk`]). The error holds the compiler's error lines. Math is `safe`, as
/// SPIR-V's: Metal's default `fast` assumes no NaNs or infinities and reassociates. A quotient
/// may go through the divisor's reciprocal, which Vulkan's division precision allows too: `safe`
/// alone rounds it correctly, in many more instructions. Contractions follow the pragmas
/// [`precise_scopes`] writes: kernels rely on `precise` code evaluating one expression to the
/// same bits everywhere (tessellated edges two patches share), and those pragmas round its
/// quotients correctly. With `lines` the library carries line tables and the MSL, which a
/// capture's shader profile maps its samples to source lines with.
pub(super) fn compile_library(
    metal: &Path,
    out: &Path,
    sdk: &str,
    lines: bool,
) -> Result<(), String> {
    let output = Command::new("xcrun")
        .args([
            "-sdk",
            sdk,
            "metal",
            "-std=metal4.1",
            "-fmetal-math-mode=safe",
            // Contract as pragmas say; `fast` would ignore them.
            "-ffp-contract=on",
            "-freciprocal-math",
        ])
        .args(if lines {
            &["-gline-tables-only", "-frecord-sources"][..]
        } else {
            &[]
        })
        .arg("-o")
        .arg(out)
        .arg(metal)
        .output()
        .map_err(|e| {
            format!(
                "cannot run `xcrun metal` ({e}): install Xcode 27 or later and its Metal toolchain"
            )
        })?;
    if output.status.success() {
        return Ok(());
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    let errors: Vec<&str> = stderr.lines().filter(|l| l.contains("error:")).collect();
    let errors = if errors.is_empty() {
        stderr.trim().to_owned()
    } else {
        errors.join("\n")
    };
    Err(format!(
        "Apple's Metal compiler rejected {}:\n{errors}",
        metal.display()
    ))
}

const ENTRY_STAGES: &[&str] = &[
    "[[kernel]]",
    "[[mesh]]",
    "[[object]]",
    "[[vertex]]",
    "[[fragment]]",
];

pub(super) fn brace_delta(line: &str) -> i32 {
    line.chars()
        .map(|c| match c {
            '{' => 1,
            '}' => -1,
            _ => 0,
        })
        .sum()
}

/// The parameters of an entry function's signature line.
fn entry_parameters(line: &str) -> Option<Vec<&str>> {
    if !ENTRY_STAGES.iter().any(|s| line.starts_with(s)) {
        return None;
    }
    let open = line.find('(')?;
    let mut depth = 0;
    let mut start = open + 1;
    let mut params = Vec::new();
    for (i, c) in line[open..].char_indices().map(|(i, c)| (i + open, c)) {
        match c {
            '(' | '<' | '[' => depth += 1,
            ')' | '>' | ']' => {
                depth -= 1;
                if depth == 0 {
                    let p = &line[start..i];
                    if !p.trim().is_empty() {
                        params.push(p);
                    }
                    return Some(params);
                }
            }
            ',' if depth == 1 => {
                params.push(&line[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    Some(params)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_what_metal_rejects() {
        let msl = "\
struct KernelContext_0
{
    metal::raytracing::acceleration_structure<metal::raytracing::instancing> tlas_0;
};
struct Tracer_0
{
    raytracing::intersection_query<raytracing::triangle_data, raytracing::instancing> q_0;
    float t_0;
};
struct Fwd_0;
    ulong _S6 = atomic_fetch_max_explicit(((atomic_ulong device*)(p)), v_0, memory_order_relaxed);
    uint _S10 = atomic_fetch_add_explicit(((atomic_uint device*)(c + ulong(i))), s_0, memory_order_relaxed);
    atomic_max_explicit((device atomic_ulong*)(p), v, memory_order_relaxed);
    thread Node_natural_0 device* at_4;
    Node_natural_0 device* children_0 = nullptr;
[[kernel]] void main_0(uint3 tid_0 [[thread_position_in_grid]], Root_0 constant* root_1 [[buffer(0)]], metal::raytracing::acceleration_structure<metal::raytracing::instancing> device* root_scene_tlas_1)
[[kernel]] void ok_0(uint3 tid_0 [[thread_position_in_grid]], Root_0 constant* root_1 [[buffer(0)]])
[[mesh]] void mesh_0(metal::mesh<Vertex_0, void, int(96), int(32), metal::topology::triangle> _slang_mesh, uint t_0 [[thread_index_in_threadgroup]])
";
        let issues = msl_issues(msl);
        assert_eq!(issues.len(), 4, "{issues:#?}");
        assert!(issues[0].contains("line 7") && issues[0].contains("Tracer_0"));
        assert!(issues[1].contains("line 11") && issues[1].contains("64-bit"));
        assert!(issues[2].contains("line 14") && issues[2].contains("two address spaces"));
        assert!(issues[3].contains("line 16") && issues[3].contains("root_scene_tlas_1"));
    }

    #[test]
    fn precise_code_keeps_its_arithmetic() {
        let source = "\
// `precise` in a comment holds nothing.
float plain(float a, float b)
{
    return a * b + 1.0;
}

// Exactly.
float exact(float a, float b)
{
    precise float p = a * b + 1.0;
    return p;
}
";
        let msl = "\
#include <metal_stdlib>
#line 2 \"/src/k.slang\"
float plain_0(float a_0, float b_0)
{
    return a_0 * b_0 + 1.0f;
}

#line 8
float exact_0(float a_1, float b_1)
{
    float p_0 = a_1 * b_1 + 1.0f;
    return p_0;
}

#line 9
struct Out_0
{
    float o_0;
};

#line 1 \"/src/main.slang\"
[[kernel]] void main_0(uint3 tid_0 [[thread_position_in_grid]])
{
#line 10 \"/src/k.slang\"
    float _S1 = a * b + 1.0f;
#line 3 \"/src/main.slang\"
    return;
}
";
        let read = |path: &str| (path == "/src/k.slang").then(|| source.to_owned());
        let out = precise_scopes(msl, false, &mut PreciseBlocks::new(), read).unwrap();
        assert!(
            out.starts_with("#include <metal_stdlib>\n#pragma METAL fp contract(fast)\n#line 2"),
            "{out}"
        );
        let missing = precise_scopes(msl, false, &mut PreciseBlocks::new(), |_| None);
        assert!(missing.is_err_and(|e| e.contains("cannot read /src/k.slang")));
        let resumed = format!("{{\n{PRECISE_PRAGMAS}#line 10 \"/src/k.slang\"\n    float p_0");
        assert!(out.contains(&resumed), "{out}");
        let inlined = format!("{{\n{PRECISE_PRAGMAS}#line 3 \"/src/main.slang\"\n#line 10");
        assert!(out.contains(&inlined), "{out}");
        assert_eq!(out.matches(PRECISE_PRAGMAS).count(), 2, "{out}");
        let precise = precise_scopes(msl, true, &mut PreciseBlocks::new(), read).unwrap();
        let opened = format!("#include <metal_stdlib>\n{PRECISE_PRAGMAS}#line 2");
        assert!(precise.starts_with(&opened), "{precise}");
        assert_eq!(precise_blocks(source), vec![(8, 12)]);
        assert_eq!(precise_blocks("void f()\n{\n"), vec![(1, u32::MAX)]);
        let bare = precise_scopes(
            "float f_0()\n{\n}\n",
            false,
            &mut PreciseBlocks::new(),
            |_| None,
        );
        assert!(bare.is_err());
    }

    #[test]
    fn mesh_primitives_cull_by_their_flag() {
        let msl = "\
struct Primitive_0
{
    uint triangle_2 [[primitive_id]];
    bool cull_0;
};
struct Other_0
{
    bool kept_0;
};
[[mesh]] void cluster_mesh(uint3 g [[threadgroup_position_in_grid]], metal::mesh<Vertex_0, Primitive_0, int(256), int(128), metal::topology::triangle> _slang_mesh)
";
        let out = primitive_culled(msl);
        assert!(
            out.contains("    bool cull_0 [[primitive_culled]];\n"),
            "{out}"
        );
        assert!(out.contains("    bool kept_0;\n"), "{out}");
        assert!(out.contains("uint triangle_2 [[primitive_id]];"));
    }

    #[test]
    fn ray_tracing_attributes_blank_out_in_place() {
        let src = "[shader(\"compute\")]
void a() {}
[shader( \"raygeneration\" )]
void b() {}
[shader(\"closesthit\")]
void c() {}
";
        let out = without_ray_tracing(src);
        assert_eq!(out.len(), src.len());
        assert!(out.contains("[shader(\"compute\")]") && !out.contains("raygeneration"));
        assert!(!out.contains("closesthit"));
        assert_eq!(out.lines().nth(3), Some("void b() {}"));
    }
}
