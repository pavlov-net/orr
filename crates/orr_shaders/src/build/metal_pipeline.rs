//! The Metal form of a module's ray tracing entries, after `orr_shaders.pipeline`'s compute form.
//!
//! [`generate`] writes Slang appended to the module in the Metal session: a launch kernel per
//! raygen, and per other stage a body that calls the entry with what it takes, with a kernel that
//! calls every body so Slang emits them. Slang cannot emit the rest, so [`wrap`] appends it to the
//! stage program's MSL: per closest-hit, miss and callable a `[[visible]]` function, per any-hit a
//! triangle intersection function and a `[[visible]]` function the triangle dispatcher
//! (`abi::METAL_TRIANGLE_DISPATCHER`) calls, the dispatcher itself where the module has an
//! any-hit, and per intersection, alone and with each procedural any-hit of the module, a
//! bounding-box intersection function. Each builds the context Slang's functions take
//! (`KernelContext`) and calls its body. [`wrap`] fails when Slang's MSL is not of the shape the
//! wrappers expect.
//!
//! Metal's function buffer index is a hit table record's index past the table's prefix
//! (`abi::METAL_HIT_PREFIX`), or a prefix record for a hit through an instance structure, whose
//! instance and geometry offsets are 0; the dispatcher there finds the record itself.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt::Write as _;

use super::metal::brace_delta;
use super::model::{Entry, Model, ParamRole};
use crate::abi::{METAL_ANY_HIT_CALL, METAL_TRIANGLE_DISPATCHER};
use crate::{Stage, StageCalls};

/// The Slang name of a triangle hit's attributes in the module's SPIR-V; the compute form's
/// `TriangleAttributes` is the hit itself.
const TRIANGLE_ATTRIBUTES: &str = "BuiltInTriangleIntersectionAttributes";

/// The Slang kernel that has Slang emit the stage bodies, which [`wrap`] drops.
pub(super) const KEEP_KERNEL: &str = "orr_keep_stages";

/// The launch kernel of raygen `entry`.
pub(super) fn launch_kernel(entry: &str) -> String {
    format!("orr_launch_{entry}")
}

fn body(entry: &str) -> String {
    format!("orr_body_{entry}")
}

/// What [`generate`] made of a module.
pub(super) struct Generated {
    /// Slang to append to the module.
    pub(super) slang: String,
    /// Whether it has stage bodies, which [`KEEP_KERNEL`] keeps.
    pub(super) stages: bool,
}

/// The arguments an entry is called with in its body, where the body's parameters are
/// `orr_stage_data`, `orr_stage_hit` and `orr_stage_record`.
fn arguments(e: &Entry) -> Result<String, String> {
    let mut args = Vec::new();
    for p in &e.params {
        args.push(match p.role {
            ParamRole::Data => "orr_stage_data".to_owned(),
            ParamRole::Attributes if p.ty == TRIANGLE_ATTRIBUTES => {
                "triangle_attributes(orr_stage_hit)".to_owned()
            }
            ParamRole::Attributes => format!("orr_stage_hit.attributes<{}>()", p.ty),
            ParamRole::Record(offset) => {
                format!(
                    "*({}*)(pipeline_record_data(orr_stage_record) + {offset})",
                    p.ty
                )
            }
        });
    }
    let data = e
        .params
        .iter()
        .filter(|p| p.role == ParamRole::Data)
        .count();
    let attributes = e
        .params
        .iter()
        .filter(|p| p.role == ParamRole::Attributes)
        .count();
    let want = match e.stage {
        Stage::RayGen | Stage::Intersection => (0, 0),
        Stage::ClosestHit | Stage::AnyHit => (1, 1),
        Stage::Miss | Stage::Callable => (1, 0),
        _ => unreachable!("not a ray tracing stage"),
    };
    // A hit shader may leave out its attributes.
    let ok = data == want.0 && (attributes == want.1 || want.1 == 1 && attributes == 0);
    if !ok {
        return Err(format!(
            "{:?} entry {} has {data} payload and {attributes} attribute parameters",
            e.stage, e.name
        ));
    }
    Ok(args.join(", "))
}

/// The payload or callable data type of a stage entry.
fn data_type(e: &Entry) -> Option<&str> {
    e.params
        .iter()
        .find(|p| p.role == ParamRole::Data)
        .map(|p| p.ty.as_str())
}

/// The parameters of a `[[visible]]` stage function past its data and its hit, as `orr_stage_fn` in
/// `orr_shaders.pipeline`'s Metal prelude declares them.
const VISIBLE_PARAMS: &str = "ulong record, uint3 index, constant void* root, constant ulong* pool, const device void* samplers, constant void* launch";

/// A triangle intersection function's attributes, which [`triangle_hit`] reads.
const TRIANGLE_PARAMS: &str = "float distance [[distance]], float2 bary [[barycentric_coord]], bool front [[front_facing]], array_ref<uint> instance [[instance_id]], array_ref<uint> user [[user_instance_id]], const device void* data [[primitive_data]], float3 origin [[world_space_origin]], float3 direction [[world_space_direction]], float t_min [[min_distance]]";

/// The statements of a triangle intersection function that make its hit `hit`, of type `traced`,
/// the record of index `index` traced through the TLAS `tlas`.
fn triangle_hit(traced: &str, index: &str, tlas: &str) -> String {
    format!(
        "    ulong at = reinterpret_cast<ulong>(data);\n    {traced} hit = {{uint4({index}, as_type<uint>(distance), instance[0], (user[0] & 0xffffffu) | ((front ? 0xfeu : 0xffu) << 24)), uint4(uint(at), uint(at >> 32), as_type<uint2>(bary)), uint4(as_type<uint3>(origin), as_type<uint>(direction.x)), uint4(as_type<uint2>(direction.yz), uint({tlas}), uint({tlas} >> 32))}};\n"
    )
}

/// The statements of a triangle intersection function that return what the ray makes of a candidate
/// it needs no any-hit for (`abi::METAL_TRACE`).
const TRIANGLE_OPACITY: &str = "    uint opacity = orr_ray_triangle_opacity(data, bary, user[0], ORR_RAY_FLAGS(rd.head));\n    if (opacity != ORR_RAY_ASKS)\n        return {opacity == ORR_RAY_COMMITS, true};\n";

/// The record address of a raygen's record data, which its launch kernel reads.
const RAYGEN_RECORD: &str = "pipeline_raygen_record()";

/// The Slang the Metal session appends to a module with ray tracing entries; `None` without any.
pub(super) fn generate(model: &Model) -> Result<Option<Generated>, String> {
    let rt: Vec<&Entry> = model
        .entries
        .iter()
        .filter(|e| e.stage.ray_tracing())
        .collect();
    if rt.is_empty() {
        return Ok(None);
    }
    let mut s = String::from("\n// Generated by orr_shaders::build for the Metal session.\n");
    let mut keep = String::new();
    for e in &rt {
        let args = arguments(e)?;
        match e.stage {
            Stage::RayGen => {
                let args = args.replace("orr_stage_record", RAYGEN_RECORD);
                writeln!(
                    s,
                    "[shader(\"compute\")]\n[numthreads(64, 1, 1)]\nvoid {}(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex)\n{{\n    pipeline_launch(id, lane);\n    {}({args});\n}}",
                    launch_kernel(&e.name),
                    e.name
                )
                .unwrap();
            }
            Stage::ClosestHit | Stage::Miss | Stage::Callable => {
                let data = data_type(e).expect("checked by arguments");
                writeln!(
                    s,
                    "void {}(inout {data} orr_stage_data, Traced orr_stage_hit, uint64_t orr_stage_record)\n{{\n    {}({args});\n}}",
                    body(&e.name),
                    e.name
                )
                .unwrap();
                writeln!(
                    keep,
                    "    {{\n        {data} d = *({data}*)at;\n        {}(d, h, at);\n        *({data}*)at = d;\n    }}",
                    body(&e.name)
                )
                .unwrap();
            }
            Stage::AnyHit => {
                let data = data_type(e).expect("checked by arguments");
                writeln!(
                    s,
                    "uint2 {}(inout {data} orr_stage_data, Traced orr_stage_hit, uint64_t orr_stage_record)\n{{\n    any_hit_begin();\n    {}({args});\n    return any_hit_result();\n}}",
                    body(&e.name),
                    e.name
                )
                .unwrap();
                writeln!(
                    keep,
                    "    {{\n        {data} d = *({data}*)at;\n        *(uint2*)at = {}(d, h, at);\n        *({data}*)at = d;\n    }}",
                    body(&e.name)
                )
                .unwrap();
            }
            Stage::Intersection => {
                writeln!(
                    s,
                    "uint4 {}(Traced orr_stage_hit, uint64_t orr_stage_record)\n{{\n    intersection_begin();\n    {}({args});\n    return intersection_report();\n}}",
                    body(&e.name),
                    e.name
                )
                .unwrap();
                writeln!(keep, "    *(uint4*)at = {}(h, at);", body(&e.name)).unwrap();
            }
            _ => unreachable!("a ray tracing stage"),
        }
    }
    let stages = !keep.is_empty();
    if stages {
        writeln!(
            s,
            "[shader(\"compute\")]\n[numthreads(1, 1, 1)]\nvoid {KEEP_KERNEL}(uint3 id : SV_DispatchThreadID)\n{{\n    pipeline_prelude();\n    Traced h = traced_nothing();\n    uint64_t at = pipeline_raygen_record();\n{keep}}}"
        )
        .unwrap();
    }
    Ok(Some(Generated { slang: s, stages }))
}

/// A function's MSL signature: name, return type and parameter types.
struct Signature {
    name: String,
    ret: String,
    params: Vec<String>,
}

/// The signature of the first function of `msl` named `name` or `name_N`.
fn find_function(msl: &str, name: &str) -> Option<Signature> {
    // Definitions start their line; comments and calls do not count.
    for line in msl
        .lines()
        .filter(|l| l.starts_with(|c: char| c.is_ascii_alphabetic()))
    {
        let Some(open) = line.find('(') else {
            continue;
        };
        let head = &line[..open];
        let mut words = head.rsplitn(2, ' ');
        let (Some(fname), Some(ret)) = (words.next(), words.next()) else {
            continue;
        };
        if (fname != name && base_name(fname) != name) || ret.starts_with(' ') || ret.contains('=')
        {
            continue;
        }
        let close = line.rfind(')')?;
        let params = split_params(&line[open + 1..close])
            .into_iter()
            .map(|p| {
                let p = p.trim();
                // Drop the parameter's name.
                p[..p.rfind(' ').unwrap_or(p.len())].trim().to_owned()
            })
            .filter(|p| !p.is_empty())
            .collect();
        return Some(Signature {
            name: fname.to_owned(),
            ret: ret.trim().to_owned(),
            params,
        });
    }
    None
}

fn split_params(list: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let (mut depth, mut start) = (0i32, 0);
    for (i, c) in list.char_indices() {
        match c {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth -= 1,
            ',' if depth == 0 => {
                out.push(&list[start..i]);
                start = i + 1;
            }
            _ => {}
        }
    }
    if !list[start..].trim().is_empty() {
        out.push(&list[start..]);
    }
    out
}

/// The fields of `struct KernelContext_0`: type and name.
fn kernel_context(msl: &str) -> Option<Vec<(String, String)>> {
    const HEAD: &str = "struct KernelContext_0\n{\n";
    let start = msl.find(HEAD)?;
    let body = &msl[start + HEAD.len()..];
    let end = body.find("\n};")?;
    Some(
        body[..end]
            .lines()
            .filter_map(|l| {
                let l = l.trim().strip_suffix(';')?;
                let at = l.rfind(' ')?;
                Some((l[..at].trim().to_owned(), l[at + 1..].to_owned()))
            })
            .collect(),
    )
}

/// `name` without Slang's `_N` suffix.
fn base_name(name: &str) -> &str {
    match name.rsplit_once('_') {
        Some((base, n)) if !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()) => base,
        _ => name,
    }
}

/// Where a wrapper finds what its context's fields take.
#[derive(Clone)]
struct Sources {
    root: String,
    pool: String,
    samplers: String,
    launch: String,
    index: String,
    hit: String,
    t_min: String,
}

impl Sources {
    /// An intersection function's, which finds them in the `orr_ray_head` `head` of its ray data.
    fn ray_data(head: &str) -> Self {
        Self {
            root: format!("{head}.root"),
            pool: format!("{head}.pool"),
            samplers: format!("{head}.samplers"),
            launch: format!("{head}.launch"),
            index: format!("uint3({head}.index_x, {head}.index_y, {head}.index_z)"),
            hit: "hit".into(),
            t_min: "t_min".into(),
        }
    }
}

/// The statements that build the context `ctx` from `sources`, or the field no wrapper can fill.
fn context(fields: &[(String, String)], sources: &Sources) -> Result<String, String> {
    let mut s = String::from("    thread KernelContext_0 ctx;\n");
    for (ty, name) in fields {
        let value = match base_name(name) {
            "root" | "metal_root" => format!("({ty})({})", sources.root),
            "metal_launch" => format!("({ty})({})", sources.launch),
            "metal_samplers" => format!("({ty})({})", sources.samplers),
            "metal_texture_pool" => sources.pool.clone(),
            "orr_index" => sources.index.clone(),
            "orr_hit" => sources.hit.clone(),
            "orr_t_min" => sources.t_min.clone(),
            "orr_decision" => "0".to_owned(),
            "orr_report" => "uint4(0)".to_owned(),
            other => {
                return Err(format!(
                    "the stage program's context has a field `{ty} {other}` that no wrapper fills: a stage reads a global or static the compute form does not hand it"
                ));
            }
        };
        writeln!(s, "    ctx.{name} = {value};").unwrap();
    }
    Ok(s)
}

/// A stage body as Slang emitted it.
struct Body {
    name: String,
    /// The MSL type of its payload or callable data; none for an intersection's.
    data: Option<String>,
    /// It takes the context.
    context: bool,
}

/// The body of `entry` in `msl`, checked against its stage's shape.
fn emitted_body(msl: &str, e: &Entry, traced: &str) -> Result<Body, String> {
    let name = body(&e.name);
    let sig =
        find_function(msl, &name).ok_or_else(|| format!("Slang's MSL has no function {name}"))?;
    let fname = sig.name.clone();
    let (ret, lead) = match e.stage {
        Stage::Intersection => ("uint4", 0),
        Stage::AnyHit => ("uint2", 1),
        _ => ("void", 1),
    };
    let hit = format!("const {traced} thread*");
    let p = &sig.params;
    let shape = sig.ret == ret
        && (p.len() == lead + 2 || p.len() == lead + 3 && p[lead + 2] == "KernelContext_0 thread*")
        && p[lead] == hit
        && p[lead + 1] == "ulong"
        && (lead == 0 || p[0].ends_with(" thread*"));
    if !shape {
        return Err(format!(
            "Slang's MSL declares {fname} as `{} ({})`, not the shape the wrappers call",
            sig.ret,
            p.join(", ")
        ));
    }
    Ok(Body {
        name: fname,
        data: (lead == 1).then(|| p[0].trim_end_matches(" thread*").to_owned()),
        context: p.len() == lead + 3,
    })
}

/// `msl`, the stage program of a module, with its wrappers in place of [`KEEP_KERNEL`], and each
/// stage entry's function name: `[[visible]]` closest-hit, miss and callable functions
/// `orr_stage_<symbol>`, any-hit triangle intersection functions `orr_anyhit_<symbol>`, each with a
/// `[[visible]]` function of it named with `abi::METAL_ANY_HIT_CALL` after, and intersection
/// bounding-box functions `orr_isect_<symbol>`, with a function `orr_isect_<symbol>__<any-hit>` for
/// each any-hit of the module that takes no triangle attributes, which runs it on a report that is
/// not opaque; with an any-hit, the triangle dispatcher `abi::METAL_TRIANGLE_DISPATCHER`. `symbol`
/// names an entry's functions after its module.
pub(super) fn wrap(
    msl: &str,
    model: &Model,
    symbol: impl Fn(&str) -> String,
) -> Result<(String, BTreeMap<String, String>), String> {
    let fields = kernel_context(msl).unwrap_or_default();
    let traced = find_function(msl, "traced_nothing")
        .map(|s| s.ret)
        .filter(|t| t.starts_with("Traced"))
        .ok_or("Slang's MSL has no `Traced traced_nothing()`, which names the hit type")?;
    let keep = msl
        .find(&format!("[[kernel]] void {}(", symbol(KEEP_KERNEL)))
        .ok_or("Slang's MSL has no kernel that keeps the stage bodies")?;
    let end = msl[keep..]
        .find("\n}\n")
        .ok_or("the kernel that keeps the stage bodies has no end")?;
    let functions = format!("{}{}", &msl[..keep], &msl[keep + end + 3..]);
    let mut out = super::metal::inlined(&functions, true);
    out.push_str("\n// Wrappers generated by orr_shaders::build.\n");
    let mut names = BTreeMap::new();
    let stages: Vec<&Entry> = model
        .entries
        .iter()
        .filter(|e| e.stage.ray_tracing() && e.stage != Stage::RayGen)
        .collect();
    let mut bodies = BTreeMap::new();
    for e in &stages {
        bodies.insert(e.name.as_str(), emitted_body(msl, e, &traced)?);
    }
    let call = |b: &Body, args: &str| {
        if b.context {
            format!("{}({args}, &ctx)", b.name)
        } else {
            format!("{}({args})", b.name)
        }
    };
    let visible = Sources {
        root: "root".into(),
        pool: "pool".into(),
        samplers: "samplers".into(),
        launch: "launch".into(),
        index: "index".into(),
        hit: "hit".into(),
        t_min: "0.0f".into(),
    };
    // A function that runs an any-hit declares the payload after the head; an intersection alone
    // declares only the head, which every trace's ray data starts with, whatever its payload.
    let with_payload = Sources::ray_data("rd.head");
    let head_only = Sources::ray_data("rd");
    for e in &stages {
        let b = &bodies[e.name.as_str()];
        match e.stage {
            Stage::ClosestHit | Stage::Miss | Stage::Callable => {
                let name = format!("orr_stage_{}", symbol(&e.name));
                let data = b.data.as_deref().expect("a stage takes data");
                // A callable runs for no hit: it is handed none, and its body reads none.
                let (param, local) = match e.stage {
                    Stage::Callable => (String::new(), format!("    {traced} hit = {{}};\n")),
                    _ => (format!("{traced} hit, "), String::new()),
                };
                write!(
                    out,
                    "[[visible]] orr_stage_result<{data}> {name}(orr_stage_data<{data}> passed, {param}{VISIBLE_PARAMS})\n{{\n{local}{}    {data} own;\n    thread {data}* data = orr_stage_open(passed, own);\n    {};\n    return orr_stage_close(data);\n}}\n",
                    context(&fields, &visible)?,
                    call(b, "data, &hit, record")
                )
                .unwrap();
                names.insert(e.name.clone(), name);
            }
            Stage::AnyHit => {
                let name = format!("orr_anyhit_{}", symbol(&e.name));
                let data = b.data.as_deref().expect("an any-hit takes data");
                write!(
                    out,
                    "[[intersection(triangle, ORR_INTERSECTION_TAGS)]]\norr_any_result {name}({TRIANGLE_PARAMS}, uint function_id [[function_id]], ray_data orr_ray_data<{data}>& rd [[payload]])\n{{\n{TRIANGLE_OPACITY}{}{}    {data} p = rd.payload;\n    uint2 d = {};\n    rd.payload = p;\n    return {{d.x != 0, d.y != 0}};\n}}\n",
                    triangle_hit(&traced, "function_id - ORR_HIT_PREFIX", "rd.head.tlas"),
                    context(&fields, &with_payload)?,
                    call(
                        b,
                        "&p, &hit, rd.head.hits + ulong(function_id) * rd.head.hit_stride"
                    )
                )
                .unwrap();
                let calls = Sources {
                    t_min: "c->t_min".into(),
                    ..visible.clone()
                };
                write!(
                    out,
                    "[[visible]] orr_stage_result<orr_any_call> {name}{METAL_ANY_HIT_CALL}(orr_stage_data<orr_any_call> passed, {traced} hit, {VISIBLE_PARAMS})\n{{\n    orr_any_call own;\n    thread orr_any_call* c = orr_stage_open(passed, own);\n{}    {data} p = *reinterpret_cast<thread {data}*>(&c->payload);\n    c->decision = {};\n    *reinterpret_cast<thread {data}*>(&c->payload) = p;\n    return orr_stage_close(c);\n}}\n",
                    context(&fields, &calls)?,
                    call(b, "&p, &hit, record")
                )
                .unwrap();
                names.insert(e.name.clone(), name);
            }
            Stage::Intersection => {
                let name = format!("orr_isect_{}", symbol(&e.name));
                // The any-hits a procedural group can hold: those that take no triangle's
                // attributes, since a hit shader may leave its attributes out.
                let procedural = stages.iter().filter(|h| {
                    h.stage == Stage::AnyHit
                        && !h
                            .params
                            .iter()
                            .any(|p| p.role == ParamRole::Attributes && p.ty == TRIANGLE_ATTRIBUTES)
                });
                for any in std::iter::once(None).chain(procedural.map(Some)) {
                    let (mut fname, mut ray_data, mut sources, mut h) =
                        (name.clone(), "orr_ray_head".to_owned(), &head_only, "rd");
                    let (mut any_hit, mut more) = (String::new(), "true");
                    if let Some(a) = any {
                        let ab = &bodies[a.name.as_str()];
                        let data = ab.data.as_deref().expect("an any-hit takes data");
                        write!(fname, "__{}", a.name).unwrap();
                        ray_data = format!("orr_ray_data<{data}>");
                        (sources, h) = (&with_payload, "rd.head");
                        let field = fields
                            .iter()
                            .find(|(_, n)| base_name(n) == "orr_hit")
                            .map_or_default(|(_, n)| format!("        ctx.{n} = hit;\n"));
                        write!(
                            any_hit,
                            "    uint2 d = uint2(1, 1);\n    if (opacity == ORR_RAY_ASKS)\n    {{\n{field}        {data} p = rd.payload;\n        d = {};\n        rd.payload = p;\n    }}\n    if (d.x == 0)\n        return {{false, true, 0.0f}};\n",
                            call(ab, "&p, &hit, record")
                        )
                        .unwrap();
                        more = "d.y != 0";
                    }
                    // Metal calls a bounding box's function whatever its opacity, which it resolves
                    // from the instance and the geometry. The flags that force and cull by it are
                    // the trace's to leave to its functions; an opaque hit runs no any-hit.
                    write!(
                        out,
                        "[[intersection(bounding_box, ORR_INTERSECTION_TAGS)]]\norr_box_result {fname}(uint geometry [[geometry_id]], uint primitive [[primitive_id]], array_ref<uint> instance [[instance_id]], array_ref<uint> user [[user_instance_id]], float3 origin [[world_space_origin]], float3 direction [[world_space_direction]], float t_min [[min_distance]], float t_max [[max_distance]], uint function_id [[function_id]], bool opaque [[opaque]], ray_data {ray_data}& rd [[payload]])\n{{\n    uint opacity = orr_ray_opacity(opaque, ORR_RAY_FLAGS({h}));\n    if (opacity == ORR_RAY_IGNORES)\n        return {{false, true, 0.0f}};\n    ulong record = {h}.hits + ulong(function_id) * {h}.hit_stride;\n    uint4 w2 = uint4(as_type<uint3>(origin), as_type<uint>(direction.x));\n    uint4 w3 = uint4(as_type<uint2>(direction.yz), uint({h}.tlas), uint({h}.tlas >> 32));\n    {traced} hit = {{uint4(function_id - ORR_HIT_PREFIX, as_type<uint>(t_max), instance[0], user[0] & 0xffffffu), uint4(geometry, primitive, 0, 0), w2, w3}};\n{}    uint4 r = {};\n    if (r.x == 0)\n        return {{false, true, 0.0f}};\n    float t = as_type<float>(r.y);\n    if (!(t >= t_min && t <= t_max))\n        return {{false, true, 0.0f}};\n    hit = {{uint4(function_id - ORR_HIT_PREFIX, r.y, instance[0], (user[0] & 0xffffffu) | ((r.x >> 1) << 24)), uint4(geometry, primitive, r.z, r.w), w2, w3}};\n{any_hit}    {h}.kind = r.x >> 1;\n    {h}.attribute_x = r.z;\n    {h}.attribute_y = r.w;\n    return {{true, {more}, t}};\n}}\n",
                        context(&fields, sources)?,
                        call(b, "&hit, record")
                    )
                    .unwrap();
                }
                names.insert(e.name.clone(), name);
            }
            _ => unreachable!("a stage"),
        }
    }
    if stages.iter().any(|e| e.stage == Stage::AnyHit) {
        write!(out, "{}", dispatcher(&traced)).unwrap();
    }
    Ok((out, names))
}

/// The triangle dispatcher of a stage program whose hit type is `traced`. Its record is the one
/// `trace_hit` names: the instance descriptor's contribution, past the prefix, plus the geometry
/// index of the triangle's primitive data times the ray's record stride, plus its ray type.
fn dispatcher(traced: &str) -> String {
    format!(
        "[[intersection(triangle, ORR_INTERSECTION_TAGS)]]\norr_any_result {METAL_TRIANGLE_DISPATCHER}({TRIANGLE_PARAMS}, ray_data orr_ray_data<orr_payload>& rd [[payload]])\n{{\n{TRIANGLE_OPACITY}    ulong tlas = rd.head.tlas;\n    ulong descriptor = *reinterpret_cast<device const ulong*>(tlas + 48) + ulong(instance[0]) * *reinterpret_cast<device const uint*>(tlas + 56);\n    uint contribution = *reinterpret_cast<device const uint*>(descriptor + 56) - ORR_HIT_PREFIX;\n    uint geometry = reinterpret_cast<device const uint*>(data)[1] & 0xffffffu;\n    uint types = rd.head.types;\n    uint index = contribution + geometry * ((types >> 4) & 15u) + (types & 15u);\n    ulong record = rd.head.hits + ulong(index + ORR_HIT_PREFIX) * rd.head.hit_stride;\n    // The record's handle names its any-hit stage plus 1 in word 3.\n    uint any = reinterpret_cast<device const uint*>(record)[3];\n    if (any == 0)\n        return {{true, true}};\n{}    thread orr_any_call c;\n    c.payload = rd.payload;\n    c.t_min = t_min;\n    c.pad = 0;\n    c.decision = uint2(1, 1);\n    c = orr_table_call(any - 1, c, record, uint3(rd.head.index_x, rd.head.index_y, rd.head.index_z), rd.head.root, rd.head.pool, rd.head.samplers, rd.head.launch, hit);\n    rd.payload = c.payload;\n    return {{c.decision.x != 0, c.decision.y != 0}};\n}}\n",
        triangle_hit(traced, "index", "tlas")
    )
}

/// The MSL functions of `orr_shaders.pipeline`'s compute form that call a stage of the launch's
/// table and that traverse, and the names Slang gives its functions around a table call: `call`,
/// which runs the callable record of the index it takes first, and `invoke_stage`, which runs a
/// closest-hit or miss stage.
const TABLE_CALL: &str = "orr_table_call";
const TRACE: &str = "orr_trace_by_value";
const CALL: &str = "call";
const INVOKE: &str = "invoke_stage";

/// What each function of a program's MSL runs of its pipeline's stages, itself and through the
/// functions it calls.
pub(super) struct Functions<'a>(HashMap<&'a str, Runs>);

#[derive(Default, PartialEq)]
struct Runs {
    /// The indices of the callable records it runs; `None` for any.
    callables: Option<BTreeSet<u32>>,
    traces: bool,
    invokes: bool,
    /// It makes a table call under neither [`CALL`] nor [`INVOKE`], which may run any stage.
    table: bool,
    /// It is [`CALL`], and runs the callable record of its first argument.
    indexed: bool,
}

impl Runs {
    /// What a function that runs no stage and traces nothing runs.
    fn nothing() -> Self {
        Self {
            callables: Some(BTreeSet::new()),
            ..Self::default()
        }
    }
}

/// A function's own code: its table calls and traces, and each call of another function with the
/// literal its arguments start with.
#[derive(Default)]
struct Own<'a> {
    table: bool,
    traces: bool,
    calls: Vec<(&'a str, Option<u32>)>,
}

impl<'a> Functions<'a> {
    /// Of the functions of `msl`: every block of braces at the top level whose header has a
    /// parameter list, those of one name taken together. Fails when a call of a function that
    /// runs a stage or traces is in none of their bodies, which means the MSL has a shape this
    /// doesn't read and what a stage runs would go uncounted.
    pub(super) fn new(msl: &'a str) -> Result<Self, String> {
        let mut bodies: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut header = "";
        let mut body = 0;
        let mut depth = 0;
        let mut at = 0;
        for line in msl.split_inclusive('\n') {
            let outside = depth == 0;
            depth += brace_delta(line);
            at += line.len();
            if outside && depth > 0 {
                if !line.trim_start().starts_with('{') {
                    header = line;
                }
                body = at;
            } else if outside {
                let code = line.trim_start();
                if !(code.is_empty() || code.starts_with('#') || code.starts_with("//")) {
                    header = line;
                }
            } else if depth == 0 {
                if let Some(name) = function_name(header) {
                    bodies.entry(name).or_default().push(&msl[body..at]);
                }
                header = "";
            }
        }
        // How often the functions' bodies call each name.
        let mut called: HashMap<&str, usize> = HashMap::new();
        let own: HashMap<&str, Own<'_>> = (bodies.iter())
            .map(|(&name, texts)| {
                let mut own = Own::default();
                for (callee, arguments) in texts.iter().flat_map(|text| calls(text)) {
                    *called.entry(callee).or_default() += 1;
                    match callee {
                        TABLE_CALL => own.table = true,
                        TRACE => own.traces = true,
                        _ => {
                            if let Some((&callee, _)) = bodies.get_key_value(callee) {
                                own.calls.push((callee, literal(arguments)));
                            }
                        }
                    }
                }
                (name, own)
            })
            .collect();
        // A function only ever runs more as those it calls do, so this settles.
        let mut runs: HashMap<&str, Runs> = HashMap::new();
        loop {
            let mut settled = true;
            for (&name, own) in &own {
                let now = own.runs(name, &runs);
                if runs.get(name) != Some(&now) {
                    runs.insert(name, now);
                    settled = false;
                }
            }
            if settled {
                break;
            }
        }
        // Each use of a function that runs a stage or traces: the header of a body, or a call.
        let mut uses: BTreeMap<&str, usize> = (runs.iter())
            .filter(|(_, runs)| **runs != Runs::nothing())
            .map(|(&name, _)| (name, 0))
            .chain([(TABLE_CALL, 0), (TRACE, 0)])
            .collect();
        for (callee, _) in calls(msl) {
            if let Some(count) = uses.get_mut(callee) {
                *count += 1;
            }
        }
        for (name, count) in uses {
            let read = called.get(name).copied().unwrap_or(0);
            if count != read + bodies.get(name).map_or(0, Vec::len) {
                return Err(format!(
                    "Slang's MSL calls {name} outside the functions the build reads, whose body \
                     starts on the line after their header"
                ));
            }
        }
        Ok(Self(runs))
    }

    /// What the function `root` runs of its pipeline's other stages, or `None` when the program
    /// has no such function. A callable's index counts as known where a call of [`CALL`] writes
    /// it as a literal.
    pub(super) fn stage_calls(&self, root: &str) -> Option<StageCalls> {
        let runs = self.0.get(root)?;
        let callables = runs.callables.as_ref().filter(|_| !runs.table);
        Some(StageCalls {
            callables: callables.map(|c| c.iter().copied().collect()),
            traces: runs.traces,
            invokes: runs.invokes || runs.table,
        })
    }
}

impl Own<'_> {
    /// What the function, named `name`, runs where the functions it calls run `found`.
    fn runs(&self, name: &str, found: &HashMap<&str, Runs>) -> Runs {
        let mut runs = Runs {
            traces: self.traces,
            table: self.table,
            ..Runs::nothing()
        };
        for (callee, literal) in &self.calls {
            let Some(called) = found.get(callee) else {
                continue;
            };
            runs.traces |= called.traces;
            runs.invokes |= called.invokes;
            runs.table |= called.table;
            match (&mut runs.callables, &called.callables) {
                (Some(all), Some(more)) if !called.indexed || literal.is_some() => {
                    all.extend(more);
                    all.extend(literal.filter(|_| called.indexed));
                }
                _ => runs.callables = None,
            }
        }
        if runs.table {
            match base_name(name) {
                CALL => (runs.table, runs.indexed) = (false, true),
                INVOKE => (runs.table, runs.invokes) = (false, true),
                _ => {}
            }
        }
        runs
    }
}

/// The name that ends `head`, which a `(` follows.
fn name_before(head: &str) -> Option<&str> {
    let start = head
        .trim_end_matches(|c: char| c.is_ascii_alphanumeric() || c == '_')
        .len();
    (start < head.len()).then(|| &head[start..])
}

/// The name of the function whose body follows `header`: the one before its parameter list, past
/// its attributes and a return type such as `array<float3, int(3)>`.
fn function_name(header: &str) -> Option<&str> {
    let mut rest = header.trim_start();
    while let Some(attribute) = rest.strip_prefix("[[") {
        rest = attribute.split_once("]]")?.1.trim_start();
    }
    let mut angles = 0;
    let parameters = rest.find(|c| {
        match c {
            '<' => angles += 1,
            '>' => angles -= 1,
            _ => {}
        }
        c == '(' && angles == 0
    })?;
    name_before(&rest[..parameters])
}

/// Each call in `text`: the callee's name, and the text from its first argument on.
fn calls(text: &str) -> impl Iterator<Item = (&str, &str)> {
    text.match_indices('(')
        .filter_map(move |(open, _)| Some((name_before(&text[..open])?, &text[open + 1..])))
}

/// The unsigned literal that `arguments` starts with as a call's whole first argument.
fn literal(arguments: &str) -> Option<u32> {
    let first = &arguments[..arguments.find([',', ')'])?];
    first.trim().trim_end_matches('U').parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A table call that neither `call` nor `invoke_stage` makes may run any stage; a function
    /// that returns an array has its own name; overloads that call their name settle; and a call
    /// of a function that runs a stage is refused outside the bodies read.
    #[test]
    fn functions_run_what_those_they_call_run() {
        let msl = "\
template <typename D>
D orr_table_call(uint stage, D data)
{
    return data;
}
inline uint one(uint a) { return a; }
inline uint pick(uint a)
{
    return pick(a, 0U);
}
inline uint pick(uint a, uint b)
{
    return a + b;
}
void call_0(uint index_0, Payload_0 thread* data_0)
{
    Payload_0 _S1 = (orr_table_call((pick(index_0)), (*data_0)));
}
array<uint, int(2)> both_0(Payload_0 thread* p_0)
{
    call_0(7U, p_0);
    array<uint, int(2)> made = { 0U, uint(int(1)) };
    return made;
}
[[visible]] Payload_0 orr_stage_calls(Payload_0 data)
{
    both_0(&data);
    return data;
}
[[visible]] Payload_0 orr_stage_bare(Payload_0 data)
{
    return orr_table_call(3U, data);
}
";
        let functions = Functions::new(msl).unwrap();
        let calls = |root| functions.stage_calls(root).unwrap();
        assert_eq!(calls("orr_stage_calls").callables, Some(vec![7]));
        assert!(!calls("orr_stage_calls").invokes);
        assert_eq!(calls("orr_stage_bare").callables, None);
        assert!(calls("orr_stage_bare").invokes);
        assert!(functions.stage_calls("orr_stage_none").is_none());
        for unread in [
            "#define ORR_RUN(d) orr_table_call(0, d)\n",
            "inline void wraps(Payload_0 thread* p) { call_0(7U, p); }\n",
        ] {
            assert!(
                Functions::new(&format!("{msl}{unread}")).is_err(),
                "{unread}"
            );
        }
        let path = "#line 1 \"gr\u{f6}\u{df}e(2)/k.slang\"";
        assert_eq!(super::calls(path).map(|c| c.0).collect::<Vec<_>>(), ["e"]);
    }

    #[test]
    fn signatures_and_contexts_parse() {
        let msl = "\
struct KernelContext_0
{
    Root_0 constant* root_0;
    array<uint, int(3)> threadgroup* orr_any_0;
    uint3 orr_index_0;
};
// orr_body_a_0(x)
uint2 orr_body_a_0(Payload_0 thread* data_1, const Traced_0 thread* hit_1, ulong record_1, KernelContext_0 thread* kernelContext_8)
{
";
        let s = find_function(msl, "orr_body_a").unwrap();
        assert_eq!(s.ret, "uint2");
        assert_eq!(
            s.params,
            [
                "Payload_0 thread*",
                "const Traced_0 thread*",
                "ulong",
                "KernelContext_0 thread*"
            ]
        );
        assert!(find_function(msl, "orr_body").is_none());
        let fields = kernel_context(msl).unwrap();
        assert_eq!(fields[1].0, "array<uint, int(3)> threadgroup*");
        assert_eq!(base_name(&fields[2].1), "orr_index");
    }
}
