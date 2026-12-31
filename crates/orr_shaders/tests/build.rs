//! The shader build on fixture modules: lints, layout checks and recompiling what an edit touches.

use std::fs;
use std::iter;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::thread;

use orr_shaders::build::{Build, Error, LinkPoint, Lint, LintError, Manifest, Output};
use orr_shaders::{Code, DebugInfo, KernelError, StageCalls, Variant};

/// Writes `files` under a fresh directory named for the test and returns it.
fn fixture(name: &str, files: &[(&str, &str)]) -> PathBuf {
    // Bazel's directory for the test, or else Cargo's.
    let dir = std::env::var_os("TEST_TMPDIR");
    let dir = dir.or_else(|| option_env!("CARGO_TARGET_TMPDIR").map(Into::into));
    let dir = PathBuf::from(dir.unwrap()).join("build").join(name);
    let _ = fs::remove_dir_all(&dir);
    for (path, src) in files {
        let path = dir.join(path);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, src).unwrap();
    }
    dir
}

fn build(dir: &Path) -> Build {
    Build::new()
        .kernels(dir.join("src"))
        .prefix("fixture")
        .metal_check(false)
        .out_dir(dir.join("out"))
}

const PLAIN: Variant = Variant::PLAIN;

/// `variant` of the build's own module `name`, with the build's interfaces as the kernel store.
fn code(out: &Output, name: &str, variant: Variant) -> Code {
    code_of(out, name, false, variant)
}

/// [`code`], of the module compiled with the build's linked types where `linked`.
fn code_of(out: &Output, name: &str, linked: bool, variant: Variant) -> Code {
    let manifest = Manifest::read(&out.manifest).unwrap_or_else(|e| panic!("{e}"));
    let module = manifest
        .modules()
        .iter()
        .find(|m| m.name() == name && m.linked() == linked)
        .unwrap_or_else(|| panic!("no module {name}"));
    let store = out.manifest.with_file_name("interfaces");
    manifest
        .code(&store, module, variant)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Why compiling the build's own module `name` with `variant` fails.
fn code_error(out: &Output, name: &str, variant: Variant) -> String {
    let manifest = Manifest::read(&out.manifest).unwrap_or_else(|e| panic!("{e}"));
    let module = manifest
        .modules()
        .iter()
        .find(|m| m.name() == name && !m.linked())
        .unwrap_or_else(|| panic!("no module {name}"));
    match manifest.compile(module, variant) {
        Err(KernelError::Compile { message, .. }) => message,
        Err(e) => panic!("{name}: {e}"),
        Ok(_) => panic!("{name} compiled"),
    }
}

fn lints(result: Result<Output, Error>) -> Vec<Lint> {
    match result {
        Err(Error::Lints(l)) => l.iter().map(|l| l.lint).collect(),
        Err(e) => panic!("expected lint failures, got: {e}"),
        Ok(_) => panic!("expected lint failures, the build passed"),
    }
}

const ROOT: &str = "struct Root { float4* out; uint count; uint pad; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n";

fn kernel(body: &str) -> String {
    format!(
        "{ROOT}[shader(\"compute\")] [numthreads(32, 1, 1)]\nvoid main(uint3 id: SV_DispatchThreadID) {{ {body} }}\n"
    )
}

#[test]
fn clean_kernel_passes_every_lint() {
    let src = "[vk::constant_id(0)] const uint STEPS = 4;\n\
        struct Rec { float3 p; uint id; uint64_t key; }\n\
        enum Mode : uint { Add, Max }\n\
        struct Root { Rec* recs; uint64_t* vbuf; float4x4 m; uint4 v; uint count; uint pad0; uint pad1; Mode mode; }\n\
        [[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)]\n\
        void main(uint3 id: SV_DispatchThreadID) {\n\
            Rec r = root.recs[id.x];\n\
            if (root.mode == Mode.Max) { InterlockedMax(root.vbuf[id.x], r.key); }\n\
            root.recs[id.x].p = mul(root.m, float4(r.p, float(root.v.x + STEPS))).xyz;\n\
        }\n";
    let dir = fixture("clean", &[("src/k.slang", src)]);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(out.compiled, ["k"]);
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(
        rust.contains("pub recs: ::orr_shaders::abi::GpuPtr<Rec>")
            && rust.contains("pub mode: u32"),
        "{rust}"
    );
}

#[test]
fn every_lint_of_the_build_has_a_failing_fixture() {
    let rec_root = |rec: &str| {
        format!(
            "struct Rec {{ {rec} }}\nstruct Root {{ Rec* r; uint count; uint pad; }}\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {{ root.r[id.x] = root.r[id.x + 1]; }}\n"
        )
    };
    // A module per case, and the lints it fails.
    let cases: Vec<(&str, &[Lint], String)> = vec![
        (
            "single_root",
            &[Lint::SingleRoot],
            format!("RWStructuredBuffer<uint> extra;\n{}", kernel("extra[id.x] = root.count;")),
        ),
        (
            "root_layout",
            &[Lint::RootLayout],
            "struct Root { float* out; float3 v; uint n; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(1, 1, 1)] void main() { root.out[0] = root.v.x + root.n; }\n"
                .into(),
        ),
        (
            "implicit_padding",
            &[Lint::ImplicitPadding],
            rec_root("uint a; uint64_t b;"),
        ),
        ("bool", &[Lint::Bool], rec_root("uint a; bool b;")),
        (
            "spec_ids",
            &[Lint::SpecIds],
            format!("[SpecializationConstant] const uint N = 4;\n{}", kernel("root.out[id.x] = float4(N);")),
        ),
        (
            "heap_tokens",
            &[Lint::HeapTokens],
            kernel("root.out[id.x] = getDescriptorFromHandle(DescriptorHandle<Texture2D<float4>>(uint2(root.count, 0))).Load(int3(0));"),
        ),
        (
            "ray_query",
            &[Lint::RayQuery],
            "struct Root { uint64_t tlas; float4* out; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {\n\
             RayDesc r; r.Origin = float3(id); r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 1;\n\
             RayQuery<RAY_FLAG_FORCE_OPAQUE> q; q.TraceRayInline(RaytracingAccelerationStructure(root.tlas), 0, 0xff, r); q.Proceed();\n\
             root.out[id.x] = float4(q.CommittedRayT()); }\n"
                .into(),
        ),
        (
            "pipeline",
            &[Lint::Pipeline, Lint::InlineRoot],
            format!("{ROOT}[shader(\"raygeneration\")] void main() {{ ReorderThread(DispatchRaysIndex().x, 1); root.out[DispatchRaysIndex().x] = 1; }}\n"),
        ),
        (
            "coop_vec",
            &[Lint::CoopVec],
            kernel("CoopVec<half, 4> v = CoopVec<half, 4>(half(root.count)); root.out[id.x] = float4(v[0]);"),
        ),
    ];
    let paths: Vec<String> = (cases.iter())
        .map(|(module, ..)| format!("src/{module}.slang"))
        .collect();
    let files: Vec<(&str, &str)> = (paths.iter().zip(&cases))
        .map(|(path, (.., src))| (&**path, &**src))
        .collect();
    let dir = fixture("lints", &files);
    let found = match build(&dir).compile() {
        Err(Error::Lints(found)) => found,
        other => panic!("expected lint failures, got {other:?}"),
    };
    for (module, lints, _) in &cases {
        // A lint names the module or its file.
        let of_module = |l: &LintError| Path::new(&l.module).file_stem() == Some(module.as_ref());
        for lint in *lints {
            assert!(
                found.iter().any(|l| l.lint == *lint && of_module(l)),
                "{lint}: found {found:?}"
            );
        }
    }
    // Allowing the lints lets the same sources through.
    found
        .iter()
        .fold(build(&dir), |b, l| b.allow(l.lint))
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}

/// Checks that a kernel of each of `sources` builds and fails to compile by its lint, until the
/// build allows that.
fn assert_lints_on_code(name: &str, sources: [(Lint, &str); 2]) {
    let [(first, a), (second, b)] = sources;
    let dir = fixture(name, &[("src/a.slang", a), ("src/b.slang", b)]);
    let cases = [(first, "a"), (second, "b")];
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    for (lint, name) in cases {
        let message = code_error(&out, name, PLAIN);
        assert!(message.contains(&format!(" [{lint}]")), "{lint}: {message}");
    }
    let out = cases
        .iter()
        .fold(build(&dir), |b, (lint, _)| b.allow(*lint))
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    for (_, name) in cases {
        code(&out, name, PLAIN);
    }
}

#[test]
fn lints_on_instructions_have_failing_fixtures() {
    let step = kernel("float4* p = root.out + id.x + 2 - 1; *p = float4(1.0);");
    let atomic = "struct Root { uint64_t* v; uint n; uint pad; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) { InterlockedAdd(root.v[id.x], 1ull); }\n";
    assert_lints_on_code(
        "lints-on-instructions",
        [(Lint::PointerStep, &step), (Lint::Atomic64, atomic)],
    );
}

#[test]
fn lints_on_values_have_failing_fixtures() {
    let halves = kernel(
        "uint w = asuint(root.out[id.x].x); root.out[id.x].xy = float2(f16tof32(w), f16tof32(w >> 16));",
    );
    let member = "struct Pair { float4 a; float4 b; }\n".to_owned()
        + &kernel("Pair p; p.a = float4(1.0); root.out[id.x] = p.a + p.b;");
    assert_lints_on_code(
        "lints-on-values",
        [(Lint::SplitHalves, &halves), (Lint::Undefined, &member)],
    );
}

#[test]
fn import_names_and_struct_ownership_span_roots() {
    let shared = "public struct Shared { float4 v; }\n";
    let user = "import shared;\nstruct Root { Shared* s; float4* out; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
         [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) { root.out[id.x] = root.s[id.x].v; }\n";
    let dir = fixture(
        "roots",
        &[("src/k.slang", user), ("other/shared.slang", shared)],
    );
    let found = lints(build(&dir).include(dir.join("other")).compile());
    assert_eq!(found, [Lint::Ownership]);
    build(&dir)
        .include(dir.join("other"))
        .extern_type("Shared", "crate::Shared")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));

    let dir = fixture(
        "duplicate",
        &[
            ("src/k.slang", &kernel("root.out[id.x] = 1;")),
            ("third/common.slang", "float f() { return 1; }\n"),
            ("other/common.slang", "float g() { return 2; }\n"),
        ],
    );
    let found = lints(
        build(&dir)
            .include(dir.join("other"))
            .include(dir.join("third"))
            .compile(),
    );
    assert_eq!(found, [Lint::DuplicateImport]);
}

#[test]
fn layout_mismatch_names_module_struct_and_field() {
    let src = "struct Rec { uint a; column_major float4x3 m; }\nstruct Root { Rec* r; float4* out; }\n\
        [[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) { root.out[id.x] = float4(root.r[id.x].m[1], 0); }\n";
    let dir = fixture("mismatch", &[("src/deep/k.slang", src)]);
    match build(&dir).compile() {
        Err(Error::Layout {
            module,
            structure,
            field,
            message,
        }) => {
            assert_eq!(
                (module.as_str(), structure.as_str(), field.as_str()),
                ("deep/k", "Rec", "m")
            );
            assert!(message.contains("column-major"), "{message}");
        }
        other => panic!("expected a layout mismatch, got {other:?}"),
    }
}

#[test]
fn editing_one_input_recompiles_only_its_modules() {
    let a = format!(
        "import fixture.common;\n{}",
        kernel("root.out[id.x] = float4(scale());")
    );
    let b = kernel("root.out[id.x] = 2;");
    let dir = fixture(
        "incremental",
        &[
            ("src/a.slang", &a),
            ("src/b.slang", &b),
            ("src/common.slang", "public float scale() { return 1; }\n"),
        ],
    );
    let compiled = |dir: &Path| {
        build(dir)
            .compile()
            .unwrap_or_else(|e| panic!("{e}"))
            .compiled
    };
    assert_eq!(compiled(&dir), ["a", "b"]);
    assert!(compiled(&dir).is_empty());
    fs::write(dir.join("src/b.slang"), kernel("root.out[id.x] = 3;")).unwrap();
    assert_eq!(compiled(&dir), ["b"]);
    fs::write(
        dir.join("src/common.slang"),
        "public float scale() { return 4; }\n",
    )
    .unwrap();
    assert_eq!(compiled(&dir), ["a"]);
    // A new form of an import changes the file the import loads without touching an input.
    fs::write(
        dir.join("src/common.spirv.slang"),
        "public float scale() { return 5; }\n",
    )
    .unwrap();
    assert_eq!(compiled(&dir), ["a"]);
    assert!(compiled(&dir).is_empty());
}

#[test]
fn saved_interfaces_give_another_checkout_the_same_types() {
    let kernel = |scale: &str| {
        format!(
            "import fixture.types;\nstruct Root {{ Item* items; uint pad0; uint pad1; }}\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)]\nvoid main(uint3 id: SV_DispatchThreadID) {{ root.items[id.x].size = {scale}; }}\n"
        )
    };
    let (a, b) = (kernel("LIMIT"), kernel("2"));
    let files = [
        ("src/a.slang", a.as_str()),
        ("src/b.slang", b.as_str()),
        (
            "src/types.slang",
            "import orr_shaders.abi;\n/// The most of them.\n[Host] public static const uint LIMIT = 7;\n\
             /// One of them.\npublic struct Item {\n/// How wide it is.\n public uint size; }\n",
        ),
    ];
    let first = fixture("saved/one", &files);
    let generated = |dir: &Path| {
        let out = build(dir).compile().unwrap_or_else(|e| panic!("{e}"));
        let types = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
        // All but the paths of the checkout's own manifest.
        let same = |l: &&str| !l.trim_start().starts_with("manifest:");
        let types: Vec<String> = types.lines().filter(same).map(str::to_owned).collect();
        (out.compiled, types.join("\n"))
    };
    let (compiled, types) = generated(&first);
    assert_eq!(compiled, ["a", "b"]);
    assert!(types.contains("How wide it is."));
    assert!(types.contains("LIMIT"));

    let copy = |dir: &Path| {
        for from in entries(&first.join("out/interfaces")) {
            let to = dir.join(from.strip_prefix(&first).unwrap());
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            fs::copy(from, to).unwrap();
        }
    };
    let second = fixture("saved/two", &files);
    copy(&second);
    assert_eq!(generated(&second), (vec![], types));

    // An edit to the kernels alone reads the module they import from its entry.
    let (a, b) = (kernel("LIMIT + 1"), kernel("3"));
    let mut edited = files;
    (edited[0].1, edited[1].1) = (&a, &b);
    let third = fixture("saved/three", &edited);
    copy(&third);
    assert_eq!(generated(&third).0, ["a", "b"]);
    let fresh = fixture("saved/four", &edited);
    assert_eq!(generated(&third).1, generated(&fresh).1);
}

#[test]
fn a_stored_module_gives_a_kernel_the_code_and_errors_its_source_does() {
    let source = |body: &str| format!("import fixture.common;\n{}", kernel(body));
    let files = [
        ("src/k.slang", &*source("root.out[id.x] = scale(id.x);")),
        (
            "src/common.slang",
            "public float scale(float x) { return x * 3; }\n",
        ),
    ];
    let dir = fixture("stored-module", &files);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::read(&out.manifest).unwrap_or_else(|e| panic!("{e}"));
    let module = &manifest.modules()[0];
    let parsed = manifest
        .compile(module, PLAIN)
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(code(&out, "k", PLAIN).spirv, parsed.spirv);

    // The error names the line of the import that declares what the call doesn't match.
    fs::write(dir.join("src/k.slang"), source("root.out[id.x] = scale();")).unwrap();
    let store = out.manifest.with_file_name("interfaces");
    let error = manifest.code(&store, module, PLAIN).unwrap_err();
    assert!(error.to_string().contains("/common.slang:1:"), "{error}");
}

/// What a kernel's interface has from modules its imports import is the same whichever of them come
/// from the store.
#[test]
fn a_stored_module_keeps_what_its_imports_declare_in_the_interface() {
    let files = [
        (
            "src/k.slang",
            &*format!(
                "import fixture.outer;\n{}",
                kernel("root.out[id.x] = scale(id.x);")
            ),
        ),
        (
            "src/outer.slang",
            "import fixture.inner;\npublic float scale(float x) { return x * inner(x); }\n",
        ),
        (
            "src/inner.slang",
            "import orr_shaders.abi;\n[Host] public static const uint LIMIT = 7;\n\
             public float inner(float x) { return x * LIMIT; }\n",
        ),
    ];
    let dir = fixture("stored-imports", &files);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(rust.contains("const LIMIT: u32 = 7;"), "{rust}");
    let manifest = Manifest::read(&out.manifest).unwrap_or_else(|e| panic!("{e}"));
    let module = &manifest.modules()[0];
    let entries = entries(&dir.join("out/interfaces"));
    // The store may have lost any of them.
    for lost in iter::once(None).chain(entries.iter().map(Some)) {
        let store = fixture("stored-imports-store", &[]);
        for from in entries.iter().filter(|&e| Some(e) != lost) {
            let to = store.join(from.strip_prefix(dir.join("out/interfaces")).unwrap());
            fs::create_dir_all(to.parent().unwrap()).unwrap();
            fs::copy(from, to).unwrap();
        }
        // The first compile writes the entry again and the second loads it, on a thread of its own
        // because a thread keeps the modules it has.
        for compile in ["first", "second"] {
            let code = || manifest.code(&store, module, PLAIN).map(drop);
            if let Err(e) = thread::scope(|s| s.spawn(code).join()).unwrap() {
                panic!("the {compile} compile without {lost:?}: {e}");
            }
        }
    }
}

#[test]
fn a_kernels_struct_is_its_own_beside_an_imports_private_one_of_the_same_name() {
    let kernel = "import fixture.a_first;\n\
        /// The kernel's.\nstruct Params { float4 scale; }\n\
        struct Root { Params* params; float4* out; }\n\
        [[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)]\n\
        void main(uint3 id: SV_DispatchThreadID) { root.out[id.x] = root.params->scale * twice(1); }\n";
    let import = "/// The import's.\nstruct Params { uint count; }\n\
        public float twice(float x) { Params p = { 2 }; return x * p.count; }\n";
    let files = [("src/kernel.slang", kernel), ("src/a_first.slang", import)];
    let dir = fixture("same-name", &files);
    build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let types = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(types.contains("The kernel's.") && !types.contains("The import's."));
}

#[test]
fn an_edit_is_kept_when_a_saved_module_has_a_metal_form() {
    let source = |value: &str| {
        let body = format!("root.out[id.x] = scale() * {value};");
        format!("import fixture.shared.common;\n{}", kernel(&body))
    };
    let common = "public float scale() { return 1; }\n";
    let (a, b) = (source("1"), source("2"));
    let files = [
        ("src/a.slang", a.as_str()),
        ("src/b.slang", &b),
        ("src/shared/common.slang", common),
        ("src/shared/common.metal.slang", common),
    ];
    let dir = fixture("saved-metal", &files);
    let compiled = || {
        let build = build(&dir).metal_check(true);
        build.compile().unwrap_or_else(|e| panic!("{e}")).compiled
    };
    assert_eq!(compiled(), ["a", "b"]);
    fs::write(dir.join("src/a.slang"), source("3")).unwrap();
    assert_eq!(compiled(), ["a"]);
    assert!(compiled().is_empty());
}

#[test]
fn a_ray_tracing_kernel_is_kept_until_its_portable_form_changes() {
    let source = |value: &str| {
        format!(
            "#include \"orr_root.h\"\nimport fixture.shared.common;\n\
             struct Root {{ float* out; uint64_t pad; }}\nORR_ROOT_INLINE(Root);\n\
             [shader(\"raygeneration\")] void main() {{ root.out[0] = scale() * {value}; }}\n"
        )
    };
    let common = "public float scale() { return 1; }\n";
    let (a, b) = (source("1"), source("2"));
    let files = [
        ("src/a.slang", a.as_str()),
        ("src/b.slang", &b),
        ("src/shared/common.slang", common),
        ("src/shared/common.portable.slang", common),
    ];
    let dir = fixture("saved-portable", &files);
    let compiled = || {
        build(&dir)
            .compile()
            .unwrap_or_else(|e| panic!("{e}"))
            .compiled
    };
    assert_eq!(compiled(), ["a", "b"]);
    assert!(compiled().is_empty());
    fs::write(dir.join("src/a.slang"), source("3")).unwrap();
    assert_eq!(compiled(), ["a"]);
    fs::write(
        dir.join("src/shared/common.portable.slang"),
        common.replace('1', "2"),
    )
    .unwrap();
    assert_eq!(compiled(), ["a", "b"]);
}

/// A program looks for a kernel's code by the build's key, so what it compiles has that key, also
/// where the build read a form of the kernel that the variant leaves out.
#[test]
fn a_ray_tracing_kernels_code_has_the_builds_key() {
    let kernel = "#include \"orr_root.h\"\nimport fixture.common;\n\
        struct Root { float* out; uint64_t pad; }\nORR_ROOT_INLINE(Root);\n\
        [shader(\"raygeneration\")] void main() { root.out[0] = scale(); }\n";
    let common = "public float scale() { return 1; }\n";
    let files = [
        ("src/a.slang", kernel),
        ("src/common.slang", common),
        ("src/common.portable.slang", common),
    ];
    let dir = fixture("portable-key", &files);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let manifest = Manifest::read(&out.manifest).unwrap_or_else(|e| panic!("{e}"));
    let module = &manifest.modules()[0];
    for cluster_structures in [false, true] {
        let variant = Variant {
            cluster_structures,
            ..PLAIN
        };
        let code = code(&out, "a", variant);
        let key = variant.key(&manifest.key(module));
        assert!(key.starts_with(&code.id.to_le_bytes()), "{variant}");
    }
}

/// Bazel compiles Rust again when a file the script made changes, so an edit that leaves every
/// interface as it was changes none, but for the keys Cargo's builds have in the Rust.
#[test]
fn an_edit_that_changes_no_interface_leaves_the_outputs_as_they_were() {
    let kernel = |out: &str| {
        format!(
            "import fixture.shared.scale;\n{}",
            kernel(&format!("root.out[id.x] = float4({out});"))
        )
    };
    let (a, b) = (kernel("scale()"), kernel("scale() + 1"));
    let files = [
        ("src/a.slang", a.as_str()),
        ("src/b.slang", b.as_str()),
        (
            "src/shared/scale.slang",
            "import fixture.shared.unit;\npublic float scale() { return unit(); }\n",
        ),
        (
            "src/shared/unit.slang",
            "public float unit() { return 1; }\n",
        ),
    ];
    let dir = fixture("same-outputs", &files);
    let compile = || {
        let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
        let manifest = Manifest::read(&out.manifest).unwrap_or_else(|e| panic!("{e}"));
        let keys: Vec<String> = manifest.modules().iter().map(|m| manifest.key(m)).collect();
        let mut outputs = Vec::new();
        for path in entries(&dir.join("out")) {
            if !path.starts_with(dir.join("out/interfaces")) {
                let text = fs::read_to_string(&path).unwrap();
                let lines = text.lines().filter(|l| !l.trim_start().starts_with("key:"));
                outputs.push((path, lines.collect::<Vec<_>>().join("\n")));
            }
        }
        outputs.sort();
        (out.compiled, keys, outputs)
    };
    let (compiled, before, outputs) = compile();
    assert_eq!(compiled, ["a", "b"]);
    fs::write(dir.join("src/a.slang"), kernel("scale() * 2")).unwrap();
    let (compiled, after, edited) = compile();
    assert_eq!(compiled, ["a"]);
    assert_eq!(edited, outputs);
    assert_ne!(after[0], before[0]);
    assert_eq!(after[1], before[1]);
    let (compiled, _, unedited) = compile();
    assert!(compiled.is_empty());
    assert_eq!(unedited, outputs);
}

/// The Rust of a `[Host]` constant holds its exact value, and a program runs none of the code of
/// sources that its Rust no longer agrees with.
#[test]
fn an_edited_host_constant_takes_a_rebuild() {
    let consts = |limit: u32, step: f32| {
        format!(
            "[Host] public static const uint LIMIT = {limit};\n[Host] public static const float STEP = {step:?};\n"
        )
    };
    let kernel = format!(
        "import orr_shaders.abi;\n#include \"limit.h\"\n{}",
        kernel("root.out[id.x] = float4(LIMIT * STEP);")
    );
    let dir = fixture(
        "host-edit",
        &[
            ("src/a.slang", kernel.as_str()),
            ("src/b.slang", kernel.as_str()),
            ("src/limit.h", consts(7, 0.1).as_str()),
        ],
    );
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(
        rust.contains("const LIMIT: u32 = 7;") && rust.contains("const STEP: f32 = 0.1;"),
        "{rust}"
    );
    for name in ["a", "b"] {
        code(&out, name, PLAIN);
    }
    for (limit, step) in [(8, 0.1), (7, 0.2)] {
        fs::write(dir.join("src/limit.h"), consts(limit, step)).unwrap();
        for name in ["a", "b"] {
            let e = code_error(&out, name, PLAIN);
            assert!(e.contains("rebuild"), "{e}");
        }
    }
}

/// Slang looks for what a module imports beside the path it was imported by, of which one directory
/// may have several.
#[test]
fn a_directory_under_two_prefixes_is_read_again_only_after_an_edit() {
    let source = |value: &str| {
        let body = format!("root.out[id.x] = height() * share() * {value};");
        format!("import land.land;\nimport site.site;\n{}", kernel(&body))
    };
    let (a, b) = (source("1"), source("2"));
    let site = "import fixture.shared.two;\npublic float share() { return two(); }\n";
    let dir = fixture(
        "two-prefixes",
        &[
            ("src/a.slang", &a),
            ("src/b.slang", &b),
            ("src/shared/one.slang", "public float one() { return 1; }\n"),
            ("src/shared/two.slang", "public float two() { return 2; }\n"),
            (
                "app/land.slang",
                "import fixture.shared.one;\npublic float height() { return one(); }\n",
            ),
            ("app/site.slang", site),
        ],
    );
    let compiled = || {
        let build = build(&dir)
            .include_as("land", dir.join("app"))
            .include_as("site", dir.join("app"));
        build.compile().unwrap_or_else(|e| panic!("{e}")).compiled
    };
    assert_eq!(compiled(), ["a", "b"]);
    assert!(compiled().is_empty());
    fs::write(dir.join("src/a.slang"), source("3")).unwrap();
    assert_eq!(compiled(), ["a"]);
    fs::write(dir.join("app/site.slang"), site.replace("two();", "3;")).unwrap();
    assert_eq!(compiled(), ["a", "b"]);
}

/// Every file under `dir`.
fn entries(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    for e in fs::read_dir(dir).unwrap() {
        let path = e.unwrap().path();
        if path.is_dir() {
            out.extend(entries(&path));
        } else {
            out.push(path);
        }
    }
    out
}

#[test]
fn pointing_a_prefix_at_another_directory_recompiles() {
    let src = format!(
        "import dep.common;\n{}",
        kernel("root.out[id.x] = float4(scale());")
    );
    let dir = fixture(
        "moved-prefix",
        &[
            ("src/a.slang", &src),
            ("one/common.slang", "public float scale() { return 1; }\n"),
            ("two/common.slang", "public float scale() { return 2; }\n"),
        ],
    );
    let compiled = |root: &str| {
        build(&dir)
            .include_as("dep", dir.join(root))
            .compile()
            .unwrap_or_else(|e| panic!("{e}"))
            .compiled
    };
    assert_eq!(compiled("one"), ["a"]);
    assert!(compiled("one").is_empty());
    assert_eq!(compiled("two"), ["a"]);
}

#[test]
fn a_prefix_imports_its_lib_slang_and_no_name_reaches_it_as_a_module() {
    let built = |name: &str, import: &str| {
        let src = format!("{import}\n{}", kernel("root.out[id.x] = float4(scale());"));
        let dir = fixture(
            name,
            &[
                ("src/a.slang", &src),
                (
                    "dep/lib.slang",
                    "module dep;\n__exported import dep.common;\n",
                ),
                ("dep/common.slang", "public float scale() { return 2; }\n"),
            ],
        );
        build(&dir).include_as("dep", dir.join("dep")).compile()
    };
    let out = built("lib-root", "import dep;").unwrap_or_else(|e| panic!("{e}"));
    code(&out, "a", PLAIN);
    match built("lib-by-name", "import dep.lib;") {
        Ok(out) => panic!("dep.lib loaded: {}", code_error(&out, "a", PLAIN)),
        Err(e) => assert!(e.to_string().contains("dep.lib"), "{e}"),
    }
}

#[test]
fn spirv_validation_runs_in_process() {
    let src = kernel(
        "float a = root.count; float b = a; float r = spirv_asm { result:$$float = OpIAdd $a $b }; root.out[id.x] = r;",
    );
    let dir = fixture("validation", &[("src/k.slang", &src)]);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let message = code_error(&out, "k", PLAIN);
    assert!(
        message.contains("Validation of generated SPIR-V failed"),
        "{message}"
    );
}

/// A root held in the push data is reflected like a bound one.
#[test]
fn an_inline_root_generates_its_rust_type() {
    let src = "struct Root { float4* out; uint count; uint pad; float4 rows[2]; }\n\
        #include \"orr_root.h\"\nORR_ROOT_INLINE(Root);\n\
        [shader(\"compute\")] [numthreads(1, 1, 1)] void main() { root.out[root.count] = root.rows[1]; }\n";
    let dir = fixture("inline-root", &[("src/k.slang", src)]);
    build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(rust.contains("pub struct Root"), "{rust}");
    assert!(rust.contains("pub rows: [[f32; 4]; 2]"), "{rust}");
}

#[test]
fn metal_check_compares_layouts_and_finds_invalid_msl() {
    // Gap-free under C layout, but Metal puts `v` at its native alignment, 16.
    let src = "struct P { float3 a; uint b; float3x4 m; uint16_t h; uint16_t h2; float2 c; }\n\
        struct Root { uint64_t addr; float4 v; P* p; uint2 u2; uint _pad0; uint _pad1; }\n\
        [[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(64, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {\n\
        P x = root.p[id.x]; x.a += root.v.xyz; x.b += uint(root.addr) + root.u2.x; x.h += 1; root.p[id.x + 1] = x; }\n";
    let dir = fixture("metal-layout", &[("src/k.slang", src)]);
    assert_eq!(lints(build(&dir).compile()), [Lint::RootLayout; 2]);
    let out = build(&dir)
        .allow(Lint::RootLayout)
        .metal_check(true)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let message = code_error(&out, "k", PLAIN);
    assert!(
        message.contains("struct Root field v is at offset 16 on Metal, 8 in SPIR-V [Metal]"),
        "{message}"
    );
    assert!(!message.contains(" [RootLayout]"), "{message}");

    // A 64-bit max outside orr_shaders.atomic lowers to a fetch atomic Metal does not have.
    let src = "import orr_shaders.atomic;\n\
        struct Root { uint64_t* v; uint n; uint pad; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {\n\
        atomic_max_u64(root.v + id.x, id.x); InterlockedMax(root.v[id.x + 1], 1ull); }\n";
    let dir = fixture("metal-atomic", &[("src/k.slang", src)]);
    let out = build(&dir)
        .metal_check(true)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let message = code_error(&out, "k", PLAIN);
    assert_eq!(message.matches(" [Metal]").count(), 1, "{message}");
    assert!(message.contains("64-bit fetch atomic"), "{message}");
}

#[test]
fn entry_points_are_named_for_their_module() {
    const OP_ENTRY_POINT: u32 = 15;
    let two = format!(
        "{ROOT}[shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {{ root.out[id.x] = 1; }}\n\
         [shader(\"compute\")] [numthreads(32, 1, 1)] void clear(uint3 id: SV_DispatchThreadID) {{ root.out[id.x] = 0; }}\n"
    );
    let dir = fixture(
        "entry-names",
        &[
            ("src/a.slang", &kernel("root.out[id.x] = 2;")),
            ("src/sub/b.slang", &two),
        ],
    );
    let out = build(&dir)
        .metal_check(true)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let entries = |code: &Code| {
        let mut names: Vec<String> = instructions(&code.spirv)
            .into_iter()
            .filter(|(op, _)| *op == OP_ENTRY_POINT)
            .map(|(_, a)| literal(&a[2..]))
            .collect();
        names.sort();
        names
    };
    assert_eq!(entries(&code(&out, "a", PLAIN)), ["fixture.a"]);
    let b = code(&out, "sub/b", PLAIN);
    assert_eq!(entries(&b), ["fixture.sub.b", "fixture.sub.b.clear"]);
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(
        rust.contains("name: c\"clear\", spirv_name: c\"fixture.sub.b.clear\""),
        "{rust}"
    );
    assert_eq!(b.metal_name(c"main"), Some("fixture_sub_b"));
    assert_eq!(b.metal_name(c"clear"), Some("fixture_sub_b_clear"));
}

/// Instructions of a SPIR-V module as (opcode, operands).
fn instructions(words: &[u32]) -> Vec<(u32, &[u32])> {
    let mut out = Vec::new();
    let mut at = 5;
    while let Some(&first) = words.get(at) {
        let count = (first >> 16) as usize;
        out.push((first & 0xffff, &words[at + 1..at + count]));
        at += count;
    }
    out
}

#[test]
#[allow(clippy::print_stderr)]
fn omm_builds_declare_the_mode_on_the_entries_that_reach_a_ray_query() {
    const OP_ENTRY_POINT: u32 = 15;
    const OP_CAPABILITY: u32 = 17;
    const OP_EXECUTION_MODE_ID: u32 = 331;
    const OMM: u32 = 5381;
    const OMM_MODE: u32 = 6032;
    const OMM_MODE_ID: u32 = 6031;
    let src = "#include \"orr_root.h\"\nimport orr_shaders.abi;\nimport orr_shaders.pipeline;\nimport orr_shaders.trace;\n\
            struct Root { uint* out; Tlas scene; }\nORR_ROOT_INLINE(Root);\n\
            void body(uint2 i) {\n\
            RayDesc r; r.Origin = float3(i, 0); r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 1;\n\
            Hit h = trace_closest(opaque_clusters(root.scene), r, MASK_OPAQUE, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, AcceptAll());\n\
            root.out[i.x] = h.hit ? h.instance_index : 0; }\n\
            [shader(\"raygeneration\")] void main_rays() { body(launch_index().xy); }\n\
            [shader(\"compute\")] [numthreads(8, 4, 1)] void main_compute(uint3 id: SV_DispatchThreadID) { body(id.xy); }\n\
            [shader(\"compute\")] [numthreads(8, 4, 1)] void main_clear(uint3 id: SV_DispatchThreadID) { root.out[id.x] = 0; }\n";
    let dir = fixture("omm", &[("src/k.slang", src)]);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    // Compiles the module with or without micromaps and keeps it as `k.<on>.spv`.
    let omm_build = |on: bool| {
        let code = code(
            &out,
            "k",
            Variant {
                micromaps: on,
                ..PLAIN
            },
        );
        assert_eq!(code.omm, on);
        let kept = dir.join(format!("out/k.{on}.spv"));
        fs::write(&kept, bytemuck::cast_slice::<u32, u8>(&code.spirv)).unwrap();
        (kept, code.spirv)
    };
    let capabilities = |words: &[u32]| -> Vec<u32> {
        instructions(words)
            .into_iter()
            .filter(|(op, _)| *op == OP_CAPABILITY)
            .map(|(_, a)| a[0])
            .collect()
    };
    // The names of the entry points with the mode.
    let modes = |words: &[u32]| -> Vec<String> {
        let all = instructions(words);
        let marked: Vec<u32> = all
            .iter()
            .filter(|(op, a)| *op == OP_EXECUTION_MODE_ID && a[1] == OMM_MODE_ID)
            .map(|(_, a)| a[0])
            .collect();
        let mut names: Vec<String> = all
            .iter()
            .filter(|(op, a)| *op == OP_ENTRY_POINT && marked.contains(&a[1]))
            .map(|(_, a)| literal(&a[2..]))
            .collect();
        names.sort();
        assert_eq!(names.len(), marked.len(), "one mode per entry");
        names
    };
    let (on, words) = omm_build(true);
    assert!(capabilities(&words).contains(&OMM) && capabilities(&words).contains(&OMM_MODE));
    assert_eq!(
        modes(&words),
        ["fixture.k.main_compute", "fixture.k.main_rays"]
    );
    let (off, words) = omm_build(false);
    assert!(!capabilities(&words).contains(&OMM) && !capabilities(&words).contains(&OMM_MODE));
    assert!(modes(&words).is_empty());

    // Only SPIRV-Tools v2026.4 or newer knows the mode (Vulkan SDK 1.4.363): ORR_SPIRV_TOOLS
    // names the directory holding that spirv-val.
    let Some(tools) = std::env::var_os("ORR_SPIRV_TOOLS") else {
        eprintln!("ORR_SPIRV_TOOLS unset; spirv-val not run");
        return;
    };
    let val = Path::new(&tools).join(format!("spirv-val{}", std::env::consts::EXE_SUFFIX));
    for (spv, what) in [(on, "with micromaps"), (off, "without micromaps")] {
        let out = Command::new(&val)
            .args([
                "--target-env",
                "vulkan1.4",
                "--uniform-buffer-standard-layout",
            ])
            .arg(&spv)
            .output()
            .unwrap_or_else(|e| panic!("{}: {e}", val.display()));
        assert!(
            out.status.success(),
            "spirv-val rejected the module built {what}:\n{}{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// The surface interfaces in the shape the build's switch calls.
const SURFACE: &str = "module surface;\n\
    public struct SurfaceInput { uint surface; float x; }\n\
    public uint surface_id(SurfaceInput i) { return i.surface; }\n\
    public struct GSurface { float4 albedo; }\n\
    public struct PlainSurface { float4 albedo; }\n\
    public struct TransmissionLobe { float weight; }\n\
    public struct SubsurfaceLobe { float weight; }\n\
    public struct CoatLobe { float weight; }\n\
    public struct FuzzLobe { float weight; }\n\
    public struct ThinFilmLobe { float weight; }\n\
    public struct EmissionLobe { float weight; }\n\
    public struct AnisotropyLobe { float weight; }\n\
    public interface ISurface {\n\
        static bool surface(SurfaceInput i, out PlainSurface s, out float d) { s = PlainSurface(); d = 0; return false; }\n\
        static void pick(inout SurfaceInput i, inout float4 own, bool report) {}\n\
        static void adjust(SurfaceInput i, inout PlainSurface s, inout float d) {}\n\
        static bool coverage(SurfaceInput i, out float c) { c = 0; return false; }\n\
        static void feedback(SurfaceInput i) {}\n\
        static void coverage_feedback(SurfaceInput i) {}\n\
        static uint coverage_reads(SurfaceInput i) { return 0; }\n\
        static void transmission(SurfaceInput i, PlainSurface s, inout TransmissionLobe lobe) {}\n\
        static void subsurface(SurfaceInput i, PlainSurface s, inout SubsurfaceLobe lobe) {}\n\
        static void coat(SurfaceInput i, PlainSurface s, inout CoatLobe lobe) {}\n\
        static void fuzz(SurfaceInput i, PlainSurface s, inout FuzzLobe lobe) {}\n\
        static void thin_film(SurfaceInput i, PlainSurface s, inout ThinFilmLobe lobe) {}\n\
        static void emission(SurfaceInput i, PlainSurface s, inout EmissionLobe lobe) {}\n\
        static void anisotropy(SurfaceInput i, PlainSurface s, inout AnisotropyLobe lobe) {}\n\
        static void other_side() {}\n\
    }\n\
    public struct NoSurface : ISurface {}\n\
    public interface ISurfaces {\n\
        static GSurface surface(SurfaceInput i, out float d, bool report);\n\
        static float coverage(SurfaceInput i, bool presence, bool report);\n\
    }\n\
    public struct Surfaces<L : ISurface, E : ISurface> : ISurfaces {\n\
        static GSurface surface(SurfaceInput i, out float d, bool report) {\n\
            PlainSurface s;\n\
            if (!L.surface(i, s, d)) { d = 0; s = { float4(0) }; L.adjust(i, s, d); }\n\
            GSurface g = { s.albedo };\n\
            return g;\n\
        }\n\
        static float coverage(SurfaceInput i, bool presence, bool report) {\n\
            float c;\n\
            if (presence || !L.coverage(i, c)) c = 1;\n\
            return c;\n\
        }\n\
    }\n\
    public typealias StandardSurface = Surfaces<NoSurface, NoSurface>;\n";

/// A kernel that shades with what is linked to `SURFACE`'s point.
fn surface_kernel() -> String {
    format!(
        "import orr_scene.surface;\nextern struct Surface : ISurfaces = StandardSurface;\n{}",
        kernel(
            "SurfaceInput i = { root.count, 1.0 }; float d; root.out[id.x] = Surface.surface(i, d, false).albedo * Surface.coverage(i, false, false) + d;"
        )
    )
}

/// A consumer surface returning `value`.
fn consumer_surface(ty: &str, value: &str) -> String {
    format!(
        "import orr_scene.surface;\npublic struct {ty} : ISurface {{ override static bool surface(SurfaceInput i, out PlainSurface s, out float d) {{ d = 0; s = {{ float4({value}) }}; return true; }} }}\n"
    )
}

const MEDIA: &str = "module media;\n\
    public interface IMedium { static float density(uint64_t data); }\n\
    public struct NoMedium : IMedium { static float density(uint64_t data) { return 0; } }\n";

/// A renderer root with a surface kernel, a medium kernel and one that links nothing, built
/// once; returns the fixture and the renderer's output.
fn link_fixture(name: &str) -> (PathBuf, Output) {
    let medium_kernel = format!(
        "import orr_lighting.media;\nextern struct Medium : IMedium = NoMedium;\n{}",
        kernel("root.out[id.x] = Medium.density(0);")
    );
    let dir = fixture(
        name,
        &[
            ("src/orr_scene/surface.slang", SURFACE),
            ("src/orr_lighting/media.slang", MEDIA),
            ("src/resolve.slang", &surface_kernel()),
            ("src/fog.slang", &medium_kernel),
            ("src/plain.slang", &kernel("root.out[id.x] = 1;")),
            (
                "consumer/ground.slang",
                &consumer_surface("Ground", "i.x * 2"),
            ),
            ("consumer/grass.slang", &consumer_surface("Grass", "3")),
            (
                "consumer/air.slang",
                "import orr_lighting.media;\npublic struct Air : IMedium { static float density(uint64_t data) { return 0.5; } }\n",
            ),
        ],
    );
    let renderer = build(&dir)
        .include(dir.join("src"))
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    (dir, renderer)
}

/// A build that links into `renderer`'s kernels, with the fixture's `consumer/` modules
/// imported as `consumer.<name>`.
fn consumer(dir: &Path, renderer: &Output) -> Build {
    Build::new()
        .roots(&renderer.shader_dirs)
        .include_as("consumer", dir.join("consumer"))
        .link_points(&renderer.link_points.display().to_string())
        .metal_check(false)
        .out_dir(dir.join("consumer-out"))
}

#[test]
fn editing_a_linked_module_recompiles_only_the_kernels_it_links_into() {
    let (dir, renderer) = link_fixture("link-incremental");
    let compiled = |extra: bool| {
        let b = consumer(&dir, &renderer)
            .link(LinkPoint::Surface, "ground", "consumer.ground", "Ground")
            .link(LinkPoint::Medium, "air", "consumer.air", "Air");
        let b = if extra {
            b.link(LinkPoint::Surface, "grass", "consumer.grass", "Grass")
        } else {
            b
        };
        b.compile().unwrap_or_else(|e| panic!("{e}")).compiled
    };
    assert_eq!(
        compiled(false),
        ["linked/fixture.fog", "linked/fixture.resolve"]
    );
    assert!(compiled(false).is_empty());
    let ground = dir.join("consumer/ground.slang");
    fs::write(&ground, consumer_surface("Ground", "i.x * 4")).unwrap();
    assert_eq!(compiled(false), ["linked/fixture.resolve"]);
    assert_eq!(compiled(true), ["linked/fixture.resolve"]);
}

/// A point that a module declares is one of every kernel that reads the module, the linking build's
/// own among them, of every kernel that a linked type which reads it is linked into, and of one
/// that reads it on one target alone.
#[test]
fn a_point_that_a_module_declares_is_linked_into_every_kernel_that_reads_it() {
    let point = |module: &str, interface: &str, slot: &str| {
        format!(
            "module {module};\n\
             public interface {interface} {{ static float height(); }}\n\
             public struct Level : {interface} {{ static float height() {{ return 3; }} }}\n\
             public extern struct {slot} : {interface} = Level;\n"
        )
    };
    let dir = fixture(
        "link-library",
        &[
            ("src/orr_scene/surface.slang", SURFACE),
            (
                "src/orr_terrain/grass/inputs.slang",
                &point("inputs", "ISite", "Site"),
            ),
            (
                "src/orr_terrain/ground/land_inputs.slang",
                &point("land_inputs", "ILand", "Land"),
            ),
            (
                "src/blades.slang",
                "module blades;\nimport orr_terrain.grass.inputs;\n\
                 public float root_height() { return Site.height(); }\n",
            ),
            (
                "src/grass.slang",
                &format!(
                    "import fixture.blades;\n{}",
                    kernel("root.out[id.x] = root_height();")
                ),
            ),
            ("src/resolve.slang", &surface_kernel()),
            ("src/plain.slang", &kernel("root.out[id.x] = 1;")),
            (
                "src/lib/tint.slang",
                "module tint;\npublic float tint() { return 1; }\n",
            ),
            (
                "src/lib/tint.metal.slang",
                "module tint;\nimport orr_terrain.ground.land_inputs;\n\
                 public float tint() { return Land.height(); }\n",
            ),
            (
                "src/tinted.slang",
                &format!(
                    "import fixture.lib.tint;\n{}",
                    kernel("root.out[id.x] = tint();")
                ),
            ),
            (
                "app/place.slang",
                &format!(
                    "import fixture.blades;\n{}",
                    kernel("root.out[id.x] = root_height();")
                ),
            ),
            (
                "consumer/land.slang",
                "import orr_terrain.ground.land_inputs;\n\
                 public struct Hills : ILand { static float height() { return 7; } }\n",
            ),
            (
                "consumer/site.slang",
                "import orr_terrain.grass.inputs;\nimport orr_terrain.ground.land_inputs;\n\
                 public struct Meadow : ISite { static float height() { return Land.height(); } }\n",
            ),
            (
                "consumer/turf.slang",
                &format!(
                    "import fixture.blades;\n{}",
                    consumer_surface("Turf", "root_height()")
                ),
            ),
        ],
    );
    let renderer = build(&dir)
        .include(dir.join("src"))
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let reads = |code: &Code, height: f32| code.spirv.contains(&height.to_bits());
    let own = code(&renderer, "grass", PLAIN);
    assert!(reads(&own, 3.0) && !reads(&own, 7.0));

    let built = consumer(&dir, &renderer)
        .kernels(dir.join("app"))
        .prefix("app")
        .link(LinkPoint::Site, "meadow", "consumer.site", "Meadow")
        .link(LinkPoint::Land, "hills", "consumer.land", "Hills")
        .link(LinkPoint::Surface, "turf", "consumer.turf", "Turf")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(
        built.compiled,
        [
            "place",
            "linked/fixture.grass",
            "linked/app.place",
            "linked/fixture.resolve",
            "linked/fixture.tinted"
        ]
    );
    for name in ["app.place", "fixture.grass", "fixture.resolve"] {
        let linked = code_of(&built, name, true, PLAIN);
        assert!(reads(&linked, 7.0) && !reads(&linked, 3.0), "{name}");
    }
    // A program without a kernel store compiles a kernel and its linked form in one session.
    let manifest = Manifest::read(&built.manifest).unwrap_or_else(|e| panic!("{e}"));
    for module in manifest.modules() {
        let compiled = manifest.compile(module, PLAIN);
        assert!(compiled.is_ok(), "{}: {:?}", module.name(), compiled.err());
    }
}

#[test]
fn link_calls_are_checked() {
    let (dir, renderer) = link_fixture("link-errors");
    let message = |b: Build| match b.compile() {
        Err(Error::Link { message }) => message,
        other => panic!("expected a link error, got {other:?}"),
    };
    let link = |point, name, module, ty| consumer(&dir, &renderer).link(point, name, module, ty);
    let twice = link(LinkPoint::Medium, "air", "consumer.air", "Air");
    let twice = twice.link(LinkPoint::Medium, "fog", "consumer.air", "Air");
    assert!(message(twice).contains("at most 1"));
    let undeclared = link(LinkPoint::Environment, "sky", "consumer.air", "Air");
    assert!(message(undeclared).contains("no kernel"));
    let name = link(LinkPoint::Surface, "Ground", "consumer.ground", "Ground");
    assert!(message(name).contains("lower-case"));
    let path = link(LinkPoint::Surface, "ground", "consumer/ground", "Ground");
    assert!(message(path).contains("not a Slang module name"));
    let missing = link(LinkPoint::Surface, "ground", "consumer.missing", "Ground");
    assert!(message(missing).contains("no shader root"));
    // The switch and the override check read the type in the linked file, so a file that does
    // not declare it would link it with nothing declared.
    let elsewhere = link(LinkPoint::Surface, "ground", "consumer.air", "Ground");
    assert!(message(elsewhere).contains("does not declare struct Ground"));
    // A method named as an optional one of the interface but declared otherwise overrides
    // nothing, so the switch would call the interface's default in its place.
    let stale = dir.join("consumer/stale.slang");
    fs::write(
        &stale,
        "import orr_scene.surface;\npublic struct Stale : ISurface { static GSurface surface(SurfaceInput i, out float d) { d = 0; return { float4(1) }; } }\n",
    )
    .unwrap();
    let stale = link(LinkPoint::Surface, "stale", "consumer.stale", "Stale");
    let stale = message(stale);
    assert!(
        stale.contains("Stale.surface is `GSurface surface(SurfaceInput, out float)`"),
        "{stale}"
    );
}

#[test]
fn cooperative_vectors_stay_out_of_records() {
    // SPIR-V allows cooperative vectors only in function and private storage, so a root or
    // record holding one, directly or through a pointer, fails validation; weights go
    // behind an address instead.
    let cases = [
        (
            "struct W { CoopVec<half, 16> v; float s; }\nstruct Root { W* w; float* out; }\n",
            "root.out[id.x] = float(root.w[id.x].v[3]) * root.w[id.x].s;",
        ),
        (
            "struct Root { CoopVec<float, 4>* p; float* out; }\n",
            "root.out[id.x] = root.p[id.x][1];",
        ),
    ];
    for (i, (types, body)) in cases.into_iter().enumerate() {
        let src = format!(
            "{types}[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {{ {body} }}\n"
        );
        let dir = fixture(&format!("coopvec-{i}"), &[("src/k.slang", &src)]);
        let out = build(&dir)
            .allow(Lint::CoopVec)
            .compile()
            .unwrap_or_else(|e| panic!("{e}"));
        let message = code_error(&out, "k", PLAIN);
        assert!(
            message.contains("Validation of generated SPIR-V failed"),
            "{message}"
        );
    }
}

const OP_STRING: u32 = 7;
const OP_EXT_INST_IMPORT: u32 = 11;
const OP_EXT_INST: u32 = 12;

/// The SPIR-V literal string in `words`, up to its nul.
fn literal(words: &[u32]) -> String {
    let bytes: &[u8] = bytemuck::cast_slice(words);
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// The `NonSemantic.Shader.DebugInfo.100` instruction numbers a module uses.
fn debug_instructions(words: &[u32]) -> Vec<u32> {
    let ops = instructions(words);
    let Some(set) = ops.iter().find_map(|(op, a)| {
        (*op == OP_EXT_INST_IMPORT && literal(&a[1..]) == "NonSemantic.Shader.DebugInfo.100")
            .then_some(a[0])
    }) else {
        return Vec::new();
    };
    ops.iter()
        .filter(|(op, a)| *op == OP_EXT_INST && a[2] == set)
        .map(|(_, a)| a[3])
        .collect()
}

#[test]
fn separate_debug_info_strips_the_module_into_a_sidecar() {
    const DEBUG_SOURCE: u32 = 35;
    const DEBUG_LINE: u32 = 103;
    const DEBUG_BUILD_IDENTIFIER: u32 = 105;
    // An import, and an array in a pointee, which the model knows by its SPIR-V wrapper struct's
    // name. `t` is loaded only for its debug value, since `first` gets its heap index; spirv-opt
    // deletes that load and gives the debug value an `OpUndef` image, which the build must drop
    // for the module to validate.
    let src = "import orr_shaders.debug;\nimport orr_shaders.abi;\n#include \"orr_debug.h\"\n\
        struct Rec { uint3 a[2]; uint b; }\n\
        struct Root { Rec* recs; uint count; TextureIndex tex; }\n\
        float first(Texture2D<float4> t) { return t.Load(int3(0)).x; }\n\
        [[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)]\n\
        void main(uint3 id: SV_DispatchThreadID) {\n\
            orr_assert(id.x < root.count, \"past the end\");\n\
            root.recs[id.x].b = root.recs[id.x].a[1].y;\n\
            if (id.x > 0) {\n\
                Texture2D<float4> t = root.tex.get<Texture2D<float4>>();\n\
                root.recs[id.x].b += uint(first(t));\n\
            }\n\
        }\n";
    let dir = fixture("separate_debug", &[("src/k.slang", src)]);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let separate = code(
        &out,
        "k",
        Variant {
            asserts: true,
            debug: DebugInfo::Separate,
            ..PLAIN
        },
    );
    let stripped = &separate.spirv;
    let kept = debug_instructions(stripped);
    let debug = debug_instructions(&separate.debug);
    assert!(kept.contains(&DEBUG_BUILD_IDENTIFIER), "{kept:?}");
    assert!(!kept.contains(&DEBUG_SOURCE) && !kept.contains(&DEBUG_LINE));
    assert!(debug.contains(&DEBUG_SOURCE) && debug.contains(&DEBUG_LINE));
    // The assert's printf format stays in the stripped module.
    let strings: Vec<String> = instructions(stripped)
        .into_iter()
        .filter(|(op, _)| *op == OP_STRING)
        .map(|(_, a)| literal(&a[1..]))
        .collect();
    assert!(
        strings.iter().any(|s| s.ends_with(": past the end")),
        "{strings:?}"
    );

    let embedded = code(
        &out,
        "k",
        Variant {
            debug: DebugInfo::Embedded,
            ..PLAIN
        },
    );
    assert!(debug_instructions(&embedded.spirv).contains(&DEBUG_LINE));
    assert!(embedded.debug.is_empty());
}

#[test]
fn orr_assert_aborts_with_its_location_only_when_asserts_are_linked() {
    const OP_CONSTANT: u32 = 43;
    const OP_CONSTANT_COMPOSITE: u32 = 44;
    const OP_ABORT: u32 = 5121;
    let src = format!(
        "import orr_shaders.debug;\n#include \"orr_debug.h\"\n{}",
        kernel(
            "orr_assert(id.x < root.count, \"thread %u past %u\", id.x, root.count);\n root.out[id.x] = float4(id.x);"
        )
    );
    let dir = fixture("asserts", &[("src/k.slang", &src)]);
    let imports = |words: &[u32]| -> Vec<String> {
        instructions(words)
            .into_iter()
            .filter(|(op, _)| *op == OP_EXT_INST_IMPORT)
            .map(|(_, a)| literal(&a[1..]))
            .collect()
    };

    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let off = code(&out, "k", PLAIN).spirv;
    assert!(!instructions(&off).iter().any(|(op, _)| *op == OP_ABORT));
    assert!(!imports(&off).iter().any(|i| i == "NonSemantic.DebugPrintf"));

    let on = code(
        &out,
        "k",
        Variant {
            asserts: true,
            ..PLAIN
        },
    )
    .spirv;
    assert!(imports(&on).iter().any(|i| i == "NonSemantic.DebugPrintf"));
    // The abort's message: a struct holding the text as a uint array.
    let ops = instructions(&on);
    let value = |id: u32| {
        ops.iter()
            .find(|(op, a)| matches!(*op, OP_CONSTANT | OP_CONSTANT_COMPOSITE) && a[1] == id)
            .map(|(_, a)| &a[2..])
            .unwrap()
    };
    let (_, message) = ops.iter().find(|(op, _)| *op == OP_ABORT).unwrap();
    let fields = value(message[1]);
    let text: Vec<u32> = value(fields[0]).iter().map(|&id| value(id)[0]).collect();
    let text = literal(&text);
    // The location is the kernel's virtual path, under its root's prefix, and no machine's.
    assert_eq!(text, "/fixture/k.slang:6: thread %u past %u");
}

/// `bazelisk test //crates/orr_shaders:build_slow_test` runs these.
mod slow {
    use super::*;

    /// The Metal form of each ray tracing entry says what it runs: the callable records of the indices
    /// written as literals, or any; traces; and closest-hit and miss stages.
    #[test]
    #[ignore = "slow"]
    fn metal_stages_record_the_stages_they_run() {
        let src = "#include \"orr_root.h\"\nimport orr_shaders.abi;\nimport orr_shaders.pipeline;\n\
            struct Root { uint* out; Tlas scene; uint pick; uint pad0; uint pad1; uint pad2; }\nORR_ROOT_INLINE(Root);\n\
            RayDesc ray() { RayDesc r; r.Origin = 0; r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 1; return r; }\n\
            void twice(inout Payload p) { call(9, p); call(5, p); }\n\
            [shader(\"callable\")] void leaf(inout Payload p) { p.words.x = 1; }\n\
            [shader(\"closesthit\")] void hit(inout Payload p, TriangleAttributes a) { call(5, p); twice(p); }\n\
            [shader(\"miss\")] void gone(inout Payload p) { trace(root.scene, 0, 0xff, 0, 1, 0, ray(), p); call(root.pick, p); }\n\
            [shader(\"anyhit\")] void cover(inout Payload p, TriangleAttributes a) { p.words.y = 1; }\n\
            [shader(\"raygeneration\")] void main() {\n\
            Payload p; p.words = 0; Traced found = trace_hit(root.scene, 0, 0xff, 0, 1, 0, ray(), p);\n\
            if (UNIFORM_REORDER) reorder_invoke(found, p);\n\
            root.out[0] = p.words.x; }\n\
            [shader(\"raygeneration\")] void later() { Payload p; p.words = 0; if (UNIFORM_REORDER) call(3, p); root.out[0] = p.words.x; }\n";
        let dir = fixture("stage-calls", &[("src/k.slang", src)]);
        let out = build(&dir)
            .metal_check(true)
            .compile()
            .unwrap_or_else(|e| panic!("{e}"));
        let code = code(&out, "k", PLAIN);
        let calls = |callables: Option<&[u32]>, traces, invokes| StageCalls {
            callables: callables.map(Vec::from),
            traces,
            invokes,
        };
        let got: Vec<_> = code.stage_calls.iter().map(|(k, v)| (&**k, v)).collect();
        assert_eq!(
            got,
            [
                ("cover", &calls(Some(&[]), false, false)),
                ("gone", &calls(None, true, true)),
                ("hit", &calls(Some(&[5, 9]), false, false)),
                ("later", &calls(Some(&[3]), false, false)),
                ("leaf", &calls(Some(&[]), false, false)),
                ("main", &calls(Some(&[]), true, true)),
            ]
        );
    }
}
