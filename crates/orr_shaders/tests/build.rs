use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use orr_shaders::build::{Build, DebugInfo, Error, LinkPoint, Lint, Output};

/// Writes `files` under a fresh directory named for the test and returns it.
fn fixture(name: &str, files: &[(&str, &str)]) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join("build")
        .join(name);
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
        .unwrap_or_else(|e| panic!("{e}"))
        .kernels(dir.join("src"))
        .prefix("fixture")
        .metal_check(false)
        .out_dir(dir.join("out"))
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
        struct Root { Rec* recs; uint64_t* vbuf; float4x4 m; uint4 v; uint count; uint pad0; uint pad1; uint pad2; }\n\
        [[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)]\n\
        void main(uint3 id: SV_DispatchThreadID) {\n\
            Rec r = root.recs[id.x];\n\
            InterlockedMax(root.vbuf[id.x], r.key);\n\
            root.recs[id.x].p = mul(root.m, float4(r.p, float(root.v.x + STEPS))).xyz;\n\
        }\n";
    let dir = fixture("clean", &[("src/k.slang", src)]);
    let out = build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    assert_eq!(out.compiled, ["k"]);
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(
        rust.contains("pub recs: ::orr_shaders::abi::GpuPtr<Rec>"),
        "{rust}"
    );
}

#[test]
fn every_lint_has_a_failing_fixture() {
    let rec_root = |rec: &str| {
        format!(
            "struct Rec {{ {rec} }}\nstruct Root {{ Rec* r; uint count; uint pad; }}\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {{ root.r[id.x] = root.r[id.x + 1]; }}\n"
        )
    };
    let cases: Vec<(Lint, String)> = vec![
        (
            Lint::SingleRoot,
            format!("RWStructuredBuffer<uint> extra;\n{}", kernel("extra[id.x] = root.count;")),
        ),
        (
            Lint::RootLayout,
            "struct Root { float* out; float3 v; uint n; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(1, 1, 1)] void main() { root.out[0] = root.v.x + root.n; }\n"
                .into(),
        ),
        (
            Lint::InlineRoot,
            "struct Root { float* out; uint n; uint pad; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"raygeneration\")] void main() { root.out[0] = float(root.n); }\n"
                .into(),
        ),
        (Lint::ImplicitPadding, rec_root("uint a; uint64_t b;")),
        (Lint::Bool, rec_root("uint a; bool b;")),
        (
            Lint::SpecIds,
            format!("[SpecializationConstant] const uint N = 4;\n{}", kernel("root.out[id.x] = float4(N);")),
        ),
        (
            Lint::HeapTokens,
            kernel("root.out[id.x] = getDescriptorFromHandle(DescriptorHandle<Texture2D<float4>>(uint2(root.count, 0))).Load(int3(0));"),
        ),
        (
            Lint::RayQuery,
            "struct Root { uint64_t tlas; float4* out; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {\n\
             RayDesc r; r.Origin = float3(id); r.Direction = float3(0, 0, 1); r.TMin = 0; r.TMax = 1;\n\
             RayQuery<RAY_FLAG_FORCE_OPAQUE> q; q.TraceRayInline(RaytracingAccelerationStructure(root.tlas), 0, 0xff, r); q.Proceed();\n\
             root.out[id.x] = float4(q.CommittedRayT()); }\n"
                .into(),
        ),
        (
            Lint::Pipeline,
            format!("{ROOT}[shader(\"raygeneration\")] void main() {{ ReorderThread(DispatchRaysIndex().x, 1); root.out[DispatchRaysIndex().x] = 1; }}\n"),
        ),
        (
            Lint::CoopVec,
            kernel("CoopVec<half, 4> v = CoopVec<half, 4>(half(root.count)); root.out[id.x] = float4(v[0]);"),
        ),
        (
            Lint::PointerStep,
            kernel("float4* p = root.out + id.x + 2 - 1; *p = float4(1.0);"),
        ),
        (
            Lint::Atomic64,
            "struct Root { uint64_t* v; uint n; uint pad; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
             [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) { InterlockedAdd(root.v[id.x], 1ull); }\n"
                .into(),
        ),
    ];
    for (lint, src) in cases {
        let dir = fixture(&format!("lint-{lint}"), &[("src/k.slang", &src)]);
        let found = lints(build(&dir).compile());
        assert!(found.contains(&lint), "{lint}: found {found:?}");
        // Allowing the lint lets the same source through.
        let mut b = build(&dir);
        for l in &found {
            b = b.allow(*l);
        }
        b.compile()
            .unwrap_or_else(|e| panic!("{lint} allowed: {e}"));
    }
}

#[test]
fn import_names_and_struct_ownership_span_roots() {
    let shared = "public struct Shared { public float4 v; }\n";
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
fn spirv_validation_runs_in_process() {
    let src = kernel(
        "float a = root.count; float b = a; float r = spirv_asm { result:$$float = OpIAdd $a $b }; root.out[id.x] = r;",
    );
    let dir = fixture("validation", &[("src/k.slang", &src)]);
    match build(&dir).compile() {
        Err(Error::Compile { diagnostics, .. }) => {
            assert!(
                diagnostics.contains("Validation of generated SPIR-V failed"),
                "{diagnostics}"
            );
        }
        other => panic!("invalid SPIR-V passed: {other:?}"),
    }
}

/// A root held in the push data is reflected like a bound one.
#[test]
fn an_inline_root_generates_its_rust_type() {
    let src = "struct Root { float4* out; uint count; uint pad; }\n\
        #include \"orr_root.h\"\nORR_ROOT_INLINE(Root);\n\
        [shader(\"compute\")] [numthreads(1, 1, 1)] void main() { root.out[root.count] = float4(0.0); }\n";
    let dir = fixture("inline-root", &[("src/k.slang", src)]);
    build(&dir).compile().unwrap_or_else(|e| panic!("{e}"));
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(rust.contains("pub struct Root"), "{rust}");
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
    match build(&dir)
        .allow(Lint::RootLayout)
        .metal_check(true)
        .compile()
    {
        Err(Error::Lints(l)) => {
            assert!(l.iter().all(|l| l.lint == Lint::Metal), "{l:?}");
            assert!(
                l[0].message
                    .contains("struct Root field v is at offset 16 on Metal, 8 in SPIR-V"),
                "{l:?}"
            );
        }
        other => panic!("expected a Metal layout failure, got {other:?}"),
    }

    // A 64-bit max outside orr_shaders.atomic lowers to a fetch atomic Metal does not have.
    let src = "import orr_shaders.atomic;\n\
        struct Root { uint64_t* v; uint n; uint pad; }\n[[vk::binding(0, 0)]] ConstantBuffer<Root> root;\n\
        [shader(\"compute\")] [numthreads(32, 1, 1)] void main(uint3 id: SV_DispatchThreadID) {\n\
        atomic_max_u64(root.v + id.x, id.x); InterlockedMax(root.v[id.x + 1], 1ull); }\n";
    let dir = fixture("metal-atomic", &[("src/k.slang", src)]);
    let found = build(&dir).metal_check(true).compile();
    match found {
        Err(Error::Lints(l)) => {
            assert_eq!(l.len(), 1, "{l:?}");
            assert!(l[0].message.contains("64-bit fetch atomic"), "{l:?}");
        }
        other => panic!("expected a Metal failure, got {other:?}"),
    }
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
    build(&dir)
        .metal_check(true)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let entries = |spv: &str| {
        let mut names: Vec<String> = instructions(&read_words(&dir.join("out").join(spv)))
            .into_iter()
            .filter(|(op, _)| *op == OP_ENTRY_POINT)
            .map(|(_, a)| literal(&a[2..]))
            .collect();
        names.sort();
        names
    };
    assert_eq!(entries("a.spv"), ["fixture.a"]);
    assert_eq!(
        entries("sub/b.spv"),
        ["fixture.sub.b", "fixture.sub.b.clear"]
    );
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(
        rust.contains("name: c\"clear\", spirv_name: c\"fixture.sub.b.clear\""),
        "{rust}"
    );
    let msl = fs::read_to_string(dir.join("out/sub/b.metal")).unwrap();
    for function in ["fixture_sub_b(", "fixture_sub_b_clear("] {
        assert!(
            msl.contains(&format!("[[kernel]] void {function}")),
            "{msl}"
        );
    }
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

fn read_words(path: &Path) -> Vec<u32> {
    fs::read(path)
        .unwrap()
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&w| u32::from_le_bytes(w))
        .collect()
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
    // Builds the fixture with or without micromaps and keeps its module as `k.<on>.spv`.
    let omm_build = |on: bool| {
        build(&dir)
            .omm(on)
            .compile()
            .unwrap_or_else(|e| panic!("{e}"));
        let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
        assert!(rust.contains(&format!("omm: {on},")), "{rust}");
        let kept = dir.join(format!("out/k.{on}.spv"));
        fs::copy(dir.join("out/k.spv"), &kept).unwrap();
        kept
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
    let on = omm_build(true);
    let words = read_words(&on);
    assert!(capabilities(&words).contains(&OMM) && capabilities(&words).contains(&OMM_MODE));
    assert_eq!(
        modes(&words),
        ["fixture.k.main_compute", "fixture.k.main_rays"]
    );
    let off = omm_build(false);
    let words = read_words(&off);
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
    public struct SurfaceInput { public uint surface; public float x; }\n\
    public uint surface_id(SurfaceInput i) { return i.surface; }\n\
    public struct GSurface { public float4 albedo; }\n\
    public struct PlainSurface { public float4 albedo; }\n\
    public struct TransmissionLobe { public float weight; }\n\
    public struct SubsurfaceLobe { public float weight; }\n\
    public struct CoatLobe { public float weight; }\n\
    public struct FuzzLobe { public float weight; }\n\
    public struct ThinFilmLobe { public float weight; }\n\
    public struct EmissionLobe { public float weight; }\n\
    public struct AnisotropyLobe { public float weight; }\n\
    public interface ISurface {\n\
        static bool surface(SurfaceInput i, out PlainSurface s, out float d) { s = PlainSurface(); d = 0; return false; }\n\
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
        public static GSurface surface(SurfaceInput i, out float d, bool report) {\n\
            PlainSurface s;\n\
            if (!L.surface(i, s, d)) { d = 0; s = { float4(0) }; L.adjust(i, s, d); }\n\
            GSurface g = { s.albedo };\n\
            return g;\n\
        }\n\
        public static float coverage(SurfaceInput i, bool presence, bool report) {\n\
            float c;\n\
            if (presence || !L.coverage(i, c)) c = 1;\n\
            return c;\n\
        }\n\
    }\n\
    public typealias StandardSurface = Surfaces<NoSurface, NoSurface>;\n";

/// A consumer surface returning `value`.
fn consumer_surface(ty: &str, value: &str) -> String {
    format!(
        "import orr_scene.surface;\npublic struct {ty} : ISurface {{ override static bool surface(SurfaceInput i, out PlainSurface s, out float d) {{ d = 0; s = {{ float4({value}) }}; return true; }} }}\n"
    )
}

const MEDIA: &str = "module media;\n\
    public interface IMedium { static float density(uint64_t data); }\n\
    public struct NoMedium : IMedium { public static float density(uint64_t data) { return 0; } }\n";

/// A renderer root with a surface kernel, a medium kernel and one that links nothing, built
/// once; returns the fixture and the renderer's output.
fn link_fixture(name: &str) -> (PathBuf, Output) {
    let surface_kernel = format!(
        "import orr_scene.surface;\nextern struct Surface : ISurfaces = StandardSurface;\n{}",
        kernel(
            "SurfaceInput i = { root.count, 1.0 }; float d; root.out[id.x] = Surface.surface(i, d, false).albedo * Surface.coverage(i, false, false) + d;"
        )
    );
    let medium_kernel = format!(
        "import orr_lighting.media;\nextern struct Medium : IMedium = NoMedium;\n{}",
        kernel("root.out[id.x] = Medium.density(0);")
    );
    let dir = fixture(
        name,
        &[
            ("src/orr_scene/surface.slang", SURFACE),
            ("src/orr_lighting/media.slang", MEDIA),
            ("src/resolve.slang", &surface_kernel),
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

fn consumer(dir: &Path, renderer: &Output) -> Build {
    Build::new()
        .unwrap_or_else(|e| panic!("{e}"))
        .roots(&renderer.shader_dirs)
        .link_points(&renderer.link_points.display().to_string())
        .metal_check(false)
        .out_dir(dir.join("consumer-out"))
}

#[test]
fn editing_a_linked_module_recompiles_only_the_kernels_it_links_into() {
    let (dir, renderer) = link_fixture("link-incremental");
    let ground = dir.join("consumer/ground.slang");
    let compiled = |extra: bool| {
        let b = consumer(&dir, &renderer)
            .link(LinkPoint::Surface, "ground", &ground, "Ground")
            .link(
                LinkPoint::Medium,
                "air",
                dir.join("consumer/air.slang"),
                "Air",
            );
        let b = if extra {
            b.link(
                LinkPoint::Surface,
                "grass",
                dir.join("consumer/grass.slang"),
                "Grass",
            )
        } else {
            b
        };
        b.compile().unwrap_or_else(|e| panic!("{e}")).compiled
    };
    assert_eq!(compiled(false), ["linked/fog", "linked/resolve"]);
    assert!(compiled(false).is_empty());
    fs::write(&ground, consumer_surface("Ground", "i.x * 4")).unwrap();
    assert_eq!(compiled(false), ["linked/resolve"]);
    assert_eq!(compiled(true), ["linked/resolve"]);
}

#[test]
fn link_calls_are_checked() {
    let (dir, renderer) = link_fixture("link-errors");
    let air = dir.join("consumer/air.slang");
    let ground = dir.join("consumer/ground.slang");
    let message = |b: Build| match b.compile() {
        Err(Error::Link { message }) => message,
        other => panic!("expected a link error, got {other:?}"),
    };
    let twice = consumer(&dir, &renderer)
        .link(LinkPoint::Medium, "air", &air, "Air")
        .link(LinkPoint::Medium, "fog", &air, "Air");
    assert!(message(twice).contains("at most 1"));
    let undeclared = consumer(&dir, &renderer).link(LinkPoint::Environment, "sky", &air, "Air");
    assert!(message(undeclared).contains("no kernel"));
    let name = consumer(&dir, &renderer).link(LinkPoint::Surface, "Ground", &ground, "Ground");
    assert!(message(name).contains("lower-case"));
    // A method named as an optional one of the interface but declared otherwise overrides
    // nothing, so the switch would call the interface's default in its place.
    let stale = dir.join("consumer/stale.slang");
    fs::write(
        &stale,
        "import orr_scene.surface;\npublic struct Stale : ISurface { static GSurface surface(SurfaceInput i, out float d) { d = 0; return { float4(1) }; } }\n",
    )
    .unwrap();
    let stale = consumer(&dir, &renderer).link(LinkPoint::Surface, "stale", &stale, "Stale");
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
        match build(&dir).allow(Lint::CoopVec).compile() {
            Err(Error::Compile { diagnostics, .. }) => assert!(
                diagnostics.contains("Validation of generated SPIR-V failed"),
                "{diagnostics}"
            ),
            other => panic!("a cooperative vector in memory compiled: {other:?}"),
        }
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
    let out = build(&dir)
        .debug_info(DebugInfo::Separate)
        .asserts(true)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let stripped = read_words(&dir.join("out/k.spv"));
    let sidecar = dir.join("out/k.dbg.spv");
    let kept = debug_instructions(&stripped);
    let debug = debug_instructions(&read_words(&sidecar));
    assert!(kept.contains(&DEBUG_BUILD_IDENTIFIER), "{kept:?}");
    assert!(!kept.contains(&DEBUG_SOURCE) && !kept.contains(&DEBUG_LINE));
    assert!(debug.contains(&DEBUG_SOURCE) && debug.contains(&DEBUG_LINE));
    // The assert's printf format stays in the stripped module.
    let strings: Vec<String> = instructions(&stripped)
        .into_iter()
        .filter(|(op, _)| *op == OP_STRING)
        .map(|(_, a)| literal(&a[1..]))
        .collect();
    assert!(
        strings.iter().any(|s| s.ends_with(": past the end")),
        "{strings:?}"
    );

    let manifest: serde_json::Value =
        serde_json::from_str(&fs::read_to_string(&out.manifest).unwrap()).unwrap();
    let listed = manifest["modules"][0]["debug_info"].as_str().unwrap();
    assert_eq!(
        Path::new(listed).canonicalize().unwrap(),
        sidecar.canonicalize().unwrap()
    );
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(rust.contains(&format!("debug_info: {listed:?}")), "{rust}");

    build(&dir)
        .debug_info(DebugInfo::Embedded)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let embedded = debug_instructions(&read_words(&dir.join("out/k.spv")));
    assert!(embedded.contains(&DEBUG_LINE));
    let rust = fs::read_to_string(dir.join("out/orr_shaders.rs")).unwrap();
    assert!(rust.contains("debug_info: \"\""), "{rust}");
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

    build(&dir)
        .asserts(false)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let off = read_words(&dir.join("out/k.spv"));
    assert!(!instructions(&off).iter().any(|(op, _)| *op == OP_ABORT));
    assert!(!imports(&off).iter().any(|i| i == "NonSemantic.DebugPrintf"));

    build(&dir)
        .asserts(true)
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
    let on = read_words(&dir.join("out/k.spv"));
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
    let kernel_path = dir.join("src/k.slang").canonicalize().unwrap();
    let file = text
        .strip_suffix(":6: thread %u past %u")
        .unwrap_or_else(|| panic!("{text}"));
    assert_eq!(Path::new(file).canonicalize().unwrap(), kernel_path);
}
