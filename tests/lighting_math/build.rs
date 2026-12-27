//! Compiles orr_lighting's `bsdf`, with the orr_scene and orr_pack modules it imports, for
//! the CPU through `slang/bsdf_cpu.slang` (array LUTs), and for SPIR-V through
//! `gpu/bsdf_cases.slang` (heap LUTs). The harness's `Inputs` come from openpbr_ref.

use orr_shaders::build::{Build, CpuLibrary};

fn main() {
    CpuLibrary::new()
        .source("slang/bsdf_cpu.slang")
        .dep("orr_lighting")
        .dep("openpbr_ref")
        .include_as("lighting_math", "gpu")
        .define("ORR_OPENPBR_ARRAY_LUTS", "1")
        .define("ORR_SPECTRAL_TABLE", &spectral_table())
        .define("ORR_UNSPECIALIZED", "1")
        .compile("lighting_bsdf")
        .unwrap_or_else(|e| panic!("{e}"));
    Build::new()
        .kernels("gpu")
        .dep("orr_lighting")
        .dep("openpbr_ref")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}

/// The spectral table's texels as Slang `float4`s: `orr_color::d65_rec2020_density` every 5 nm,
/// as orr_lighting's build script writes them.
fn spectral_table() -> String {
    (0..orr_color::CIE_D65.len())
        .map(|i| {
            let nm = orr_color::CIE_1931_CMF_FIRST_NM + orr_color::CIE_1931_CMF_STEP_NM * i as f64;
            let c = orr_color::d65_rec2020_density(nm).as_vec3();
            format!("float4({:?}, {:?}, {:?}, 0.0)", c.x, c.y, c.z)
        })
        .collect::<Vec<_>>()
        .join(", ")
}
