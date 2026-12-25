//! Builds the CPU BSDF the harness compares with adobe/openpbr-bsdf's own C++, `orr_lighting.openpbr`
//! through Slang's C++ target (`slang/openpbr_cpu.slang`, array LUTs), and compiles the GPU kernels
//! under `gpu/` to SPIR-V. Bazel compiles adobe's (`cpp/reference.cpp`): Cargo leaves it out, so its
//! builds link no program with it.

use orr_shaders::build::{Build, CpuLibrary};

fn main() {
    CpuLibrary::new()
        .source("slang/openpbr_cpu.slang")
        .include_as("openpbr_ref", "gpu")
        .dep("orr_lighting")
        .define("ORR_OPENPBR_ARRAY_LUTS", "1")
        .define("ORR_UNSPECIALIZED", "1")
        .compile("openpbr_slang")
        .unwrap_or_else(|e| panic!("{e}"));

    Build::new()
        .kernels("gpu")
        .dep("orr_lighting")
        .publish_types("::openpbr_ref")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
