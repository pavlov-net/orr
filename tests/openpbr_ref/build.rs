//! Builds the CPU BSDF the harness compares with adobe/openpbr-bsdf's own C++, `orr_lighting.openpbr`
//! through Slang's C++ target (`slang/openpbr_cpu.slang`, array LUTs), and compiles the GPU kernels
//! under `gpu/` to SPIR-V. Bazel compiles adobe's (`cpp/reference.cpp`): Cargo leaves it out, so its
//! builds link no program with it.

use std::env;
use std::path::PathBuf;

use orr_shaders::build::{Build, CpuLibrary};

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let fail = |e: orr_shaders::build::Error| -> ! { panic!("{e}") };

    CpuLibrary::new()
        .and_then(|b| {
            b.source("slang/openpbr_cpu.slang")
                .include_as("openpbr_ref", manifest.join("gpu"))
                .dep("orr_lighting")
                .define("ORR_OPENPBR_ARRAY_LUTS", "1")
                .define("ORR_UNSPECIALIZED", "1")
                .compile("openpbr_slang")
        })
        .unwrap_or_else(|e| fail(e));

    Build::new()
        .and_then(|b| {
            b.kernels(manifest.join("gpu"))
                .dep("orr_lighting")
                .publish_types("::openpbr_ref")
                .compile()
        })
        .unwrap_or_else(|e| fail(e));
}
