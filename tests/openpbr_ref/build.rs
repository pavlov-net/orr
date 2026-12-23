//! Builds the two CPU BSDFs the harness compares, `orr_lighting.openpbr` through Slang's C++ target
//! (`slang/openpbr_cpu.slang`, array LUTs) and adobe/openpbr-bsdf's own C++ with GLM
//! (`cpp/reference.cpp`), and compiles the GPU kernels under `gpu/` to SPIR-V.
//!
//! `ORR_GLM` names GLM's include directory, which Bazel sets. A `cargo check` without it leaves
//! adobe's C++ out, and nothing links.

use std::env;
use std::path::PathBuf;

use orr_shaders::build::{Build, CpuLibrary};

fn main() {
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let fail = |e: orr_shaders::build::Error| -> ! { panic!("{e}") };
    let openpbr = openpbr_bsdf_src::SOURCE_DIR;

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

    println!("cargo::rerun-if-changed=cpp/reference.cpp");
    println!("cargo::rerun-if-env-changed=ORR_GLM");
    if let Some(glm) = env::var_os("ORR_GLM") {
        cc::Build::new()
            .cpp(true)
            .std("c++17")
            .include(openpbr)
            .include(glm)
            .warnings(false)
            .file("cpp/reference.cpp")
            .compile("openpbr_ref");
    }

    Build::new()
        .and_then(|b| {
            b.kernels(manifest.join("gpu"))
                .dep("orr_lighting")
                .publish_types("::openpbr_ref")
                .compile()
        })
        .unwrap_or_else(|e| fail(e));
}
