//! Compiles orr's and orr_color's Slang math for the CPU through `slang/math.slang` and
//! `slang/color.slang`, and for SPIR-V through `gpu/`, whose kernels call every
//! function under the lints.

use orr_shaders::build::{Build, CpuLibrary};

fn main() {
    CpuLibrary::new()
        .source("slang/math.slang")
        .source("slang/color.slang")
        .compile("shader_math")
        .unwrap_or_else(|e| panic!("{e}"));
    Build::new()
        .kernels("gpu")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
