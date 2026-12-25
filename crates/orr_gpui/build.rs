//! Compiles the painter's Slang.

use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("src")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
