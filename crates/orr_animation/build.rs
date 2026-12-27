//! Compiles the crate's kernels.

use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("src")
        .dep("orr")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
