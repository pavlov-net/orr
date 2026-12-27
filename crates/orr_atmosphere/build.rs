//! Compiles the crate's kernels and publishes its shader root.

use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("src")
        .dep("orr")
        .publish_types("::orr_atmosphere")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
