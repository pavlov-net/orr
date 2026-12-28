//! Reads the crate's kernels, and publishes their link points and the Rust types of their Slang
//! structs.

use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("src")
        .dep("orr")
        .publish_types("::orr_terrain::gpu")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
