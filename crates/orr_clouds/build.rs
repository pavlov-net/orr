//! Reads the crate's kernels, and publishes their link points and the Rust types of their Slang
//! structs.

use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("src")
        .dep("orr")
        .dep("orr_atmosphere")
        .publish_types("::orr_clouds")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
