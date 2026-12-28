//! Compiles the crate's kernels.

use orr_shaders::build::Build;

fn main() {
    // The crate is empty on Apple targets.
    let build = match std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() {
        Ok("apple") => Build::new(),
        _ => Build::new().kernels("src"),
    };
    build.compile().unwrap_or_else(|e| panic!("{e}"));
}
