//! Compiles the crate's kernels.

use std::env;
use std::path::PathBuf;

use orr_shaders::build::Build;

fn main() {
    let src = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("src");
    if let Err(e) = Build::new().and_then(|b| b.kernels(&src).dep("orr").compile()) {
        panic!("{e}");
    }
}
