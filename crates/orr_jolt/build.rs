//! Compiles the kernels of the `debug-draw` feature.

fn main() {
    #[cfg(feature = "debug-draw")]
    {
        use std::env;
        use std::path::PathBuf;

        let src = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap()).join("src");
        let build = orr_shaders::build::Build::new();
        if let Err(e) = build.and_then(|b| b.kernels(&src).dep("orr").compile()) {
            panic!("{e}");
        }
    }
}
