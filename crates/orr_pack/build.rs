//! Publishes the crate's Slang root (`orr_pack.*`) as `DEP_ORR_PACK_SHADER_DIRS` and the Rust
//! types of its Slang structs as `DEP_ORR_PACK_TYPES`.
//!
//! Compiles the GDeflate decoder of NVIDIA's libdeflate fork from the checkout in
//! `ORR_GDEFLATE` (else `libdeflate-gdeflate` under `ORR_TOOLS` or the nearest `.tools`).
//! orr_cook's encoder links against the CPU feature detection and allocator hooks built here.

fn main() {
    let dir = std::env::var("CARGO_MANIFEST_DIR").unwrap();
    println!("cargo::metadata=shader_dirs=orr_pack={dir}/src");
    println!("cargo::metadata=types={dir}/types.json");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=types.json");
    gdeflate();
}

fn gdeflate() {
    let src =
        orr_shaders::build::fetched("ORR_GDEFLATE", "libdeflate-gdeflate").unwrap_or_else(|e| {
            panic!("orr_pack needs a NVIDIA/libdeflate gdeflate checkout (cargo run -p setup): {e}")
        });
    let cpu = if std::env::var("CARGO_CFG_TARGET_ARCH")
        .is_ok_and(|a| a.starts_with("arm") || a == "aarch64")
    {
        "lib/arm/cpu_features.c"
    } else {
        "lib/x86/cpu_features.c"
    };
    let files = ["lib/gdeflate_decompress.c", "lib/utils.c", cpu];
    for f in files {
        println!("cargo::rerun-if-changed={}", src.join(f).display());
    }
    cc::Build::new()
        .include(&src)
        .files(files.map(|f| src.join(f)))
        .warnings(false)
        .compile("orr_pack_gdeflate");
}
