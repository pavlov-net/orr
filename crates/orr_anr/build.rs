//! Generates bindings from the headers of the ANR SDK at `ANR_SDK`. Without it the crate reports
//! ANR unavailable.

use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(anr)");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=ANR_SDK");
    // On Apple targets, where orr_gpu has no Vulkan backend, the crate is empty.
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple") {
        return;
    }
    let Some(sdk) = std::env::var_os("ANR_SDK")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
    else {
        return;
    };
    let include = sdk.join("include");
    let header = include.join("anr").join("anr.h");
    println!("cargo::rerun-if-changed={}", header.display());
    println!("cargo::rustc-cfg=anr");
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    bindgen::Builder::default()
        .header(header.to_string_lossy())
        .clang_arg(format!("-I{}", include.display()))
        // The library is loaded at run time.
        .clang_arg("-DANR_NO_PROTOTYPES")
        .allowlist_type("Anr.*|PFN_anrGetInterface")
        .allowlist_var("ANR_.*")
        .layout_tests(false)
        .derive_default(true)
        .generate()
        .expect("ANR bindings (needs clang)")
        .write_to_file(out.join("anr.rs"))
        .expect("write ANR bindings");
}
