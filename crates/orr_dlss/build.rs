//! Generates NGX bindings from the DLSS SDK at `DLSS_SDK` and links NGX's static library for
//! the target's C runtime. With the `mock` feature, or without `DLSS_SDK`, nothing is linked.

use std::path::PathBuf;

fn main() {
    println!("cargo::rustc-check-cfg=cfg(ngx)");
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=wrapper.h");
    println!("cargo::rerun-if-env-changed=DLSS_SDK");
    println!("cargo::rerun-if-env-changed=VULKAN_SDK");
    // On Apple targets, where orr_gpu has no Vulkan backend, the crate is empty.
    if std::env::var("CARGO_CFG_TARGET_VENDOR").as_deref() == Ok("apple")
        || std::env::var_os("CARGO_FEATURE_MOCK").is_some()
    {
        return;
    }
    let Some(sdk) = std::env::var_os("DLSS_SDK")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
    else {
        println!(
            "cargo::warning=DLSS_SDK is not set: orr_dlss builds without NGX and reports DLSS unavailable"
        );
        return;
    };
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap();
    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap();
    let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
    let manifest = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap());

    let static_crt = std::env::var("CARGO_CFG_TARGET_FEATURE")
        .is_ok_and(|f| f.split(',').any(|f| f == "crt-static"));
    let (dir, lib, system): (_, _, &[&str]) = match (os.as_str(), arch.as_str()) {
        ("windows", "x86_64") => (
            "lib/Windows_x86_64/x64",
            if static_crt {
                "nvsdk_ngx_s"
            } else {
                "nvsdk_ngx_d"
            },
            &["advapi32", "user32"],
        ),
        ("linux", "x86_64") => ("lib/Linux_x86_64", "nvsdk_ngx", &["stdc++", "dl"]),
        _ => panic!(
            "orr_dlss links NGX on x86-64 Windows and Linux only; leave DLSS_SDK unset for {arch} {os}"
        ),
    };
    println!(
        "cargo::rustc-link-search=native={}",
        sdk.join(dir).display()
    );
    println!("cargo::rustc-link-lib=static={lib}");
    for lib in system {
        println!("cargo::rustc-link-lib={lib}");
    }
    println!("cargo::rustc-cfg=ngx");

    let mut builder = bindgen::Builder::default()
        .header(manifest.join("wrapper.h").to_string_lossy())
        .clang_arg(format!("-I{}", sdk.join("include").display()))
        .allowlist_function("NVSDK_NGX_.*")
        .allowlist_type("NVSDK_NGX_.*")
        .allowlist_var("NVSDK_NGX_.*")
        .layout_tests(false);
    if let Some(include) = vulkan_include() {
        builder = builder.clang_arg(format!("-I{}", include.display()));
    }
    builder
        .generate()
        .expect("NGX bindings (needs clang and the Vulkan SDK headers at VULKAN_SDK)")
        .write_to_file(out.join("ngx.rs"))
        .expect("write NGX bindings");
}

/// The Windows SDK names it `Include`; the Linux SDK and Vulkan-Headers name it `include`.
fn vulkan_include() -> Option<PathBuf> {
    let sdk = PathBuf::from(std::env::var_os("VULKAN_SDK").filter(|s| !s.is_empty())?);
    ["Include", "include"]
        .into_iter()
        .map(|d| sdk.join(d))
        .find(|d| d.is_dir())
}
