//! With the `ntc` feature, compiles the LibNTC shim against the headers of the RTXNTC-Library
//! checkout in `ORR_NTC_SDK`.
//!
//! Compiles the Far shim against the OpenSubdiv headers that opensubdiv-core-sys builds its
//! library from. Bazel compiles it in BUILD.bazel instead.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    ntc();
    subd();
}

/// The release whose LibNTC the shim is written against.
#[cfg(feature = "ntc")]
// renovate: datasource=github-releases depName=NVIDIA-RTX/RTXNTC
const RTXNTC: &str = "v0.10.1-beta";

#[cfg(feature = "ntc")]
fn ntc() {
    println!("cargo::rerun-if-env-changed=ORR_NTC_SDK");
    let sdk = std::env::var_os("ORR_NTC_SDK").unwrap_or_else(|| {
        panic!(
            "the ntc feature needs ORR_NTC_SDK, the path of libraries/RTXNTC-Library in a checkout \
             of https://github.com/NVIDIA-RTX/RTXNTC {RTXNTC} with its submodules"
        )
    });
    let sdk = std::path::PathBuf::from(sdk);
    for headers in ["include", "src"] {
        println!("cargo::rerun-if-changed={}", sdk.join(headers).display());
    }
    println!("cargo::rerun-if-changed=src/texture/ntc.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(sdk.join("include"))
        // For the version of the schema of the files LibNTC writes.
        .include(sdk.join("src"))
        .define("NTC_STATIC", None)
        .file("src/texture/ntc.cpp")
        .compile("orr_ntc");
}

#[cfg(not(feature = "ntc"))]
fn ntc() {}

fn subd() {
    let include = std::path::PathBuf::from(
        std::env::var_os("DEP_OPENSUBDIV_INCLUDE").expect("opensubdiv-core-sys's include path"),
    );
    println!("cargo::rerun-if-changed=src/subd/osd.cpp");
    // The definitions opensubdiv-core-sys compiles OpenSubdiv with, as its headers' inline code is
    // compiled here too.
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include(&include)
        .define("_USE_MATH_DEFINES", None)
        .define("NOMINMAX", None)
        .warnings(false)
        .file("src/subd/osd.cpp");
    if std::env::var_os("DEP_OPENSUBDIV_NDEBUG").is_some_and(|v| v == "1") {
        build.define("NDEBUG", None);
    }
    build.compile("orr_osd");
}
