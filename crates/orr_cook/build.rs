//! With the `ntc` feature, compiles the LibNTC shim against the headers of the RTXNTC-Library
//! checkout in `ORR_NTC_SDK` and sets `ORR_COOK_NTC_INTERFACE` (the headers' `InterfaceVersion`)
//! and `ORR_COOK_NTC_SCHEMA` (the NTC file schema version the checkout writes).
//!
//! Compiles the Far shim against the OpenSubdiv headers that opensubdiv-core-sys builds its
//! library from, and sets `ORR_COOK_SUBD_LIBS` to their release.

use std::path::Path;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    ntc();
    subd();
}

/// The value after `marker` up to the next `;`, with digit separators removed.
#[cfg(feature = "ntc")]
fn constant(text: &str, marker: &str, file: &Path) -> String {
    let at = text
        .find(marker)
        .unwrap_or_else(|| panic!("{} has no `{marker}`", file.display()));
    let rest = &text[at + marker.len()..];
    rest[..rest.find(';').expect("constant ends")]
        .trim()
        .replace('\'', "")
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
    let header = sdk.join("include/libntc/ntc.h");
    let schema = sdk.join("src/JsonFileFormat.h");
    for f in [&header, &schema] {
        println!("cargo::rerun-if-changed={}", f.display());
    }
    let read =
        |f: &Path| std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
    let interface = constant(&read(&header), "uint32_t InterfaceVersion =", &header);
    let schema_version = constant(&read(&schema), "uint32_t SchemaVersion =", &schema);
    println!("cargo::rustc-env=ORR_COOK_NTC_INTERFACE={interface}");
    println!("cargo::rustc-env=ORR_COOK_NTC_SCHEMA={schema_version}");
    println!("cargo::rerun-if-changed=src/texture/ntc.cpp");
    cc::Build::new()
        .cpp(true)
        .std("c++17")
        .include(sdk.join("include"))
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
    let version = include.join("opensubdiv/version.h");
    let text =
        std::fs::read_to_string(&version).unwrap_or_else(|e| panic!("{}: {e}", version.display()));
    let number = constant_define(&text, "OPENSUBDIV_VERSION_NUMBER", &version);
    println!("cargo::rustc-env=ORR_COOK_SUBD_LIBS=OpenSubdiv {number}");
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

fn constant_define(text: &str, name: &str, file: &Path) -> String {
    text.lines()
        .find_map(|l| {
            let rest = l.trim().strip_prefix("#define ")?.strip_prefix(name)?;
            rest.starts_with(char::is_whitespace).then_some(rest)
        })
        .unwrap_or_else(|| panic!("{} has no {name}", file.display()))
        .trim()
        .to_string()
}
