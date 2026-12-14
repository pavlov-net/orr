//! Puts the locked versions of the libraries that shape cooked bytes into environment
//! variables that enter cook keys: `ORR_COOK_ZSTD_LIBS` for every entry,
//! `ORR_COOK_MESH_LIBS` for meshes, `ORR_COOK_TEXTURE_LIBS` for textures,
//! `ORR_COOK_RASTER_LIBS` for raster sets and `ORR_COOK_VOLUME_LIBS` for volumes.
//!
//! With the `ntc` feature, compiles the LibNTC shim against the headers of the RTXNTC-Library
//! checkout in `ORR_NTC_SDK` (else `RTXNTC/libraries/RTXNTC-Library` under `ORR_TOOLS` or the
//! nearest `.tools`) and sets `ORR_COOK_NTC_SDK`, `ORR_COOK_NTC_INTERFACE` (the headers'
//! `InterfaceVersion`) and `ORR_COOK_NTC_SCHEMA` (the NTC file schema version the checkout
//! writes).
//!
//! With the `subd` feature, compiles the Far shim against the OpenSubdiv headers that
//! opensubdiv-core-sys builds its library from, and sets `ORR_COOK_SUBD_LIBS` to their release.

use std::path::Path;

const ZSTD: &[&str] = &["zstd", "zstd-safe", "zstd-sys"];
const MESH: &[&str] = &["meshopt", "gltf", "gltf-json", "openusd", "roxmltree"];
const TEXTURE: &[&str] = &["bcdec_rs", "exr", "image", "moxcms", "png", "half", "ktx2"];
const VOLUME: &[&str] = &["vdb-rs", "blosc-src", "half"];

fn main() {
    ntc();
    subd();
    let dir = std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR");
    let lock = Path::new(&dir)
        .ancestors()
        .map(|d| d.join("Cargo.lock"))
        .find(|p| p.exists());
    let mut locked = Vec::new();
    if let Some(lock) = lock {
        println!("cargo::rerun-if-changed={}", lock.display());
        let text = std::fs::read_to_string(&lock).expect("Cargo.lock");
        let mut name = None;
        for line in text.lines() {
            if let Some(n) = line.strip_prefix("name = ") {
                name = Some(n.trim_matches('"').to_string());
            } else if let (Some(v), Some(n)) = (line.strip_prefix("version = "), name.take()) {
                locked.push((n, v.trim_matches('"').to_string()));
            }
        }
    }
    let versions = |pick: &dyn Fn(&str) -> bool| {
        let mut v: Vec<String> = locked
            .iter()
            .filter(|(n, _)| pick(n))
            .map(|(n, v)| format!("{n} {v}"))
            .collect();
        v.sort();
        v.join(", ")
    };
    println!(
        "cargo::rustc-env=ORR_COOK_ZSTD_LIBS={}",
        versions(&|n| ZSTD.contains(&n))
    );
    println!(
        "cargo::rustc-env=ORR_COOK_MESH_LIBS={}",
        versions(&|n| MESH.contains(&n))
    );
    let texture = |n: &str| n == "ctt" || n.starts_with("ctt-") || TEXTURE.contains(&n);
    println!(
        "cargo::rustc-env=ORR_COOK_TEXTURE_LIBS={}",
        versions(&texture)
    );
    println!(
        "cargo::rustc-env=ORR_COOK_RASTER_LIBS={}",
        versions(&|n| n == "tiff" || texture(n))
    );
    println!(
        "cargo::rustc-env=ORR_COOK_VOLUME_LIBS={}",
        versions(&|n| VOLUME.contains(&n))
    );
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

#[cfg(feature = "ntc")]
fn ntc() {
    let sdk = orr_shaders::build::fetched("ORR_NTC_SDK", "RTXNTC/libraries/RTXNTC-Library")
        .unwrap_or_else(|e| {
            panic!(
                "the ntc feature needs an RTXNTC-Library checkout, which only \
                 `cargo run -p setup -- --ntc` fetches: {e}"
            )
        });
    let header = sdk.join("include/libntc/ntc.h");
    let schema = sdk.join("src/JsonFileFormat.h");
    for f in [&header, &schema] {
        println!("cargo::rerun-if-changed={}", f.display());
    }
    let read =
        |f: &Path| std::fs::read_to_string(f).unwrap_or_else(|e| panic!("{}: {e}", f.display()));
    let interface = constant(&read(&header), "uint32_t InterfaceVersion =", &header);
    let schema_version = constant(&read(&schema), "uint32_t SchemaVersion =", &schema);
    println!("cargo::rustc-env=ORR_COOK_NTC_SDK={}", sdk.display());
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

#[cfg(feature = "subd")]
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

#[cfg(feature = "subd")]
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

#[cfg(not(feature = "subd"))]
fn subd() {
    println!("cargo::rustc-env=ORR_COOK_SUBD_LIBS=");
}
