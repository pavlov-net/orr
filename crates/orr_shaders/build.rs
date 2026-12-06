//! Names the compiler by its sources, so a kernel store entry's key changes with the code that
//! made it, on every machine alike, and records the profile's default kernel variant.

use std::path::{Path, PathBuf};
use std::{env, fs};

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let src = root.join("src");
    println!("cargo::rerun-if-changed={}", src.display());
    let mut files = Vec::new();
    walk(&src, &mut files);
    files.sort();
    let mut h = blake3::Hasher::new();
    for path in &files {
        let rel = path.strip_prefix(&root).expect("under the crate");
        let rel: Vec<_> = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy())
            .collect();
        h.update(rel.join("/").as_bytes());
        h.update(&[0]);
        h.update(&fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())));
        h.update(&[0]);
    }
    println!(
        "cargo::rustc-env=ORR_SHADERS_TOOL={}",
        h.finalize().to_hex()
    );
    // Dev builds and the profiling profile give kernels line tables; release gives them none and
    // leaves asserts out.
    let lines = env::var("DEBUG").is_ok_and(|d| d == "true");
    let release = env::var("PROFILE").is_ok_and(|p| p == "release");
    println!(
        "cargo::rustc-env=ORR_SHADERS_DEFAULT_DEBUG={}",
        if lines { "lines" } else { "off" }
    );
    println!(
        "cargo::rustc-env=ORR_SHADERS_DEFAULT_ASSERTS={}",
        u8::from(!release)
    );
}

fn walk(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(dir).unwrap_or_else(|e| panic!("{}: {e}", dir.display())) {
        let path = entry.expect("a directory entry").path();
        if path.is_dir() {
            walk(&path, out);
        } else {
            out.push(path);
        }
    }
}
