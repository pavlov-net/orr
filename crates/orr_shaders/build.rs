//! Names the compiler by its sources, so a kernel store entry's key changes with the code that
//! made it, on every machine alike, and records the profile's default kernel variant. The
//! compiler is `src/build`, `src/abi.rs`, whose constants it writes into MSL, and `src/trace.msl`,
//! which it puts atop MSL that traces; the Slang library is in every key that reads it as an input.

use std::path::{Path, PathBuf};
use std::{env, fs};

fn main() {
    let root = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let mut files = Vec::new();
    for path in ["src/build", "src/abi.rs", "src/trace.msl"].map(|p| root.join(p)) {
        println!("cargo::rerun-if-changed={}", path.display());
        walk(&path, &mut files);
    }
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
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let write = |name: &str, text: &str| fs::write(out.join(name), text).unwrap();
    write("tool.txt", h.finalize().to_hex().as_str());
    // Dev builds and the profiling profile give kernels line tables; release gives them none and
    // leaves asserts out.
    let lines = env::var("DEBUG").is_ok_and(|d| d == "true");
    let release = env::var("PROFILE").is_ok_and(|p| p == "release");
    write(
        "defaults.rs",
        &format!(
            "const DEFAULT_DEBUG: &str = {:?};\nconst DEFAULT_ASSERTS: bool = {};\n",
            if lines { "lines" } else { "off" },
            !release
        ),
    );
}

/// `path`, or every file under it.
fn walk(path: &Path, out: &mut Vec<PathBuf>) {
    if path.is_file() {
        out.push(path.to_path_buf());
        return;
    }
    for entry in fs::read_dir(path).unwrap_or_else(|e| panic!("{}: {e}", path.display())) {
        walk(&entry.expect("a directory entry").path(), out);
    }
}
