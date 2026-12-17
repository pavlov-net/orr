use std::env;
use std::path::{Path, PathBuf};

use super::Error;

/// The Vulkan SDK whose Slang compiler orr builds with by default. Changing it means installing that SDK
/// and running `tools/gen-slang-bindings.sh`, which regenerates the bindings and [`SLANG_VERSION`]
/// from it.
// renovate: datasource=github-tags depName=KhronosGroup/Vulkan-Headers
pub(crate) const VULKAN_SDK_VERSION: &str = "1.4.370.0";

/// The Slang version orr builds with, as its library reports it. The check is exact: the committed
/// bindings and the hand-written vtable slots are for this build.
pub(crate) use super::sys::SLANG_VERSION;

/// The Slang library to load, from `SLANG_DIR` (an unpacked Slang release) where it is set, else
/// from the Vulkan SDK in `VULKAN_SDK`: `bin\slang-compiler.dll` on Windows (the SDK's `Bin\`, as
/// Windows paths ignore case), `lib/libslang-compiler.*` elsewhere. Prints the `rerun-if` lines.
#[allow(clippy::print_stdout)]
pub(crate) fn slang_library() -> Result<PathBuf, Error> {
    for var in ["SLANG_DIR", "VULKAN_SDK"] {
        println!("cargo::rerun-if-env-changed={var}");
        let Some(dir) = super::existing_var(var)? else {
            continue;
        };
        let library = if cfg!(windows) {
            Some(dir.join("bin").join("slang-compiler.dll")).filter(|p| p.is_file())
        } else {
            shared_library(&dir.join("lib"), "libslang-compiler")
        };
        return library.ok_or_else(|| Error::BadPath {
            var: var.to_owned(),
            path: dir,
            problem: "holds no Slang library",
        });
    }
    Err(Error::NoSlang)
}

/// A shared library in `dir` named `<stem>.<ext>`, else `<stem>.<ext>.<version>` or
/// `<stem>.<version>.<ext>` (Linux and macOS installs carry the version in the name).
pub(crate) fn shared_library(dir: &Path, stem: &str) -> Option<PathBuf> {
    let ext = format!(".{}", env::consts::DLL_EXTENSION);
    let exact = dir.join(format!("{stem}{ext}"));
    if exact.is_file() {
        return Some(exact);
    }
    let versioned = format!("{ext}.");
    let mut found = Vec::new();
    for entry in std::fs::read_dir(dir).ok()?.flatten() {
        let path = entry.path();
        let Some(rest) = path
            .file_name()
            .and_then(|n| n.to_str())
            .and_then(|n| n.strip_prefix(stem))
        else {
            continue;
        };
        if rest.starts_with('.')
            && (rest.ends_with(&ext) || rest.contains(&versioned))
            && path.is_file()
        {
            found.push(path);
        }
    }
    // The shortest name is the link the others resolve through, where there is one.
    found.into_iter().min_by_key(|p| p.as_os_str().len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_library_takes_versioned_names() {
        let dir = env::temp_dir().join(format!("orr-locate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let ext = env::consts::DLL_EXTENSION;
        let versioned = if cfg!(target_os = "macos") {
            format!("libslang-compiler.0.2026.17.{ext}")
        } else {
            format!("libslang-compiler.{ext}.0.2026.17")
        };
        for name in [
            versioned.as_str(),
            "libslang-compiler-extra.txt",
            "libslangx.so",
        ] {
            std::fs::write(dir.join(name), b"").unwrap();
        }
        assert_eq!(
            shared_library(&dir, "libslang-compiler"),
            Some(dir.join(&versioned))
        );
        assert_eq!(shared_library(&dir, "libslang"), None);
        std::fs::write(dir.join(format!("libslang-compiler.{ext}")), b"").unwrap();
        assert_eq!(
            shared_library(&dir, "libslang-compiler"),
            Some(dir.join(format!("libslang-compiler.{ext}")))
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
