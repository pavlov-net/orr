use std::env;
use std::path::{Path, PathBuf};

use super::Error;

/// The Slang version orr builds with, as its library reports it. The check is exact: the committed
/// bindings and the hand-written vtable slots are for this build. `tools/gen-slang-bindings.sh`
/// changes it, with the bindings.
pub(crate) use super::sys::SLANG_VERSION;

/// How to get the version orr needs, for the errors about it.
pub(crate) const GET_SLANG: &str = "download that release from https://github.com/shader-slang/slang/releases, unpack it and set SLANG_DIR to its directory";

/// The variables that can name a directory with Slang in it, the first set one deciding: an
/// unpacked Slang release, or a Vulkan SDK.
const VARIABLES: [&str; 2] = ["SLANG_DIR", "VULKAN_SDK"];

/// The Slang library in the directory one of [`VARIABLES`] names: `bin\slang-compiler.dll` on
/// Windows (an SDK's `Bin\`, as Windows paths ignore case), `lib/libslang-compiler.*` elsewhere.
/// Prints a `rerun-if` line for each it read.
#[allow(clippy::print_stdout)]
pub(crate) fn slang_library() -> Result<PathBuf, Error> {
    let (variable, dir) = VARIABLES
        .into_iter()
        .find_map(|variable| {
            println!("cargo::rerun-if-env-changed={variable}");
            let dir = env::var_os(variable).filter(|v| !v.is_empty())?;
            Some((variable, PathBuf::from(dir)))
        })
        .ok_or(Error::NoSlang)?;
    let dir = super::paths::mapped(&dir).unwrap_or(dir);
    let bad = |problem| Error::BadSlangDir {
        variable,
        path: dir.clone(),
        problem,
    };
    // Build scripts run in their own crate's directory, so a relative path would name a different
    // place for each crate.
    if !dir.is_absolute() {
        return Err(bad("is not an absolute path"));
    }
    if !dir.exists() {
        return Err(bad("does not exist"));
    }
    let library = if cfg!(windows) {
        Some(dir.join("bin").join("slang-compiler.dll")).filter(|p| p.is_file())
    } else {
        shared_library(&dir.join("lib"), "libslang-compiler")
    };
    library.ok_or_else(|| bad("holds no Slang library"))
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
