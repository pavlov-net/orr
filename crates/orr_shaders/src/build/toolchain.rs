use std::path::Path;
use std::sync::Arc;

use super::Error;
use super::locate::{self, SLANG_VERSION};
use super::slang::Library;

/// The Slang language version the sessions parse, as `-std` takes it.
pub(super) const SLANG_STD: &str = "2026";

/// The compiler options every kernel is built with, in slangc's command-line form. The
/// build hands them to the Slang library unchanged; per-module options (include roots,
/// debug info, floating-point mode) follow them.
pub(super) const SLANGC_OPTIONS: &[&str] = &[
    "-std",
    SLANG_STD,
    "-restrictive-capability-check",
    "-target",
    "spirv",
    "-profile",
    "spirv_1_6",
    "-emit-spirv-directly",
    "-capability",
    "vk_mem_model+spvDescriptorHeapEXT+spvRayQueryKHR+spvMeshShadingEXT+spvShaderInvocationReorderEXT+spvAbort+spvCooperativeVectorNV+spvRayQueryPositionFetchKHR+spvRayTracingPositionFetchKHR+spvGroupNonUniform+spvGroupNonUniformArithmetic+spvGroupNonUniformBallot+spvGroupNonUniformShuffle",
    "-fvk-use-c-layout",
    "-matrix-layout-row-major",
    "-fvk-use-entrypoint-name",
    "-warnings-as-errors",
    "all",
    // Renumbers ids densely: large kernels otherwise leave too few spare ids for the
    // optimizer the validation layer runs when it applies specialization constants.
    "-Xspirv-opt",
    "--compact-ids",
];

/// Loads the Slang library of the Vulkan SDK in `VULKAN_SDK` and checks that it is exactly
/// [`SLANG_VERSION`]. Prints the `rerun-if` lines.
#[allow(clippy::print_stdout)]
pub(super) fn load() -> Result<Arc<Library>, Error> {
    let sdk = locate::vulkan_sdk()?;
    let path = locate::slang_library(&sdk).ok_or_else(|| Error::NoSlang { sdk: sdk.clone() })?;
    println!("cargo::rerun-if-changed={}", path.display());
    load_library(&path)
}

/// Loads the Slang library at `path` and checks that it is exactly [`SLANG_VERSION`].
pub(super) fn load_library(path: &Path) -> Result<Arc<Library>, Error> {
    let lib = Library::load(path).map_err(|source| Error::LibraryLoad {
        path: path.to_path_buf(),
        source,
    })?;
    check_version(path, &lib.build_tag())?;
    Ok(lib)
}

fn check_version(library: &Path, found: &str) -> Result<(), Error> {
    let found = found.trim();
    if found == SLANG_VERSION {
        Ok(())
    } else {
        Err(Error::SlangVersion {
            path: library.to_path_buf(),
            found: found.to_owned(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_must_match_exactly() {
        let path = Path::new("/sdk/bin/slang.dll");
        assert!(check_version(path, SLANG_VERSION).is_ok());
        assert!(check_version(path, &format!("{SLANG_VERSION}\r\n")).is_ok());
        let longer = format!("{SLANG_VERSION}1");
        let prefix = &SLANG_VERSION[..SLANG_VERSION.len() - 1];
        for wrong in ["2026.1-52-gc8ddf20bb", &longer, prefix, ""] {
            let message = check_version(path, wrong).unwrap_err().to_string();
            assert!(message.contains("/sdk/bin/slang.dll"), "{message}");
            assert!(message.contains(&format!("{wrong:?}")), "{message}");
            assert!(
                message.contains(&format!("exactly {SLANG_VERSION}")),
                "{message}"
            );
        }
    }

    /// The bindings, and the Slang version the load checks, come from the pinned SDK.
    #[test]
    fn bindings_are_from_the_pinned_sdk() {
        assert_eq!(
            crate::build::sys::VULKAN_SDK_VERSION,
            locate::VULKAN_SDK_VERSION,
            "slang_sys.rs is not from the pinned Vulkan SDK; run tools/gen-slang-bindings.sh"
        );
    }
}
