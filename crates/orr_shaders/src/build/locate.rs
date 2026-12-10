use std::path::{Path, PathBuf};

/// The Slang release orr builds with. The check is exact: the committed bindings are for this
/// release.
// renovate: datasource=github-releases depName=shader-slang/slang
pub(crate) const SLANG_VERSION: &str = "2026.23.1";

/// The slangc path under a tools directory, where `cargo run -p setup` puts it.
pub(crate) fn tools_slangc() -> PathBuf {
    PathBuf::from(format!("slang-{SLANG_VERSION}"))
        .join("bin")
        .join(format!("slangc{}", std::env::consts::EXE_SUFFIX))
}

/// The release directory of a slangc executable: `bin/`, `lib/` and `include/` sit under it.
pub(crate) fn release_dir(slangc: &Path) -> &Path {
    slangc
        .parent()
        .and_then(Path::parent)
        .expect("slangc lies in the release's bin directory")
}
