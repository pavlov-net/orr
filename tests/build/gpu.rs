//! The gpu area's kernels. Most are Vulkan-only, so the MSL check stays off whatever
//! `ORR_METAL_CHECK` says, except for Apple targets: there the kernels that translate get Metal
//! libraries, and the others none, without failing the build.

use std::env;
use std::path::Path;

use orr_shaders::build::{Build, Error, Lint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let apple = env::var("CARGO_CFG_TARGET_VENDOR").is_ok_and(|v| v == "apple");
    Build::new()
        .kernels(dir.join("kernels"))
        .prefix("gpu")
        .out_dir(out)
        .dep("orr_gpu")
        .metal_check(apple)
        .allow(Lint::Metal)
        .allow(Lint::CoopVec)
        .compile()?;
    Ok(())
}
