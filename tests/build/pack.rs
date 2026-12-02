//! The pack area's kernels against orr_pack's shader root, with orr_pack's page and record
//! types standing in for the generated ones.

use std::path::Path;

use orr_shaders::build::{Build, Error};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    Build::new()?
        .kernels(dir.join("kernels"))
        .prefix("pack")
        .out_dir(out)
        .dep("orr_pack")
        .compile()?;
    Ok(())
}
