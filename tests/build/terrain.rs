//! orr_terrain's kernels over the ground of `site/`.

use std::path::Path;

use orr_shaders::build::{Build, Error};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    Build::new()
        .dep("orr_terrain")
        .kernels_of("orr_terrain.grass")
        .include_as("orr_terrain_site", dir.join("site"))
        .out_dir(out.join("grass"))
        .compile()?;
    Ok(())
}
