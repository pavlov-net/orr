//! The ocean area's kernels, and orr's with `OceanDisplacement` linked as a displacement and
//! `OceanSurface` as a surface.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let ocean = "orr_ocean.ocean";
    Build::new()?
        .kernels(dir.join("kernels"))
        .prefix("ocean")
        .out_dir(out)
        .dep("orr_ocean")
        .compile()?;
    Build::new()?
        .dep("orr_ocean")
        .out_dir(out.join("linked"))
        .link(LinkPoint::Displacement, "ocean", ocean, "OceanDisplacement")
        .link(LinkPoint::Surface, "ocean", ocean, "OceanSurface")
        .compile()?;
    Ok(())
}
