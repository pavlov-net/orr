//! The ocean area's kernels, and orr's and orr_terrain's with the land of `land/`, `OceanDisplacement`
//! as a displacement and `OceanSurface` as a surface linked.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    Build::new()
        .dep("orr_terrain")
        .kernels(dir.join("kernels"))
        .prefix("ocean")
        .out_dir(out)
        .compile()?;
    Build::new()
        .dep("orr_terrain")
        .include(dir.join("land"))
        .link(LinkPoint::Land, "land", "land", "SlopingLand")
        .link(
            LinkPoint::Displacement,
            "ocean",
            "orr_terrain.ocean.ocean_height",
            "OceanDisplacement",
        )
        .link(
            LinkPoint::Surface,
            "ocean",
            "orr_terrain.ocean.ocean_surface",
            "OceanSurface",
        )
        .out_dir(out.join("linked"))
        .compile()?;
    Ok(())
}
