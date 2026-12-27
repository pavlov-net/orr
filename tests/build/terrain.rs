//! The terrain area's kernels, and over the ground of `site/` orr_terrain's grass and orr's kernels
//! with the surfaces of the grass and of that ground linked.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let over_site = || {
        Build::new()
            .dep("orr_terrain")
            .include_as("orr_terrain_site", dir.join("site"))
    };
    over_site()
        .kernels(dir.join("kernels"))
        .prefix("terrain")
        .out_dir(out)
        .compile()?;
    over_site()
        .kernels_of("orr_terrain.grass")
        .out_dir(out.join("grass"))
        .compile()?;
    let blades = "orr_terrain.grass.blade_surface";
    over_site()
        .link(LinkPoint::Surface, "grass", blades, "BladeSurface")
        .link(
            LinkPoint::Surface,
            "traced_grass",
            blades,
            "TracedBladeSurface",
        )
        .link(
            LinkPoint::Surface,
            "ground",
            "orr_terrain_site.ground",
            "GroundSurface",
        )
        .link(LinkPoint::Drawn, "grass", blades, "BladeGeometry")
        .out_dir(out.join("linked_grass"))
        .compile()?;
    Ok(())
}
