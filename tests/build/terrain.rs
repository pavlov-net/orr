//! orr_terrain's kernels over the ground of `site/` and the land of `land/`, and orr's and the
//! area's with that land's ground linked, a set each.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

const SURFACE: &str = "orr_terrain.ground.ground_surface";

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    Build::new()?
        .dep("orr_terrain")
        .kernels_of("orr_terrain.grass")
        .include_as("orr_terrain_site", dir.join("site"))
        .out_dir(out.join("grass"))
        .compile()?;

    let kernels = dir.join("kernels");
    let land = dir.join("land");
    let own_points = Build::new()?
        .kernels(&kernels)
        .prefix("terrain")
        .out_dir(out)
        .dep("orr_scene")
        .dep("orr_terrain")
        .compile()?
        .link_points;
    Build::new()?
        .dep("orr_terrain")
        .kernels_of("orr_terrain.ground")
        .include_as("orr_terrain_land", &land)
        .out_dir(out.join("ground"))
        .compile()?;
    Build::new()?
        .dep("orr")
        .dep("orr_terrain")
        .include_as("orr_terrain_land", &land)
        .out_dir(out.join("linked"))
        .link(LinkPoint::Surface, "ground", SURFACE, "GroundSurface")
        .link(
            LinkPoint::Displacement,
            "ground",
            "orr_terrain.ground.ground_height",
            "GroundHeight",
        )
        .compile()?;
    Build::new()?
        .dep("orr_scene")
        .dep("orr_terrain")
        .include_as("orr_terrain_land", &land)
        .include_as("terrain", &kernels)
        .link_points(&own_points.display().to_string())
        .out_dir(out.join("seen"))
        .link(LinkPoint::Surface, "ground", SURFACE, "GroundSurface")
        .compile()?;
    Ok(())
}
