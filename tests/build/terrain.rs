//! orr_terrain's kernels and the terrain area's, and orr's twice: over the ground of `site/`, with the
//! surfaces of the grass and of that ground linked, and over the land of `land/`, with the surface and
//! displacement of its ground linked, which some of the area's kernels are linked with too.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let kernels = dir.join("kernels");
    let build = || {
        Build::new()
            .dep("orr_terrain")
            .include_as("orr_terrain_site", dir.join("site"))
            .include_as("orr_terrain_land", dir.join("land"))
    };
    let own_points = build()
        .dep("orr_scene")
        .kernels(&kernels)
        .prefix("terrain")
        .out_dir(out)
        .compile()?
        .link_points;
    build()
        .kernels_of("orr_terrain.grass")
        .out_dir(out.join("grass"))
        .compile()?;
    build()
        .kernels_of("orr_terrain.ground")
        .out_dir(out.join("ground"))
        .compile()?;

    let blades = "orr_terrain.grass.blade_surface";
    build()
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

    let ground = "orr_terrain.ground.ground_surface";
    build()
        .link(LinkPoint::Surface, "ground", ground, "GroundSurface")
        .link(
            LinkPoint::Displacement,
            "ground",
            "orr_terrain.ground.ground_height",
            "GroundHeight",
        )
        .out_dir(out.join("linked_ground"))
        .compile()?;
    build()
        .dep("orr_scene")
        .include_as("terrain", &kernels)
        .link_points(&own_points.display().to_string())
        .link(LinkPoint::Surface, "ground", ground, "GroundSurface")
        .out_dir(out.join("seen"))
        .compile()?;
    Ok(())
}
