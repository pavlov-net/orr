//! The terrain area's kernels, and orr's, orr_terrain's and the area's twice: with the site of
//! `site/`, the surfaces of the grass on it and that of its ground linked, and with the land of
//! `land/` and the surface and displacement of its ground.

use std::path::Path;

use orr_shaders::build::{Build, Error, LinkPoint};

pub(crate) fn build(dir: &Path, out: &Path) -> Result<(), Error> {
    let own_points = Build::new()
        .dep("orr_terrain")
        .kernels(dir.join("kernels"))
        .prefix("terrain")
        .out_dir(out)
        .compile()?
        .link_points;
    let linked = || {
        Build::new()
            .dep("orr_terrain")
            .link_points(&own_points.display().to_string())
    };

    let blades = "orr_terrain.grass.blade_surface";
    linked()
        .include(dir.join("site"))
        .link(LinkPoint::Site, "site", "site", "PathSite")
        .link(LinkPoint::Surface, "grass", blades, "BladeSurface")
        .link(
            LinkPoint::Surface,
            "traced_grass",
            blades,
            "TracedBladeSurface",
        )
        .link(LinkPoint::Surface, "ground", "ground", "GroundSurface")
        .link(LinkPoint::Drawn, "grass", blades, "BladeGeometry")
        .out_dir(out.join("linked_grass"))
        .compile()?;

    linked()
        .include(dir.join("land"))
        .link(LinkPoint::Land, "land", "land", "HillyLand")
        .link(
            LinkPoint::Surface,
            "ground",
            "orr_terrain.ground.ground_surface",
            "GroundSurface",
        )
        .link(
            LinkPoint::Displacement,
            "ground",
            "orr_terrain.ground.ground_height",
            "GroundHeight",
        )
        .out_dir(out.join("linked_ground"))
        .compile()?;
    Ok(())
}
