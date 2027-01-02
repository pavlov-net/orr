//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, and orr's kernels with the planet's sky and medium linked
//! over the original surfaces or clay, or with the clouds' sky and medium. Other sets link
//! orr_terrain's grass on the meadow (`grass/`), its ground and ocean around the islet (`ocean/`),
//! and its grass and ground over the lands in `terrain/` and `nvidia-forest/land/`.

use orr_shaders::build::{Build, Error, LinkPoint};

fn main() {
    build().unwrap_or_else(|e| panic!("{e}"));
}

fn build() -> Result<(), Error> {
    Build::new()
        .kernels("shaders")
        .dep("orr_terrain")
        .compile()?;
    with_sky().out_dir("linked").compile()?;
    with_sky()
        .wrap_surfaces("orr_scene.clay", "ClaySurface")
        .out_dir("linked_clay")
        .compile()?;
    with_clouds().out_dir("linked_clouds").compile()?;
    with_grass("grass", "MeadowSite")
        .link(LinkPoint::Surface, "ground", "ground", "GroundSurface")
        .out_dir("linked_grass")
        .compile()?;
    with_ground("terrain", "MountainSite", "MountainLand")
        .out_dir("linked_terrain")
        .compile()?;
    with_sky()
        .dep("orr_terrain")
        .include("ocean")
        .include_as("orr_examples", "shaders")
        .link(LinkPoint::Land, "land", "land", "IsletLand")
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
        .link(
            LinkPoint::Surface,
            "ocean",
            "orr_terrain.ocean.ocean_surface",
            "OceanSurface",
        )
        .link(
            LinkPoint::Displacement,
            "ocean",
            "orr_terrain.ocean.ocean_height",
            "OceanDisplacement",
        )
        .out_dir("linked_ocean")
        .compile()?;
    with_ground("nvidia-forest/land", "PackSite", "PackLand")
        .out_dir("linked_forest")
        .compile()?;
    Ok(())
}

/// orr's kernels with `AtmosphereSky` and `AtmosphereMedium` linked.
fn with_sky() -> Build {
    let sky = "orr_atmosphere.atmosphere";
    Build::new()
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium")
}

/// orr's kernels with `CloudySky` and `CloudyAir` linked.
fn with_clouds() -> Build {
    let clouds = "orr_atmosphere.clouds";
    Build::new()
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "clouds", clouds, "CloudySky")
        .link(LinkPoint::Medium, "clouds", clouds, "CloudyAir")
}

/// [`with_sky`] with the grass's surfaces and geometry linked too, and `site` of `site.slang` in
/// `folder` as what it grows on.
fn with_grass(folder: &str, site: &str) -> Build {
    let blades = "orr_terrain.grass.blade_surface";
    with_sky()
        .dep("orr_terrain")
        .include(folder)
        .include_as("orr_examples", "shaders")
        .link(LinkPoint::Site, "site", "site", site)
        .link(LinkPoint::Surface, "grass", blades, "BladeSurface")
        .link(
            LinkPoint::Surface,
            "traced_grass",
            blades,
            "TracedBladeSurface",
        )
        .link(LinkPoint::Drawn, "grass", blades, "BladeGeometry")
}

/// [`with_grass`] with the surface of the ground it grows on and its displacement linked too, and
/// `land` of `land.slang` in `folder` as what that shows.
fn with_ground(folder: &str, site: &str, land: &str) -> Build {
    with_grass(folder, site)
        .link(LinkPoint::Land, "land", "land", land)
        .link(
            LinkPoint::Surface,
            "ground",
            "orr_terrain.ground.grown_surface",
            "GrownGroundSurface",
        )
        .link(
            LinkPoint::Displacement,
            "ground",
            "orr_terrain.ground.ground_height",
            "GroundHeight",
        )
}
