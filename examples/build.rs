//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, and orr's kernels eight times: with the planet's sky and medium
//! linked, with the clouds' in their place, and beside the planet's orr_terrain's grass on the
//! examples' meadow (`grass/`), its ground and ocean about the ocean example's islet (`ocean/`),
//! and its grass and ground over the lands of the terrain example (`terrain/`) and of the
//! nvidia-forest one (`nvidia-forest/land/`), and beside the clouds the ocean, the ground and
//! grass over the earth example's land, and signs' reflective sheeting (`earth/`),
//! once as they are and once of clay.

use orr_shaders::build::{Build, Error, LinkPoint};

const OCEAN_SURFACE: &str = "orr_terrain.ocean.ocean_surface";
const OCEAN_HEIGHT: &str = "orr_terrain.ocean.ocean_height";

fn main() {
    build().unwrap_or_else(|e| panic!("{e}"));
}

fn build() -> Result<(), Error> {
    Build::new()
        .kernels("shaders")
        .dep("orr_terrain")
        .compile()?;
    with_sky().out_dir("linked").compile()?;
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
        .link(LinkPoint::Surface, "ocean", OCEAN_SURFACE, "OceanSurface")
        .link(
            LinkPoint::Displacement,
            "ocean",
            OCEAN_HEIGHT,
            "OceanDisplacement",
        )
        .out_dir("linked_ocean")
        .compile()?;
    with_earth().out_dir("linked_planet").compile()?;
    with_earth()
        .wrap_surfaces("orr_scene.clay", "ClaySurface")
        .out_dir("linked_clay")
        .compile()?;
    with_ground("nvidia-forest/land", "PackSite", "PackLand")
        .out_dir("linked_forest")
        .compile()?;
    Ok(())
}

/// orr's kernels with all that the earth example links.
fn with_earth() -> Build {
    let earth = with_clouds()
        .dep("orr_terrain")
        .include("earth")
        .include_as("orr_examples", "shaders");
    grown(earth, "CoastSite")
        .link(LinkPoint::Land, "land", "land", "CoastLand")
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
        .link(LinkPoint::Surface, "ocean", OCEAN_SURFACE, "OceanSurface")
        .link(LinkPoint::Surface, "lake", OCEAN_SURFACE, "OceanSheet")
        .link(
            LinkPoint::Displacement,
            "ocean",
            OCEAN_HEIGHT,
            "OceanDisplacement",
        )
        .link(LinkPoint::Surface, "sheeting", "sheeting", "Sheeting")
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
    let clouds = "orr_clouds.clouds";
    Build::new()
        .dep("orr_atmosphere")
        .dep("orr_clouds")
        .link(LinkPoint::Environment, "clouds", clouds, "CloudySky")
        .link(LinkPoint::Medium, "clouds", clouds, "CloudyAir")
}

/// [`with_sky`] with the grass's surfaces and geometry linked too, and `site` of `site.slang` in
/// `folder` as what it grows on.
fn with_grass(folder: &str, site: &str) -> Build {
    grown(
        with_sky()
            .dep("orr_terrain")
            .include(folder)
            .include_as("orr_examples", "shaders"),
        site,
    )
}

/// `build` with orr_terrain's grass on the site `site`.
fn grown(build: Build, site: &str) -> Build {
    let blades = "orr_terrain.grass.blade_surface";
    build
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
