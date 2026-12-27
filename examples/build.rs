//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, orr_terrain's grass over the examples' ground (`grass/`) and its
//! grass and ground over the lands of the terrain example (`terrain/`) and of the nvidia-forest one
//! (`nvidia-forest/land/`), and orr's kernels four times: with the planet's sky and medium linked,
//! and with the grass and each of the three grounds beside them.

use orr_shaders::build::{Build, Error, LinkPoint};

fn main() {
    build().unwrap_or_else(|e| panic!("{e}"));
}

/// The folder of the terrain example's land.
const TERRAIN_LAND: &str = "terrain";
/// The folder of the nvidia-forest example's.
const FOREST_LAND: &str = "nvidia-forest/land";

fn build() -> Result<(), Error> {
    Build::new()
        .kernels("shaders")
        .dep("orr_terrain")
        .compile()?;
    on_meadow(Build::new())
        .kernels_of("orr_terrain.grass")
        .out_dir("grass")
        .compile()?;
    for (land, kernels, out) in [
        (TERRAIN_LAND, "orr_terrain.ground", "terrain_ground"),
        (TERRAIN_LAND, "orr_terrain.grass", "terrain_grass"),
        (FOREST_LAND, "orr_terrain.ground", "forest_ground"),
        (FOREST_LAND, "orr_terrain.grass", "forest_grass"),
    ] {
        on_land(Build::new(), land)
            .kernels_of(kernels)
            .out_dir(out)
            .compile()?;
    }
    with_sky().out_dir("linked").compile()?;
    with_grass(on_meadow(with_sky()))
        .link(
            LinkPoint::Surface,
            "ground",
            "orr_terrain_site.ground",
            "GroundSurface",
        )
        .out_dir("linked_grass")
        .compile()?;
    for (land, out) in [
        (TERRAIN_LAND, "linked_terrain"),
        (FOREST_LAND, "linked_forest"),
    ] {
        with_ground(with_grass(on_land(with_sky(), land)))
            .out_dir(out)
            .compile()?;
    }
    Ok(())
}

/// `build` with orr_terrain's modules, over the ground of `grass/site.slang`.
fn on_meadow(build: Build) -> Build {
    build
        .dep("orr_terrain")
        .include_as("orr_terrain_site", "grass")
        .include_as("orr_examples", "shaders")
}

/// `build` with orr_terrain's modules, over the land in the folder `land` and what grows on it by
/// the `site.slang` there.
fn on_land(build: Build, land: &str) -> Build {
    build
        .dep("orr_terrain")
        .include_as("orr_terrain_land", land)
        .include_as("orr_terrain_site", land)
        .include_as("orr_examples", "shaders")
}

/// orr's kernels with `AtmosphereSky` and `AtmosphereMedium` linked.
fn with_sky() -> Build {
    let sky = "orr_atmosphere.atmosphere";
    Build::new()
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium")
}

/// `build` with the grass's surfaces and geometry linked.
fn with_grass(build: Build) -> Build {
    let blades = "orr_terrain.grass.blade_surface";
    build
        .link(LinkPoint::Surface, "grass", blades, "BladeSurface")
        .link(
            LinkPoint::Surface,
            "traced_grass",
            blades,
            "TracedBladeSurface",
        )
        .link(LinkPoint::Drawn, "grass", blades, "BladeGeometry")
}

/// `build` with the surface of a ground that grass grows on and its displacement linked.
fn with_ground(build: Build) -> Build {
    let ground = "orr_terrain.ground";
    build
        .link(
            LinkPoint::Surface,
            "ground",
            &format!("{ground}.grown_surface"),
            "GrownGroundSurface",
        )
        .link(
            LinkPoint::Displacement,
            "ground",
            &format!("{ground}.ground_height"),
            "GroundHeight",
        )
}
