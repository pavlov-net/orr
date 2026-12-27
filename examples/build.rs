//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, orr_terrain's grass over the examples' ground (`grass/`) and its
//! grass and ground over the terrain example's land (`terrain/`), and orr's kernels three times: with
//! the planet's sky and medium linked, and with the grass and either ground beside them.

use orr_shaders::build::{Build, Error, LinkPoint};

fn main() {
    build().unwrap_or_else(|e| panic!("{e}"));
}

fn build() -> Result<(), Error> {
    Build::new()
        .kernels("shaders")
        .dep("orr_terrain")
        .compile()?;
    on_meadow(Build::new())
        .kernels_of("orr_terrain.grass")
        .out_dir("grass")
        .compile()?;
    for (kernels, out) in [
        ("orr_terrain.ground", "terrain_ground"),
        ("orr_terrain.grass", "terrain_grass"),
    ] {
        on_mountains(Build::new())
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
    with_ground(with_grass(on_mountains(with_sky())))
        .out_dir("linked_terrain")
        .compile()?;
    Ok(())
}

/// `build` with orr_terrain's modules, over the ground of `grass/site.slang`.
fn on_meadow(build: Build) -> Build {
    build
        .dep("orr_terrain")
        .include_as("orr_terrain_site", "grass")
        .include_as("orr_examples", "shaders")
}

/// `build` with orr_terrain's modules, over the terrain example's land and what grows on it.
fn on_mountains(build: Build) -> Build {
    build
        .dep("orr_terrain")
        .include_as("orr_terrain_land", "terrain")
        .include_as("orr_terrain_site", "terrain")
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
