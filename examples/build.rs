//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, orr_terrain's grass over the examples' ground (`grass/`), and orr's
//! kernels twice: with the planet's sky and medium linked, and with the surfaces of the grass and of
//! the ground under it beside them.

use orr_shaders::build::{Build, Error, LinkPoint};

fn main() {
    build().unwrap_or_else(|e| panic!("{e}"));
}

fn build() -> Result<(), Error> {
    Build::new().kernels("shaders").dep("orr").compile()?;
    on_meadow(Build::new())
        .kernels_of("orr_terrain.grass")
        .out_dir("grass")
        .compile()?;
    with_sky().out_dir("linked").compile()?;
    on_meadow(with_sky())
        .link(
            LinkPoint::Surface,
            "grass",
            "orr_terrain.grass.blade_surface",
            "BladeSurface",
        )
        .link(
            LinkPoint::Surface,
            "traced_grass",
            "orr_terrain.grass.blade_surface",
            "TracedBladeSurface",
        )
        .link(
            LinkPoint::Surface,
            "ground",
            "orr_terrain_site.ground",
            "GroundSurface",
        )
        .link(
            LinkPoint::Drawn,
            "grass",
            "orr_terrain.grass.blade_surface",
            "BladeGeometry",
        )
        .out_dir("linked_grass")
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

/// orr's kernels with `AtmosphereSky` and `AtmosphereMedium` linked.
fn with_sky() -> Build {
    let sky = "orr_atmosphere.atmosphere";
    Build::new()
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium")
}
