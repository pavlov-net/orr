//! Compiles the examples' kernels and the grass example's (`grass/`) against orr's shader roots,
//! with orr's Slang structs mapped to the Rust types orr publishes, and orr's kernels twice: with
//! the planet's sky and medium linked, and with the blade field's geometry and surface beside them.

use orr_shaders::build::{Build, Error, LinkPoint};

fn main() {
    build().unwrap_or_else(|e| panic!("{e}"));
}

/// The name `grass/`'s modules are imported under.
const GRASS: &str = "orr_examples_grass";

fn build() -> Result<(), Error> {
    Build::new().kernels("shaders").dep("orr").compile()?;
    Build::new()
        .kernels("grass")
        .prefix(GRASS)
        .include_as("orr_examples", "shaders")
        .dep("orr")
        .out_dir("grass")
        .compile()?;
    with_sky().out_dir("linked").compile()?;
    let field = format!("{GRASS}.blade_surface");
    with_sky()
        .include_as("orr_examples", "shaders")
        .include_as(GRASS, "grass")
        .link(LinkPoint::Drawn, "blades", &field, "BladeGeometry")
        .link(LinkPoint::Surface, "blades", &field, "BladeSurface")
        .out_dir("linked_blades")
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
