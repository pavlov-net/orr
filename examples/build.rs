//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, orr_terrain's grass over the examples' ground (`grass/`), and
//! orr's kernels twice: with the planet's sky and medium linked, and with the grass's geometry
//! and surface beside them.

use std::env;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Build, Error, LinkPoint, Output};

fn main() {
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let built = Build::new().and_then(|b| b.kernels(dir.join("shaders")).dep("orr").compile());
    let grass = built.and_then(|_| {
        on_meadow(Build::new()?, &dir)
            .kernels_of("orr_terrain.grass")
            .out_dir(out.join("grass"))
            .compile()
    });
    let linked = grass
        .and_then(|_| link_kernels(&dir, false))
        .and_then(|_| link_kernels(&dir, true));
    if let Err(e) = linked {
        panic!("{e}");
    }
}

/// `build` with orr_terrain's modules, over the ground of `grass/site.slang`.
fn on_meadow(build: Build, dir: &Path) -> Build {
    build
        .dep("orr_terrain")
        .include_as("orr_terrain_site", dir.join("grass"))
        .include_as("orr_examples", dir.join("shaders"))
}

/// orr's kernels with `AtmosphereSky` and `AtmosphereMedium` linked, into `linked/`; with
/// `grass`, `BladeSurface` linked too, into `linked_grass/`.
fn link_kernels(dir: &Path, grass: bool) -> Result<Output, Error> {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let sky = "orr_atmosphere.atmosphere";
    let build = Build::new()?
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium");
    if !grass {
        return build.out_dir(out.join("linked")).compile();
    }
    let blades = "orr_terrain.grass.blade_surface";
    on_meadow(build, dir)
        .out_dir(out.join("linked_grass"))
        .link(LinkPoint::Surface, "grass", blades, "BladeSurface")
        .compile()
}
