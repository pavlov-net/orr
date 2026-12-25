//! Compiles the examples' kernels against orr's shader roots, with orr's Slang structs mapped to
//! the Rust types orr publishes, orr_terrain's grass over the examples' ground (`grass/`) and its
//! ground over the terrain example's land (`terrain/`) and the nvidia-forest example's
//! (`nvidia-forest/land/`), and orr's kernels four times: with the planet's sky and medium linked, and
//! with the grass's surface or either ground beside them.

use std::env;
use std::path::{Path, PathBuf};

use orr_shaders::build::{Build, Error, LinkPoint, Output};

fn main() {
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let built =
        Build::new().and_then(|b| b.kernels(dir.join("shaders")).dep("orr_terrain").compile());
    let grass = built.and_then(|_| {
        on_meadow(Build::new()?, &dir)
            .kernels_of("orr_terrain.grass")
            .out_dir(out.join("grass"))
            .compile()
    });
    let ground = grass.and_then(|_| {
        on_land(Build::new()?, &dir, "terrain")
            .kernels_of("orr_terrain.ground")
            .out_dir(out.join("ground"))
            .compile()
    });
    let ground = ground.and_then(|_| {
        on_land(Build::new()?, &dir, FOREST_LAND)
            .kernels_of("orr_terrain.ground")
            .out_dir(out.join("forest_ground"))
            .compile()?;
        on_land(Build::new()?, &dir, FOREST_LAND)
            .kernels_of("orr_terrain.grass")
            .out_dir(out.join("forest_grass"))
            .compile()
    });
    let linked = ground
        .and_then(|_| link_kernels(&dir, With::Sky))
        .and_then(|_| link_kernels(&dir, With::Grass))
        .and_then(|_| link_kernels(&dir, With::Ground("terrain", "linked_ground")))
        .and_then(|_| link_kernels(&dir, With::Ground(FOREST_LAND, "linked_forest")));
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

/// `build` with the grass's surface linked.
fn with_grass(build: Build) -> Build {
    build.link(
        LinkPoint::Surface,
        "grass",
        "orr_terrain.grass.blade_surface",
        "BladeSurface",
    )
}

/// The folder of the nvidia-forest example's land.
const FOREST_LAND: &str = "nvidia-forest/land";

/// `build` with orr_terrain's modules, over the land in the folder `land` and what grows on it by
/// the `site.slang` there, if any.
fn on_land(build: Build, dir: &Path, land: &str) -> Build {
    build
        .dep("orr_terrain")
        .include_as("orr_terrain_land", dir.join(land))
        .include_as("orr_terrain_site", dir.join(land))
        .include_as("orr_examples", dir.join("shaders"))
}

/// What is linked into orr's kernels.
#[derive(Clone, Copy)]
enum With {
    /// `AtmosphereSky` and `AtmosphereMedium`, into `linked/`.
    Sky,
    /// These and the grass's surface, into `linked_grass/`.
    Grass,
    /// The sky, the medium and the ground's surface and displacement over the land in the first
    /// folder, into the second, and the grass's surface in the forest.
    Ground(&'static str, &'static str),
}

fn link_kernels(dir: &Path, with: With) -> Result<Output, Error> {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let sky = "orr_atmosphere.atmosphere";
    let build = Build::new()?
        .dep("orr_atmosphere")
        .link(LinkPoint::Environment, "sky", sky, "AtmosphereSky")
        .link(LinkPoint::Medium, "air", sky, "AtmosphereMedium");
    let build = match with {
        With::Sky => build.out_dir(out.join("linked")),
        With::Grass => with_grass(on_meadow(build, dir).out_dir(out.join("linked_grass"))),
        With::Ground(land, to) => {
            let build = on_land(build, dir, land).out_dir(out.join(to));
            let build = if land == FOREST_LAND {
                with_grass(build)
            } else {
                build
            };
            build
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
        }
    };
    build.compile()
}
