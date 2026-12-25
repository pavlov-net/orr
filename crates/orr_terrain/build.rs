//! Compiles the crate's kernels over the level site in `flat/`, for which each dependent that
//! grows grass gives its own, and publishes the Rust types of their Slang structs. With the `link-check` feature it also links the blades'
//! geometry and surface into orr's kernels, as a consumer's build does.

use std::env;
use std::path::PathBuf;

use orr_shaders::build::{Build, LinkPoint};

fn main() {
    let dir = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let src = dir.join("src");
    let out = Build::new().and_then(|b| {
        b.kernels(&src)
            .stand_in("orr_terrain_site", dir.join("flat"))
            .dep("orr")
            .publish_types("::orr_terrain::gpu")
            .compile()
    });
    if let Err(e) = out {
        panic!("{e}");
    }
    if env::var_os("CARGO_FEATURE_LINK_CHECK").is_none() {
        return;
    }
    let linked = Build::new().and_then(|b| {
        b.include_as("orr_terrain", &src)
            .stand_in("orr_terrain_site", dir.join("flat"))
            .dep("orr")
            .link(
                LinkPoint::Surface,
                "grass",
                "orr_terrain.grass.blade_surface",
                "BladeSurface",
            )
            .out_dir(PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("link-check"))
            .compile()
    });
    if let Err(e) = linked {
        panic!("{e}");
    }
}
