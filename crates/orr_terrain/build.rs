//! Compiles the crate's kernels over the level site and land in `flat/`, for which each dependent
//! gives its own, and publishes the Rust types of their Slang structs.

use orr_shaders::build::Build;

fn main() {
    Build::new()
        .kernels("src")
        .stand_in("orr_terrain_site", "flat")
        .stand_in("orr_terrain_land", "flat")
        .dep("orr")
        .publish_types("::orr_terrain::gpu")
        .compile()
        .unwrap_or_else(|e| panic!("{e}"));
}
