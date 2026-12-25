//! Publishes the shader roots, link points and Rust types of orr's crates, so consumers'
//! builds read `DEP_ORR_SHADER_DIRS`, `DEP_ORR_LINK_POINTS` and `DEP_ORR_TYPES`, and, for a
//! consumer that can't see orr's features, `DEP_ORR_DLSS` where orr has DLSS.

use std::env;

fn main() {
    let moved = [
        ("::orr_scene", "::orr::scene"),
        ("::orr_lighting", "::orr::lighting"),
        ("::orr_gpu", "::orr::gpu"),
        ("::orr_pack", "::orr::pack"),
    ];
    if env::var_os("CARGO_FEATURE_DLSS").is_some()
        && env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple")
    {
        println!("cargo::metadata=dlss=1");
    }
    if let Err(e) = orr_shaders::build::publish_union(&["orr_scene", "orr_lighting"], &moved) {
        panic!("{e}");
    }
}
