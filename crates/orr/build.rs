//! Publishes the shader roots, link points and Rust types of orr's crates, so consumers'
//! builds read `DEP_ORR_SHADER_DIRS`, `DEP_ORR_LINK_POINTS` and `DEP_ORR_TYPES`, and passes on
//! orr_output's `dlss` as `DEP_ORR_DLSS`.

fn main() {
    if std::env::var_os("DEP_ORR_OUTPUT_DLSS").is_some() {
        println!("cargo::metadata=dlss=1");
    }
    let moved = [
        ("::orr_scene", "::orr::scene"),
        ("::orr_lighting", "::orr::lighting"),
        ("::orr_gpu", "::orr::gpu"),
        ("::orr_pack", "::orr::pack"),
    ];
    if let Err(e) = orr_shaders::build::publish_union(&["orr_scene", "orr_lighting"], &moved) {
        panic!("{e}");
    }
}
