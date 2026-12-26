//! The terrain area: orr_terrain's kernels over the area's own ground.

/// The field of grass's kernels over `tests/terrain/site`.
pub mod grass {
    include!(concat!(env!("OUT_DIR"), "/terrain/grass/orr_shaders.rs"));
}
