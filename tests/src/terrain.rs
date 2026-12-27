//! The terrain area: its kernels, and orr_terrain's and orr's over its ground.

pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/terrain/orr_shaders.rs"));
}

/// The field of grass's kernels over `tests/terrain/site`.
pub mod grass {
    include!(concat!(env!("OUT_DIR"), "/terrain/grass/orr_shaders.rs"));
}

/// orr's kernels with the surfaces of the grass and of the ground under it linked.
pub mod linked_grass {
    include!(concat!(
        env!("OUT_DIR"),
        "/terrain/linked_grass/orr_kernels.rs"
    ));
}
