//! The terrain area: its kernels, and those of orr, orr_terrain and the area with its site and its
//! land linked.

pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/terrain/orr_shaders.rs"));
}

/// The kernels with the site of `tests/terrain/site` and the surfaces of the grass on it and of the
/// ground under it linked.
pub mod linked_grass {
    include!(concat!(
        env!("OUT_DIR"),
        "/terrain/linked_grass/orr_kernels.rs"
    ));
}

/// The kernels with the land of `tests/terrain/land` and the ground over it linked.
pub mod linked_ground {
    include!(concat!(
        env!("OUT_DIR"),
        "/terrain/linked_ground/orr_kernels.rs"
    ));
}
