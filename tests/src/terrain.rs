//! The terrain area: its kernels, and orr_terrain's and orr's over its ground and land.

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

/// The ground's kernels over `tests/terrain/land`.
pub mod ground {
    include!(concat!(env!("OUT_DIR"), "/terrain/ground/orr_shaders.rs"));
}

/// orr's kernels with that ground linked.
pub mod linked_ground {
    include!(concat!(
        env!("OUT_DIR"),
        "/terrain/linked_ground/orr_kernels.rs"
    ));
}

/// The area's kernels with that ground linked.
pub mod seen {
    include!(concat!(env!("OUT_DIR"), "/terrain/seen/orr_kernels.rs"));
}
