//! The terrain area: orr_terrain's kernels over the area's own ground and land.

/// The field of grass's kernels over `tests/terrain/site`.
pub mod grass {
    include!(concat!(env!("OUT_DIR"), "/terrain/grass/orr_shaders.rs"));
}

/// The area's kernels.
pub mod shaders {
    include!(concat!(env!("OUT_DIR"), "/terrain/orr_shaders.rs"));
}

/// The ground's kernel over `tests/terrain/land`.
pub mod ground {
    include!(concat!(env!("OUT_DIR"), "/terrain/ground/orr_shaders.rs"));
}

/// orr's kernels with that ground linked.
pub mod linked {
    include!(concat!(env!("OUT_DIR"), "/terrain/linked/orr_kernels.rs"));
}

/// The area's kernels with that ground linked.
pub mod seen {
    include!(concat!(env!("OUT_DIR"), "/terrain/seen/orr_kernels.rs"));
}
