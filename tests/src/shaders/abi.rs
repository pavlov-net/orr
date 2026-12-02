//! Kernels over `orr_shaders.abi`, `orr_shaders.trace` and `orr_shaders.atomic`, which
//! `ORR_METAL_CHECK=1` also compiles to MSL: the build passing is the check. The kernels under
//! `asserts` link `ASSERTS = true`.

/// The kernels of `shaders/abi/kernels`, built without asserts.
pub mod kernels {
    include!(concat!(env!("OUT_DIR"), "/shaders/abi/orr_shaders.rs"));
}

/// The kernels of `shaders/abi/asserts`, built with asserts and their debug info in sidecars.
pub mod asserts {
    include!(concat!(
        env!("OUT_DIR"),
        "/shaders/abi-asserts/orr_shaders.rs"
    ));
}
