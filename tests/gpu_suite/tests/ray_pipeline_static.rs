//! The ray pipeline tests on a device that links each pipeline's stages into its launch
//! kernels statically, as Metal's capture layer needs. In its own process for its own device.

#[path = "ray_pipeline.rs"]
mod cases;
