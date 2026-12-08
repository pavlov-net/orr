// Device features a kernel's code is compiled for. A variant with micromaps or cooperative
// vectors (`orr_shaders::Variant`) links a module that exports the matching constant as true
// for SPIR-V, and its code then needs the feature. Code guarded by a false one compiles out.
module features;

/// Rays carry RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, and ray queries see micromaps.
public extern static const bool MICROMAPS = false;
/// Kernels decode neural textures with cooperative vectors.
public extern static const bool COOPERATIVE_VECTORS = false;
