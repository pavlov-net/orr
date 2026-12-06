// Device features a build compiles kernels for. A build with `Build::omm(true)` or
// `Build::neural(true)` links a module that exports the matching constant as true for SPIR-V,
// and pipelines from its modules then need the feature. Code guarded by a false one compiles
// out.
module features;

// Rays carry RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, and ray queries see micromaps.
public extern static const bool MICROMAPS = false;
// Kernels decode neural textures with cooperative vectors.
public extern static const bool COOPERATIVE_VECTORS = false;
