// Device features a kernel's code is compiled for. A variant with one of them
// (`orr_shaders::Variant`) links a module that exports the matching constant as true for
// SPIR-V, and its code then needs the feature. Code guarded by a false one compiles out.
module features;

/// Rays carry RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, and ray queries see micromaps.
public extern static const bool MICROMAPS = false;
/// Kernels decode neural textures with cooperative vectors.
public extern static const bool COOPERATIVE_VECTORS = false;
/// Networks that learn while frames render run and learn with cooperative vectors.
public extern static const bool COOPERATIVE_VECTOR_TRAINING = false;
/// Hits report clusters of the device's own cluster acceleration structures. Otherwise orr_gpu
/// stands plain triangle structures in for them, and a hit finds its cluster in memory
/// (`Tlas.cluster_triangle`), and ray tracing pipelines use no hit objects, which the devices with
/// the structures have (`pipeline.portable.slang`).
public extern static const bool CLUSTER_STRUCTURES = false;
/// The device adds an f32 to one in memory in one atomic (`atomic.atomic_add_f32`).
public extern static const bool FLOAT_ATOMIC_ADD = false;
