/// Fields of Gaussian splats as kernels read them: the records of `orr_pack::splats`.
module splats;

/// One splat of a field, in the field's space.
public struct SplatGpu
{
    float3 position;      ///< its center
    uint2 rotation;       ///< the unit quaternion of its axes, 4x snorm16
    float3 scale;         ///< its standard deviations along them
    uint2 color;          ///< its color before the harmonics, 3x f16, and its opacity at the center, unorm16
}
