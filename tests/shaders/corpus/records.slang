// Records shared by several kernels; generated once into `types`.
// Mapped to a hand-written Rust type by `extern_type`.
public struct Material
{
    float3 base_color;
    float roughness;
    uint base_color_tex;
    uint sampler_index;
    half2 uv_scale;
}

public struct Instance
{
    float3x4 world_from_local;
    uint material;
    uint flags;
}

public struct Batch
{
    Material* material;
    uint first;
    uint count;
}

public struct Pair<T>
{
    T first;
    T second;
}
