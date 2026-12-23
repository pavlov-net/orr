/// Grooms as kernels read them in place: the tables of `orr_pack::groom::Strands`.
module groom;

import orr_shaders.packing;

/// A point of a strand.
public struct StrandVertex
{
    float3 position; ///< at rest, model space
    float radius;    ///< the strand's radius there, m
}

/// The skeleton joints that move a point.
public struct StrandInfluence
{
    uint4 joints;   ///< joint indices
    float4 weights; ///< each joint's weight
}

/// Entry `i` of a groom's skin table.
public StrandInfluence strand_influence(uint2* skin, uint i)
{
    uint2 joints = skin[2 * i];
    StrandInfluence s;
    s.joints = uint4(joints.x & 0xffff, joints.x >> 16, joints.y & 0xffff, joints.y >> 16);
    s.weights = unpack_unorm4x16(skin[2 * i + 1]);
    return s;
}
