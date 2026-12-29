// Finds, for each input pixel, the motion of the nearest surface around it, and whether the last
// frame's depth there is that surface's.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.frame;
import orr_oidn.tensor;

ORR_ROOT_INLINE(FrameRoot);

float linear_depth(uint2 p)
{
    float d = root.device_depth.get<Texture2D<float>>().Load(int3(p, 0));
    return d > 0.0 ? min(root.near / d, FLOAT_MAX) : FLOAT_MAX;
}

// `(a - b) / c`. Devices may flush the reciprocal of a depth near `FLOAT_MAX`, the sky's, to 0.
float relative_difference(float a, float b, float c)
{
    float s = c > 1e30 ? 1e-10 : 1.0;
    return (a * s - b * s) / (c * s);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void guide(uint2 p: SV_DispatchThreadID)
{
    Buffers* b = root.buffers;
    uint2 extent = b.input;
    if (any(p >= extent))
        return;
    Texture2D<float> depth_change = root.depth_change.get<Texture2D<float>>();
    float z = linear_depth(p);
    float nearest = z;
    // The nearest depth in the last frame's view.
    float expected = FLOAT_MAX;
    uint2 mover = p;
    for (int y = -1; y <= 1; ++y)
    {
        for (int x = -1; x <= 1; ++x)
        {
            uint2 q = clamped(int2(p) + int2(x, y), extent);
            float there = linear_depth(q);
            if (there < nearest)
            {
                nearest = there;
                mover = q;
            }
            expected = min(expected, there + finite(depth_change.Load(int3(q, 0))));
        }
    }
    float2 motion = pixel_motion(root, mover);

    float2 at = float2(p) + (motion + (root.jitter.zw - root.jitter.xy));
    float2 corner = floor(at);
    float2 f = at - corner;
    float valid = 0.0;
    float threshold = root.first != 0 ? 0.0 : b.disocclusion;
    for (int y = 0; y < 2; ++y)
    {
        for (int x = 0; x < 2; ++x)
        {
            // Compared as floats: the motion may lead past what an integer holds.
            float2 q = corner + float2(x, y);
            if (any(q < 0.0) || any(q >= float2(extent)))
                continue;
            float before = root.previous_depth[uint(q.y) * extent.x + uint(q.x)];
            if (abs(relative_difference(expected, before, max(before, 1e-7))) < threshold)
                valid += (x != 0 ? f.x : 1.0 - f.x) * (y != 0 ? f.y : 1.0 - f.y);
        }
    }
    uint index = p.y * extent.x + p.x;
    b.guide[index] = pack_texel(float4(motion, valid, relative_difference(z, nearest, z)));
    root.depth[index] = nearest;
}
