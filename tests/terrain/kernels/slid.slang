// How long and how tall wind leaves a blade 1 m high.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_terrain.grass.blades;

struct Root
{
    float2* blades; // per blade: its length and the height of its highest point, over its length at rest
    uint count;
    float slide;    // m: how far wind slides a tip at the most
}
ORR_ROOT(Root);

static const uint PIECES = 64;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    uint seed = pcg(id.x);
    Blade b = Blade();
    b.height = 1.0;
    b.yaw = TWO_PI * pcg_float(seed);
    BladeShape s = blade_shape(b.yaw);
    float toward = TWO_PI * pcg_float(seed + 1);
    float2 slide = float2(cos(toward), sin(toward)) * (root.slide * pcg_float(seed + 2));
    float3 sway = blade_slid(s, b.height, slide);
    float3 at = blade_point(s, b, 0.0, sway, float2(0.0));
    float ground = at.y;
    float length = 0.0;
    float top = 0.0;
    for (uint k = 1; k <= PIECES; k++)
    {
        float3 next = blade_point(s, b, 0.0, sway, float2(0.0, float(k) / float(PIECES)));
        length += distance(at, next);
        top = max(top, next.y - ground);
        at = next;
    }
    root.blades[id.x] = float2(length, top) / BLADE_LENGTH;
}
