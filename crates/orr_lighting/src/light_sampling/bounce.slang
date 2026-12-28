// Per 16-pixel tile of a view, the share of its diffuse paths that should go on past their first
// vertex, from how much of the tile's noise last frame came from bounced light and how much from
// direct light (`BounceTile`).
#include "orr_root.h"
import orr_shaders.abi;
import orr_scene.gbuffer;
import orr_lighting.light_places;

// What a path past its first vertex costs over one that ends there.
static const float BOUNCE_COST = 2.0;
// The share of a frame's sums that enter the tile's means.
static const float BOUNCE_RATE = 0.15;

struct Root
{
    GBufferGpu* gbuffer;
    BounceTile* now;
    BounceTile* before;
    uint columns;
    uint rows;
    // Scales the shares.
    float scale;
    float least;
    uint reset;
    uint _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 thread: SV_DispatchThreadID)
{
    int2 size = int2(root.columns, root.rows);
    int2 t = int2(thread.xy);
    if (any(t >= size))
        return;
    uint2 pixel = min(uint2(t) * BOUNCE_TILE + BOUNCE_TILE / 2, root.gbuffer.extent - 1);
    float2 motion = root.gbuffer.motion.get<Texture2D<float2>>().Load(int3(pixel, 0)) * float2(root.gbuffer.extent);
    int2 from = clamp(int2(floor((float2(pixel) + motion) / float(BOUNCE_TILE))), int2(0), size - 1);
    BounceTile o;
    o.sums = uint4(0);
    o.means = float4(0.0, 0.0, 0.0, 1.0);
    if (root.reset == 0)
    {
        float4 s = float4(0.0);
        for (int y = -1; y <= 1; y++)
        {
            for (int x = -1; x <= 1; x++)
            {
                int2 k = clamp(from + int2(x, y), int2(0), size - 1);
                s += float4(root.before[k.y * size.x + k.x].sums);
            }
        }
        float4 means = root.before[from.y * size.x + from.x].means;
        if (s.x > 0.0)
        {
            float3 m = s.yzw / (s.x * BOUNCE_UNITS);
            means.xyz = any(means.xyz > 0.0) ? lerp(means.xyz, m, BOUNCE_RATE) : m;
        }
        o.means = means;
        float direct = max(means.y - means.x * means.x, 1e-6);
        o.means.w = clamp(root.scale * sqrt(means.z / (BOUNCE_COST * direct)), root.least, 1.0);
    }
    root.now[t.y * size.x + t.x] = o;
}
