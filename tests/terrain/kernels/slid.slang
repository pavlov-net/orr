// How long and how tall wind leaves a blade 1 m high, and how far it strays from its chord.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_terrain.grass.blades;

struct Root
{
    // per blade: its length and the height of its highest point, over its length at rest, and its
    // farthest from the chord of its root and tip, over `blade_sag`
    float3* blades;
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
    float3 root_at = at;
    float3 chord = normalize(blade_point(s, b, 0.0, sway, float2(0.0, 1.0)) - root_at);
    float reach = 0.0;
    float top = 0.0;
    float stray = 0.0;
    for (uint k = 1; k <= PIECES; k++)
    {
        float3 next = blade_point(s, b, 0.0, sway, float2(0.0, float(k) / float(PIECES)));
        reach += distance(at, next);
        top = max(top, next.y - root_at.y);
        stray = max(stray, length(cross(next - root_at, chord)));
        at = next;
    }
    root.blades[id.x] = float3(float2(reach, top) / BLADE_LENGTH, stray / blade_sag(s, b, 0.0, sway));
}
