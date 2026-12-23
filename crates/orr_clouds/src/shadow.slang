// The sun shadow maps: along each texel's line toward the sun, the altitudes down to which the clouds'
// optical depth from space reaches `cloud_shadow_depth`, its whole optical depth, and that of the column
// whose top it passes.
//
// `frame` places the maps: planes through the planet's center facing the first folded light, each
// level centered on the clouds nearest the focus and snapped to its texels. `map` marches the lines.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_scene.tables;
import orr_atmosphere.atmosphere;
import orr_clouds.clouds;

struct Root
{
    CloudsGpu* clouds;
    ShadowFrame* frame;
    WImage2DArray<float4> shadow;
    // Width of the nearest map, m.
    float nearest;
    // Steps along a line.
    uint steps;
    uint _pad0;
    // The focus's zenith, and the altitude in the clouds' shell nearest to it, m.
    float4 focus;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void frame(uint3 id: SV_DispatchThreadID)
{
    AtmosphereGpu* a = root.clouds.atmosphere;
    ShadowFrame f = {};
    if (a.fold.folded_count > 0)
    {
        float3 s = a.fold.folded_direction[0].xyz;
        float3 x, y;
        orthonormal_basis(s, x, y);
        f.to_sun = float4(s, 1.0);
        f.across = float4(x, 0.0);
        f.along = float4(y, 0.0);
        float2 at = (a.planet_radius + root.focus.w) * float2(dot(root.focus.xyz, x), dot(root.focus.xyz, y));
        for (uint i = 0; i < SHADOW_LEVELS; ++i)
        {
            bool whole = i + 1 == SHADOW_LEVELS;
            // The last map holds the planet and its air.
            float width = whole ? 2.0 * (a.planet_radius + root.clouds.top) * float(SHADOW_SIZE) / float(SHADOW_SIZE - 4)
                                : root.nearest * float(1u << (2 * i));
            float texel = width / float(SHADOW_SIZE);
            f.levels[i] = float4(whole ? float2(0.0) : round(at / texel) * texel, width, texel);
        }
    }
    *root.frame = f;
}

// The share of the shell's height at share `t` of a march through it: finer toward the ground, where
// most clouds are.
float height_at(float t)
{
    return pow(t, 1.6);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void map(uint3 id: SV_DispatchThreadID)
{
    CloudsGpu* c = root.clouds;
    AtmosphereGpu* a = c.atmosphere;
    ShadowFrame* f = root.frame;
    float4 level = f.levels[id.z];
    float2 at = level.xy + (float2(id.xy) + 0.5 - 0.5 * float(SHADOW_SIZE)) * level.w;
    float across = dot(at, at);
    float outer = a.planet_radius + c.top;
    // Depths the line never reaches lie at the clouds' base.
    float altitudes[SHADOW_DEPTHS];
    [ForceUnroll]
    for (uint k = 0; k < SHADOW_DEPTHS; ++k)
        altitudes[k] = c.bottom;
    float depth = 0.0;
    float column = 0.0;
    if (f.to_sun.w > 0.0 && across < outer * outer)
    {
        float inner = a.planet_radius + c.bottom;
        float from = sqrt(outer * outer - across);
        // Down to the clouds' base, or on the limb to the line's lowest point.
        float to = across < inner * inner ? sqrt(inner * inner - across) : 0.0;
        float3 base = at.x * f.across.xyz + at.y * f.along.xyz;
        uint next = 0;
        float above = from;
        for (uint i = root.steps; i-- > 0;)
        {
            float below = to + (from - to) * height_at(float(i) / float(root.steps));
            float dt = above - below;
            float3 q = base + 0.5 * (above + below) * f.to_sun.xyz;
            float r = length(q);
            PlanetPoint p = { q / r, r - a.planet_radius };
            float more = cloud_extinction(c, p, max(level.w, 0.5 * dt)) * dt;
            while (next < SHADOW_DEPTHS && more > 0.0 && cloud_shadow_depth(next) <= depth + more)
            {
                float s = above - dt * (cloud_shadow_depth(next) - depth) / more;
                altitudes[next] = sqrt(across + s * s) - a.planet_radius;
                ++next;
            }
            depth += more;
            above = below;
        }

        float3 up = (base + from * f.to_sun.xyz) / outer;
        float high = 1.0;
        for (uint i = root.steps; i-- > 0;)
        {
            float low = height_at(float(i) / float(root.steps));
            float rise = (high - low) * (c.top - c.bottom);
            PlanetPoint p = { up, c.bottom + 0.5 * (high + low) * (c.top - c.bottom) };
            column += cloud_extinction(c, p, max(level.w, 0.5 * rise)) * rise;
            high = low;
        }
    }
    uint layer = id.z * SHADOW_LAYERS;
    root.shadow.store(uint3(id.xy, layer), float4(altitudes[0], altitudes[1], altitudes[2], altitudes[3]));
    root.shadow.store(uint3(id.xy, layer + 1), float4(altitudes[4], altitudes[5], altitudes[6], altitudes[7]));
    root.shadow.store(uint3(id.xy, layer + 2), float4(altitudes[8], altitudes[9], depth, column));
}
