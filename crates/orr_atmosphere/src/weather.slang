// The weather map: where on the planet clouds are, how high they reach and what kind they are.
//
// Cover is a field of mean 0 and variance about 1 plus a climate by latitude: a band of towers at
// the equator, clear air over the subtropics with sheets of low cloud at places, and storm tracks
// where cyclones wind the field into spirals. The field is noise on the unit sphere, warped by
// slower noise so its edges stretch into fronts.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_atmosphere.clouds;

static const uint STORMS = 48;

struct Root
{
    WImage2D<float4> weather;
    // The most of the map in each block, and of that around it (`WEATHER_REACH`).
    WImage2D<float4> blocks_store;
    TextureIndex blocks;
    WImage2D<float4> bounds;
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

float3 gradient_at(int3 cell, uint seed)
{
    uint3 h = pcg3d(uint3(cell) ^ uint3(seed, seed * 0x9E3779B9u, seed * 0x85EBCA6Bu));
    float z = 2.0 * unit_float(h.x) - 1.0;
    float phi = TWO_PI * unit_float(h.y);
    float s = sqrt(max(1.0 - z * z, 0.0));
    return float3(s * cos(phi), s * sin(phi), z);
}

// Gradient noise, whose variance over space is about 1/12, scaled to 1.
float noise(float3 p, uint seed)
{
    int3 cell = int3(floor(p));
    float3 f = p - floor(p);
    float3 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float v[8];
    [ForceUnroll]
    for (uint i = 0; i < 8; ++i)
    {
        int3 corner = int3(int(i & 1), int((i >> 1) & 1), int(i >> 2));
        v[i] = dot(gradient_at(cell + corner, seed), f - float3(corner));
    }
    float4 x = lerp(float4(v[0], v[2], v[4], v[6]), float4(v[1], v[3], v[5], v[7]), w.x);
    float2 y = lerp(x.xz, x.yw, w.y);
    return 3.5 * lerp(y.x, y.y, w.z);
}

// `octaves` of noise, each finer by 2 and weaker by `gain`, scaled to variance 1.
float fractal(float3 p, uint octaves, float gain, uint seed)
{
    float sum = 0.0;
    float power = 0.0;
    float weight = 1.0;
    for (uint i = 0; i < octaves; ++i)
    {
        sum += weight * noise(p, seed + i);
        power += weight * weight;
        weight *= gain;
        // Turned between octaves, so their lattices do not line up.
        p = 2.03 * float3(0.8 * p.x + 0.6 * p.y, 0.8 * p.y - 0.6 * p.x, p.z) + 17.3;
    }
    return sum / sqrt(power);
}

// `d` turned about unit `axis` by `angle`.
float3 turned(float3 d, float3 axis, float angle)
{
    float s = sin(angle);
    float k = cos(angle);
    return d * k + cross(axis, d) * s + axis * dot(axis, d) * (1.0 - k);
}

float bell(float x, float middle, float width)
{
    float t = (x - middle) / width;
    return exp(-t * t);
}

groupshared float4 group_texels[WEATHER_BLOCK * WEATHER_BLOCK];

[shader("compute")]
[numthreads(WEATHER_BLOCK, WEATHER_BLOCK, 1)]
void main(uint3 id: SV_DispatchThreadID, uint3 group: SV_GroupID, uint index: SV_GroupIndex)
{
    float2 uv = (float2(id.xy) + 0.5) / float2(WEATHER_WIDTH, WEATHER_HEIGHT);
    float longitude = (uv.x - 0.5) * TWO_PI;
    float polar = uv.y * PI;
    float3 d = float3(sin(polar) * cos(longitude), sin(polar) * sin(longitude), cos(polar));
    float3 at = d;
    uint seed = root.seed;

    // Cyclones: air within reach turns about each eye, faster toward it, which winds the field.
    float storm = 0.0;
    float eye = 0.0;
    for (uint i = 0; i < STORMS; ++i)
    {
        uint3 h = pcg3d(uint3(i, seed, 0x51u));
        uint3 g = pcg3d(h);
        float side = (i & 1) == 0 ? 1.0 : -1.0;
        float latitude = side * radians(lerp(34.0, 66.0, unit_float(h.x)));
        float around = TWO_PI * unit_float(h.y);
        float3 center = float3(cos(latitude) * cos(around), cos(latitude) * sin(around), sin(latitude));
        float reach = lerp(0.05, 0.16, unit_float(h.z));
        float far = length(d - center) / reach;
        if (far > 3.0)
            continue;
        float hold = exp(-far * far);
        // Logarithmic arms, which close in on the eye.
        float wind = side * lerp(2.0, 4.5, unit_float(g.x)) * hold * -log(far + 0.06);
        at = turned(at, center, wind);
        // One arm of cloud, with the cold front trailing from it toward the equator.
        float3 east = normalize(cross(float3(0.0, 0.0, 1.0), center));
        float3 north = cross(center, east);
        float angle = atan2(dot(d - center, north), dot(d - center, east));
        // Dry air wound in behind it, which fades with distance as the arm does.
        float arm = 0.5 + 0.5 * cos(angle + side * 3.2 * log(far + 0.12) + TWO_PI * unit_float(g.y));
        storm += hold * smoothstep(0.0, 0.35, far) * (2.4 * arm * arm - 0.9) + 0.7 * bell(far, 0.0, 0.3);
        eye += unit_float(g.z) > 0.7 ? bell(far, 0.0, 0.03) : 0.0;
    }

    float3 slow = float3(fractal(at * 3.0, 3, 0.5, seed + 100), fractal(at * 3.0 + 7.7, 3, 0.5, seed + 110), fractal(at * 3.0 + 3.1, 3, 0.5, seed + 120));
    float3 warped = at + 0.10 * slow;
    float3 fine = float3(fractal(at * 14.0, 3, 0.5, seed + 130), fractal(at * 14.0 + 5.2, 3, 0.5, seed + 140), fractal(at * 14.0 + 9.4, 3, 0.5, seed + 150));
    warped += 0.018 * fine;
    // Stretched along the parallels, as winds draw clouds out.
    float3 stretched = warped * float3(1.0, 1.0, 1.7);
    float field = fractal(stretched * 5.0, 8, 0.62, seed + 200);

    float latitude = degrees(0.5 * PI - polar);
    float north = abs(latitude);
    float wander = 5.0 * fractal(d * 2.0, 2, 0.5, seed + 300);
    float tropics = bell(latitude + wander, 6.0, 8.0);
    float dry = bell(north + wander, 24.0, 10.0);
    float tracks = smoothstep(32.0, 46.0, north + wander);
    float sheets = smoothstep(0.3, 1.3, fractal(d * 4.0 + 31.0, 3, 0.5, seed + 310));

    float cover = 1.15 * field - 0.55 + 0.6 * tropics - 0.9 * dry * (1.0 - sheets) + 0.35 * tracks + 0.9 * storm - 6.0 * eye;
    // Cumulus fields and towers in the warm air, sheets under fronts and off the subtropical coasts.
    float convective = saturate(1.0 - 0.75 * tracks - 0.9 * dry * sheets + 0.5 * fractal(warped * 9.0, 3, 0.5, seed + 320));
    float reach = 0.13 + 0.09 * saturate(0.5 + 0.5 * fractal(warped * 12.0, 4, 0.6, seed + 330))
        + 0.55 * tropics * smoothstep(0.4, 1.8, cover) + 0.35 * tracks * smoothstep(0.2, 1.6, cover) + 0.2 * saturate(storm);
    reach = lerp(reach, 0.12, dry * sheets);
    // Within a front, local lift groups the billows into banks below the
    // same ceiling. Sinking air leaves shallow, broken cloud between them.
    cover += 0.45 * fractal(d * 64.0, 3, 0.5, seed + 350);
    // Ice in long fibers, over the storms' outflow and the towers.
    float3 fibers = warped * float3(1.0, 1.0, 5.0);
    float ice = saturate(0.32 + 0.30 * fractal(fibers * 7.0, 7, 0.68, seed + 340) + 0.18 * storm + 0.12 * tropics - 0.12 * dry);
    float4 texel = float4(saturate(cover / 8.0 + 0.5), saturate(reach), ice, convective);
    root.weather.store(id.xy, texel);

    group_texels[index] = texel;
    GroupMemoryBarrierWithGroupSync();
    if (index != 0)
        return;
    float4 most = texel;
    for (uint i = 1; i < WEATHER_BLOCK * WEATHER_BLOCK; ++i)
        most = max(most, group_texels[i]);
    root.blocks_store.store(group.xy, most);
}

// The most of the weather map over each block and everything within `WEATHER_REACH` of it over the
// ground, with the texels a filtered look there reads.
[shader("compute")]
[numthreads(8, 8, 1)]
void bounds(uint3 id: SV_DispatchThreadID)
{
    int2 size = int2(WEATHER_WIDTH, WEATHER_HEIGHT) / int(WEATHER_BLOCK);
    // Longitudes close in toward the poles: how far the reach goes along the block's parallel
    // nearest one, in texels.
    float texel = PI / float(WEATHER_HEIGHT);
    float nearest = float(min(int(id.y), size.y - 1 - int(id.y)) * int(WEATHER_BLOCK)) * texel;
    float reach = sin(float(WEATHER_REACH) * texel) / max(sin(nearest), 1e-6);
    int wide = size.x / 2;
    if (reach < 1.0)
        wide = min(int(ceil((asin(reach) / texel + 1.0) / float(WEATHER_BLOCK))), wide);
    int count = min(2 * wide + 1, size.x);
    Texture2D<float4> blocks = root.blocks.get<Texture2D<float4>>();
    float4 most = float4(0.0);
    for (int y = max(int(id.y) - 1, 0); y <= min(int(id.y) + 1, size.y - 1); ++y)
        for (int i = 0; i < count; ++i)
            most = max(most, blocks.Load(int3((int(id.x) - wide + i + size.x) % size.x, y, 0)));
    root.bounds.store(id.xy, most);
}
