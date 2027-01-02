// Probes of the clouds: the real-time march, the path-traced reference, the field at any footprint
// and the light the shadow maps let through against a march toward it.
#include "orr_root.h"
import orr_shaders.sampling;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_lighting.media;
import orr_atmosphere;

struct Root
{
    CloudsGpu* clouds;
    float4* input;
    float4* output;
    uint count;
    // Seeds the draws.
    uint batch;
    // Render space, with the ray's width in w.
    float4 eye;
}
ORR_ROOT(Root);

// The stretch inside the shell from altitude x along zenith cosine y, before the ground.
[shader("compute")]
[numthreads(64, 1, 1)]
void shell(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float2 ray = root.input[id.x].xy;
    root.output[id.x] = float4(cloud_span(root.clouds, ray.x, ray.y, positive_infinity()), 0.0, 0.0);
}

// Along each direction, the radiance the real-time march sends back and its transmittance.
[shader("compute")]
[numthreads(64, 1, 1)]
void seen(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        root.output[id.x] = march(id.x, LIT_SHARE);
}

// The share seen through the clouds along the same rays by a fine march.
[shader("compute")]
[numthreads(64, 1, 1)]
void through(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
    {
        float depth = cloud_depth(root.clouds, root.eye.xyz, root.input[id.x].xyz, positive_infinity(), 4096);
        root.output[id.x] = float4(exp(-root.clouds.broad_share * depth));
    }
}

// The real-time march with every step lit.
[shader("compute")]
[numthreads(64, 1, 1)]
void seen_all_lit(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        root.output[id.x] = march(id.x, 0.0);
}

float4 march(uint i, float least)
{
    Sampler rng = Sampler(uint2(i, 0), root.batch, 7);
    float4 jitter = rng.next4();
    MediumLayer l = clouds_seen(root.clouds, root.eye.xyz, root.input[i].xyz, positive_infinity(), root.eye.w, root.clouds.steps, jitter, least);
    return float4(l.radiance, l.transmittance.x);
}

// Along each direction, how far what the real-time march sees has moved since the last frame, and how
// far away it is.
[shader("compute")]
[numthreads(64, 1, 1)]
void moved(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    MediumLayer l = clouds_seen(root.clouds, root.eye.xyz, root.input[id.x].xyz, positive_infinity(), root.eye.w, root.clouds.steps, float4(0.5), LIT_SHARE);
    root.output[id.x] = float4(l.moved, l.distance);
}

// Along each direction, one draw of the reference.
[shader("compute")]
[numthreads(64, 1, 1)]
void reference(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    uint seed = pcg3d(uint3(id.x, root.batch, 11)).x;
    root.output[id.x] = float4(clouds_reference_sky(root.clouds, root.eye.xyz, root.input[id.x].xyz, seed), 0.0);
}

// At each point of the planet's frame, given as a unit zenith with the altitude in w: the
// extinction seen `eye.w` wide.
[shader("compute")]
[numthreads(64, 1, 1)]
void extinction(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float4 at = root.input[id.x];
    PlanetPoint p = { at.xyz, at.w };
    root.output[id.x] = float4(cloud_extinction(root.clouds, p, root.eye.w), 0.0, 0.0, 0.0);
}

// Endpoints of a chord one coarse noise tile long along a tile axis, at equal altitude.
[shader("compute")]
[numthreads(64, 1, 1)]
void tile(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    CloudsGpu* c = root.clouds;
    float4 at = root.input[id.x];
    float3 axis = c.noise_turn[(id.x / 2) % 3].xyz;
    float3 x, y;
    orthonormal_basis(axis, x, y);
    float half_chord = 0.5 / (c.scales[0].x * (c.atmosphere.planet_radius + at.w));
    float3 up = sqrt(1.0 - half_chord * half_chord) * (at.x * x + at.y * y) + at.z * half_chord * axis;
    PlanetPoint p = { up, at.w };
    root.output[id.x] = float4(cloud_extinction(c, p, root.eye.w), 0.0, 0.0, 0.0);
}

// At each point as `extinction` takes it, how far the ground raised its air, how far it moved it along
// the ground, and the share of the sun it leaves there.
[shader("compute")]
[numthreads(64, 1, 1)]
void relief(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    CloudsGpu* c = root.clouds;
    float4 at = root.input[id.x];
    PlanetPoint p = { at.xyz, at.w };
    PlanetPoint from = without_ground(c, p);
    root.output[id.x] = float4(p.altitude - from.altitude, length(p.up - from.up) * c.atmosphere.planet_radius, ground_light(c, p), 0.0);
}

// At each point as `extinction` takes it, its extinction and whether the bounds of a point `eye.x` m
// away, in a direction drawn by index, allow it.
[shader("compute")]
[numthreads(64, 1, 1)]
void bounds(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    CloudsGpu* c = root.clouds;
    float4 at = root.input[id.x];
    PlanetPoint p = { at.xyz, at.w };
    float3 x, y;
    orthonormal_basis(p.up, x, y);
    float turn = TWO_PI * unit_float(pcg3d(uint3(id.x, root.batch, 19)).x);
    float angle = root.eye.x / c.atmosphere.planet_radius;
    PlanetPoint from = { cos(angle) * p.up + sin(angle) * (cos(turn) * x + sin(turn) * y), p.altitude };
    float share = (p.altitude - c.bottom) / (c.top - c.bottom);
    root.output[id.x] = float4(cloud_extinction(c, p, root.eye.w), cloud_bounds(c, from, root.eye.x).holds(share, share) ? 1.0 : 0.0, 0.0, 0.0);
}

// With the sun overhead, the sunlight at the shared corner of four texels and at their centers.
[shader("compute")]
[numthreads(64, 1, 1)]
void sunlight(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    CloudsGpu* c = root.clouds;
    ShadowFrame* f = c.frame;
    float2 xy = root.input[id.x].xy * f.levels[0].w;
    float3 p = root.eye.xyz + xy.x * f.across.xyz + xy.y * f.along.xyz;
    root.output[id.x] = float4(cloud_light(c, p, f.to_sun.xyz), cloud_shadow(c, p, planet_point(c.atmosphere, p)).w, 0.0, 0.0);
}

// The change in the air's in-scattering per unit illuminance from the sun in direction `eye`.
[shader("compute")]
[numthreads(64, 1, 1)]
void returned(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    uint64_t data = (uint64_t)root.clouds;
    float3 p = root.input[id.x].xyz;
    float3 sun = root.eye.xyz;
    float3 sky = CloudyAir.multiple_scattering(data, p, sun, sun);
    float3 clear = AtmosphereMedium.multiple_scattering((uint64_t)root.clouds.atmosphere, p, sun, sun);
    root.output[id.x] = float4(sky - clear, 0.0);
}

// At each render-space point, the clouds' optical depth toward unit `eye` and that of the column
// over and under it: each from the maps, then marched.
[shader("compute")]
[numthreads(64, 1, 1)]
void shadow(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float3 p = root.input[id.x].xyz;
    CloudsGpu* c = root.clouds;
    PlanetPoint at = planet_point(c.atmosphere, p);
    float3 mapped = cloud_shadow(c, p, at).xyz;
    float3 base = p - at.up * at.altitude;
    root.output[id.x] = float4(mapped.x, cloud_depth(c, p, root.eye.xyz, positive_infinity(), 400),
                               mapped.z, cloud_depth(c, base, at.up, positive_infinity(), 400));
}

// From render-space point `input` along a direction drawn by index, what a reference path asks of the
// medium: whether a flight in green passes w m, the green light its shadow ray finds let through, the
// share a fine march lets through, and what the path weighs by where the flight scatters.
[shader("compute")]
[numthreads(64, 1, 1)]
void flights(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    uint64_t data = (uint64_t)root.clouds;
    float3 p = root.input[id.x].xyz;
    float t = root.input[id.x].w;
    uint3 h = pcg3d(uint3(id.x, 5, 13));
    float3 d = direction_about(float3(0.0, 1.0, 0.0), 2.0 * unit_float(h.x) - 1.0, TWO_PI * unit_float(h.y));
    uint3 g = pcg3d(uint3(id.x, root.batch, 17));
    uint3 k = pcg3d(g);
    float3 passed;
    float s = CloudyAir.flight(data, p, d, t, 1, unit_float(g.x), k.x ^ g.y, passed);
    float3 end = p + d * min(s, t);
    MediumPoint m = CloudyAir.flight_point(data, end);
    float pdf;
    float3 to = CloudyAir.sample_phase(data, m, d, float3(unit_float(k.x), unit_float(k.y), unit_float(k.z)), pdf);
    float3 weight = CloudyAir.phase(data, m, dot(to, d)) * m.sigma_s / (pdf * m.sigma_t);
    // Offset by batch, or every frame's shadow ray would draw the same.
    float3 from = p + d * (1e-2 * unit_float(g.z));
    // Every batch marches the same, so the first does it for all.
    float share = 0.0;
    if (root.batch == 0)
        share = CloudyAir.transmittance(data, p, d, t).y * exp(-root.clouds.broad_share * cloud_depth(root.clouds, p, d, t, 2048));
    root.output[id.x] = float4(s >= t ? 1.0 : 0.0, clear_transmittance<CloudyAir>(data, from, d, t, true).y, share, max_component(weight));
}
