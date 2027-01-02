// Probes of the atmosphere module: LUT parameterization round trips, altitudes, LUT texels,
// the sky-view LUT integrated over the upper hemisphere, `AtmosphereSky` directly and as
// lighting bakes it, the night background, a light's disc seen through the atmosphere, and
// `AtmosphereMedium` as lighting's segments and froxels read it.
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.lights;
import orr_lighting;
import orr_lighting.light_sampling;
import orr_atmosphere;

struct Root
{
    AtmosphereGpu* atmosphere;
    float4* input;
    float4* output;
    uint count;
    // Transmittance or multiple-scattering layer; sky-view LUT.
    uint layer;
    // Light direction, or the eye in render space.
    float4 light;
    // The light's Rec.2020 illuminance.
    float4 color;
    // Lighting's `LightSetGpu`, for `disc`.
    uint64_t set;
    uint64_t _pad0;
}
ORR_ROOT(Root);

// The zenith and altitude of a sky-view LUT marched from `eye`, in render space.
float4 lut_eye(AtmosphereGpu* a, float3 eye)
{
    return float4(atmosphere_zenith(a, eye), max(atmosphere_altitude(a, eye), 0.0));
}

// Per transmittance texel: altitude, zenith cosine, and the round trip's error in texels.
[shader("compute")]
[numthreads(64, 1, 1)]
void transmittance_texels(uint3 id: SV_DispatchThreadID)
{
    uint2 size = TRANSMITTANCE_SIZE;
    if (id.x >= size.x * size.y)
        return;
    AtmosphereGpu* a = root.atmosphere;
    float2 unit = float2(id.x % size.x, id.x / size.x) / float2(size - 1);
    float h, mu;
    atmosphere_transmittance_point(a, unit, h, mu);
    float2 back = atmosphere_transmittance_unit(a, h, mu);
    root.output[id.x] = float4(h, mu, abs(back - unit) * float2(size - 1));
}

// Per multiple-scattering table texel (altitude, light, view and azimuth, the first fastest): its
// altitude and view zenith cosine, and the round trip's error in texels on the altitude and light
// axes and on the view and azimuth axes. The azimuth of a view or light at the zenith or nadir is
// every azimuth, and counts no error.
[shader("compute")]
[numthreads(64, 1, 1)]
void multiple_scattering_texels(uint3 id: SV_DispatchThreadID)
{
    uint4 size = uint4(MS_ALTITUDES, MS_LIGHT_ZENITHS, MS_VIEW_ZENITHS, MS_AZIMUTHS);
    if (id.x >= size.x * size.y * size.z * size.w)
        return;
    AtmosphereGpu* a = root.atmosphere;
    uint4 index = uint4(id.x % size.x, (id.x / size.x) % size.y, (id.x / (size.x * size.y)) % size.z,
                        id.x / (size.x * size.y * size.z));
    float4 unit = float4(index) / float4(size - 1);
    float h = atmosphere_ms_altitude(a, unit.x);
    float mu_light = atmosphere_ms_light(unit.y);
    float mu = atmosphere_ms_view(a, h, unit.z);
    float sines = sqrt(max((1.0 - mu * mu) * (1.0 - mu_light * mu_light), 0.0));
    float nu = mu * mu_light + sines * cos(PI * unit.w);
    float4 error = abs(atmosphere_ms_unit(a, h, mu_light, mu, nu) - unit) * float4(size - 1);
    if (!(sines > 0.0))
        error.w = 0.0;
    root.output[id.x] = float4(h, mu, max(error.x, error.y), max(error.z, error.w));
}

static groupshared float3 reference_sums[64];

// Per input direction, a workgroup's mean of `count` x 64 draws of `atmosphere_reference_sky` from
// the eye `light.xyz`, the draws of batch `layer`.
[shader("compute")]
[numthreads(64, 1, 1)]
void reference_sky(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    AtmosphereGpu* a = root.atmosphere;
    float3 dir = normalize(root.input[group.x].xyz);
    float4 eye = lut_eye(a, root.light.xyz);
    float3 sum = float3(0.0);
    for (uint k = 0; k < root.count; ++k)
        sum += atmosphere_reference_sky(a, eye.xyz, eye.w, dir, pcg3d(uint3(group.x, lane, root.layer * root.count + k)).x);
    reference_sums[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 32; w > 0; w >>= 1)
    {
        if (lane < w)
            reference_sums[lane] += reference_sums[lane + w];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
        root.output[group.x] = float4(reference_sums[0] / float(64 * root.count), 0.0);
}

// Per sky-view texel of a LUT marched from `light.xyz`: the direction and the round
// trip's error in texels, the longitude's taken across the seam.
[shader("compute")]
[numthreads(64, 1, 1)]
void sky_view_texels(uint3 id: SV_DispatchThreadID)
{
    uint2 size = SKY_VIEW_SIZE;
    if (id.x >= size.x * size.y)
        return;
    AtmosphereGpu* a = root.atmosphere;
    uint row = id.x / size.x;
    float2 uv = (float2(id.x % size.x, row) + 0.5) / float2(size);
    float4 eye = lut_eye(a, root.light.xyz);
    float3 dir = atmosphere_sky_view_direction(a, eye, uv);
    float2 d = abs(atmosphere_sky_view_uv(a, eye, dir) - uv);
    d.x = min(d.x, 1.0 - d.x);
    // The zenith and nadir rows have no longitude.
    if (row == 0 || row == size.y - 1)
        d.x = 0.0;
    root.output[id.x] = float4(dir, max(d.x * float(size.x), d.y * float(size.y)));
}

// Zenith and altitude of each render-space point.
[shader("compute")]
[numthreads(64, 1, 1)]
void altitude(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    AtmosphereGpu* a = root.atmosphere;
    float3 p = root.input[id.x].xyz;
    root.output[id.x] = float4(atmosphere_zenith(a, p), atmosphere_altitude(a, p));
}

// Every texel of transmittance layer `layer`, row by row.
[shader("compute")]
[numthreads(64, 1, 1)]
void transmittance_lut(uint3 id: SV_DispatchThreadID)
{
    uint2 size = TRANSMITTANCE_SIZE;
    if (id.x < size.x * size.y)
        root.output[id.x] = root.atmosphere.transmittance.get<Texture2DArray<float4>>()
            .Load(int4(id.x % size.x, id.x / size.x, root.layer, 0));
}

// Every texel of sky-view LUT `layer`'s view from `near_range` on, row by row.
[shader("compute")]
[numthreads(64, 1, 1)]
void sky_view_lut(uint3 id: SV_DispatchThreadID)
{
    uint2 size = SKY_VIEW_SIZE;
    if (id.x < size.x * size.y)
        root.output[id.x] = root.atmosphere.sky_view[root.layer].get<Texture2DArray<float4>>()
            .Load(int4(id.x % size.x, id.x / size.x, SKY_VIEW_FAR, 0));
}

static groupshared float3 sums[64];

// The sum of `e` over the 64 lanes of the group.
float3 group_sum(uint lane, float3 e)
{
    sums[lane] = e;
    GroupMemoryBarrierWithGroupSync();
    for (uint w = 32; w > 0; w >>= 1)
    {
        if (lane < w)
            sums[lane] += sums[lane + w];
        GroupMemoryBarrierWithGroupSync();
    }
    return sums[0];
}

// Irradiance on level ground at `input[0]` in Rec.2020 lux, from the sky-view LUT over
// `count` directions, the direct light and the sky irradiance table.
[shader("compute")]
[numthreads(64, 1, 1)]
void irradiance(uint lane: SV_GroupIndex)
{
    AtmosphereGpu* a = root.atmosphere;
    float3 eye = root.input[0].xyz;
    float3 up = atmosphere_zenith(a, eye);
    float3 x, y;
    orthonormal_basis(up, x, y);
    float3 e = float3(0.0);
    for (uint k = lane; k < root.count; k += 64)
    {
        float c = 1.0 - (float(k) + 0.5) / float(root.count);
        float s = sqrt(max(1.0 - c * c, 0.0));
        float phi = 2.39996322972865332 * float(k);
        float3 dir = s * cos(phi) * x + s * sin(phi) * y + c * up;
        e += AtmosphereSky.baked_radiance((uint64_t)a, dir, eye) * c;
    }
    e = group_sum(lane, e);
    if (lane != 0)
        return;
    float mu = dot(root.light.xyz, up);
    float h = atmosphere_altitude(a, eye);
    root.output[0] = float4(e * (TWO_PI / float(root.count)), 0.0);
    root.output[1] =
        float4(root.color.rgb * atmosphere_transmittance_to_space(a, h, mu) * max(mu, 0.0), 0.0);
    root.output[2] = float4(root.color.rgb * atmosphere_sky_irradiance(a, mu), 0.0);
}

// End of the sky segment that scene geometry can shade, and the ground normal where it ends.
[shader("compute")]
[numthreads(64, 1, 1)]
void sky_end(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float3 ground;
    float t = AtmosphereSky.medium_end((uint64_t)root.atmosphere, root.light.xyz, root.input[id.x].xyz, ground);
    root.output[id.x] = float4(ground, t);
}

// `AtmosphereSky.radiance` along each direction `input[i]` from the eye `light.xyz` (render
// space).
[shader("compute")]
[numthreads(64, 1, 1)]
void sky_radiance(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        root.output[id.x] = float4(AtmosphereSky.radiance((uint64_t)root.atmosphere,
                                                          root.input[id.x].xyz, root.light.xyz, 0.5), 0.0);
}

// The night background before extinction from the eye `light.xyz` at zenith cosine
// `input[i].x`.
[shader("compute")]
[numthreads(64, 1, 1)]
void night_background(uint3 id: SV_DispatchThreadID)
{
    if (id.x < root.count)
        root.output[id.x] =
            float4(atmosphere_night_background(root.atmosphere, atmosphere_altitude(root.atmosphere, root.light.xyz), root.input[id.x].x));
}

// Output 0: the mean over the texels of a `count` x `count` equal-area map of what lighting's
// bake puts in each for `AtmosphereSky` seen from the eye `light.xyz`, luminance in w.
[shader("compute")]
[numthreads(64, 1, 1)]
void bake_mean(uint lane: SV_GroupIndex)
{
    uint n = root.count;
    float3 e = float3(0.0);
    for (uint k = lane; k < n * n; k += 64)
        e += bake_texel<AtmosphereSky>((uint64_t)root.atmosphere, nullptr, root.light.xyz, uint2(k % n, k / n), n);
    e = group_sum(lane, e);
    if (lane == 0)
    {
        float3 m = e / float(n * n);
        root.output[0] = float4(m, luminance_rec2020(m));
    }
}

// The atmosphere's transmittance to space as a medium with no scattering; `data` is the block.
struct SkyTransmittance : IMedium
{
    static MediumPoint sample(uint64_t data, float3 p_render)
    {
        return NoMedium.sample(data, p_render);
    }

    static float3 phase(uint64_t data, MediumPoint m, float cos_theta)
    {
        return float3(0.0);
    }

    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir)
    {
        return float3(0.0);
    }

    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        return atmosphere_transmittance_to_space(a, atmosphere_altitude(a, origin), dot(dir, atmosphere_zenith(a, origin)));
    }

    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter)
    {
        return even_step(t, i, n, jitter);
    }

    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        return float3(0.0);
    }

    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth)
    {
        return positive_infinity();
    }

    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf)
    {
        pdf = 0.0;
        return dir;
    }

    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta)
    {
        return 0.0;
    }

    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float4 jitter)
    {
        return no_layer();
    }
}

// Light `layer`'s disc seen from the eye `light.xyz` through the atmosphere: output 0 its
// radiance integrated over the cone, weighted by the cosine to the axis (`count` rings of 64
// directions, equal in solid angle); output 1 its illuminance times the transmittance along
// the axis.
[shader("compute")]
[numthreads(64, 1, 1)]
void disc(uint lane: SV_GroupIndex)
{
    LightSetGpu* set = (LightSetGpu*)root.set;
    LightGpu l = set.scene.lights[root.layer];
    float3 eye = root.light.xyz;
    float3 t, b;
    orthonormal_basis(l.direction, t, b);
    float sin_max = sin(l.radius);
    float phi = TWO_PI * (float(lane) + 0.5) / 64.0;
    float3 e = float3(0.0);
    for (uint k = 0; k < root.count; k++)
    {
        float s = sin_max * sqrt((float(k) + 0.5) / float(root.count));
        float3 dir = sqrt(1.0 - s * s) * l.direction + s * (cos(phi) * t + sin(phi) * b);
        e += directional_disc<SkyTransmittance>(set, root.layer, eye, dir);
    }
    e = group_sum(lane, e);
    if (lane != 0)
        return;
    root.output[0] = float4(e * (PI * sin_max * sin_max / (64.0 * float(root.count))), 0.0);
    root.output[1] = float4(l.color * SkyTransmittance.transmittance(set.scene.medium, eye,
                                                                     l.direction, positive_infinity()), 0.0);
}

// Per input (altitude in x, phase cosine in y), `AtmosphereMedium`'s in-scatter per unit
// illuminance, sigma_s x phase: output 2i exactly, summed over its three components (Rayleigh,
// aerosol, fog), output 2i + 1 through lighting's froxel material encoding, with the RGBA16F
// target's rounding.
[shader("compute")]
[numthreads(64, 1, 1)]
void froxel_packing(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    AtmosphereGpu* a = root.atmosphere;
    float h = root.input[id.x].x;
    float c = root.input[id.x].y;
    float3 d = atmosphere_densities(a, h);
    float3 exact = a.rayleigh.rgb * d.x * rayleigh_phase(c)
        + a.aerosol_scattering.rgb * d.y * cornette_shanks_phase(a.aerosol_asymmetry, c)
        + atmosphere_fog_extinction(a, h) * a.fog_albedo.rgb * fog_phase(a.fog_diameter, c);
    uint64_t data = (uint64_t)a;
    float3 up = a.up.xyz;
    float3 top = atmosphere_top_render(a);
    FroxelMaterial f = froxel_material(AtmosphereMedium.sample(data, top + up * h));
    f.sigma = float4(unpack_half2x16(pack_half2x16(f.sigma.xy)), unpack_half2x16(pack_half2x16(f.sigma.zw)));
    MediumPoint p = froxel_point(f, false);
    root.output[2 * id.x] = float4(exact, 0.0);
    root.output[2 * id.x + 1] = float4(p.sigma_s * AtmosphereMedium.phase(data, p, c), 0.0);
}

// `AtmosphereMedium.transmittance`: per input pair (origin and `t` in w; direction).
[shader("compute")]
[numthreads(64, 1, 1)]
void medium_transmittance_along(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float4 origin = root.input[2 * id.x];
    float3 dir = root.input[2 * id.x + 1].xyz;
    root.output[id.x] = float4(AtmosphereMedium.transmittance((uint64_t)root.atmosphere, origin.xyz, dir, origin.w), 0.0);
}

// `segment_inscatter` through `AtmosphereMedium` in `layer` steps, averaged over 16 jitters, per
// input pair (origin and `t` in w; direction): output 2i the in-scatter, 2i + 1 the
// transmittance over the segment.
[shader("compute")]
[numthreads(64, 1, 1)]
void medium_segment(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    LightSetGpu* set = (LightSetGpu*)root.set;
    float4 origin = root.input[2 * id.x];
    float3 dir = root.input[2 * id.x + 1].xyz;
    float3 through;
    float3 mean = float3(0.0);
    for (uint k = 0; k < 16; k++)
        mean += segment_inscatter<AtmosphereMedium>(set, origin.xyz, dir, origin.w, root.layer, (float(k) + 0.5) / 16.0, through);
    root.output[2 * id.x] = float4(mean / 16.0, 0.0);
    root.output[2 * id.x + 1] = float4(through, 0.0);
}
