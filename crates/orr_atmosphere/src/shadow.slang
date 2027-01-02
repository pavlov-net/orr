// The sun shadow maps: along each texel's line toward the sun, the altitudes down to which the clouds'
// optical depth from space reaches `cloud_shadow_depth`, its whole optical depth, and that of the column
// whose top it passes; and the altitude at which the line meets the ground, past which it adds nothing.
//
// `frame` places the maps: planes through the planet's center facing the brightest folded light, each
// level centered on the clouds nearest the focus and snapped to its texels. `map` marches the lines.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_color.luminance;
import orr_scene.tables;
import orr_atmosphere.atmosphere;
import orr_atmosphere.clouds;

struct Root
{
    CloudsGpu* clouds;
    ShadowFrame* frame;
    WImage2DArray<float4> shadow;
    WImage2DArray<float4> reflected;
    WImage2DArray<float> ground;
    // Steps along a line at least, and up a column.
    uint steps;
    // The focus's zenith, and the altitude in the clouds' shell nearest to it, m.
    float4 focus;
}
ORR_ROOT(Root);

// Width of the nearest map, m.
static const float NEAREST_SHADOW = 12000.0;

[shader("compute")]
[numthreads(1, 1, 1)]
void frame(uint3 id: SV_DispatchThreadID)
{
    AtmosphereGpu* a = root.clouds.atmosphere;
    ShadowFrame f = {};
    // The light that is brightest on the shell's top as far around the planet as the focus sees it,
    // which the sun still lights after it has set at the focus.
    float beyond = horizon_zenith_angle(a, a.sky_view_eye[0].w) + horizon_zenith_angle(a, root.clouds.top) - PI;
    float brightest = 0.0;
    float3 s = float3(0.0);
    for (uint l = 0; l < a.fold.folded_count; ++l)
    {
        float3 to_light = a.fold.folded_direction[l].xyz;
        float nearest = max(acos(clamp(dot(to_light, root.focus.xyz), -1.0, 1.0)) - beyond, 0.0);
        float3 clear = atmosphere_transmittance_to_space(a, root.clouds.top, cos(nearest));
        float light = luminance_rec2020(clear * atmosphere_folded_illuminance(a, l));
        if (light > brightest)
        {
            brightest = light;
            s = to_light;
        }
    }
    if (brightest > 0.0)
    {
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
                                : NEAREST_SHADOW * float(1u << (2 * i));
            float texel = width / float(SHADOW_SIZE);
            f.levels[i] = float4(whole ? float2(0.0) : round(at / texel) * texel, width, texel);
        }
    }
    *root.frame = f;
}

// The shortest steps along a line, m, which find small clouds, and the most a line takes: as many as
// graze an Earth's shell at that length.
static const float FINEST_STEP = 100.0;
static const uint MOST_STEPS = 4096;
// Steps whose clouds are bounded at once.
static const uint BOUNDED_STEPS = 16;
// Where a line that misses the ground meets it, m.
static const float NO_GROUND = -30000.0;

// The share of the shell's height at share `t` of a march through it: finer toward the ground, where
// most clouds are.
float height_at(float t)
{
    return pow(t, 1.6);
}

// The point `q` from the planet's center.
PlanetPoint point_at(AtmosphereGpu* a, float3 q)
{
    float r = length(q);
    return { q / r, r - a.planet_radius };
}

// The altitude `s` m along a line whose squared distance from the planet's center is `across`.
float altitude_along(AtmosphereGpu* a, float across, float s)
{
    return sqrt(across + s * s) - a.planet_radius;
}

static const uint LINES = SHADOW_BLOCK * SHADOW_BLOCK;
groupshared float4 returns[LINES];

// The clear sky already includes the ground. Replace its upward flux with the cloud and
// the ground underneath it. Average reflectances over the footprint before lighting the air.
void reflected_light(uint3 id, uint lane, float4 line)
{
    returns[lane] = line;
    GroupMemoryBarrierWithGroupSync();
    for (uint stride = LINES / 2; stride > 0; stride >>= 1)
    {
        if (lane < stride)
            returns[lane] += returns[lane + stride];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
    {
        CloudsGpu* c = root.clouds;
        float4 mean = returns[0] / float(LINES);
        float4 result = float4(0.0, 0.0, 0.0, c.bottom);
        if (mean.x + mean.z > 0.0)
        {
            AtmosphereGpu* a = c.atmosphere;
            float h = mean.w / (mean.x + mean.z);
            float4 level = root.frame.levels[id.z];
            float2 at = level.xy + (float2(id.xy) + 0.5 * (float(SHADOW_BLOCK) - float(SHADOW_SIZE))) * level.w;
            // A block can straddle the sunlit limb.
            float mu = sqrt(max(1.0 - dot(at, at) / ((a.planet_radius + h) * (a.planet_radius + h)), 0.0));
            float3 sun = mu * atmosphere_transmittance_to_space(a, h, mu);
            float3 sky = atmosphere_sky_irradiance(a, mu);
            float3 ground = ground_return(c, mean.xyz, sun, sky);
            float3 reflected = mean.x * sun + mean.z * sky + (1.0 - mean.z) * ground;
            result = float4(reflected - c.ground_albedo.rgb * (sun + sky), h);
        }
        root.reflected.store(uint3(id.xy / SHADOW_BLOCK, id.z), result);
    }
}

[shader("compute")]
[numthreads(SHADOW_BLOCK, SHADOW_BLOCK, 1)]
void map(uint3 id: SV_DispatchThreadID, uint lane: SV_GroupIndex)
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
    float ground = NO_GROUND;
    float4 line = float4(0.0, 1.0, 0.0, 0.0);
    if (f.to_sun.w > 0.0 && across < outer * outer)
    {
        float inner = a.planet_radius + c.bottom;
        float from = sqrt(outer * outer - across);
        // Down to the clouds' base, or on the limb to the line's lowest point.
        float to = across < inner * inner ? sqrt(inner * inner - across) : 0.0;
        float3 base = at.x * f.across.xyz + at.y * f.along.xyz;
        uint next = 0;
        // A low sun's line crosses the shell for longer than a high one's, and its clouds are no less
        // finely spaced along it.
        uint steps = clamp(uint((from - to) / max(level.w, FINEST_STEP)), root.steps, MOST_STEPS);
        float above = from;
        float clearance = c.top;
        CloudBounds bounds = CloudBounds();
        // Under the last depth no light is left for the rest of the line to take.
        for (uint i = 0; i < steps && next < SHADOW_DEPTHS; ++i)
        {
            if (i % BOUNDED_STEPS == 0)
            {
                float end = to + (from - to) * height_at(1.0 - float(min(i + BOUNDED_STEPS, steps)) / float(steps));
                PlanetPoint p = point_at(a, base + 0.5 * (above + end) * f.to_sun.xyz);
                bounds = cloud_bounds(c, p, 0.5 * (above - end));
            }
            float below = to + (from - to) * height_at(1.0 - float(i + 1) / float(steps));
            float dt = above - below;
            float3 end = base + below * f.to_sun.xyz;
            float height = length(end) - a.planet_radius;
            // A step falls by at most its length, so the last one's clearance is known here.
            if (height < c.highest + dt)
            {
                float left = height - ground_height(c, normalize(end));
                if (left <= 0.0)
                {
                    // Where the line crosses the ground, straight between the step's ends.
                    float s = above - dt * clearance / (clearance - left);
                    ground = altitude_along(a, across, s);
                    dt = above - s;
                    i = steps;
                }
                clearance = left;
            }
            PlanetPoint p = point_at(a, base + (above - 0.5 * dt) * f.to_sun.xyz);
            float share = (p.altitude - c.bottom) / (c.top - c.bottom);
            // The lookup filters neighboring depths again. A full texel of
            // extinction here darkens the gaps between opaque clouds twice.
            float more = bounds.holds(share, share) ? cloud_extinction(c, p, 0.5 * max(level.w, dt)) * dt : 0.0;
            while (next < SHADOW_DEPTHS && more > 0.0 && cloud_shadow_depth(next) <= depth + more)
            {
                float s = above - dt * (cloud_shadow_depth(next) - depth) / more;
                altitudes[next] = altitude_along(a, across, s);
                ++next;
            }
            depth += more;
            above = below;
        }
        if (next > 0)
        {
            // The illuminated skin, down to about one transport mean free path.
            float h = altitudes[min(next - 1, 3u)];
            float mu = sqrt(max(1.0 - across / ((a.planet_radius + h) * (a.planet_radius + h)), 0.0));
            float3 flux = slab_flux(c, mu * c.broad_share * depth, mu);
            line = float4(flux, h * (flux.x + flux.z));
        }
        // Under the clouds only the ground is left to meet.
        float sea = across < a.planet_radius * a.planet_radius ? sqrt(a.planet_radius * a.planet_radius - across) : 0.0;
        if (c.ground_axes[0].w > 0.0 && ground == NO_GROUND && next < SHADOW_DEPTHS && to > sea)
        {
            uint falls = clamp(uint(ceil((to - sea) / max(level.w, FINEST_STEP))), 1u, MOST_STEPS);
            float dt = (to - sea) / float(falls);
            clearance = c.bottom - ground_height(c, normalize(base + to * f.to_sun.xyz));
            for (uint i = 0; i < falls; ++i)
            {
                float s = to - dt * float(i + 1);
                PlanetPoint p = point_at(a, base + s * f.to_sun.xyz);
                float left = p.altitude - ground_height(c, p.up);
                if (left <= 0.0)
                {
                    s += dt * left / (left - clearance);
                    ground = altitude_along(a, across, s);
                    break;
                }
                clearance = left;
            }
        }
        float3 up = (base + from * f.to_sun.xyz) / outer;
        bounds = cloud_bounds(c, { up, c.bottom }, 0.0);
        float high = 1.0;
        for (uint i = root.steps; i-- > 0;)
        {
            float low = height_at(float(i) / float(root.steps));
            float rise = (high - low) * (c.top - c.bottom);
            float share = 0.5 * (high + low);
            PlanetPoint p = { up, c.bottom + share * (c.top - c.bottom) };
            if (bounds.holds(share, share))
                column += cloud_extinction(c, p, 0.5 * max(level.w, rise)) * rise;
            high = low;
        }
    }
    root.ground.store(id, ground);
    uint layer = id.z * SHADOW_LAYERS;
    root.shadow.store(uint3(id.xy, layer), float4(altitudes[0], altitudes[1], altitudes[2], altitudes[3]));
    root.shadow.store(uint3(id.xy, layer + 1), float4(altitudes[4], altitudes[5], altitudes[6], altitudes[7]));
    root.shadow.store(uint3(id.xy, layer + 2), float4(altitudes[8], altitudes[9], depth, column));
    reflected_light(id, lane, line);
}
