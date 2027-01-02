/// Clouds in the planet's atmosphere: droplets in a shell that follows the planet, placed by a
/// weather map and shaped by noise, lit by the sun through the atmosphere and by the light they
/// scatter among themselves.
module clouds;

import orr_shaders.sampling;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_scene.tables;
import orr_lighting.media;
import orr_lighting.environment;
import orr_lighting.specialize;
import orr_atmosphere.atmosphere;

/// Nested sun shadow maps, each four times as wide as the one before.
[Host] public static const uint SHADOW_LEVELS = 6;
/// Texels across a shadow map.
[Host] public static const uint SHADOW_SIZE = 512;
/// Shadow texels across one sample of the light the clouds reflect back into the air.
[Host] public static const uint SHADOW_BLOCK = 8;
/// Optical depths toward the sun whose altitudes a shadow map holds (`cloud_shadow_depth`).
[Host] public static const uint SHADOW_DEPTHS = 10;
/// Layers of a shadow map: the altitudes, then the whole line's optical depth and that of the column
/// whose top is on it.
[Host] public static const uint SHADOW_LAYERS = (SHADOW_DEPTHS + 2) / 4;
/// Texels of the weather map: longitude by latitude.
[Host] public static const uint WEATHER_WIDTH = 4096;
/// See `WEATHER_WIDTH`.
[Host] public static const uint WEATHER_HEIGHT = 2048;
/// Texels of the weather map across a texel of its bounds.
[Host] public static const uint WEATHER_BLOCK = 8;
/// How far around a point its bounds reach over the ground, in texels of latitude: a filtered look
/// that far off reads no texel past the next block.
public static const uint WEATHER_REACH = WEATHER_BLOCK - 1;
/// Texels across the tiling noise.
[Host] public static const uint NOISE_SIZE = 128;
/// Lattice cells across the tile in its coarsest octave.
[Host] public static const uint NOISE_CELLS = 4;
/// Mips of the tiling noise.
[Host] public static const uint NOISE_MIPS = 8;
/// Sizes of the noise tiles, one inside the other.
[Host] public static const uint NOISE_SCALES = 4;
/// Texels across the field that bends the tiles.
[Host] public static const uint WARP_SIZE = 32;
/// Cells across the airflow's square, and its levels.
[Host] public static const uint FLOW_CELLS = 384;
/// See `FLOW_CELLS`.
[Host] public static const uint FLOW_LEVELS = 48;
/// Cells across a block of the airflow's bounds, whose blocks merge two by two `FLOW_MERGES` times.
[Host] public static const uint FLOW_BLOCK = 8;
/// See `FLOW_BLOCK`.
[Host] public static const uint FLOW_MERGES = 4;

// The slab tables' axes (`Slab`).
[Host] static const uint SLAB_TOTALS = 32;
[Host] static const uint SLAB_DEPTHS = 20;
[Host] static const uint SLAB_SUNS = 16;
[Host] static const uint SLAB_VIEWS = 24;
[Host] static const float SLAB_KNEE = 0.1;
[Host] static const float SLAB_MOST = 128.0;

/// The clouds as the GPU reads them, published as the environment's and the medium's data.
public struct CloudsGpu
{
    /// The atmosphere the clouds are in.
    public AtmosphereGpu* atmosphere;
    /// Most steps of a camera ray through the clouds.
    public uint steps;
    /// Altitudes of the shell the clouds lie in, m.
    public float bottom;
    public float top;       ///< see `bottom`
    /// Extinction inside a dense cloud, 1/m.
    public float density;
    /// The broad medium's extinction over the droplets' (`Droplets`).
    public float broad_share;
    public float broad_albedo;  ///< the broad medium's single-scattering albedo
    public float isotropic;     ///< the isotropic share of the broad phase function
    public float draine_g;      ///< Draine's g
    public float draine_alpha;  ///< Draine's alpha
    /// Shifts every column's cover, in standard deviations of the noise.
    public float cover;
    /// Shifts every column's high ice cover.
    public float ice;
    /// Ground albedo the clouds are lit from below by.
    public float4 ground_albedo;
    /// Rows of the rotation from the frame to the weather map's axes: longitude 0 on the equator,
    /// longitude 90 degrees east, the north pole.
    public float4 weather_axes[3];
    /// Rows of a rotation that turns each scale's noise once more than the one before.
    public float4 noise_turn[3];
    /// Rows of the rotation that takes the water clouds back to where the wind found them at
    /// clock 0, in the frame.
    public float4 carried[3];
    /// The same for the ice clouds, which the wind aloft carries.
    public float4 ice_carried[3];
    /// The angle, in radians about its axis, the wind has turned the water clouds by since the last
    /// frame.
    public float4 turned;
    /// The same for the ice clouds.
    public float4 ice_turned;
    /// The wind's change with height: crossed with a zenith, m/s per m. w is non-zero where water
    /// and ice clouds have moved apart.
    public float4 shear;
    /// What the noise of each scale shows now, for water and then for ice: the offset of its
    /// generation in tiles, and in w how much nearer the planet's center to read it, as a share of
    /// the way, which has it rise.
    public float4 risen[2 * NOISE_SCALES];
    /// The generation that takes over from it.
    public float4 rising[2 * NOISE_SCALES];
    /// How far each scale's change of generation is, 0 to 1: water in x, ice in y.
    public float4 change[NOISE_SCALES];
    /// Per scale: tiles per meter and the noise's standard deviation.
    public float4 scales[NOISE_SCALES];
    /// Rows of the rotation from the frame to the ground map's axes: along its rows, along its
    /// columns, and its middle's zenith. w of the first is the planet's radius over the map's width,
    /// or 0 without a ground, and w of the second 1 / the planet's radius, 1/m.
    public float4 ground_axes[3];
    /// The share of the noise's variance each mip keeps.
    public float4 kept[2];
    /// Per texel: cover in standard deviations of the noise over 8 plus 1/2, the altitude of the
    /// column's top as a share of the shell, high ice cover, and how convective the column is.
    public TextureIndex weather;
    /// Per block of `WEATHER_BLOCK` weather texels: the most of `weather` within `WEATHER_REACH` of it.
    public TextureIndex weather_bounds;
    /// Tiling noise of mean 0 and variance 1: billows, then plain.
    public TextureIndex noise;
    /// Independent offsets in three directions, each in [0, 1].
    public TextureIndex warp;
    /// Repeats in every direction.
    public SamplerIndex wrap;
    /// Clamps in every direction.
    public SamplerIndex clamped;
    /// Sunlight scattered before, four Fourier modes to a texture (`Slab::sun_texels`).
    public TextureIndex slab_sun[2];
    /// Sky light scattered (`Slab::sky_texels`).
    public TextureIndex slab_sky;
    /// The shares of sunlight a slab sends up and down, and its diffuse reflectance.
    public TextureIndex slab_flux;
    /// Optical depth toward the sun: `SHADOW_LAYERS` layers per level.
    public TextureIndex shadow;
    /// Change in upward irradiance per unit sunlight and the reflecting altitude in m.
    public TextureIndex reflected;
    /// Heights of the ground above sea level, m.
    public TextureIndex ground;
    /// Per level of the shadow maps, the altitude at which a line from the sun meets the ground, m;
    /// far below it where none does.
    public TextureIndex ground_shadow;
    /// How far the ground has moved the air at a point, m: along the ground map's axes, then up.
    public TextureIndex flow;
    /// The altitude of the top of the airflow, m.
    public float flow_top;
    /// The ground's greatest height, m.
    public float highest;
    /// Shifts how convective every column is.
    public float convection;
    uint _pad; ///< zero
    /// What the shadow maps were made for.
    public ShadowFrame* frame;
    /// Per block of the airflow, the farthest it moved air along the ground and up or down, m.
    public float2* flow_most;
}

/// Where the shadow maps lie: planes through the planet's center that face the sun.
public struct ShadowFrame
{
    public float4 to_sun;  ///< unit direction toward the brightest light; w is 0 without one
    public float4 across;  ///< the maps' first axis
    public float4 along;   ///< the maps' second axis
    /// Per level: the map's middle along the two axes from the planet's center, m, and its width.
    public float4 levels[SHADOW_LEVELS];
}

// Geometry.

/// A point of the planet's air, as the clouds place it.
public struct PlanetPoint
{
    public float3 up;       ///< zenith
    public float altitude;  ///< m
}

/// `p_render` over the planet.
public PlanetPoint planet_point(AtmosphereGpu* a, float3 p_render)
{
    PlanetPoint p = { atmosphere_zenith(a, p_render), atmosphere_altitude(a, p_render) };
    return p;
}

// Distances from altitude h along zenith cosine mu to the sphere at altitude s; x > y without any.
float2 sphere_span(AtmosphereGpu* a, float h, float mu, float s)
{
    float r = a.planet_radius + h;
    float b = r * mu;
    float c = (h - s) * (2.0 * a.planet_radius + h + s);
    float d = b * b - c;
    if (d < 0.0)
        return float2(1.0, 0.0);
    // At a tangent on the sphere both roots are zero and their product gives neither.
    if (d == 0.0)
        return float2(-b);
    float q = sqrt(d);
    // Each root by the sum that does not cancel.
    return b > 0.0 ? float2(-b - q, c / (-b - q)) : float2(c / (-b + q), -b + q);
}

/// The stretch of a ray of `t` m, possibly +inf, from altitude `h` along zenith cosine `mu` through
/// the clouds' shell, short of the ground; empty, its end at or before its start, where it misses.
public float2 cloud_span(CloudsGpu* c, float h, float mu, float t)
{
    AtmosphereGpu* a = c.atmosphere;
    float2 outer = sphere_span(a, h, mu, c.top);
    float2 span = float2(max(outer.x, 0.0), min(outer.y, t));
    float2 inner = sphere_span(a, h, mu, c.bottom);
    bool ground = atmosphere_ray_hits_ground(a, h, mu);
    if (h <= c.bottom)
    {
        // At the base a downward ray can meet the shell again only past its closest approach.
        if (ground)
            return float2(0.0);
        span.x = max(span.x, inner.y);
    }
    else if (ground)
        span.y = min(span.y, inner.x);
    return span;
}

// The field.

float3 turned_by(float4 rows[3], float3 v)
{
    return float3(dot(rows[0].xyz, v), dot(rows[1].xyz, v), dot(rows[2].xyz, v));
}

// Where the weather map holds the zenith `up`, which the wind has not moved yet.
float2 weather_uv(CloudsGpu* c, float3 up)
{
    float3 d = turned_by(c.weather_axes, up);
    return float2(atan2(d.y, d.x) / TWO_PI + 0.5, clamp(acos(clamp(d.z, -1.0, 1.0)) / PI, 0.5 / float(WEATHER_HEIGHT), 1.0 - 0.5 / float(WEATHER_HEIGHT)));
}

// `w`, a texel of the weather map, shifted: the cover in standard deviations of the noise, the share of
// the shell under the column's top, the ice cover, and how convective the column is.
float4 shifted(CloudsGpu* c, float4 w)
{
    return float4((w.x - 0.5) * 8.0 + c.cover, max(w.y, 0.02), saturate(w.zw + float2(c.ice, c.convection)));
}

// The weather map there.
float4 weather_over(CloudsGpu* c, float3 up)
{
    return shifted(c, c.weather.get<Texture2D<float4>>().SampleLevel(c.wrap.get(), weather_uv(c, up), 0.0));
}

// The most of the weather map within `WEATHER_REACH` of there.
float4 most_weather(CloudsGpu* c, float3 up)
{
    uint2 size = uint2(WEATHER_WIDTH, WEATHER_HEIGHT) / WEATHER_BLOCK;
    uint2 block = min(uint2(weather_uv(c, up) * float2(size)), size - 1);
    return shifted(c, c.weather_bounds.get<Texture2D<float4>>().Load(int3(int2(block), 0)));
}

// The weather over the zenith `up`: the ice's comes with the wind aloft, and holds only with `icy`.
float4 weather_at(CloudsGpu* c, float3 up, bool icy)
{
    float4 w = weather_over(c, turned_by(c.carried, up));
    if (icy && c.shear.w > 0.0)
        w.z = weather_over(c, turned_by(c.ice_carried, up)).z;
    return w;
}

// The ground and the air over it.

// How much finer the airflow's levels are at the ground than at its top, as an exponent.
static const float FLOW_STRETCH = 2.2;

/// The altitude at share `s` of the airflow's levels under `top`, m.
public float flow_altitude(float s, float top)
{
    return top * (exp(FLOW_STRETCH * s) - 1.0) / (exp(FLOW_STRETCH) - 1.0);
}

/// The share of the airflow's levels under `altitude`: `flow_altitude`'s inverse.
public float flow_level(float altitude, float top)
{
    return log(1.0 + max(altitude, 0.0) * (exp(FLOW_STRETCH) - 1.0) / top) / FLOW_STRETCH;
}

// Where the ground map holds the zenith `up`, 0 to 1 across it; outside of that without a ground.
float2 ground_uv(CloudsGpu* c, float3 up)
{
    float3 a = turned_by(c.ground_axes, up);
    if (!(c.ground_axes[0].w > 0.0 && a.z > 0.5))
        return float2(-1.0);
    return a.xy / a.z * c.ground_axes[0].w + 0.5;
}

/// The ground's height over the sea under the zenith `up`, m: 0 over water and off the map.
public float ground_height(CloudsGpu* c, float3 up)
{
    float2 uv = ground_uv(c, up);
    if (any(uv != saturate(uv)))
        return 0.0;
    return max(c.ground.get<Texture2D<float>>().SampleLevel(c.clamped.get(), uv, 0.0), 0.0);
}

/// `up` as it was before air at it was moved `shift` m along the ground map's axes.
public float3 moved_back(CloudsGpu* c, float3 up, float2 shift)
{
    return normalize(up - c.ground_axes[1].w * (shift.x * c.ground_axes[0].xyz + shift.y * c.ground_axes[1].xyz));
}

/// Where the air at `p` would be had it met no ground.
public PlanetPoint without_ground(CloudsGpu* c, PlanetPoint p)
{
    float2 uv = ground_uv(c, p.up);
    if (any(uv != saturate(uv)))
        return p;
    float3 moved = c.flow.get<Texture3D<float4>>().SampleLevel(c.clamped.get(), float3(uv, flow_level(p.altitude, c.flow_top)), 0.0).xyz;
    PlanetPoint from = { moved_back(c, p.up, moved.xy), p.altitude - moved.z };
    return from;
}

// The farthest the ground moved air within `reach` m of the zenith `up`, along the ground and up or
// down, m.
float2 flow_reach(CloudsGpu* c, float3 up, float reach)
{
    float3 a = turned_by(c.ground_axes, up);
    if (!(c.ground_axes[0].w > 0.0 && a.z > 0.5))
        return float2(0.0);
    float2 uv = a.xy / a.z * c.ground_axes[0].w + 0.5;
    // The map stretches lengths by less than this out to where the reach ends.
    float around = 1.02 * reach * c.ground_axes[0].w / c.atmosphere.planet_radius;
    float2 low = uv - around;
    float2 high = uv + around;
    if (any(high < 0.0) || any(low > 1.0))
        return float2(0.0);
    low = saturate(low);
    high = saturate(high);
    uint side = FLOW_CELLS / FLOW_BLOCK;
    uint first = 0;
    for (uint i = 0; i < FLOW_MERGES && max(high.x - low.x, high.y - low.y) * float(side) > 1.0; ++i)
    {
        first += side * side;
        side /= 2;
    }
    uint2 from = min(uint2(low * float(side)), side - 1);
    uint2 to = min(uint2(high * float(side)), side - 1);
    float2 most = float2(0.0);
    for (uint y = from.y; y <= to.y; ++y)
        for (uint x = from.x; x <= to.x; ++x)
            most = max(most, c.flow_most[first + y * side + x]);
    return most;
}

// The most the noise of every scale adds to a column's cover.
float noise_most(CloudsGpu* c)
{
    float most = 0.0;
    [ForceUnroll]
    for (uint k = 0; k < NOISE_SCALES; ++k)
        most += c.scales[k].y;
    return 3.0 * most;
}

// The mean of max(x, 0) for x normal around `mean`.
float mean_positive(float mean, float deviation)
{
    float z = mean / deviation;
    if (z > 4.0)
        return mean;
    if (z < -4.0)
        return 0.0;
    return mean * standard_normal_cdf(z) + deviation * exp(-0.5 * z * z) / sqrt(TWO_PI);
}

// The mean of clamp(x, 0, 1) for x normal around `mean`.
float mean_unit(float mean, float deviation)
{
    if (deviation < 1e-3)
        return saturate(mean);
    return mean_positive(mean, deviation) - mean_positive(mean - 1.0, deviation);
}

// How sharply extinction rises from a cloud's edge, per standard deviation of the noise.
static const float EDGE = 4.0;
// Extinction of high ice cloud over `CloudsGpu.density`, and the altitudes it lies between as
// shares of the shell.
static const float ICE = 0.012;
static const float2 ICE_SPAN = float2(0.62, 0.95);

// How fast a cloud's updraft turns it over, 1/s: air rises 3 m/s in a cumulus 1 km deep, and faster
// in a deeper one (Neggers et al. 2009, J. Atmos. Sci. 66).
static const float TURNOVER = 0.003;

// The noise at a point, averaged over a width.
struct NoiseSum
{
    float billows;
    float plain;
    // Variance of what the width hides.
    float unresolved;
}

// Offset each axis by up to one coarse cell. The lattice spacing keeps it out of step with
// the noise tiles. Ease between offsets so the slope meets across cell faces.
float3 noise_offset(CloudsGpu* c, float3 p)
{
    float3 cell = p * sqrt(2.0);
    float3 uvw = (floor(cell) + smoothstep(0.0, 1.0, frac(cell)) + 0.5) / float(WARP_SIZE);
    float3 shift = c.warp.get<Texture3D<float4>>().SampleLevel(c.wrap.get(), uvw, 0.0).xyz;
    return (2.0 * shift - 1.0) / float(NOISE_CELLS);
}

// The noise at `q`, m from the planet's center in air the wind has not moved yet, of the water
// clouds (0) or of the ice (1).
NoiseSum noise_sum(CloudsGpu* c, float3 q, float width, uint kind)
{
    NoiseSum n = NoiseSum();
    for (uint k = 0; k < NOISE_SCALES; ++k)
    {
        float frequency = c.scales[k].x;
        float deviation = c.scales[k].y;
        float lod = log2(max(width * frequency * float(NOISE_SIZE), 1.0));
        float left = 0.0;
        q = turned_by(c.noise_turn, q);
        if (lod < float(NOISE_MIPS - 1))
        {
            uint m = uint(lod);
            float a = c.kept[m >> 2][m & 3];
            float b = c.kept[(m + 1) >> 2][(m + 1) & 3];
            left = lerp(a, b, lod - float(m));
            uint i = kind * NOISE_SCALES + k;
            Texture3D<float4> noise = c.noise.get<Texture3D<float4>>();
            // The offsets move with the wind. The noise rises through them at its own speed.
            float3 offset = noise_offset(c, q * frequency);
            float3 p = q * (frequency * (1.0 - c.risen[i].w)) + c.risen[i].xyz;
            float2 v = noise.SampleLevel(c.wrap.get(), p + offset, lod).xy;
            float change = c.change[k][kind];
            if (change > 0.0)
            {
                // Two independent normal variables mixed to the variance of one.
                p = q * (frequency * (1.0 - c.rising[i].w)) + c.rising[i].xyz;
                float2 next = noise.SampleLevel(c.wrap.get(), p + offset, lod).xy;
                v = v * cos(0.5 * PI * change) + next * sin(0.5 * PI * change);
            }
            n.billows += deviation * v.x;
            n.plain += deviation * v.y;
        }
        n.unresolved += deviation * deviation * (1.0 - left);
    }
    return n;
}

// How far air rises to come one standard deviation of the noise closer to saturation, m: the
// moisture of air varies by about 0.15 of its saturation, and lifting raises its share by
// L g / (cp Rv T^2) - g / (Rd T) of itself per m, 5.5e-4 at 281 K.
static const float LIFT = 270.0;

// The mean of the noise's cover over 0 where cloud is, in a column of cover `cover` and convection
// `convective`, at share `u` of its depth: towers thin out toward their tops, and sheets keep their
// cover to a flat top.
float cover_at(float cover, float convective, float u)
{
    return cover - lerp(6.0 * pow(saturate(u), 6.0), 2.6 * u * u, convective);
}

/// The share of the air at `p` that is in cloud, where the ground moved it `shift` m along its map
/// and `rise` m up and wind has blown for the time that the rows `carried` undo (`CloudsGpu`).
public float cloud_share(CloudsGpu* c, PlanetPoint p, float2 shift, float rise, float4 carried[3])
{
    if (!(p.altitude > c.bottom && p.altitude < c.top))
        return 0.0;
    float4 w = weather_over(c, turned_by(carried, moved_back(c, p.up, shift)));
    float u = (p.altitude - rise - c.bottom) / ((c.top - c.bottom) * w.y);
    if (u >= 1.0)
        return 0.0;
    float variance = 0.0;
    [ForceUnroll]
    for (uint k = 0; k < NOISE_SCALES; ++k)
        variance += c.scales[k].y * c.scales[k].y;
    return standard_normal_cdf(cover_at(w.x + rise / LIFT, w.w, max(u, 0.0)) / sqrt(variance));
}

/// The clouds' extinction at `p`, 1/m, averaged over a neighborhood `width` m wide: noise finer
/// than that counts by its distribution, so a coarse look has the mean of a fine one.
public float cloud_extinction(CloudsGpu* c, PlanetPoint p, float width)
{
    float ice;
    return cloud_extinction(c, p, width, ice);
}

/// `cloud_extinction`, and how much of it is by `ice`.
public float cloud_extinction(CloudsGpu* c, PlanetPoint p, float width, out float ice)
{
    ice = 0.0;
    if (!(p.altitude > c.bottom && p.altitude < c.top))
        return 0.0;
    // Clouds keep the shape they would have without the ground and move with their air, but water
    // condenses at an altitude, whichever air rises past it, and more of it the more air rose.
    float above = p.altitude - c.bottom;
    float altitude = p.altitude;
    float3 here = p.up * (c.atmosphere.planet_radius + altitude);
    p = without_ground(c, p);
    float span = c.top - c.bottom;
    float share = (p.altitude - c.bottom) / span;
    float ice_at = (share - ICE_SPAN.x) / (ICE_SPAN.y - ICE_SPAN.x);
    bool icy = ice_at > 0.0 && ice_at < 1.0;
    float4 w = weather_at(c, p.up, icy);
    icy = icy && w.z > 0.0;
    float cover = w.x + (altitude - p.altitude) / LIFT;
    float tall = w.y;
    float u = max(share / tall, 0.0);
    float mean = cover_at(cover, w.w, u);
    bool wet = u < 1.0 && mean + noise_most(c) > 0.0;
    if (!wet && !icy)
        return 0.0;

    // Sheets keep the stretch that the ground gave their air over hours. Convection turns a cloud's
    // billows over within minutes, so they show none of it.
    float3 q = lerp(p.up * (c.atmosphere.planet_radius + p.altitude), here, w.w);
    // Droplets that rose from the base at a speed proportional to the cloud's depth have been blown
    // this far off by the wind's change with height, along a parabola.
    float rise = max(p.altitude - c.bottom, 0.0);
    float lean = rise * rise / (2.0 * TURNOVER * tall * span);
    bool apart = icy && c.shear.w > 0.0;
    NoiseSum low = NoiseSum();
    NoiseSum high = NoiseSum();
    [MaxIters(2)]
    for (uint i = 0; i < 2; ++i)
    {
        // One look serves both where one wind carries them.
        if (i == 0 ? !(wet || !apart) : !apart)
            continue;
        float3 from = i == 0 ? turned_by(c.carried, q - cross(c.shear.xyz, p.up) * lean) : turned_by(c.ice_carried, q);
        NoiseSum n = noise_sum(c, from, width, i);
        if (i == 0)
            low = n;
        if (i == 1 || !apart)
            high = n;
    }
    // Billows for convective air, plain noise for sheets, and between them a mix of the same variance.
    float2 mix = float2(w.w, 1.0 - w.w) / length(float2(w.w, 1.0 - w.w));
    float sum = low.billows * mix.x + low.plain * mix.y;
    float spread = sqrt(low.unresolved);
    float extinction = 0.0;
    if (wet)
    {
        // Condensed water grows with height over a flat base.
        float over = above / (span * tall);
        float water = smoothstep(0.0, 0.06, over) * lerp(0.35, 1.0, sqrt(saturate(over)));
        extinction = c.density * lerp(0.45, 1.0, w.w) * water * mean_unit(EDGE * (mean + sum), EDGE * spread);
    }
    if (icy)
    {
        float layer = 4.0 * ice_at * (1.0 - ice_at);
        ice = c.density * ICE * layer * mean_unit(w.z * 3.0 - 1.5 + high.plain, sqrt(high.unresolved));
        extinction += ice;
    }
    return extinction;
}

// Shadows.

/// Optical depth `k` of a shadow map, from where the clouds begin to well inside a dense one.
public float cloud_shadow_depth(uint k)
{
    return 0.18 * (exp2(1.07 * float(k)) - 1.0);
}

// The finest shadow map that holds the point `at` on the maps' axes, m from the planet's center.
uint shadow_level(ShadowFrame* f, float2 at)
{
    for (uint i = 0; i < SHADOW_LEVELS - 1; ++i)
    {
        float2 e = abs(at - f.levels[i].xy) / f.levels[i].z;
        if (max(e.x, e.y) < 0.5 - 2.0 / float(SHADOW_SIZE))
            return i;
    }
    return SHADOW_LEVELS - 1;
}

// The shadow maps' axes at the zenith `up`: times a point's distance from the planet's center, where
// the point lies on them.
float2 across_maps(ShadowFrame* f, float3 up)
{
    return float2(dot(up, f.across.xyz), dot(up, f.along.xyz));
}

// The texture coordinates of the point `at` on the maps' axes, on map `level`.
float2 map_uv(ShadowFrame* f, uint level, float2 at)
{
    return (at - f.levels[level].xy) / f.levels[level].z + 0.5;
}

// Map weights for direct sunlight in x and for the slab and air in y.
// The maps march the sunward half of each line. At the limb a texel can straddle the
// shell's edge, and on the far half the same altitude would read the opposite point.
// Give the map its full weight once the whole bilinear footprint is inside the limb.
float2 shadow_share(CloudsGpu* c, PlanetPoint p)
{
    ShadowFrame* f = c.frame;
    float mu = dot(p.up, f.to_sun.xyz);
    if (mu <= 0.0)
        return float2(0.0);
    float outer = c.atmosphere.planet_radius + c.top;
    float2 across = across_maps(f, p.up);
    float2 top = outer * across;
    float texel = f.levels[shadow_level(f, top)].w;
    float limb = saturate((outer - length(top)) / (sqrt(2.0) * texel));
    // The whole column still informs the slab where a texel spans several clouds.
    // Fade out the direct shadow over distance, independently of the map boundaries.
    float2 at = (c.atmosphere.planet_radius + p.altitude) * across;
    float2 offset = abs(at - f.levels[0].xy);
    float width = 2.0 * max(offset.x, offset.y);
    return limb * float2(1.0 - smoothstep(f.levels[2].z, f.levels[3].z, width), 1.0);
}

// Interpolate between knots on one line. Neighboring lines can start in different
// clouds, or miss the shell's clouds altogether.
float depth_at_height(Texture2DArray<float4> map, int2 q, int layer, float4 last, float height)
{
    float4 a = map.Load(int4(q, layer, 0));
    if (height >= a.x)
        return 0.0;
    float4 b = map.Load(int4(q, layer + 1, 0));
    float altitudes[SHADOW_DEPTHS] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w, last.x, last.y };
    for (uint k = 1; k < SHADOW_DEPTHS; ++k)
    {
        if (height >= altitudes[k])
        {
            float share = (altitudes[k - 1] - height) / (altitudes[k - 1] - altitudes[k]);
            return min(lerp(cloud_shadow_depth(k - 1), cloud_shadow_depth(k), share), last.z);
        }
    }
    return last.z;
}

float4 mapped_depths(CloudsGpu* c, PlanetPoint p, bool direct)
{
    ShadowFrame* f = c.frame;
    float2 across = across_maps(f, p.up);
    float2 at = across * (c.atmosphere.planet_radius + p.altitude);
    uint level = shadow_level(f, at);
    float2 texel = map_uv(f, level, at) * float(SHADOW_SIZE) - 0.5;
    int2 corner = int2(floor(texel));
    float2 t = texel - floor(texel);
    Texture2DArray<float4> map = c.shadow.get<Texture2DArray<float4>>();
    int layer = int(level * SHADOW_LAYERS);
    // A slab uses the mean depths, but direct sunlight averages the light let through.
    float3 lines[4];
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
    {
        int2 q = clamp(corner + int2(int(i & 1), int(i >> 1)), int2(0), int2(int(SHADOW_SIZE) - 1));
        float4 last = map.Load(int4(q, layer + 2, 0));
        float depth = last.z;
        if (direct && p.altitude > c.bottom)
            depth = depth_at_height(map, q, layer, last, p.altitude);
        lines[i] = float3(depth, last.z, exp(-c.broad_share * depth));
    }
    float3 line = lerp(lerp(lines[0], lines[1], t.x), lerp(lines[2], lines[3], t.x), t.y);
    // A column lies in the map where its top does, which can be past the edge of the point's own.
    float2 top = across * (c.atmosphere.planet_radius + c.top);
    uint over = shadow_level(f, top);
    float3 column = float3(map_uv(f, over, top), float(over * SHADOW_LAYERS) + 2.0);
    return float4(line.xy, map.SampleLevel(c.clamped.get(), column, 0.0).w, line.z);
}

// The step between halves from 4 to 8 km, m.
static const float HALF_STEP = 4.0;

/// The share of the sun's light at `p` that the ground does not stop, by the shadow maps.
public float ground_light(CloudsGpu* c, PlanetPoint p)
{
    if (!(c.ground_axes[0].w > 0.0))
        return 1.0;
    ShadowFrame* f = c.frame;
    float2 at = across_maps(f, p.up) * (c.atmosphere.planet_radius + p.altitude);
    uint level = shadow_level(f, at);
    float2 texel = map_uv(f, level, at) * float(SHADOW_SIZE) - 0.5;
    int2 corner = int2(floor(texel));
    float2 t = texel - floor(texel);
    // Along its line, what each texel holds is as soft as it is wide, and never finer than a half can
    // tell mountains' altitudes apart.
    float soft = max(f.levels[level].w * abs(dot(p.up, f.to_sun.xyz)), HALF_STEP);
    Texture2DArray<float> map = c.ground_shadow.get<Texture2DArray<float>>();
    float4 lit;
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
    {
        int2 q = clamp(corner + int2(int(i & 1), int(i >> 1)), int2(0), int2(int(SHADOW_SIZE) - 1));
        lit[i] = saturate((p.altitude - map.Load(int4(q, int(level), 0))) / soft + 0.5);
    }
    return lerp(lerp(lit.x, lit.y, t.x), lerp(lit.z, lit.w, t.x), t.y);
}

// Steps of a march toward a light the shadow maps are not made for.
static const uint LIGHT_STEPS = 12;

float march_depth(CloudsGpu* c, float3 p_render, float3 dir, float t, uint n, bool local)
{
    AtmosphereGpu* a = c.atmosphere;
    PlanetPoint p = planet_point(a, p_render);
    float2 span = cloud_span(c, p.altitude, dot(dir, p.up), t);
    if (!(span.y > span.x))
        return 0.0;
    float depth = 0.0;
    for (uint i = 0; i < n; ++i)
    {
        // A lit edge can be much thinner than the rest of the way out of the shell.
        // Cubic spacing near the edge, easing off to also resolve the ice aloft.
        float2 ends = float2(float(i), float(i + 1)) / float(n);
        if (local)
            ends *= ends * ends * (2.0 - ends);
        ends *= span.y - span.x;
        float dt = ends.y - ends.x;
        float s = span.x + 0.5 * (ends.x + ends.y);
        depth += cloud_extinction(c, planet_point(a, p_render + dir * s), local ? 0.25 * dt : dt) * dt;
    }
    return depth;
}

/// The clouds' optical depth over `t` m, possibly +inf, from `p_render` along unit `dir`, marched in
/// `n` steps.
public float cloud_depth(CloudsGpu* c, float3 p_render, float3 dir, float t, uint n)
{
    return march_depth(c, p_render, dir, t, n, false);
}

/// The optical depth toward the sun in x, across the shell on that line in y and along
/// the local vertical in z, with the transmitted share of direct light in w.
/// Beyond the maps a ray can cross both sides of the shell.
public float4 cloud_shadow(CloudsGpu* c, float3 p_render, PlanetPoint p)
{
    float2 share = shadow_share(c, p);
    float4 depths = float4(0.0);
    if (share.y > 0.0)
        depths = mapped_depths(c, p, share.x > 0.0);
    if (share.x < 1.0)
    {
        float3 sun = c.frame.to_sun.xyz;
        float3 base = p_render - p.up * p.altitude;
        float3 marched = float3(0.0);
        // Keep one copy of the march in the view kernel.
        [MaxIters(3)]
        for (uint i = 0; i < (share.y < 1.0 ? 3u : 1u); ++i)
        {
            float3 dir = i == 0 ? sun : i == 1 ? -sun : p.up;
            marched[i] = march_depth(c, i == 2 ? base : p_render, dir, positive_infinity(), LIGHT_STEPS, i == 0);
        }
        marched.y += marched.x;
        depths = lerp(float4(marched, exp(-c.broad_share * marched.x)), depths, share.xyyx);
    }
    return depths;
}

/// Whether `c` holds clouds: a record without any stands for clear air.
public bool clouds_present(CloudsGpu* c)
{
    return may3(MAY3_MEDIUM_LAYER) && c.top > c.bottom;
}

// Whether the shadow maps are made for light from unit `dir`: within a sun's disc of theirs.
bool mapped(ShadowFrame* f, float3 dir)
{
    return f.to_sun.w > 0.0 && dot(f.to_sun.xyz, dir) > 0.9999;
}

/// The share of a directional light toward unit `dir` that the clouds let through to `p_render`, with
/// the light droplets barely turn counted as let through. Air can use coarser shadows than surfaces.
public float cloud_light(CloudsGpu* c, float3 p_render, float3 dir, bool diffuse_air = false)
{
    PlanetPoint p = planet_point(c.atmosphere, p_render);
    if (p.altitude >= c.top && dot(dir, p.up) >= 0.0)
        return 1.0;
    float share = 0.0;
    float passed = 0.0;
    if (mapped(c.frame, dir))
    {
        float2 weights = shadow_share(c, p);
        share = diffuse_air ? weights.y : weights.x;
        if (share > 0.0)
            passed = mapped_depths(c, p, true).w;
    }
    if (share < 1.0)
    {
        // One call site: a path kernel holds a copy of this march for each.
        float marched = march_depth(c, p_render, dir, positive_infinity(), LIGHT_STEPS, !diffuse_air);
        passed = lerp(exp(-c.broad_share * marched), passed, share);
    }
    return passed;
}

// The share of a directional light toward unit `to_light` that reaches the air at `p_render`: what
// the clouds let through, and of the sun's what the ground does.
float air_light(CloudsGpu* c, float3 p_render, float3 to_light)
{
    float light = cloud_light(c, p_render, to_light, true);
    if (light > 0.0 && mapped(c.frame, to_light))
        light *= ground_light(c, planet_point(c.atmosphere, p_render));
    return light;
}

// Seen from higher in the air, a hemisphere of reflected light covers more of the deck.
// Blend to the next coarser map both at its scale and at the edge of the finer one.
float4 reflected_deck(CloudsGpu* c, PlanetPoint p)
{
    ShadowFrame* f = c.frame;
    float2 at = across_maps(f, p.up) * (c.atmosphere.planet_radius + c.bottom);
    uint i = 0;
    float blend = 0.0;
    for (; i < SHADOW_LEVELS - 1; ++i)
    {
        float4 level = f.levels[i];
        float2 offset = abs(at - level.xy) / level.z;
        float extent = (p.altitude - c.bottom) / (level.w * float(SHADOW_BLOCK));
        blend = max(smoothstep(1.0, 4.0, extent), smoothstep(0.25, 0.5, max(offset.x, offset.y)));
        if (blend < 1.0)
            break;
    }
    Texture2DArray<float4> map = c.reflected.get<Texture2DArray<float4>>();
    float4 light = map.SampleLevel(c.clamped.get(), float3(map_uv(f, i, at), float(i)), 0.0);
    if (i + 1 == SHADOW_LEVELS)
        return light;
    float4 next = map.SampleLevel(c.clamped.get(), float3(map_uv(f, i + 1, at), float(i + 1)), 0.0);
    return lerp(light, next, blend);
}

// Light reflected by the clouds and scattered back by the air. For Rayleigh scattering
// exactly half the phase integral lies in the lower hemisphere. Approximate the other
// scatterers as isotropic and the air path by the cosine-weighted mean secant.
float3 cloud_bounce(CloudsGpu* c, float3 pos, float3 to_light)
{
    AtmosphereGpu* a = c.atmosphere;
    if (!mapped(c.frame, to_light))
        return float3(0.0);
    PlanetPoint p = planet_point(a, pos);
    if (p.altitude <= c.bottom || dot(p.up, to_light) <= 0.0)
        return float3(0.0);
    float4 deck = reflected_deck(c, p);
    if (p.altitude <= deck.w)
        return float3(0.0);
    float3 depth = atmosphere_optical_depth(a, pos, -p.up, p.altitude - deck.w);
    return a.multiple_scattering_scale * (0.5 * INV_PI) * deck.rgb * exp(-2.0 * depth);
}

// The two-stream reflectance of the molecular column above the cloud. A diffuse
// stream travels twice the vertical depth and half its scattering changes streams.
float3 returned_skylight(CloudsGpu* c, PlanetPoint p)
{
    AtmosphereGpu* a = c.atmosphere;
    float top = a.top_radius - a.planet_radius;
    if (p.altitude >= top)
        return float3(0.0);
    float column = a.rayleigh_scale * (exp(-p.altitude * a.inv_rayleigh_scale) - exp(-top * a.inv_rayleigh_scale));
    float3 tau = a.rayleigh.rgb * column;
    PlanetPoint air = { p.up, p.altitude + a.rayleigh_scale };
    return a.multiple_scattering_scale * reflected_deck(c, air).rgb * tau / (1.0 + tau);
}

// Steps of `air_lit`'s march.
static const uint AIR_STEPS = 64;

// The ratio to clear air of the radiance past `origin` along unit `dir`, in shadow and
// lit from below by the clouds, from a march offset by `jitter`.
float3 air_lit(CloudsGpu* c, float3 origin, float3 dir, float jitter, uint steps)
{
    AtmosphereGpu* a = c.atmosphere;
    uint64_t air = (uint64_t)a;
    FoldGpu* fold = a.fold;
    float h = max(atmosphere_altitude(a, origin), 0.0);
    float mu = dot(dir, atmosphere_zenith(a, origin));
    float end = atmosphere_ray_hits_ground(a, h, mu) ? atmosphere_distance_to_ground(a, h, mu) : atmosphere_span(a, h, mu).y;
    if (end <= 0.0)
        return float3(1.0);
    float3 open = float3(0.0);
    float3 shaded = float3(0.0);
    float3 open_through = float3(1.0);
    float3 shaded_through = float3(1.0);
    for (uint i = 0; i < steps; ++i)
    {
        float2 s = AtmosphereMedium.step(air, origin, dir, end, i, steps, jitter);
        float3 p = origin + dir * s.x;
        MediumPoint m = AtmosphereMedium.sample(air, p);
        float3 all = float3(0.0);
        float3 left = float3(0.0);
        for (uint l = 0; l < fold.folded_count; ++l)
        {
            float3 to_light = fold.folded_direction[l].xyz;
            float3 e = atmosphere_folded_illuminance(a, l);
            float3 once = e * AtmosphereMedium.light_scattering(air, m, p, to_light, dir, origin);
            float3 often = e * AtmosphereMedium.multiple_scattering(air, p, to_light, dir);
            all += once + often;
            if (any(once > 0.0))
                once *= air_light(c, p, to_light);
            left += once + often + e * cloud_bounce(c, p, to_light);
        }
        march_step(m.sigma_t, m.sigma_s * all, s.y, open, open_through);
        march_step(m.sigma_t, m.sigma_s * left, s.y, shaded, shaded_through);
    }
    return select(open > 0.0, shaded / open, float3(1.0));
}

// Light inside a cloud, from the slab tables.

float slab_log(float x)
{
    return log(1.0 + x / SLAB_KNEE);
}

float texel_center(float unit, uint n)
{
    return (saturate(unit) * float(n - 1) + 0.5) / float(n);
}

// What a point of a cloud is like in the tables: a slab of broad optical depth `total`, `above` of
// it over the point.
struct SlabPoint
{
    float total;
    float above;

    float2 uv()
    {
        float t = clamp(total, 1e-4, SLAB_MOST);
        float over = clamp(above * t / max(total, 1e-4), 0.0, t);
        return float2(texel_center(0.5 + 0.5 * (slab_log(over) - slab_log(t - over)) / slab_log(t), SLAB_DEPTHS),
                      texel_center(slab_log(t) / slab_log(SLAB_MOST), SLAB_TOTALS));
    }
}

// Radiance per unit broad depth scattered toward a view along zenith cosine `mu_view` from sunlight
// scattered before, for unit irradiance facing the sun; `cosine` is between the view ray and the
// direction toward the sun.
float slab_sunlight(CloudsGpu* c, SlabPoint p, float mu_sun, float mu_view, float cosine)
{
    float sines = sqrt(max((1.0 - mu_sun * mu_sun) * (1.0 - mu_view * mu_view), 0.0));
    float azimuth = sines > 1e-5 ? clamp((cosine - mu_sun * mu_view) / sines, -1.0, 1.0) : 1.0;
    // Chebyshev's recurrence for the cosines of the azimuth's multiples.
    float4 low = float4(1.0, azimuth, 0.0, 0.0);
    low.z = 2.0 * azimuth * low.y - low.x;
    low.w = 2.0 * azimuth * low.z - low.y;
    float4 high;
    high.x = 2.0 * azimuth * low.w - low.z;
    high.y = 2.0 * azimuth * high.x - low.w;
    high.z = 2.0 * azimuth * high.y - high.x;
    high.w = 2.0 * azimuth * high.z - high.y;
    float2 uv = p.uv();
    float sun = sqrt(asin(mu_sun) * 2.0 / PI) * float(SLAB_SUNS - 1);
    uint i = min(uint(sun), SLAB_SUNS - 2);
    float view = acos(clamp(mu_view, -1.0, 1.0)) / PI * float(SLAB_VIEWS - 1) + 0.5;
    SamplerState s = c.clamped.get();
    float2 j = float2(0.0);
    [ForceUnroll]
    for (uint k = 0; k < 2; ++k)
    {
        float3 at = float3(uv, (float((i + k) * SLAB_VIEWS) + view) / float(SLAB_SUNS * SLAB_VIEWS));
        j[k] = dot(low, c.slab_sun[0].get<Texture3D<float4>>().SampleLevel(s, at, 0.0))
            + dot(high, c.slab_sun[1].get<Texture3D<float4>>().SampleLevel(s, at, 0.0));
    }
    return max(lerp(j.x, j.y, sun - float(i)), 0.0) * mu_sun;
}

// Radiance per unit broad depth scattered toward a view from unit radiance over the slab.
float slab_skylight(CloudsGpu* c, SlabPoint p, float mu_view)
{
    float view = texel_center(acos(clamp(mu_view, -1.0, 1.0)) / PI, SLAB_VIEWS);
    return c.slab_sky.get<Texture3D<float4>>().SampleLevel(c.clamped.get(), float3(p.uv(), view), 0.0).x;
}

/// Direct reflectance, direct transmittance and diffuse reflectance at broad depth `total`.
public float3 slab_flux(CloudsGpu* c, float total, float mu_sun)
{
    float2 uv = float2(texel_center(sqrt(asin(mu_sun) * 2.0 / PI), SLAB_SUNS),
                       texel_center(slab_log(min(total, SLAB_MOST)) / slab_log(SLAB_MOST), SLAB_TOTALS));
    return c.slab_flux.get<Texture2D<float4>>().SampleLevel(c.clamped.get(), uv, 0.0).xyz;
}

/// Sum the exchanges between the ground and the slab. The droplets conserve light, so the
/// complement of diffuse reflectance is diffuse transmittance from either side.
public float3 ground_return(CloudsGpu* c, float3 flux, float3 sun, float3 sky)
{
    float3 albedo = c.ground_albedo.rgb;
    return albedo * (sun * flux.y + sky * (1.0 - flux.z)) / (1.0 - albedo * flux.z);
}

/// The broad phase function (`Droplets::phase`) at the cosine between the view ray and the
/// direction toward the light.
public float cloud_phase(CloudsGpu* c, float cosine)
{
    return c.isotropic * INV_FOUR_PI + (1.0 - c.isotropic) * draine_phase(c.draine_g, c.draine_alpha, cosine);
}

// The cosine of a draw of Draine's phase function from a uniform number. Over s^2 = 1 + g^2 - 2 g c,
// the density's integral is a sum of powers of s, which is bisected.
float sample_draine_cosine(float g, float alpha, float u)
{
    float square = 1.0 + g * g;
    float k = alpha / (4.0 * g * g);
    // From the forward end, up to a factor.
    float3 weights = float3(-1.0 - k * square * square, -2.0 * k * square, k / 3.0);
    float2 ends = float2(1.0 - g, 1.0 + g);
    float first = dot(weights, float3(1.0 / ends.x, ends.x, ends.x * ends.x * ends.x));
    float last = dot(weights, float3(1.0 / ends.y, ends.y, ends.y * ends.y * ends.y));
    float target = lerp(first, last, u);
    for (uint i = 0; i < 23; ++i)
    {
        float s = 0.5 * (ends.x + ends.y);
        if (dot(weights, float3(1.0 / s, s, s * s * s)) < target)
            ends.x = s;
        else
            ends.y = s;
    }
    float s = 0.5 * (ends.x + ends.y);
    return clamp((square - s * s) / (2.0 * g), -1.0, 1.0);
}

/// A direction scattered from travel direction `d`, drawn from three uniform numbers with density
/// `cloud_phase`: light scattered hundreds of times keeps its weight.
public float3 sample_cloud_phase(CloudsGpu* c, float3 d, float3 u)
{
    float cosine = u.z < c.isotropic ? 1.0 - 2.0 * u.x : sample_draine_cosine(c.draine_g, c.draine_alpha, u.x);
    return direction_about(d, cosine, TWO_PI * u.y);
}

// The lowest sun the slab tables are read at: a slab's light goes to 0 with it, but a planet's
// clouds still see a sun a little below their own horizon.
static const float LOWEST_SUN = 0.03;
// How far a cloud that stands alone leans toward the light, fitted to the path-traced reference: an
// endless slab that faces the light would keep what a cloud lets out of its other sides.
static const float SIDE_LIGHT = 0.5;

/// Radiance per meter that the clouds at `p`, of extinction `extinction`, scatter toward a view
/// along unit `dir`: the folded lights through the atmosphere and the clouds in front, scattered
/// once and many times, and the light of the sky above and the ground below. Nits, Rec.2020.
public float3 cloud_source(CloudsGpu* c, float3 p_render, PlanetPoint p, float extinction, float3 dir)
{
    AtmosphereGpu* a = c.atmosphere;
    float mu_view = dot(dir, p.up);
    FoldGpu* fold = a.fold;
    float3 light = float3(0.0);
    for (uint l = 0; l < fold.folded_count; ++l)
    {
        float3 to_light = fold.folded_direction[l].xyz;
        float mu = dot(to_light, p.up);
        float3 clear = atmosphere_transmittance_to_space(a, p.altitude, mu);
        float3 e = atmosphere_folded_illuminance(a, l);
        float low = max(mu, LOWEST_SUN);
        float3 depths;
        float passed;
        float open = 1.0;
        if (mapped(c.frame, to_light))
        {
            float4 shadow = cloud_shadow(c, p_render, p);
            depths = shadow.xyz;
            passed = shadow.w;
            open = ground_light(c, p);
        }
        else
        {
            depths.x = cloud_depth(c, p_render, to_light, positive_infinity(), LIGHT_STEPS);
            passed = exp(-c.broad_share * depths.x);
            depths.y = 2.0 * depths.x;
            depths.z = low * depths.y;
        }
        depths *= c.broad_share;
        depths.y = max(depths.y, max(depths.x, 1e-6));
        // A sheet's column is as deep as the line toward the light times its cosine, and a cloud that
        // stands alone at least as deep as the line: its side faces the light, and the slab leans from
        // the zenith toward it.
        float facing = lerp(low, clamp(depths.z / depths.y, low, 1.0), SIDE_LIGHT);
        float cosine = dot(dir, to_light);
        float lean = sqrt((1.0 - facing * facing) / max(1.0 - mu * mu, 1e-6));
        float leaning = clamp(cosine * facing + (mu_view - mu * cosine) * min(lean, 1.0), -1.0, 1.0);
        SlabPoint lit = { depths.y * facing, depths.x * facing };
        light += open * e * clear * (c.broad_albedo * cloud_phase(c, cosine) * passed
                                     + slab_sunlight(c, lit, facing, leaning, cosine));
        SlabPoint s = { depths.z, depths.z * depths.x / depths.y };
        // The sky's light, taken as even over the hemisphere, and the ground's.
        float3 sky = e * atmosphere_sky_irradiance(a, mu);
        if (mu > 0.0 && mapped(c.frame, to_light))
            sky += e * returned_skylight(c, p);
        float3 sun = e * atmosphere_transmittance_to_space(a, 0.0, mu) * max(mu, 0.0);
        float3 ground = ground_return(c, slab_flux(c, s.total, low), sun, sky);
        SlabPoint below = { s.total, s.total - s.above };
        light += INV_PI * (sky * slab_skylight(c, s, mu_view) + ground * slab_skylight(c, below, -mu_view));
    }
    return c.broad_share * extinction * light;
}

// The first step of a camera ray from inside the clouds, m, and the longest from far away: a wide ray
// still crosses thin sheets.
static const float NEAREST_STEP = 15.0;
static const float FARTHEST_STEP = 60.0;
// A march stops when the clouds in front let through less.
static const float LEAST_THROUGH = 0.003;
/// The least share of a view the real-time march lights a step for.
public static const float LIT_SHARE = 0.01;

// Steps whose clouds are bounded at once.
static const uint BOUNDED_STEPS = 16;

/// The altitudes that can hold clouds near a point, as shares of the shell.
public struct CloudBounds
{
    public float wet;   ///< none but ice at or above it
    public bool ice;    ///< whether there is ice where ice lies
    public float moved; ///< how far from there the ground may have moved it

    /// Whether clouds can lie between two altitudes, as shares of the shell.
    public bool holds(float lowest, float highest)
    {
        return lowest < wet || ice && highest > ICE_SPAN.x - moved && lowest < ICE_SPAN.y + moved;
    }
}

/// Bounds of `cloud_extinction` within `reach` m of `p`.
public CloudBounds cloud_bounds(CloudsGpu* c, PlanetPoint p, float reach)
{
    CloudBounds b = { 1.0, true, 1.0 };
    float2 moved = flow_reach(c, p.up, reach);
    if (reach + moved.x > c.atmosphere.planet_radius * PI * float(WEATHER_REACH) / float(WEATHER_HEIGHT))
        return b;
    float4 w = most_weather(c, turned_by(c.carried, p.up));
    if (c.shear.w > 0.0)
        w.z = most_weather(c, turned_by(c.ice_carried, p.up)).z;
    // `cloud_extinction` takes at least the smaller of its two shapes off the cover.
    float most = max(w.x + moved.y / LIFT + noise_most(c), 0.0);
    float u = min(max(pow(most / 6.0, 1.0 / 6.0), sqrt(most / 2.6)), 1.0);
    // Past the rounding of either side.
    b.moved = 1.0001 * moved.y / (c.top - c.bottom);
    b.wet = w.y * u * 1.0001 + b.moved;
    b.ice = w.z > 0.0;
    return b;
}

// The light leaving an opaque step comes from near its front. Shift the fronts together
// so they leave no bands, keeping the two ends of the shell fixed.
float2 step_ends(uint i, uint end, uint n, float shift, float length, float k, float scale)
{
    float2 x = (float2(float(i), float(end)) + shift) / float(n);
    float2 ends = k > 1e-3 ? scale * (exp(k * x) - 1.0) : length * x;
    return float2(i == 0 ? 0.0 : ends.x, end == n ? length : ends.y);
}

/// The clouds over `t` m, possibly +inf, from `eye` along unit `dir`, marched in at most `most`
/// steps that start about as long as the ray is wide, `spread` radians across, and grow to the end,
/// with four uniform draws in `jitter` for the step boundaries, extinction, scattering and which
/// faint steps to light. Steps that hide less than `least` of the view are lit in proportion to what
/// they hide, each for `least` of it, which keeps the light's mean over `jitter`. The clouds' distance
/// and motion are the mean over what each step hides.
public MediumLayer clouds_seen(CloudsGpu* c, float3 eye, float3 dir, float t, float spread, uint most, float4 jitter, float least)
{
    MediumLayer seen = no_layer();
    float through = 1.0;
    AtmosphereGpu* a = c.atmosphere;
    PlanetPoint from = planet_point(a, eye);
    float2 span = cloud_span(c, from.altitude, dot(dir, from.up), t);
    float length = span.y - span.x;
    if (!(length > 0.0))
        return seen;
    // Steps e^k apart that cover the span: k solves L k / (n d) = e^k - 1 for a first step d.
    float first = clamp(span.x * spread, NEAREST_STEP, FARTHEST_STEP);
    uint n = clamp(uint(ceil(length / first)), 1u, most);
    float ratio = length / (float(n) * first);
    float k = 0.0;
    if (ratio > 1.0)
    {
        k = 2.0 * log(ratio) + 0.1;
        for (uint i = 0; i < 6; ++i)
            k = log(1.0 + ratio * k);
    }
    float scale = k > 1e-3 ? length / (exp(k) - 1.0) : 0.0;
    float weight = 0.0;
    float at = 0.0;
    float frozen = 0.0;
    float shift = jitter.x - 0.5;
    // What faint steps hide since one was last lit.
    float unlit = -least * jitter.w;
    float mu = dot(dir, from.up);
    float inv_height = 1.0 / (c.top - c.bottom);
    CloudBounds bounds = CloudBounds();
    for (uint i = 0; i < n; ++i)
    {
        if (i % BOUNDED_STEPS == 0)
        {
            float2 ends = span.x + step_ends(i, min(i + BOUNDED_STEPS, n), n, shift, length, k, scale);
            bounds = cloud_bounds(c, planet_point(a, eye + dir * (0.5 * (ends.x + ends.y))), 0.5 * (ends.y - ends.x));
            float lowest = clamp(-(a.planet_radius + from.altitude) * mu, ends.x, ends.y);
            float3 h = float3(atmosphere_altitude(a, eye + dir * lowest), atmosphere_altitude(a, eye + dir * ends.x),
                              atmosphere_altitude(a, eye + dir * ends.y));
            h = (h - c.bottom) * inv_height;
            if (!bounds.holds(h.x - 1e-4, max(h.y, h.z) + 1e-4))
            {
                i += BOUNDED_STEPS - 1;
                continue;
            }
        }
        float2 ends = step_ends(i, i + 1, n, shift, length, k, scale);
        float dt = ends.y - ends.x;
        float s = span.x + ends.x + jitter.y * dt;
        float3 p_render = eye + dir * s;
        PlanetPoint p = planet_point(a, p_render);
        float share = (p.altitude - c.bottom) * inv_height;
        if (!bounds.holds(share, share))
            continue;
        float ice;
        // A long step can be many pixels deep. Match the filter's area to a
        // slice one pixel wide along the ray so fine silhouettes survive.
        float width = s * spread;
        float footprint = sqrt(width * max(width, dt));
        float extinction = cloud_extinction(c, p, 0.5 * footprint, ice);
        if (!(extinction > 0.0))
            continue;
        float passed = exp(-c.broad_share * extinction * dt);
        float hidden = through * (1.0 - passed);
        at += hidden * s;
        weight += hidden;
        frozen += hidden * ice / extinction;
        through *= passed;
        float lit = hidden;
        if (hidden < least)
        {
            unlit += hidden;
            lit = unlit > 0.0 ? least : 0.0;
            unlit -= lit;
        }
        if (lit > 0.0)
        {
            // Lit where light that leaves the step toward the eye was scattered, not where it is
            // looked at: at a dense cloud's edge light fades within less than a step.
            float leaves = -log(1.0 - frac(jitter.z + 0.61803399 * float(i + 1)) * (1.0 - passed)) / (c.broad_share * extinction);
            p_render = eye + dir * (span.x + ends.x + leaves);
            p = planet_point(a, p_render);
            float3 source = cloud_source(c, p_render, p, extinction, dir);
            seen.radiance += lit * source / (c.broad_share * extinction);
        }
        if (through < LEAST_THROUGH)
        {
            seen.radiance /= weight;
            through = 0.0;
            break;
        }
    }
    seen.transmittance = float3(through);
    if (weight > 0.0)
    {
        seen.distance = at / weight;
        PlanetPoint p = planet_point(a, eye + dir * seen.distance);
        seen.moved = cross(lerp(c.turned.xyz, c.ice_turned.xyz, frozen / weight), p.up * (a.planet_radius + p.altitude));
    }
    return seen;
}

// The accumulation reference: the same field and droplets, their broad phase function too, without the
// shadow maps, the slab tables or steps a view's footprint sets.

// Stretches of a flight whose densest cloud is bounded at once, m: far shorter than the weather map's
// texels, so that its cover hardly bends inside one.
static const float FLIGHT_STRETCH = 1000.0;
static const float FLIGHT_MARGIN = 0.5;

float next_unit(inout uint state)
{
    state = pcg(state);
    return unit_float(state);
}

// The clouds' largest extinction between the points p0 and p1 of a stretch.
float cloud_majorant(CloudsGpu* c, PlanetPoint p0, PlanetPoint p1)
{
    float4 w = max(weather_at(c, p0.up, true), weather_at(c, p1.up, true));
    // The ground moves air by more than a stretch's ends tell.
    float2 uv = ground_uv(c, p0.up);
    if (all(abs(uv - 0.5) < 0.5 + FLIGHT_STRETCH * c.ground_axes[0].w / c.atmosphere.planet_radius))
        return c.broad_share * c.density * (1.0 + ICE);
    float ice = w.z > 0.0 ? ICE : 0.0;
    float water = w.x + noise_most(c) + FLIGHT_MARGIN > 0.0 ? 1.0 : 0.0;
    return c.broad_share * c.density * (water + ice);
}

// Where a droplet next stops light from `p_render` along unit `dir` within `t` m, drawn by delta
// tracking; +inf where none does.
float cloud_flight(CloudsGpu* c, float3 p_render, float3 dir, float t, inout uint state)
{
    AtmosphereGpu* a = c.atmosphere;
    PlanetPoint from = planet_point(a, p_render);
    float2 span = cloud_span(c, from.altitude, dot(dir, from.up), t);
    float start = span.x;
    while (start < span.y)
    {
        float end = min(start + FLIGHT_STRETCH, span.y);
        float majorant = cloud_majorant(c, planet_point(a, p_render + dir * start), planet_point(a, p_render + dir * end));
        float s = start;
        while (majorant > 0.0)
        {
            s -= log(1.0 - next_unit(state)) / majorant;
            if (s >= end)
                break;
            if (next_unit(state) * majorant < c.broad_share * cloud_extinction(c, planet_point(a, p_render + dir * s), 1.0))
                return s;
        }
        start = end;
    }
    return positive_infinity();
}

// Legs of a reference path at most, and those before it may end by chance.
static const uint REFERENCE_LEGS = 1024;
static const uint CERTAIN_LEGS = 64;

/// The radiance that reaches `p_render` along unit `dir` from the air, the clouds, the virtual ground
/// and the night sky, one path traced through all of them from random numbers seeded by `seed`:
/// flights through the clouds by delta tracking, through the air in one of the Rec.2020 bands
/// weighed by all three, and at every scattering one folded light through both.
public float3 clouds_reference_sky(CloudsGpu* c, float3 p_render, float3 dir, uint seed)
{
    AtmosphereGpu* a = c.atmosphere;
    uint64_t air = (uint64_t)a;
    uint lights = a.fold.folded_count;
    uint state = pcg(seed);
    float3 p = p_render;
    float3 d = dir;
    float3 throughput = float3(1.0);
    float3 radiance = float3(0.0);
    for (uint leg = 0; leg < REFERENCE_LEGS; ++leg)
    {
        float3 up = atmosphere_zenith(a, p);
        float h = max(atmosphere_altitude(a, p), 0.0);
        float mu = dot(d, up);
        bool ground = atmosphere_ray_hits_ground(a, h, mu);
        float2 span = atmosphere_span(a, h, mu);
        if (!(span.y > span.x))
        {
            radiance += throughput * atmosphere_night_background(a, h, mu);
            break;
        }
        float end = ground ? atmosphere_distance_to_ground(a, h, mu) : span.y;
        uint band = min(uint(3.0 * next_unit(state)), 2u);
        float in_air = AtmosphereMedium.distance(air, p, d, end, band, -log(1.0 - next_unit(state)));
        float in_cloud = cloud_flight(c, p, d, min(in_air, end), state);
        float s = min(min(in_air, in_cloud), end);
        float3 passed = AtmosphereMedium.transmittance(air, p, d, s);
        bool droplet = in_cloud <= s;
        bool molecule = !droplet && in_air <= s;
        p += d * s;
        MediumPoint m = AtmosphereMedium.sample(air, p);
        if (droplet)
            throughput *= c.broad_albedo;
        if (molecule)
            throughput *= m.sigma_s * passed * 3.0 / dot(m.sigma_t * passed, float3(1.0));
        else
            throughput *= passed * 3.0 / dot(passed, float3(1.0));
        if (!droplet && !molecule && !ground)
        {
            radiance += throughput * atmosphere_night_background(a, h, mu);
            break;
        }
        up = atmosphere_zenith(a, p);
        if (lights > 0)
        {
            uint l = min(uint(float(lights) * next_unit(state)), lights - 1);
            float3 to_light = a.fold.folded_direction[l].xyz;
            float sun = dot(to_light, up);
            float cosine = dot(to_light, d);
            float3 scattered = droplet ? float3(cloud_phase(c, cosine))
                : molecule ? AtmosphereMedium.phase(air, m, cosine) : c.ground_albedo.rgb * INV_PI * max(sun, 0.0);
            float3 clear = atmosphere_transmittance_to_space(a, max(atmosphere_altitude(a, p), 0.0), sun);
            if (any(scattered * clear > 0.0) && isinf(cloud_flight(c, p, to_light, positive_infinity(), state)))
                radiance += throughput * scattered * clear * atmosphere_folded_illuminance(a, l) * float(lights);
        }
        float3 u = float3(next_unit(state), next_unit(state), next_unit(state));
        if (droplet)
            d = sample_cloud_phase(c, d, u);
        else if (molecule)
        {
            float pdf;
            float3 before = d;
            d = AtmosphereMedium.sample_phase(air, m, before, u, pdf);
            throughput *= AtmosphereMedium.phase(air, m, dot(before, d)) / pdf;
        }
        else
        {
            d = direction_about(up, sqrt(1.0 - u.x), TWO_PI * u.y);
            throughput *= c.ground_albedo.rgb;
        }
        if (leg >= CERTAIN_LEGS)
        {
            float lives = min(max_component(throughput), 0.98);
            if (!(next_unit(state) < lives))
                break;
            throughput /= lives;
        }
    }
    return radiance;
}

// What orr links.

// Angle across a ray of lighting's bake, radians, and the steps it takes through the clouds.
static const float BAKED_SPREAD = 0.02;
static const uint BAKED_STEPS = 24;

/// The atmosphere's sky with clouds in it. The view's own rays meet the clouds as `CloudyAir`'s layer,
/// so `radiance` is the sky behind them, in their shadows. Link it with `Build::link(LinkPoint::Environment, ..)`.
public struct CloudySky : IEnvironment
{
    /// The clear sky past `near_range`, in the shadows of the clouds and the ground.
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        CloudsGpu* c = (CloudsGpu*)data;
        float3 clear = AtmosphereSky.radiance((uint64_t)c.atmosphere, dir, eye_render, jitter);
        if (!clouds_present(c))
            return clear;
        return clear * air_lit(c, eye_render + dir * atmosphere_scene(c.atmosphere).near_range, dir, jitter, AIR_STEPS);
    }

    /// The clouds lie inside the atmosphere.
    static float medium_end(uint64_t data, float3 origin, float3 dir, out float3 ground)
    {
        return AtmosphereSky.medium_end((uint64_t)((CloudsGpu*)data).atmosphere, origin, dir, ground);
    }

    /// The sky uses the atmosphere's folded lights.
    static float light_share(uint64_t data, uint light)
    {
        return AtmosphereSky.light_share((uint64_t)((CloudsGpu*)data).atmosphere, light);
    }

    /// The air's reference distance unless the cloud integrator continues the ray.
    override static float reference_distance(uint64_t data, float3 origin, float3 dir, float near_range)
    {
        CloudsGpu* c = (CloudsGpu*)data;
        if (clouds_present(c))
            return near_range;
        return AtmosphereSky.reference_distance((uint64_t)c.atmosphere, origin, dir, near_range);
    }

    /// `clouds_reference_sky` from `near_range` on.
    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        CloudsGpu* c = (CloudsGpu*)data;
        if (!clouds_present(c))
            return AtmosphereSky.reference_radiance((uint64_t)c.atmosphere, dir, eye_render, seed);
        return clouds_reference_sky(c, eye_render + dir * atmosphere_scene(c.atmosphere).near_range, dir, seed);
    }

    /// The sky and the clouds from the focus, or from the ground beneath it as far as the
    /// atmosphere's bake takes the sky from there. The air in front of a cloud has the share of the
    /// clear sky's light that it has of the light the air stops.
    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        CloudsGpu* c = (CloudsGpu*)data;
        AtmosphereGpu* a = c.atmosphere;
        float3 clear = AtmosphereSky.baked_radiance((uint64_t)a, dir, focus);
        if (!clouds_present(c))
            return clear;
        float3 up = atmosphere_zenith(a, focus);
        float3 eye = focus - up * (a.ground_weight * max(atmosphere_altitude(a, focus), 0.0));
        clear *= air_lit(c, eye, dir, 0.5, BAKED_STEPS);
        MediumLayer l = clouds_seen(c, eye, dir, positive_infinity(), BAKED_SPREAD, BAKED_STEPS, float4(0.5), 0.0);
        if (!any(l.transmittance < 1.0))
            return clear;
        float3 near = exp(-atmosphere_optical_depth(a, eye, dir, l.distance));
        float h = max(atmosphere_altitude(a, eye), 0.0);
        float mu = dot(dir, up);
        float end = atmosphere_ray_hits_ground(a, h, mu) ? atmosphere_distance_to_ground(a, h, mu) : atmosphere_span(a, h, mu).y;
        float3 whole = exp(-atmosphere_optical_depth(a, eye, dir, end));
        float3 front = clear * saturate((1.0 - near) / max(1.0 - whole, 1e-6));
        return front + near * l.radiance + l.transmittance * (clear - front);
    }
}

/// The atmosphere's medium with clouds in it. Its layer is the clouds; toward lights they shade the
/// air, the ground and everything on it. Link it with `Build::link(LinkPoint::Medium, ..)`.
public struct CloudyAir : IMedium
{
    /// The clouds at `data`.
    static CloudsGpu* clouds(uint64_t data)
    {
        return (CloudsGpu*)data;
    }

    /// The data of the clear air's own medium.
    static uint64_t air(uint64_t data)
    {
        return (uint64_t)((CloudsGpu*)data).atmosphere;
    }

    /// The air.
    static MediumPoint sample(uint64_t data, float3 p_render)
    {
        return AtmosphereMedium.sample(air(data), p_render);
    }

    /// Whether `m` is a `flight_point` in cloud.
    static bool cloudy(MediumPoint m)
    {
        return may(MAY_REFERENCE) && may3(MAY3_MEDIUM_LAYER) && m.phase_parameter > 0.0;
    }

    /// The droplets' share of `m`'s scattering, where it is `cloudy`.
    static float3 droplets(MediumPoint m)
    {
        return m.phase_parameter / m.sigma_s;
    }

    /// The air's and the droplets' phase functions by their shares.
    static float3 phase(uint64_t data, MediumPoint m, float cos_theta)
    {
        float3 p = AtmosphereMedium.phase(air(data), m, cos_theta);
        if (!cloudy(m))
            return p;
        return lerp(p, float3(cloud_phase(clouds(data), cos_theta)), droplets(m));
    }

    /// The clear air's, plus the light the clouds return to the air.
    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir)
    {
        float3 light = AtmosphereMedium.multiple_scattering(air(data), p_render, dir_to_light, dir);
        if (clouds_present(clouds(data)))
            light += cloud_bounce(clouds(data), p_render, dir_to_light);
        return light;
    }

    /// The air's.
    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t)
    {
        return AtmosphereMedium.transmittance(air(data), origin, dir, t);
    }

    /// The air's, by the light the clouds and of the sun's the ground let through.
    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        float3 l = AtmosphereMedium.light_scattering(air(data), m, p_render, to_light, dir, view_origin);
        if (clouds_present(clouds(data)) && any(l > 0.0))
            l *= air_light(clouds(data), p_render, to_light);
        return l;
    }

    /// The air's.
    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter)
    {
        return AtmosphereMedium.step(air(data), origin, dir, t, i, n, jitter);
    }

    /// The air's.
    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth)
    {
        return AtmosphereMedium.distance(air(data), origin, dir, t_max, channel, depth);
    }

    /// The droplets' by their mean share, else the air's.
    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf)
    {
        float share = cloudy(m) ? dot(droplets(m), float3(1.0 / 3.0)) : 0.0;
        float3 wi;
        float unused;
        if (cloudy(m) && u.z < share)
            wi = sample_cloud_phase(clouds(data), dir, float3(u.xy, u.z / share));
        else
            wi = AtmosphereMedium.sample_phase(air(data), m, dir, float3(u.xy, (u.z - share) / (1.0 - share)), unused);
        pdf = CloudyAir.phase_pdf(data, m, dot(wi, dir));
        return wi;
    }

    /// The density of `sample_phase`.
    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta)
    {
        float pdf = AtmosphereMedium.phase_pdf(air(data), m, cos_theta);
        if (!cloudy(m))
            return pdf;
        return lerp(pdf, cloud_phase(clouds(data), cos_theta), dot(droplets(m), float3(1.0 / 3.0)));
    }

    /// The nearer of the air's flight and one through the clouds by delta tracking. The clouds dim
    /// every channel alike, so `passed` is the air's.
    override static float flight(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float u, uint seed, out float3 passed)
    {
        float s = AtmosphereMedium.distance(air(data), origin, dir, t_max, channel, -log(1.0 - u));
        if (clouds_present(clouds(data)))
            s = min(s, cloud_flight(clouds(data), origin, dir, min(s, t_max), seed));
        passed = AtmosphereMedium.transmittance(air(data), origin, dir, min(s, t_max));
        return s;
    }

    /// The air and the droplets, whose scattering is in `phase_parameter`.
    override static MediumPoint flight_point(uint64_t data, float3 p_render)
    {
        MediumPoint m = CloudyAir.sample(data, p_render);
        CloudsGpu* c = clouds(data);
        if (clouds_present(c))
        {
            float extinction = c.broad_share * cloud_extinction(c, planet_point(c.atmosphere, p_render), 1.0);
            m.phase_parameter = c.broad_albedo * extinction;
            m.sigma_s += c.broad_albedo * extinction;
            m.sigma_t += extinction;
        }
        return m;
    }

    /// By the light that `flight_through` finds. The ground's shadow is for the reference's own shadow
    /// rays to find.
    override static float3 flight_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        if (!clouds_present(clouds(data)))
            return AtmosphereMedium.light_scattering(air(data), m, p_render, to_light, dir, view_origin);
        return CloudyAir.phase(data, m, dot(to_light, dir)) * clear_transmittance<CloudyAir>(data, p_render, to_light, positive_infinity(), true);
    }

    /// 1 where a flight through the clouds meets no droplet, else 0.
    override static float3 flight_through(uint64_t data, float3 origin, float3 dir, float t)
    {
        CloudsGpu* c = clouds(data);
        if (!clouds_present(c))
            return float3(1.0);
        uint seed = pcg3d(asuint(origin) + pcg3d(asuint(dir) + atmosphere_scene(c.atmosphere).frame_index)).x;
        return float3(isinf(cloud_flight(c, origin, dir, t, seed)) ? 1.0 : 0.0);
    }

    /// The clouds'.
    override static float3 light_through(uint64_t data, float3 origin, float3 to_light)
    {
        CloudsGpu* c = clouds(data);
        return float3(clouds_present(c) ? cloud_light(c, origin, to_light) : 1.0);
    }

    /// The clouds.
    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float4 jitter)
    {
        CloudsGpu* c = clouds(data);
        if (!clouds_present(c))
            return no_layer();
        return clouds_seen(c, origin, dir, t, spread, c.steps, jitter, LIT_SHARE);
    }
}
