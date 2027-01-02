/// Planetary sky and atmosphere: the data block every atmosphere pass reads, its geometry,
/// the LUT parameterizations and lookups.
///
/// Altitude is height above the sphere of `planet_radius` that touches the planet top point, and
/// the zenith at a point is the direction away from the sphere's center.
module atmosphere;

import orr_shaders.sampling;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_scene.tables;
import orr_lighting.media;
import orr_lighting.environment;

/// directional lights a sky can choose its folded lights from
public static const uint MAX_SKY_LIGHTS = 16;
/// lights folded into one sky-view LUT, fading lights included
public static const uint MAX_FOLDED_LIGHTS = 8;
// The focus view's sky-view LUT and the extra views'.
static const uint MAX_SKY_VIEWS = 5;
// The sky-view LUT of the ground under a high focus, after the views'.
static const uint GROUND_SKY_VIEW = MAX_SKY_VIEWS;
/// How many meters along the ground move an eye's sky as much as one meter of altitude does, for
/// choosing the sky-view LUT nearest an eye: 25 m of altitude at 100 m dips the horizon by as much
/// as 2.5 km along the ground tilts it.
[Host] static const uint SKY_VIEW_GROUND_SCALE = 100;

public static const uint2 TRANSMITTANCE_SIZE = uint2(256, 128);  ///< the transmittance LUT's texels
/// The multiple-scattering tables' texels per axis: altitude, the light's zenith cosine, the
/// view's zenith cosine (the radiance table's count is even, which puts the horizon between two
/// texels) and the azimuth between the view and the light.
[Host] public static const uint MS_ALTITUDES = 16;
[Host] public static const uint MS_LIGHT_ZENITHS = 32; ///< texels over the light's zenith cosine
[Host] public static const uint MS_VIEW_ZENITHS = 24;  ///< texels over the view's zenith cosine
/// the radiance table's texels over the ray's zenith cosine
[Host] public static const uint MS_RAY_ZENITHS = 32;
/// texels over the azimuth between the view and the light
[Host] public static const uint MS_AZIMUTHS = 16;
public static const uint2 SKY_VIEW_SIZE = uint2(400, 200);  ///< a sky-view LUT's texels
/// The sky-view LUTs' layers: the sky from the scene's `near_range` on; the same with the medium
/// from the LUT's eye to `near_range` in front of it, which the light a ray leaving the eye meets;
/// and what of the light from past `near_range` the fog's lobe within it keeps on its way to the
/// eye, over the transmittance to `near_range`. The camera's view sees the first and the last
/// past the froxels, which take the whole extinction and scatter the lobe's light as they do the
/// rest.
public static const uint SKY_VIEW_FAR = 0;
/// the layer with the medium from the eye to `near_range`
public static const uint SKY_VIEW_EYE = 1;
public static const uint SKY_VIEW_KEPT = 2;  ///< the layer of what the fog's lobe keeps
/// Entries of the ground irradiance table, over the light's zenith cosine.
public static const uint GROUND_SIZE = 64;

/// The LUT passes' coefficients for three adjacent wavelength groups. Each float4 holds the
/// three groups in xyz.
public struct AtmosphereGroups
{
    /// Rayleigh scattering at the ground, $\mathrm{1/m}$.
    float4 rayleigh;
    /// Aerosol per unit vertical column: times $\exp(-h / H) / H$ gives $\mathrm{1/m}$.
    float4 aerosol_extinction;
    float4 aerosol_scattering;  ///< as `aerosol_extinction`
    /// Ozone absorption at the ozone peak, $\mathrm{1/m}$.
    float4 ozone;
    float4 fog_albedo;    ///< the fog's single-scattering albedo
    float4 ground_albedo; ///< the virtual ground's albedo
    /// Row c: each group's share of Rec.2020 channel c, nits per unit of the group's value.
    float4 rec2020[3];
    /// Row j: group j's spectral irradiance from a light's Rec.2020 illuminance, as a dot
    /// product with it.
    float4 light_weight[3];
}

/// The lights the sky-view passes fold in, and how much of each candidate. The fold keeps it
/// across frames.
public struct FoldGpu
{
    /// Per candidate slot: the share of its in-scatter the sky-view LUTs hold, in [0, 1].
    float weight[MAX_SKY_LIGHTS];
    /// Per candidate slot: the light table index the weight belongs to.
    uint light[MAX_SKY_LIGHTS];
    /// Per folded light, members first, then the lights fading out: the unit direction toward it.
    float4 folded_direction[MAX_FOLDED_LIGHTS];
    /// Per folded light and group pass: its spectral irradiance above the atmosphere in the pass's
    /// three groups (a `Textured` disc with zero illuminance gets its disc integral) times its
    /// `weight`.
    float4 folded_groups[MAX_FOLDED_LIGHTS][GROUP_PASSES];
    uint folded_count; ///< lights folded in, each of a non-zero weight
    uint _pad0;        ///< zero
    uint _pad1;        ///< zero
    uint _pad2;        ///< zero
}

/// One atmosphere: what `AtmosphereState` writes and the linked types read.
public struct AtmosphereGpu
{
    /// The scene's `SceneRoot`; `atmosphere_scene` reads it.
    uint64_t scene;
    /// `GROUP_PASSES` entries.
    AtmosphereGroups* groups;
    FoldGpu* fold;  ///< the fold, which it keeps across frames
    /// Sky irradiance on the ground per unit spectral irradiance of a light, as natural logs no
    /// lower than MS_LOG_LOW: entry `i * GROUP_PASSES + pass` for the light's zenith cosine
    /// `atmosphere_ms_light(i / (GROUND_SIZE - 1))`, which crowds the entries about the horizon
    /// where the irradiance falls fastest.
    float4* ground_irradiance;
    /// The point of the planet's surface under the scene focus: whole meters and the rest.
    int4 top_meters;
    float4 top_offset; ///< see `top_meters`
    float4 up;         ///< the zenith there, unit
    /// Linear Rec.2020 of sunlight above the atmosphere, luminance 1.
    float4 solar_color;
    /// The medium's three solar-weighted Rec.2020 bands, in the units of `AtmosphereGroups`.
    float4 rayleigh;
    float4 aerosol_extinction; ///< as `rayleigh`
    float4 aerosol_scattering; ///< as `rayleigh`
    float4 ozone;              ///< as `rayleigh`
    float4 fog_albedo;         ///< the fog's single-scattering albedo, in the same bands
    float planet_radius;       ///< m
    float top_radius;          ///< m, the top of the atmosphere
    float rayleigh_scale;      ///< Rayleigh scale height, m
    float aerosol_scale;       ///< aerosol scale height, m
    float aerosol_asymmetry;   ///< Cornette-Shanks asymmetry g
    float ozone_peak;          ///< altitude of peak ozone density, m
    float ozone_half_width;    ///< m from the peak to where the ozone density reaches zero
    /// Zenith radiance of the night background before extinction, nits; 0 without it.
    float night_background;
    /// Fog extinction at `fog_base`, $\mathrm{1/m}$; 0 without fog.
    float fog_density;
    float fog_base;     ///< altitude where the fog's extinction is `fog_density`, m
    float fog_falloff;  ///< altitude over which the fog's density falls by e, m
    float fog_diameter; ///< mean fog droplet diameter, um
    /// $1 / \mathit{rayleigh\_scale}$, $1 / \mathit{aerosol\_scale}$ and
    /// $1 / \mathit{ozone\_half\_width}$, which every density lookup multiplies by.
    float inv_rayleigh_scale;
    float inv_aerosol_scale;    ///< see `inv_rayleigh_scale`
    float inv_ozone_half_width; ///< see `inv_rayleigh_scale`
    /// Distance to the top of the atmosphere from the ground at the horizon:
    /// $\sqrt{\mathit{top\_radius}^2 - \mathit{planet\_radius}^2}$.
    float horizon;
    uint sky_lights;      ///< lights folded into the sky-view LUTs
    uint candidate_count; ///< entries of `candidates`
    uint sky_view_count;  ///< sky-view LUTs, the focus view's first
    /// Light table indices.
    uint candidates[MAX_SKY_LIGHTS];
    /// Each sky-view LUT's eye: its unit zenith, and its altitude in m. The last is the ground
    /// under the focus.
    float4 sky_view_eye[MAX_SKY_VIEWS + 1];
    /// Groups in layers of three, then the Rec.2020 layer.
    TextureIndex transmittance;
    /// The multiple-scattering table (`atmosphere_lut_multiple_scattering`): a 3D texture with
    /// the same layers.
    TextureIndex multiple_scattering;
    /// Linear filtering, repeating.
    SamplerIndex sampler;
    /// Three layers each: SKY_VIEW_FAR, SKY_VIEW_EYE and SKY_VIEW_KEPT.
    TextureIndex sky_view[MAX_SKY_VIEWS + 1];
    /// How much of each sky-view LUT a view reads, the rest from the focus LUT (entry 0).
    float sky_view_weight[MAX_SKY_VIEWS];
    /// Scales the multiple scattering the sky-view LUTs and the medium add: 1, or 0 for single
    /// scattering.
    float multiple_scattering_scale;
    /// Non-zero: the fold sets every weight to its target instead of fading.
    uint fold_reset;
    /// How much of the light lighting's bake holds is the sky at the ground under the focus, the
    /// rest the sky at the focus.
    float ground_weight;
    /// The reference traces the scene's ground through the full atmosphere.
    uint trace_ground;
    uint _pad;
}

/// The scene `a` belongs to.
public SceneRoot* atmosphere_scene(AtmosphereGpu* a)
{
    return (SceneRoot*)a.scene;
}

// Geometry.

/// The point of the planet's surface under the scene focus, in render space.
public float3 atmosphere_top_render(AtmosphereGpu* a)
{
    int4 origin = atmosphere_scene(a).origin_cell;
    return float3(a.top_meters.xyz - (origin.xyz << origin.w)) + a.top_offset.xyz;
}

/// Height above the planet's sphere, in a form that keeps render-space precision far from the
/// center.
public float atmosphere_altitude(AtmosphereGpu* a, float3 p_render)
{
    float3 q = p_render - atmosphere_top_render(a);
    float r = a.planet_radius;
    float3 up = a.up.xyz;
    return (dot(q, q) + 2.0 * r * dot(q, up)) / (length(q + r * up) + r);
}

/// The unit zenith at `p_render`: away from the planet's center.
public float3 atmosphere_zenith(AtmosphereGpu* a, float3 p_render)
{
    return normalize(p_render - atmosphere_top_render(a) + a.planet_radius * a.up.xyz);
}

// rho^2 = r^2 - R^2 at altitude h.
float rho_squared(AtmosphereGpu* a, float h)
{
    return h * (2.0 * a.planet_radius + h);
}

// Distance to the horizon from altitude h; 0 under the ground, where rounding puts the last points
// of a ray that ends on it.
float horizon_distance(AtmosphereGpu* a, float h)
{
    return sqrt(max(rho_squared(a, h), 0.0));
}

/// Whether a ray from altitude `h` along zenith cosine `mu` meets the ground.
public bool atmosphere_ray_hits_ground(AtmosphereGpu* a, float h, float mu)
{
    float r = a.planet_radius + h;
    return mu < 0.0 && r * r * mu * mu >= rho_squared(a, h);
}

/// Distance from altitude $h$ along zenith cosine $\mu$ to the top of the atmosphere.
public float atmosphere_distance_to_top(AtmosphereGpu* a, float h, float mu)
{
    float r = a.planet_radius + h;
    float c = (a.top_radius - r) * (a.top_radius + r);
    float s = sqrt(max(r * r * mu * mu + c, 0.0));
    return max(mu > 0.0 ? c / (r * mu + s) : s - r * mu, 0.0);
}

/// The stretch, in m from altitude `h` along zenith cosine `mu`, that lies inside the top of the
/// atmosphere; the ground does not end it. It is empty, its end at its start, where the ray misses
/// the atmosphere.
public float2 atmosphere_span(AtmosphereGpu* a, float h, float mu)
{
    float r = a.planet_radius + h;
    if (r <= a.top_radius)
        return float2(0.0, atmosphere_distance_to_top(a, h, mu));
    float c = (r - a.top_radius) * (r + a.top_radius);
    float d = r * r * mu * mu - c;
    if (!(mu < 0.0 && d > 0.0))
        return float2(0.0);
    float far = sqrt(d) - r * mu;
    return float2(c / far, far);
}

/// Distance to the ground along a ray that hits it.
public float atmosphere_distance_to_ground(AtmosphereGpu* a, float h, float mu)
{
    float r = a.planet_radius + h;
    float rr = rho_squared(a, h);
    return rr / (-r * mu + sqrt(max(r * r * mu * mu - rr, 0.0)));
}

/// Altitude at distance $t$ from altitude $h$ along zenith cosine $\mu$.
public float atmosphere_altitude_along(AtmosphereGpu* a, float h, float mu, float t)
{
    float r = a.planet_radius + h;
    float x = t * t + 2.0 * r * mu * t + rho_squared(a, h);
    return x / (sqrt(x + a.planet_radius * a.planet_radius) + a.planet_radius);
}

// The medium.

/// Rayleigh, aerosol (per unit column) and ozone densities at altitude $h$.
public float3 atmosphere_densities(AtmosphereGpu* a, float h)
{
    return float3(exp(-h * a.inv_rayleigh_scale),
                  exp(-h * a.inv_aerosol_scale) * a.inv_aerosol_scale,
                  max(0.0, 1.0 - abs(h - a.ozone_peak) * a.inv_ozone_half_width));
}

/// The height fog's extinction at altitude `h`, $\mathrm{1/m}$; 0 without fog.
public float atmosphere_fog_extinction(AtmosphereGpu* a, float h)
{
    if (a.fog_density <= 0.0)
        return 0.0;
    return height_fog_extinction(a.fog_density, a.fog_base, a.fog_falloff, h);
}

/// Extinction at altitude `h`, 1/m, in the medium's Rec.2020 bands.
public float3 atmosphere_extinction(AtmosphereGpu* a, float h)
{
    float3 d = atmosphere_densities(a, h);
    return a.rayleigh.rgb * d.x + a.aerosol_extinction.rgb * d.y + a.ozone.rgb * d.z
        + atmosphere_fog_extinction(a, h);
}

// Larger columns than this stop all light at any wavelength; holding them finite keeps a zero
// coefficient's product with them zero.
static const float LARGEST_COLUMN = 1e30;

// Scale heights below a layer's base past which its density stops growing: e^64 times any layer's
// base already stops all light, and columns of it stay finite.
static const float DEEPEST_SCALES = 64.0;

// Scale heights of altitude a segment may span for the quadrature to take it.
static const float QUADRATURE_SCALES = 2.0;

// Gauss and Legendre's five nodes on [0, 1] and their weights.
static const float GAUSS_NODES[5] = { 0.046910077, 0.230765345, 0.5, 0.769234655, 0.953089923 };
static const float GAUSS_WEIGHTS[5] = { 0.118463443, 0.239314335, 0.284444444, 0.239314335, 0.118463443 };

// A finite segment on the sphere.
struct Arc
{
    float h0;    // altitude of its start
    float mu0;   // zenith cosine along it at its start
    float t;     // its length
    float h1;    // altitude of its end
    float mu1;   // zenith cosine along it at its end
    float low;   // its lowest altitude
    float high;  // its highest
    bool turns;  // whether its lowest point lies between its ends
}

// The segment of `t` finite meters from `p_render` along unit `dir`.
Arc arc_along(AtmosphereGpu* a, float3 p_render, float3 dir, float t)
{
    Arc s;
    s.h0 = atmosphere_altitude(a, p_render);
    s.mu0 = dot(dir, atmosphere_zenith(a, p_render));
    s.t = t;
    float r = a.planet_radius + s.h0;
    s.h1 = atmosphere_altitude_along(a, s.h0, s.mu0, t);
    s.mu1 = clamp((r * s.mu0 + t) / (a.planet_radius + s.h1), -1.0, 1.0);
    s.turns = s.mu0 < 0.0 && s.mu1 > 0.0;
    s.low = s.turns ? (rho_squared(a, s.h0) - r * r * s.mu0 * s.mu0) / (r * sqrt(max(1.0 - s.mu0 * s.mu0, 0.0)) + a.planet_radius)
                    : min(s.h0, s.h1);
    s.high = max(s.h0, s.h1);
    return s;
}

// Integral over `s` of exp(-(h - base) / scale) at altitude h, given `inv_scale` = 1 / scale:
// by quadrature where the layer changes little over it, else by the difference of the columns to
// space from its ends and its lowest point, whose rounding is small beside the column there.
float exponential_column(AtmosphereGpu* a, Arc s, float base, float inv_scale)
{
    if ((s.high - s.low) * inv_scale < QUADRATURE_SCALES)
    {
        float sum = 0.0;
        for (uint i = 0; i < 5; ++i)
            sum += GAUSS_WEIGHTS[i] * exp(-(atmosphere_altitude_along(a, s.h0, s.mu0, s.t * GAUSS_NODES[i]) - base) * inv_scale);
        return min(sum * s.t, LARGEST_COLUMN);
    }
    if ((base - s.high) * inv_scale > DEEPEST_SCALES)
        return LARGEST_COLUMN;
    float scale = 1.0 / inv_scale;
    float r = a.planet_radius;
    // Columns to space from each end along the segment's line, away from its lowest point.
    float c0 = exp(min((base - s.h0) * inv_scale, DEEPEST_SCALES)) * chapman_up(r + s.h0, abs(s.mu0), scale);
    float c1 = exp(min((base - s.h1) * inv_scale, DEEPEST_SCALES)) * chapman_up(r + s.h1, abs(s.mu1), scale);
    if (!s.turns)
        return scale * abs(c0 - c1);
    float lowest = exp(min((base - s.low) * inv_scale, DEEPEST_SCALES)) * chapman_up(r + s.low, 0.0, scale);
    return scale * max(2.0 * lowest - c0 - c1, 0.0);
}

// Integral of the ozone tent over `s`. Between its lowest point and an end the altitude rises
// steadily, and over each side of the tent there the tent is linear in it, so its mean is its value
// at the mean altitude, which two Gauss points give.
float ozone_column(AtmosphereGpu* a, Arc s)
{
    float peak = a.ozone_peak;
    float width = a.ozone_half_width;
    if (s.high <= peak - width || s.low >= peak + width)
        return 0.0;
    float r = a.planet_radius;
    // Along the line from its lowest point, x m from it, rho^2 = x^2 + c.
    float x0 = (r + s.h0) * s.mu0;
    float x1 = x0 + s.t;
    float c = rho_squared(a, s.h0) - x0 * x0;
    float sum = 0.0;
    for (uint k = 0; k < 4; ++k)
    {
        // The leg behind the lowest point, then the leg past it, each over both sides of the tent.
        float near = k < 2 ? max(-x1, 0.0) : max(x0, 0.0);
        float far = k < 2 ? -x0 : x1;
        float bottom = peak - width + float(k & 1) * width;
        float from = max(near, sqrt(max(rho_squared(a, bottom) - c, 0.0)));
        float to = min(far, sqrt(max(rho_squared(a, bottom + width) - c, 0.0)));
        if (!(to > from))
            continue;
        float mean = 0.0;
        for (uint g = 0; g < 2; ++g)
        {
            float x = lerp(from, to, g == 0 ? 0.211324865 : 0.788675135);
            float rr = x * x + c;
            mean += 0.5 * rr / (sqrt(rr + r * r) + r);
        }
        sum += (to - from) * max(0.0, 1.0 - abs(mean - peak) * a.inv_ozone_half_width);
    }
    return sum;
}

// The fog's optical depth over `s`; 0 without fog.
float fog_column(AtmosphereGpu* a, Arc s)
{
    return a.fog_density > 0.0 ? a.fog_density * exponential_column(a, s, a.fog_base, 1.0 / a.fog_falloff) : 0.0;
}

/// Optical depth over `t` finite meters from `p_render` along unit `dir`, in the medium's Rec.2020
/// bands.
public float3 atmosphere_optical_depth(AtmosphereGpu* a, float3 p_render, float3 dir, float t)
{
    Arc s = arc_along(a, p_render, dir, t);
    return a.rayleigh.rgb * exponential_column(a, s, 0.0, a.inv_rayleigh_scale)
        + a.aerosol_extinction.rgb * (exponential_column(a, s, 0.0, a.inv_aerosol_scale) * a.inv_aerosol_scale)
        + a.ozone.rgb * ozone_column(a, s)
        + fog_column(a, s);
}

// exp(z^2) erfc(z) for z >= 0, within 4e-4 relative.
float erfcx(float z)
{
    if (z < 2.5)
    {
        // Abramowitz and Stegun 7.1.26 without its exp(-z^2).
        float t = 1.0 / (1.0 + 0.3275911 * z);
        return t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
            + t * (-1.453152027 + t * 1.061405429))));
    }
    // Laplace's continued fraction.
    float f = z;
    for (int k = 6; k >= 1; --k)
        f = z + 0.5 * float(k) / f;
    return 1.0 / (sqrt(PI) * f);
}

// Optical depth of an exponential layer to space along a spherical ray, from radius r with
// zenith cosine mu, in units of the layer's density at r times its scale height `scale`,
// for r much larger than `scale`. The ray must not hit the ground.
float chapman_up(float r, float mu, float scale)
{
    float x = r / scale;
    float k = sqrt(0.5 * x / max(1.0 - mu * mu, 1e-12));
    return sqrt(PI) * k * erfcx(mu * k);
}

/// Altitude of the lowest point of the ray from altitude $h$ along zenith cosine $\mu < 0$, where
/// it is tangent to a sphere about the planet center.
public float atmosphere_tangent_altitude(AtmosphereGpu* a, float h, float mu)
{
    float r = a.planet_radius + h;
    float rt = r * sqrt(max(1.0 - mu * mu, 0.0));
    return max((rho_squared(a, h) - r * r * mu * mu) / (rt + a.planet_radius), 0.0);
}

/// Fog optical depth from altitude $h$ to space along zenith cosine $\mu$ on the sphere. The ray
/// must not hit the ground.
public float atmosphere_fog_optical_depth_to_space(AtmosphereGpu* a, float h, float mu)
{
    if (a.fog_density <= 0.0)
        return 0.0;
    float scale = a.fog_falloff;
    float r = a.planet_radius + h;
    float here = scale * atmosphere_fog_extinction(a, h);
    if (mu >= 0.0)
        return here * chapman_up(r, mu, scale);
    // Down to the tangent point and up again: twice the tangent point's half-path, less the
    // part behind the eye.
    float ht = atmosphere_tangent_altitude(a, h, mu);
    float tangent = scale * atmosphere_fog_extinction(a, ht);
    return 2.0 * tangent * chapman_up(a.planet_radius + ht, 0.0, scale)
        - here * chapman_up(r, -mu, scale);
}

// LUT parameterizations. Each maps a point to unit coordinates in [0, 1]^2 whose texel
// centers sit at 0 and 1; `lut_coord` turns them into texture coordinates.

float2 atmosphere_lut_coord(float2 unit, uint2 size)
{
    return (0.5 + unit * float2(size - 1)) / float2(size);
}

/// Bruneton's $(r, \mu)$ mapping with the $r$ axis as $\sqrt{\rho / H}$, which puts more rows near
/// the ground where the aerosol is.
public float2 atmosphere_transmittance_unit(AtmosphereGpu* a, float h, float mu)
{
    float big_r = a.planet_radius;
    float top = a.top_radius - big_r;
    float horizon = a.horizon;
    float rho = horizon_distance(a, h);
    float d = atmosphere_distance_to_top(a, h, mu);
    float d_min = top - h;
    float d_max = rho + horizon;
    return float2(saturate((d - d_min) / (d_max - d_min)), sqrt(rho / horizon));
}

/// The altitude `h` and zenith cosine `mu` of transmittance LUT coordinates `unit`, the inverse of
/// `atmosphere_transmittance_unit`.
public void atmosphere_transmittance_point(AtmosphereGpu* a, float2 unit, out float h,
                                           out float mu)
{
    float big_r = a.planet_radius;
    float top = a.top_radius - big_r;
    float horizon = a.horizon;
    float rho = horizon * unit.y * unit.y;
    h = rho * rho / (sqrt(rho * rho + big_r * big_r) + big_r);
    float r = big_r + h;
    float d_min = top - h;
    float d_max = rho + horizon;
    float d = d_min + unit.x * (d_max - d_min);
    mu = d <= 0.0 ? 1.0 : clamp((horizon * horizon - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
}

// The multiple-scattering tables' axes. Altitude is quadratic in its coordinate, so rows crowd
// near the ground where the aerosol is; with height fog it is geometric past a scale of the
// fog's own, so they crowd within the fog. The light's zenith cosine is quadratic above the
// horizon, where sunlight changes fastest; below it the light's elevation is linear, with most of
// the texels over twilight, where the light the sky still holds falls fast, and few through the
// night past it. The view's zenith angle is warped toward the horizon, where the in-scatter
// falls fast with the view's elevation above it; the radiance table's ray zenith angle as the
// sky-view LUT's latitude is. The azimuth between the view and the light is linear in angle.

// With height fog, the altitude over which the multiple-scattering table's rows grow from evenly
// spaced to geometric: half the fog's falloff height, at most the atmosphere's height, past which
// the fog is all but even over it. An infinite falloff, uniform fog, would leave the rows 0 / 0.
float ms_fog_scale(AtmosphereGpu* a)
{
    return min(0.5 * a.fog_falloff, a.top_radius - a.planet_radius);
}

float atmosphere_ms_altitude_unit(AtmosphereGpu* a, float h)
{
    float top = a.top_radius - a.planet_radius;
    if (!(a.fog_density > 0.0))
        return sqrt(saturate(h / top));
    float s = ms_fog_scale(a);
    return saturate(log(1.0 + max(h, 0.0) / s) / log(1.0 + top / s));
}

/// The altitude of multiple-scattering table altitude coordinate `unit`.
public float atmosphere_ms_altitude(AtmosphereGpu* a, float unit)
{
    float top = a.top_radius - a.planet_radius;
    if (!(a.fog_density > 0.0))
        return top * unit * unit;
    float s = ms_fog_scale(a);
    return s * (exp(unit * log(1.0 + top / s)) - 1.0);
}

// The light's elevation below the horizon down to which the light-zenith axis is twilight, and
// the coordinate there.
static const float MS_TWILIGHT = 0.34906585;
static const float MS_TWILIGHT_UNIT = 0.03;

/// The multiple-scattering table coordinate of a light at zenith cosine `mu_light`.
public float atmosphere_ms_light_unit(float mu_light)
{
    if (mu_light >= 0.0)
        return 0.5 + 0.5 * sqrt(min(mu_light, 1.0));
    float d = asin(min(-mu_light, 1.0));
    if (d <= MS_TWILIGHT)
        return 0.5 - (0.5 - MS_TWILIGHT_UNIT) * d / MS_TWILIGHT;
    return MS_TWILIGHT_UNIT * (0.5 * PI - d) / (0.5 * PI - MS_TWILIGHT);
}

/// The light zenith cosine of multiple-scattering table coordinate `unit`.
public float atmosphere_ms_light(float unit)
{
    if (unit >= 0.5)
    {
        float t = 2.0 * unit - 1.0;
        return t * t;
    }
    float d = unit >= MS_TWILIGHT_UNIT
        ? MS_TWILIGHT * (0.5 - unit) / (0.5 - MS_TWILIGHT_UNIT)
        : 0.5 * PI - unit / MS_TWILIGHT_UNIT * (0.5 * PI - MS_TWILIGHT);
    return -sin(d);
}

// The power of the warp that crowds the in-scatter table's view texels toward the horizon: below
// 2, so the texels within some ten degrees of it, where the in-scatter of a low view falls
// fastest, are not spent on the horizon itself.
static const float MS_VIEW_WARP = 1.6;

float atmosphere_ms_view_unit(AtmosphereGpu* a, float h, float mu_view)
{
    float horizon = horizon_zenith_angle(a, h);
    float theta = acos(clamp(mu_view, -1.0, 1.0));
    return theta < horizon ? 0.5 - 0.5 * pow(max(1.0 - theta / horizon, 0.0), 1.0 / MS_VIEW_WARP)
                           : 0.5 + 0.5 * pow(max((theta - horizon) / (PI - horizon), 0.0), 1.0 / MS_VIEW_WARP);
}

/// The view zenith cosine at altitude `h` of multiple-scattering table coordinate `unit`.
public float atmosphere_ms_view(AtmosphereGpu* a, float h, float unit)
{
    float horizon = horizon_zenith_angle(a, h);
    float w = pow(abs(2.0 * unit - 1.0), MS_VIEW_WARP);
    return cos(unit < 0.5 ? horizon * (1.0 - w) : horizon + (PI - horizon) * w);
}

// How a table's rows, as a coordinate v in [0, 1], cover the zenith angles from an eye. The horizon
// sits at 0.5, and rows crowd quadratically toward it from both sides. Above it, `share` of the rows
// reach up to zenith angle `middle` and the rest on to `top`.
struct SkyRows
{
    float horizon;
    float middle;
    float top;
    float share;

    float unit(float theta)
    {
        if (theta >= horizon)
            return 0.5 + 0.5 * sqrt((theta - horizon) / (PI - horizon));
        float c = theta > middle ? share * sqrt((horizon - theta) / (horizon - middle))
                                 : share + (1.0 - share) * sqrt((middle - max(theta, top)) / (middle - top));
        return 0.5 - 0.5 * c;
    }

    float angle(float v)
    {
        if (v >= 0.5)
        {
            float c = 2.0 * v - 1.0;
            return horizon + (PI - horizon) * c * c;
        }
        float c = 1.0 - 2.0 * v;
        if (c < share)
        {
            float x = c / share;
            return horizon - (horizon - middle) * x * x;
        }
        float x = (c - share) / (1.0 - share);
        return middle - (middle - top) * x * x;
    }
}

// Rows from the zenith to the nadir at altitude h, quadratic on both sides of the horizon.
SkyRows zenith_rows(AtmosphereGpu* a, float h)
{
    float horizon = horizon_zenith_angle(a, h);
    return { horizon, horizon, 0.0, 0.0 };
}

/// The radiance table's ray zenith axis, quadratic toward the horizon: coordinate of a ray at
/// zenith cosine $\mu$ from altitude $h$, the ray of a coordinate, and the zenith angle with its
/// derivative by the coordinate.
public float atmosphere_ms_ray_unit(AtmosphereGpu* a, float h, float mu)
{
    return zenith_rows(a, h).unit(acos(clamp(mu, -1.0, 1.0)));
}

/// The ray zenith cosine at altitude `h` of radiance table coordinate `unit`.
public float atmosphere_ms_ray(AtmosphereGpu* a, float h, float unit)
{
    return cos(zenith_rows(a, h).angle(unit));
}

/// The ray zenith angle at altitude `h` of radiance table coordinate `unit`, and its derivative by
/// `unit`.
public float2 atmosphere_ms_ray_angle(AtmosphereGpu* a, float h, float unit)
{
    SkyRows rows = zenith_rows(a, h);
    float c = abs(2.0 * unit - 1.0);
    float side = unit < 0.5 ? rows.horizon : PI - rows.horizon;
    return float2(rows.angle(unit), 4.0 * side * c);
}

// The azimuth coordinate of a view at zenith cosine mu_view and a light at mu_light whose
// directions are at cosine nu: 0 toward the light's azimuth, 1 away from it. Straight up or
// down every azimuth is the same direction.
float atmosphere_ms_azimuth_unit(float mu_view, float mu_light, float nu)
{
    float s = sqrt(max((1.0 - mu_view * mu_view) * (1.0 - mu_light * mu_light), 0.0));
    float c = s > 0.0 ? clamp((nu - mu_view * mu_light) / s, -1.0, 1.0) : 1.0;
    return acos(c) * INV_PI;
}

/// Coordinates (altitude, light, view, azimuth) of a point at altitude $h$ lit from zenith cosine
/// $\mu_\mathrm{light}$ and seen along zenith cosine $\mu_\mathrm{view}$, at cosine $\nu$ to the
/// light.
public float4 atmosphere_ms_unit(AtmosphereGpu* a, float h, float mu_light, float mu_view, float nu)
{
    return float4(atmosphere_ms_altitude_unit(a, h), atmosphere_ms_light_unit(mu_light),
                  atmosphere_ms_view_unit(a, h, mu_view),
                  atmosphere_ms_azimuth_unit(mu_view, mu_light, nu));
}

/// The natural logs a table's 16-bit texels span (`atmosphere_ms_encode`). The planet's shadow
/// holds zeros, which store as the lowest; the largest in-scatter per unit scattering is a phase
/// function's peak, a few per steradian.
public static const float MS_LOG_LOW = -44.0;
static const float MS_LOG_HIGH = 4.0;

/// A value as a table's texel stores it: its natural log, which interpolates the exponential change
/// toward the horizon and the light, over [MS_LOG_LOW, MS_LOG_HIGH] in [0, 1].
public float3 atmosphere_ms_encode(float3 v)
{
    return saturate((log(v) - MS_LOG_LOW) / (MS_LOG_HIGH - MS_LOG_LOW));
}

/// A value from a table's texel, the inverse of `atmosphere_ms_encode`.
public float3 atmosphere_ms_decode(float3 texel)
{
    return exp(MS_LOG_LOW + texel * (MS_LOG_HIGH - MS_LOG_LOW));
}

/// A 4D table in a 3D texture of `layers` layers: along x a block of `views` view texels for each
/// azimuth, along y the light, along z `MS_ALTITUDES` altitude texels per layer. Filtering stays
/// inside a block and a layer, and the azimuth is interpolated here. Texels are encoded logs
/// (`atmosphere_ms_encode`).
public float3 atmosphere_ms_table(Texture3D<float4> t, SamplerState s, float4 unit, uint views, uint layer, uint layers)
{
    float x = unit.z * float(views - 1) + 0.5;
    float p = unit.w * float(MS_AZIMUTHS - 1);
    float p0 = min(floor(p), float(MS_AZIMUTHS - 2));
    float width = float(views * MS_AZIMUTHS);
    float y = (unit.y * float(MS_LIGHT_ZENITHS - 1) + 0.5) / float(MS_LIGHT_ZENITHS);
    float z = (float(layer * MS_ALTITUDES) + unit.x * float(MS_ALTITUDES - 1) + 0.5) / float(MS_ALTITUDES * layers);
    float3 l0 = t.SampleLevel(s, float3((p0 * float(views) + x) / width, y, z), 0.0).rgb;
    float3 l1 = t.SampleLevel(s, float3(((p0 + 1.0) * float(views) + x) / width, y, z), 0.0).rgb;
    return atmosphere_ms_decode(lerp(l0, l1, p - p0));
}

/// The texel of a 4D table that holds the value at coordinates
/// $\mathit{index} / (\mathit{count} - 1)$ on each axis (altitude, light, view, azimuth).
public uint3 atmosphere_ms_texel(uint4 index, uint views, uint layer)
{
    return uint3(index.w * views + index.z, index.y, layer * MS_ALTITUDES + index.x);
}

/// Zenith angle of the horizon seen from altitude $h$.
public float horizon_zenith_angle(AtmosphereGpu* a, float h)
{
    return PI - atan2(a.planet_radius, horizon_distance(a, h));
}

// The rows an eye at the top of the atmosphere spends between the horizon and the horizontal, below
// which lies nearly all the air it sees above the horizon.
static const float LIMB_SHARE = 0.85;

// The rows of the LUT of an eye at altitude h. From inside the atmosphere they reach the zenith, and
// more of them lie under the horizontal the farther the horizon dips below it. From outside they end
// at the top of the atmosphere, all of them on the limb.
SkyRows sky_rows(AtmosphereGpu* a, float h)
{
    SkyRows s;
    s.horizon = horizon_zenith_angle(a, h);
    float r = a.planet_radius + h;
    if (r > a.top_radius)
    {
        s.top = PI - atan2(a.top_radius, sqrt((r - a.top_radius) * (r + a.top_radius)));
        s.middle = lerp(s.horizon, s.top, LIMB_SHARE * LIMB_SHARE);
        s.share = LIMB_SHARE;
        return s;
    }
    s.top = 0.0;
    s.middle = min(0.5 * PI, s.horizon);
    float most = horizon_zenith_angle(a, a.top_radius - a.planet_radius) - 0.5 * PI;
    s.share = LIMB_SHARE * pow((s.horizon - s.middle) / most, 0.7);
    return s;
}

/// Sky-view texture coordinates of `dir` from a LUT eye of zenith and altitude `eye`. Latitude is
/// warped quadratically toward the horizon, which sits at $v = 0.5$ between two rows, as in
/// Hillaire's sky-view LUT (EGSR 2020), with more rows on the limb the higher the eye, and from
/// outside the atmosphere the rows above the horizon end at its top; longitude is absolute and wraps.
public float2 atmosphere_sky_view_uv(AtmosphereGpu* a, float4 eye, float3 dir)
{
    // Longitude is measured from `t` toward `b`.
    float3 t, b;
    orthonormal_basis(eye.xyz, t, b);
    // From the sine and the cosine: from far away the limb spans less than acos rounds off.
    float theta = atan2(length(cross(eye.xyz, dir)), dot(eye.xyz, dir));
    float v = sky_rows(a, eye.w).unit(theta);
    float u = atan2(dot(dir, b), dot(dir, t)) * INV_TWO_PI;
    u = u - floor(u);
    return float2(u, (0.5 + v * float(SKY_VIEW_SIZE.y - 1)) / float(SKY_VIEW_SIZE.y));
}

/// The direction of sky-view texture coordinates `uv` from a LUT eye of zenith and altitude `eye`.
public float3 atmosphere_sky_view_direction(AtmosphereGpu* a, float4 eye, float2 uv)
{
    float3 t, b;
    orthonormal_basis(eye.xyz, t, b);
    float v = saturate((uv.y * float(SKY_VIEW_SIZE.y) - 0.5) / float(SKY_VIEW_SIZE.y - 1));
    float theta = sky_rows(a, eye.w).angle(v);
    float phi = uv.x * TWO_PI;
    float s = sin(theta);
    return s * cos(phi) * t + s * sin(phi) * b + cos(theta) * eye.xyz;
}

// Quadrature.

/// The sample point and length of step $i$ of $n$ over $[t_0, t_1]$, denser toward $t_0$.
public float2 step_at(float t0, float t1, uint i, uint n)
{
    float u0 = float(i) / float(n);
    float u1 = float(i + 1) / float(n);
    float um = (float(i) + 0.5) / float(n);
    return float2(t0 + (t1 - t0) * um * um, (t1 - t0) * (u1 * u1 - u0 * u0));
}

/// Where the point of step `i` of `n` over $[t_0, t_1]$ m from altitude $h$ along zenith cosine
/// $\mu$ lies, `jitter` of the way through the step, and the step's length. The steps cover the
/// part of the range inside the atmosphere and are shorter toward its lowest point, where the
/// medium is densest, and toward its start; a range that meets no air has steps of length 0.
public float2 atmosphere_step(AtmosphereGpu* a, float h, float mu, float t0, float t1, uint i, uint n, float jitter)
{
    float2 span = atmosphere_span(a, h, mu);
    float from = max(t0, span.x);
    float to = min(t1, span.y);
    if (!(to > from))
        return float2(t0, 0.0);
    float lowest = clamp(-(a.planet_radius + h) * mu, from, to);
    float down = sqrt(lowest - from);
    float up = sqrt(to - lowest);
    uint falls = uint(round(float(n) * down / (down + up)));
    if (n > 1)
        falls = clamp(falls, down > 0.0 ? 1 : 0, up > 0.0 ? n - 1 : n);
    bool falling = i < falls;
    float count = float(falling ? falls : n - falls);
    float2 u = float2(float(falling ? i : i - falls)) + float2(0.0, 1.0);
    u /= count;
    float2 w = falling ? u * u * (3.0 - 2.0 * u) : u * u;
    float start = falling ? from : (falls > 0 ? lowest : from);
    float length = falling ? (falls < n ? lowest : to) - from : to - start;
    return float2(start + length * lerp(w.x, w.y, jitter), length * (w.y - w.x));
}

/// Integral of $\exp(-\sigma s)$ over a step of length $\mathit{dt}$.
public float3 step_integral(float3 sigma, float dt)
{
    float3 x = sigma * dt;
    float3 series = dt * (1.0 - x * (0.5 - x / 6.0));
    float3 exact = (1.0 - exp(-x)) / max(sigma, 1e-30);
    return float3(x.x < 1e-3 ? series.x : exact.x, x.y < 1e-3 ? series.y : exact.y,
                  x.z < 1e-3 ? series.z : exact.z);
}

// Lookups.

/// The transmittance LUT's texture coordinates of altitude $h$ and zenith cosine $\mu$, which every
/// layer shares (`atmosphere_lut_transmittance_at`).
public float2 atmosphere_transmittance_uv(AtmosphereGpu* a, float h, float mu)
{
    return atmosphere_lut_coord(atmosphere_transmittance_unit(a, h, mu), TRANSMITTANCE_SIZE);
}

/// The transmittance LUT's `layer` at texture coordinates `uv` (`atmosphere_transmittance_uv`).
public float3 atmosphere_lut_transmittance_at(AtmosphereGpu* a, float2 uv, uint layer)
{
    return a.transmittance.get<Texture2DArray<float4>>()
        .SampleLevel(a.sampler.get(), float3(uv, float(layer)), 0.0).rgb;
}

float3 transmittance_texel(AtmosphereGpu* a, float h, float mu, uint layer)
{
    return atmosphere_lut_transmittance_at(a, atmosphere_transmittance_uv(a, h, mu), layer);
}

/// Transmittance to space of the clear air (no fog) from altitude $h$ along zenith cosine $\mu$:
/// three groups from `layer`, or the Rec.2020 layer at `GROUP_PASSES`. 0 when the ray hits
/// the ground.
public float3 atmosphere_lut_transmittance(AtmosphereGpu* a, float h, float mu, uint layer)
{
    if (atmosphere_ray_hits_ground(a, h, mu))
        return float3(0.0);
    return transmittance_texel(a, h, mu, layer);
}

/// As `atmosphere_lut_transmittance`, fog included.
public float3 atmosphere_light_transmittance(AtmosphereGpu* a, float h, float mu, uint layer)
{
    if (atmosphere_ray_hits_ground(a, h, mu))
        return float3(0.0);
    return transmittance_texel(a, h, mu, layer)
        * exp(-atmosphere_fog_optical_depth_to_space(a, h, mu));
}

/// The lobe scattering depth along a view past which the light the fog's lobe keeps on its way
/// stops growing: past it the view's transmittance leaves under $e^{-64}$ of that light.
public static const float LOBE_VIEW_DEPTH = 64.0;

// Scattering counts the fog lobe's sum (`atmosphere_fog_lobe`) takes one by one; one term stands
// for the counts past them.
static const uint FOG_LOBE_TERMS = 4;
// Terms past FOG_LOBE_TERMS that sum the tail's mass and mean of g^n where the depth is below 1,
// where the first it leaves out is at most 5!/11!, about 3e-6, of the first it takes.
static const uint FOG_LOBE_TAIL_TERMS = 6;

// The fog droplets' forward Henyey-Greenstein lobe of anisotropy `g` (`fog_phase_parameters`)
// on the light of a directional light that reaches a point and leaves it toward a view: what the
// point's lobe scatters toward the view at cosine c to the light, per unit of the lobe's
// scattering coefficient and of the light the rest of the medium's extinction leaves on the way
// in and out, where `depth` is the lobe's scattering depth along both ways (to the light, and
// back to where the view starts). The lobe all but keeps light on its way, so a path that the
// lobe scatters n times between the light and the view spreads as the lobes composed,
// HG(g^n), and is met once at each of its n scatterings: sum over n >= 1 of
// e^-depth depth^(n - 1) / n! HG(g^n, c). It is exact for a view toward the light, where both
// ways are one line, and for a view far outside the lobe, where one scattering turns the light
// and the rest keep it on its way. The counts past FOG_LOBE_TERMS go as one lobe whose
// anisotropy is their mean of g^n.
float3 atmosphere_fog_lobe(float g, float c, float3 depth)
{
    return atmosphere_fog_lobe_sum(atmosphere_fog_lobe_terms(g, c), depth);
}

/// The terms of `atmosphere_fog_lobe` that do not depend on the depth, for sums over several
/// depths at one cosine.
public struct FogLobe
{
    float g; ///< the lobe's anisotropy
    float c; ///< the cosine to the light
    /// $\mathrm{HG}(g^n, c)$ for $n$ from 1.
    float phase[FOG_LOBE_TERMS];
}

/// The terms of `atmosphere_fog_lobe` for anisotropy `g` at cosine `c`.
public FogLobe atmosphere_fog_lobe_terms(float g, float c)
{
    FogLobe t;
    t.g = g;
    t.c = c;
    float lobe = g;
    [ForceUnroll]
    for (uint n = 0; n < FOG_LOBE_TERMS; ++n)
    {
        t.phase[n] = hg_phase(lobe, c);
        lobe *= g;
    }
    return t;
}

// `atmosphere_fog_lobe` of terms `t` at the scattering depth `depth` of one wavelength group.
float fog_lobe_sum(FogLobe t, float depth)
{
    float g = t.g;
    float a = exp(-depth);
    float sum = 0.0;
    float mass = 0.0;
    float moment = 0.0;
    float lobe = g;
    [ForceUnroll]
    for (uint n = 1; n <= FOG_LOBE_TERMS; ++n)
    {
        sum += a * t.phase[n - 1];
        mass += a;
        moment += a * lobe;
        a *= depth / float(n + 1);
        lobe *= g;
    }
    // The tail's mass and its sum of g^n: below a depth of 1 by its next terms, where the
    // difference of the totals below would lose it to rounding; from 1 by that difference, the
    // sums over every n of e^-depth depth^(n - 1) / n! and of the same times g^n less the terms
    // taken one by one.
    float rest;
    float rest_moment;
    if (depth < 1.0)
    {
        rest = 0.0;
        rest_moment = 0.0;
        float tail_lobe = lobe;
        [ForceUnroll]
        for (uint n = FOG_LOBE_TERMS + 1; n <= FOG_LOBE_TERMS + FOG_LOBE_TAIL_TERMS; ++n)
        {
            rest += a;
            rest_moment += a * tail_lobe;
            a *= depth / float(n + 1);
            tail_lobe *= g;
        }
    }
    else
    {
        rest = (1.0 - exp(-depth)) / depth - mass;
        rest_moment = (exp(-depth * (1.0 - g)) - exp(-depth)) / depth - moment;
    }
    // The tail's mean of g^n is below g^(FOG_LOBE_TERMS + 1), which rounding in the differences
    // can break where the tail is all but empty.
    return rest > 0.0 ? sum + rest * hg_phase(clamp(rest_moment / rest, 0.0, lobe), t.c) : sum;
}

/// `atmosphere_fog_lobe` of terms `t` at scattering depth `depth`.
public float3 atmosphere_fog_lobe_sum(FogLobe t, float3 depth)
{
    return float3(fog_lobe_sum(t, depth.x), fog_lobe_sum(t, depth.y), fog_lobe_sum(t, depth.z));
}

// What a point at altitude h scatters toward a view along zenith cosine mu_view by every order
// from the second, per unit scattering coefficient, of a light at zenith cosine mu_light at
// cosine nu to the view: three groups from `layer`, per unit spectral irradiance, or the
// Rec.2020 layer at `GROUP_PASSES`, per unit of the light's Rec.2020 illuminance. Every order
// scatters the one before with the medium's phase functions, so the aerosol and the fog send
// more of it on toward the light's side.
float3 atmosphere_lut_multiple_scattering(AtmosphereGpu* a, float h, float mu_light,
                                                 float mu_view, float nu, uint layer)
{
    return atmosphere_lut_multiple_scattering_at(a, atmosphere_ms_unit(a, h, mu_light, mu_view, nu), layer);
}

/// `atmosphere_lut_multiple_scattering` at the table's coordinates `unit` (`atmosphere_ms_unit`),
/// which every layer shares.
public float3 atmosphere_lut_multiple_scattering_at(AtmosphereGpu* a, float4 unit, uint layer)
{
    return atmosphere_ms_table(a.multiple_scattering.get<Texture3D<float4>>(), a.sampler.get(), unit,
                               MS_VIEW_ZENITHS, layer, GROUP_PASSES + 1);
}

/// Rec.2020 transmittance to space of sunlight, fog included, from altitude $h$ above the
/// sphere along zenith cosine $\mu$: 0 when the ray hits the ground. A point below the ground
/// reads as on it. Light reddened past Rec.2020 clamps to it.
public float3 atmosphere_transmittance_to_space(AtmosphereGpu* a, float h, float mu)
{
    float inside = max(h, 0.0);
    float r = a.planet_radius + inside;
    if (r > a.top_radius)
    {
        float2 span = atmosphere_span(a, inside, mu);
        if (!(span.y > span.x))
            return float3(1.0);
        inside = a.top_radius - a.planet_radius;
        mu = (r * mu + span.x) / a.top_radius;
    }
    return max(atmosphere_light_transmittance(a, inside, mu, GROUP_PASSES), 0.0);
}

// The sky-view LUT whose eye is nearest `eye_render`, by altitude and by distance along the ground
// over SKY_VIEW_GROUND_SCALE.
uint atmosphere_sky_view_index(AtmosphereGpu* a, float3 eye_render)
{
    float h = atmosphere_altitude(a, eye_render);
    float3 up = atmosphere_zenith(a, eye_render);
    uint best = 0;
    float least = positive_infinity();
    for (uint i = 0; i < a.sky_view_count; ++i)
    {
        float4 eye = a.sky_view_eye[i];
        float d = length(float2(eye.w - h, a.planet_radius / float(SKY_VIEW_GROUND_SCALE) * length(eye.xyz - up)));
        if (d < least)
        {
            least = d;
            best = i;
        }
    }
    return best;
}

/// Sky radiance along `dir` from the nearest sky-view LUT, blended with the focus LUT by its
/// weight: nits, linear Rec.2020, the medium beyond `near_range` and the virtual ground below
/// the horizon, no light discs. `eye_render` is the same for every invocation that calls it,
/// since it chooses the LUT the heap read takes as uniform.
public float3 atmosphere_sky_view(AtmosphereGpu* a, float3 dir, float3 eye_render)
{
    uint i = atmosphere_sky_view_index(a, eye_render);
    float3 l = sky_view_lookup(a, i, dir, SKY_VIEW_FAR);
    float w = a.sky_view_weight[i];
    return w < 1.0 ? lerp(sky_view_lookup(a, 0, dir, SKY_VIEW_FAR), l, w) : l;
}

float3 sky_view_lookup(AtmosphereGpu* a, uint i, float3 dir, uint layer)
{
    // Past the limb there is no air, and the last row holds the first of it.
    float2 span = atmosphere_span(a, a.sky_view_eye[i].w, dot(dir, a.sky_view_eye[i].xyz));
    if (!(span.y > 0.0))
        return float3(0.0);
    return a.sky_view[i].get<Texture2DArray<float4>>()
        .SampleLevel(a.sampler.get(), float3(atmosphere_sky_view_uv(a, a.sky_view_eye[i], dir), float(layer)), 0.0).rgb;
}

// Altitude and depth of the airglow layer, m.
static const float AIRGLOW_ALTITUDE = 90000.0;
static const float AIRGLOW_DEPTH = 10000.0;

/// Night background radiance before extinction seen from altitude $h$ above the sphere along
/// zenith cosine $\mu$, nits of a neutral color: two thirds airglow from a thin layer with van
/// Rhijn brightening toward the horizon, one third zodiacal light and starlight, uniform. From
/// above the layer a ray past the limb crosses it twice, at most as brightly as its depth allows.
public float atmosphere_night_background(AtmosphereGpu* a, float h, float mu)
{
    float s = (a.planet_radius + h) / (a.planet_radius + AIRGLOW_ALTITUDE);
    float cosine = 1.0 - s * s * (1.0 - mu * mu);
    float airglow = 0.0;
    if (s < 1.0)
        airglow = rsqrt(cosine);
    else if (mu < 0.0 && cosine > 0.0)
        airglow = 2.0 * rsqrt(max(cosine, 2.0 * AIRGLOW_DEPTH / (a.planet_radius + AIRGLOW_ALTITUDE)));
    return a.night_background * (2.0 / 3.0 * airglow + 1.0 / 3.0);
}

// Layer `layer` of sky-view LUT i along `dir` plus the night background, extinguished to space
// from where the layer starts. SKY_VIEW_FAR takes SKY_VIEW_KEPT with it.
float3 sky_view_radiance(AtmosphereGpu* a, uint i, float3 dir, uint layer)
{
    float3 l = sky_view_lookup(a, i, dir, layer);
    if (layer == SKY_VIEW_FAR)
        l += sky_view_lookup(a, i, dir, SKY_VIEW_KEPT);
    float h = a.sky_view_eye[i].w;
    float mu = dot(dir, a.sky_view_eye[i].xyz);
    if (a.night_background <= 0.0 || atmosphere_ray_hits_ground(a, h, mu))
        return l;
    float t = layer == SKY_VIEW_FAR ? atmosphere_scene(a).near_range : 0.0;
    float hs = atmosphere_altitude_along(a, h, mu, t);
    float mu_s = ((a.planet_radius + h) * mu + t) / (a.planet_radius + hs);
    return l + atmosphere_night_background(a, h, mu)
        * atmosphere_transmittance_to_space(a, hs, mu_s);
}

/// The wavelength group passes an atmosphere has (`PASSES` in `block.rs`).
[Host] public static const uint GROUP_PASSES = 4;

float sum3(float3 v)
{
    return v.x + v.y + v.z;
}

/// One wavelength group pass's three groups, `v`, in Rec.2020.
public float3 atmosphere_rec2020(AtmosphereGroups g, float3 v)
{
    return float3(dot(g.rec2020[0].xyz, v), dot(g.rec2020[1].xyz, v), dot(g.rec2020[2].xyz, v));
}

/// Sky irradiance on the ground per unit spectral irradiance of a light at zenith cosine $\mu$, in
/// one wavelength group pass's three groups.
public float3 atmosphere_ground_sky_irradiance(AtmosphereGpu* a, uint pass, float mu)
{
    float x = atmosphere_ms_light_unit(mu) * float(GROUND_SIZE - 1);
    uint i = min(uint(x), GROUND_SIZE - 2);
    float f = x - float(i);
    float3 e0 = a.ground_irradiance[i * GROUP_PASSES + pass].xyz;
    float3 e1 = a.ground_irradiance[(i + 1) * GROUP_PASSES + pass].xyz;
    return exp(lerp(e0, e1, f));
}

/// The sky's irradiance on level ground per unit illuminance of a light at zenith cosine $\mu$ before
/// the atmosphere, Rec.2020: `atmosphere_ground_sky_irradiance` of every group.
public float3 atmosphere_sky_irradiance(AtmosphereGpu* a, float mu)
{
    float3 rgb = float3(0.0);
    [ForceUnroll]
    for (uint p = 0; p < GROUP_PASSES; ++p)
        rgb += atmosphere_rec2020(a.groups[p], atmosphere_ground_sky_irradiance(a, p, mu));
    return rgb / a.solar_color.xyz;
}

/// The illuminance of folded light `l` before the atmosphere, lux in linear Rec.2020.
public float3 atmosphere_folded_illuminance(AtmosphereGpu* a, uint l)
{
    float3 rgb = float3(0.0);
    [ForceUnroll]
    for (uint p = 0; p < GROUP_PASSES; ++p)
        rgb += atmosphere_rec2020(a.groups[p], a.fold.folded_groups[l][p].xyz);
    return rgb;
}

/// A light of Rec.2020 color `color` in one wavelength group pass's three groups.
public float3 atmosphere_light_groups(AtmosphereGroups g, float3 color)
{
    return float3(dot(g.light_weight[0].xyz, color), dot(g.light_weight[1].xyz, color),
                  dot(g.light_weight[2].xyz, color));
}

// Legs a reference sky path takes at most, the leg from which Russian roulette may end it, and
// the steps of each leg's quadrature: at least REFERENCE_SKY_STEPS, and more where the leg rises
// through thin layers or starts.
static const uint REFERENCE_SKY_LEGS = 256;
static const uint REFERENCE_SKY_ROULETTE = 1;
static const uint REFERENCE_SKY_STEPS = 24;
static const float REFERENCE_SKY_RISE = 0.25;
static const float REFERENCE_SKY_GROWTH = 0.25;
static const float REFERENCE_SKY_FIRST = 10.0;

// One wavelength group pass's three groups at altitude h: Rayleigh, aerosol and fog scattering,
// and the extinction.
struct ReferenceMedium
{
    float3 rayleigh;
    float3 aerosol;
    float3 fog;
    float3 extinction;
}

ReferenceMedium reference_medium(AtmosphereGpu* a, AtmosphereGroups g, float3 d, float fog)
{
    ReferenceMedium m;
    m.rayleigh = g.rayleigh.xyz * d.x;
    m.aerosol = g.aerosol_scattering.xyz * d.y;
    m.fog = g.fog_albedo.xyz * fog;
    m.extinction = m.rayleigh + g.aerosol_extinction.xyz * d.y + g.ozone.xyz * d.z + fog;
    return m;
}

// Where a reference sky path's leg met the medium: the point, and per group its scattering
// components and its throughput there over the leg's density of the point.
struct ReferenceEvent
{
    bool met;
    float3 point;
    float3 rayleigh[GROUP_PASSES];
    float3 aerosol[GROUP_PASSES];
    float3 fog[GROUP_PASSES];
    float3 weight[GROUP_PASSES];
}

// One leg of a reference sky path, from `q` (relative to the planet's center) along unit `d`, over
// steps of constant medium. With `quadrature` it adds to `radiance` the light of every group that
// reaches `q` along the leg scattered once from every folded light, and the ground's reflection of
// their direct light where the leg ends on the ground, and to `background` the night background
// where it leaves to space, each times `throughput`. Its next event lies where the groups' mean
// transmittance falls to `target`: in the medium there, or past the leg, where `ground` says
// whether it reaches the ground, at `end` with each group's transmittance over the mean in
// `passed`. With `quadrature`, `through` is the mean transmittance over the whole leg.
ReferenceEvent reference_leg(AtmosphereGpu* a, float3 q, float3 d, float target, bool quadrature, float3 throughput[GROUP_PASSES],
                             inout float3 radiance[GROUP_PASSES], inout float3 background[GROUP_PASSES],
                             out bool ground, out float end, out float3 passed[GROUP_PASSES], out float through)
{
    FoldGpu* fold = a.fold;
    float big_r = a.planet_radius;
    float r0 = length(q);
    float h0 = r0 - big_r;
    float mu = dot(q, d) / r0;
    ground = atmosphere_ray_hits_ground(a, h0, mu);
    end = ground ? atmosphere_distance_to_ground(a, h0, mu) : atmosphere_distance_to_top(a, h0, mu);
    float3 transmittance[GROUP_PASSES];
    [ForceUnroll]
    for (uint p = 0; p < GROUP_PASSES; ++p)
        transmittance[p] = float3(1.0);
    float mean = 1.0;
    float channels = float(3 * GROUP_PASSES);
    ReferenceEvent e;
    e.met = false;
    e.point = q;
    bool foggy = a.fog_density > 0.0;
    float4 droplets = fog_phase_parameters(a.fog_diameter);
    float start = 0.0;
    while (start < end)
    {
        // A step rises at most REFERENCE_SKY_RISE of the thinnest layer's scale height there,
        // spans at most 1 / REFERENCE_SKY_STEPS of the leg, and near the leg's start grows from
        // REFERENCE_SKY_FIRST m by REFERENCE_SKY_GROWTH of the distance covered.
        float3 x0 = q + d * start;
        float r = length(x0);
        float h_start = r - big_r;
        float scale = a.rayleigh_scale;
        if (h_start < 40.0 * a.aerosol_scale)
            scale = min(scale, a.aerosol_scale);
        if (a.fog_density > 0.0 && h_start - a.fog_base < 40.0 * a.fog_falloff)
            scale = min(scale, a.fog_falloff);
        float rise = abs(dot(x0, d)) / r;
        float step = min(end / float(REFERENCE_SKY_STEPS), max(REFERENCE_SKY_GROWTH * start, REFERENCE_SKY_FIRST));
        if (rise > 0.0)
            step = min(step, REFERENCE_SKY_RISE * scale / rise);
        float2 s = float2(0.0, min(step, end - start));
        s.x = start + 0.5 * s.y;
        float3 x = q + d * s.x;
        float h = length(x) - big_r;
        float3 up = x / (big_r + h);
        float3 densities = atmosphere_densities(a, h);
        float fog = atmosphere_fog_extinction(a, h);
        // Per group pass, what the folded lights scatter there toward `q`.
        float3 source[GROUP_PASSES];
        [ForceUnroll]
        for (uint p = 0; p < GROUP_PASSES; ++p)
            source[p] = float3(0.0);
        for (uint l = 0; l < (quadrature ? fold.folded_count : 0); ++l)
        {
            float3 to_light = fold.folded_direction[l].xyz;
            float mu_l = dot(up, to_light);
            if (atmosphere_ray_hits_ground(a, h, mu_l))
                continue;
            float c = dot(d, to_light);
            float3 phase = float3(rayleigh_phase(c), cornette_shanks_phase(a.aerosol_asymmetry, c), 0.0);
            float fogged = 1.0;
            if (foggy)
            {
                phase.z = fog_phase_of(droplets, c);
                fogged = exp(-atmosphere_fog_optical_depth_to_space(a, h, mu_l));
            }
            float2 uv = atmosphere_transmittance_uv(a, h, mu_l);
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
            {
                ReferenceMedium m = reference_medium(a, a.groups[p], densities, fog);
                source[p] += fold.folded_groups[l][p].xyz * atmosphere_lut_transmittance_at(a, uv, p) * fogged
                    * (m.rayleigh * phase.x + m.aerosol * phase.y + m.fog * phase.z);
            }
        }
        float next = 0.0;
        [ForceUnroll]
        for (uint p = 0; p < GROUP_PASSES; ++p)
        {
            ReferenceMedium m = reference_medium(a, a.groups[p], densities, fog);
            if (quadrature)
                radiance[p] += throughput[p] * transmittance[p] * source[p] * step_integral(m.extinction, s.y);
            // The event's step: solve for where the mean transmittance meets the target.
            if (!e.met)
            {
                e.rayleigh[p] = m.rayleigh;
                e.aerosol[p] = m.aerosol;
                e.fog[p] = m.fog;
                e.weight[p] = m.extinction;
            }
            transmittance[p] *= exp(-m.extinction * s.y);
            next += transmittance[p].x + transmittance[p].y + transmittance[p].z;
        }
        next /= channels;
        if (!e.met && next <= target)
        {
            // Newton's method on the mean of the groups' exponentials over the step, which
            // falls monotonically from `mean` to `next`.
            float u = s.y * (mean - target) / (mean - next);
            for (uint k = 0; k < 8; ++k)
            {
                float f = -target;
                float df = 0.0;
                [ForceUnroll]
                for (uint p = 0; p < GROUP_PASSES; ++p)
                {
                    float3 before = transmittance[p] * exp(e.weight[p] * s.y);
                    float3 at = before * exp(-e.weight[p] * u);
                    f += (at.x + at.y + at.z) / channels;
                    df -= dot(e.weight[p], at) / channels;
                }
                u = clamp(u - f / df, 0.0, s.y);
            }
            float density = 0.0;
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
            {
                float3 at = transmittance[p] * exp(e.weight[p] * (s.y - u));
                density += dot(e.weight[p], at) / channels;
                e.weight[p] = at;
            }
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
                e.weight[p] *= (e.rayleigh[p] + e.aerosol[p] + e.fog[p]) / density;
            e.met = true;
            e.point = q + d * (start + u);
        }
        mean = next;
        start += s.y;
        // Past its event a leg without quadrature has nothing left to add.
        if (e.met && !quadrature)
            break;
    }
    [ForceUnroll]
    for (uint p = 0; p < GROUP_PASSES; ++p)
        passed[p] = transmittance[p] / mean;
    through = mean;
    if (!quadrature)
        return e;
    if (ground)
    {
        // The folded lights' direct light on the ground.
        float3 n = normalize(q + d * end);
        for (uint l = 0; l < fold.folded_count; ++l)
        {
            float c = dot(n, fold.folded_direction[l].xyz);
            if (!(c > 0.0) || atmosphere_ray_hits_ground(a, 0.0, c))
                continue;
            float fogged = exp(-atmosphere_fog_optical_depth_to_space(a, 0.0, c));
            float2 uv = atmosphere_transmittance_uv(a, 0.0, c);
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
                radiance[p] += throughput[p] * transmittance[p] * a.groups[p].ground_albedo.xyz * INV_PI
                    * fold.folded_groups[l][p].xyz * c * fogged * atmosphere_lut_transmittance_at(a, uv, p);
        }
    }
    else
    {
        float night = atmosphere_night_background(a, h0, mu);
        [ForceUnroll]
        for (uint p = 0; p < GROUP_PASSES; ++p)
            background[p] += throughput[p] * transmittance[p] * night;
    }
    return e;
}

/// What `AtmosphereSky` approximates, by path tracing the medium on the spherical planet, as the
/// f64 reference does: the radiance arriving at an eye of zenith `up` and altitude $h_0$ along unit `dir` from
/// `near_range` on, the folded lights' light scattered any number of times, the virtual ground's
/// reflection of it and the night background, from random numbers seeded by `seed`. As the f64
/// reference does, every leg adds the light scattered once along it by quadrature, and a leg that
/// leaves to space scatters for certain, its weight times the share of the light the leg
/// scatters. Each leg's next event is drawn from the groups' mean density along it, each group
/// weighed by its own over that mean, and scatters by a phase component drawn by the groups' mean
/// share of it, or reflects off the ground by a cosine draw. All wavelength groups ride every
/// path. Rec.2020, nits.
public float3 atmosphere_reference_sky(AtmosphereGpu* a, float3 up, float h0, float3 dir, uint seed)
{
    uint state = pcg(seed);
    float big_r = a.planet_radius;
    float mu = dot(dir, up);
    float2 span = atmosphere_span(a, h0, mu);
    if (!(span.y > span.x))
        return atmosphere_night_background(a, h0, mu) ;
    bool hits = atmosphere_ray_hits_ground(a, h0, mu);
    float reach = hits ? atmosphere_distance_to_ground(a, h0, mu) : span.y;
    float3 q = (big_r + h0) * up + dir * clamp(atmosphere_scene(a).near_range, span.x, reach);
    float3 d = dir;
    float3 throughput[GROUP_PASSES];
    float3 radiance[GROUP_PASSES];
    float3 background[GROUP_PASSES];
    [ForceUnroll]
    for (uint p = 0; p < GROUP_PASSES; ++p)
    {
        throughput[p] = float3(1.0);
        radiance[p] = float3(0.0);
        background[p] = float3(0.0);
    }
    for (uint leg = 0; leg < REFERENCE_SKY_LEGS; ++leg)
    {
        state = pcg(state);
        float u = unit_float(state);
        float r0 = length(q);
        bool ground = atmosphere_ray_hits_ground(a, r0 - big_r, dot(q, d) / r0);
        float end;
        float through;
        float3 passed[GROUP_PASSES];
        // A leg to space walks twice, one call site for both: the quadrature finds the share of
        // the light it scatters, over which the second walk draws the scattering.
        float target = ground ? 1.0 - u : -1.0;
        float scattered = 1.0;
        ReferenceEvent e;
        for (bool quadrature = true;; quadrature = false)
        {
            e = reference_leg(a, q, d, target, quadrature, throughput, radiance, background, ground, end, passed, through);
            if (ground || !quadrature)
                break;
            scattered = 1.0 - through;
            if (!(scattered > 0.0))
                break;
            target = 1.0 - u * scattered;
        }
        if (!ground)
        {
            if (!e.met)
                break;
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
                e.weight[p] *= scattered;
        }
        float largest = 0.0;
        if (e.met)
        {
            // The phase component by the groups' mean share of the scattering there.
            float3 shares = float3(0.0);
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
            {
                float3 scattering = e.rayleigh[p] + e.aerosol[p] + e.fog[p];
                shares += float3(sum3(select(scattering > 0.0, e.rayleigh[p] / scattering, float3(0.0))), sum3(select(scattering > 0.0, e.aerosol[p] / scattering, float3(0.0))),
                                 sum3(select(scattering > 0.0, e.fog[p] / scattering, float3(0.0))));
            }
            shares /= float(3 * GROUP_PASSES);
            state = pcg(state);
            float pick = unit_float(state);
            state = pcg(state);
            float u0 = unit_float(state);
            state = pcg(state);
            float u1 = unit_float(state);
            state = pcg(state);
            float u2 = unit_float(state);
            float3 wi;
            if (pick < shares.x)
                wi = direction_about(d, sample_rayleigh_cosine(u0), TWO_PI * u1);
            else if (pick < shares.x + shares.y)
                wi = direction_about(d, sample_hg_cosine(a.aerosol_asymmetry, u0), TWO_PI * u1);
            else
            {
                float unused;
                wi = sample_fog_phase(a.fog_diameter, d, float3(u0, u1, u2), unused);
            }
            float c = dot(wi, d);
            float3 phase = float3(rayleigh_phase(c), cornette_shanks_phase(a.aerosol_asymmetry, c),
                                  a.fog_density > 0.0 ? fog_phase(a.fog_diameter, c) : 0.0);
            float pdf = shares.x * rayleigh_phase(c) + shares.y * hg_phase(a.aerosol_asymmetry, c);
            if (shares.z > 0.0)
                pdf += shares.z * fog_phase_pdf(a.fog_diameter, c);
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
            {
                float3 scattering = e.rayleigh[p] + e.aerosol[p] + e.fog[p];
                float3 value = select(scattering > 0.0, (e.rayleigh[p] * phase.x + e.aerosol[p] * phase.y + e.fog[p] * phase.z) / scattering, float3(0.0));
                throughput[p] *= e.weight[p] * value / pdf;
                largest = max(largest, max_component(throughput[p]));
            }
            q = e.point;
            d = wi;
        }
        else if (ground)
        {
            q += d * end;
            float3 n = normalize(q);
            q = n * big_r;
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
            {
                throughput[p] *= passed[p] * a.groups[p].ground_albedo.xyz;
                largest = max(largest, max_component(throughput[p]));
            }
            state = pcg(state);
            float u0 = unit_float(state);
            state = pcg(state);
            d = direction_about(n, sqrt(u0), TWO_PI * unit_float(state));
        }
        else
            break;
        if (leg >= REFERENCE_SKY_ROULETTE)
        {
            float survive = min(largest, 1.0);
            state = pcg(state);
            if (!(unit_float(state) < survive))
                break;
            [ForceUnroll]
            for (uint p = 0; p < GROUP_PASSES; ++p)
                throughput[p] /= survive;
        }
    }
    float3 rgb = float3(0.0);
    float3 night = float3(0.0);
    [ForceUnroll]
    for (uint p = 0; p < GROUP_PASSES; ++p)
    {
        AtmosphereGroups g = a.groups[p];
        rgb += atmosphere_rec2020(g, radiance[p]);
        night += atmosphere_rec2020(g, background[p]);
    }
    return rgb + night / a.solar_color.xyz;
}

/// The sky as orr's environment link point reads it: the nearest sky-view LUT (the medium
/// beyond `near_range`, the folded lights' in-scatter and the virtual ground below the
/// horizon, and what of that light the fog's lobe within `near_range` keeps) plus the night
/// background, extinguished from `near_range` to space, blended with the focus LUT's by the
/// nearest LUT's weight; lighting's bake takes the same from the eye on. No light discs. Link it
/// with `Build::link(LinkPoint::Environment, ..)`.
public struct AtmosphereSky : IEnvironment
{
    /// `IEnvironment.radiance`: the sky past `near_range`.
    static float3 radiance(uint64_t data, float3 dir, float3 eye_render, float jitter)
    {
        return sky(data, dir, eye_render, SKY_VIEW_FAR);
    }

    /// The sky from the focus: the medium within `near_range` belongs to the atmosphere too. Under
    /// a focus high above the air the surfaces the light reaches are the planet's, so by
    /// `ground_weight` it is the sky at the ground beneath the focus.
    static float3 baked_radiance(uint64_t data, float3 dir, float3 focus)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float w = a.ground_weight;
        float3 l = w < 1.0 ? sky(data, dir, focus, SKY_VIEW_EYE) : float3(0.0);
        return w > 0.0 ? lerp(l, sky_view_radiance(a, GROUND_SKY_VIEW, dir, SKY_VIEW_EYE), w) : l;
    }

    /// The sky along `dir` from `eye_render` as sky-view LUT layer `layer` holds it.
    static float3 sky(uint64_t data, float3 dir, float3 eye_render, uint layer)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        uint i = atmosphere_sky_view_index(a, eye_render);
        float3 l = sky_view_radiance(a, i, dir, layer);
        float w = a.sky_view_weight[i];
        return w < 1.0 ? lerp(sky_view_radiance(a, 0, dir, layer), l, w) : l;
    }

    /// A miss that still meets the mathematical planet needs the virtual ground.
    static bool flies_to_space(AtmosphereGpu* a, float h, float mu)
    {
        return a.trace_ground != 0 && !atmosphere_ray_hits_ground(a, h, mu);
    }

    /// Light can scatter back toward scene geometry anywhere before leaving the air.
    override static float reference_distance(uint64_t data, float3 origin, float3 dir, float near_range)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float h = max(atmosphere_altitude(a, origin), 0.0);
        float mu = dot(dir, atmosphere_zenith(a, origin));
        return flies_to_space(a, h, mu) ? atmosphere_span(a, h, mu).y : near_range;
    }

    /// A flight through the whole atmosphere leaves only the background beyond it.
    static float3 reference_radiance(uint64_t data, float3 dir, float3 eye_render, uint seed)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float3 up = atmosphere_zenith(a, eye_render);
        float h = max(atmosphere_altitude(a, eye_render), 0.0);
        float mu = dot(dir, up);
        if (flies_to_space(a, h, mu))
            return atmosphere_night_background(a, h, mu);
        return atmosphere_reference_sky(a, up, h, dir, seed);
    }

    /// To the virtual ground or the top of the atmosphere.
    static float medium_end(uint64_t data, float3 origin, float3 dir, out float3 ground)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        ground = float3(0.0);
        if (a == nullptr)
            return 0.0;
        float h = max(atmosphere_altitude(a, origin), 0.0);
        float3 up = atmosphere_zenith(a, origin);
        float mu = dot(dir, up);
        if (!atmosphere_ray_hits_ground(a, h, mu))
            return atmosphere_span(a, h, mu).y;
        float t = atmosphere_distance_to_ground(a, h, mu);
        ground = normalize((a.planet_radius + h) * up + t * dir);
        return t;
    }

    /// The light's fold weight: 0 for one that is no candidate or ranks past the folded ones.
    static float light_share(uint64_t data, uint light)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        if (a == nullptr)
            return 0.0;
        for (uint i = 0; i < a.candidate_count; ++i)
            if (a.fold.light[i] == light)
                return a.fold.weight[i];
        return 0.0;
    }
}

// Newton steps `AtmosphereMedium.distance` takes at most, and the error in optical depth, relative
// to the depth sought, at which it stops.
static const uint DISTANCE_ITERATIONS = 32;
static const float DISTANCE_TOLERANCE = 1e-5;

/// The planet's medium as orr's medium link point reads it. Coefficients are the three
/// solar-weighted Rec.2020 bands. The phase has three
/// components: fog in `phase_share`, aerosol in `phase_share_second` and Rayleigh, the flattest,
/// as the rest, which takes the rounding of the froxels' shares. Toward lights, `transmittance`
/// reads the spherical transmittance LUT at the point's altitude. Link it with
/// `Build::link(LinkPoint::Medium, ..)`.
public struct AtmosphereMedium : IMedium
{
    /// `IMedium.sample`.
    static MediumPoint sample(uint64_t data, float3 p_render)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float h = atmosphere_altitude(a, p_render);
        float3 d = atmosphere_densities(a, h);
        float3 rayleigh = a.rayleigh.rgb * d.x;
        float3 aerosol = a.aerosol_scattering.rgb * d.y;
        float3 fog = atmosphere_fog_extinction(a, h) * a.fog_albedo.rgb;
        MediumPoint m = {};
        m.sigma_s = rayleigh + aerosol + fog;
        m.sigma_t = atmosphere_extinction(a, h);
        bool3 scatters = m.sigma_s > 0.0;
        m.phase_share = select(scatters, fog / m.sigma_s, float3(0.0));
        m.phase_share_second = select(scatters, aerosol / m.sigma_s, float3(0.0));
        return m;
    }

    /// `IMedium.phase`.
    static float3 phase(uint64_t data, MediumPoint m, float cos_theta)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float3 rest = max(1.0 - m.phase_share - m.phase_share_second, 0.0);
        float3 p = m.phase_share_second * cornette_shanks_phase(a.aerosol_asymmetry, cos_theta)
            + rest * rayleigh_phase(cos_theta);
        if (a.fog_density > 0.0)
            p += m.phase_share * fog_phase(a.fog_diameter, cos_theta);
        return p;
    }

    /// `IMedium.multiple_scattering`.
    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        // Below the ground the horizon is undefined: the table's lowest row stands.
        float h = max(atmosphere_altitude(a, p_render), 0.0);
        float3 up = atmosphere_zenith(a, p_render);
        return a.multiple_scattering_scale
            * atmosphere_lut_multiple_scattering(a, h, dot(dir_to_light, up), dot(dir, up),
                                                 dot(dir, dir_to_light), GROUP_PASSES);
    }

    /// The phase function's parts times the transmittance toward the light, but with multiple
    /// scattering the fog's forward lobe, which takes the light it keeps on its way from the light
    /// to `p_render` and on along the view (`atmosphere_fog_lobe`).
    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float3 up = atmosphere_zenith(a, p_render);
        float h = clamp(atmosphere_altitude(a, p_render), 0.0, a.top_radius - a.planet_radius);
        float mu = dot(to_light, up);
        if (atmosphere_ray_hits_ground(a, h, mu))
            return float3(0.0);
        float c = dot(to_light, dir);
        bool fog = a.fog_density > 0.0;
        float4 droplets = fog ? fog_phase_parameters(a.fog_diameter) : float4(0.0);
        float fog_depth = fog ? atmosphere_fog_optical_depth_to_space(a, h, mu) : 0.0;
        // The lobe comes first: it holds the most at once.
        float3 lobe = float3(0.0);
        if (fog && a.multiple_scattering_scale > 0.0)
        {
            // Its share of the fog's extinction, and its scattering depth along the view.
            float3 share = a.fog_albedo.rgb * (1.0 - droplets.w);
            float3 view_depth = share * fog_column(a, arc_along(a, view_origin, dir, dot(p_render - view_origin, dir)));
            // Its light grows along the view as e^view_depth, up to LOBE_VIEW_DEPTH, which the
            // reader's transmittance, below e^-view_depth, takes back.
            lobe = exp(-fog_depth * (1.0 - share) + min(view_depth, LOBE_VIEW_DEPTH))
                * atmosphere_fog_lobe(droplets.x, c, fog_depth * share + view_depth);
        }
        else if (fog)
            lobe = float3(hg_phase(droplets.x, c) * exp(-fog_depth));
        float3 rest = max(1.0 - m.phase_share - m.phase_share_second, 0.0);
        float3 phase = m.phase_share_second * cornette_shanks_phase(a.aerosol_asymmetry, c) + rest * rayleigh_phase(c);
        if (fog)
            phase = (phase + m.phase_share * droplets.w * draine_phase(droplets.y, droplets.z, c)) * exp(-fog_depth)
                + m.phase_share * (1.0 - droplets.w) * lobe;
        return phase * max(transmittance_texel(a, h, mu, GROUP_PASSES), 0.0);
    }

    /// `IMedium.transmittance`.
    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        if (isinf(t))
            return atmosphere_transmittance_to_space(a, atmosphere_altitude(a, origin), dot(dir, atmosphere_zenith(a, origin)));
        return exp(-atmosphere_optical_depth(a, origin, dir, t));
    }

    /// `atmosphere_step` over the segment.
    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        return atmosphere_step(a, atmosphere_altitude(a, origin), dot(dir, atmosphere_zenith(a, origin)), 0.0, t, i, n, jitter);
    }

    /// Newton's method on the optical depth, kept inside the bracket that bisection
    /// narrows: the depth grows monotonically with distance.
    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float total = atmosphere_optical_depth(a, origin, dir, t_max)[channel];
        if (!(total > depth))
            return positive_infinity();
        float lo = 0.0;
        float hi = t_max;
        float t = t_max * depth / total;
        for (uint i = 0; i < DISTANCE_ITERATIONS; ++i)
        {
            float f = atmosphere_optical_depth(a, origin, dir, t)[channel] - depth;
            if (abs(f) <= DISTANCE_TOLERANCE * depth)
                break;
            if (f > 0.0)
                hi = t;
            else
                lo = t;
            float next = t - f / atmosphere_extinction(a, atmosphere_altitude(a, origin + dir * t))[channel];
            t = next > lo && next < hi ? next : 0.5 * (lo + hi);
        }
        return t;
    }

    /// A component by its share of the scattering, averaged over the channels: Rayleigh's own
    /// distribution, a Henyey-Greenstein lobe of the aerosol's asymmetry for its Cornette-Shanks
    /// function, and the fog's lobes (`sample_fog_phase`).
    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float fog = a.fog_density > 0.0 ? (m.phase_share.x + m.phase_share.y + m.phase_share.z) / 3.0 : 0.0;
        float aerosol = (m.phase_share_second.x + m.phase_share_second.y + m.phase_share_second.z) / 3.0;
        float3 wi;
        if (u.z < fog)
        {
            float unused;
            wi = sample_fog_phase(a.fog_diameter, dir, float3(u.xy, u.z / fog), unused);
        }
        else if (u.z < fog + aerosol)
            wi = direction_about(dir, sample_hg_cosine(a.aerosol_asymmetry, u.x), TWO_PI * u.y);
        else
            wi = direction_about(dir, sample_rayleigh_cosine(u.x), TWO_PI * u.y);
        pdf = AtmosphereMedium.phase_pdf(data, m, dot(wi, dir));
        return wi;
    }

    /// `IMedium.phase_pdf`.
    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta)
    {
        AtmosphereGpu* a = (AtmosphereGpu*)data;
        float fog = a.fog_density > 0.0 ? (m.phase_share.x + m.phase_share.y + m.phase_share.z) / 3.0 : 0.0;
        float aerosol = (m.phase_share_second.x + m.phase_share_second.y + m.phase_share_second.z) / 3.0;
        float pdf = aerosol * hg_phase(a.aerosol_asymmetry, cos_theta)
            + (1.0 - fog - aerosol) * rayleigh_phase(cos_theta);
        if (fog > 0.0)
            pdf += fog * fog_phase_pdf(a.fog_diameter, cos_theta);
        return pdf;
    }

    /// None.
    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float4 jitter)
    {
        return no_layer();
    }
}
