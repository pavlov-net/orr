/// Participating media: the medium link point, the stock height-fog functions implementations
/// call, the transmittance every lighting segment uses, the froxel volume's layout and
/// material encoding, and the aerial-perspective LUT's layout.
module media;

import orr_shaders.abi;
import orr_shaders.math;
import orr_color.luminance;
import orr_shaders.packing;
import orr_lighting.interiors;

/// One point of a medium. Coefficients are per meter in linear Rec.2020.
public struct MediumPoint
{
    float3 sigma_s; ///< scattering coefficient
    float3 sigma_t; ///< extinction coefficient: absorption plus scattering
    /// Emitted radiance per meter.
    float3 emission;
    /// The point's phase parameter; fixed parameters live in the medium's data.
    float phase_parameter;
    /// Per channel, the shares of `sigma_s` the first and second phase components hold; a
    /// third holds the rest.
    float3 phase_share;
    /// per channel, the share of `sigma_s` the second phase component holds
    float3 phase_share_second;
}

/// What a medium's layer adds to a view ray (`IMedium.layer`).
public struct MediumLayer
{
    float3 radiance;      ///< what it sends back along the ray, nits in linear Rec.2020
    float3 transmittance; ///< what it lets through
    /// How far along the ray it lies, m: where the medium in front of it ends.
    float distance;
    /// How far what lies there has moved since the last frame, m in render space.
    float3 moved;
}

/// No layer: everything passes.
public MediumLayer no_layer()
{
    return { float3(0.0), float3(1.0), 0.0, float3(0.0) };
}

/// A medium linked into orr's kernels. `data` is the address the scene was given for it.
public interface IMedium
{
    /// The medium at `p_render`, a point in render space.
    static MediumPoint sample(uint64_t data, float3 p_render);
    /// Phase function per channel at the cosine between the incoming light's travel direction
    /// and the scattered direction.
    static float3 phase(uint64_t data, MediumPoint m, float cos_theta);
    /// Multiply-scattered radiance per unit `sigma_s` and per unit illuminance of the light
    /// before the medium that `p_render` scatters toward a view along unit `dir`; 0 when the
    /// medium has none.
    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir);
    /// Transmittance over `t` meters, possibly +inf, from `origin` along unit `dir`, without the
    /// medium's `layer`.
    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t);
    /// What point `p_render`, sampled as `m`, scatters once toward a view along unit `dir` of a
    /// directional light toward unit `to_light`, per unit `sigma_s` and per unit illuminance of the
    /// light before the medium: `phase` times the `transmittance` toward it and `light_through`,
    /// where a medium whose phase function is too peaked for a march to resolve may add the light
    /// that keeps on its way to `p_render` and from it back along the view, which runs from `view_origin`. A
    /// reader takes the view's transmittance from `view_origin` itself.
    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin);
    /// Where step `i` of `n` of a march over the `t` finite meters from `origin` along unit `dir`
    /// takes its point, `jitter` in [0, 1) of the way through the step, and the step's length: the
    /// steps lie in order and cover every stretch where the medium scatters or emits.
    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter);
    /// The distance along unit `dir` from `origin` at which channel `channel`'s optical depth
    /// reaches `depth`, or +inf where it stays below it over the finite `t_max` meters: with
    /// `depth` drawn as $-\log(1 - u)$, a free flight of that channel.
    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth);
    /// A unit direction for the next ray of a path that scatters at a point sampled as `m`, which
    /// it reached along unit `dir`, from three uniform numbers, and its density per steradian,
    /// `phase_pdf` there; the path weighs it by `phase` over that density.
    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf);
    /// The density per steradian with which `sample_phase` draws a direction at cosine `cos_theta`
    /// to the path's direction.
    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta);
    /// The part of the medium too sharp for froxels, such as clouds, over the `t` meters, possibly
    /// +inf, a view ray runs from `origin` along unit `dir`: `spread` is the ray's width in radians
    /// and `jitter` a uniform number in [0, 1). `light_scattering` and the functions below hold it
    /// too, and the others leave it out. A medium with a layer overrides those below, whose defaults
    /// are for one without. Read only in scenes whose data is `orr_scene::MediumData::LAYERED`.
    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float jitter);
    /// The share of a directional light toward unit `to_light` that the medium's `layer` lets through
    /// to `origin`.
    static float3 light_through(uint64_t data, float3 origin, float3 to_light)
    {
        return float3(1.0);
    }
    /// A free flight of the accumulation reference along unit `dir` from `origin` through the whole
    /// medium, its `layer` too: the distance, or +inf where nothing stops it within the finite
    /// `t_max` meters, by channel `channel`'s extinction from the uniform number `u` in [0, 1) and
    /// more seeded by `seed`. `passed` is what each channel lets through to the flight's end, up to a
    /// factor they share. The flight ends at a distance with density `passed` times the `sigma_t` of
    /// its `flight_point` there, both `channel`'s, and that same factor.
    static float flight(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float u, uint seed, out float3 passed)
    {
        float s = This.distance(data, origin, dir, t_max, channel, -log(1.0 - u));
        passed = This.transmittance(data, origin, dir, min(s, t_max));
        return s;
    }
    /// `sample` of the whole medium, for a flight that ends at `p_render`.
    static MediumPoint flight_point(uint64_t data, float3 p_render)
    {
        return This.sample(data, p_render);
    }
    /// `light_scattering` where a flight scatters, `m` being its `flight_point`: by all that the
    /// reference's own sky takes of the light and no more, or a draw whose mean over frames it is.
    static float3 flight_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        return This.light_scattering(data, m, p_render, to_light, dir, view_origin);
    }
    /// The share that the `layer` lets a flight through over `t` meters, possibly +inf, from `origin`
    /// along unit `dir`, or a draw whose mean over frames it is.
    static float3 flight_through(uint64_t data, float3 origin, float3 dir, float t)
    {
        return float3(1.0);
    }
}

/// No medium: transmittance 1, nothing scatters or emits.
public struct NoMedium : IMedium
{
    /// A zeroed point.
    static MediumPoint sample(uint64_t data, float3 p_render)
    {
        return {};
    }

    /// Zero.
    static float3 phase(uint64_t data, MediumPoint m, float cos_theta)
    {
        return float3(0.0);
    }

    /// Zero.
    static float3 multiple_scattering(uint64_t data, float3 p_render, float3 dir_to_light, float3 dir)
    {
        return float3(0.0);
    }

    /// One.
    static float3 transmittance(uint64_t data, float3 origin, float3 dir, float t)
    {
        return float3(1.0);
    }

    /// Zero.
    static float3 light_scattering(uint64_t data, MediumPoint m, float3 p_render, float3 to_light, float3 dir, float3 view_origin)
    {
        return float3(0.0);
    }

    /// Even steps.
    static float2 step(uint64_t data, float3 origin, float3 dir, float t, uint i, uint n, float jitter)
    {
        return even_step(t, i, n, jitter);
    }

    /// +inf: nothing stops a flight.
    static float distance(uint64_t data, float3 origin, float3 dir, float t_max, uint channel, float depth)
    {
        return positive_infinity();
    }

    /// `dir` with density 0: nothing scatters.
    static float3 sample_phase(uint64_t data, MediumPoint m, float3 dir, float3 u, out float pdf)
    {
        pdf = 0.0;
        return dir;
    }

    /// Zero.
    static float phase_pdf(uint64_t data, MediumPoint m, float cos_theta)
    {
        return 0.0;
    }

    /// None.
    static MediumLayer layer(uint64_t data, float3 origin, float3 dir, float t, float spread, float jitter)
    {
        return no_layer();
    }
}

/// `IMedium.step` in `n` even steps over `t` m.
public float2 even_step(float t, uint i, uint n, float jitter)
{
    float dt = t / float(n);
    return float2((float(i) + jitter) * dt, dt);
}

/// What the linked medium `M` lets through over `t` m, without its layer unless the path `flies`
/// through it (`IMedium.flight`).
public float3 clear_transmittance<M : IMedium>(uint64_t data, float3 origin, float3 dir, float t, bool flies = false)
{
    if (!(t > 0.0))
        return float3(1.0);
    float3 through = M.transmittance(data, origin, dir, t);
    if (flies && any(through > 0.0))
        through *= M.flight_through(data, origin, dir, t);
    return through;
}

/// `clear_transmittance` toward a light; `t` is +inf toward directional lights, whose light has
/// crossed the medium's layer too.
public float3 medium_transmittance<M : IMedium>(uint64_t data, float3 origin, float3 dir, float t, bool flies = false)
{
    float3 through = clear_transmittance<M>(data, origin, dir, t, flies);
    if (!flies && isinf(t) && any(through > 0.0))
        through *= M.light_through(data, origin, dir);
    return through;
}

/// The linked medium `M` at `p_render`, for a path that `flies` through it its `flight_point`.
public MediumPoint medium_point<M : IMedium>(uint64_t data, float3 p_render, bool flies)
{
    if (flies)
        return M.flight_point(data, p_render);
    return M.sample(data, p_render);
}

/// +inf as a float.
public float positive_infinity()
{
    return asfloat(0x7f800000u);
}

// Stock height fog. Extinction is `density * exp(-(h - base_height) / falloff_height)` at
// altitude `h`, equal at every wavelength and unclamped below `base_height`; scattering is
// extinction times an rgb albedo.

/// Height fog's extinction, per meter, at altitude `h`.
public float height_fog_extinction(float density, float base_height, float falloff_height, float h)
{
    return fog_extinction_at(density, base_height, 1.0 / falloff_height, h);
}

// `height_fog_extinction` with the falloff height given as its reciprocal, for callers that
// take more than one value of the same fog.
float fog_extinction_at(float density, float base_height, float inv_falloff, float h)
{
    return density * exp(-(h - base_height) * inv_falloff);
}

/// Optical depth of height fog over `t` meters from altitude `h0`, where `dir_y` is the
/// altitude change per meter. `t` may be +inf.
public float height_fog_optical_depth(float density, float base_height, float falloff_height,
                                      float h0, float dir_y, float t)
{
    float inv_falloff = 1.0 / falloff_height;
    float start = fog_extinction_at(density, base_height, inv_falloff, h0);
    float k = dir_y * inv_falloff;
    if (isinf(t))
        return k > 0.0 ? start / k : (start > 0.0 ? positive_infinity() : 0.0);
    float x = k * t;
    if (abs(x) < 1e-3)
        return start * t * (1.0 - x * (0.5 - x / 6.0));
    // The difference of the two ends: far above the layer the start is 0 and exp(-x) infinite,
    // a NaN product. Far below it both ends overflow, and the depth with them.
    if (isinf(start))
        return start;
    float end = fog_extinction_at(density, base_height, inv_falloff, h0 + dir_y * t);
    return (start - end) / k;
}

/// Height fog's transmittance over `t` meters from altitude `h0`, as `height_fog_optical_depth`
/// takes them.
public float height_fog_transmittance(float density, float base_height, float falloff_height,
                                      float h0, float dir_y, float t)
{
    return exp(-height_fog_optical_depth(density, base_height, falloff_height, h0, dir_y, t));
}

/// The distance from altitude `h0` along a direction that rises `dir_y` per meter at which height
/// fog's optical depth reaches `depth`, or +inf where it does not within `t_max` meters.
public float height_fog_distance(float density, float base_height, float falloff_height,
                                 float h0, float dir_y, float t_max, float depth)
{
    float inv_falloff = 1.0 / falloff_height;
    float start = fog_extinction_at(density, base_height, inv_falloff, h0);
    float k = dir_y * inv_falloff;
    // Optical depth start (1 - exp(-k s)) / k, inverted; level rays have it linear.
    float x = depth * k / start;
    if (!(x < 1.0))
        return positive_infinity();
    float s = abs(x) < 1e-4 ? depth / start * (1.0 + 0.5 * x) : -log(1.0 - x) / k;
    return s < t_max ? s : positive_infinity();
}

/// Henyey-Greenstein phase function, per steradian.
public float hg_phase(float g, float cos_theta)
{
    float d = 1.0 + g * g - 2.0 * g * cos_theta;
    return INV_FOUR_PI * (1.0 - g * g) / (d * sqrt(d));
}

/// The cosine of a Henyey-Greenstein draw of anisotropy `g` from a uniform number: the inverse
/// of its distribution.
public float sample_hg_cosine(float g, float u)
{
    if (abs(g) < 1e-3)
        return 1.0 - 2.0 * u;
    float s = (1.0 - g * g) / (1.0 - g + 2.0 * g * u);
    return clamp((1.0 + g * g - s * s) / (2.0 * g), -1.0, 1.0);
}

/// A direction scattered from travel direction `d` (unit) by the Henyey-Greenstein phase
/// function of anisotropy `g`, from two uniform numbers; its density is `hg_phase(g, cos)`.
public float3 sample_hg(float g, float3 d, float2 u)
{
    return direction_about(d, sample_hg_cosine(g, u.x), TWO_PI * u.y);
}

/// The unit direction at cosine `c` to unit `d` and azimuth `phi` about it.
public float3 direction_about(float3 d, float c, float phi)
{
    float sine = sqrt(max(0.0, 1.0 - c * c));
    float3 t, b;
    orthonormal_basis(d, t, b);
    return normalize(t * (sine * cos(phi)) + b * (sine * sin(phi)) + d * c);
}

/// The cosine of a draw of the Rayleigh phase function from a uniform number: the root of
/// $c^3 + 3c + 4 - 8u$, its distribution's inverse, by Cardano's formula.
public float sample_rayleigh_cosine(float u)
{
    float a = 4.0 * u - 2.0;
    float d = sqrt(a * a + 1.0);
    float p = a + d;
    float q = a - d;
    return clamp(sign(p) * pow(abs(p), 1.0 / 3.0) + sign(q) * pow(abs(q), 1.0 / 3.0), -1.0, 1.0);
}

/// Draine's phase function, per steradian.
public float draine_phase(float g, float alpha, float cos_theta)
{
    return hg_phase(g, cos_theta) * (1.0 + alpha * cos_theta * cos_theta)
        / (1.0 + alpha * (1.0 + 2.0 * g * g) / 3.0);
}

/// Rayleigh's phase function, per steradian.
public float rayleigh_phase(float cos_theta)
{
    return 3.0 / (16.0 * PI) * (1.0 + cos_theta * cos_theta);
}

/// Cornette and Shanks' phase function, per steradian: Draine's with $\alpha = 1$.
public float cornette_shanks_phase(float g, float cos_theta)
{
    return draine_phase(g, 1.0, cos_theta);
}

/// Cloud and fog droplet phase function for droplet diameter `diameter_um` (clamped to 5-50
/// $\mu\mathrm{m}$): $(1 - w_D) \operatorname{HG}(g_\mathrm{HG}) +
/// w_D \operatorname{Draine}(g_D, \alpha)$, with Jendersie and d'Eon's (2023) fit of Mie
/// scattering.
public float fog_phase(float diameter_um, float cos_theta)
{
    return fog_phase_of(fog_phase_parameters(diameter_um), cos_theta);
}

/// `fog_phase` of parameters `p` (`fog_phase_parameters`), for several cosines at one diameter.
public float fog_phase_of(float4 p, float cos_theta)
{
    return (1.0 - p.w) * hg_phase(p.x, cos_theta) + p.w * draine_phase(p.y, p.z, cos_theta);
}

/// A draw for `fog_phase` of droplet diameter `diameter_um` about travel direction `d` from three
/// uniform numbers: its Henyey-Greenstein lobe, or one of Draine's anisotropy for the Draine lobe,
/// each by its weight. Its density is `fog_phase_pdf`.
public float3 sample_fog_phase(float diameter_um, float3 d, float3 u, out float pdf)
{
    float4 p = fog_phase_parameters(diameter_um);
    float c = sample_hg_cosine(u.z < p.w ? p.y : p.x, u.x);
    pdf = (1.0 - p.w) * hg_phase(p.x, c) + p.w * hg_phase(p.y, c);
    return direction_about(d, c, TWO_PI * u.y);
}

/// The density, per steradian, of `sample_fog_phase`'s draws at `cos_theta` from the travel
/// direction.
public float fog_phase_pdf(float diameter_um, float cos_theta)
{
    float4 p = fog_phase_parameters(diameter_um);
    return (1.0 - p.w) * hg_phase(p.x, cos_theta) + p.w * hg_phase(p.y, cos_theta);
}

/// `fog_phase`'s $(g_\mathrm{HG}, g_D, \alpha, w_D)$.
public float4 fog_phase_parameters(float diameter_um)
{
    float d = clamp(diameter_um, 5.0, 50.0);
    return float4(exp(-0.0990567 / (d - 1.67154)), exp(-2.20679 / (d + 3.91029) - 0.428934),
                  exp(3.62489 - 8.29288 / (d + 5.52825)), exp(-0.599085 / (d - 0.641583) - 0.665888));
}

/// One `dt` m step of a medium march with extinction `sigma_t` and `source` radiance per m:
/// adds its in-scatter, seen through `transmittance`, to `inscatter`, then its transmittance
/// to `transmittance`.
public void march_step(float3 sigma_t, float3 source, float dt, inout float3 inscatter, inout float3 transmittance)
{
    float3 step = exp(-sigma_t * dt);
    inscatter += transmittance * source * select(sigma_t > 0.0, (1.0 - step) / max(sigma_t, 1e-30), float3(dt));
    transmittance *= step;
}

/// Froxels: a view's volume of $\lceil \mathit{width} / \mathit{FROXEL\_TILE} \rceil \times
/// \lceil \mathit{height} / \mathit{FROXEL\_TILE} \rceil$ columns along unjittered rays spread
/// evenly from one edge of the image to the other, each cut into `slices` shells of distance from
/// the eye to the scene's `near_range`, squared toward the far end: slice coordinate $c$ in
/// $[0, \mathit{slices}]$ lies at $\mathit{near\_range} (c / \mathit{slices})^2$.
public static const uint FROXEL_TILE = 8;

/// Most directional lights the froxels trace shadow rays toward.
public static const uint MAX_FROXEL_SHADOWED_LIGHTS = 4;

/// `froxel_material` holds coefficients times this, so clear air keeps f16 precision; dense
/// media up to 16 /m fit.
static const float FROXEL_SIGMA_SCALE = 4096.0;

/// The directional lights a view's froxels trace shadow rays toward, as LightIds, in the
/// order their visibility is stored.
public struct FroxelLights
{
    uint ids[MAX_FROXEL_SHADOWED_LIGHTS]; ///< the lights' LightIds
    uint count;                           ///< lights in `ids`
    /// 1 when the lights differ from the last frame's: their visibility history restarts.
    uint changed;
    /// Medium proxies in the view's frustum this frame; 0 spares media apply its ray per pixel.
    uint proxies;
    /// 1 when a visible smoke triangle reaches past `near_range` this frame; 0 spares media apply
    /// its ray per pixel for smoke there.
    uint far_smoke;
    /// 1 when a column's near-plane point lies in a dielectric's interior this frame; 0 spares
    /// media apply its per-column lookups.
    uint eye;
}

/// What one froxel column's ray found of the interior holding its near-plane point. Slices that
/// interior holds carry its absorption and scattering in place of the linked medium.
public struct EyeColumn
{
    EyeInterior interior;    ///< the interiors at the near-plane point
    float start;     ///< m from the eye where the innermost begins
    float end;       ///< m from the eye of the surface leaving it, +inf for none before `near_range`
    uint slices;     ///< the slices from the eye it holds: those before the farthest `end` of the columns beside this one in the same interior
    float seen;      ///< m from the eye of the farthest opaque surface that lookups of the column see, +inf for sky: the light pass lights no froxel past it
}

/// One frame's froxel volume of a view: its images as passes read them once the froxel passes wrote
/// them, and the records those passes fill.
public struct FroxelVolume
{
    FroxelLights* lights;                ///< the lights its shadow rays trace toward
    EyeColumn* eye;                      ///< per column
    TextureIndex sigma;                  ///< froxel_material, RGBA16F
    TextureIndex words;                  ///< froxel_material, RGBA32_UINT
    TextureIndex incident;               ///< `FroxelRoot.incident`, RGBA16F
    TextureIndex visibility;             ///< `FroxelRoot.visibility`
    TextureIndex arrival;                ///< `FroxelRoot.arrival`; NONE for none
    TextureIndex integrated;             ///< the light and transmittance from the eye to each slice, RGBA16F
    TextureIndex integrated_rgb;         ///< its rgb transmittance, RGBA8 or RGBA16F; NONE for its luminance
    TextureIndex aerial;                 ///< the aerial-perspective LUT, RGBA16F
    TextureIndex aerial_rgb;             ///< its rgb transmittance, RGBA16F; NONE for its luminance
    /// The far shadows' light (`far_distance`) and in a the luminance of what of it the environment
    /// holds, RGBA16F; NONE without them.
    TextureIndex blocked;
    float shadow_range;                  ///< m from the eye, where the far shadows end
    uint3 grid;                          ///< froxel columns across the image, rows down it, and slices from the eye to the scene's `near_range`
    uint layered;                        ///< 1 where a background layer reads them past the surfaces the view shows
    uint _pad0;                          ///< zero

    /// Whether the linked medium's extinction and transmittance are kept per rgb channel.
    bool chromatic()
    {
        return aerial_rgb.index != IMAGE_NONE;
    }
}

/// Render pixels between neighboring column rays of a `grid` of columns over an `extent`
/// image. The first and last rays of each axis lie on the image's edges.
public float2 froxel_spacing(uint2 extent, uint2 grid)
{
    return float2(extent) / max(float2(grid) - 1.0, 1.0);
}

/// Distance from the eye of slice coordinate `c`.
public float froxel_distance(float c, uint slices, float near_range)
{
    float u = c / float(slices);
    return near_range * u * u;
}

/// Slice coordinate of distance `t`, clamped to the volume.
public float froxel_slice(float t, uint slices, float near_range)
{
    return float(slices) * sqrt(saturate(t / near_range));
}

/// The aerial-perspective LUT: $\mathit{AERIAL\_SIZE} \times \mathit{AERIAL\_SIZE}$ columns along
/// unjittered rays spread evenly from one image edge to the other, as the froxels' are, each cut
/// into AERIAL_SIZE shells of distance from the eye between the scene's `near_range` and the view's
/// `ap_range`, squared toward the far end: slice coordinate $c$ in $[0, \mathit{AERIAL\_SIZE}]$
/// lies at $\mathit{near\_range} + (\mathit{ap\_range} - \mathit{near\_range})
/// (c / \mathit{AERIAL\_SIZE})^2$.
public static const uint AERIAL_SIZE = 32;

/// Distance from the eye of aerial slice coordinate `c`.
public float aerial_distance(float c, float near_range, float ap_range)
{
    float u = c / float(AERIAL_SIZE);
    return near_range + (ap_range - near_range) * u * u;
}

/// Aerial slice coordinate of distance `t`, clamped to the LUT.
public float aerial_slice(float t, float near_range, float ap_range)
{
    return float(AERIAL_SIZE) * sqrt(saturate((t - near_range) / (ap_range - near_range)));
}

/// The far shadows: what of the light the aerial-perspective LUT and the environment hold past the
/// scene's `near_range` geometry blocks. Along each froxel column FAR_SHELLS shells, evenly spaced
/// in the logarithm of their distance from the eye, run from `near_range` to `shadow_range`, so a
/// shell is as deep for its distance everywhere.
[Host] public static const uint FAR_SHELLS = 64;

/// Most directional lights the far shadows trace rays toward, the first of the froxels'.
[Host] public static const uint MAX_FAR_LIGHTS = 2;

/// Distance from the eye of far shell coordinate `c` in $[0, \mathit{FAR\_SHELLS}]$.
public float far_distance(float c, float near_range, float shadow_range)
{
    return near_range * pow(shadow_range / near_range, c / float(FAR_SHELLS));
}

/// Far shell coordinate of distance `t`, clamped to the shells.
public float far_shell(float t, float near_range, float shadow_range)
{
    return float(FAR_SHELLS) * saturate(log(t / near_range) / log(shadow_range / near_range));
}

/// A froxel's medium: `sigma` (RGBA16F) holds $\sigma_s$ rgb and the luminance of $\sigma_t$, both
/// times FROXEL_SIGMA_SCALE; `words` (RGBA32_UINT) the emission as rgb9e5, the phase
/// parameter as f16, and the two share triples at 10 bits per channel.
public struct FroxelMaterial
{
    float4 sigma; ///< $\sigma_s$ rgb and $\sigma_t$'s luminance, times FROXEL_SIGMA_SCALE
    uint4 words;  ///< emission, phase parameter and phase shares, packed
}

uint pack_shares(float3 s)
{
    uint3 q = uint3(round(saturate(s) * 1023.0));
    return q.x | (q.y << 10) | (q.z << 20);
}

float3 unpack_shares(uint p)
{
    return float3(uint3(p, p >> 10, p >> 20) & 0x3FF) / 1023.0;
}

/// The froxel record of medium point `m`.
public FroxelMaterial froxel_material(MediumPoint m)
{
    FroxelMaterial f;
    f.sigma = float4(m.sigma_s, luminance_rec2020(m.sigma_t)) * FROXEL_SIGMA_SCALE;
    f.words = uint4(pack_rgb9e5(m.emission), pack_half(m.phase_parameter),
                    pack_shares(m.phase_share), pack_shares(m.phase_share_second));
    return f;
}

/// The point a froxel's material describes. Its extinction is gray, the stored luminance;
/// with `chromatic`, $\sigma_s$ per channel plus gray absorption, the luminance's excess over
/// $\sigma_s$'s.
public MediumPoint froxel_point(FroxelMaterial f, bool chromatic)
{
    MediumPoint m;
    m.sigma_s = f.sigma.rgb / FROXEL_SIGMA_SCALE;
    float sigma_t = f.sigma.a / FROXEL_SIGMA_SCALE;
    m.sigma_t = chromatic ? m.sigma_s + max(0.0, sigma_t - luminance_rec2020(m.sigma_s)) : float3(sigma_t);
    m.emission = unpack_rgb9e5(f.words.x);
    m.phase_parameter = unpack_half(f.words.y);
    m.phase_share = unpack_shares(f.words.z);
    m.phase_share_second = unpack_shares(f.words.w);
    return m;
}
