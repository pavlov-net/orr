// Pre-exposed linear Rec.2020 radiance to display-linear color in the encoding's primaries
// (`orr_output.display`): the lens's distortion and chromatic aberration as the gather's sample
// positions, the view's adapted exposure, its glare, its local exposure, its white balance, the
// grade and its channel curves, then GT7, or one of the debug views. With lens distortion on it
// also composes the lens's map into frame generation's distortion field.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.luminance;
import orr_color.primaries;
import orr_scene.view;
import orr_output.exposure;
import orr_output.display;
import orr_output.gt7;
import orr_output.tent;
import orr_output.glare_lens;

static const uint DEBUG_NONE = 0;
static const uint DEBUG_LINEAR = 1;
static const uint DEBUG_PATTERN = 2;
static const uint DEBUG_EXPOSURE_HEATMAP = 3;

// `GRADE_CURVE_ENTRIES` and `GRADE_CURVE_FLOATS` in exposure.rs.
static const uint GRADE_CURVE_ENTRIES = 128;
static const uint GRADE_CURVE_FLOATS = 4 + GRADE_CURVE_ENTRIES;

struct TonemapConstants
{
    Gt7Curve curve;
    // Rows of the grade matrix on linear Rec.2020; w unused.
    float4 grade_r;
    float4 grade_g;
    float4 grade_b;
    // 2^grade exposure.
    float grade_scale;
    // ENCODING_* of the display.
    uint encoding;
    uint debug;
    // Calibration pattern levels, display-linear.
    float pattern_patch;
    float pattern_surround;
    // 1 applies the white balance matrix adapt wrote.
    uint white_balance;
    // 1 gathers through the lens's distortion.
    uint distortion;
    // Brown-Conrady radial terms on the radius in half-diagonals.
    float k1;
    float k2;
    // Red's radius is green's times 1 + this, blue's times 1 - this.
    float chromatic_aberration;
    // Scales green's radius so every tap lands inside the source.
    float distortion_scale;
    // Local exposure: stops of compression per stop the base sits from the pivot, and the
    // grid's EV100 range (its bottom and EV per bin) and cells.
    float local_strength;
    float local_ev_min;
    float local_bin_ev;
    uint local_width;
    uint local_height;
}

struct Root
{
    TonemapConstants* constants;
    ViewConstants* view;
    // Rows of adapt's white balance matrix.
    float4* white_balance;
    // The glare pass's weights: entry 0's xyz is the identity weight.
    float4* glare_weights;
    // Local exposure's blurred grid (exposure.slang); null without local exposure.
    float2* local_grid;
    // The EV100 local exposure compresses toward, and 1 once adapt has metered one.
    float2* local_pivot;
    // Red's, green's and blue's grade curves as `GradeCurve::bake` lays them out, one after
    // another; null when all three leave their channel unchanged.
    float* grade_curves;
    TextureIndex source;
    // With a `display_linear` hook, whose source it becomes: the same result goes to it too. With
    // lens distortion `copy_hook_source` writes it after `main`, which gathers from it. NONE
    // without a hook.
    RWImage2D<float4> source_store;
    // As `copy_hook_source` reads it; NONE without a hook.
    TextureIndex target;
    WImage2D<float4> target_store;
    // The glare chain, whose mip 0 holds the glare; NONE without glare.
    TextureIndex glare;
    // Clamps to the edge.
    SamplerIndex linear;
    // Frame generation's distortion field at half the extent, rounded up, which `main`
    // writes; NONE unless lens distortion is on and the view has the field.
    WImage2D<float4> field;
    // The field as earlier stages left it this frame; NONE when none wrote it.
    TextureIndex field_source;
    uint width;
    uint height;
}
ORR_ROOT(Root);

// Where the gather at output position `p` (pixels) takes green from: the radius from the
// center `c`, in half-diagonals `hd`, scaled by scale * (1 + k1 r^2 + k2 r^4).
float2 lens_forward(TonemapConstants* k, float2 p, float2 c, float hd)
{
    float2 d = p - c;
    float u = dot(d, d) / (hd * hd);
    return c + d * (k.distortion_scale * (1.0 + u * (k.k1 + u * k.k2)));
}

// The output position whose green tap lands on `x`: three Newton steps on the radius,
// started from the forward map's local inverse.
float2 lens_inverse(TonemapConstants* k, float2 x, float2 c, float hd)
{
    float2 d = x - c;
    float rho = length(d) / hd;
    if (rho == 0.0)
        return c;
    float m = k.distortion_scale;
    float r = rho / m;
    float u = r * r;
    r /= 1.0 + u * (k.k1 + u * k.k2);
    for (uint i = 0; i < 3; i++)
    {
        u = r * r;
        float h = m * r * (1.0 + u * (k.k1 + u * k.k2)) - rho;
        r -= h / (m * (1.0 + u * (3.0 * k.k1 + 5.0 * u * k.k2)));
    }
    return c + d * (r / rho);
}

// Composes the lens into field texel `t`: RG' = f + RG(uv + f) with f the forward offset,
// BA' = BA + g(uv + BA) with g the inverse offset, all in UV.
void write_field(TonemapConstants* k, uint2 t, float2 size)
{
    float2 c = 0.5 * size;
    float hd = 0.5 * length(size);
    float2 uv = (float2(t) + 0.5) / float2((uint2(size) + 1) / 2);
    float2 p = uv * size;
    float2 f = (lens_forward(k, p, c, hd) - p) / size;
    float4 at_f = 0.0;
    float4 here = 0.0;
    if (root.field_source.index != IMAGE_NONE)
    {
        Texture2D<float4> previous = root.field_source.get<Texture2D<float4>>();
        at_f = previous.SampleLevel(root.linear.get(), uv + f, 0.0);
        here = previous.Load(int3(t, 0));
    }
    float2 x = (uv + here.ba) * size;
    float2 g = (lens_inverse(k, x, c, hd) - x) / size;
    root.field.store(t, float4(f + at_f.rg, here.ba + g));
}

// The scale local exposure gives the pixel at `p` (pixels) whose radiance is `radiance`: the
// grid sliced at the pixel's EV100 is its base, which moves toward the pivot by
// `local_strength` stops per stop; the pixel's detail around the base is kept.
float local_exposure(TonemapConstants* k, float2 p, float3 radiance, float pre_exposure)
{
    float2 pivot = *root.local_pivot;
    float y = luminance_rec2020(radiance) / pre_exposure;
    if (pivot.y == 0.0 || !(y > 0.0) || isinf(y))
        return 1.0;
    // Cell and bin coordinates, with cell (0, 0) bin 0's center at 0.
    float z = (ev100_from_luminance(y) - k.local_ev_min) / k.local_bin_ev - 0.5;
    int3 last = int3(k.local_width, k.local_height, LOCAL_BINS) - 1;
    float3 g = clamp(float3(p / float(LOCAL_CELL) - 0.5, z), 0.0, float3(last));
    int3 lo = int3(g);
    int3 hi = min(lo + 1, last);
    float3 f = g - float3(lo);
    float2 sum = 0.0;
    for (uint c = 0; c < 8; c++)
    {
        int3 at = int3((c & 1) != 0 ? hi.x : lo.x, (c & 2) != 0 ? hi.y : lo.y,
                       (c & 4) != 0 ? hi.z : lo.z);
        float w = ((c & 1) != 0 ? f.x : 1.0 - f.x) * ((c & 2) != 0 ? f.y : 1.0 - f.y)
                * ((c & 4) != 0 ? f.z : 1.0 - f.z);
        uint i = (uint(at.y) * k.local_width + uint(at.x)) * LOCAL_BINS + uint(at.z);
        sum += w * root.local_grid[i];
    }
    if (!(sum.y > 0.0))
        return 1.0;
    float base = k.local_ev_min + sum.x / sum.y;
    return exp2(-k.local_strength * (base - pivot.x));
}

// Stops from MID_GRAY as Rec.709 color: blue below, green at mid gray, red above, saturating at
// six stops, with each whole stop a step darker at its top.
float3 heatmap(float exposed_luminance)
{
    float stops = log2(max(exposed_luminance, 1e-20) / MID_GRAY);
    float t = clamp(stops / 6.0, -1.0, 1.0);
    float3 c = t < 0.0 ? lerp(float3(0.0, 1.0, 0.0), float3(0.0, 0.2, 1.0), -t)
                       : lerp(float3(0.0, 1.0, 0.0), float3(1.0, 0.1, 0.0), t);
    return c * (1.0 - 0.3 * frac(stops));
}

// Linear `v` through the grade curve at float `at` of `c` (`GradeCurve::bake`): output stops by
// input stops from MID_GRAY, from its table between the end knots and straight at the end slopes
// past them, with the sign of `v`. NaN stays NaN rather than indexing the table.
float grade_curve(float* c, uint at, float v)
{
    if (isnan(v))
        return v;
    float x = log2(abs(v) / MID_GRAY);
    float x0 = c[at];
    float per_stop = c[at + 1];
    float f = (x - x0) * per_stop;
    float last = float(GRADE_CURVE_ENTRIES - 1);
    float y;
    if (f <= 0.0)
    {
        float slope = c[at + 2];
        y = c[at + 4];
        // A flat end holds even zero light's infinite distance below it.
        if (slope != 0.0)
            y += slope * (x - x0);
    }
    else if (f >= last)
    {
        float slope = c[at + 3];
        y = c[at + 3 + GRADE_CURVE_ENTRIES];
        if (slope != 0.0)
            y += slope * (f - last) / per_stop;
    }
    else
    {
        uint i = uint(f);
        y = lerp(c[at + 4 + i], c[at + 5 + i], f - float(i));
    }
    float graded = MID_GRAY * exp2(y);
    return v < 0.0 ? -graded : graded;
}

// The calibration pattern's patch: a centered square half the image height across.
bool in_patch(uint2 p)
{
    float2 d = abs(float2(p) + 0.5 - 0.5 * float2(root.width, root.height));
    return all(d < 0.25 * float(root.height));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    TonemapConstants* k = root.constants;
    // The source is changed in place, so read and written through one view.
    bool in_place = k.distortion == 0 && root.source_store.index != IMAGE_NONE;
    float3 c;
    if (k.debug == DEBUG_PATTERN)
    {
        c = float3(in_patch(id.xy) ? k.pattern_patch : k.pattern_surround);
        if (k.encoding == ENCODING_SDR)
            c = saturate(c);
    }
    else
    {
        ViewConstants* view = root.view;
        ExposureState* cur = view.exposure + view.exposure_slot;
        ExposureState* next = view.exposure + (view.exposure_slot ^ 1);
        float scale = exposure_from_ev100(next.adapted_ev100) / cur.pre_exposure;
        float2 size = float2(root.width, root.height);
        float2 texel = 1.0 / size;
        float2 uv_g = (float2(id.xy) + 0.5) * texel;
        float2 uv_r = uv_g;
        float2 uv_b = uv_g;
        Texture2D<float4> source = root.source.get<Texture2D<float4>>();
        float3 radiance;
        if (k.distortion != 0)
        {
            float2 c = 0.5 * size;
            float2 g = lens_forward(k, float2(id.xy) + 0.5, c, 0.5 * length(size));
            uv_g = g * texel;
            uv_r = (c + (g - c) * (1.0 + k.chromatic_aberration)) * texel;
            uv_b = (c + (g - c) * (1.0 - k.chromatic_aberration)) * texel;
            SamplerState linear = root.linear.get();
            radiance = float3(source.SampleLevel(linear, uv_r, 0.0).r,
                              source.SampleLevel(linear, uv_g, 0.0).g,
                              source.SampleLevel(linear, uv_b, 0.0).b);
        }
        else if (in_place)
            radiance = root.source_store.get()[id.xy].rgb;
        else
            radiance = source.Load(int3(id.xy, 0)).rgb;
        float3 exposed = radiance * scale;
        float3 glared = exposed;
        if (root.glare.index != IMAGE_NONE)
        {
            Texture2D<float4> chain = root.glare.get<Texture2D<float4>>();
            SamplerState linear = root.linear.get();
            float3 bands = tent(chain, linear, uv_g, texel, 0.0);
            if (k.chromatic_aberration != 0.0)
                bands = float3(tent(chain, linear, uv_r, texel, 0.0).r, bands.g,
                               tent(chain, linear, uv_b, texel, 0.0).b);
            // What the glare pass took from the radiance this gather reads.
            float3 spread = k.distortion != 0 ? glare_extract_at(source, uv_g, scale)
                                              : glare_extract(radiance, scale);
            if (k.chromatic_aberration != 0.0)
                spread = float3(glare_extract_at(source, uv_r, scale).r, spread.g,
                                glare_extract_at(source, uv_b, scale).b);
            glared = exposed - (1.0 - root.glare_weights[0].xyz) * spread + bands;
        }
        float local = 1.0;
        if (root.local_grid != nullptr)
            local = local_exposure(k, uv_g * size, radiance, cur.pre_exposure);
        glared *= local;
        float3 balanced = glared;
        if (k.white_balance != 0)
        {
            float4* m = root.white_balance;
            balanced = float3(dot(m[0].xyz, glared), dot(m[1].xyz, glared), dot(m[2].xyz, glared));
        }
        float3 graded = k.grade_scale * float3(dot(k.grade_r.xyz, balanced),
                                               dot(k.grade_g.xyz, balanced),
                                               dot(k.grade_b.xyz, balanced));
        if (root.grade_curves != nullptr)
        {
            float* g = root.grade_curves;
            graded = float3(grade_curve(g, 0, graded.r),
                            grade_curve(g, GRADE_CURVE_FLOATS, graded.g),
                            grade_curve(g, 2 * GRADE_CURVE_FLOATS, graded.b));
        }
        if (k.debug == DEBUG_EXPOSURE_HEATMAP)
        {
            float3 rec709 = heatmap(luminance_rec2020(exposed) * local);
            c = display_from(rec709, PRIMARIES_REC709, k.encoding);
        }
        else if (k.debug == DEBUG_LINEAR)
        {
            c = display_from_rec2020(graded, k.encoding);
            if (k.encoding == ENCODING_SDR)
                c = saturate(c);
        }
        else
            c = gt7_display_linear(graded, k.curve, k.encoding);
    }
    root.target_store.store(id.xy, float4(c, 1.0));
    if (in_place)
        root.source_store.get()[id.xy] = float4(c, 1.0);
    if (root.field.index != IMAGE_NONE && all((id.xy & 1) == 0))
        write_field(k, id.xy >> 1, float2(root.width, root.height));
}

// The `display_linear` hook's source as a copy of `main`'s target, for a lens-distorted view
// whose gather read that image.
[shader("compute")]
[numthreads(8, 8, 1)]
void copy_hook_source(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= uint2(root.width, root.height)))
        return;
    float4 c = root.target.get<Texture2D<float4>>().Load(int3(id.xy, 0));
    root.source_store.store(id.xy, c);
}
