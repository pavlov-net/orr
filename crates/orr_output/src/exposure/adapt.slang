// Turns the meter's histogram and the scene's sky statistics into this render's exposure and
// white point: reads the exposure slot the view's last render wrote, writes the next one, the white
// balance matrix, local exposure's pivot and the telemetry, and clears the histogram for the
// next frame.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_color.chromaticity;
import orr_color.luminance;
import orr_color.primaries;
import orr_scene.view;
import orr_output.exposure;

static const uint MODE_MANUAL = 0;
static const uint MODE_AUTO = 1;

// ExposureState::initialized. A camera cut starts the state over, unset, before the frame is
// lit. An unset state holds the exposure the view is lit with as its adapted exposure, so
// the view is shown at its pre-exposure. A view's first frame with something to meter sets
// the exposure by taking the target, and from then on it adapts.
static const uint STATE_UNSET = 0;
static const uint STATE_SET = 1;
// The white point's range: correlated color temperature and distance from the locus.
static const float CCT_MIN = 2500.0;
static const float CCT_MAX = 7000.0;
static const float DUV_LIMIT = 0.05;
// Stops above the mean light a denoiser leaves in a black sky from which light there counts as the
// scene's: what it leaves spreads over a few stops about its mean.
static const float LEFT_STOPS = 4.0;

struct AdaptParams
{
    uint mode;
    float manual_ev100;
    uint physiological;
    // 1 on the frame the view starts over on under auto exposure: with light to meter, the
    // pre-exposure steps to the exposure it sets.
    uint step;
    // Histogram range: EV100 at the bottom of bin 0 and EV per bin.
    float ev_min;
    float bin_ev;
    // Percentiles of the metered weight the mean is taken over.
    float filter_low;
    float filter_high;
    // Exposure EV100 window.
    float clamp_min;
    float clamp_max;
    float speed_brighten;
    float speed_darken;
    float exponential_ev;
    // Reference weights: histogram 1 and the others 0 meter the histogram alone.
    float weight_histogram;
    float weight_dome;
    float weight_directional;
    // The long-term stage, with `physiological`.
    float long_speed_brighten;
    float long_speed_darken;
    float bound_brighten;
    float bound_darken;
    // Auto white balance, with `white_balance`: its speed (per second), the D65 light added
    // to the mix (cd/m2) and the reference weights.
    uint white_balance;
    float white_speed;
    float virtual_light_nits;
    float white_histogram;
    float white_dome;
    float white_directional;
    // The pre-exposure to step to, 0 to keep the last.
    float pre_exposure;
    uint _pad0;
}

// What adapt read and wrote for one render, read back by the CPU.
struct ExposureTelemetryGpu
{
    float adapted_ev100;
    float target_ev100;
    float long_term_ev100;
    // The histogram mean, scene EV100; valid when `metered` is 1.
    float metered_ev100;
    float2 white_point_xy;
    float2 white_target_xy;
    // The pre-exposure of the first render lit with it.
    float pre_exposure;
    uint metered;
    // `ExposureState::initialized` as this render left it.
    uint state;
    // 1 where auto exposure had nothing to meter.
    uint dark;
    SkyStats sky;
}

struct Root
{
    AdaptParams* params;
    // COMPENSATION_ENTRIES stops spread over the histogram's range.
    float* compensation;
    uint* histogram;
    ViewConstants* view;
    // Null without a scene.
    SkyStats* sky;
    ExposureTelemetryGpu* telemetry;
    // Rows of the white balance matrix on linear Rec.2020, which tonemap applies.
    float4* white_balance;
    // Local exposure's pivot: the histogram mean EV100, and 1 once one was metered; held while
    // the histogram is empty. Null without local exposure.
    float2* local_pivot;
}
ORR_ROOT(Root);


// The 64-bit sum whose low word is at `low`.
float wide(uint* low)
{
    return float(*(low + 1)) * 4294967296.0 + float(*low);
}

float compensation(AdaptParams* p, float ev100)
{
    float range = p.bin_ev * float(HISTOGRAM_BINS);
    float t = saturate((ev100 - p.ev_min) / range) * float(COMPENSATION_ENTRIES - 1);
    uint i = min(uint(t), COMPENSATION_ENTRIES - 2);
    float* lut = root.compensation + i;
    return lerp(*lut, *(lut + 1), t - float(i));
}

// The exposure EV100 that keys a scene metered at `metered_ev100`, inside the window.
float keyed(AdaptParams* p, float metered_ev100)
{
    float ev = keyed_ev100(metered_ev100, compensation(p, metered_ev100));
    return clamp(ev, p.clamp_min, p.clamp_max);
}

// The histogram between the filter percentiles.
struct Metered
{
    // The mean EV100.
    float ev100;
    // The mean luminance, and the luminance-weighted mean chromaticity when the meter summed
    // it.
    float luminance;
    float2 xy;
}

// The meter's sums of one bin.
struct Bin
{
    float weight;
    float offset;
    float2 xy;
}

// The histogram, read by a lane for each bin.
static groupshared Bin bins[HISTOGRAM_BINS];

// The sums at `words`, which are cleared for the next frame.
Bin take_bin(uint* words)
{
    Bin bin = { float(*words), wide(words + 1), float2(wide(words + 3), wide(words + 5)) };
    for (uint w = 0; w < HISTOGRAM_WORDS; w++)
        *(words + w) = 0;
    return bin;
}

// Takes bin `b`, with the light in a black sky where that isn't below `sky_ev100`.
Bin metered_bin(AdaptParams* p, uint b, float sky_ev100)
{
    Bin bin = take_bin(root.histogram + HISTOGRAM_WORDS * b);
    Bin sky = take_bin(root.histogram + HISTOGRAM_WORDS * (HISTOGRAM_BINS + b));
    if (p.ev_min + float(b) * p.bin_ev >= sky_ev100)
    {
        bin.weight += sky.weight;
        bin.offset += sky.offset;
        bin.xy += sky.xy;
    }
    return bin;
}

// The EV100 from which light in a black sky counts, no higher than the top bin, which holds all light
// above the range.
float black_sky_ev100(AdaptParams* p)
{
    uint* left = root.histogram + HISTOGRAM_LEFT;
    if (*left == 0)
        return p.ev_min;
    float mean = wide(left + 1) / (float(*left) * BIN_OFFSET_STEPS);
    return p.ev_min + min(mean * p.bin_ev + LEFT_STOPS, float(HISTOGRAM_BINS - 1) * p.bin_ev);
}

// False when the histogram is empty.
bool histogram_mean(AdaptParams* p, out Metered m)
{
    m.ev100 = 0.0;
    m.luminance = 0.0;
    m.xy = D65_XY;
    float total = 0.0;
    for (uint b = 0; b < HISTOGRAM_BINS; b++)
        total += bins[b].weight;
    if (total == 0.0)
        return false;
    float low = p.filter_low * total;
    float high = p.filter_high * total;
    float below = 0.0;
    float sum = 0.0;
    float weight = 0.0;
    float3 yxy = 0.0;
    for (uint b = 0; b < HISTOGRAM_BINS; b++)
    {
        Bin bin = bins[b];
        float count = bin.weight;
        if (count == 0.0)
            continue;
        float w = min(below + count, high) - max(below, low);
        below += count;
        if (w <= 0.0)
            continue;
        float ev = p.ev_min + (float(b) + (bin.offset / count + 0.5) / BIN_OFFSET_STEPS) * p.bin_ev;
        sum += w * ev;
        weight += w;
        float2 xy = bin.xy / (count * CHROMA_STEPS);
        yxy += w * luminance_from_ev100(ev) * float3(xy, 1.0);
    }
    if (weight <= 0.0)
        return false;
    m.ev100 = sum / weight;
    m.luminance = yxy.z / weight;
    m.xy = yxy.xy / yxy.z;
    return true;
}

// The histogram mean mixed with the sky references, as EV100.
float reference_mix(AdaptParams* p, float metered, SkyStats sky)
{
    float sum = p.weight_histogram * metered;
    float weight = p.weight_histogram;
    if (p.weight_dome > 0.0 && sky.dome_luminance > 0.0)
    {
        sum += p.weight_dome * ev100_from_luminance(sky.dome_luminance);
        weight += p.weight_dome;
    }
    float illuminance = luminance_rec2020(sky.directional.rgb);
    if (p.weight_directional > 0.0 && illuminance > 0.0)
    {
        sum += p.weight_directional * ev100_from_luminance(MID_GRAY * illuminance / PI);
        weight += p.weight_directional;
    }
    return weight > 0.0 ? sum / weight : metered;
}

// `xy` moved onto the nearest point inside the white point's range, by CCT and Duv.
float2 white_in_range(float2 xy)
{
    float cct = cct_from_xy(xy);
    float duv = duv_from_xy(xy, cct);
    float c = clamp(cct, CCT_MIN, CCT_MAX);
    float d = clamp(duv, -DUV_LIMIT, DUV_LIMIT);
    return c == cct && d == duv ? xy : xy_from_cct_duv(c, d);
}

// The scene's white point: the histogram and the sky references averaged in Yxy, weighted by
// luminance times their weights, with the virtual D65 light at its own luminance.
float2 white_target(AdaptParams* p, Metered m, SkyStats sky)
{
    float3 sum = p.virtual_light_nits * float3(D65_XY, 1.0);
    sum += p.white_histogram * m.luminance * float3(m.xy, 1.0);
    if (sky.dome_luminance > 0.0)
        sum += p.white_dome * sky.dome_luminance * float3(sky.dome_xy, 1.0);
    float3 e = mul(REC2020_TO_XYZ, sky.directional.rgb);
    if (e.y > 0.0)
        sum += p.white_directional * MID_GRAY * e.y / PI * float3(xy_from_xyz(e), 1.0);
    if (!(sum.z > 0.0))
        return D65_XY;
    return white_in_range(sum.xy / sum.z);
}

[shader("compute")]
[numthreads(HISTOGRAM_BINS, 1, 1)]
void main(uint lane: SV_GroupIndex)
{
    AdaptParams* p = root.params;
    bins[lane] = metered_bin(p, lane, black_sky_ev100(p));
    AllMemoryBarrierWithGroupSync();
    if (lane != 0)
        return;
    for (uint w = 0; w < 3; w++)
        *(root.histogram + HISTOGRAM_LEFT + w) = 0;
    ViewConstants* view = root.view;
    ExposureState cur = *(view.exposure + view.exposure_newest);
    float dt = view.delta_time;
    SkyStats sky;
    sky.dome_luminance = 0.0;
    sky.dome_xy = D65_XY;
    sky._pad = 0.0;
    sky.directional = float4(0.0);
    if (root.sky != nullptr)
        sky = *root.sky;

    bool white = p.white_balance != 0;
    Metered m = { 0.0, 0.0, D65_XY };
    bool histogram = false;
    if (p.mode == MODE_AUTO || white || root.local_pivot != nullptr)
        histogram = histogram_mean(p, m);
    if (histogram && root.local_pivot != nullptr)
        *root.local_pivot = float2(m.ev100, 1.0);
    bool metered = p.mode == MODE_AUTO && histogram;
    float metered_ev100 = m.ev100;

    ExposureState next = cur;
    next.prev_pre_exposure = cur.pre_exposure;
    bool snap = cur.initialized == STATE_UNSET;
    if (p.mode == MODE_MANUAL)
    {
        next.adapted_ev100 = p.manual_ev100;
        next.target_ev100 = p.manual_ev100;
        next.long_term_ev100 = p.manual_ev100;
        next.initialized = STATE_SET;
    }
    else if (metered)
    {
        float long_target = keyed(p, reference_mix(p, metered_ev100, sky));
        float long_term = long_target;
        float target = long_target;
        if (p.physiological != 0)
        {
            if (!snap)
                long_term = adapt_ev100(cur.long_term_ev100, long_target, p.long_speed_brighten,
                                        p.long_speed_darken, p.exponential_ev, dt);
            target = clamp(keyed(p, metered_ev100), long_term - p.bound_darken,
                           long_term + p.bound_brighten);
        }
        float adapted = target;
        if (!snap)
            adapted = adapt_ev100(cur.adapted_ev100, target, p.speed_brighten, p.speed_darken,
                                  p.exponential_ev, dt);
        next.adapted_ev100 = clamp(adapted, p.clamp_min, p.clamp_max);
        next.target_ev100 = clamp(target, p.clamp_min, p.clamp_max);
        next.long_term_ev100 = long_term;
        next.initialized = STATE_SET;
    }
    // With nothing to meter the exposure holds.

    // The pre-exposure keeps still while the view adapts. Ray reconstruction neither rescales its
    // history nor takes the pre-exposure, so one that followed the adapted exposure would show
    // old light in the wrong unit for as long as it moved. The CPU chooses its rare steps, on which
    // that history drops. The histories orr keeps rescale by `pre_exposure / prev_pre_exposure`.
    if (p.pre_exposure > 0.0)
        next.pre_exposure = p.pre_exposure;
    else if (p.step != 0 && metered)
        next.pre_exposure = exposure_from_ev100(next.target_ev100);
    // Light that comes back shows too bright until the view adapts, which is no reason for a denoiser
    // to filter it as a brighter picture.
    next.level = f32tof16(exposure_from_ev100(max(next.adapted_ev100, next.target_ev100)) / next.pre_exposure);

    // White point: (0, 0) is unset and snaps at the next frame with light.
    bool white_set = cur.white_point_xy.y > 0.0;
    float2 white_target_xy = white && white_set ? cur.white_point_xy : D65_XY;
    if (!white)
        next.white_point_xy = D65_XY;
    else if (histogram)
    {
        white_target_xy = white_target(p, m, sky);
        next.white_point_xy = snap || !white_set
            ? white_target_xy
            : xy_from_uv_1960(lerp(uv_1960_from_xy(cur.white_point_xy), uv_1960_from_xy(white_target_xy),
                              1.0 - exp(-p.white_speed * dt)));
    }
    bool balanced = next.white_point_xy.y > 0.0;
    float3x3 balance = balanced ? cat16_rec2020(next.white_point_xy, D65_XY)
                                : float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    for (uint r = 0; r < 3; r++)
        *(root.white_balance + r) = float4(balance[r], 0.0);
    *(view.exposure + view.exposure_next) = next;

    ExposureTelemetryGpu t;
    t.adapted_ev100 = next.adapted_ev100;
    t.target_ev100 = next.target_ev100;
    t.long_term_ev100 = next.long_term_ev100;
    t.metered_ev100 = metered_ev100;
    t.white_point_xy = balanced ? next.white_point_xy : D65_XY;
    t.white_target_xy = white_target_xy;
    t.pre_exposure = next.pre_exposure;
    t.metered = metered ? 1 : 0;
    t.state = next.initialized;
    t.dark = p.mode == MODE_AUTO && !metered ? 1 : 0;
    t.sky = sky;
    *root.telemetry = t;
}
