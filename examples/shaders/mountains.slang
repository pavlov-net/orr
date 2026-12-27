// The mountains of the terrain example: their steep flanks break into bands of cliff.
module mountains;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;

/// Where the ground's origin lies among the mountains.
public struct Mountains
{
    int origin_x; ///< m
    int origin_y; ///< m
    int origin_z; ///< m
    uint _pad;    ///< zero
    uint64_t ground; ///< the `GroundGpu` of `orr_terrain.ground.layers` on it, for the site of its grass; 0 for none
}

// m: the widest mountains, and how high they rise.
static const float WIDEST = 2400.0;
static const float RISE = 520.0;
// m: from one band of cliff to the next.
static const float BAND = 46.0;

float2 gradient(int2 cell)
{
    uint h = pcg(uint(cell.x) ^ (uint(cell.y) * 0x9e3779b9u));
    float angle = float(h) * (2.0 * PI / 4294967296.0);
    return float2(cos(angle), sin(angle));
}

// Gradient noise at `p` in x, about -0.7 to 0.7, and its derivatives in y and z.
public float3 noise(float2 p)
{
    float3 bends;
    return noise(p, bends);
}

// The same, with its second derivatives: along x, along y and across.
float3 noise(float2 p, out float3 bends)
{
    int2 cell = int2(floor(p));
    float2 f = p - floor(p);
    float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float2 dw = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float2 ddw = 60.0 * f * (f * (2.0 * f - 3.0) + 1.0);
    float2 a = gradient(cell);
    float2 b = gradient(cell + int2(1, 0));
    float2 c = gradient(cell + int2(0, 1));
    float2 d = gradient(cell + int2(1, 1));
    float va = dot(a, f);
    float vb = dot(b, f - float2(1.0, 0.0));
    float vc = dot(c, f - float2(0.0, 1.0));
    float vd = dot(d, f - float2(1.0, 1.0));
    float k = va - vb - vc + vd;
    // How the value and its slope grow with `w`, along x and along y.
    float2 grows = w.yx * k + float2(vb, vc) - va;
    float2 along_x = b - a + w.y * (a - b - c + d);
    float2 along_y = c - a + w.x * (a - b - c + d);
    bends.xy = ddw * grows + 2.0 * dw * float2(along_x.x, along_y.y);
    bends.z = dw.x * along_x.y + dw.y * along_y.x + dw.x * dw.y * k;
    float2 slope = a + w.x * (b - a) + w.y * along_y + dw * grows;
    return float3(va + w.x * (vb - va) + w.y * (vc - va) + w.x * w.y * k, slope);
}

// How much of what is `wide` m wide shows with what is finer than `step` m gone.
float kept(float wide, float step)
{
    return 1.0 - smoothstep(0.2, 0.45, step / wide);
}

// The mountains at `p`: their height in m in x, and its slope in y and z. Each finer octave is weaker
// where the ones before it are steep, as on slopes that water has worn.
float3 mountains(float2 p, float step)
{
    float2 q = p / WIDEST;
    float3 bent_x = noise(1.9 * q + 7.3);
    float3 bent_y = noise(1.9 * q - 3.1);
    q += 0.18 * float2(bent_x.x, bent_y.x);
    // How `q` changes along each axis of `p`.
    float2 along_x = (float2(1.0, 0.0) + 0.18 * 1.9 * float2(bent_x.y, bent_y.y)) / WIDEST;
    float2 along_y = (float2(0.0, 1.0) + 0.18 * 1.9 * float2(bent_x.z, bent_y.z)) / WIDEST;
    float wide = WIDEST;
    float weight = 1.0;
    float2 slope = float2(0.0);
    // And `slope`.
    float2 slope_x = float2(0.0);
    float2 slope_y = float2(0.0);
    float3 sum = float3(0.0);
    for (uint i = 0; i < 12; i++)
    {
        float keep = kept(wide, step);
        if (keep == 0.0)
            break;
        float3 bends;
        float3 n = noise(q, bends);
        slope += n.yz;
        slope_x += float2(dot(bends.xz, along_x), dot(bends.zy, along_x));
        slope_y += float2(dot(bends.xz, along_y), dot(bends.zy, along_y));
        float worn = 1.0 / (1.0 + 1.6 * dot(slope, slope));
        float2 wears = -3.2 * worn * worn * float2(dot(slope, slope_x), dot(slope, slope_y));
        sum += keep * weight * float3(n.x * worn, worn * float2(dot(n.yz, along_x), dot(n.yz, along_y)) + n.x * wears);
        weight *= 0.52;
        wide *= 0.5;
        q = octave(q) + 5.7;
        along_x = octave(along_x);
        along_y = octave(along_y);
    }
    return RISE * sum;
}

// Where the next finer octave has `q`.
float2 octave(float2 q)
{
    return 2.0 * float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y);
}

// `smoothstep` in x, and its derivative by `x` in y.
float2 smooth_step(float lo, float hi, float x)
{
    float t = saturate((x - lo) / (hi - lo));
    return float2(t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / (hi - lo));
}

// The land's surface at `p`: mountains whose rock stands in bands, each a cliff over a slope. Its height
// in m in x, and its slope in y and z.
public float3 mountain_surface(float2 p, float step)
{
    float3 h = mountains(p, step);
    // Bands bend and end as beds of rock do.
    float3 at = h + 22.0 * scaled_noise(p, 310.0, 0.0) + 5.0 * scaled_noise(p, 71.0, 0.0);
    float3 ends = 1.8 * scaled_noise(p, 640.0, 11.3) + float3(0.45, 0.0, 0.0);
    ends = ends.x <= 0.0 ? float3(0.0) : ends.x >= 1.0 ? float3(1.0, 0.0, 0.0) : ends;
    float2 high = smooth_step(5.0, 60.0, h.x);
    float3 mask = float3(ends.x * high.x, ends.yz * high.x + ends.x * high.y * h.yz);
    at /= BAND;
    float within = at.x - floor(at.x);
    float2 cliff = smooth_step(0.52, 0.78, within);
    float off = 0.65 * (cliff.x - within);
    return h + 0.75 * BAND * float3(mask.x * off, mask.yz * off + mask.x * 0.65 * (cliff.y - 1.0) * at.yz);
}

// Noise at `p` with features about `wide` m wide, and its slope.
float3 scaled_noise(float2 p, float wide, float from)
{
    float3 n = noise(p / wide + from);
    return float3(n.x, n.yz / wide);
}
