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
    int2 cell = int2(floor(p));
    float2 f = p - floor(p);
    float2 w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    float2 dw = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    float2 a = gradient(cell);
    float2 b = gradient(cell + int2(1, 0));
    float2 c = gradient(cell + int2(0, 1));
    float2 d = gradient(cell + int2(1, 1));
    float va = dot(a, f);
    float vb = dot(b, f - float2(1.0, 0.0));
    float vc = dot(c, f - float2(0.0, 1.0));
    float vd = dot(d, f - float2(1.0, 1.0));
    float k = va - vb - vc + vd;
    float2 slope = a + w.x * (b - a) + w.y * (c - a) + w.x * w.y * (a - b - c + d);
    slope += dw * (w.yx * k + float2(vb, vc) - va);
    return float3(va + w.x * (vb - va) + w.y * (vc - va) + w.x * w.y * k, slope);
}

// How much of what is `wide` m wide shows with what is finer than `step` m gone.
float kept(float wide, float step)
{
    return 1.0 - smoothstep(0.2, 0.45, step / wide);
}

// m: the mountains at `p`. Each finer octave is weaker where the ones before it are steep, as on
// slopes that water has worn.
float mountains(float2 p, float step)
{
    float2 q = p / WIDEST;
    q += 0.18 * float2(noise(1.9 * q + 7.3).x, noise(1.9 * q - 3.1).x);
    float wide = WIDEST;
    float weight = 1.0;
    float2 slope = float2(0.0);
    float sum = 0.0;
    for (uint i = 0; i < 12; i++)
    {
        float keep = kept(wide, step);
        if (keep == 0.0)
            break;
        float3 n = noise(q);
        slope += n.yz;
        sum += keep * weight * n.x / (1.0 + 1.6 * dot(slope, slope));
        weight *= 0.52;
        wide *= 0.5;
        q = 2.0 * float2(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y) + 5.7;
    }
    return RISE * sum;
}

// m: the land's surface at `p`: mountains whose rock stands in bands, each a cliff over a slope.
public float mountain_surface(float2 p, float step)
{
    float h = mountains(p, step);
    // Bands bend and end as beds of rock do.
    float bend = 22.0 * noise(p / 310.0).x + 5.0 * noise(p / 71.0).x;
    float mask = saturate(1.8 * noise(p / 640.0 + 11.3).x + 0.45) * smoothstep(5.0, 60.0, h);
    float at = (h + bend) / BAND;
    float within = at - floor(at);
    float cliff = smoothstep(0.52, 0.78, within);
    return h + 0.75 * mask * BAND * (0.35 * within + 0.65 * cliff - within);
}
