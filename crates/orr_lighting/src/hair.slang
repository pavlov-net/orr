// The hair BSDF of Chiang et al. 2016 ("A Practical and Controllable Hair and Fur Model for
// Production Path Tracing"), which MaterialX's `chiang_hair_bsdf` states: a strand scatters light
// as a rough dielectric cylinder that absorbs inside, in four lobes. R reflects off the strand, TT
// passes through it, TRT reflects once inside, and the last takes what stays in longer. Each lobe
// is the product of three parts: how much of the light its paths carry, a longitudinal part, over
// the angle to the plane across the strand, and an azimuthal one, around the strand.
//
// `HairBsdf` is that BSDF at one point for one view, where the view's ray meets the strand off its
// middle by an angle that the normal there gives. The four lobes' parts each integrate to one over
// all directions, so a strand that absorbs nothing returns all of its light.
//
// It is the paper's model where MaterialX's shader code departs from it: the shader scales the
// value by 1 / pi and the last lobe by pi^2.
module hair;

import orr_shaders.math;
import orr_lighting.bsdf;
import orr_lighting.openpbr;
import orr_scene.material;

// The lobes: R, TT, TRT and the rest.
static const uint HAIR_LOBES = 4;
// sqrt(pi / 8), by which the paper scales the azimuthal roughness.
static const float SQRT_PI_8 = 0.62665707;

// I0(x) exp(-x), the modified Bessel function of the first kind of order 0, x >= 0: Abramowitz and
// Stegun 9.8.1 and 9.8.2, within 2e-7.
float bessel_i0e(float x)
{
    if (x < 3.75)
    {
        float t = x * x / (3.75 * 3.75);
        return exp(-x) * (1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813))))));
    }
    float t = 3.75 / x;
    return (0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377))))))))
        / sqrt(x);
}

// A lobe's longitudinal part, of variance `v`: the light it takes toward an angle whose sine and
// cosine are `i` from the view's `o`, over the cosine of the angle it is measured by.
public struct HairSlope
{
    float inv_v;
    float scale;     // 1 / (v (1 - exp(-2 / v)))
    float2 view;     // the sine and cosine of the view's angle, tilted by the strand's scales

    __init(float v, float2 view)
    {
        inv_v = 1.0 / v;
        scale = inv_v / (1.0 - exp(-2.0 * inv_v));
        this.view = view;
    }

    // The exponents of the paper's form, whose terms are each as large as 1 / v, taken together.
    float density(float2 i)
    {
        float s = i.x + view.x;
        float c = i.y - view.y;
        return scale * bessel_i0e(i.y * view.y * inv_v) * exp(-0.5 * (s * s + c * c) * inv_v);
    }

    // The sine of an angle drawn with that density.
    float draw(float2 u)
    {
        // 1 less the cosine of the drawn direction's angle to the mirrored view's.
        float d = -log(max(1.0 - u.x * (1.0 - exp(-2.0 * inv_v)), 1e-30)) / inv_v;
        d = clamp(d, 0.0, 2.0);
        return clamp((d - 1.0) * view.x + sqrt(d * (2.0 - d)) * cos(TWO_PI * u.y) * view.y, -1.0, 1.0);
    }
}

// A lobe's azimuthal part: a logistic density of scale `s` around `center`, over one turn.
public struct HairTurn
{
    float inv_s;
    float scale;     // 1 / s over the density's integral across the turn
    float center;    // rad from the normal, toward `HairBsdf.b`

    __init(float s, float center)
    {
        inv_s = 1.0 / s;
        float tail = exp(-PI * inv_s);
        scale = inv_s * (1.0 + tail) / (1.0 - tail);
        this.center = center;
    }

    float density(float phi)
    {
        float x = phi - center;
        x -= TWO_PI * round(x * INV_TWO_PI);
        float e = exp(-abs(x) * inv_s);
        return scale * e / ((1.0 + e) * (1.0 + e));
    }

    float draw(float u)
    {
        float tail = 1.0 / (1.0 + exp(PI * inv_s));
        float c = clamp(lerp(tail, 1.0 - tail, u), 1e-7, 0.9999999);
        return center + clamp(log(c / (1.0 - c)) / inv_s, -PI, PI);
    }
}

// Prepared at one point of a strand for one view (`hair_prepare`).
public struct HairBsdf : IBsdf
{
    float3 t;                           // along the strand, from its root to its tip
    float3 b;
    float3 n;                           // the strand's normal, toward the view
    HairSlope slopes[HAIR_LOBES];
    HairTurn turns[HAIR_LOBES - 1];     // the last lobe is even around the strand
    float3 albedos[HAIR_LOBES];
    float4 chances;

    // The lobes' densities toward `wi`.
    float4 densities(float3 wi)
    {
        float2 across = float2(dot(wi, n), dot(wi, b));
        float2 i = float2(dot(wi, t), length(across));
        float phi = i.y > 0.0 ? atan2(across.y, across.x) : 0.0;
        float4 d;
        [ForceUnroll]
        for (uint k = 0; k < HAIR_LOBES; k++)
        {
            float turn = INV_TWO_PI;
            if (k < HAIR_LOBES - 1)
                turn = turns[k].density(phi);
            d[k] = slopes[k].density(i) * turn;
        }
        return d;
    }

    public LobeAlbedo albedo()
    {
        LobeAlbedo a;
        a.diffuse = albedos[1] + albedos[2] + albedos[3];
        a.specular = albedos[0];
        a.transmission = float3(0.0);
        a.subsurface = float3(0.0);
        return a;
    }

    public float3 mean_albedo(BsdfParams p)
    {
        return albedos[0] + albedos[1] + albedos[2] + albedos[3];
    }

    public float3 emission_layer()
    {
        return float3(1.0);
    }

    public float3 facing()
    {
        return n;
    }

    // A lobe is as wide as the standard deviation of its longitudinal part.
    public float narrow_share(float spread)
    {
        float share = 0.0;
        [ForceUnroll]
        for (uint k = 0; k < HAIR_LOBES; k++)
        {
            if (spread * spread * slopes[k].inv_v > 1.0)
                share += chances[k];
        }
        return share;
    }

    public float3 diffuse_reflection()
    {
        return float3(0.0);
    }

    public float3 diffuse_transmission()
    {
        return float3(0.0);
    }

    public bool specular_only()
    {
        return !any(chances > 0.0);
    }

    public float density(float3 wi)
    {
        return dot(chances, densities(wi));
    }

    public float3 eval_and_pdf(float3 wi, out float pdf, out float3 diffuse)
    {
        float4 d = densities(wi);
        pdf = dot(chances, d);
        diffuse = float3(0.0);
        float3 f = float3(0.0);
        [ForceUnroll]
        for (uint k = 0; k < HAIR_LOBES; k++)
            f += albedos[k] * d[k];
        return f;
    }

    public BsdfDraw draw(float3 u)
    {
        BsdfDraw r = BsdfDraw();
        // The last lobe with a chance that starts at or below `u.x`, or the first with one.
        uint lobe = HAIR_LOBES;
        HairSlope slope = slopes[0];
        HairTurn turn = turns[0];
        float x = 0.0;
        float sum = 0.0;
        [ForceUnroll]
        for (uint k = 0; k < HAIR_LOBES; k++)
        {
            if (chances[k] > 0.0 && (lobe == HAIR_LOBES || u.x >= sum))
            {
                lobe = k;
                slope = slopes[k];
                if (k < HAIR_LOBES - 1)
                    turn = turns[k];
                x = saturate((u.x - sum) / chances[k]);
            }
            sum += chances[k];
        }
        if (lobe == HAIR_LOBES)
            return r;
        float along = slope.draw(u.yz);
        float phi = lobe < HAIR_LOBES - 1 ? turn.draw(x) : TWO_PI * x;
        float out = sqrt(max(1.0 - along * along, 0.0));
        r.drawn = true;
        r.wi = along * t + out * (cos(phi) * n + sin(phi) * b);
        r.lobe = LOBE_GLOSSY | (dot(r.wi, n) < 0.0 ? LOBE_TRANSMISSION : LOBE_REFLECTION);
        r.component = lobe;
        // A strand is round: rays side by side meet it at every angle.
        r.spread = 1.0;
        return r;
    }

    public BsdfSample drawn_sample(BsdfDraw d, float3 f, float pdf, float3 diffuse)
    {
        BsdfSample r = no_sample();
        if (!d.drawn || !(pdf > 0.0))
            return r;
        r.wi = d.wi;
        r.weight = f / pdf;
        r.pdf = pdf;
        r.lobe = d.lobe;
        r.component = d.component;
        r.spread = d.spread;
        return r;
    }
}

// The BSDF of a strand of hair `m` and color `color` where its normal is `n` and it runs along
// `t` from root to tip, seen from `view`.
public HairBsdf hair_prepare(HairGpu m, float3 color, float3 n, float3 t, float3 view)
{
    HairBsdf h;
    float3 depth = log(clamp(color, 0.001, 1.0));
    float3 absorption = m.absorption * depth * depth;
    h.n = n;
    float3 along = t - dot(t, h.n) * h.n;
    h.t = dot(along, along) > 1e-12 ? normalize(along) : perpendicular(h.n);
    h.b = cross(h.n, h.t);
    float2 across = float2(dot(view, h.n), dot(view, h.b));
    float2 o = float2(dot(view, h.t), length(across));
    // Where the view's ray meets the strand's round, from its middle: the sine and cosine of the
    // angle to the normal around the strand, outside and once refracted. It meets no side that
    // faces away, which a normal at the strand's edge may round to.
    float2 outside = across.x > 0.0 ? across.yx / o.y : float2(across.y < 0.0 ? -1.0 : 1.0, 0.0);
    float ior = m.ior;
    float sin_inside = clamp(outside.x * o.y / sqrt(max(ior * ior - o.x * o.x, 1e-12)), -1.0, 1.0);
    float cos_inside = sqrt(1.0 - sin_inside * sin_inside);
    float gamma_o = atan2(outside.x, outside.y);
    float gamma_t = asin(sin_inside);
    float sin_t = o.x / ior;
    float cos_t = sqrt(max(1.0 - sin_t * sin_t, 1e-12));

    // What passes one crossing of the strand, and what each lobe's paths carry.
    float3 passed = exp(-absorption * (2.0 * cos_inside / cos_t));
    float f = openpbr_fresnel(ior, o.y * outside.y);
    float3 back = passed * f;
    h.albedos[0] = m.tint_r * f;
    float3 lobe = (1.0 - f) * (1.0 - f) * passed;
    h.albedos[1] = m.tint_tt * lobe;
    lobe *= back;
    h.albedos[2] = m.tint_trt * lobe;
    h.albedos[3] = m.tint_trt * lobe * back / max(1.0 - back, 1e-6);

    float2 widths[3] = { m.roughness_r, m.roughness_tt, m.roughness_trt };
    [ForceUnroll]
    for (uint k = 0; k < HAIR_LOBES; k++)
    {
        // The scales tilt R by twice their angle, and TT and TRT the other way by one and four
        // times it.
        float tilt = k < 3 ? (2.0 - 3.0 * float(k)) * m.tilt : 0.0;
        float2 c = float2(cos(tilt), sin(tilt));
        float2 width = clamp(widths[min(k, 2)], 0.001, 1.0);
        h.slopes[k] = HairSlope(width.x, float2(o.x * c.x + o.y * c.y, abs(o.y * c.x - o.x * c.y)));
        if (k < 3)
            h.turns[k] = HairTurn(SQRT_PI_8 * width.y, float(k) * (2.0 * gamma_t + PI) - gamma_o);
        h.chances[k] = max_component(h.albedos[k]);
    }
    float sum = h.chances.x + h.chances.y + h.chances.z + h.chances.w;
    h.chances = sum >= F32_MIN_NORMAL ? h.chances / sum : float4(0.0);
    return h;
}
