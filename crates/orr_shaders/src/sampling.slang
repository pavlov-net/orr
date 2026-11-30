// Sample warps and their densities. Directions are in a local frame with the surface normal
// (or cone axis) along +z unless a function takes world-space geometry. Densities are per
// unit solid angle.
module sampling;

import orr_shaders.math;

// Concentric mapping of the unit square onto the unit disk (Shirley and Chiu 1997).
public float2 sample_disk_concentric(float2 u)
{
    float2 o = 2.0 * u - 1.0;
    if (o.x == 0.0 && o.y == 0.0)
        return float2(0.0);
    float r, theta;
    if (abs(o.x) > abs(o.y))
    {
        r = o.x;
        theta = (PI / 4.0) * (o.y / o.x);
    }
    else
    {
        r = o.y;
        theta = (PI / 2.0) - (PI / 4.0) * (o.x / o.y);
    }
    return r * float2(cos(theta), sin(theta));
}

public float3 sample_cosine_hemisphere(float2 u)
{
    float2 d = sample_disk_concentric(u);
    return float3(d, sqrt(max(0.0, 1.0 - dot(d, d))));
}

public float cosine_hemisphere_pdf(float cos_theta)
{
    return max(cos_theta, 0.0) * INV_PI;
}

public float3 sample_uniform_hemisphere(float2 u)
{
    float z = u.x;
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = TWO_PI * u.y;
    return float3(r * cos(phi), r * sin(phi), z);
}

public float3 sample_uniform_sphere(float2 u)
{
    float z = 1.0 - 2.0 * u.x;
    float r = sqrt(max(0.0, 1.0 - z * z));
    float phi = TWO_PI * u.y;
    return float3(r * cos(phi), r * sin(phi), z);
}

// Uniform over the cone around +z with half angle t, given `one_minus_cos` = 1 - cos(t), which
// stays accurate for small cones.
public float3 sample_cone(float2 u, float one_minus_cos)
{
    float one_minus_z = u.x * one_minus_cos;
    float r = sqrt(max(0.0, one_minus_z * (2.0 - one_minus_z)));
    float phi = TWO_PI * u.y;
    return float3(r * cos(phi), r * sin(phi), 1.0 - one_minus_z);
}

public float cone_pdf(float one_minus_cos)
{
    return 1.0 / (TWO_PI * one_minus_cos);
}

// The anisotropic GGX distribution of normals.
public float ggx_d(float3 m, float2 alpha)
{
    float3 s = float3(m.x / alpha.x, m.y / alpha.y, m.z);
    float d = dot(s, s);
    return m.z > 0.0 ? 1.0 / (PI * alpha.x * alpha.y * d * d) : 0.0;
}

// The factor k that shrinks the sampled cap of the bounded VNDF.
float ggx_bound(float3 v, float2 alpha)
{
    float a = saturate(min(alpha.x, alpha.y));
    float s = 1.0 + length(v.xy);
    float a2 = a * a, s2 = s * s;
    return (1.0 - a2) * s2 / (s2 + a2 * v.z * v.z);
}

// A reflected direction from GGX's visible normals as seen from unit `v`, sampled in a
// spherical cap bounded to skip most normals whose reflection falls below the horizon (Eto
// and Tokuyoshi 2023). Directions below the horizon still occur; callers discard them.
public float3 sample_ggx_vndf_bounded(float3 v, float2 alpha, float2 u)
{
    float3 v_std = normalize(float3(v.xy * alpha, v.z));
    float b = v.z > 0.0 ? ggx_bound(v, alpha) * v_std.z : v_std.z;
    float phi = TWO_PI * u.x;
    float z = (1.0 - u.y) * (1.0 + b) - b;
    float sin_theta = sqrt(saturate(1.0 - z * z));
    float3 m_std = float3(sin_theta * cos(phi), sin_theta * sin(phi), z) + v_std;
    float3 m = normalize(float3(m_std.xy * alpha, m_std.z));
    return 2.0 * dot(v, m) * m - v;
}

// The density of `sample_ggx_vndf_bounded` at a reflected direction `l` above the horizon.
public float ggx_vndf_bounded_pdf(float3 v, float3 l, float2 alpha)
{
    float3 m = normalize(v + l);
    float d = ggx_d(m, alpha);
    float2 av = alpha * v.xy;
    float len2 = dot(av, av);
    float t = sqrt(len2 + v.z * v.z);
    if (v.z >= 0.0)
        return d / (2.0 * (ggx_bound(v, alpha) * v.z + t));
    return d * (t - v.z) / (2.0 * len2);
}

// The weight of technique `a` against technique `b` by the balance heuristic (Veach 1997,
// section 9.2): its density over their sum. Next-event estimation weighs with its
// candidates' source density, which a resampled pick only approximates, and the balance
// heuristic's bound on variance holds for any pair of densities, where the power heuristic
// sharpens the error of that approximation.
public float mis_balance(float pdf_a, float pdf_b)
{
    if (!(pdf_a > 0.0))
        return 0.0;
    return pdf_a / (pdf_a + pdf_b);
}

// Share `share` in [0, 1] of a fixed-point CDF whose last value is 0xffffffff. A float holds
// 0xffffffff only as 2^32, past what a conversion to uint is defined for, so the largest value
// this gives is the largest float below it; a CDF's last position takes 0xffffffff itself.
public uint fixed_point_share(float share)
{
    return uint(min(round(share * 4294967295.0), 4294967040.0));
}

// The high 32 bits of `a` x `b`: a uniform `a` maps to [0, b) in proportion.
public uint mulhi(uint a, uint b)
{
    return uint((uint64_t(a) * uint64_t(b)) >> 32);
}

// The first of `count` non-decreasing cumulative sums from `cdf` above `target`, which lies
// below the last.
public uint upper_bound(float* cdf, uint count, float target)
{
    uint lo = 0;
    uint hi = count - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        if (cdf[mid] > target)
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// As above, over fixed-point sums.
public uint upper_bound(uint* cdf, uint count, uint target)
{
    uint lo = 0;
    uint hi = count - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        if (cdf[mid] > target)
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// As above, over the first `count` sums of the array `cdf`, which may be a struct field in GPU
// memory: Metal takes no address of an array element (`&cdf[0]`).
public uint upper_bound<let N : int>(__ref float cdf[N], uint count, float target)
{
    uint lo = 0;
    uint hi = count - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        if (cdf[mid] > target)
            hi = mid;
        else
            lo = mid + 1;
    }
    return lo;
}

// The slope frame uses the x axis as its reference until `abs(n.x) == 0.9`, where it
// switches to the y axis. Its local derivative follows the selected frame.
[ForwardDifferentiable]
public void facet_basis(float3 n, out float3 t, out float3 b)
{
    float3 axis = abs(n.x) < 0.9 ? float3(1.0, 0.0, 0.0) : float3(0.0, 1.0, 0.0);
    t = normalize(cross(axis, n));
    b = cross(n, t);
}

// The microfacet normal of slope `slope` about unit normal `n` (`facet_basis`).
[ForwardDifferentiable]
public float3 facet(float3 n, float2 slope)
{
    float3 t, b;
    facet_basis(n, t, b);
    return normalize(n - slope.x * t - slope.y * b);
}

// The directional derivative of `facet` at unit `n`, along `dn` perpendicular to `n`.
public float3 facet_change(float3 n, float2 slope, float3 dn, float2 dslope)
{
    return fwd_diff(facet)(diffPair(n, dn), diffPair(slope, dslope)).d;
}

// A slope of the GGX distribution of alpha 1, from two uniform numbers: a surface of alpha `a`
// scales it by `a`, which then has the density of that alpha's distribution of microfacet normals,
// GGX's D(m) cos(m) (`facet_density`).
public float2 unit_slope(float2 u)
{
    float r = sqrt(u.x / (1.0 - u.x));
    float phi = 2.0 * PI * u.y;
    return r * float2(cos(phi), sin(phi));
}
