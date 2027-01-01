/// Constants, normalization, bases, quaternions, $3 \times 4$ affine transforms and the Hilbert
/// curve.
///
/// Quaternions are float4(x, y, z, w) with w the real part and rotate by $q v q^*$. A float3x4
/// is a row-major affine transform: its rows are $[R \mid t]$, so `mul(m, float4(p, 1))` applies
/// it.
module math;

/// Pi and its multiples, reciprocals and kin.
public static const float PI = 3.14159265358979323846;
public static const float TWO_PI = 6.28318530717958647692;      ///< $2\pi$
public static const float INV_PI = 0.31830988618379067154;      ///< $1/\pi$
public static const float INV_TWO_PI = 0.15915494309189533577;  ///< $1/(2\pi)$
public static const float INV_FOUR_PI = 0.07957747154594766788; ///< $1/(4\pi)$
/// $1/\sqrt{2\pi}$, the standard normal density's peak
public static const float INV_SQRT_TWO_PI = 0.39894228040143267794;
/// $\pi(3 - \sqrt{5})$ radians, the golden angle
public static const float GOLDEN_ANGLE = 2.39996322972865332;
/// The smallest normal f32. A device may flush a smaller magnitude to 0.
public static const float F32_MIN_NORMAL = 1.17549435e-38;
/// The offset per meter of render-space magnitude that clears f32 rounding: 4 to 8 ulps.
public static const float F32_PRECISION = 1.0 / 1048576.0;

/// The offset a ray leaves a hit by to clear f32 rounding of a point whose coordinates came from
/// values up to `scale` m: $2^{-16}$ of it, 128 to 256 ulps, the margin Wächter and Binder (2019)
/// give the hit point's rounding.
public float ray_clearance(float scale)
{
    return scale / 65536.0;
}

/// `a + b` as its rounded sum, with what the rounding dropped in `e` (Knuth's two-sum), so the
/// pair holds the sum exactly; `precise` keeps the compiler from reassociating the steps.
float3 two_sum(float3 a, float3 b, out float3 e)
{
    precise float3 s = a + b;
    precise float3 v = s - a;
    precise float3 d = (a - (s - v)) + (b - v);
    e = d;
    return s;
}

/// Translation `t`, relative to an anchor at `anchor_offset` in a cell `cells` cells (each
/// $2^{\mathit{cell\_log2}}\,\mathrm{m}$ on an edge) from the cell holding `offset`, made relative
/// to `offset`. The terms cancel where `t` lies near `offset` however far the anchor is: summed
/// exactly and rounded once, the result rounds at its own magnitude.
public float3 rebased(float3 t, int3 cells, uint cell_log2, float3 anchor_offset, float3 offset)
{
    float3 e0, e1, e2;
    float3 s = two_sum(float3(cells << cell_log2), t, e0);
    s = two_sum(s, anchor_offset, e1);
    s = two_sum(s, -offset, e2);
    return s + ((e0 + e1) + e2);
}

/// Standard normal CDF approximation from Abramowitz and Stegun 26.2.17.
public float standard_normal_cdf(float x)
{
    float t = 1.0 / (1.0 + 0.2316419 * abs(x));
    float tail = INV_SQRT_TWO_PI * exp(-0.5 * x * x) * t *
        (0.31938153 + t * (-0.35656378 + t * (1.781478 + t * (-1.821256 + t * 1.3302744))));
    return x < 0.0 ? tail : 1.0 - tail;
}

/// `v` at unit length, or `fallback` when its length is zero, denormal or not finite.
public float3 safe_normalize(float3 v, float3 fallback = float3(0, 0, 1))
{
    float len2 = dot(v, v);
    return len2 >= F32_MIN_NORMAL && !isinf(len2) ? v * rsqrt(len2) : fallback;
}

/// Unit `v` and its length `len`, through a square root for the length and a reciprocal one for
/// the direction rather than three divides by the length. A zero `v` gives length 0 and no
/// finite direction, as `v / length(v)` does.
public float3 unit_and_length(float3 v, out float len)
{
    float len2 = dot(v, v);
    len = sqrt(len2);
    return v * rsqrt(len2);
}

/// The largest component of `v`.
[ForwardDifferentiable]
public float max_component(float3 v)
{
    return max(v.x, max(v.y, v.z));
}

/// The largest component of `v`.
public uint max_component(uint3 v)
{
    return max(v.x, max(v.y, v.z));
}

/// Tangent `t` and bitangent `b` with (t, b, n) orthonormal and right-handed, for unit `n`.
/// Continuous everywhere except where n.z changes sign.
public void orthonormal_basis(float3 n, out float3 t, out float3 b)
{
    float s = n.z >= 0.0 ? 1.0 : -1.0;
    float a = -1.0 / (s + n.z);
    float c = n.x * n.y * a;
    t = float3(1.0 + s * n.x * n.x * a, s * c, -s * n.x);
    b = float3(c, s + n.y * n.y * a, -n.y);
}

/// A unit vector at right angles to the unit vector `e`.
public float3 perpendicular(float3 e)
{
    float3 t, b;
    orthonormal_basis(e, t, b);
    return t;
}

/// `v` in the frame (t, b, n), and back.
public float3 to_local(float3 v, float3 t, float3 b, float3 n)
{
    return float3(dot(v, t), dot(v, b), dot(v, n));
}

/// `v` from the frame (t, b, n), the inverse of `to_local`.
public float3 from_local(float3 v, float3 t, float3 b, float3 n)
{
    return v.x * t + v.y * b + v.z * n;
}

/// The rotation matrix of the unit quaternion `q`.
public float3x3 quat_to_matrix(float4 q)
{
    float x2 = q.x + q.x, y2 = q.y + q.y, z2 = q.z + q.z;
    float xx = q.x * x2, yy = q.y * y2, zz = q.z * z2;
    float xy = q.x * y2, xz = q.x * z2, yz = q.y * z2;
    float wx = q.w * x2, wy = q.w * y2, wz = q.w * z2;
    return float3x3(
        1.0 - yy - zz, xy - wz, xz + wy,
        xy + wz, 1.0 - xx - zz, yz - wx,
        xz - wy, yz + wx, 1.0 - xx - yy);
}

/// The affine transform with linear part `r` and translation `t`.
public float3x4 affine(float3x3 r, float3 t)
{
    return float3x4(float4(r[0], t.x), float4(r[1], t.y), float4(r[2], t.z));
}

/// The linear part of affine transform `m`.
public float3x3 affine_linear(float3x4 m)
{
    return float3x3(m[0].xyz, m[1].xyz, m[2].xyz);
}

/// The translation of affine transform `m`.
public float3 affine_translation(float3x4 m)
{
    return float3(m[0].w, m[1].w, m[2].w);
}

/// Point `p` through affine transform `m`.
public float3 transform_point(float3x4 m, float3 p)
{
    return mul(m, float4(p, 1.0));
}

/// Direction `v` through affine transform `m`, without its translation.
public float3 transform_vector(float3x4 m, float3 v)
{
    return mul(m, float4(v, 0.0));
}

/// The unit normal of a surface transformed by `m`, through the inverse transpose of its
/// linear part; correct under non-uniform scale and mirroring.
public float3 transform_normal(float3x4 m, float3 n)
{
    return unit_direction(mul(normal_matrix(affine_linear(m)), n));
}

/// a applied after b.
public float3x4 affine_mul(float3x4 a, float3x4 b)
{
    float3x3 r = mul(affine_linear(a), affine_linear(b));
    return affine(r, transform_point(a, affine_translation(b)));
}

/// The inverse of a non-singular $3 \times 3$ matrix, taken at unit size: the determinant of a
/// matrix of small entries underflows long before the matrix stops inverting.
public float3x3 linear_inverse(float3x3 m)
{
    float k = unit_factor(m);
    float3x3 n = m * k;
    float3x3 c = cofactors(n);
    return transpose(c) * (1.0 / dot(n[0], c[0])) * k;
}

/// The power of two that takes the largest entry of `v` to between 1 and 4. It is exact and stays
/// normal at both ends of the float range, where the entry's reciprocal is subnormal and shaders
/// may flush it to 0.
public float unit_factor(float3 v)
{
    uint exponent = asuint(max_component(abs(v))) & 0x7f800000u;
    return asfloat(0x7f000000u - min(exponent, 0x7e800000u));
}

/// `unit_factor` of the largest entry of `m`.
public float unit_factor(float3x3 m)
{
    return unit_factor(max(abs(m[0]), max(abs(m[1]), abs(m[2]))));
}

/// `l` turned by the rotation that takes the unit vector `from` the shortest way to `to`, which
/// isn't its opposite.
[TreatAsDifferentiable]
public float3 turned(float3 l, float3 from, float3 to)
{
    float3 half_way = from + to;
    return l - dot(l, half_way) / (1.0 + dot(from, to)) * half_way + 2.0 * dot(l, from) * to;
}

/// The direction of `v` at any size, where `safe_normalize` takes a small one for zero, and
/// `fallback` where `v` is 0 or not finite.
public float3 unit_direction(float3 v, float3 fallback = float3(0, 0, 1))
{
    return safe_normalize(v * unit_factor(v), fallback);
}

/// The length of `v`, whose square may not fit a float.
public float unit_length(float3 v)
{
    float k = unit_factor(v);
    return length(v * k) / k;
}

/// A bound on the most `m` stretches a length, its largest singular value, tight when its columns
/// are orthogonal: Gershgorin's on $m^T m$, at most $3^{1/4}$ above it. The longest column falls
/// short of it under shear.
public float largest_scale(float3x3 m)
{
    float k = unit_factor(m);
    float3x3 n = m * k;
    float3x3 a = mul(transpose(n), n);
    return sqrt(max_component(abs(a[0]) + abs(a[1]) + abs(a[2]))) / k;
}

/// A radius scale that keeps a sphere inside its preimage's bound: a sphere of radius $r$ times
/// this around the image of a point lies in the image of the ball of radius $r$ around it. At most
/// the smallest singular value $\sigma_3 = \lvert \det \rvert / (\sigma_1 \sigma_2)$,
/// $\sigma_1 \sigma_2$ being the cofactors' largest singular value, which `largest_scale` bounds;
/// exact where the columns are orthogonal, a rotation and a scale along the axes.
public float sphere_scale(float3x3 m)
{
    float k = unit_factor(m);
    float3x3 n = m * k;
    float3x3 c = cofactors(n);
    float l = largest_scale(c);
    return l > 0.0 ? abs(dot(n[0], c[0])) / l / k : 0.0;
}

/// The cofactor matrix: the inverse transpose times the determinant.
float3x3 cofactors(float3x3 m)
{
    return float3x3(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
}

/// `m` at unit size, for directions and handedness: the products of a matrix of small entries
/// underflow, and those of large ones overflow, long before the matrix stops inverting.
public float3x3 unit_linear(float3x3 m)
{
    return m * unit_factor(m);
}

/// -1 where `m` mirrors, else 1.
public float linear_mirror(float3x3 m)
{
    float3x3 n = unit_linear(m);
    return dot(n[0], cross(n[1], n[2])) < 0.0 ? -1.0 : 1.0;
}

/// The inverse transpose of `m` up to a positive scale, which takes a normal through it, mirrored
/// or not.
public float3x3 normal_matrix(float3x3 m)
{
    return cofactors(unit_linear(m)) * linear_mirror(m);
}

// Skilling's step at `bit`: inverts the lower bits of `first` where `other` has it, else exchanges
// the two's lower bits.
void hilbert_step(inout uint first, inout uint other, uint bit)
{
    uint lower = bit - 1;
    uint t = (first ^ other) & lower;
    if ((other & bit) != 0)
        first ^= lower;
    else
    {
        first ^= t;
        other ^= t;
    }
}

// The low 10 bits of `v`, three apart.
uint three_apart(uint v)
{
    v &= 0x3ff;
    v = (v | v << 16) & 0x030000ff;
    v = (v | v << 8) & 0x0300f00f;
    v = (v | v << 4) & 0x030c30c3;
    return (v | v << 2) & 0x09249249;
}

/// The index of `cell` along a Hilbert curve through a cube of $2^{20}$ cells a side: 30 bits a
/// word, the high ones first. Cells next to each other on the curve share a face, so a list in the
/// curve's order keeps neighbors in space together. (J. Skilling, "Programming the Hilbert curve",
/// 2004.)
public uint2 hilbert_index(uint3 cell)
{
    static const uint TOP = 1u << 19;
    uint3 x = cell;
    for (uint bit = TOP; bit > 1; bit >>= 1)
    {
        if ((x.x & bit) != 0)
            x.x ^= bit - 1;
        hilbert_step(x.x, x.y, bit);
        hilbert_step(x.x, x.z, bit);
    }
    x.y ^= x.x;
    x.z ^= x.y;
    uint t = 0;
    for (uint bit = TOP; bit > 1; bit >>= 1)
    {
        if ((x.z & bit) != 0)
            t ^= bit - 1;
    }
    x ^= t;
    uint3 high = x >> 10;
    return uint2(
        three_apart(high.x) << 2 | three_apart(high.y) << 1 | three_apart(high.z),
        three_apart(x.x) << 2 | three_apart(x.y) << 1 | three_apart(x.z));
}

/// The first `extent` texels of `image`, filtered bilinearly at `at`, in texels from their corner.
public float4 load_bilinear(Texture2D<float4> image, uint2 extent, float2 at)
{
    at -= 0.5;
    float2 corner = floor(at);
    float2 w = at - corner;
    float4 sum = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < 4; ++i)
    {
        float2 o = float2(i & 1, i >> 1);
        float2 share = lerp(1.0 - w, w, o);
        int2 texel = clamp(int2(corner + o), 0, int2(extent) - 1);
        sum += image.Load(int3(texel, 0)) * (share.x * share.y);
    }
    return sum;
}
