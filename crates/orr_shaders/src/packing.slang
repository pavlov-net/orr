/// Packed encodings: octahedral normals, unorm/snorm/half words, packed float color, cluster
/// grid positions and instance rotations. Encoders and decoders are pure functions and
/// compile for the CPU target.
///
/// Quantizers follow Vulkan's conversion rules: unorm is
/// $\operatorname{round}(\operatorname{clamp}(x, 0, 1) \times \mathit{max})$, snorm is
/// $\operatorname{round}(\operatorname{clamp}(x, -1, 1) \times \mathit{max})$ and decodes as
/// $\max(q / \mathit{max}, -1)$.
module packing;

import orr_shaders.math;

// Octahedral normals.
//
// The unit sphere folds onto the square [-1, 1]^2: x and y are divided by |x| + |y| + |z|,
// and the lower hemisphere (z < 0) is folded over the diagonals. The snorm forms quantize that
// square, so 0 and +-1 are codes and the axes round-trip exactly.

float oct_sign(float v)
{
    return v >= 0.0 ? 1.0 : -1.0;
}

/// The point of the square for unit `n`.
public float2 oct_wrap(float3 n)
{
    float l = abs(n.x) + abs(n.y) + abs(n.z);
    float x = n.x / l, y = n.y / l;
    if (n.z < 0.0)
        return float2((1.0 - abs(y)) * oct_sign(x), (1.0 - abs(x)) * oct_sign(y));
    return float2(x, y);
}

/// The unit vector of a point of the square.
public float3 oct_unwrap(float2 e)
{
    float x = e.x, y = e.y;
    float z = 1.0 - abs(x) - abs(y);
    if (z < 0.0)
    {
        float fx = (1.0 - abs(y)) * oct_sign(x);
        y = (1.0 - abs(x)) * oct_sign(y);
        x = fx;
    }
    float inv = 1.0 / sqrt(x * x + y * y + z * z);
    return float3(x * inv, y * inv, z * inv);
}

/// 2x16 snorm, x in the low half. Bit for bit `orr_pack::mesh::oct_encode` on the CPU.
public uint oct_encode_snorm16(float3 n)
{
    return pack_snorm2x16(oct_wrap(n));
}

/// Bit for bit `orr_pack::mesh::oct_decode` on the CPU.
public float3 oct_decode_snorm16(uint e)
{
    return oct_unwrap(unpack_snorm2x16(e));
}

/// A tangent and its bitangent sign: x snorm16 in bits 0-15, the sign in bit 16 (set for -1),
/// y snorm over 15 bits (max 16383) in bits 17-31. Bit for bit `orr_pack::mesh::oct_encode_tangent`
/// on the CPU.
public uint oct_encode_tangent(float3 t, float sign)
{
    int2 q = int2(round(clamp(oct_wrap(t), -1.0, 1.0) * float2(32767.0, 16383.0)));
    return (uint(q.x) & 0xFFFF) | (sign < 0.0 ? 1u << 16 : 0) | (uint(q.y) << 17);
}

/// `oct_encode_tangent` of +x with a bitangent sign of 1.
public static const uint OCT_TANGENT_X = 0x7FFF;

/// Xyz and the bitangent sign. Bit for bit `orr_pack::mesh::oct_decode_tangent` on the CPU.
public float4 oct_decode_tangent(uint e)
{
    int2 q = int2(int(e << 16) >> 16, int(e) >> 17);
    float3 t = oct_unwrap(max(float2(q) / float2(32767.0, 16383.0), -1.0));
    return float4(t, (e & (1u << 16)) != 0 ? -1.0 : 1.0);
}

/// 2x8 snorm in the low 16 bits, x in the low byte.
public uint oct_encode_snorm8(float3 n)
{
    int2 q = int2(round(clamp(oct_wrap(n), -1.0, 1.0) * 127.0));
    return (uint(q.x) & 0xFF) | ((uint(q.y) & 0xFF) << 8);
}

/// The inverse of `oct_encode_snorm8`.
public float3 oct_decode_snorm8(uint e)
{
    int2 q = int2(int(e << 24) >> 24, int(e << 16) >> 24);
    return oct_unwrap(max(float2(q) / 127.0, -1.0));
}

// Unorm, snorm and half words. The first component is in the low bits.

/// Two unorm16 values, x in the low 16 bits: each of `v` clamped to [0, 1] and rounded.
public uint pack_unorm2x16(float2 v)
{
    uint2 q = uint2(round(saturate(v) * 65535.0));
    return q.x | (q.y << 16);
}

/// The inverse of `pack_unorm2x16`.
public float2 unpack_unorm2x16(uint p)
{
    return float2(uint2(p & 0xFFFF, p >> 16)) / 65535.0;
}

/// Four unorm16 values, the first in the low half of `p.x`, each $q \times (1 / 65535)$: a product,
/// which rounds alike on every device where a division need not, and takes 65535 to exactly 1.
/// Bit for bit `orr_pack::mesh::unorm16` on the CPU.
public float4 unpack_unorm4x16(uint2 p)
{
    return float4(p.x & 0xFFFF, p.x >> 16, p.y & 0xFFFF, p.y >> 16) * (1.0 / 65535.0);
}

/// Four half floats, the first in the low half of `p.x`.
public uint2 pack_half4x16(float4 v)
{
    return uint2(pack_half2x16(v.xy), pack_half2x16(v.zw));
}

/// The inverse of `pack_half4x16`.
public float4 unpack_half4x16(uint2 p)
{
    return float4(unpack_half2x16(p.x), unpack_half2x16(p.y));
}

/// `pack_half4x16` of four ones.
public static const uint2 HALF4_ONE = uint2(0x3C003C00);

/// Two snorm16 values, x in the low 16 bits; `v` clamps to -1..1.
public uint pack_snorm2x16(float2 v)
{
    int2 q = int2(round(clamp(v, -1.0, 1.0) * 32767.0));
    return (uint(q.x) & 0xFFFF) | (uint(q.y) << 16);
}

/// The inverse of `pack_snorm2x16`.
public float2 unpack_snorm2x16(uint p)
{
    int2 q = int2(int(p << 16) >> 16, int(p) >> 16);
    return max(float2(q) / 32767.0, -1.0);
}

/// One byte in the low bits.
public uint pack_unorm8(float v)
{
    return uint(round(saturate(v) * 255.0));
}

/// The unorm8 value in the low byte of `p`.
public float unpack_unorm8(uint p)
{
    return float(p & 0xFF) / 255.0;
}

/// `v` as an snorm8 value in the low byte; `v` clamps to -1..1.
public uint pack_snorm8(float v)
{
    return uint(int(round(clamp(v, -1.0, 1.0) * 127.0))) & 0xFF;
}

/// The snorm8 value in the low byte of `p`.
public float unpack_snorm8(uint p)
{
    return max(float(int(p << 24) >> 24) / 127.0, -1.0);
}

/// Four unorm8 values, x in the low byte; `v` clamps to 0..1.
public uint pack_unorm4x8(float4 v)
{
    uint4 q = uint4(round(clamp(v, 0.0, 1.0) * 255.0));
    return q.x | (q.y << 8) | (q.z << 16) | (q.w << 24);
}

/// The inverse of `pack_unorm4x8`.
public float4 unpack_unorm4x8(uint p)
{
    return float4(uint4(p, p >> 8, p >> 16, p >> 24) & 0xFF) / 255.0;
}

/// The four snorm8 values of `p`, x in the low byte.
public float4 unpack_snorm4x8(uint p)
{
    int4 q = int4(int(p << 24), int(p << 16), int(p << 8), int(p)) >> 24;
    return max(float4(q) / 127.0, -1.0);
}

/// The top half of an f32, rounded to nearest with ties away from 0: the f32's sign and exponent
/// range and 8 significant bits, encoded and decoded by bit operations alone, so no device's
/// denormal mode changes it. A magnitude within half a step of the largest f32 becomes infinity.
public uint pack_top16(float v)
{
    return (asuint(v) + 0x8000) >> 16;
}

/// The f32 that `pack_top16` stored in the low 16 bits of `p`.
public float unpack_top16(uint p)
{
    return asfloat(p << 16);
}

/// IEEE half bits, rounded to nearest even with subnormal halves exact, as the host's
/// `half::f16::from_f32` writes them: magnitudes from 65520 up become infinity, and NaN a quiet
/// NaN with the f32's top payload bits. Integer operations alone, so no device's denormal mode
/// changes it.
public uint pack_half(float v)
{
    uint x = asuint(v);
    uint sign = (x >> 16) & 0x8000;
    uint a = x & 0x7FFFFFFF;
    // 2^16 and up: infinity, or NaN.
    if (a >= 0x47800000)
        return sign | 0x7C00 | (a > 0x7F800000 ? 0x200 | ((a >> 13) & 0x3FF) : 0);
    // 2^-14 and up: rebiased by 112, which a carry out of the significand takes to the next
    // exponent and from 65520 to infinity.
    if (a >= 0x38800000)
    {
        uint b = a - 0x38000000;
        return sign | ((b + 0xFFF + ((b >> 13) & 1)) >> 13);
    }
    // Under 2^-25, and 2^-25 itself, rounds to 0.
    uint e = a >> 23;
    if (e < 102)
        return sign;
    // In steps of 2^-24, the smallest subnormal half; a carry makes the smallest normal one.
    uint shift = 126 - e;
    uint m = (a & 0x7FFFFF) | 0x800000;
    return sign | ((m + (1u << (shift - 1)) - 1 + ((m >> shift) & 1)) >> shift);
}

/// The f32 of the half bits in the low 16 bits of `p`, exact: every half is a normal f32, 0 or
/// infinity, and NaN a quiet NaN with the half's payload, as the host's `half::f16::to_f32` reads
/// it. Integer operations alone, so no device's denormal mode changes it.
public float unpack_half(uint p)
{
    uint sign = (p & 0x8000) << 16;
    uint e = (p >> 10) & 0x1F;
    uint m = p & 0x3FF;
    if (e == 0x1F)
        return asfloat(sign | 0x7F800000 | (m != 0 ? 0x400000 | (m << 13) : 0));
    if (e != 0)
        return asfloat(sign | ((e + 112) << 23) | (m << 13));
    if (m == 0)
        return asfloat(sign);
    // A subnormal half, m x 2^-24: its top set bit becomes the f32's implicit one.
    uint top = firstbithigh(m);
    return asfloat(sign | ((top + 103) << 23) | ((m << (23 - top)) & 0x7FFFFF));
}

/// `v` as a half holds it: of the two halves around it the farther from 0 where `u` in [0, 1) and
/// how far `v` lies toward it sum to 1 or more, else the nearer. A uniform `u` keeps `v` on average,
/// and a `u` of 0.5 gives the nearest. A 16-bit float texel stores the result exactly, where a device
/// may round any other value either way. Magnitudes from 65504 up are left as they are.
public float quantize_half(float v, float u)
{
    uint x = asuint(v);
    uint sign = x & 0x80000000;
    uint a = x & 0x7FFFFFFF;
    if (a >= 0x477FE000)
        return v;
    // Under 2^-14 halves lie 2^-24 apart.
    if (a < 0x38800000)
        return asfloat(sign | asuint(floor(asfloat(a) * 16777216.0 + u) * (1.0 / 16777216.0)));
    return asfloat(sign | ((a + uint(u * 8192.0)) & ~0x1FFFu));
}

/// `quantize_half` per component.
public vector<float, N> quantize_half<let N : int>(vector<float, N> v, vector<float, N> u)
{
    vector<float, N> rounded;
    [ForceUnroll]
    for (int i = 0; i < N; ++i)
        rounded[i] = quantize_half(v[i], u[i]);
    return rounded;
}

/// `quantize_half` per component, with one `u` for all.
public vector<float, N> quantize_half<let N : int>(vector<float, N> v, float u)
{
    return quantize_half(v, vector<float, N>(u));
}

/// Two halves (`pack_half`), x in the low 16 bits.
public uint pack_half2x16(float2 v)
{
    return pack_half(v.x) | (pack_half(v.y) << 16);
}

/// The inverse of `pack_half2x16`.
public float2 unpack_half2x16(uint p)
{
    return float2(unpack_half(p), unpack_half(p >> 16));
}

// One instruction converts both halves: where two do, on 621.47, a path through a tinted window comes
// out with red and green swapped in a kernel specialized to its scene.

/// Two halves in a word, x in its low 16 bits, as the device converts them: some devices round them
/// toward 0, and one below the smallest normal half may become 0.
public uint as_halves(float2 v)
{
    return packHalf2x16(v);
}

/// The two halves in `w`, x in its low 16 bits, as the device converts them.
public float2 halves(uint w)
{
    return unpackHalf2x16ToFloat(w);
}

// Shared exponent packed float color (VK_FORMAT_E5B9G9R9_UFLOAT_PACK32). Unsigned: negative
// values and NaN store 0, values past the largest finite one store the largest finite one.

// 2^k for an exponent inside the normal f32 range.
float exp2i(int k)
{
    return asfloat(uint(k + 127) << 23);
}

// R in bits 0-8, G in 9-17, B in 18-26, the shared exponent (bias 15) in 27-31. Each channel goes
// up to its next step where `u` in [0, 1) and how far it lies toward it sum to 1 or more, in steps of
// the exponent that holds the brightest channel: the next one past `most` of its steps.
uint pack_rgb9e5(float3 c, float u, float most)
{
    const float MAX = 65408.0; // (2^9 - 1) / 2^9 x 2^16
    float3 rc = float3(
        c.r > 0.0 ? min(c.r, MAX) : 0.0,
        c.g > 0.0 ? min(c.g, MAX) : 0.0,
        c.b > 0.0 ? min(c.b, MAX) : 0.0);
    float m = max(rc.r, max(rc.g, rc.b));
    int floor_log2 = int(asuint(m) >> 23) - 127;
    int exp = max(-16, floor_log2) + 16;
    if (m * exp2i(24 - exp) > most)
        exp += 1;
    // A channel at exactly 511 steps plus a `u` just under 1 rounds to 512, so the step is compared
    // by its fraction.
    float3 x = rc * exp2i(24 - exp);
    uint3 q = uint3(floor(x)) + uint3(frac(x) + u >= 1.0);
    return q.r | (q.g << 9) | (q.b << 18) | (uint(exp) << 27);
}

/// The encoding of the Vulkan specification's shared-exponent conversion.
public uint pack_rgb9e5(float3 c)
{
    return pack_rgb9e5(c, 0.5, asfloat(0x43FFBFFF)); // the largest f32 below 511.5
}

/// `c` rounded at random by `u`, which a uniform `u` keeps on average: no `u` takes the brightest
/// channel to 512 steps, which 9 bits do not hold.
public uint pack_rgb9e5(float3 c, float u)
{
    return pack_rgb9e5(c, u, 511.0);
}

/// The inverse of `pack_rgb9e5`.
public float3 unpack_rgb9e5(uint p)
{
    float scale = exp2i(int(p >> 27) - 24);
    return float3(uint3(p, p >> 9, p >> 18) & 0x1FF) * scale;
}

// A signed vector in one word: x in bits 0-8, y in 9-17, z in 18-26, each 256 plus a multiple of
// 2^(e - 7) in -255 to 255, for the shared exponent e in 27-31 (bias 15), the largest component
// at least 128 of them where e > -15. A largest component past 255 x 2^9 clamps there; 0 is the
// zero vector. Each component goes up to its next step where `u` in [0, 1) and how far it lies
// toward it sum to 1 or more, in steps of the exponent that holds the largest: the next one past
// `most` of its steps.
uint pack_signed9e5(float3 v, float u, float most)
{
    float m = max(abs(v.x), max(abs(v.y), abs(v.z)));
    if (!(m > 0.0))
        return 0;
    int e = clamp(int(asuint(m) >> 23) - 127, -15, 16);
    if (m * exp2i(7 - e) > most && e < 16)
        e += 1;
    // A component at exactly 255 steps plus a `u` just under 1 rounds to 256, so the step is
    // compared by its fraction, which 1 - `u` holds exactly.
    float3 x = v * exp2i(7 - e);
    int3 q = int3(clamp(floor(x) + float3(frac(x) >= 1.0 - u), -255.0, 255.0)) + 256;
    return uint(q.x) | (uint(q.y) << 9) | (uint(q.z) << 18) | (uint(e + 15) << 27);
}

/// Each component to half its step, at most $2^{-8}$ of the largest.
public uint pack_signed9e5(float3 v)
{
    return pack_signed9e5(v, 0.5, asfloat(0x437F7FFF)); // the largest f32 below 255.5
}

/// `v` rounded at random by `u`, which a uniform `u` keeps on average: no `u` takes the largest
/// component to 256 steps, which 9 bits do not hold.
public uint pack_signed9e5(float3 v, float u)
{
    return pack_signed9e5(v, u, 255.0);
}

/// The inverse of `pack_signed9e5`.
public float3 unpack_signed9e5(uint p)
{
    int3 q = int3(uint3(p, p >> 9, p >> 18) & 0x1FF) - 256;
    return p == 0 ? float3(0.0) : float3(q) * exp2i(int(p >> 27) - 22);
}

/// R, G and B in bytes 0 to 2 under the shared exponent in byte 3, bias 128 (Ward's RGBE): a
/// color of any magnitude a float holds, each channel to half its largest channel's 8-bit step.
/// Colors below $2^{-118}$ are 0; negative and NaN channels are 0.
public uint pack_rgbe(float3 c)
{
    float3 rc = float3(c.r > 0.0 ? c.r : 0.0, c.g > 0.0 ? c.g : 0.0, c.b > 0.0 ? c.b : 0.0);
    float m = max(rc.r, max(rc.g, rc.b));
    if (!(m >= exp2i(-118)))
        return 0;
    // m lies in [2^(e - 1), 2^e).
    int e = min(int(asuint(m) >> 23) - 126, 127);
    if (floor(m * exp2i(8 - e) + 0.5) >= 256.0 && e < 127)
        e += 1;
    uint3 q = uint3(min(floor(rc * exp2i(8 - e) + 0.5), 255.0));
    return q.r | (q.g << 8) | (q.b << 16) | (uint(e + 128) << 24);
}

/// The inverse of `pack_rgbe`.
public float3 unpack_rgbe(uint p)
{
    if ((p >> 24) == 0)
        return float3(0.0);
    return float3(uint3(p, p >> 8, p >> 16) & 0xFF) * exp2i(int(p >> 24) - 136);
}

// Cluster grid positions (orr_pack's resident mesh pages): a vertex is (anchor + local) x
// 2^k in mesh space, with anchor + local within 24 bits signed, so every value is exact.

/// The grid step $2^k$, $k =$ the mesh's position exponent.
public float grid_step(int k)
{
    return exp2i(k);
}

/// Bit for bit `orr_pack::mesh::PageView::position`.
public float3 grid_position(int3 anchor, uint3 local, float step)
{
    return float3(anchor + int3(local)) * step;
}

// Instance rotations, 32 bits (orr_pack instance records).
//
// Smallest three: bits 30-31 name the quaternion component of largest magnitude (x, y, z,
// w), stored non-negative and dropped; the other three in x, y, z, w order sit in bits
// 0-9, 10-19 and 20-29, each as c / ROTATION_STEP + 511, so code 511 is 0.
//
// Exact axis rotations (the record's INDEXED flag) store an index 0-23 instead:
// index = permutation x 4 + signs. Row i of the matrix has its one non-zero entry in column
// AXIS_PERMUTATIONS[permutation][i]; bit 0 of `signs` negates row 0, bit 1 row 1, and row
// 2's sign makes the determinant +1. Index 0 is the identity.

/// `orr_pack::instance::ROTATION_STEP`, the f32 nearest $1/\sqrt{2} / 511$.
static const float ROTATION_STEP = 0.0013837706064805388;

static const uint3 AXIS_PERMUTATIONS[6] = {
    uint3(0, 1, 2), uint3(0, 2, 1), uint3(1, 0, 2), uint3(1, 2, 0), uint3(2, 0, 1), uint3(2, 1, 0)
};
static const float AXIS_PARITY[6] = { 1.0, -1.0, -1.0, 1.0, 1.0, -1.0 };

/// The unit quaternion of a smallest-three code.
public float4 decode_rotation(uint r)
{
    float3 c = (float3(uint3(r, r >> 10, r >> 20) & 1023) - 511.0) * ROTATION_STEP;
    float w = sqrt(max(0.0, 1.0 - c.x * c.x - c.y * c.y - c.z * c.z));
    switch (r >> 30)
    {
    case 0:
        return float4(w, c.x, c.y, c.z);
    case 1:
        return float4(c.x, w, c.y, c.z);
    case 2:
        return float4(c.x, c.y, w, c.z);
    default:
        return float4(c.x, c.y, c.z, w);
    }
}

/// The matrix of exact axis rotation `index` (0-23).
float3x3 axis_rotation(uint index)
{
    uint3 perm = AXIS_PERMUTATIONS[index >> 2];
    float s0 = (index & 1) != 0 ? -1.0 : 1.0;
    float s1 = (index & 2) != 0 ? -1.0 : 1.0;
    float3 sign = float3(s0, s1, s0 * s1 * AXIS_PARITY[index >> 2]);
    float3x3 m = float3x3(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 3; i++)
        m[i][perm[i]] = sign[i];
    return m;
}

/// The rotation matrix of a record's rotation word.
public float3x3 instance_rotation(uint rot, bool exact_axis)
{
    return exact_axis ? axis_rotation(rot) : quat_to_matrix(decode_rotation(rot));
}
