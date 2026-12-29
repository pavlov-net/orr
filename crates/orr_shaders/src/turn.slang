/// The path of a point of a turning body: a constant turn about a pivot which itself moves in a
/// straight line. Time is in frames from the frame shown, negative before it. Lengths are in any one
/// unit, such as the point's own view depth.
module turn;

import orr_shaders.math;
import orr_shaders.packing;

/// How a point of a turning body moves.
public struct Turn
{
    float3 rate;  ///< the axis times the radians turned per frame, right-handed; 0 for no turn
    float3 arm;   ///< from the axis to the point, at right angles to `rate`
    float3 drift; ///< what the pivot moves per frame
}

/// `v` turned by the rotation vector `rate * time`.
public float3 turned_by(float3 v, float3 rate, float time)
{
    float speed = length(rate);
    if (speed == 0.0)
        return v;
    float3 n = rate / speed;
    float s, c;
    sincos(speed * time, s, c);
    float3 along = n * dot(n, v);
    return along + (v - along) * c + cross(n, v) * s;
}

/// Where the point is at `time`, from where it is now.
public float3 turn_offset(Turn t, float time)
{
    return t.drift * time + turned_by(t.arm, t.rate, time) - t.arm;
}

/// Where the body's point that is at `at` at `time` is now, for the body whose point `x` moves by `t`.
public float3 turn_source(Turn t, float3 x, float3 at, float time)
{
    float3 pivot = x - t.arm;
    return pivot + turned_by(at - pivot - t.drift * time, t.rate, -time);
}

/// The rotation vector of `m`, a rotation times any scale above 0: its axis times its angle, at most
/// a half turn.
public float3 rotation_vector(float3x3 m)
{
    // The quaternion's components, times 4 and the scale, from the largest of the four.
    float3 d = float3(m[0][0], m[1][1], m[2][2]);
    float3 odd = float3(m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]);
    float3 even = float3(m[2][1] + m[1][2], m[0][2] + m[2][0], m[1][0] + m[0][1]);
    float scale = length(m[0]);
    float4 q;
    if (d.x + d.y + d.z > 0.0)
        q = float4(odd, d.x + d.y + d.z + scale);
    else if (d.x >= max(d.y, d.z))
        q = float4(scale + d.x - d.y - d.z, even.z, even.y, odd.x);
    else if (d.y >= d.z)
        q = float4(even.z, scale + d.y - d.x - d.z, even.x, odd.y);
    else
        q = float4(even.y, even.x, scale + d.z - d.x - d.y, odd.z);
    if (q.w < 0.0)
        q = -q;
    float l = length(q.xyz);
    return l > 0.0 ? q.xyz * (2.0 * atan2(l, q.w) / l) : float3(0.0);
}

// `v`'s part at right angles to unit `n`, divided by the complex number `k`, whose argument turns
// about `n`.
float3 divided(float3 v, float3 n, float2 k)
{
    v -= n * dot(n, v);
    return (v * k.x - cross(n, v) * k.y) / dot(k, k);
}

// The turn of a point that moved by `step` over the last frame, on `arm`.
Turn turn_on(float3 arm, float3 step, float3 rate)
{
    Turn t;
    t.rate = rate;
    t.arm = arm;
    t.drift = step + turned_by(arm, rate, -1.0) - arm;
    return t;
}

/// The turn by `rate` of a point that moved by `step` over the last frame and by `before` over the one
/// before it, which took `ratio` times as long. The pivot is the point of the body that did not
/// accelerate.
public Turn turn_through(float3 step, float3 before, float3 rate, float ratio)
{
    // In the plane of the turn, with r the arm as a complex number, a the angle and u the drift:
    // step = (1 - e^-ia) r + u, before = (e^-ia - e^-i(1 + ratio)a) r + ratio u.
    float a = length(rate);
    float h = sin(0.5 * a);
    float g = 2.0 * sin(0.5 * ratio * a) / ratio;
    float s, c;
    sincos((1.0 + 0.5 * ratio) * a, s, c);
    float2 k = float2(2.0 * h * h - g * s, sin(a) - g * c);
    return turn_on(divided(step - before / ratio, rate / a, k), step, rate);
}

/// The turn by `rate` of a point that moved by `step` over the last frame about an axis that only
/// slides along itself.
public Turn turn_about_axis(float3 step, float3 rate)
{
    float a = length(rate);
    float h = sin(0.5 * a);
    return turn_on(divided(step, rate / a, float2(2.0 * h * h, sin(a))), step, rate);
}

/// The turn by `rate` of the point at `from_pivot` from the body's pivot, which moved by `drift` over
/// the last frame.
public Turn turn_about_pivot(float3 from_pivot, float3 drift, float3 rate)
{
    Turn t;
    t.rate = rate;
    t.arm = from_pivot - rate * (dot(rate, from_pivot) / dot(rate, rate));
    t.drift = drift;
    return t;
}

/// A turn as eight halves; one whose `rate` is 0 is all zero.
public uint4 pack_turn(Turn t)
{
    uint2 rate = uint2(pack_half2x16(t.rate.xy), pack_half(t.rate.z));
    // On the axis as it unpacks.
    float3 stored = float3(unpack_half2x16(rate.x), unpack_half(rate.y));
    if (all(stored == 0.0))
        return uint4(0);
    float3 u, v;
    orthonormal_basis(normalize(stored), u, v);
    return uint4(rate.x, rate.y | (pack_half(dot(t.arm, u)) << 16),
                 pack_half2x16(float2(dot(t.arm, v), t.drift.x)), pack_half2x16(t.drift.yz));
}

/// Whether the packed turn `p` turns.
public bool turns(uint4 p)
{
    return (p.x & 0x7fff7fff) != 0 || (p.y & 0x7fff) != 0;
}

/// The inverse of `pack_turn`, for a turn that `turns`.
public Turn unpack_turn(uint4 p)
{
    float2 yz = unpack_half2x16(p.y);
    float2 zw = unpack_half2x16(p.z);
    Turn t;
    t.rate = float3(unpack_half2x16(p.x), yz.x);
    float3 u, v;
    orthonormal_basis(normalize(t.rate), u, v);
    t.arm = yz.y * u + zw.x * v;
    t.drift = float3(zw.y, unpack_half2x16(p.w));
    return t;
}
