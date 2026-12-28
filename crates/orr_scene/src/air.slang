/// The air over a scene: the wind at a place, which everything that moves in it reads.
module air;

import orr_shaders.abi;

/// Waves in a scene's gusts.
[Host] public static const uint GUST_WAVES = 4;

/// A wave of the gusts.
public struct GustGpu
{
    float2 across; ///< rad per m along x and z
    float phase;   ///< rad: at the origin
    float swing;   ///< how far it swells and slackens the wind, as a share of it
}

/// The air at one time, about the origin of the space it is read in.
public struct AirGpu
{
    GustGpu gusts[GUST_WAVES]; ///< which swell and slacken the wind
    float2* field;             ///< the wind by place, as `velocity`, cell rows along x; null: `velocity` everywhere
    float2 velocity;           ///< the wind without a field, m/s along world x and z, 10 m above the ground
    float2 corner;             ///< the field's least x and z
    uint2 size;                ///< the field's cells along x and z
    float2 drifts;             ///< s since each of the gusts' two drifts over the field set out
    float cell;                ///< m: the edge of a cell of the field
    float second;              ///< the second drift's share of the gusts, the first's being the rest
    /// s by which what reads it trails the gusts, as a critically damped spring that by itself swings
    /// at 1 / `lag` rad/s and that they push; 0: it takes them as they come.
    float lag;
    uint _pad0;                ///< padding
}

// The wind of the field of `air` at `p`, x and z: between the centers of four cells, and past the
// outermost centers as at them.
float2 field_at(AirGpu* air, float2 p)
{
    uint2 last = air.size - 1;
    float2 at = clamp((p - air.corner) / air.cell - 0.5, float2(0.0), float2(last));
    uint2 lo = uint2(at);
    uint2 hi = min(lo + 1, last);
    float2 t = at - float2(lo);
    uint2 rows = uint2(lo.y, hi.y) * air.size.x;
    float2 near = lerp(air.field[rows.x + lo.x], air.field[rows.x + hi.x], t.x);
    float2 far = lerp(air.field[rows.y + lo.x], air.field[rows.y + hi.x], t.x);
    return lerp(near, far, t.y);
}

// How far the gusts of `air`, carried along at its `velocity`, swell the wind at `p`, x and z, as a
// share of it, where `wind` carries them past.
float swell_at(AirGpu* air, float2 p, float2 wind)
{
    float swell = 0.0;
    [ForceUnroll]
    for (uint i = 0; i < GUST_WAVES; i++)
    {
        GustGpu gust = air.gusts[i];
        float phase = dot(gust.across, p) + gust.phase;
        // The spring's answer to a wave of `r / lag` rad/s, 1 / (1 + ir)^2.
        float r = dot(gust.across, wind) * air.lag;
        float share = 1.0 / (1.0 + r * r);
        swell += gust.swing * share * share * ((1.0 - r * r) * sin(phase) + 2.0 * r * cos(phase));
    }
    return swell;
}

/// The velocity of `air` over `p`, m/s along world x and z, 10 m above the ground.
public float2 air_at(AirGpu* air, float3 p)
{
    if (air.field == nullptr)
        return air.velocity * (1.0 + swell_at(air, p.xz, air.velocity));
    float2 wind = field_at(air, p.xz);
    // m/s by which a drift's gusts get ahead of the pattern `velocity` carries, as though this wind had
    // blown since the drift set out.
    float2 ahead = wind - air.velocity;
    float first = swell_at(air, p.xz - ahead * air.drifts.x, wind);
    float second = swell_at(air, p.xz - ahead * air.drifts.y, wind);
    return wind * (1.0 + lerp(first, second, air.second));
}

/// How far `air` at `p` bends a plant that wind of `half_bent` m/s bends half as far as any does:
/// downwind along world x and z, 0 to 1 long. Air pushes with the square of its speed, and a plant
/// gives way less the farther it is bent.
public float2 air_bend(AirGpu* air, float3 p, float half_bent)
{
    float2 wind = air_at(air, p);
    return wind * (length(wind) / (dot(wind, wind) + half_bent * half_bent));
}
