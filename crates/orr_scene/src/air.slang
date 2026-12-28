/// The air over a scene: the wind at a place, which everything that moves in it reads.
module air;

import orr_shaders.abi;
import orr_shaders.math;

/// Waves in a scene's gusts.
[Host] public static const uint GUST_WAVES = 4;
/// s: `AirGpu.clock` starts over after this long.
[Host] public static const float AIR_CYCLE = 1000.0;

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
    float2* field;             ///< the wind by place, m/s along world x and z, cell rows along x; null: `velocity` everywhere
    float2 velocity;           ///< the wind without a field, m/s along world x and z
    float2 corner;             ///< the field's least x and z
    uint2 size;                ///< the field's cells along x and z
    float cell;                ///< m: the edge of a cell of the field
    float clock;               ///< the time, 0 to 1 over `AIR_CYCLE`
}

/// The velocity of `air` at `p`, m/s along world x and z.
public float2 air_at(AirGpu* air, float3 p)
{
    float2 wind = air.velocity;
    if (air.field != nullptr)
    {
        // Between the centers of four cells, and past the outermost centers as at them.
        uint2 last = air.size - 1;
        float2 at = clamp((p.xz - air.corner) / air.cell - 0.5, float2(0.0), float2(last));
        uint2 lo = uint2(at);
        uint2 hi = min(lo + 1, last);
        float2 t = at - float2(lo);
        uint2 rows = uint2(lo.y, hi.y) * air.size.x;
        float2 near = lerp(air.field[rows.x + lo.x], air.field[rows.x + hi.x], t.x);
        float2 far = lerp(air.field[rows.y + lo.x], air.field[rows.y + hi.x], t.x);
        wind = lerp(near, far, t.y);
    }
    float swell = 1.0;
    [ForceUnroll]
    for (uint i = 0; i < GUST_WAVES; i++)
        swell += air.gusts[i].swing * sin(dot(air.gusts[i].across, p.xz) + air.gusts[i].phase);
    return wind * swell;
}

/// How far `air` at `p` bends a plant that wind of `half_bent` m/s bends half as far as any does:
/// downwind along world x and z, 0 to 1 long. Air pushes with the square of its speed, and a plant
/// gives way less the farther it is bent.
public float2 air_bend(AirGpu* air, float3 p, float half_bent)
{
    float2 wind = air_at(air, p);
    return wind * (length(wind) / (dot(wind, wind) + half_bent * half_bent));
}

/// A swing there and back in about `period` s, -1 to 1 at the time of `air`, `phase` rad ahead. The
/// period is a whole number of swings in `AIR_CYCLE`, so none jumps as the clock starts over.
public float air_swing(AirGpu* air, float period, float phase)
{
    float swings = max(round(AIR_CYCLE / period), 1.0);
    return sin(TWO_PI * (swings * air.clock) + phase);
}
