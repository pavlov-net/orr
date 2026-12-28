/// The air over a scene: the wind at a place, which everything that moves in it reads.
module air;

import orr_shaders.abi;

/// How far, in radians, the wind of a field has carried the gusts at a place past where
/// `AirGpu.velocity` has, per wave, for each of the two drifts that take turns.
public struct GustLeadsGpu
{
    float4 first;  ///< for the first drift
    float4 second; ///< for the second
}

/// The air at one time, about the origin of the space it is read in. Its gusts are four waves, one to
/// a component.
public struct AirGpu
{
    float4 across_x;     ///< rad per m along x
    float4 across_z;     ///< rad per m along z
    float4 phase;        ///< rad: at the origin
    float4 swing;        ///< how far each swells and slackens the wind, as a share of it
    float4 second;       ///< the second drift's share of each, the first's being the rest
    float2* field;       ///< the wind by place, as `velocity`, cell rows along x; null: `velocity` everywhere
    GustLeadsGpu* leads; ///< per cell; null: `velocity` alone has carried the gusts
    float2 velocity;     ///< the wind without a field, m/s along world x and z, 10 m above the ground
    float2 corner;       ///< the least x and z of the cells of `field` and `leads`
    uint2 size;          ///< cells along x and z
    float cell;          ///< m: the edge of a cell
    uint _pad0;          ///< padding
}

// The four cells of `air` whose centers `p`, x and z, lies between, and how much of each it takes. Past
// the outermost centers it is as at them.
struct Around
{
    uint4 cells;
    float4 shares;

    __init(AirGpu* air, float2 p)
    {
        uint2 last = air.size - 1;
        float2 at = clamp((p - air.corner) / air.cell - 0.5, float2(0.0), float2(last));
        uint2 lo = uint2(at);
        uint2 hi = min(lo + 1, last);
        float2 t = at - float2(lo);
        uint2 rows = uint2(lo.y, hi.y) * air.size.x;
        cells = uint4(rows.x + lo.x, rows.x + hi.x, rows.y + lo.x, rows.y + hi.x);
        shares = float4((1.0 - t.y) * float2(1.0 - t.x, t.x), t.y * float2(1.0 - t.x, t.x));
    }
}

/// How far the wind of its field has carried the gusts of `air` ahead at `p`, x and z.
public GustLeadsGpu leads_at(AirGpu* air, float2 p)
{
    GustLeadsGpu found = GustLeadsGpu();
    if (air.leads == nullptr)
        return found;
    Around around = Around(air, p);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
    {
        GustLeadsGpu cell = air.leads[around.cells[i]];
        found.first += around.shares[i] * cell.first;
        found.second += around.shares[i] * cell.second;
    }
    return found;
}

/// The wind of `air` at `p`, x and z, without its gusts.
public float2 mean_wind(AirGpu* air, float2 p)
{
    if (air.field == nullptr)
        return air.velocity;
    Around around = Around(air, p);
    float2 wind = float2(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
        wind += around.shares[i] * air.field[around.cells[i]];
    return wind;
}

// Waves at `phase` as what trails them by `lag` s feels them, which go by at `rate` rad/s: the answer
// of a critically damped spring to each, 1 / (1 + i rate lag)^2.
float4 trailed_waves(float4 phase, float4 rate, float lag)
{
    if (lag == 0.0)
        return sin(phase);
    float4 r = rate * lag;
    float4 share = 1.0 / (1.0 + r * r);
    return share * share * ((1.0 - r * r) * sin(phase) + 2.0 * r * cos(phase));
}

/// The velocity of `air` over `p`, m/s along world x and z, 10 m above the ground, for what trails its
/// gusts by `lag` s: as a critically damped spring that by itself swings at 1 / `lag` rad/s and that
/// they push.
public float2 air_at(AirGpu* air, float3 p, float lag = 0.0)
{
    float2 wind = mean_wind(air, p.xz);
    float4 phase = air.phase + p.x * air.across_x + p.z * air.across_z;
    float4 rate = wind.x * air.across_x + wind.y * air.across_z;
    GustLeadsGpu leads = leads_at(air, p.xz);
    float4 waves = trailed_waves(phase - leads.first, rate, lag);
    if (air.leads != nullptr)
        waves = lerp(waves, trailed_waves(phase - leads.second, rate, lag), air.second);
    return wind * (1.0 + dot(air.swing, waves));
}

/// How far `air` at `p` bends a plant that wind of `half_bent` m/s bends half as far as any does and
/// that trails the gusts by `lag` s: downwind along world x and z, 0 to 1 long. Air pushes with the
/// square of its speed, and a plant gives way less the farther it is bent.
public float2 air_bend(AirGpu* air, float3 p, float half_bent, float lag = 0.0)
{
    float2 wind = air_at(air, p, lag);
    return wind * (length(wind) / (dot(wind, wind) + half_bent * half_bent));
}
