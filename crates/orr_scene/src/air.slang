/// The air over a scene: the wind at a place, which everything that moves in it reads.
module air;

import orr_shaders.abi;

/// s by which trees trail the wind and its gusts, each a critically damped spring that by itself swings
/// at 1 / `TREES_LAG` rad/s and that they push.
[Host] public static const float TREES_LAG = 0.5;

/// What the wind of a field has done at a place.
public struct AirCellGpu
{
    /// How far, in radians, it has carried the gusts past where `AirGpu.velocity` has, per wave, for the
    /// first of the two drifts that take turns.
    float4 first;
    float4 second; ///< as `first`, for the second
    float2 behind; ///< the wind as trees there take it up, less the wind, both without gusts, m/s
    float2 change; ///< of the wind as trees take it up, m/s per s
}

/// The air at one time, about the origin of the space it is read in. Its gusts are four waves, one to
/// a component.
public struct AirGpu
{
    float4 across_x;     ///< rad per m along x
    float4 across_z;     ///< rad per m along z
    float4 phase;        ///< rad: at the origin
    float4 swing;        ///< how far each swells and slackens the wind, as a share of it
    float4 trees_swing;  ///< `swing` as trees take it up
    float4 second;       ///< the second drift's share of each, the first's being the rest
    float2* field;       ///< the wind by place, as `velocity`, cell rows along x; null: `velocity` everywhere
    AirCellGpu* cells;   ///< by place, cell rows along x; null: the wind has had no field of late
    float2 velocity;     ///< the wind without a field, m/s along world x and z, 10 m above the ground
    float2 behind;       ///< `velocity` as trees take it up, less `velocity`, m/s
    float2 change;       ///< of `velocity` as trees take it up, m/s per s
    float2 field_corner; ///< the least x and z of the cells of `field`
    float2 cells_corner; ///< the least x and z of `cells`
    uint2 field_size;    ///< the cells of `field` along x and z
    uint2 cells_size;    ///< `cells` along x and z
    float cell;          ///< m: the edge of a cell of either
    uint _pad0;          ///< padding
}

// The four cells whose centers `p`, x and z, lies between, and how much of each it takes, of `size`
// cells along x and z that lie from `corner` on, `cell` m to an edge. Past the outermost centers it is as
// at them.
struct Around
{
    uint4 cells;
    float4 shares;

    __init(float2 corner, uint2 size, float cell, float2 p)
    {
        uint2 last = size - 1;
        float2 at = clamp((p - corner) / cell - 0.5, float2(0.0), float2(last));
        uint2 lo = uint2(at);
        uint2 hi = min(lo + 1, last);
        float2 t = at - float2(lo);
        uint2 rows = uint2(lo.y, hi.y) * size.x;
        cells = uint4(rows.x + lo.x, rows.x + hi.x, rows.y + lo.x, rows.y + hi.x);
        shares = float4((1.0 - t.y) * float2(1.0 - t.x, t.x), t.y * float2(1.0 - t.x, t.x));
    }
}

/// What the wind has done at `p`, x and z: between the centers of cells, from one to the other.
public AirCellGpu air_cell(AirGpu* air, float2 p)
{
    AirCellGpu found = AirCellGpu();
    if (air.cells == nullptr)
    {
        found.behind = air.behind;
        found.change = air.change;
        return found;
    }
    Around around = Around(air.cells_corner, air.cells_size, air.cell, p);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
    {
        AirCellGpu cell = air.cells[around.cells[i]];
        found.first += around.shares[i] * cell.first;
        found.second += around.shares[i] * cell.second;
        found.behind += around.shares[i] * cell.behind;
        found.change += around.shares[i] * cell.change;
    }
    return found;
}

/// The wind of `air` at `p`, x and z, without its gusts.
public float2 mean_wind(AirGpu* air, float2 p)
{
    if (air.field == nullptr)
        return air.velocity;
    Around around = Around(air.field_corner, air.field_size, air.cell, p);
    float2 wind = float2(0.0);
    [ForceUnroll]
    for (uint i = 0; i < 4; i++)
        wind += around.shares[i] * air.field[around.cells[i]];
    return wind;
}

// Waves at `phase`, which go by at `rate` rad/s, or as `trees` feel them: the answer of the spring to
// each, 1 / (1 + i rate lag)^2.
float4 waves_at(float4 phase, float4 rate, bool trees)
{
    if (!trees)
        return sin(phase);
    float4 r = rate * TREES_LAG;
    float4 share = 1.0 / (1.0 + r * r);
    return share * share * ((1.0 - r * r) * sin(phase) + 2.0 * r * cos(phase));
}

/// The velocity of `air` over `p`, m/s along world x and z, 10 m above the ground, or as `trees` take
/// it up (`TREES_LAG`).
public float2 air_at(AirGpu* air, float3 p, bool trees = false)
{
    float2 wind = mean_wind(air, p.xz);
    float4 phase = air.phase + p.x * air.across_x + p.z * air.across_z;
    AirCellGpu cell = air_cell(air, p.xz);
    if (trees)
        wind += cell.behind;
    float4 rate = wind.x * air.across_x + wind.y * air.across_z;
    float4 waves = waves_at(phase - cell.first, rate, trees);
    if (air.cells != nullptr)
        waves = lerp(waves, waves_at(phase - cell.second, rate, trees), air.second);
    return wind * (1.0 + dot(trees ? air.trees_swing : air.swing, waves));
}

/// How far `air` at `p` bends a plant that wind of `half_bent` m/s bends half as far as any does,
/// or one of the `trees` (`air_at`): downwind along world x and z, 0 to 1 long. Air pushes with the
/// square of its speed, and a plant gives way less the farther it is bent.
public float2 air_bend(AirGpu* air, float3 p, float half_bent, bool trees = false)
{
    float2 wind = air_at(air, p, trees);
    return wind * (length(wind) / (dot(wind, wind) + half_bent * half_bent));
}
