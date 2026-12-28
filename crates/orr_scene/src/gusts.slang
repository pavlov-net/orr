// What the wind of a field does over the time since the scene's last update, per cell of the field
// (`AirGpu.cells`): it carries the gusts, and trees take it up.
#include "orr_root.h"
import orr_scene.air;
import orr_scene.visibility;

struct Root
{
    AirGpu* air;    // whose cells it writes
    AirGpu* before; // of the last update, about the same origin; null: this is the first
    float4 since;   // s since the first drift of each wave set out
    float elapsed;  // s since the last update
    float drift;    // s a drift lasts; the second sets out half of it after the first
    uint settled;   // whether trees outside the last field have long stood in this wind
    uint _pad0;
}
ORR_ROOT(Root);

// Leads of `lead` after `elapsed` s in which they grew by `rate`, for drifts that set out `since` s ago.
float4 carried(float4 lead, float4 rate, float4 since)
{
    return select(since < root.elapsed, float4(0.0), lead) + rate * min(since, root.elapsed);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void carry(uint3 id: SV_DispatchThreadID)
{
    AirGpu* air = root.air;
    uint i = grid_thread(id);
    if (i >= air.size.x * air.size.y)
        return;
    float2 p = air.corner + (float2(i % air.size.x, i / air.size.x) + 0.5) * air.cell;
    float2 wind = mean_wind(air, p);
    float2 ahead = wind - air.velocity;
    float4 rate = ahead.x * air.across_x + ahead.y * air.across_z;
    AirCellGpu cell = AirCellGpu();
    cell.trees = wind;
    bool settled = root.settled != 0;
    if (root.before != nullptr)
    {
        AirCellGpu gusts = air_cell(root.before, p - wind * root.elapsed); // where this air was then
        cell.first = carried(gusts.first, rate, root.since);
        cell.second = carried(gusts.second, rate, fmod(root.since + 0.5 * root.drift, root.drift));
        float2 past = p - root.before.corner;
        if (all(past >= 0.0) && all(past <= float2(root.before.size) * root.before.cell))
            settled = false;
    }
    if (!settled)
    {
        // The springs of `TREES_LAG`, exactly for a wind that holds since then.
        AirCellGpu last = air_cell(root.before, p);
        float2 off = last.trees - wind;
        float2 drift = last.change * TREES_LAG + off;
        float t = root.elapsed / TREES_LAG;
        float decay = exp(-t);
        cell.trees = wind + (off + drift * t) * decay;
        cell.change = (last.change - drift * (t / TREES_LAG)) * decay;
    }
    air.cells[i] = cell;
}
