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
    uint _pad0;
    uint _pad1;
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
    uint2 size = air.cells_size;
    if (i >= size.x * size.y)
        return;
    float2 p = air.cells_corner + (float2(i % size.x, i / size.x) + 0.5) * air.cell;
    float2 wind = mean_wind(air, p);
    float2 ahead = wind - air.velocity;
    float4 rate = ahead.x * air.across_x + ahead.y * air.across_z;
    AirGpu* before = root.before;
    AirCellGpu cell = AirCellGpu(); // where no wind is known from before, trees have stood in this one
    if (before != nullptr)
    {
        AirCellGpu gusts = air_cell(before, p - wind * root.elapsed); // where this air was then
        cell.first = carried(gusts.first, rate, root.since);
        cell.second = carried(gusts.second, rate, fmod(root.since + 0.5 * root.drift, root.drift));
        float2 past = p - before.cells_corner;
        float2 extent = float2(before.cells_size) * before.cell;
        if (before.field == nullptr || (all(past >= 0.0) && all(past <= extent)))
        {
            // The springs of `TREES_LAG`, exactly for a wind that holds since then.
            AirCellGpu trees = air_cell(before, p);
            float2 off = mean_wind(before, p) + trees.behind - wind;
            float2 drift = trees.change * TREES_LAG + off;
            float t = root.elapsed / TREES_LAG;
            float decay = exp(-t);
            cell.behind = (off + drift * t) * decay;
            cell.change = (trees.change - drift * (t / TREES_LAG)) * decay;
        }
    }
    air.cells[i] = cell;
}
