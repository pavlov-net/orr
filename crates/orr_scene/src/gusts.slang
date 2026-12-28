// Carries the gusts over a wind field on by the time since the scene's last update, per cell of the
// field (`AirGpu.leads`).
#include "orr_root.h"
import orr_scene.air;
import orr_scene.visibility;

struct Root
{
    AirGpu* air;    // whose leads it writes
    AirGpu* before; // of the last update, about the same origin, whose leads it carries on; null: it had none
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
    if (i >= air.size.x * air.size.y)
        return;
    float2 p = air.corner + (float2(i % air.size.x, i / air.size.x) + 0.5) * air.cell;
    float2 wind = mean_wind(air, p);
    float2 ahead = wind - air.velocity;
    float4 rate = ahead.x * air.across_x + ahead.y * air.across_z;
    GustLeadsGpu leads = GustLeadsGpu();
    if (root.before != nullptr)
        leads = leads_at(root.before, p - wind * root.elapsed); // where this air was then
    leads.first = carried(leads.first, rate, root.since);
    leads.second = carried(leads.second, rate, fmod(root.since + 0.5 * root.drift, root.drift));
    air.leads[i] = leads;
}
