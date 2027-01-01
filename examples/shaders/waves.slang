// Low sounds as waves: the pressure of the air in a box of cells round the listener, stepped in
// time. Links between neighboring cells that a surface crosses are closed, found with rays.
#include "orr_root.h"
import orr_shaders;
import orr_scene;

[Host] public static const uint RECEIVERS = 8;
[Host] public static const uint CLOSED = 1; // no scene: a box with hard walls
[Host] public static const uint OPEN = 2;   // no scene: open air
static const uint LINKS = 63;
static const uint SPECIAL = 64; // a source or a receiver is in the cell
static const uint ABSORB_SHIFT = 7;
static const float ABSORB_ONE = 64.0;

struct Root
{
    uint4 cells;      // along x, y and z; w: the source's cell
    float4 corner;    // m from the view's eye; w: size of a cell, m
    SceneRoot* scene;
    ViewConstants* view;
    float* now;       // cells with a margin of one layer
    float* next;      // the step before `now`, overwritten with the step after it
    uint16_t* links;
    float* recorded;  // receivers, by step
    uint4* receivers; // x: cell
    float courant2;
    float drive;      // added to the source's cell this step
    float admittance; // of every surface
    uint step;
    uint flags;
    uint margin;      // cells before the first one
}
ORR_ROOT(Root);

uint cell(uint3 at)
{
    return root.margin + at.x + root.cells.x * (at.y + root.cells.y * at.z);
}

bool open(float3 from, uint axis)
{
    RayDesc r;
    r.Origin = from;
    r.Direction = float3(axis == 0 ? 1.0 : 0.0, axis == 1 ? 1.0 : 0.0, axis == 2 ? 1.0 : 0.0);
    r.TMin = 0.0;
    r.TMax = root.corner.w;
    return !trace_any(scene_traced(root.scene), r, MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPAQUE, AcceptAll());
}

// The links of each cell to its three neighbors ahead, as bits 0 to 2 of its word.
[shader("compute")]
[numthreads(64, 1, 1)]
void trace(uint3 at: SV_DispatchThreadID)
{
    if (any(at >= root.cells.xyz))
        return;
    uint m = 0;
    for (uint axis = 0; axis < 3; axis++)
    {
        if (at[axis] + 1 == root.cells[axis])
            continue;
        bool clear = true;
        if ((root.flags & (CLOSED | OPEN)) == 0)
            clear = open(root.view.eye_render.xyz + root.corner.xyz + (float3(at) + 0.5) * root.corner.w, axis);
        m |= clear ? 1u << axis : 0;
    }
    root.links[cell(at)] = uint16_t(m);
}

// Adds the links behind and what the closed ones absorb. The box's own sides let all sound out
// but in the closed box.
[shader("compute")]
[numthreads(64, 1, 1)]
void join(uint3 at: SV_DispatchThreadID)
{
    if (any(at >= root.cells.xyz))
        return;
    uint i = cell(at);
    uint3 stride = uint3(1, root.cells.x, root.cells.x * root.cells.y);
    uint m = uint(root.links[i]) & 7;
    float absorbed = 0.0;
    for (uint axis = 0; axis < 3; axis++)
    {
        if (at[axis] > 0)
            m |= ((uint(root.links[i - stride[axis]]) >> axis) & 1) << (axis + 3);
        uint sides = (at[axis] == 0 ? 1 : 0) + (at[axis] + 1 == root.cells[axis] ? 1 : 0);
        uint closed = 2 - ((m >> axis) & 1) - ((m >> (axis + 3)) & 1) - sides;
        absorbed += float(closed) * root.admittance + ((root.flags & CLOSED) != 0 ? 0.0 : float(sides));
    }
    m |= min(uint(absorbed * ABSORB_ONE + 0.5), 511u) << ABSORB_SHIFT;
    bool special = i == root.cells.w;
    for (uint r = 0; r < RECEIVERS; r++)
        special = special || root.receivers[r].x == i;
    root.links[i] = uint16_t(m | (special ? SPECIAL : 0));
}

// `join` reads its neighbors' forward bits, which it leaves in place, so any order gives the same.
[shader("compute")]
[numthreads(64, 1, 1)]
void advance(uint3 at: SV_DispatchThreadID)
{
    if (any(at >= root.cells.xyz))
        return;
    uint i = cell(at);
    uint m = uint(root.links[i]);
    uint row = root.cells.x;
    uint layer = row * root.cells.y;
    float* p = root.now + (i - layer);
    float around = 0.0;
    around += (m & 1) != 0 ? p[layer + 1] : 0.0;
    around += (m & 2) != 0 ? p[layer + row] : 0.0;
    around += (m & 4) != 0 ? p[layer + layer] : 0.0;
    around += (m & 8) != 0 ? p[layer - 1] : 0.0;
    around += (m & 16) != 0 ? p[layer - row] : 0.0;
    around += (m & 32) != 0 ? p[0] : 0.0;
    float here = p[layer];
    float loss = 0.5 * sqrt(root.courant2) * float(m >> ABSORB_SHIFT) / ABSORB_ONE;
    float v = ((2.0 - root.courant2 * float(countbits(m & LINKS))) * here + root.courant2 * around - (1.0 - loss) * root.next[i]) / (1.0 + loss);
    if ((m & SPECIAL) != 0)
    {
        for (uint r = 0; r < RECEIVERS; r++)
        {
            if (root.receivers[r].x == i)
                root.recorded[root.step * RECEIVERS + r] = here;
        }
        v += i == root.cells.w ? root.drive : 0.0;
    }
    root.next[i] = v;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void quiet(uint3 at: SV_DispatchThreadID)
{
    uint count = root.cells.x * root.cells.y * root.cells.z + 2 * root.margin;
    uint i = at.x + (at.y << 16);
    if (i >= count)
        return;
    root.now[i] = 0.0;
    root.next[i] = 0.0;
    root.links[i] = uint16_t(0);
}
