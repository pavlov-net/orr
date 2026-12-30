// A task handles half a rank. It tests squares of cells against the pass's HZB and
// packs the survivors across the slice, retaining the record and primitive of each blade.
#include "orr_root.h"
import orr_terrain.grass.blades;
import orr_scene.drawn_raster;

struct Root
{
    SceneRoot* scene;
    ViewConstants* view;
    RasterGpu* raster;
    Field* field;
    uint second;         // retest the windows the first pass found occluded
    uint stop;           // where a timing run ends the stages early, as STOP_ says
    uint64_t _pad1;
}
ORR_ROOT(Root);

static const uint STOP_BLADES = 1;    // the task stage tests its blocks and grows no blade
static const uint STOP_MESH = 2;      // it does all its work and starts no mesh workgroup
static const uint STOP_VERTICES = 3;  // mesh workgroups start and emit nothing
static const uint STOP_TRIANGLES = 4; // they emit their vertices and no triangle
static const uint STOP_OUTSIDE = 5;   // they emit every triangle, outside the view

// A blade the task stage kept. Metal pads a float3 to 16 bytes.
struct Kept
{
    float4 root_height;
    float4 sway_width;
    float yaw;
    uint lane;
}

// The blades one mesh workgroup draws.
static const uint FULL_RIBBONS = 8;
static const uint COARSE_RIBBONS = 16;
static const uint TUFTS = 4;
static const uint RECORDS = SLICE / RECORD_BLADES;
static const uint BLOCK = 16; // four cells a side

struct Payload
{
    Placement placement;
    uint item;
    uint count;
    uint visible[RECORDS];
    Kept kept[SLICE];
}

groupshared Payload payload;
groupshared uint survivors[RECORDS];
groupshared uint alive[SLICE / 32];
groupshared uint rejected;
groupshared uint candidates;
groupshared uint known;
groupshared Placement previous;

uint workgroup_blades(uint item)
{
    return (item & ITEM_TUFTS) != 0 ? TUFTS : (item & ITEM_COARSE) != 0 ? COARSE_RIBBONS : FULL_RIBBONS;
}

// A block contains four consecutive windows in Morton order. Its blades can stand, lean or
// sway out of the block, and their roots can be anywhere in the tile's height span.
bool block_occluded(Field* f, uint tile, uint first, float2 heights)
{
    float cell = f.tile_size / float(CELLS);
    float2 corner = tile_corner(f, tile) + float2(cell_place(first)) * cell;
    float reach = f.tuft_stray + blade_reach_max(f);
    float2 lo = corner - reach;
    float2 hi = corner + 4.0 * cell + reach;
    return drawn_occluded(root.view, root.raster, root.second != 0, payload.placement, previous,
        float3(lo.x, heights.x, lo.y), float3(hi.x, heights.y, hi.y));
}

// Kept blades in lanes below `lane`.
uint kept_below(uint lane)
{
    uint n = 0;
    for (uint w = 0; w < SLICE / 32; w++)
    {
        uint bits = alive[w];
        if (lane < 32 * w + 32)
            bits &= lane > 32 * w ? (1u << (lane - 32 * w)) - 1 : 0;
        n += countbits(bits);
    }
    return n;
}

[shader("amplification")]
[numthreads(SLICE, 1, 1)]
void task(uint3 group: SV_GroupID, uint lane: SV_GroupThreadID)
{
    Field* f = root.field;
    uint index = grid_index(group);
    bool listed = index < min(f.counts[FIELD_ITEMS], f.item_capacity);
    uint item = listed ? f.items[index] : 0;
    uint tile = item_tile(item);
    uint base = item_slice(item) * SLICE;
    bool second = root.second != 0;
    uint page = listed ? f.pages[index] : NO_PAGE;
    if (lane < RECORDS)
        survivors[lane] = 0;
    if (lane < SLICE / 32)
        alive[lane] = 0;
    if (lane == 0)
    {
        rejected = 0;
        uint mask = 0;
        if (listed)
            mask = second ? f.rejected[index] : f.draw_tiles[tile].windows[(base % CELL_COUNT) / SLICE];
        Placement now = Placement();
        if (mask != 0 && !drawn_placement(root.scene, root.view, f.producer, false, now))
            mask = 0;
        Placement before = now;
        if (mask != 0 && !second && !drawn_placement(root.scene, root.view, f.producer, true, before))
            before = now;
        previous = before;
        candidates = mask;
        known = page != NO_PAGE ? f.page_known[page] : 0;
        payload.placement = now;
        payload.item = item;
    }
    GroupMemoryBarrierWithGroupSync();

    if (lane < SLICE / BLOCK)
    {
        uint windows = candidates & (0xfu << (lane * (BLOCK / WINDOW)));
        if (windows != 0 && block_occluded(f, tile, base % CELL_COUNT + lane * BLOCK, f.draw_tiles[tile].heights))
            InterlockedOr(rejected, windows);
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0 && listed && !second)
        f.rejected[index] = rejected;

    Kept k = Kept();
    if (root.stop != STOP_BLADES && ((candidates & ~rejected) & (1u << (lane / WINDOW))) != 0)
    {
        uint blade = base + lane;
        Blade b = blade_place(f, tile, blade);
        Rooted at;
        if ((known & (1u << (lane / WINDOW))) != 0)
        {
            at = f.rooted[page * SLICE + lane];
        }
        else
        {
            at = blade_rooted(f, b);
            if (page != NO_PAGE)
                f.rooted[page * SLICE + lane] = at;
        }
        float widen = blade_drawn(f, item, b, blade, at);
        if (widen > 0.0)
        {
            k.root_height = float4(b.root, b.height);
            k.sway_width = float4(blade_sway(f, b, blade_shape(b.yaw), root.scene, false), b.width * widen);
            k.yaw = b.yaw;
            k.lane = lane;
            InterlockedOr(survivors[lane / RECORD_BLADES], 1u << (lane & 31));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0 && page != NO_PAGE)
        f.page_known[page] = known | (candidates & ~rejected);

    // Reserve records before compaction so a dropped record leaves no hole in the mesh.
    if (lane < RECORDS && survivors[lane] != 0)
    {
        uint visible;
        if (drawn_visible(root.scene, root.raster, f.producer, MATERIAL_DRAWN, (index << WORD_ITEM_SHIFT) | lane, visible))
        {
            payload.visible[lane] = visible;
            InterlockedOr(alive[lane * RECORD_BLADES / 32], survivors[lane]);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    if ((alive[lane >> 5] & (1u << (lane & 31))) != 0)
        payload.kept[kept_below(lane)] = k;
    uint count = kept_below(SLICE);
    if (lane == 0)
    {
        payload.count = count;
        if (!second && count != 0)
            InterlockedAdd(f.counts[FIELD_BLADES], count);
    }
    uint batch = workgroup_blades(item);
    uint groups = root.stop == STOP_MESH ? 0 : (count + batch - 1) / batch;
    __target_switch
    {
    case metal:
        // There each thread that calls it stores the whole payload without waiting for the others'
        // blades. One is enough, after them.
        GroupMemoryBarrierWithGroupSync();
        if (lane == 0 && groups != 0)
            DispatchMesh(groups, 1, 1, payload);
        break;
    default:
        DispatchMesh(groups, 1, 1, payload);
        break;
    }
}

struct Primitive
{
    uint id : SV_PrimitiveID;
}

// Full ribbons emit the most.
static const uint MESH_VERTICES = FULL_RIBBONS * (2 * FULL_STEPS + 1);
static const uint MESH_TRIANGLES = FULL_RIBBONS * (2 * FULL_STEPS - 1);

[shader("mesh")]
[numthreads(32, 1, 1)]
[outputtopology("triangle")]
void mesh(
    uint3 group: SV_GroupID,
    uint thread: SV_GroupThreadID,
    in payload Payload p,
    out indices uint3 triangles[MESH_TRIANGLES],
    out vertices DrawnVertex vertices[MESH_VERTICES],
    out primitives Primitive primitives[MESH_TRIANGLES])
{
    bool tufts = (p.item & ITEM_TUFTS) != 0;
    uint steps = item_steps(p.item);
    uint blade_vertices = tufts ? TUFT_VERTICES : 2 * steps + 1;
    uint blade_triangles = tufts ? TUFT_ARMS : 2 * steps - 1;
    uint batch = workgroup_blades(p.item);
    uint first = group.x * batch;
    uint count = min(p.count - first, batch);
    uint vertex_count = root.stop == STOP_VERTICES ? 0 : count * blade_vertices;
    uint triangle_count = root.stop == STOP_VERTICES || root.stop == STOP_TRIANGLES ? 0 : count * blade_triangles;
    SetMeshOutputCounts(vertex_count, triangle_count);
    for (uint i = thread; i < vertex_count; i += 32)
    {
        Kept k = p.kept[first + i / blade_vertices];
        Blade b = Blade();
        b.root = k.root_height.xyz;
        b.height = k.root_height.w;
        b.width = k.sway_width.w;
        float3 sway = k.sway_width.xyz;
        BladeShape s = blade_shape(k.yaw);
        uint corner = i % blade_vertices;
        float3 x = tufts ? tuft_point(s, b, 1.0, sway, corner) : blade_point(s, b, 1.0, sway, ribbon_vertex(corner, steps));
        DrawnVertex o;
        o.position = drawn_clip(root.view, place(p.placement, x));
        if (root.stop == STOP_OUTSIDE)
            o.position.x = o.position.x + 8.0 * abs(o.position.w) + 8.0 * abs(o.position.x);
        o.visible = p.visible[k.lane / RECORD_BLADES];
        vertices[i] = o;
    }
    for (uint t = thread; t < triangle_count; t += 32)
    {
        uint j = t / blade_triangles;
        uint triangle = t % blade_triangles;
        triangles[t] = tufts ? 3 * t + uint3(0, 1, 2) : ribbon_triangle(triangle, steps) + j * blade_vertices;
        Primitive o;
        o.id = (p.kept[first + j].lane % RECORD_BLADES) * blade_triangles + triangle;
        primitives[t] = o;
    }
}

[shader("pixel")]
void pixel(DrawnVertex v, uint primitive: SV_PrimitiveID)
{
    drawn_pixel(root.raster, v.position, v.visible, primitive);
}
