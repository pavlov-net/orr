// The blade field's work lists for a frame, from the camera alone. `clear` zeroes the counts.
// `tiles` runs one thread per tile: a tile within range whose cover grows any grass lists a
// draw item per slice of the ranks its cover's bound leaves it (`Field.tile_ranks`, which the
// other stages read) that its nearest point keeps, as blades or as tufts by its center's
// distance, where its box meets the view's frustum; and within the cast range, in view or
// not, its caster items: per exact cell one for each square of its strata that holds a rank, and
// per block of cells that holds a cell that is not exact and reaches inside the cast range,
// for each square of its cells sized to its chords (`chord_square_cells`), one for each run
// of the chords its stride leaves (`block_stride`).
// `args` sizes the draw and the caster dispatch to the lists.
#include "orr_root.h"
import orr_terrain.grass.blades;
import orr_scene.visibility;

struct Root
{
    Field* field;
    uint64_t _pad0;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void clear()
{
    for (uint i = 0; i < FIELD_COUNTS; i++)
        root.field.counts[i] = 0;
}

// `count` items of `tile` with `flags` from the list `items` of `capacity`: slices
// `first_slice`, then every `step` on.
void list(uint* items, uint* counter, uint capacity, uint tile, uint count, uint first_slice, uint step, uint flags)
{
    uint first;
    InterlockedAdd(*counter, count, first);
    for (uint j = 0; j < count && first + j < capacity; j++)
        items[first + j] = tile | ((first_slice + j * step) << ITEM_SLICE_SHIFT) | flags;
}

// Every rank of a tile has the same squares and the same vertical bound.
uint2 frustum_windows(Field* f, uint tile, float2 heights)
{
    float cell = f.tile_size / float(CELLS);
    float2 origin = tile_corner(f, tile);
    float half_side = cell + f.tuft_stray + blade_reach_max(f);
    float radius = length(float3(half_side, 0.5 * (heights.y - heights.x), half_side));
    uint2 masks = uint2(0);
    for (uint w = 0; w < CELL_COUNT / WINDOW; w++)
    {
        float2 corner = origin + float2(cell_place(w * WINDOW)) * cell;
        float3 center = float3(corner.x + cell, 0.5 * (heights.x + heights.y), corner.y + cell);
        bool inside = true;
        for (uint k = 0; k < 5; k++)
        {
            float4 p = f.planes[k];
            if (dot(p.xyz, center) + p.w < -radius)
                inside = false;
        }
        if (inside)
            masks[w / WINDOWS] |= 1u << (w % WINDOWS);
    }
    return masks;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void tiles(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    uint tile = id.x;
    if (tile >= f.tiles * f.tiles)
        return;
    // What rays trace is decided by `cast_distance`, which is at least the distance on the
    // ground plane: a tile farther than a range that way holds nothing inside it. Rays trace
    // every rank the cover leaves, whatever the draw keeps.
    float2 corner = tile_corner(f, tile);
    float2 eye = field_eye(f).xz;
    float flat = length(max(max(corner - eye, eye - corner - f.tile_size) - blade_reach_max(f), 0.0));
    bool casts = flat < f.cast_range;
    bool tufts = tile_tufts(f, tile);
    if (!casts && blade_keep(f, tufts, flat) <= 0.0)
        return;
    float3 lo, hi;
    tile_box(f, tile, lo, hi);
    float keep = blade_keep(f, tufts, box_distance(f, lo, hi));
    if (!casts && keep <= 0.0)
        return;
    uint ranks = tile_ranks(f, tile);
    f.tile_ranks[tile] = ranks;
    if (ranks == 0)
        return;
    uint flags = tufts ? ITEM_TUFTS : 0;
    if (casts)
    {
        uint* counter = f.counts + FIELD_CASTER_ITEMS;
        uint squares = min(f.strata * f.strata, ranks);
        // The blocks with a cell that is not exact, whose chords stand for its blades.
        uint chorded = (1u << (CELL_COUNT / CHORD_BLOCK)) - 1;
        if (flags == 0 && flat < f.exact)
        {
            chorded = 0;
            for (uint cell = 0; cell < CELL_COUNT; cell++)
            {
                if (cell_exact(f, tile, cell))
                    list(f.caster_items, counter, f.caster_capacity, tile, squares, cell, CELL_COUNT, ITEM_EXACT);
                else
                    chorded |= 1u << (cell / CHORD_BLOCK);
            }
        }
        // A block is four cells a side.
        float cell = f.tile_size / float(CELLS);
        float reach = (2.0 * cell * sqrt(2.0) + f.tuft_stray) * cast_slope(f);
        for (uint block = 0; block < CELL_COUNT / CHORD_BLOCK; block++)
        {
            if ((chorded & (1u << block)) == 0)
                continue;
            float d = cast_distance(f, block_center(f, tile, block));
            if (d - reach >= f.cast_range)
                continue;
            uint stride = chord_stride(f, d);
            uint chords = (ranks + stride - 1) / stride;
            uint cells = chord_square_cells(chords);
            uint run = CASTER_SLICE_CHORD / cells;
            uint runs = (chords + run - 1) / run;
            uint side = firstbithigh(cells) / 2;
            // Each square's runs, the squares in order, under one add.
            uint count = (CHORD_BLOCK / cells) * runs;
            uint first;
            InterlockedAdd(*counter, count, first);
            for (uint j = 0; j < count && first + j < f.caster_capacity; j++)
            {
                uint slice = block | (side << CHORD_SIDE_SHIFT) | ((j / runs) << CHORD_SQUARE_SHIFT) | ((j % runs) << CHORD_RUN_SHIFT);
                f.caster_items[first + j] = tile | (slice << ITEM_SLICE_SHIFT) | flags;
            }
        }
    }
    uint kept = kept_ranks(ranks, keep);
    if (kept == 0)
        return;
    float3 center = 0.5 * (lo + hi);
    float radius = 0.5 * length(hi - lo);
    bool inside = true;
    for (uint k = 0; k < 5; k++)
    {
        float4 p = f.planes[k];
        float distance = dot(p.xyz, center) + p.w;
        if (distance < -radius)
            return;
        inside = inside && distance >= radius;
    }
    DrawTile draw;
    draw.heights = float2(lo.y, hi.y);
    draw.windows = uint2(0xffffffffu);
    if (!inside)
        draw.windows = frustum_windows(f, tile, draw.heights);
    f.draw_tiles[tile] = draw;
    if (!tufts && tile_coarse(f, tile))
        flags |= ITEM_COARSE;
    list(f.items, f.counts + FIELD_ITEMS, f.item_capacity, tile, kept * CELL_COUNT / SLICE, 0, 1, flags);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void args()
{
    Field* f = root.field;
    write_grid(f.draw_args, min(f.counts[FIELD_ITEMS], f.item_capacity));
    write_grid(f.draw_args + 3, min(f.counts[FIELD_CASTER_ITEMS], f.caster_capacity));
    f.draw_args[6] = 1;
}
