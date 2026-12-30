// The blade field's work lists for a frame, from the camera alone. `clear` zeroes the counts
// and settles whether they may keep the last frame's pages.
// `tiles` runs one thread per tile: a tile within range whose cover grows any grass lists, where its
// box meets the view's frustum, a draw item for each half of it and each of the ranks its cover's bound
// leaves it (`Field.tile_ranks`, which the other stages read) that any point of the half keeps, blades
// and tufts apart; and within the cast range, in view or
// not, its caster items: per exact cell one for each square of its strata that holds a rank, and
// per block of cells that holds a cell that is not exact and reaches inside the cast range,
// for each square of its cells sized to its chords (`chord_square_cells`), one for each run
// of the chords its stride leaves (`block_stride`).
// `args` sizes the draw and the caster dispatch to the lists.
// A draw item that the last frame had too keeps its page of what the site has under its blades. `unused`
// lists the pages that none kept, and `take` gives them to the items without one.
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
    Field* f = root.field;
    f.counts[FIELD_KEEPS] = f.keeps != 0 && *f.last_turn == f.turn - 1 ? 1 : 0;
    *f.last_turn = f.turn;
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

// `list` for the draw items `kind` of a tile, blades' or tufts' of one of its halves: each keeps the page
// that it had in the last frame, whose items `before` are.
void list_draws(Field* f, inout TileItems now, TileItems before, uint kind, uint tile, uint count, uint flags)
{
    uint first;
    InterlockedAdd(f.counts[FIELD_ITEMS], count, first);
    count = min(count, f.item_capacity - min(first, f.item_capacity));
    now.first[kind] = first;
    now.count[kind] = count;
    for (uint j = 0; j < count; j++)
    {
        f.items[first + j] = tile | (((kind & 1) + 2 * j) << ITEM_SLICE_SHIFT) | flags;
        uint page = j < before.count[kind] ? f.pages_before[before.first[kind] + j] : NO_PAGE;
        f.pages[first + j] = page;
        if (page != NO_PAGE)
            f.page_turns[page] = f.turn;
    }
}

// The draw items that the last frame listed for `tile`.
TileItems items_before(Field* f, uint tile)
{
    int2 at = int2(tile % f.tiles, tile / f.tiles) + int2(f.tile_x, f.tile_z) - int2(f.before_x, f.before_z);
    if (f.counts[FIELD_KEEPS] != 0 && all(at >= 0) && all(at < int(f.tiles)))
        return f.tile_items_before[uint(at.y) * f.tiles + uint(at.x)];
    return TileItems();
}

// Lists the pages that no item kept.
[shader("compute")]
[numthreads(64, 1, 1)]
void unused(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    if (id.x >= f.page_count || (f.counts[FIELD_KEEPS] != 0 && f.page_turns[id.x] == f.turn))
        return;
    uint n;
    InterlockedAdd(f.counts[FIELD_FREE], 1, n);
    f.free_pages[n] = id.x;
}

// Gives them, empty, to the items that have none, as far as they go.
[shader("compute")]
[numthreads(64, 1, 1)]
void take(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    if (id.x >= min(f.counts[FIELD_ITEMS], f.item_capacity) || f.pages[id.x] != NO_PAGE)
        return;
    uint n;
    InterlockedAdd(f.counts[FIELD_TAKEN], 1, n);
    if (n >= f.counts[FIELD_FREE])
        return;
    uint page = f.free_pages[n];
    f.pages[id.x] = page;
    f.page_turns[page] = f.turn;
    f.page_known[page] = 0;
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
    f.tile_items[tile] = TileItems();
    // What rays trace is decided by `cast_distance`, which is at least the distance on the
    // ground plane: a tile farther than a range that way holds nothing inside it. Rays trace
    // every rank the cover leaves, whatever the draw keeps.
    float2 corner = tile_corner(f, tile);
    float2 eye = field_eye(f).xz;
    float flat = length(max(max(corner - eye, eye - corner - f.tile_size) - blade_reach_max(f), 0.0));
    bool casts = flat < f.cast_range;
    if (!casts && flat >= f.range)
        return;
    float3 lo, hi;
    tile_box(f, tile, lo, hi);
    if (!casts && box_distance(f, lo, hi) >= f.range)
        return;
    uint ranks = tile_ranks(f, tile);
    f.tile_ranks[tile] = ranks;
    if (ranks == 0)
        return;
    if (casts)
    {
        uint* counter = f.counts + FIELD_CASTER_ITEMS;
        uint squares = min(f.strata * f.strata, ranks);
        // The blocks with a cell that is not exact, whose chords stand for its blades.
        uint chorded = (1u << (CELL_COUNT / CHORD_BLOCK)) - 1;
        if (flat < f.exact)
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
                f.caster_items[first + j] = tile | (slice << ITEM_SLICE_SHIFT);
            }
        }
    }
    // A slice is half a rank, whose cells lie in one half of the tile along z. Blades root in the tile,
    // and stray only from half to half.
    uint2 blades;
    uint2 tufts;
    Bands bands = field_bands(f);
    for (uint side = 0; side < 2; side++)
    {
        float middle = corner.y + 0.5 * f.tile_size;
        float3 from = float3(corner.x, lo.y, side == 0 ? corner.y : middle - f.tuft_stray);
        float3 to = float3(corner.x + f.tile_size, hi.y, side == 0 ? middle + f.tuft_stray : corner.y + f.tile_size);
        float near = box_distance(f, from, to);
        float far = box_far(f, from, to);
        blades[side] = kept_ranks(ranks, band_keep_most(bands, false, near, far));
        tufts[side] = kept_ranks(ranks, band_keep_most(bands, true, near, far));
    }
    if (all(blades + tufts == 0))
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
    TileItems before = items_before(f, tile);
    TileItems now = TileItems();
    uint coarse = tile_coarse(f, tile) ? ITEM_COARSE : 0;
    for (uint side = 0; side < 2; side++)
    {
        if (blades[side] != 0)
            list_draws(f, now, before, side, tile, blades[side], coarse);
        if (tufts[side] != 0)
            list_draws(f, now, before, 2 + side, tile, tufts[side], ITEM_TUFTS);
    }
    f.tile_items[tile] = now;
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
