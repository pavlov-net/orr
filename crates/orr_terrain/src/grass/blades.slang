// A field of blades derived from hashes alone: a window of square tiles around the eye on a
// lattice fixed in the world, each of CELL_COUNT cells in Morton order. A tile's candidate
// blades come in ranks, one blade a cell: candidate `index` is rank `index / CELL_COUNT` of
// cell `index % CELL_COUNT`. The ranks below a share that falls with distance from the eye
// are drawn, so thinning leaves every cell its share, and consecutive candidates stand side
// by side. Every stage that needs a blade derives it again from its tile and index: the
// draw's task stage, the caster kernel, and the material resolve through `BladeGeometry`.
// Nothing is kept per blade.
//
// The ground a blade stands on and what grows there are the consumer's `Site`
// (`orr_terrain.grass.inputs`). A blade's seed comes from its tile's place in the world, and the
// noises it reads from its root's, so the field is the same grass wherever the window lies.
// Positions are m from the field's origin, a world point that steps with the eye in
// distances f32 holds exactly.
//
// A blade is a ribbon along a constant-curvature arc whose lean and bend come from its yaw,
// tapering to a point: FULL_STEPS pieces along the arc, or COARSE_STEPS in tiles so far that the
// difference is about a pixel (`tile_coarse`), or 1, a chord, in what rays trace. Farther off
// tufts take the blades' place (`bands`): seven one-triangle arms around a blade's root, standing for
// several blades. A draw item is a tile, a slice of SLICE candidate blades, and whether it draws them as
// blades or as tufts: where one takes over from the other a tile has items of both. Each visible
// record names eight consecutive candidates. The primitive id names the candidate within
// those eight and its triangle, independent of how the mesh stage batches surviving blades.
//
// Rays trace every blade the cover grows within the cast range, whatever the draw's bands
// keep: the blades themselves in the cells nearer than `exact`, and elsewhere a chord for every
// block's stride of ranks, a stride that grows with the block's distance past the exact cells
// (`chord_keep`), each chord wider for the ranks it stands for, up to WIDEN_MAX times. Past that, a
// share of the blades wears the look of a stand (`wears_stand`), which has the rest's shade.
// Each caster item is one cluster, and a cluster's triangles stand close together, so rays
// meet few clusters at once: an exact item holds one square of a cell's strata (`rank_square`),
// and a chord item the smallest square of cells that holds up to CASTER_SLICE_CHORD chords.
// They thin out at random from `cast_fade` to none at `cast_range`. Both ranges
// measure a distance that grows faster outside the view cone (`cast_distance`), so most of
// what is traced lies where the camera looks.
module blades;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
__exported import orr_terrain.grass.bands;
import orr_scene.air;
import orr_scene.tables;
import orr_terrain.grass.clearing;
import orr_terrain.grass.inputs;
import orr_terrain.grass.level_site;
import orr_terrain.grass.noise;
import orr_terrain.grass.palette;

[Host] public static const uint CELLS = 16; // per side of a tile
[Host] public static const uint CELL_COUNT = CELLS * CELLS;
[Host] public static const uint SLICE = 128;
public static const uint WINDOW = 4;
// The pieces along a blade's ribbon, which has 2 * steps + 1 vertices and 2 * steps - 1 triangles.
[Host] public static const uint FULL_STEPS = 5;
public static const uint COARSE_STEPS = 2;
public static const uint TUFT_ARMS = 7;
public static const uint TUFT_VERTICES = 3 * TUFT_ARMS;
public static const uint WINDOWS = SLICE / WINDOW;

// Eight blades fit in the visibility word's seven primitive bits, even as full ribbons.
public static const uint RECORD_BLADES = 8;
public static const uint WORD_ITEM_SHIFT = 4;
public static const uint WORD_RECORD_MASK = (1u << WORD_ITEM_SHIFT) - 1;

// An item: the tile, then the slice, then what the item kernel decided for the tile, and for a
// caster item which kind it is.
public static const uint ITEM_TILE_MASK = 0xffff;
public static const uint ITEM_SLICE_SHIFT = 16;
public static const uint ITEM_SLICE_MASK = 0x3fff;
public static const uint ITEM_TUFTS = 1u << 30;  // a draw item of tufts
public static const uint ITEM_COARSE = 1u << 31; // a draw item whose tile draws ribbons of COARSE_STEPS
public static const uint ITEM_EXACT = 1u << 31;  // a caster item of one cell's blades

public uint item_tile(uint item)
{
    return item & ITEM_TILE_MASK;
}

public uint item_slice(uint item)
{
    return (item >> ITEM_SLICE_SHIFT) & ITEM_SLICE_MASK;
}

// The pieces of the ribbons that draw item `item` draws.
public uint item_steps(uint item)
{
    return (item & ITEM_COARSE) != 0 ? COARSE_STEPS : FULL_STEPS;
}

// The entry's materials: what rays shade the blades by, and what the eye's own view does.
public static const uint MATERIAL_TRACED = 0;
public static const uint MATERIAL_DRAWN = 1;

// `Field.counts`.
public static const uint FIELD_ITEMS = 0;        // draw items asked for
public static const uint FIELD_CASTER_ITEMS = 1; // caster items asked for
public static const uint FIELD_BLADES = 2;       // blades the draw's first pass kept
public static const uint FIELD_FREE = 3;         // pages no draw item kept from the last frame
public static const uint FIELD_TAKEN = 4;        // draw items that asked for one of them
[Host] public static const uint FIELD_COUNTS = 5;

public struct DrawTile
{
    public float2 heights;      // the box's vertical span, including the blades
    public uint2 windows;       // one frustum bit per square of four cells, in Morton order
}

// Where a frame's draw items of a tile start in their list and how many there are: for each half of the
// tile its blades', then for each its tufts'.
public struct TileItems
{
    public uint4 first;
    public uint4 count;
}

// An `ISite.cover` as one blade has it.
public struct RootCover
{
    public uint scales;         // its `above` and `height` as halves
    public uint shares;         // its density and dryness in 12 bits each, and the palette entry picked
}

// What the site has where a candidate blade is rooted.
public struct Rooted
{
    public float height;        // `ISite.height`
    public RootCover cover;
}

// Pages of a draw item that hold nothing.
public static const uint NO_PAGE = 0xffffffffu;

// What a field keeps of its site's answers, in pages of a draw item each, and which item has which.
public struct Roots
{
    public TileItems* tile_items; // per tile its draw items this frame
    public TileItems* tile_items_before; // and in the last frame, by that frame's tiles
    public uint* pages;         // per draw item its page, or NO_PAGE
    public uint* pages_before;  // and the last frame's
    public Rooted* rooted;      // pages of SLICE candidates
    public uint* known;         // per page the windows whose candidates it holds
    public uint* turns;         // per page the `turn` of the last frame whose items kept it
    public uint* free;          // FIELD_FREE pages
    public uint page_count;
    public uint turn;           // counts the frames recorded
    public uint keeps;          // whether the last frame's pages hold what the site has now
    public int before_x;        // the last frame's `Field.tile_x`
    public int before_z;
    public uint _pad0;
}

// How a field's blades answer the air in a frame.
public struct BladeSway
{
    public float slide;         // m per m of a blade's height: how far the strongest wind slides its tip
    public float stiffness;     // m/s: the wind that slides it half as far
    public float swing;         // rad: how far the blades' own swing has turned
}

// The field this frame.
public struct Field
{
    public uint64_t site;       // the consumer's data, handed to every `Site` call
    public uint* items;         // this frame's draw items
    public uint* rejected;      // per draw item, the windows for the second pass
    public DrawTile* draw_tiles;
    public uint* caster_items;  // this frame's caster items: an exact one's slice is its cell and 256 times its residue (`caster_candidate`), a chord one's as CHORD_*_SHIFT say
    public uint* counts;        // FIELD_*
    public uint* draw_args;     // the draw's task workgroups x, y, z; then the caster kernel's; then 1
    public uint* tile_ranks;    // per tile the item kernel listed: the candidate ranks its cover's bound leaves it
    public PaletteEntry* palettes; // `palette_count` entries
    public ClearingTile* clearings; // `clearing_side` x `clearing_side` slots: a world tile's is its place modulo the side
    public float* profiles;     // the clearing profiles' rows
    public Roots roots;
    public float4 planes[5];    // the view's frustum in the entry's space: m inside it are dot(xyz, p) + w
    public int tile_x;          // the first tile's place on the world's lattice
    public int tile_z;
    public float corner_x;      // the tiles' first corner, entry space
    public float corner_z;
    public float world_x;       // the entry space's origin in the world, for the noises and the clearing profiles' heights
    public float world_y;
    public float world_z;
    public uint tiles;          // per side
    public float tile_size;     // m
    public uint ranks;          // candidate blades per cell at full cover
    public uint strata;         // a cell's blades stand in `strata` x `strata` squares (`rank_square`)
    public uint strata_step;    // coprime to strata^2: how far apart consecutive ranks' squares lie
    public uint item_capacity;
    public uint caster_capacity;
    public float full;          // m from the eye: every candidate is drawn nearer
    public float tuft_start;    // m: from here to `tuft_full` tufts take the blades' place
    public float tuft_full;     // m: past it only tufts are drawn
    public float height_fade;   // m: past it tufts shrink, to none at `range`
    public float range;         // m: none past it
    public float tuft_far;      // the share of the candidates that stand as tufts at `range`
    public float exact;         // m of `cast_distance`: cells nearer trace the blades they draw
    public float cast_fade;     // m of `cast_distance`: past it the blades traced thin out, to none at `cast_range`
    public float cast_range;    // m of `cast_distance`: no blade past it is traced
    public float cast_budget;   // the chords' budget term (`chord_keep`)
    public float forward_x;     // the view's direction on the ground plane, unit
    public float forward_z;
    public float cast_cone;     // the cosine of the angle from it within which `cast_distance` is the distance
    public float cast_stretch;  // how many times the distance it is directly behind the eye
    public float height_min;    // m: a blade's height before its palette and cover scale it, from this
    public float height_span;   // to this more
    public float width_min;     // m: a blade's width at its widest, from this
    public float width_span;    // to this more
    public float height_max;    // m: the tallest a blade's height comes out, before its arc
    public BladeSway sway;
    public BladeSway sway_before; // the last written frame's
    public float survival_scale; // 1 over the m a clump of the survival noise spans
    public float clumpiness;    // 0 to 1: the survival noise's share of a blade's threshold
    public float tuft_least;    // 0 to 1: how tightly blades gather in tufts where they do least
    public float tuft_most;     // and where they do most
    public float tuft_scale;    // 1 over the m the ground takes to go from one to the other
    public float tuft_stray;    // m: how far from the cells a tuft belongs to a blade of it may root
    public float translucency;  // the light that crosses a blade over the light it reflects
    public float tuft_likeness; // 0 to 1: how much of a blade's height and tint its tuft shares
    public float sun_x;         // unit direction to the sun, entry space; 0 for no sun
    public float sun_y;
    public float sun_z;
    public float sun_over_sky;  // the sun's beam illuminance over the sky's on level ground
    public uint palette_count;
    public uint clearing_side;  // a power of two
    public uint profile_rows;
    public uint profile_stride;
    public uint profile_table;  // which table the rows are: a clearing laid with another's profile is not capped
    public float eye_x;         // entry space
    public float eye_y;
    public float eye_z;
    public uint producer;       // the entry of the scene's producer table the field's producer holds
    public uint group;          // the transform group the field's entry is placed in
    public float height_mean;   // m: a blade's on average, before its palette and cover scale it
    public float depth_per_height; // m: what the blades over a m^2 hide of a plane, whichever way it faces, per m of their height
    public float3 soil;         // the albedo of the ground under the blades on the whole, linear Rec.2020
    public uint2 _pad0;
}

public struct Blade
{
    public float3 root;         // entry space, on the ground
    public float yaw;           // rad, 0 to 2 pi
    public float height;        // m
    public float width;         // m: half its widest
    public uint seed;
    public uint tuft;           // the seed of its tuft
    public float2 in_tile;      // the root from its tile's first corner
    public float stand;         // 0 to 1: the cover's density here, less what clearings take once grown
    public uint palette;        // its palette entry
    public float noise;         // the entry's patch noise at the root, once grown
    public float dryness;       // the ground's
}

// A blade's length along its arc over its height.
[Host] public static const float BLADE_LENGTH = 1.03;
// How far under the ground a blade starts, m, so its cut end never shows.
public static const float ROOT_DEPTH = 0.012;
// A blade's width at its root over its width at its widest.
static const float ROOT_WIDTH = 0.65;
// How much wider a coarse ribbon is than a full one, which keeps its area.
static const float COARSE_WIDTH = 1.127;
// Ribbons are coarse from this many times the tallest blade's height from the eye.
static const float COARSE_FROM = 36.0;
// The tangent of the tilt of a blade's shading normal toward its edges: the blade reads as
// folded a little along its midrib, so its two halves catch the light differently.
public static const float BLADE_ROUNDING = 0.6;

// The most a tuft reaches from its middle, over the side of the square of its cell it stands in.
[Host] public static const float TUFT_REACH = 0.7;

public float3 field_eye(Field* f)
{
    return float3(f.eye_x, f.eye_y, f.eye_z);
}

// The field's distance bands.
public Bands field_bands(Field* f)
{
    Bands b = { f.full, f.tuft_start, f.tuft_full, f.height_fade, f.range, f.tuft_far };
    return b;
}

// The first corner of tile `tile`. The item and caster kernels must agree on which cells are
// exact and on each chord block's stride, so each operation rounds alone, as in `chord_keep`.
public float2 tile_corner(Field* f, uint tile)
{
    precise float2 offset = float2(tile % f.tiles, tile / f.tiles) * f.tile_size;
    precise float2 corner = float2(f.corner_x, f.corner_z) + offset;
    return corner;
}

// The place of tile `tile` on the world's lattice.
public int2 tile_world(Field* f, uint tile)
{
    return int2(f.tile_x, f.tile_z) + int2(tile % f.tiles, tile / f.tiles);
}

// Where the entry-space point `xz` lies in the world, as the noises read it: exact to
// f32's step at that distance from the world's origin.
public float2 field_world(Field* f, float2 xz)
{
    return float2(f.world_x, f.world_z) + xz;
}

// The highest above the ground a blade reaches, and the farthest it reaches sideways from its
// root, the widest chord included. The wind bends a blade and keeps its length.
public float blade_height_max(Field* f)
{
    return f.height_max * BLADE_LENGTH;
}

public float blade_reach_max(Field* f)
{
    return f.height_max * BLADE_LENGTH + 0.5 * (f.width_min + f.width_span) * WIDEN_MAX * CHORD_WIDTH;
}

// The entry-space box of the blades of `tile`.
public void tile_box(Field* f, uint tile, out float3 lo, out float3 hi)
{
    float2 c = tile_corner(f, tile);
    float2 span = Site.height_span(f.site, c, c + f.tile_size);
    float reach = blade_reach_max(f);
    lo = float3(c.x - reach, span.x - ROOT_DEPTH, c.y - reach);
    hi = float3(c.x + f.tile_size + reach, span.y + blade_height_max(f), c.y + f.tile_size + reach);
}

// The distance from the eye to the nearest point of the box `lo..hi`.
public float box_distance(Field* f, float3 lo, float3 hi)
{
    float3 e = field_eye(f);
    return length(max(max(lo - e, e - hi), 0.0));
}

// The distance from the eye to the farthest point of the box `lo..hi`.
public float box_far(Field* f, float3 lo, float3 hi)
{
    float3 e = field_eye(f);
    return length(max(abs(lo - e), abs(hi - e)));
}

// Whether `tile` draws its blades as coarse ribbons.
public bool tile_coarse(Field* f, uint tile)
{
    float2 center = tile_corner(f, tile) + 0.5 * f.tile_size;
    return length(center - field_eye(f).xz) >= COARSE_FROM * f.height_max;
}

// The column and row of cell `cell` in its tile.
public uint2 cell_place(uint cell)
{
    uint2 v = uint2(cell, cell >> 1) & 0x55;
    v = (v | (v >> 1)) & 0x33;
    v = (v | (v >> 2)) & 0x0f;
    return v;
}

// How far the point at `xz` counts from the eye for what rays trace (`bands.cast_distance`).
public float cast_distance(Field* f, float2 xz)
{
    precise float dx = xz.x - f.eye_x;
    precise float dz = xz.y - f.eye_z;
    return cast_distance(float2(dx, dz), float2(f.forward_x, f.forward_z), f.cast_cone, f.cast_stretch);
}

// How much `cast_distance` changes at most per m, for a bound on it over a region: along the
// direction from the eye, and as the direction turns.
public float cast_slope(Field* f)
{
    return f.cast_stretch + (f.cast_stretch - 1.0) / (f.cast_cone + 1.0);
}

// The center of `cell` of `tile` on the ground plane.
public float2 cell_center(Field* f, uint tile, uint cell)
{
    precise float size = f.tile_size / float(CELLS);
    precise float2 offset = (float2(cell_place(cell)) + 0.5) * size;
    precise float2 center = tile_corner(f, tile) + offset;
    return center;
}

// Whether rays trace the blades `cell` of `tile` draws.
public bool cell_exact(Field* f, uint tile, uint cell)
{
    return cast_distance(f, cell_center(f, tile, cell)) < f.exact;
}

// What the clearings of `tile` leave of a blade `height` tall rooted `in_tile` from the
// tile's first corner on ground at `ground`: x the share of grass they let stand, y the
// blade's height under their profiles.
float2 tile_clearings(Field* f, uint tile, float2 in_tile, float ground, float height)
{
    float2 left = float2(1.0, height);
    int2 w = tile_world(f, tile);
    uint2 place = uint2(w) & (f.clearing_side - 1);
    ClearingTile* t = f.clearings + (place.y * f.clearing_side + place.x);
    if (t.tile_x != w.x || t.tile_z != w.y)
        return left;
    Profiles profiles = { f.profiles, f.profile_rows, f.profile_stride, f.profile_table };
    for (uint i = 0; i < t.count; i++)
    {
        float2 offset = in_tile - t.discs[i].center;
        float reach = t.discs[i].reach;
        if (dot(offset, offset) >= reach * reach)
            continue;
        Clearing c = t.discs[i];
        left = min(left, clearing_effect(profiles, c, offset, c.origin - (f.world_y + ground), height));
        if (left.x <= 0.0)
            break;
    }
    return left;
}

// `tile_clearings` for a blade rooted at `at`, whichever tile holds it. None past the field's tiles.
public float2 clearings_at(Field* f, float3 at, float height)
{
    int2 t = int2(floor((at.xz - float2(f.corner_x, f.corner_z)) / f.tile_size));
    if (any(t < 0) || any(t >= int(f.tiles)))
        return float2(1.0, height);
    uint tile = uint(t.y) * f.tiles + uint(t.x);
    return tile_clearings(f, tile, at.xz - tile_corner(f, tile), at.y, height);
}

// The square of its cell, of `Field.strata` a side, that rank `rank` stands in. A cell's ranks
// cycle through every square in an order `offset` turns, so any run of ranks spreads over the
// cell, as the draw's thinning needs, and the ranks of one residue share a square, which keeps
// an exact caster item's blades together.
uint2 rank_square(Field* f, uint rank, uint offset)
{
    uint count = f.strata * f.strata;
    uint k = ((rank % count) * f.strata_step + offset % count) % count;
    return uint2(k % f.strata, k / f.strata);
}

// How tightly the blades of the tuft whose square starts `square` from the first corner of
// `tile` gather, 0 for even spread: it wanders over the ground between the field's least and most.
float tuft_gather(Field* f, uint tile, float2 square)
{
    if (f.tuft_most <= f.tuft_least)
        return f.tuft_most;
    float2 at = field_world(f, tile_corner(f, tile) + square);
    return lerp(f.tuft_least, f.tuft_most, uniform_noise(at * f.tuft_scale));
}

// Candidate blade `index` of `tile` before the site is asked about it: its root's height is 0.
// Blades gather in tufts, one to each square of their cell: the ranks that share a square are
// the tuft's blades, so an exact caster item's cluster holds one tuft.
public Blade blade_place(Field* f, uint tile, uint index)
{
    int2 w = tile_world(f, tile);
    uint base = pcg(pcg(uint(w.x)) + uint(w.y));
    uint s = pcg(base + index * 0x9e3779b9u);
    uint at = index % CELL_COUNT;
    uint2 in_cell = rank_square(f, index / CELL_COUNT, pcg(base + at * 0x85ebca6bu));
    float side = f.tile_size / float(CELLS * f.strata);
    float2 square = (float2(cell_place(at) * f.strata + in_cell)) * side;
    Blade b;
    b.tuft = pcg(base + (at * f.strata * f.strata + in_cell.y * f.strata + in_cell.x) * 0xc2b2ae35u);
    float2 even = square + float2(pcg_float(s), pcg_float(s + 1)) * side;
    b.yaw = TWO_PI * pcg_float(s + 2);
    float2 facing = float2(-sin(b.yaw), cos(b.yaw));
    float gather = tuft_gather(f, tile, square);
    if (gather > 0.0)
    {
        // Its place in the tuft: thickest at the middle, thin at the rim.
        float2 middle = square + float2(pcg_float(b.tuft), pcg_float(b.tuft + 1)) * side;
        float turn = TWO_PI * pcg_float(s);
        float2 out = float2(cos(turn), sin(turn));
        float reach = TUFT_REACH * (0.5 + 0.5 * pcg_float(b.tuft + 2)) * side * pcg_float(s + 1);
        even = lerp(even, middle + out * reach, gather);
        // A tuft at the tile's edge folds back into it: the tile's clearings are its own.
        even = f.tile_size - abs(f.tile_size - abs(even));
        // It leans out from the middle, the more the tighter the tuft.
        facing += 2.0 * gather * out;
        b.yaw = atan2(-facing.x, facing.y);
        b.yaw += b.yaw < 0.0 ? TWO_PI : 0.0;
    }
    b.in_tile = even;
    float2 xz = tile_corner(f, tile) + b.in_tile;
    b.root = float3(xz.x, 0.0, xz.y);
    b.height = f.height_min + f.height_span * lerp(pcg_float(s + 3), pcg_float(b.tuft + 3), gather * f.tuft_likeness);
    b.width = 0.5 * (f.width_min + f.width_span * pcg_float(s + 4));
    b.seed = s;
    b.stand = 0.0;
    b.palette = 0;
    b.noise = 0.5;
    b.dryness = NEUTRAL_DRYNESS;
    return b;
}

// Candidate blade `index` of `tile`, before the site's cover: `blade_cover` and then
// `blade_grow` finish it.
public Blade field_blade(Field* f, uint tile, uint index)
{
    Blade b = blade_place(f, tile, index);
    b.root.y = Site.height(f.site, b.root.xz);
    return b;
}

// The site's cover at the root of blade `b`.
RootCover root_cover(Field* f, Blade b)
{
    Cover c = Site.cover(f.site, b.root.xz);
    uint2 share = uint2(saturate(float2(c.density, c.dryness)) * 4095.0 + 0.5);
    uint palette = palette_pick(c.palette, b.seed + 6, f.palette_count);
    return { pack_half2x16(float2(c.above, c.height)), share.x | share.y << 12 | palette << 24 };
}

// What the site has at the root of blade `b`.
public Rooted blade_rooted(Field* f, Blade b)
{
    return { Site.height(f.site, b.root.xz), root_cover(f, b) };
}

// Gives blade `b` what `cover` grows at its root: how much stands, its height's scale, its palette entry
// and the ground's dryness.
public void blade_cover(inout Blade b, RootCover cover)
{
    float2 scales = unpack_half2x16(cover.scales);
    b.root.y += scales.x;
    b.height *= scales.y;
    b.stand = float(cover.shares & 0xfff) / 4095.0;
    b.dryness = float((cover.shares >> 12) & 0xfff) / 4095.0;
    b.palette = cover.shares >> 24;
}

// Grows blade `b` of `tile`, which has its cover: its height as its palette entry and the
// ground's dryness vary it, under the caps of the tile's clearings, and its `stand` less
// what they clear.
public void blade_grow(Field* f, uint tile, inout Blade b)
{
    PaletteEntry p = f.palettes[b.palette];
    b.noise = palette_patch_noise(p, field_world(f, b.root.xz), b.dryness);
    float height = b.height * blade_height_scale(p, b.noise, b.dryness, b.seed + 9);
    float2 left = tile_clearings(f, tile, b.in_tile, b.root.y, height);
    b.stand *= left.x;
    b.height = left.y;
}

// A blade's survival threshold, uniform in 0 to 1: its own random `blade` mixed with the
// spatially correlated uniform `noise` by `clumpiness`, through the distribution of their
// weighted sum. Clumpiness 0 dithers blade by blade; 1 cuts whole clumps with a hard edge.
public float cover_threshold(float blade, float noise, float clumpiness)
{
    float b = saturate(clumpiness);
    float a = 1.0 - b;
    float lo = min(a, b);
    float hi = max(a, b);
    if (lo <= 0.0)
        return a > b ? blade : noise;
    float z = a * blade + b * noise;
    if (z < lo)
        return z * z / (2.0 * a * b);
    if (z > hi)
        return 1.0 - (1.0 - z) * (1.0 - z) / (2.0 * a * b);
    return (z - 0.5 * lo) / hi;
}

// The candidate ranks `tile` lists: the share of the field's that the bound on its cover's
// density leaves.
public uint tile_ranks(Field* f, uint tile)
{
    float2 c = tile_corner(f, tile);
    return min(uint(ceil(saturate(Site.most(f.site, c, c + f.tile_size)) * float(f.ranks))), f.ranks);
}

// Whether blade `b`, candidate `index` of `tile`, stands where `keep` of the candidates are
// drawn, which gives it its cover and grows it where `keep` and the cover leave it a chance.
// The last rank kept thins blade by blade. A tile lists the share of the field's ranks that
// its cover's bound leaves (`Field.tile_ranks`), and a blade stands where the cover over that
// share beats its threshold, so the blades that stand are the cover's density of the field's
// candidates.
public bool blade_stands(Field* f, uint tile, inout Blade b, uint index, float keep)
{
    if (!rank_kept(f, tile, b, index, keep))
        return false;
    blade_cover(b, root_cover(f, b));
    return covered_stands(f, tile, b);
}

// Whether blade `b`, candidate `index` of `tile`, is among the share `keep` of its tile's.
bool rank_kept(Field* f, uint tile, Blade b, uint index, float keep)
{
    return float(index / CELL_COUNT) + pcg_float(b.seed + 8) < keep * float(f.tile_ranks[tile]);
}

// `blade_stands` for a blade that is among them and has its cover.
bool covered_stands(Field* f, uint tile, inout Blade b)
{
    uint ranks = f.tile_ranks[tile];
    // Without clumps the threshold is the blade's own random, and the noise goes unread.
    float noise = f.clumpiness > 0.0 ? uniform_noise(field_world(f, b.root.xz) * f.survival_scale) : 0.0;
    float threshold = cover_threshold(pcg_float(b.seed + 13), noise, f.clumpiness) * float(ranks);
    // Clearings only take from what stands, so a blade the cover alone fails is not grown.
    if (b.stand * float(f.ranks) <= threshold)
        return false;
    blade_grow(f, tile, b);
    return b.height > 0.0 && b.stand * float(f.ranks) > threshold;
}

// The width's scale of grown blade `b` as draw item `item` draws it `distance` m from the eye, with
// its height under the tufts' fade.
public float blade_lod(Field* f, uint item, inout Blade b, float distance)
{
    bool tufts = (item & ITEM_TUFTS) != 0;
    Bands bands = field_bands(f);
    b.height *= band_height(bands, tufts, distance);
    float widen = band_widen(bands, tufts, distance);
    return (item & ITEM_COARSE) != 0 ? COARSE_WIDTH * widen : widen;
}

// What draw item `item` draws of blade `b`, candidate `index` of its tile: the width's scale, or 0 where
// its distance drops it or no blade stands there. `at` is what the site has at its root, `known` or asked
// for here: in full if `keep`, and otherwise without the cover where the distance drops the blade.
public float blade_drawn(Field* f, uint item, inout Blade b, uint index, inout Rooted at, bool known, bool keep)
{
    uint tile = item_tile(item);
    if (!known)
        at.height = Site.height(f.site, b.root.xz);
    b.root.y = at.height;
    float d = distance(field_eye(f), b.root);
    bool ranked = rank_kept(f, tile, b, index, band_keep(field_bands(f), (item & ITEM_TUFTS) != 0, d));
    if (!known && (ranked || keep))
        at.cover = root_cover(f, b);
    if (!ranked)
        return 0.0;
    blade_cover(b, at.cover);
    if (!covered_stands(f, tile, b))
        return 0.0;
    float widen = blade_lod(f, item, b, d);
    return b.height > 0.0 ? widen : 0.0;
}

// The ranks of a tile of `ranks` candidate ranks that hold a blade to draw, where it keeps at most the
// share `keep` of them.
public uint kept_ranks(uint ranks, float keep)
{
    return min(uint(ceil(keep * float(ranks))), ranks);
}

// The share of its slide by which a blade swings back and forth by itself.
static const float SWINGS = 0.35;

// The sway (`blade_slid`) of blade `b` of shape `s` in the air of `scene`, or `before` as it swayed in the
// last frame. Each blade swings in a phase of its own.
public float3 blade_sway(Field* f, Blade b, BladeShape s, SceneRoot* scene, bool before)
{
    BladeSway sway = f.sway;
    AirGpu* air = scene.air;
    if (before)
    {
        sway = f.sway_before;
        air = scene.air_before;
    }
    float3 at = b.root + anchor_in_render_space(scene, scene.groups + f.group);
    float own = 1.0 - SWINGS + SWINGS * sin(sway.swing + TWO_PI * pcg_float(b.seed + 14));
    return blade_slid(s, b.height, air_bend(air, at, sway.stiffness) * (sway.slide * b.height * own));
}

// Vertex `k` of a ribbon of `steps` pieces: across (-1 left, 1 right, 0 the tip) and along (0 root,
// 1 tip).
public float2 ribbon_vertex(uint k, uint steps)
{
    return k == 2 * steps ? float2(0.0, 1.0) : float2((k & 1) != 0 ? 1.0 : -1.0, float(k >> 1) / float(steps));
}

// The vertices of its triangle `t`.
public uint3 ribbon_triangle(uint t, uint steps)
{
    uint j = t & ~1u;
    return (t & 1) != 0 ? uint3(j, j + 3, j + 2) : uint3(j, j + 1, t == 2 * steps - 2 ? j + 2 : j + 3);
}

// The lean of a blade of yaw `yaw`, 0 to 2 pi: x its angle from upright at the root, y its
// further bend to the tip, in radians, from the yaw's fractional digits. Most blades stand
// with a soft bend; about one in five lies well over.
float2 blade_lean(float yaw)
{
    float u_bend = frac(yaw * 1.4323945);
    float u_root = frac(yaw * 4.7746483);
    float u2 = u_bend * u_bend;
    return float2(0.08 + 0.32 * u_root, 0.3 + 0.6 * u_bend + 0.9 * u2 * u2);
}

// A blade's width `along` of its length, over its widest: it widens from a narrow root over its
// lower half and then runs to a sharp tip.
float blade_taper(float along)
{
    return (1.0 - along * along) * (ROOT_WIDTH + along * (1.75 - along));
}

// The most a blade turns about its length from its root to its tip, radians.
static const float MOST_TWIST = 1.4;

// What a blade's yaw gives its shape, worked out once for all its vertices: the direction
// across its root on the ground plane (x, z), its lean, how far it turns about its length up to its
// tip, in radians, and the root terms of its arc. It leans toward its left turn.
public struct BladeShape
{
    public float2 across;
    public float2 lean;
    public float twist;
    public float sin_root;
    public float cos_root;
}

public BladeShape blade_shape(float yaw)
{
    BladeShape s;
    s.across = float2(cos(yaw), sin(yaw));
    s.lean = blade_lean(yaw);
    s.twist = MOST_TWIST * (2.0 * frac(yaw * 7.6394373) - 1.0);
    s.sin_root = sin(s.lean.x);
    s.cos_root = cos(s.lean.x);
    return s;
}

// The point `along` the arc of a blade of shape `s` and `height`, from its root.
float3 blade_arc(BladeShape s, float height, float along)
{
    float reach = BLADE_LENGTH * height / s.lean.y;
    float a = s.lean.x + s.lean.y * along;
    float ahead = reach * (s.cos_root - cos(a));
    return float3(-s.across.y * ahead, reach * (sin(a) - s.sin_root), s.across.x * ahead);
}

// How fast that point moves with `along` where wind slides the blade's tip by `slide`.
float3 blade_tangent(BladeShape s, float height, float2 slide, float along)
{
    float length = BLADE_LENGTH * height;
    float a = s.lean.x + s.lean.y * along;
    return float3(slide.x - s.across.y * length * sin(a), length * cos(a), slide.y + s.across.x * length * sin(a));
}

// Its sway where wind slides its tip by `slide` m along x and z: the slide in x and z, and in y the
// factor that then keeps the blade as long as it stands, by a Gauss rule of two points.
public float3 blade_slid(BladeShape s, float height, float2 slide)
{
    float slid = length(blade_tangent(s, height, slide, 0.21132487)) + length(blade_tangent(s, height, slide, 0.78867513));
    return float3(slide.x, 2.0 * BLADE_LENGTH * height / slid, slide.y);
}

// The unit direction across a blade of shape `s` `along` its length: its root's, turned about the arc
// by its twist.
float3 blade_across(BladeShape s, float along)
{
    float a = s.lean.x + s.lean.y * along;
    float turn = s.twist * along;
    float2 ahead = float2(-s.across.y, s.across.x) * cos(a);
    return float3(s.across.x, 0.0, s.across.y) * cos(turn) + float3(ahead.x, -sin(a), ahead.y) * sin(turn);
}

// The point of blade `b` of shape `s` at `at` of a template, `scale` times as wide, swayed by
// `sway`: on the arc of length BLADE_LENGTH times its height that leaves the ground at the
// lean's root angle and turns by its bend toward the tip, the wind shearing it along its
// length.
public float3 blade_point(BladeShape s, Blade b, float scale, float3 sway, float2 at)
{
    float3 bent = (blade_arc(s, b.height, at.y) + float3(sway.x, 0.0, sway.z) * at.y) * sway.y;
    return b.root - float3(0.0, ROOT_DEPTH, 0.0) + bent + blade_across(s, at.y) * (at.x * b.width * scale * blade_taper(at.y));
}

// The unit normal of the face of blade `b` of shape `s` `along` its length, on the side
// `ribbon_triangle` winds toward.
public float3 blade_face_normal(BladeShape s, Blade b, float3 sway, float along)
{
    float3 across = float3(s.across.x, 0.0, s.across.y);
    float turn = s.twist * along;
    return normalize(cross(across, blade_tangent(s, b.height, sway.xz, along))) * cos(turn) - across * sin(turn);
}

// Its shading normal at `at` of a ribbon: its face's, tilted toward the vertex's edge by
// BLADE_ROUNDING, so it rounds across the blade between the edges.
public float3 blade_normal(BladeShape s, Blade b, float3 sway, float2 at)
{
    return normalize(blade_face_normal(s, b, sway, at.y) + blade_across(s, at.y) * (at.x * BLADE_ROUNDING));
}

// How far a ribbon of it, `scale` times as wide and swayed by `sway`, strays from the chord of its root and tip that rays
// trace: the arc's sagitta, the taper's bulge past the chord's edges, and how far its twist lifts them.
public float blade_sag(BladeShape s, Blade b, float scale, float3 sway)
{
    float bend = s.lean.y;
    return BLADE_LENGTH * b.height * sway.y * (1.0 - cos(0.5 * bend)) / bend
        + (0.3 + 0.52 * abs(s.twist)) * b.width * scale;
}

// The cosine and sine of each tuft arm's turn from the blade's yaw.
static const float2 TUFT_TURNS[TUFT_ARMS] = {
    float2(1.0, 0.0),
    float2(0.6234898, 0.7818315),
    float2(-0.2225209, 0.9749279),
    float2(-0.9009689, 0.4338837),
    float2(-0.9009689, -0.4338837),
    float2(-0.2225209, -0.9749279),
    float2(0.6234898, -0.7818315),
};

// The direction across arm `arm` of a tuft of shape `s`, on the ground plane (x, z); the arm
// leans toward its left turn.
float2 tuft_arm(BladeShape s, uint arm)
{
    float2 turn = TUFT_TURNS[arm];
    return float2(s.across.x * turn.x - s.across.y * turn.y, s.across.y * turn.x + s.across.x * turn.y);
}

// Where the tip of a tuft's arm stands from its root, over the tuft's height: outward and up. An arm is as
// long as a blade.
static const float2 TUFT_TIP = float2(0.4227, 0.9393);

// Vertex `k` of tuft `b` of shape `s`, `scale` times as wide, swayed by `sway`, which keeps each arm's
// length: arm `k / 3` of TUFT_ARMS spread evenly from the blade's yaw, its base across the root and its
// tip leaning outward, so the tuft reads from any side and from above.
public float3 tuft_point(BladeShape s, Blade b, float scale, float3 sway, uint k)
{
    float2 arm = tuft_arm(s, k / 3);
    float3 across = float3(arm.x, 0.0, arm.y);
    float3 outward = float3(-arm.y, 0.0, arm.x);
    float3 root = b.root - float3(0.0, ROOT_DEPTH, 0.0);
    uint corner = k % 3;
    if (corner == 2)
    {
        float3 tip = (outward * TUFT_TIP.x + float3(0.0, TUFT_TIP.y, 0.0)) * b.height;
        float3 slid = tip + float3(sway.x, 0.0, sway.z);
        return root + slid * (BLADE_LENGTH * b.height / length(slid));
    }
    return root + across * ((corner == 0 ? -1.2 : 1.2) * b.width * scale);
}

// The unit normal of its arm `arm`, on the side the arm's triangle winds toward.
public float3 tuft_normal(BladeShape s, Blade b, float3 sway, uint arm)
{
    float2 a = tuft_arm(s, arm);
    float3 across = float3(a.x, 0.0, a.y);
    float3 outward = float3(-a.y, 0.0, a.x);
    return normalize(cross(across, float3(sway.x, TUFT_TIP.y * b.height, sway.z) + outward * (TUFT_TIP.x * b.height)));
}

// The blade's colors and roughness, whose words at its vertices the surface reads.
public BladeTone blade_tone(Field* f, Blade b)
{
    return blade_tone(f.palettes[b.palette], b.noise, b.dryness, b.seed + 9, b.tuft + 4, f.tuft_likeness);
}

// How far apart the places across a blade of one number and the next lie in its uvs, and the places
// along one that wears its stand's look and one that doesn't.
static const float NUMBER_APART = 4.0;
static const float STANDS_APART = 2.0;

// What the uv of a point of a blade says, drawn or traced.
public struct BladePlace
{
    float2 at;   // its place across the blade, -1 to 1, and along it
    uint number; // the blade's own, below 256, which its markings go by
    bool stands; // `wears_stand`

    __init(Field* f, Blade b)
    {
        at = float2(0.0);
        number = pcg(b.seed + 17) >> 24;
        stands = wears_stand(f, b);
    }

    __init(float2 uv)
    {
        number = uint(uv.x / NUMBER_APART + 0.5);
        stands = uv.y > 1.5;
        at = uv - uv_of(float2(0.0));
    }

    // The uv of the point at `place` of the same blade.
    float2 uv_of(float2 place)
    {
        return place + float2(NUMBER_APART * float(number), stands ? STANDS_APART : 0.0);
    }
}

// The word of a blade's vertex `along` its length, for one of tone `t`.
public uint tone_word(BladeTone t, float along)
{
    return pack_tone(tone_albedo(t, along), t.roughness);
}

// The word that all of a chord's vertices take: they are too few to run through a blade's colors.
public uint tone_word(BladeTone t)
{
    return pack_tone(tone_whole(t), t.roughness);
}

// The word of the vertices of a tuft grown from blade `b`: it stands for several blades, so it has
// their mean color.
public uint tuft_word(Field* f, Blade b)
{
    PaletteEntry p = f.palettes[b.palette];
    float4 tone = stand_tone(p, b.noise, b.dryness);
    return pack_tone(tone.xyz, tone.w);
}

// The candidates a caster item covers, which emits one cluster of those it keeps: full blades
// (at most 154 vertices and 126 triangles) or chords (192 and 64).
[Host] public static const uint CASTER_SLICE_EXACT = 14;
[Host] public static const uint CASTER_SLICE_CHORD = 64;
// A chord block's cells, which share a stride.
[Host] public static const uint CHORD_BLOCK = 16;
// A chord item's slice: its block in the low four bits, then the cells of its square a side,
// as a power of 2 (0, 1 or 2), then the square in the block, then its run of the chords of
// each of the square's cells.
public static const uint CHORD_SIDE_SHIFT = 4;
public static const uint CHORD_SQUARE_SHIFT = 6;
public static const uint CHORD_RUN_SHIFT = 10;

// How far chords thin with distance past the exact cells, at the far end of the cast range, and then
// again.
[Host] public static const float CHORD_THINNING = 0.75;
[Host] public static const float CHORD_THINNING_AGAIN = 0.5;

// The share of the blades past the exact cells that chords stand for at `cast` m by
// `cast_distance`: all of them at the exact cells' reach, then fewer with distance, under a
// budget term that keeps their number within the field's chords. Each operation rounds alone,
// as in `tile_corner`.
public float chord_keep(Field* f, float cast)
{
    precise float past = cast - f.exact;
    precise float beyond = max(past, 0.0);
    if (beyond <= 0.0)
        return 1.0;
    precise float span = max(f.cast_range - f.exact, 1e-3);
    precise float ramp = saturate(beyond / span);
    precise float once = 1.0 - CHORD_THINNING * ramp;
    precise float again = 1.0 - CHORD_THINNING_AGAIN * ramp;
    precise float thinning = once * again;
    precise float square = beyond * beyond;
    precise float term = f.cast_budget / square;
    precise float budget = 1.0 - exp(-term);
    precise float keep = thinning * budget;
    return keep;
}

// The center of chord block `block` of `tile` on the ground plane, rounded as `tile_corner` is.
public float2 block_center(Field* f, uint tile, uint block)
{
    precise float cell = f.tile_size / float(CELLS);
    precise float2 offset = (float2(cell_place(block * CHORD_BLOCK)) + 2.0) * cell;
    precise float2 center = tile_corner(f, tile) + offset;
    return center;
}

// The ranks one chord of a block whose center lies `cast` m away by `cast_distance` stands for.
public uint chord_stride(Field* f, float cast)
{
    precise float blades = 1.0 / max(chord_keep(f, cast), 1e-6);
    return clamp(uint(round(blades)), 1u, f.ranks);
}

// The stride of chord block `block` of `tile`.
public uint block_stride(Field* f, uint tile, uint block)
{
    return chord_stride(f, cast_distance(f, block_center(f, tile, block)));
}

// The cells of the squares a block's chord items cover, when each of its cells has `chords`
// chords: as few as hold up to CASTER_SLICE_CHORD of them.
public uint chord_square_cells(uint chords)
{
    return chords > 16 ? 1 : chords > 4 ? 4 : 16;
}

// The block of chord item slice `slice`.
public uint chord_item_block(uint slice)
{
    return slice & 15;
}

// Candidate `lane` of caster item `item` of `tile`: its index in the tile. An exact item's
// slice is its cell and 256 times its residue: its ranks are the residue's, one square of the
// cell's strata. A chord item's lanes run its square's cells in order, a run of each one's
// chords. Chord `j` of a cell stands for the stride of ranks from `j` strides and traces one of
// them at random: a stride that shares a factor with the strata's squares would otherwise put
// every chord in a few squares. A pick past the cell's ranks traces nothing, so a last stride
// the ranks do not fill is traced in proportion. `stride` is the ranks the candidate stands for.
public uint caster_candidate(Field* f, uint tile, uint item, uint lane, out uint stride)
{
    uint slice = item_slice(item);
    stride = 1;
    if ((item & ITEM_EXACT) != 0)
        return (slice / CELL_COUNT + lane * f.strata * f.strata) * CELL_COUNT + slice % CELL_COUNT;
    uint block = chord_item_block(slice);
    uint cells = 1u << (2 * ((slice >> CHORD_SIDE_SHIFT) & 3));
    uint run = CASTER_SLICE_CHORD / cells;
    uint cell = block * CHORD_BLOCK + ((slice >> CHORD_SQUARE_SHIFT) & 15) * cells + lane / run;
    uint chord = (slice >> CHORD_RUN_SHIFT) * run + lane % run;
    stride = block_stride(f, tile, block);
    // Seeded by the tile's place in the world, as its blades are, so the window's moves keep it.
    int2 w = tile_world(f, tile);
    uint pick = pcg(pcg(pcg(pcg(uint(w.x)) + uint(w.y)) + cell) + chord) % stride;
    return (chord * stride + pick) * CELL_COUNT + cell;
}

// The width's scale of a chord that stands for `stride` blades, whose root tapers as a blade's.
public float chord_width(uint stride)
{
    return CHORD_WIDTH / ROOT_WIDTH * min(float(stride), WIDEN_MAX);
}

// The share of the blades `cast` m away by `cast_distance` that rays meet, by the area of what they trace.
public float traced_share(Field* f, float cast)
{
    if (cast >= f.cast_range)
        return 0.0;
    return cast_share(f.cast_fade, f.cast_range, cast) * min(WIDEN_MAX * chord_keep(f, cast), 1.0);
}

// Whether blade `b` wears the look of a stand of its kind, for as many as rays don't meet where it
// stands: the whole of it, however far it leans.
public bool wears_stand(Field* f, Blade b)
{
    return pcg_float(b.seed + 16) >= traced_share(f, cast_distance(f, b.root.xz));
}

// Whether rays trace blade `b`, whose distance by `cast_distance` is `cast`: all of them to
// `cast_fade`, none from `cast_range`, and a share falling smoothly between.
public bool blade_traced(Field* f, Blade b, float cast)
{
    return cast < f.cast_range && pcg_float(b.seed + 15) < cast_share(f.cast_fade, f.cast_range, cast);
}
