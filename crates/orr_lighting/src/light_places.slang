// Lights by place: for each cell of a hash grid over the scene, the lights whose shadow rays have
// lately reached surfaces there, and samples drawn from them each frame, for the vertices of paths
// that no screen tile's local sampler serves. The grid is the world cache's (`cache_cell`), some
// levels coarser. A cell's samples keep their density in the light set's own selection, which BSDF
// rays weigh against at every vertex alike, and beside it how much more often the cell draws them
// (`drawn_ratio`), by which resampling alone divides.
module light_places;

import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_scene.material;
import orr_scene.lights;
import orr_scene.tables;
import orr_lighting.light_sampling;
import orr_lighting.world_cache;

/// Lights one cell holds.
[Host] public static const uint PLACE_LIGHTS = 32;
/// Samples one cell draws each frame.
[Host] public static const uint PLACE_DRAWS = 64;
/// Surfaces of a cell it remembers.
[Host] public static const uint PLACE_POINTS = 4;

// The code of no direction's normal.
public static const uint PLACE_NO_NORMAL = 0x80008000;

// The least share of a light a cell takes to reach it.
public static const float PLACE_SEEN_MIN = 0.05;

public struct PlaceCell
{
    // First, for `place_samples`: MSL takes no address of a field.
    LightSample samples[PLACE_DRAWS];
    // Per slot the light's feedback id plus 1, 0 for none; how many shadow rays toward it this frame
    // (low 16 bits), and how many reached it (high 16); and both summed over earlier frames, each
    // frame's fading by `keep`.
    uint ids[PLACE_LIGHTS];
    uint fed[PLACE_LIGHTS];
    float weights[PLACE_LIGHTS];
    float tries[PLACE_LIGHTS];
    // Frames since a light was fed.
    uint age;
    // Share of the samples drawn from the cell's lights; 0 for a cell without samples.
    float share;
    uint2 _pad;
    // Surfaces that lately fed it: render-space points, and in w their normals
    // (`oct_encode_snorm16`) less a half turn of the bits, 0 for none.
    uint4 points[PLACE_POINTS];
}

/// Pixels per side of a `BounceTile`.
[Host] public static const uint BOUNCE_TILE = 16;
/// Units per 1 of a `BounceTile`'s sums, whose terms stop at BOUNCE_MOST.
public static const float BOUNCE_UNITS = 4096.0;
static const float BOUNCE_MOST = 64.0;

// A tile of a view and the noise of its paths, in pre-exposed luminance.
public struct BounceTile
{
    // This frame's paths, and their summed direct light, its square and the square of the light
    // past their first vertex, as if every path went on.
    uint4 sums;
    // Their means over earlier frames, and in w the share of the tile's diffuse paths to go on.
    float4 means;
}

uint bounce_units(float x, uint random)
{
    return uint(min(x, BOUNCE_MOST) * BOUNCE_UNITS + pcg_float(random));
}

// The share of the diffuse paths of `pixel`'s tile that go on past their first vertex; 1 without
// tiles.
public float bounce_share(LightPlacesGpu* c, uint2 pixel)
{
    if (c == nullptr || c.bounce == nullptr)
        return 1.0;
    uint2 t = pixel / BOUNCE_TILE;
    return c.bounce[t.y * c.bounce_columns + t.x].means.w;
}

// Adds a path of `pixel` whose first vertex took `direct` and whose later ones brought `bounced`.
public void bounce_add(LightPlacesGpu* c, uint2 pixel, float direct, float bounced)
{
    if (c == nullptr || c.bounce == nullptr || !isfinite(direct + bounced))
        return;
    uint2 t = pixel / BOUNCE_TILE;
    BounceTile* tile = c.bounce + t.y * c.bounce_columns + t.x;
    uint h = asuint(direct) ^ pcg(asuint(bounced) ^ pixel.x);
    direct = max(direct, 0.0);
    bounced = max(bounced, 0.0);
    atomic_add_at(tile.sums, 0, 1u);
    atomic_add_at(tile.sums, 1, bounce_units(direct, h));
    atomic_add_at(tile.sums, 2, bounce_units(direct * direct, h + 1));
    atomic_add_at(tile.sums, 3, bounce_units(bounced * bounced * tile.means.w, h + 2));
}

public struct LightPlacesGpu
{
    // The view's tiles, `bounce_columns` to a row; null for none.
    BounceTile* bounce;
    uint bounce_columns;
    uint _pad;
    uint* checks;                // the check of the cell's key; 0 = empty
    PlaceCell* cells;
    uint mask;                   // the cells less 1
    uint up;                     // levels above the world cache's cells
    // Chances in 2^-32 that a shadow ray of a view path's first vertex, and of any other, feeds.
    uint feed_first;
    uint feed_later;
}

// The lights by place of the view whose paths read the world cache `cache`; null for none.
public LightPlacesGpu* light_places(WorldCacheGpu* cache)
{
    if (cache == nullptr)
        return nullptr;
    return (LightPlacesGpu*)cache.places;
}

// The key of the cell for a surface at render-space `p` with normal `n`, `u` blending levels and
// jittering the point across one cell.
uint2 place_key(LightPlacesGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 n, float3 u)
{
    CacheCell cell = cache_cell(cache, s, p, n, u, false);
    CacheCell coarse;
    if (cache_cell_up(cache, s, cell, p, n, c.up, u.xy, coarse))
        return coarse.key;
    return cell.key;
}

float3 place_draw(uint h)
{
    uint3 r = pcg3d(uint3(h, h ^ 0x706c6163u, h * 0x9E3779B1u));
    return float3(unit_float(r.x), unit_float(r.y), unit_float(r.z));
}

// The samples the cell of a surface at `p` with normal `n` drew this frame, or null.
public LightSample* place_samples(LightPlacesGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 n, uint random)
{
    uint slot;
    if (!slot_find(c.checks, c.mask, place_key(c, cache, s, p, n, place_draw(random)), slot))
        return nullptr;
    PlaceCell* cell = c.cells + slot;
    if (!(cell.share > 0.0))
        return nullptr;
    return (LightSample*)cell;
}

// The cell of a surface at `p` with normal `n`, or null.
public PlaceCell* place_cell(LightPlacesGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 n, uint random)
{
    uint slot;
    if (!slot_find(c.checks, c.mask, place_key(c, cache, s, p, n, place_draw(random)), slot))
        return nullptr;
    return c.cells + slot;
}

// How much of light `id` reaches the surfaces of cell `cell` as far as its shadow rays tell: a half
// for a light they never tried.
public float place_visibility(PlaceCell* cell, uint id)
{
    uint home = pcg(id);
    for (uint i = 0; i < PLACE_LIGHTS; i++)
    {
        uint k = (home + i) % PLACE_LIGHTS;
        uint held = cell.ids[k];
        if (held == id + 1)
            return max((cell.weights[k] + 0.5) / (cell.tries[k] + 1.0), PLACE_SEEN_MIN);
        if (held == 0)
            break;
    }
    return 0.5;
}

// Tells the cell of a surface at `p` with normal `n` whether light `id` `reached` it.
public void place_feed(LightPlacesGpu* c, WorldCacheGpu* cache, SceneRoot* s, float3 p, float3 n, uint id, bool reached, uint random)
{
    uint slot;
    if (!slot_insert(c.checks, c.mask, place_key(c, cache, s, p, n, place_draw(random)), slot))
        return;
    PlaceCell* cell = c.cells + slot;
    cell.points[pcg(random) % PLACE_POINTS] = uint4(asuint(p), oct_encode_snorm16(n) ^ PLACE_NO_NORMAL);
    uint home = pcg(id);
    for (uint i = 0; i < PLACE_LIGHTS; i++)
    {
        uint k = (home + i) % PLACE_LIGHTS;
        uint held = cell.ids[k];
        if (held == 0)
            InterlockedCompareExchange(cell.ids[k], 0u, id + 1, held);
        if (held == 0 || held == id + 1)
        {
            InterlockedAdd(cell.fed[k], reached ? 0x10001u : 1u);
            return;
        }
    }
}
