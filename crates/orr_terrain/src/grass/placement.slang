// Chooses the patches a field stands as this frame and places them. All of it is chosen anew each
// frame from the ground, the cover and the eye.
//
// The biggest patches cover the ground about the eye out to the field's range. One stands with all
// its blades where it is far enough off, the ground under it is flat enough and the cover changes
// little enough across it. Else it stands with some or none of them and leaves a share of its ground
// to patches of half its size, and those to smaller ones again. On these lattices a patch of the next
// size down has its middle either on one of the bigger ones or halfway between two, and the profiles
// of the patches are such that it is to cover what that one leaves, or the mean of what the two do.
// So where sizes meet, their shares add up to the whole.
//
// A patch keeps its slot, and so its copy in the scene, for as long as it stands: slots are found by
// hashing where the patch stands in the world.
#include "orr_root.h"
import orr_scene;
import orr_shaders.math;
import orr_shaders.random;
import orr_terrain.grass.blades;
import orr_terrain.grass.inputs;
import orr_terrain.grass.palette;

// How far in m the ground may stand off a patch's plane near the eye: about as far as a blade's
// skirt reaches below it. Farther off it is `OFF_FAR` for each `Field.near` of distance, about a
// pixel.
static const float OFF = 0.03;
static const float OFF_FAR = 0.05;
// How far the cover may differ from one that changes evenly across a patch.
static const float BREAK = 0.35;
// The part of `Field.near` within which the edge of the cover, or of a clearing, is a blade's own:
// rays test the blades of the patches on it one by one.
static const float TESTED = 0.5;
// The part of the way to the range at which grass starts to thin out toward it.
static const float THINNING = 0.85;
// The slots a patch looks for its own among.
static const uint PROBES = 24;
// The least share of the ground that is left to smaller patches: less than a step of theirs shows.
static const float LEAST_LEFT = 1.0 / 64.0;

struct Root
{
    SceneRoot* scene;
    Field* field;
    uint level;             // the one a pass chooses the patches of
    uint fresh;             // 1 in the field's first frame
    uint64_t _pad0;
}
ORR_ROOT(Root);

// The index of the patch `place` of level `l` in its window, or ~0 outside it.
uint cell_of(Level l, int2 place)
{
    int2 at = place - int2(l.first_x, l.first_z);
    if (any(at < 0) || at.x >= int(l.side_x) || at.y >= int(l.side_z))
        return ~0u;
    return l.cells + uint(at.y) * l.side_x + uint(at.x);
}

// What the patch `place` of level `l` leaves of its ground to smaller ones.
float left_by(Field* f, Level l, int2 place)
{
    uint cell = cell_of(l, place);
    return cell != ~0u ? f.left[cell] : 0.0;
}

// The middle of the patch `place` of `level`, in the field's space: every other row is moved along
// by half the spacing. Exact, since the world's lattice is one of eighths of a m.
float2 patch_middle(Field* f, uint level, int2 place)
{
    int2 along = int2(4 * int(SPACING) * place.x + 2 * int(SPACING) * (place.y & 1), int(ROW_QUARTERS) * place.y);
    return float2(along * (1 << level) - 8 * int2(f.origin_x, f.origin_z)) / 8.0;
}

// What lies under a patch, from nine points about its middle.
struct Ground
{
    float height;           // m: of the plane through it at the patch's middle
    float2 slope;
    float off;              // m: how far the ground stands off the plane
    float density;          // of the cover, on average, with the clearings
    float broken;           // how far it differs from one that changes evenly
}

// The plane through nine values three by three, `arm` apart: their mean and its slope.
float3 plane_through(float v[9], float arm)
{
    float3 p = float3(0.0);
    for (uint i = 0; i < 9; i++)
        p += v[i] * float3(1.0 / 9.0, (float2(i % 3, i / 3) - 1.0) / (6.0 * arm));
    return p;
}

// How far the farthest of the values stands off that plane.
float off_plane(float v[9], float3 p, float arm)
{
    float off = 0.0;
    for (uint i = 0; i < 9; i++)
        off = max(off, abs(v[i] - p.x - dot(p.yz, (float2(i % 3, i / 3) - 1.0) * arm)));
    return off;
}

// `away` is the distance over `Field.near`.
Ground ground_under(Field* f, Level l, float size, float2 middle, float away)
{
    Ground g;
    float heights[9];
    for (uint i = 0; i < 9; i++)
        heights[i] = Site.height(f.site, middle + (float2(i % 3, i / 3) - 1.0) * size);
    float3 plane = plane_through(heights, size);
    g.height = plane.x;
    g.slope = plane.yz;
    g.off = off_plane(heights, plane, size);

    float2 lo = middle - l.reach;
    float2 hi = middle + l.reach;
    float2 span = Site.density_span(f.site, lo, hi);
    bool cleared = span.y > 0.0 && any_clearing(f, lo, hi);
    if (cleared)
        span.x = 0.0;
    g.density = 0.5 * (span.x + span.y);
    g.broken = cleared && away < TESTED ? 1.0 : 0.5 * (span.y - span.x);
    if (g.broken < 0.1)
        return g;
    float densities[9];
    float least = 1.0;
    float most = 0.0;
    for (uint i = 0; i < 9; i++)
    {
        float2 at = middle + (float2(i % 3, i / 3) - 1.0) * size;
        densities[i] = saturate(Site.cover(f.site, at).density);
        if (cleared)
            densities[i] *= clearings_at(f, at, heights[i], f.tallest).x;
        least = min(least, densities[i]);
        most = max(most, densities[i]);
    }
    // What none of the points met counts as well, such as a path between them.
    float3 cover = plane_through(densities, size);
    g.density = cover.x;
    if (!cleared || away >= TESTED)
        g.broken = max(off_plane(densities, cover, size), max(least - span.x, span.y - most));
    return g;
}

// The slot of the patch `place` of `level`: the one it had in the last frame, or one that stood
// empty in it. ~0 where it finds none.
uint take_slot(Field* f, uint level, int2 place)
{
    uint first = pcg(pcg(uint(place.x) * LEVELS + level) + uint(place.y)) % f.slots;
    for (uint i = 0; i < PROBES; i++)
    {
        uint slot = (first + i) % f.slots;
        Patch p = f.patches[slot];
        if (p.seen + 1 == f.frame && p.x == place.x && p.z == place.y && p.level == level)
        {
            f.patches[slot].seen = f.frame;
            return slot;
        }
    }
    for (uint i = 0; i < PROBES; i++)
    {
        uint slot = (first + i) % f.slots;
        uint seen = f.patches[slot].seen;
        if (seen + 1 >= f.frame)
            continue;
        uint was;
        InterlockedCompareExchange(f.patches[slot].seen, seen, f.frame, was);
        if (was != seen)
            continue;
        f.patches[slot].x = place.x;
        f.patches[slot].z = place.y;
        f.patches[slot].level = level;
        return slot;
    }
    return ~0u;
}

float3x4* transforms(Field* f, bool previous)
{
    GroupGpu* g = root.scene.groups + f.group;
    return (float3x4*)(previous ? g.previous : g.current);
}

// Has the copy in `slot` show `model` on the ground `g` about `middle`, its blades scaled by `scale`
// and leaning with the wind.
void place_copy(Field* f, uint slot, uint model, Ground g, float2 middle, float size, float turn, float scale)
{
    choose_model(root.scene, f.copies + slot, model);
    float2 along = float2(cos(turn), sin(turn));
    float2 across = float2(-along.y, along.x);
    float3 x = size * float3(along.x, dot(g.slope, along), along.y);
    float3 z = size * float3(across.x, dot(g.slope, across), across.y);
    for (uint k = 0; k < 2; k++)
    {
        // The lean slides a blade's points sideways by their height and keeps its length.
        float2 lean = wind_lean(f, k == 0 ? f.wind : f.wind_before, middle);
        float3 y = float3(lean.x, 1.0, lean.y) * (size * scale / sqrt(1.0 + dot(lean, lean)));
        transforms(f, k == 1)[slot] = affine(transpose(float3x3(x, y, z)), float3(middle.x, g.height, middle.y));
    }
}

// Decides on the patch `place` of `level`, to which the bigger ones leave `left` of its ground.
void visit(Field* f, uint level, int2 place, float left)
{
    Level l = f.levels[level];
    float size = level_size(level);
    float2 middle = patch_middle(f, level, place);
    float2 eye = float2(f.eye_x, f.eye_z);
    float distance = length(middle - eye);
    if (distance >= f.range || left < LEAST_LEFT)
        return;

    // How far off it is in doublings of the distance to which its size stands on level ground.
    float away = length(float2(distance, Site.height(f.site, middle) - f.eye_y)) * f.selection.strain / f.near;
    float farther = log2(away / size);
    // Whether it would take its ground, and whether it must for all that the cover changes under it,
    // since the patches it would leave it to are too small for that to show. Bent ground shows at
    // any size: a patch far off it hangs in the air or lies buried.
    float would = level < 2 ? 1.0 : smoothstep(-1.4, -1.0, farther);
    float must = level == 0 ? 1.0 : smoothstep(0.6, 1.0, farther);
    float share = 0.0;
    Ground g = Ground();
    if (max(would, must) > 0.0)
    {
        g = ground_under(f, l, size, middle, away);
        would *= 1.0 - smoothstep(0.6, 1.0, g.broken / BREAK);
        float fits = level == 0 ? 1.0 : 1.0 - smoothstep(0.6, 1.0, g.off / max(OFF, OFF_FAR * away));
        share = min(left, max(would, must) * fits);
        if (left - share < LEAST_LEFT)
            share = left;
    }
    if (level > 0 && left > share)
    {
        f.left[cell_of(l, place)] = left - share;
        uint n;
        InterlockedAdd(f.selection.split[level].count, 1, n);
        f.split[l.cells + n] = place;
        // A workgroup of `refine` for every eight.
        if (n % 8 == 0)
            InterlockedAdd(f.selection.split[level].x, 1);
    }
    if (share <= 0.0 || g.density <= 0.0)
        return;

    Cover cover = Site.cover(f.site, middle);
    PaletteEntry p = f.palettes[min(uint(max(cover.palette, 0.0) + 0.5), f.palette_count - 1)];
    float noise = palette_patch_noise(p, field_world(f, middle), cover.dryness);
    float scale = cover.height * stand_height_scale(p, noise, cover.dryness) * stand_unevenness(f, middle);
    if (scale <= 0.0)
        return;

    uint seed = pcg(pcg(uint(place.x) * LEVELS + level) + uint(place.y));
    float stands = share * stand_thickness(f, middle) * (1.0 - smoothstep(THINNING * f.range, f.range, distance));
    bool tested = g.broken >= BREAK && away < TESTED;
    // Rounded up or down by chance, so that the patches' shares are the cover's on average.
    uint shown = min(uint(stands * g.density * float(l.steps) + pcg_float(seed + 1)), l.steps);
    if (!tested && shown == 0)
        return;
    InterlockedAdd(f.selection.standing, 1);
    uint slot = take_slot(f, level, place);
    if (slot == ~0u)
        return;
    f.patches[slot].share = stands;
    uint model = l.models + pcg(seed + 2) % l.variants * (l.steps + 1) + (tested ? l.steps : shown - 1);
    place_copy(f, slot, f.models[model], g, middle, size, 2.0 * PI * pcg_float(seed + 3), scale);
}

// Empties what the frame's passes fill, a thread per patch of the levels' windows. In the field's
// first frame it empties the slots too.
[shader("compute")]
[numthreads(64, 1, 1)]
void begin(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    if (id.x < f.cells)
        f.left[id.x] = 0.0;
    if (root.fresh != 0 && id.x < f.slots)
        f.patches[id.x] = Patch();
    if (id.x != 0)
        return;
    for (uint level = 0; level < LEVELS; level++)
    {
        Split none = { 0, 1, 1, 0 };
        f.selection.split[level] = none;
    }
    f.selection.standing = 0;
    if (root.fresh != 0)
        f.selection.strain = 1.0;
}

// The biggest patches, a thread each.
[shader("compute")]
[numthreads(64, 1, 1)]
void biggest(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    Level l = f.levels[root.level];
    if (id.x < l.side_x * l.side_z)
        visit(f, root.level, int2(l.first_x, l.first_z) + int2(id.x % l.side_x, id.x / l.side_x), 1.0);
}

// The patches half the size of ones that left some of their ground: for each, the one on its middle
// and the six halfway to the patches about it.
[shader("compute")]
[numthreads(64, 1, 1)]
void refine(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    uint bigger = root.level + 1;
    Level l = f.levels[bigger];
    uint k = id.x % 8;
    if (id.x / 8 >= f.selection.split[bigger].count || k == 7)
        return;
    int2 from = f.split[l.cells + id.x / 8];
    float left = left_by(f, l, from);
    int odd = from.y & 1;
    int2 place = int2(2 * from.x + odd, 2 * from.y);
    if (k > 0)
    {
        // To the right or the left, in its row, the next or the one before.
        int right = int(k & 1);
        int row = k <= 2 ? 0 : k <= 4 ? 1 : -1;
        int2 other = from + (row == 0 ? int2(2 * right - 1, 0) : int2(right - 1 + odd, row));
        place += row == 0 ? int2(2 * right - 1, 0) : int2(right - 1, row);
        float others = left_by(f, l, other);
        // Of the two it lies between, the first that left any visits it.
        if (others > 0.0 && (other.y < from.y || (other.y == from.y && other.x < from.x)))
            return;
        left = 0.5 * (left + others);
    }
    visit(f, root.level, place, left);
}

// Hides the copies in the slots where nothing stands, a thread each, and has the next frame's
// patches grow sooner where this one's did not all find a slot.
[shader("compute")]
[numthreads(64, 1, 1)]
void hide(uint3 id: SV_DispatchThreadID)
{
    Field* f = root.field;
    if (id.x < f.slots && f.patches[id.x].seen != f.frame)
    {
        transforms(f, false)[id.x] = float3x4(0.0);
        transforms(f, true)[id.x] = float3x4(0.0);
    }
    if (id.x != 0)
        return;
    float full = float(f.selection.standing) / float(f.most);
    float strain = f.selection.strain;
    f.selection.strain = full > 1.0 ? strain * 1.1 : full < 0.75 ? max(strain / 1.02, 1.0) : strain;
}
