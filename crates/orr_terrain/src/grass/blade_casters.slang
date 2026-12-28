// What rays trace of the blade field: one workgroup per caster item derives its candidates
// and emits those the cover grows and the cast range's fade keeps as one cluster of the entry,
// with the cluster topology of that many: an exact cell's blades as they are drawn, and
// elsewhere one-triangle chords, but for the blades of exact cells. The draw's distance bands
// thin none of them. Each vertex's word is its blade's color, as the draw's linked geometry
// gives a drawn triangle.
#include "orr_root.h"
import orr_terrain.grass.blades;
import orr_terrain.grass.palette;
import orr_scene.producer;
import orr_scene.tables;
import orr_scene.visibility;

struct Root
{
    SceneRoot* scene;
    Field* field;
}
ORR_ROOT(Root);

groupshared uint alive[2];
groupshared uint first_vertex;

[shader("compute")]
[numthreads(CASTER_SLICE_CHORD, 1, 1)]
void main(uint3 group: SV_GroupID, uint lane: SV_GroupThreadID)
{
    Field* f = root.field;
    uint index = grid_index(group);
    if (index >= min(f.counts[FIELD_CASTER_ITEMS], f.caster_capacity))
        return;
    uint item = f.caster_items[index];
    bool exact = (item & ITEM_EXACT) != 0;
    uint size = exact ? CASTER_SLICE_EXACT : CASTER_SLICE_CHORD;
    uint tile = item_tile(item);
    uint stride;
    uint blade = caster_candidate(f, tile, item, lane, stride);
    if (lane < 2)
        alive[lane] = 0;
    GroupMemoryBarrierWithGroupSync();

    Blade b = Blade();
    float cast = 0.0;
    // An exact cell's blades are traced as they are drawn; a chord stands for the rest, but
    // for the blades of exact cells.
    bool own = exact || (item & ITEM_TUFTS) != 0 || !cell_exact(f, tile, blade % CELL_COUNT);
    if (lane < size && blade / CELL_COUNT < f.tile_ranks[tile] && own)
    {
        b = field_blade(f, tile, blade);
        float d = cast_distance(f, b.root.xz);
        if (blade_traced(f, b, d) && blade_stands(f, tile, b, blade, 1.0))
            cast = exact ? 1.0 : chord_width(stride);
        if (cast > 0.0)
            InterlockedOr(alive[lane >> 5], 1u << (lane & 31));
    }
    GroupMemoryBarrierWithGroupSync();

    uint count = countbits(alive[0]) + countbits(alive[1]);
    if (count == 0)
        return;
    ProducerBatch batch = root.scene.batches[f.producer];
    uint steps = exact ? FULL_STEPS : 1;
    uint per = 2 * steps + 1;
    if (lane == 0)
        first_vertex = alloc_vertices(batch, count * per);
    GroupMemoryBarrierWithGroupSync();

    if (first_vertex == NO_ROOM)
        return;
    if (cast > 0.0)
    {
        uint below = lane < 32 ? countbits(alive[0] & ((1u << lane) - 1)) : countbits(alive[0]) + countbits(alive[1] & ((1u << (lane - 32)) - 1));
        BladeShape shape = blade_shape(b.yaw);
        float3 sway = blade_sway(f, b, shape, root.scene, root.scene.air);
        BladeTone tone = blade_tone(f, b);
        BladePlace place = BladePlace(f, b);
        // A chord's normal is its triangle's.
        float3 across = float3(shape.across.x, 0.0, shape.across.y);
        float3 chord = normalize(cross(across, blade_point(shape, b, 0.0, sway, float2(0.0, 1.0)) - blade_point(shape, b, 0.0, sway, float2(0.0))));
        for (uint k = 0; k < per; k++)
        {
            float2 at = ribbon_vertex(k, steps);
            uint v = first_vertex + below * per + k;
            batch.positions[v] = blade_point(shape, b, cast, sway, at);
            // Traced blades shade by their faces' normals, unrounded.
            float3 n = exact ? blade_face_normal(shape, b, sway, at.y) : chord;
            batch.attrs[v] = producer_attributes(n, place.uv_of(at));
            batch.vertex_user[v] = exact ? tone_word(tone, at.y) : tone_word(tone);
        }
    }
    if (lane == 0)
    {
        // Built from its own blades: a template knows nothing of where they stand, and rays pay
        // for that at every cluster they enter.
        TopologyGpu t = batch.topologies[(exact ? 0 : CASTER_SLICE_EXACT) + count - 1];
        emit_direct_cluster(batch, t.tri_count, count * per, first_vertex, t.triangles, MATERIAL_TRACED, 0);
    }
}
