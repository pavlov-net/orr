// A scene's producer figures for a frame's statistics: `sum` adds up what the set entries of
// the producer table emitted, dropped and built, after the frame's builds.
#include "orr_root.h"
import orr_scene.producer;
import orr_scene.tessellation;
import orr_scene.tables;

// The sums over a scene's set entries, as `ProducerStats` and `TessellationStats` name them.
struct ProducerFigures
{
    uint entries;
    uint clusters;
    uint cluster_capacity;
    uint dropped_clusters;
    uint vertices;
    uint vertex_capacity;
    uint dropped_vertices;
    uint segments;
    uint segment_capacity;
    uint dropped_segments;
    uint refused;
    uint built;
    uint tessellated;        // tessellated entries, which the fields below cover
    uint patches;
    uint subpatches;
    uint batched;
    uint split_dropped;
    uint dice_dropped;
    uint weld_dropped;
    uint unseen_edges;
    uint welded;
    float lowest_rate_scale; // of the tessellated entries; unset without one
}

struct FiguresRoot
{
    SceneRoot* scene;
    ProducerFigures* figures;
}
ORR_ROOT(FiguresRoot);

static const uint GROUP = 128;

groupshared ProducerFigures parts[GROUP];

void add(inout ProducerFigures a, ProducerFigures b)
{
    if (b.tessellated != 0)
        a.lowest_rate_scale = a.tessellated != 0 ? min(a.lowest_rate_scale, b.lowest_rate_scale) : b.lowest_rate_scale;
    a.entries += b.entries;
    a.clusters += b.clusters;
    a.cluster_capacity += b.cluster_capacity;
    a.dropped_clusters += b.dropped_clusters;
    a.vertices += b.vertices;
    a.vertex_capacity += b.vertex_capacity;
    a.dropped_vertices += b.dropped_vertices;
    a.segments += b.segments;
    a.segment_capacity += b.segment_capacity;
    a.dropped_segments += b.dropped_segments;
    a.refused += b.refused;
    a.built += b.built;
    a.tessellated += b.tessellated;
    a.patches += b.patches;
    a.subpatches += b.subpatches;
    a.batched += b.batched;
    a.split_dropped += b.split_dropped;
    a.dice_dropped += b.dice_dropped;
    a.weld_dropped += b.weld_dropped;
    a.unseen_edges += b.unseen_edges;
    a.welded += b.welded;
}

// The figures of producer entry `i`, which is set.
ProducerFigures entry_figures(SceneRoot* s, uint i)
{
    ProducerBatch* b = s.batches + i;
    ProducerStateGpu* st = s.producer_state + i;
    uint clusters = b.cluster_count[0];
    uint vertices = b.vertex_count[0];
    // Only a strand entry counts segments.
    uint segments = b.segment_count != nullptr ? b.segment_count[0] : 0;
    ProducerFigures f = ProducerFigures();
    f.entries = 1;
    f.clusters = min(clusters, b.max_clusters);
    f.cluster_capacity = b.max_clusters;
    // Direct clusters past their room took no cluster of the batch.
    uint direct = b.direct_count != nullptr ? b.direct_count[0] : 0;
    f.dropped_clusters = clusters - f.clusters + direct - min(direct, b.max_direct_clusters);
    f.vertices = min(vertices, b.max_vertices);
    f.vertex_capacity = b.max_vertices;
    f.dropped_vertices = vertices - f.vertices;
    f.segments = min(segments, b.max_segments);
    f.segment_capacity = b.max_segments;
    f.dropped_segments = segments - f.segments;
    f.refused = st.refused;
    f.built = st.clusters;
    if (s.producers[i].tessellated != 0)
    {
        TessStateGpu* t = s.tess_state + i;
        f.tessellated = 1;
        f.patches = t.patches;
        f.subpatches = t.subpatches;
        f.batched = t.batched;
        f.split_dropped = t.split_dropped;
        f.dice_dropped = t.dice_dropped;
        f.weld_dropped = t.weld_dropped;
        f.unseen_edges = t.unseen;
        f.welded = t.welded;
        f.lowest_rate_scale = t.rate_scale;
    }
    return f;
}

// One workgroup. Thread `t` sums entries `t`, `t + GROUP` and so on; thread 0 then adds the
// threads' sums and writes the scene's.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void sum(uint t: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    ProducerFigures f = ProducerFigures();
    for (uint i = t; i < s.producer_capacity; i += GROUP)
    {
        // An unset entry is all zero.
        if (s.batches[i].cluster_count != nullptr)
            add(f, entry_figures(s, i));
    }
    parts[t] = f;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0)
        return;
    for (uint j = 1; j < GROUP; j++)
        add(f, parts[j]);
    *root.figures = f;
}
