// The acceleration structures of producer entries, built on the frame's list after scene
// compute. `templates` writes an entry's template builds the frame it is set; `begin`
// clears what an entry's build counts and sizes the cluster kernels' grid to the batch they
// read; `strands` checks a strand entry's segments, bounds them and writes either the index
// list of its swept-sphere BLAS or its tube batch and that grid; `points` checks a point
// entry's points, bounds them and writes its box BLAS's boxes; `records` checks each
// cluster of the batch the entry builds from, writes its box and the entry's, and writes an
// instantiation of its topology's template or a direct CLAS build; `keys` lists the built clusters,
// `sort_blocks` and `merge` sort the list by place and `list_clas` lists its CLAS; `seal` writes
// the entry's cluster BLAS record; `finish` keeps the BLAS in the entry's state. One root per
// entry, and one per merge. `records`, `keys`, `merge` and `list_clas` run one thread per emitted
// cluster over the grid, `sort_blocks` one workgroup per block of them and `strands` one thread
// per segment of the entry's room; the others run one workgroup per entry.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_scene.producer;
import orr_scene.material;
import orr_scene.hit;
import orr_shaders.trace;
import orr_gpu.rtas;
import orr_scene.tables;
import orr_scene.visibility;

// `ProducerBuildGpu.counts`.
static const uint BUILD_TEMPLATES = 0;
static const uint BUILD_INSTANTIATED = 1;
static const uint BUILD_DIRECT = 2;
static const uint BUILD_BLAS = 3;
static const uint BUILD_CLAS = 4;
static const uint BUILD_TUBE_CLUSTERS = 5;  // the tube batch's cluster count
static const uint BUILD_TUBE_VERTICES = 6;  // the tube batch's vertex count
static const uint BUILD_GRID = 8;           // three words: the workgroups of a thread per cluster
static const uint BUILD_BLOCKS = 11;        // three words: `sort_blocks`' workgroups
static const uint BUILD_COUNTS = 16;

// `ProducerBuildGpu.refs`: a cluster's build record, DIRECT_REF for the direct array.
static const uint REF_NONE = 0xffffffff;
static const uint DIRECT_REF = 0x80000000;

// An entry's build memory. Results of the implicit builds land in blocks the CPU sized
// for the entry's capacities.
struct ProducerBuildGpu
{
    uint8_t* template_records;
    uint8_t* instantiate_records;
    uint8_t* direct_records;
    uint8_t* blas_record;
    uint64_t* templates;     // per topology: its template
    uint64_t* instantiated;  // per instantiation record: its CLAS
    uint64_t* direct;        // per direct record: its CLAS
    uint64_t* clas;          // the CLAS the entry's BLAS holds
    uint64_t* blas;          // the BLAS record's result
    uint* refs;              // per cluster
    uint3* order[2];         // per built cluster: its key and index; merges go between the two
    uint* counts;            // BUILD_*
    float3* curve;           // template positions: vertex i on the moment curve
    ProducerBatch* batch;    // a strand entry's tube batch, which its cluster builds read; null: they read the entry's batch
    uint* swept_indices;     // a swept-sphere entry's per-segment first vertex, the BLAS's index list; null: the BLAS reads the batch's segments
    float* boxes;            // a point entry's box per vertex, min then max, the BLAS's boxes
    uint64_t classic_blas;   // a swept-sphere or point entry's BLAS; 0 for any other entry
    uint topology_count;
    uint direct_capacity;    // the direct records' room: clusters past it are refused
    uint geometry_flags;     // rtas GEOMETRY_* of every triangle; PRODUCER_SECTIONS: of its non-opaque clusters
    uint strands;            // STRANDS_*
}

struct BuildRoot
{
    SceneRoot* scene;
    ProducerBuildGpu* build;
    uint entry;
    uint merges;             // `merge`: the merges before it; `list_clas`: all of them
    uint64_t _pad;
}
ORR_ROOT(BuildRoot);

// The batch the entry's cluster builds read.
ProducerBatch built_batch()
{
    ProducerBuildGpu* b = root.build;
    return b.batch != nullptr ? *b.batch : root.scene.batches[root.entry];
}

static const uint GROUP = 128;
// The clusters `sort_blocks` sorts at once.
[Host]
static const uint SORT_BLOCK = 1024;

// One thread per topology.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void templates(uint t: SV_GroupThreadID)
{
    ProducerBuildGpu* b = root.build;
    ProducerBatch batch = built_batch();
    if (t == 0)
        b.counts[BUILD_TEMPLATES] = b.topology_count;
    for (uint i = t; i < b.topology_count; i += GROUP)
    {
        TopologyGpu topo = batch.topologies[i];
        TemplateBuild r = TemplateBuild();
        r.cluster.cluster_id = 0;
        r.cluster.tri_count = topo.tri_count;
        r.cluster.vertex_count = topo.vertex_count;
        r.cluster.index_format = 1;
        r.cluster.base_geometry_and_flags = geometry_index_and_flags(0, b.geometry_flags);
        r.cluster.omm_index_format = 4;
        r.cluster.vertices = (uint64_t)b.curve;
        r.cluster.indices = (uint64_t)topo.triangles;
        store((uint64_t)b.template_records, i, r);
    }
}

// The grids over `clusters` clusters.
void write_cluster_grids(ProducerBuildGpu* b, uint clusters)
{
    write_grid(b.counts + BUILD_GRID, (clusters + GROUP - 1) / GROUP);
    write_grid(b.counts + BUILD_BLOCKS, (clusters + SORT_BLOCK - 1) / SORT_BLOCK);
}

[shader("compute")]
[numthreads(GROUP, 1, 1)]
void begin(uint t: SV_GroupThreadID)
{
    ProducerBuildGpu* b = root.build;
    if (t >= BUILD_GRID)
        return;
    if (t != BUILD_TEMPLATES)
        b.counts[t] = 0;
    if (t == 0)
    {
        // A tube entry's batch is written by `strands`, which sizes the grid to it.
        if (b.strands == STRANDS_NONE)
            write_cluster_grids(b, emitted_clusters(built_batch()));
        ProducerStateGpu* st = root.scene.producer_state + root.entry;
        st.lo = uint3(0xffffffff);
        st.hi = uint3(0);
        st.clusters = 0;
        st.refused = 0;
    }
}

void grow_bounds(ProducerStateGpu* st, float3 lo, float3 hi)
{
    atomic_min_at(st.lo, 0, ordered(lo.x));
    atomic_min_at(st.lo, 1, ordered(lo.y));
    atomic_min_at(st.lo, 2, ordered(lo.z));
    atomic_max_at(st.hi, 0, ordered(hi.x));
    atomic_max_at(st.hi, 1, ordered(hi.y));
    atomic_max_at(st.hi, 2, ordered(hi.z));
}

// The box of what a workgroup checks, as `ordered` bits, and how much of it is refused.
groupshared uint group_lo[3];
groupshared uint group_hi[3];
groupshared uint group_refused;

// Clears them, before the workgroup's first barrier.
void clear_group(uint t)
{
    if (t < 3)
    {
        group_lo[t] = 0xffffffff;
        group_hi[t] = 0;
    }
    if (t == 0)
        group_refused = 0;
}

void grow_group(float3 lo, float3 hi)
{
    for (uint j = 0; j < 3; j++)
    {
        InterlockedMin(group_lo[j], ordered(lo[j]));
        InterlockedMax(group_hi[j], ordered(hi[j]));
    }
}

// Grows the entry's box by the workgroup's, whose `ordered` bits hold nothing where it is empty.
void add_group_box(ProducerStateGpu* st)
{
    for (uint j = 0; j < 3; j++)
    {
        atomic_min_at(st.lo, j, group_lo[j]);
        atomic_max_at(st.hi, j, group_hi[j]);
    }
}

// The ring of tube vertices around `center` at right angles to the unit `tangent`.
void tube_ring(float3* ring, float3 center, float3 tangent, float radius)
{
    float3 u, v;
    orthonormal_basis(tangent, u, v);
    float r = radius * tube_ring_reach();
    for (uint k = 0; k < TUBE_SIDES; k++)
    {
        float a = 2.0 * PI * float(k) / float(TUBE_SIDES);
        ring[k] = center + r * (cos(a) * u + sin(a) * v);
    }
}

// Whether segment `s` of `b` is valid and starts at `vertex`, and its direction.
bool starts_at(ProducerBatch b, uint s, uint vertex, out float3 dir)
{
    dir = float3(0.0);
    Segment g;
    if (!load_segment(b, s, false, g) || g.vertex != vertex)
        return false;
    dir = g.b - g.a;
    return true;
}

// Writes segment `k`'s tube, and its cluster at the cluster's first segment.
void write_tube(ProducerBatch batch, uint k, bool valid, Segment g)
{
    ProducerBatch tubes = built_batch();
    float3* ring = tubes.positions + k * TUBE_SEGMENT_VERTICES;
    if (k % TUBE_SEGMENTS == 0)
    {
        ProducerClusterGpu c = ProducerClusterGpu();
        c.triangles = tubes.topologies[0].triangles;
        c.first_vertex = k * TUBE_SEGMENT_VERTICES;
        c.vertex_count = uint16_t(TUBE_VERTICES);
        c.tri_count = uint8_t(TUBE_SEGMENTS * TUBE_SEGMENT_TRIANGLES);
        tubes.clusters[k / TUBE_SEGMENTS] = c;
    }
    if (!valid)
    {
        for (uint i = 0; i < TUBE_SEGMENT_VERTICES; i++)
            ring[i] = float3(asfloat(0x7fc00000u));
        return;
    }
    float3 dir = normalize(g.b - g.a);
    float3 before, after;
    float3 t0 = k > 0 && starts_at(batch, k - 1, g.vertex - 1, before) ? normalize(before) + dir : dir;
    float3 t1 = starts_at(batch, k + 1, g.vertex + 1, after) ? dir + normalize(after) : dir;
    tube_ring(ring, g.a, safe_normalize(t0, dir), g.ra);
    tube_ring(ring + TUBE_SIDES, g.b, safe_normalize(t1, dir), g.rb);
}

groupshared uint group_segments;

// A coordinate that takes a box or segment out of its BLAS. Vulkan leaves one at NaN inactive;
// Metal names no such primitive, so there it has no size at the entry's origin, which no ray meets
// in practice.
float inactive()
{
    __target_switch
    {
    case metal:
        return 0.0;
    default:
        return asfloat(0x7fc00000u);
    }
}

// One thread per segment of the entry's room, whole tube clusters of a tube entry. A
// swept-sphere entry whose BLAS doesn't read the batch's segments lists each valid one's first
// vertex, and for every other one the two vertices past the batch's maximum, which no ray meets. A
// tube entry writes a tube per valid segment into the tube batch, its rings at joints at right
// angles to the strand's mean direction so neighboring tubes share them, and NaN vertices for
// the rest, whose triangles are inactive.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void strands(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    ProducerBuildGpu* b = root.build;
    ProducerBatch batch = s.batches[root.entry];
    uint k = grid_index(group) * GROUP + t;
    clear_group(t);
    if (t == 0)
        group_segments = 0;
    GroupMemoryBarrierWithGroupSync();
    uint n = emitted_segments(batch);
    uint tube_count = (n + TUBE_SEGMENTS - 1) / TUBE_SEGMENTS;
    if (b.strands == STRANDS_SWEPT && k < 2)
    {
        batch.positions[batch.max_vertices + k] = float3(inactive());
        batch.radii[batch.max_vertices + k] = inactive();
    }
    if (b.strands == STRANDS_TUBES && k == 0)
    {
        b.counts[BUILD_TUBE_CLUSTERS] = tube_count;
        b.counts[BUILD_TUBE_VERTICES] = tube_count * TUBE_VERTICES;
        write_cluster_grids(b, tube_count);
    }
    Segment g;
    bool valid = load_segment(batch, k, false, g);
    if (valid)
    {
        float3 lo, hi;
        segment_box(g, lo, hi);
        grow_group(lo, hi);
        InterlockedAdd(group_segments, 1);
    }
    else if (k < n)
        InterlockedAdd(group_refused, 1);
    if (b.strands == STRANDS_SWEPT)
    {
        if (b.swept_indices != nullptr && k < batch.max_segments)
            b.swept_indices[k] = valid ? g.vertex : batch.max_vertices;
    }
    else if (k < tube_count * TUBE_SEGMENTS)
        write_tube(batch, k, valid, g);
    GroupMemoryBarrierWithGroupSync();
    if (t != 0)
        return;
    ProducerStateGpu* st = s.producer_state + root.entry;
    if (group_segments != 0)
    {
        add_group_box(st);
        InterlockedAdd(st.clusters, group_segments);
    }
    if (group_refused != 0)
        InterlockedAdd(st.refused, group_refused);
}

// One thread per vertex of the batch's capacity. Each valid point's box holds its sphere in
// entry space, its radius about it on every axis; the box of any other vertex is inactive.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void points(uint t: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    ProducerBuildGpu* b = root.build;
    ProducerBatch batch = s.batches[root.entry];
    ProducerStateGpu* st = s.producer_state + root.entry;
    uint n = emitted_points(batch);
    // The thread's points' bounds and counts, added to the entry's once.
    float3 all_lo = float3(1e30);
    float3 all_hi = float3(-1e30);
    uint built = 0;
    uint refused = 0;
    for (uint v = t; v < batch.max_vertices; v += GROUP)
    {
        Point p;
        bool valid = load_point(batch, v, false, p);
        if (!valid && v < n)
            refused++;
        float3 lo = p.center - p.radius;
        float3 hi = p.center + p.radius;
        if (valid)
        {
            all_lo = min(all_lo, lo);
            all_hi = max(all_hi, hi);
            built++;
        }
        else
        {
            // Where a ray meets it all the same, `point_box` refuses its point.
            lo = float3(inactive());
            hi = float3(0.0);
        }
        float* box = b.boxes + 6 * v;
        box[0] = lo.x;
        box[1] = lo.y;
        box[2] = lo.z;
        box[3] = hi.x;
        box[4] = hi.y;
        box[5] = hi.z;
    }
    if (built != 0)
    {
        grow_bounds(st, all_lo, all_hi);
        InterlockedAdd(st.clusters, built);
    }
    if (refused != 0)
        InterlockedAdd(st.refused, refused);
}

// The workgroup's records: the slots its lanes take within the workgroup, then the first of the
// entry's that the workgroup takes.
groupshared uint group_direct;
groupshared uint group_instantiated;

// One thread per cluster.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void records(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    ProducerBuildGpu* b = root.build;
    ProducerBatch batch = built_batch();
    ProducerStateGpu* st = s.producer_state + root.entry;
    uint c = grid_index(group) * GROUP + t;
    clear_group(t);
    if (t == 0)
    {
        group_direct = 0;
        group_instantiated = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    ProducerGpu p = s.producers[root.entry];
    ProducerClusterGpu k = ProducerClusterGpu();
    bool valid = false;
    if (c < emitted_clusters(batch))
    {
        k = batch.clusters[c];
        // A cluster's material is its geometry index, which the build bounds by the entry's.
        valid = producer_cluster_valid(batch, k) && uint(k.material) < p.material_count;
        if (!valid)
        {
            b.refs[c] = REF_NONE;
            InterlockedAdd(group_refused, 1);
        }
    }
    uint local = 0;
    if (valid)
    {
        // A tube batch takes its bounds from its segments; invalid segments' tubes are NaN.
        if (b.strands == STRANDS_NONE)
        {
            float3 lo, hi;
            producer_cluster_box(batch, k, lo, hi);
            grow_group(lo, hi);
        }
        if (k.topology == DIRECT_CLUSTER)
            InterlockedAdd(group_direct, 1, local);
        else
            InterlockedAdd(group_instantiated, 1, local);
    }
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        if (b.strands == STRANDS_NONE)
            add_group_box(st);
        if (group_refused != 0)
            InterlockedAdd(st.refused, group_refused);
        // Direct clusters past the entry's room are refused, and the build takes no more
        // records than the room holds.
        uint first;
        InterlockedAdd(b.counts[BUILD_DIRECT], group_direct, first);
        if (group_direct != 0 && first + group_direct > b.direct_capacity)
        {
            InterlockedMin(b.counts[BUILD_DIRECT], b.direct_capacity);
            InterlockedAdd(st.refused, min(first + group_direct - b.direct_capacity, group_direct));
        }
        group_direct = first;
        InterlockedAdd(b.counts[BUILD_INSTANTIATED], group_instantiated, first);
        group_instantiated = first;
    }
    GroupMemoryBarrierWithGroupSync();
    if (!valid)
        return;
    uint64_t vertices = (uint64_t)(batch.positions + k.first_vertex);
    // An entry of mixed sections decides opacity per cluster by its material's class; its
    // templates hold every pattern's opaque set, then its non-opaque set.
    uint geometry_flags = b.geometry_flags;
    uint topology = k.topology;
    if (p.opacity == PRODUCER_SECTIONS)
    {
        MaterialGpu* m = s.materials + producer_material(p, k);
        if (material_class(m) == CLASS_OPAQUE && (m.flags & MATERIAL_ALPHA_TESTED) == 0)
            geometry_flags = GEOMETRY_OPAQUE | GEOMETRY_NO_DUPLICATE_ANY_HIT;
        else
            topology += PATTERNS;
    }
    if (k.topology == DIRECT_CLUSTER)
    {
        uint index = group_direct + local;
        if (index >= b.direct_capacity)
        {
            b.refs[c] = REF_NONE;
            return;
        }
        ClasBuild r = ClasBuild();
        r.cluster_id = c;
        r.tri_count = k.tri_count;
        r.vertex_count = k.vertex_count;
        r.index_format = 1;
        r.base_geometry_and_flags = geometry_index_and_flags(k.material, geometry_flags);
        r.omm_index_format = 4;
        r.vertices = vertices;
        r.indices = (uint64_t)k.triangles;
        store((uint64_t)b.direct_records, index, r);
        b.refs[c] = index | DIRECT_REF;
    }
    else
    {
        uint index = group_instantiated + local;
        Instantiate r;
        r.cluster_id_offset = c;
        r.geometry_index_offset = k.material;
        r.template_address = b.templates[topology];
        r.vertices = vertices;
        store((uint64_t)b.instantiate_records, index, r);
        b.refs[c] = index;
    }
}

// The CLAS of cluster `c`; 0 where the entry refused it.
uint64_t built_clas(ProducerBuildGpu* b, uint c)
{
    uint r = b.refs[c];
    if (r == REF_NONE)
        return 0;
    return (r & DIRECT_REF) != 0 ? b.direct[r & ~DIRECT_REF] : b.instantiated[r];
}

// The workgroup's built CLAS: the entries its lanes take within it, then its first in the list.
groupshared uint group_built;

// One thread per cluster: lists the built ones, each with its key, its place along a Hilbert
// curve through the entry's box. An entry can be far wider than its clusters, and the driver then
// builds its BLAS from neighbors in the list (`orr_gpu::rtas::ClusterBlas`).
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void keys(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    ProducerBuildGpu* b = root.build;
    ProducerBatch batch = built_batch();
    uint c = grid_index(group) * GROUP + t;
    if (t == 0)
        group_built = 0;
    GroupMemoryBarrierWithGroupSync();
    bool built = c < emitted_clusters(batch) && built_clas(b, c) != 0;
    uint local = 0;
    if (built)
        InterlockedAdd(group_built, 1, local);
    GroupMemoryBarrierWithGroupSync();
    if (t == 0)
    {
        uint first;
        InterlockedAdd(b.counts[BUILD_CLAS], group_built, first);
        group_built = first;
    }
    GroupMemoryBarrierWithGroupSync();
    if (built)
    {
        ProducerStateGpu* st = root.scene.producer_state + root.entry;
        float3 lo = unordered(st.lo);
        float3 size = unordered(st.hi) - lo;
        float3 x = batch.positions[batch.clusters[c].first_vertex] - lo;
        // Below 0 or NaN at a vertex of a tube, which reaches past its strand's box and is NaN
        // where the segment is refused, and infinite or NaN in an entry that is one point.
        float3 share = x / max_component(size);
        share = min(select(share > 0.0, share, float3(0.0)), 1.0);
        b.order[0][group_built + local] = uint3(hilbert_index(uint3(share * 1048575.0)), c);
    }
}

// Whether `a` comes before `b`. No two entries are equal, as each holds its own cluster.
bool before(uint3 a, uint3 b)
{
    if (a.x != b.x)
        return a.x < b.x;
    return a.y != b.y ? a.y < b.y : a.z < b.z;
}

groupshared uint3 block[SORT_BLOCK];

// Puts entries `i` < `j` of a block of `n` in order. Entries past the block's end count as last.
void put_in_order(uint i, uint j, uint n)
{
    if (j >= n)
        return;
    uint3 a = block[i];
    uint3 b = block[j];
    if (before(b, a))
    {
        block[i] = b;
        block[j] = a;
    }
}

// One workgroup per block of the first list: sorts it with a bitonic network whose every
// comparison puts the earlier entry first.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void sort_blocks(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    uint built = root.build.counts[BUILD_CLAS];
    uint first = grid_index(group) * SORT_BLOCK;
    uint n = first < built ? min(built - first, SORT_BLOCK) : 0;
    uint3* list = root.build.order[0] + first;
    for (uint i = t; i < n; i += GROUP)
        block[i] = list[i];
    GroupMemoryBarrierWithGroupSync();
    for (uint run = 1; run < SORT_BLOCK; run *= 2)
    {
        for (uint k = t; k < SORT_BLOCK / 2; k += GROUP)
        {
            uint pair = k / run * 2 * run;
            put_in_order(pair + k % run, pair + 2 * run - 1 - k % run, n);
        }
        GroupMemoryBarrierWithGroupSync();
        for (uint apart = run / 2; apart > 0; apart /= 2)
        {
            for (uint k = t; k < SORT_BLOCK / 2; k += GROUP)
            {
                uint i = k / apart * 2 * apart + k % apart;
                put_in_order(i, i + apart, n);
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }
    for (uint i = t; i < n; i += GROUP)
        list[i] = block[i];
}

// One thread per entry of the list: merges each two sorted runs of one list into one of the other.
// An entry's place there is its place in its own run past the other run's entries before it.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void merge(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    ProducerBuildGpu* b = root.build;
    uint built = b.counts[BUILD_CLAS];
    uint i = grid_index(group) * GROUP + t;
    if (i >= built)
        return;
    uint run = SORT_BLOCK << root.merges;
    uint3* from = b.order[root.merges % 2];
    uint3 e = from[i];
    uint other = (i / run ^ 1) * run;
    uint first = min(other, built);
    uint lo = first;
    uint hi = min(other + run, built);
    while (lo < hi)
    {
        uint middle = lo + (hi - lo) / 2;
        if (before(from[middle], e))
            lo = middle + 1;
        else
            hi = middle;
    }
    b.order[1 - root.merges % 2][i / (2 * run) * (2 * run) + i % run + lo - first] = e;
}

// One thread per entry of the list: its CLAS.
[shader("compute")]
[numthreads(GROUP, 1, 1)]
void list_clas(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    ProducerBuildGpu* b = root.build;
    uint i = grid_index(group) * GROUP + t;
    if (i < b.counts[BUILD_CLAS])
        b.clas[i] = built_clas(b, b.order[root.merges % 2][i].z);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void seal()
{
    SceneRoot* s = root.scene;
    ProducerBuildGpu* b = root.build;
    uint count = b.counts[BUILD_CLAS];
    // A tube entry's state counts its segments.
    if (b.strands == STRANDS_NONE)
        s.producer_state[root.entry].clusters = count;
    if (count == 0)
        return;
    ClusterBlas r;
    r.clas_addresses = (uint64_t)b.clas;
    r.clas_count = count;
    r.pad = 0;
    store((uint64_t)b.blas_record, 0, r);
    b.counts[BUILD_BLAS] = 1;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void finish(uint t: SV_GroupThreadID)
{
    ProducerBuildGpu* b = root.build;
    ProducerStateGpu* st = root.scene.producer_state + root.entry;
    if (b.classic_blas != 0)
        st.blas = st.clusters > 0 ? b.classic_blas : 0;
    else
        st.blas = b.counts[BUILD_BLAS] != 0 ? b.blas[0] : 0;
    st.rt_flags |= PRODUCER_RT_BUILT;
}
