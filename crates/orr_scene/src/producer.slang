/// Producer entries and the batches their kernels emit clusters or strand segments into, the
/// per-entry state the frame keeps of their builds, and the cluster and segment reads the
/// raster and hit resolution share.
module producer;

import orr_pack.splats;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_scene.scene_may;
__exported import orr_scene.tessellation;

/// `ProducerClusterGpu.topology` of a directly built cluster.
[Host] public static const uint DIRECT_CLUSTER = 0xffff;
/// Returned when a batch has no room left; the emit is dropped.
public static const uint NO_ROOM = 0xffffffff;

/// `ProducerGpu.opacity`.
public static const uint PRODUCER_OPAQUE = 0;
/// rastered and traced with each material's alpha test
public static const uint PRODUCER_ALPHA_TESTED = 1;
public static const uint PRODUCER_DIELECTRIC = 2;  ///< traced by dielectric rays only
/// traced by dielectric rays only, its coverage the presence
public static const uint PRODUCER_PRESENCE = 3;
/// traced by shadow and indirect rays; drawn at the transparency point
public static const uint PRODUCER_PARTICLE = 4;
public static const uint PRODUCER_SMOKE = 5;    ///< traced as a particle; drawn by media apply
public static const uint PRODUCER_SECTIONS = 6; ///< each cluster takes the class of its material

/// One cluster topology of an entry: triangles as u8x3 cluster-local corners.
public struct TopologyGpu
{
    uint8_t* triangles; ///< u8x3 cluster-local corners per triangle
    uint tri_count;     ///< triangles
    uint vertex_count;  ///< vertices its corners index
}

/// One emitted cluster. Vertex i is batch vertex `first_vertex + i`.
public struct ProducerClusterGpu
{
    uint8_t* triangles;   ///< u8x3 per triangle: the topology's, or the producer's own
    uint first_vertex;     ///< its vertex 0 in the batch
    uint user;            ///< the producer's word for this cluster
    uint16_t vertex_count; ///< vertices
    uint8_t tri_count;     ///< triangles
    uint8_t _pad;          ///< zero
    uint16_t material;    ///< index in the entry's materials
    uint16_t topology;    ///< or DIRECT_CLUSTER
}

/// A producer entry's batch. Counts reset to 0 before scene compute each frame for
/// `EveryFrame` entries, and once at `set_producer` for `Static` ones; they keep counting
/// past the maximum, and what lies past it is dropped.
public struct ProducerBatch
{
    ProducerClusterGpu* clusters;   ///< the emitted clusters
    float3* positions;    ///< relative to the entry's transform
    float3* previous;     ///< each vertex's position last frame; null unless `ProducerDesc::previous_positions`
    uint3* attrs;         ///< normal oct 2x16 snorm, then uv 2x f32 (uv set 1 too where `uv1` is null)
    float2* uv1;          ///< uv set 1; null but on a subdivision copy that carries it
    uint2* colors;        ///< the vertex color stream, 4x f16 (`producer_color_word`); null where it reads 1
    uint* vertex_user;    ///< null unless `ProducerDesc::vertex_user`
    uint4* displaced_words; ///< per vertex, what its displacement left for its hits; null unless `ProducerDesc::displaced_words`
    uint* cluster_count;            ///< clusters emitted, counting past `max_clusters`
    uint* vertex_count;             ///< vertices emitted, counting past `max_vertices`
    TopologyGpu* topologies;        ///< the entry's topologies
    GeneratedClusterGpu* generated; ///< per cluster of a tessellated entry's batch; null unless `ProducerDesc::generated_records`
    uint* segments;       ///< per segment: its first vertex, from which it runs to the next; null outside strand entries
    uint* segment_user;   ///< per segment: the producer's word
    float* radii;         ///< per vertex of a strand or point entry: the strand's or point's radius, m, relative to the entry's transform
    uint* segment_count;            ///< segments emitted, counting past `max_segments`
    uint* direct_count;   ///< clusters `emit_direct_cluster` asked for; null where it takes any number
    uint max_clusters;              ///< the most clusters the batch holds
    uint max_vertices;              ///< the most vertices the batch holds
    uint topology_count;            ///< entries of `topologies`
    uint max_segments;              ///< the most segments the batch holds
    uint max_direct_clusters; ///< of `max_clusters`, the most `emit_direct_cluster` takes
    uint points;          ///< 1: a point entry, each of whose vertices is a point (`load_point`)
    SplatGpu* splats;     ///< the field of a splat entry, which has nothing else of the above; null for others
    uint* harmonics;      ///< `harmonic_words` words per splat
    uint harmonic_words;  ///< 0 for a field without spherical harmonics past degree 0
    uint splat_linear;    ///< 1: the field's colors are linear, else sRGB
    float splat_nits;     ///< what the field's white emits
    uint _pad;            ///< zero
}

/// How an entry's strands trace, `ProducerGpu.strands`.
[Host] public static const uint STRANDS_NONE = 0;   ///< no strand entry
[Host] public static const uint STRANDS_SWEPT = 1;  ///< segments build a swept-sphere BLAS, or trace as nothing
[Host] public static const uint STRANDS_TUBES = 2;  ///< segments build tube clusters

/// A producer entry. An unset entry is all zero.
public struct ProducerGpu
{
    uint* materials;      ///< MaterialId per cluster material index
    uint material_count;  ///< entries of `materials`
    uint group;           ///< transform group and index
    uint group_index;     ///< its index in the transform group
    uint flags;           ///< INSTANCE_*
    uint user_tag;        ///< never read by orr
    uint opacity;         ///< PRODUCER_*
    uint class_id;        ///< orr_shaders.trace CLASS_*, 0 for PRODUCER_SECTIONS
    uint origin;          ///< gbuffer ORIGIN_*
    uint displacement;    ///< linked IDisplacement id; 0: the material's texture
    uint tessellated;     ///< 1: clusters are base patches for the tessellator
    uint strands;         ///< STRANDS_*: a strand entry emits segments instead of clusters
    uint drawn;           ///< linked IDrawn id of a drawn entry, whose opaque raster the view's opaque hook draws; 0: its clusters raster
    uint emissive;        ///< its entry in SceneRoot.emissive
    uint runs;            ///< its row's first run (`orr_scene.runs`), a run per material
}

/// `ProducerStateGpu.rt_flags`.
public static const uint PRODUCER_RT_WRITTEN = 1;  // its PTLAS instance holds a BLAS
public static const uint PRODUCER_RT_BUILT = 2;    ///< built this frame: its instance is rewritten

/// What the GPU keeps of a set entry's latest build and of its PTLAS instance.
public struct ProducerStateGpu
{
    uint3 lo;             ///< bounds of its built clusters, object space, as `ordered` floats
    uint clusters;        ///< CLAS in its BLAS; segments in a strand entry's swept-sphere BLAS
    uint3 hi;             ///< upper bounds, as `lo`
    uint rt_flags;        ///< PRODUCER_RT_*
    uint64_t blas;        ///< 0: none
    uint2 rt_key;         ///< hash of what its PTLAS instance was written with
    uint refused;         ///< emitted clusters its latest build refused
    uint stable_frames;   ///< frames since it was last built, moved or shown, saturating at 255
    uint withheld;        ///< `clusters` of strands at rest whose palette is gone, which come back with it
    uint _pad;            ///< padding
}

/// What the GPU keeps of a tessellated entry from frame to frame, and its last figures.
public struct TessStateGpu
{
    float rate_scale;     ///< edge factors' scale, below 1 where the entry's capacity asks for it; 0 while its patches are drawn whole
    float before;         ///< that of the frame before, or this frame's first where that had none
    float need;           ///< the largest share its cut patches asked for of the capacity they leave uncut, over the square of the scale, since `held` was 0
    float need_before;    ///< and in the frames counted before those
    uint held;            ///< frames `need` covers
    uint viewed;          ///< whether a view had rendered the scene when its patches were last cut
    uint patches;         ///< patch triangles emitted
    uint subpatches;      ///< diced
    uint batched;         ///< patch triangles whose edges all took at most BATCH_DICE segments, diced whole in batches
    uint split_dropped;   ///< subpatches past a split queue, diced at clamped factors
    uint dice_dropped;    ///< subpatches and batched patch triangles past the dice list, dropped
    uint weld_dropped;    ///< vertices on patch edges past the weld table, left unwelded
    uint unseen;          ///< edges no view saw last frame, diced at the coarse rate
    uint welded;          ///< vertices on patch edges that took another's displaced position
}

/// Floats as uints that order like the floats, for atomic min and max.
public uint ordered(float f)
{
    uint u = asuint(f);
    return (u & 0x80000000u) != 0 ? ~u : u | 0x80000000u;
}

/// The float `ordered` took to `u`.
public float unordered(uint u)
{
    return asfloat((u & 0x80000000u) != 0 ? u & 0x7fffffffu : ~u);
}

/// The floats `ordered` took to `u`.
public float3 unordered(uint3 u)
{
    return asfloat(select((u & 0x80000000u) != 0, u & 0x7fffffffu, ~u));
}

/// The entry's bounds from its state; false while it has built no cluster.
public bool producer_bounds(ProducerStateGpu st, out float3 lo, out float3 hi)
{
    lo = float3(unordered(st.lo.x), unordered(st.lo.y), unordered(st.lo.z));
    hi = float3(unordered(st.hi.x), unordered(st.hi.y), unordered(st.hi.z));
    return st.clusters > 0 && all(lo <= hi);
}

/// `count` vertices from the batch: the first one's index, or NO_ROOM.
public uint alloc_vertices(ProducerBatch b, uint count)
{
    uint first;
    InterlockedAdd(*b.vertex_count, count, first);
    return first + count <= b.max_vertices ? first : NO_ROOM;
}

/// The attribute words of a vertex with unit `normal` and `uv`, for `ProducerBatch.attrs`. Uvs
/// stay f32: vertices come from many threads with no range known to quantize over, and the
/// tessellator displaces each vertex at the f32 uv it stores.
public uint3 producer_attributes(float3 normal, float2 uv)
{
    return uint3(oct_encode_snorm16(normal), asuint(uv));
}

/// The unit normal of attribute words `attrs`, as `oct_encode_snorm16` packs it.
public uint producer_packed_normal(uint3 attrs)
{
    return attrs.x;
}

/// The uv of attribute words `attrs`.
public float2 producer_uv(uint3 attrs)
{
    return asfloat(attrs.yz);
}

/// Uv set 1 of vertex `v`, whose uv set 0 is `uv`.
public float2 producer_uv1(ProducerBatch b, uint v, float2 uv)
{
    return b.uv1 != nullptr ? b.uv1[v] : uv;
}

/// The word of a vertex with vertex color stream `color`, for `ProducerBatch.colors`.
public uint2 producer_color_word(float4 color)
{
    return pack_half4x16(color);
}

/// The vertex color stream of vertex `v`: 1 where the batch has none, or where no material or
/// linked surface may read one (MAY2_VERTEX_COLORS).
public float4 producer_vertex_color(ProducerBatch b, uint v)
{
    return unpack_half4x16(producer_packed_color(b, v));
}

/// `producer_vertex_color`, as `producer_color_word` packs it.
public uint2 producer_packed_color(ProducerBatch b, uint v)
{
    return may2(MAY2_VERTEX_COLORS) && b.colors != nullptr ? b.colors[v] : HALF4_ONE;
}

uint emit(ProducerBatch b, ProducerClusterGpu c)
{
    uint index;
    InterlockedAdd(*b.cluster_count, 1, index);
    if (index >= b.max_clusters)
        return NO_ROOM;
    b.clusters[index] = c;
    return index;
}

/// A cluster of `topology` over vertices from `first_vertex`: its index, or NO_ROOM.
public uint emit_template_cluster(ProducerBatch b, uint topology, uint first_vertex,
                                 uint material, uint user)
{
    TopologyGpu t = TopologyGpu();
    if (topology < b.topology_count)
        t = b.topologies[topology];
    ProducerClusterGpu c;
    c.triangles = t.triangles;
    c.first_vertex = first_vertex;
    c.user = user;
    c.tri_count = uint8_t(t.tri_count);
    c.vertex_count = uint16_t(t.vertex_count);
    c.material = uint16_t(material);
    c.topology = uint16_t(topology);
    c._pad = 0;
    return emit(b, c);
}

/// A cluster with its own triangles (u8x3 per triangle, at most 128), which stay valid
/// until the frame completes: its index, or NO_ROOM past the batch's `max_clusters` or its
/// `max_direct_clusters`.
public uint emit_direct_cluster(ProducerBatch b, uint tri_count, uint vertex_count,
                               uint first_vertex, uint8_t* triangles, uint material, uint user)
{
    if (b.direct_count != nullptr)
    {
        uint direct;
        InterlockedAdd(*b.direct_count, 1, direct);
        if (direct >= b.max_direct_clusters)
            return NO_ROOM;
    }
    ProducerClusterGpu c;
    c.triangles = triangles;
    c.first_vertex = first_vertex;
    c.user = user;
    c.tri_count = uint8_t(tri_count);
    c.vertex_count = uint16_t(vertex_count);
    c.material = uint16_t(material);
    c.topology = uint16_t(DIRECT_CLUSTER);
    c._pad = 0;
    return emit(b, c);
}

/// The clusters of the batch that count: those below both the count and the maximum.
public uint emitted_clusters(ProducerBatch b)
{
    return min(*b.cluster_count, b.max_clusters);
}

/// The most triangles a cluster that draws holds.
public static const uint MAX_CLUSTER_TRIANGLES = 128;

/// Whether cluster `k` of `b` can draw and build: 1 to `MAX_CLUSTER_TRIANGLES` triangles, 1 to 256
/// vertices, all inside the batch, triangles to read, and a topology of the batch or its own
/// triangles. Clusters that fail are neither drawn nor traced.
public bool producer_cluster_valid(ProducerBatch b, ProducerClusterGpu k)
{
    uint vertices = min(*b.vertex_count, b.max_vertices);
    return k.tri_count > 0 && k.tri_count <= MAX_CLUSTER_TRIANGLES && k.vertex_count > 0 && k.vertex_count <= 256
        && uint(k.first_vertex) + uint(k.vertex_count) <= vertices && k.triangles != nullptr
        && (uint(k.topology) == DIRECT_CLUSTER || uint(k.topology) < b.topology_count);
}

/// The entry-relative box of cluster `k`'s vertices.
public void producer_cluster_box(ProducerBatch b, ProducerClusterGpu k, out float3 lo, out float3 hi)
{
    lo = float3(1e30);
    hi = float3(-1e30);
    for (uint i = 0; i < k.vertex_count; i++)
    {
        float3 x = b.positions[k.first_vertex + i];
        lo = min(lo, x);
        hi = max(hi, x);
    }
}

/// The cluster-local corners of triangle `i` of `k`.
public uint3 cluster_corners(ProducerClusterGpu k, uint i)
{
    uint8_t* tri = k.triangles + 3 * i;
    return uint3(tri[0], tri[1], tri[2]);
}

/// Corners of triangle `i` of cluster `k` of batch `b`, relative to the entry's transform.
void cluster_triangle(ProducerBatch b, ProducerClusterGpu k, uint i, out float3 p0,
                             out float3 p1, out float3 p2)
{
    uint3 c = cluster_corners(k, i);
    p0 = b.positions[k.first_vertex + c.x];
    p1 = b.positions[k.first_vertex + c.y];
    p2 = b.positions[k.first_vertex + c.z];
}

/// Area of the triangle `p0 p1 p2` taken through `linear`. Its edges scale by a power of two to
/// unit size first, so the cross product of neither a tiny nor a huge triangle leaves the float
/// range.
public float triangle_area(float3x3 linear, float3 p0, float3 p1, float3 p2)
{
    float3 e1 = mul(linear, p1 - p0);
    float3 e2 = mul(linear, p2 - p0);
    float size = unit_factor(max(abs(e1), abs(e2)));
    return 0.5 * unit_length(cross(e1 * size, e2 * size)) / size / size;
}

/// Area of cluster `k` of batch `b` with its positions taken through `linear` (`triangle_area`),
/// and in `centroid` its centroid by that area, relative to the entry's transform, where the area
/// is above 0.
public float cluster_area(ProducerBatch b, ProducerClusterGpu k, float3x3 linear, out float3 centroid)
{
    float area = 0.0;
    float3 sum = float3(0.0);
    for (uint i = 0; i < k.tri_count; i++)
    {
        float3 p0, p1, p2;
        cluster_triangle(b, k, i, p0, p1, p2);
        float a = triangle_area(linear, p0, p1, p2);
        area += a;
        sum += a * (p0 + p1 + p2);
    }
    centroid = sum / (3.0 * area);
    return area;
}

/// `cluster_area` without the centroid.
public float cluster_area(ProducerBatch b, ProducerClusterGpu k, float3x3 linear)
{
    float3 centroid;
    return cluster_area(b, k, linear, centroid);
}

/// Segments per raster cluster of a strand entry: raster cluster $g$ draws segments
/// $64 g$ to $64 g + 63$ as two ribbon triangles each.
public static const uint STRAND_GROUP = 64;

/// Where strands trace as triangles, each segment is a closed tube: TUBE_SIDES quads between
/// two rings and a flat cap on each ring. Caps at joints lie inside the strand. Each tube
/// cluster holds TUBE_SEGMENTS consecutive segments.
public static const uint TUBE_SIDES = 6;
public static const uint TUBE_SEGMENTS = 6;  ///< segments per tube cluster
/// vertices per tube segment: its two rings
public static const uint TUBE_SEGMENT_VERTICES = 2 * TUBE_SIDES;
/// triangles per tube segment: its sides and both caps
public static const uint TUBE_SEGMENT_TRIANGLES = 2 * TUBE_SIDES + 2 * (TUBE_SIDES - 2);
/// vertices per tube cluster
public static const uint TUBE_VERTICES = TUBE_SEGMENTS * TUBE_SEGMENT_VERTICES;

/// The distance of a tube ring's vertices from its center per meter of the strand's radius there:
/// the ring's polygon has the area of the strand's circle.
public float tube_ring_reach()
{
    float sides = float(TUBE_SIDES);
    return sqrt(2.0 * PI / (sides * sin(2.0 * PI / sides)));
}

/// `count` segments of one strand over vertices `first_vertex` to `first_vertex + count`, each
/// from one vertex to the next, all with the word `user`: the first segment's index, or
/// NO_ROOM when not all fit. Segments past the batch's maximum are dropped. A strand's
/// vertices carry `positions`, `radii` and `attrs` (the uv along the strand; the normal is
/// unused).
public uint emit_segments(ProducerBatch b, uint first_vertex, uint count, uint user)
{
    uint first;
    InterlockedAdd(*b.segment_count, count, first);
    for (uint j = 0; j < count && first + j < b.max_segments; j++)
    {
        b.segments[first + j] = first_vertex + j;
        b.segment_user[first + j] = user;
    }
    return first + count <= b.max_segments ? first : NO_ROOM;
}

/// The segments of the batch that count: those below both the count and the maximum.
public uint emitted_segments(ProducerBatch b)
{
    return b.segments == nullptr ? 0 : min(*b.segment_count, b.max_segments);
}

/// One strand segment, relative to the entry's transform.
public struct Segment
{
    float3 a;             ///< start
    float3 b;             ///< end
    float ra;             ///< radius at `a`
    float rb;             ///< radius at `b`
    uint vertex;          ///< batch vertex of `a`; `b` is the next one
}

/// Segment `s` of `b`, at last frame's positions with `previous` where the batch keeps them.
/// False when it is neither drawn nor traced: past the emitted count, a vertex outside the
/// batch, a position or radius that is not finite, or a negative radius.
public bool load_segment(ProducerBatch b, uint s, bool previous, out Segment g)
{
    g = Segment();
    if (s >= emitted_segments(b))
        return false;
    uint v = b.segments[s];
    uint vertices = min(*b.vertex_count, b.max_vertices);
    if (v >= vertices || v + 1 >= vertices)
        return false;
    float3* positions = previous && b.previous != nullptr ? b.previous : b.positions;
    g.a = positions[v];
    g.b = positions[v + 1];
    g.ra = b.radii[v];
    g.rb = b.radii[v + 1];
    g.vertex = v;
    return all(isfinite(g.a)) && all(isfinite(g.b)) && isfinite(g.ra) && isfinite(g.rb) && g.ra >= 0.0 && g.rb >= 0.0;
}

/// How far the tube of segment `g` reaches past its swept sphere, m relative to the entry's
/// transform.
public float tube_error(Segment g)
{
    return (tube_ring_reach() - 1.0) * max(g.ra, g.rb);
}

/// The entry-relative box of segment `g` with its radii.
public void segment_box(Segment g, out float3 lo, out float3 hi)
{
    lo = min(g.a - g.ra, g.b - g.rb);
    hi = max(g.a + g.ra, g.b + g.rb);
}

/// The entry-relative box of the valid segments of strand raster cluster `c` and their largest
/// radius; false when it has none.
public bool strand_cluster_box(ProducerBatch b, uint c, out float3 lo, out float3 hi, out float radius)
{
    lo = float3(1e30);
    hi = float3(-1e30);
    radius = 0.0;
    bool any = false;
    for (uint j = 0; j < STRAND_GROUP; j++)
    {
        Segment g;
        if (!load_segment(b, c * STRAND_GROUP + j, false, g))
            continue;
        float3 l, h;
        segment_box(g, l, h);
        lo = min(lo, l);
        hi = max(hi, h);
        radius = max(radius, max(g.ra, g.rb));
        any = true;
    }
    return any;
}

/// The unit normal of the sphere swept from `a` with radius `ra` to `b` with radius `rb` at
/// its point nearest `p`, and in `u` where along the segment (0 at `a`, 1 at `b`) the sphere
/// touching that point is centered.
public float3 swept_normal(float3 a, float3 b, float ra, float rb, float3 p, out float u)
{
    float3 ba = b - a;
    float len = length(ba);
    u = 0.0;
    if (!(len > 0.0))
        return safe_normalize(p - a, float3(0, 0, 1));
    float3 e = ba / len;
    float x = dot(p - a, e);
    float3 across = p - a - x * e;
    float h = length(across);
    // The touching sphere's center lies past the foot of `p` by k h / sqrt(1 - k^2), with k
    // the slope of the radius along the axis.
    float k = clamp((rb - ra) / len, -0.999, 0.999);
    float c = clamp(x + k * h / sqrt(1.0 - k * k), 0.0, len);
    u = c / len;
    float3 side = h > 0.0 ? across / h : perpendicular(e);
    return safe_normalize(p - (a + c * e), side);
}

/// The first hit with `t > 0` along the unit ray $o + t d$ on the sphere swept from `a` with
/// radius `ra` to `b` with radius `rb`, end spheres included: `t` and the unit normal there.
/// False on a miss.
public bool swept_intersect(float3 o, float3 d, float3 a, float3 b, float ra, float rb, out float t, out float3 n)
{
    t = 0.0;
    n = float3(0.0);
    float3 ba = b - a;
    // From the ray's point nearest the axis, with cross products for the squares across it:
    // rounding in a squared distance to the eye or along the segment exceeds a hair's squared radius.
    float near = ray_axis_closest(o, d, a, b);
    float3 oa = o - a + near * d;
    float3 ob = o - b + near * d;
    float rr = ra - rb;
    float m0 = dot(ba, ba);
    float m1 = dot(ba, oa);
    float m2 = dot(ba, d);
    float m3 = dot(d, oa);
    float m5 = dot(oa, oa);
    float m6 = dot(ob, d);
    float m7 = dot(ob, ob);
    // The cone between the end spheres' circles of contact.
    float d2 = m0 - rr * rr;
    if (d2 > 0.0)
    {
        float3 c = cross(ba, oa);
        float3 e = cross(ba, d);
        float k2 = dot(e, e) - rr * rr;
        float k1 = dot(c, e) - rr * (rr * m3 - m2 * ra);
        float k0 = dot(c, c) - m0 * ra * ra - rr * (rr * m5 - 2.0 * m1 * ra);
        float h = k1 * k1 - k0 * k2;
        if (h >= 0.0 && k2 != 0.0)
        {
            float tc = (-sqrt(h) - k1) / k2;
            float y = m1 - ra * rr + tc * m2;
            if (near + tc > 0.0 && y > 0.0 && y < d2)
            {
                t = near + tc;
                n = normalize(d2 * (oa + tc * d) - ba * y);
                return true;
            }
        }
    }
    float best = 1e30;
    float h1 = m3 * m3 - m5 + ra * ra;
    if (h1 >= 0.0 && ra > 0.0)
    {
        float ts = -m3 - sqrt(h1);
        if (near + ts > 0.0)
        {
            best = ts;
            n = (oa + ts * d) / ra;
        }
    }
    float h2 = m6 * m6 - m7 + rb * rb;
    if (h2 >= 0.0 && rb > 0.0)
    {
        float ts = -m6 - sqrt(h2);
        if (near + ts > 0.0 && ts < best)
        {
            best = ts;
            n = (ob + ts * d) / rb;
        }
    }
    if (best == 1e30)
        return false;
    t = near + best;
    n = safe_normalize(n, -d);
    return true;
}

/// The distance along the unit ray $o + t d$ to its point nearest the segment from `a` to `b`.
public float ray_axis_closest(float3 o, float3 d, float3 a, float3 b)
{
    return max(line_axis_closest(o, d, a, b), 0.0);
}

/// `ray_axis_closest` on the whole line, so below 0 where the point lies behind `o`.
public float line_axis_closest(float3 o, float3 d, float3 a, float3 b)
{
    float3 ba = b - a;
    float3 w = o - a;
    float bb = dot(ba, ba);
    float db = dot(d, ba);
    float denom = bb - db * db;
    float u = denom > 1e-30 ? clamp((dot(w, ba) - db * dot(w, d)) / denom, 0.0, 1.0) : 0.0;
    return dot(a + u * ba - o, d);
}

/// Points per raster cluster of a point entry: raster cluster $g$ draws points $64 g$ to
/// $64 g + 63$ as a quad of two triangles each.
public static const uint POINT_GROUP = 64;

/// The points of the batch that count: a point entry's vertices below both the count and the
/// maximum.
public uint emitted_points(ProducerBatch b)
{
    return b.points != 0 ? min(*b.vertex_count, b.max_vertices) : 0;
}

/// What light sampling lists of the batch, a position each: a point entry's points, else its
/// clusters.
public uint emitted_lights(ProducerBatch b)
{
    return b.points != 0 ? emitted_points(b) : emitted_clusters(b);
}

/// One point of a point entry, relative to the entry's transform: a sphere around `center`.
public struct Point
{
    float3 center; ///< relative to the entry's transform
    float radius;  ///< m, relative to the entry's transform
}

/// Point `v` of `b`, at last frame's position with `previous` where the batch keeps them. False
/// when it is neither drawn nor traced: past the emitted count, or a position or radius that is not
/// finite, or a radius not above 0.
public bool load_point(ProducerBatch b, uint v, bool previous, out Point p)
{
    p = Point();
    if (v >= emitted_points(b))
        return false;
    float3* positions = previous && b.previous != nullptr ? b.previous : b.positions;
    p.center = positions[v];
    p.radius = b.radii[v];
    return all(isfinite(p.center)) && isfinite(p.radius) && p.radius > 0.0;
}

/// The entry-relative box of the valid points of point raster cluster `c`; false when it has
/// none.
public bool point_cluster_box(ProducerBatch b, uint c, out float3 lo, out float3 hi)
{
    lo = float3(1e30);
    hi = float3(-1e30);
    bool any = false;
    for (uint j = 0; j < POINT_GROUP; j++)
    {
        Point p;
        if (!load_point(b, c * POINT_GROUP + j, false, p))
            continue;
        lo = min(lo, p.center - p.radius);
        hi = max(hi, p.center + p.radius);
        any = true;
    }
    return any;
}

/// The cone of directions from a place outside a point's sphere toward it: `axis` the unit
/// direction to the center, `distance` the distance to it and `sin_max` the sine of the cone's half
/// angle. A point looks and lights the same from every side: a disc facing whatever sees it, whose
/// places `q` in the unit circle are the sines of their directions' angles to the axis over
/// `sin_max`, in the frame `orthonormal_basis` gives the axis.
public struct PointCone
{
    float3 axis;    ///< unit, toward the center
    float distance; ///< to the center
    float sin_max;  ///< sine of the cone's half angle
}

/// The cone from `o` toward the sphere around `c` of radius `r`; false where `o` is not outside it.
public bool point_cone(float3 c, float r, float3 o, out PointCone k)
{
    k = PointCone();
    k.axis = unit_and_length(c - o, k.distance);
    if (!(k.distance > r))
        return false;
    k.sin_max = r / k.distance;
    return true;
}

/// The density per sr of a direction at cosine `cos_axis` to cone `k`'s axis, drawn by a uniform
/// place in its disc (`point_direction`).
public float point_cone_density(PointCone k, float cos_axis)
{
    return cos_axis / (PI * k.sin_max * k.sin_max);
}

/// Where the ray from `o` along unit `d` meets the sphere around `c` of radius `r`: at `t`, the
/// distance along it to its nearest approach to the center, and at place `q` of the disc facing
/// it (`PointCone`), where it reads the point's look. False where `o` is not outside the sphere or
/// `d` misses it.
public bool point_disc(float3 c, float r, float3 o, float3 d, out float t, out float2 q)
{
    t = 0.0;
    q = float2(0.0);
    PointCone k;
    if (!point_cone(c, r, o, k))
        return false;
    float3 u, w;
    orthonormal_basis(k.axis, u, w);
    q = float2(dot(d, u), dot(d, w)) / k.sin_max;
    t = k.distance * dot(k.axis, d);
    return t > 0.0 && dot(q, q) <= 1.0;
}

/// The unit direction toward place `q` of cone `k`'s disc; its cosine to the axis in `cos_axis`.
public float3 point_direction(PointCone k, float2 q, out float cos_axis)
{
    float3 u, w;
    orthonormal_basis(k.axis, u, w);
    float2 s = q * k.sin_max;
    cos_axis = sqrt(max(1.0 - dot(s, s), 0.0));
    return cos_axis * k.axis + s.x * u + s.y * w;
}

/// The uv a point's material reads at place `q` of its disc.
public float2 point_uv(float2 q)
{
    return 0.5 + 0.5 * q;
}
