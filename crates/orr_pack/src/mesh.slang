// Resident mesh pages (orr_pack mesh pages, the layout `orr_pack::mesh::decode_page` writes).
// The structs match orr_pack::mesh's #[repr(C)] layouts; the loaders follow
// orr_pack::mesh::PageView. Every function takes the page's address; the module holds no
// bindings.
module mesh;

import orr_shaders.packing;

// Largest resident page, bytes, its high halves aside (orr_pack::mesh::PAGE_MAX).
public static const uint PAGE_MAX = 128 << 10;

// `MeshHeader.attributes`.
public static const uint MESH_TANGENT = 1;
static const uint MESH_SKIN = 2;
static const uint MESH_UV1 = 4;
static const uint MESH_COLOR = 8;
public static const uint MESH_CARDS = 16; // clusters of cards (CLUSTER_CARDS)

// `Cluster.flags`.
public static const uint CLUSTER_ANIMATED_PART = 1;
static const uint CLUSTER_MERGED = 2;
public static const uint CLUSTER_CARDS = 4;  // every triangle a card: a 2-state micromap with a CardEntry
public static const uint CLUSTER_TANGENT_SET_SHIFT = 3; // 2 bits: what the mesh's tangents here follow
public static const uint CLUSTER_CLASS_SHIFT = 5; // 2 bits: orr_shaders.trace CLASS_OPAQUE, _DIELECTRIC or _PRESENCE
public static const uint CLUSTER_SOLID = 128;     // a dielectric with an interior: its triangles before `alpha_first` trace opaque

// `Cluster.omm_first` of a cluster without micromaps.
public static const uint CLUSTER_NO_OMM = 0xffffffff;
// `Cluster.from_group` of a cluster simplified from no group.
public static const uint CLUSTER_SOURCE = 0xffffffff;

// Cluster `c`'s class, from orr_shaders.trace.
public uint cluster_class(Cluster c)
{
    return (c.flags >> CLUSTER_CLASS_SHIFT) & 3;
}

// The class of cluster `cluster` of a page, read alone.
public uint cluster_class_at(uint8_t* page, uint cluster)
{
    return (cluster_at(page, cluster).flags >> CLUSTER_CLASS_SHIFT) & 3;
}

// 144 B. Cluster records follow it.
public struct PageHeader
{
    uint cluster_count;
    uint attr_stride;
    uint positions_offset;
    uint highs_offset;      // to attrs_offset: empty, or high halves as long as the positions
    uint attrs_offset;
    uint tris_offset;
    uint omm_offset;
    uint len;
    uint omm_usage[13];
    uint card_usage[13];     // 2-state card entries, which come first
    uint _pad2[2];
}

// A `Cluster.cone` that culls nothing: cutoff 1 in its top byte.
public static const uint CONE_NONE = 0x7f000000u;

// 156 B. Spheres are (center, radius) in mesh space.
public struct Cluster
{
    float4 self_sphere;
    float self_error;
    float4 parent_sphere;
    float parent_error;
    float4 cull_sphere;
    uint cone;              // snorm8 axis xyz, cutoff w; CONE_NONE culls nothing
    int3 anchor;            // grid steps
    uint vertex_first;
    uint tri_first;         // bytes from tris_offset
    uint16_t vertex_count;
    uint8_t tri_count;
    uint8_t alpha_first;
    uint16_t section;
    uint8_t flat_triangles; // triangles from 0 whose vertex normals equal the face normal
    uint8_t flags;
    uint3 local_max;        // past 0xFFFF on an axis, the page holds high halves
    half deformation_bound; // m
    half displacement_min;  // m
    half displacement_max;  // m
    uint16_t _pad;
    float2 uv_offset[2];    // per uv set: a uv is uv_offset + q x uv_step, exactly
    float2 uv_step[2];      // powers of two
    uint omm_first;         // bytes from omm_offset
    float area;             // m^2
    half min_thickness;     // m
    uint16_t part;
    uint from_group;        // DAG mode: the group whose simplification made it, or CLUSTER_SOURCE
}

// A set tree leaf holds at most this many clusters; a set no larger has no tree.
static const uint SET_LEAF = 16;
// `SetTablesGpu.ranks` entry of a section with no set.
public static const uint NO_RANK = 0xffffffff;

// 24 B. One section's clusters at one cut row (orr_pack::mesh::ClusterSet).
public struct ClusterSet
{
    uint first;             // in `clusters`, `cdf` and `index`
    uint count;
    uint first_node;
    uint node_count;
    uint section;
    float total;            // m^2, weighted
}

// 32 B. A node of a set's heap, children at 2i + 1 and 2i + 2.
public struct SetNode
{
    float3 center;          // mesh space
    float radius;
    uint axis;              // oct 2x16 snorm
    float cone_cos;         // -1: any direction
    uint first;             // positions in the set
    uint count;
}

// 32 B. A DAG hierarchy node: a leaf names a group (`group` >= 0), an internal node has
// children `child_first..child_first + child_count`, all in one node page.
public struct Node
{
    float4 sphere;          // bounds every group below
    float max_error;        // the largest group error below; infinity over a terminal group
    uint child_first;
    uint16_t child_count;
    uint16_t _pad;
    int group;              // -1 for an internal node
}

// 36 B. A DAG group: clusters `first_cluster..first_cluster + cluster_count` of page `page`,
// each with `simplified` and `error` as its parent bounds.
public struct Group
{
    float4 simplified;
    float error;            // infinity for a terminal group
    uint page;
    uint16_t first_cluster;
    uint16_t cluster_count;
    uint8_t depth;          // simplification steps from the stage's source geometry
    uint8_t _pad[3];
    uint node_page;         // the node page holding its leaf; 0 in a resident hierarchy
}

// 16 B. Nodes `first_node..first_node + node_count` of a paged hierarchy.
public struct NodePage
{
    uint first_node;
    uint node_count;
    uint blob;
    uint parent_page;       // NODE_PAGE_TOP for the top page
}

static const uint NODE_PAGE_TOP = 0xffffffff;
// `MeshHeader.roots` where a stage has no triangles.
public static const uint NO_ROOT = 0xffffffff;

public struct VertexAttributes
{
    float3 normal;
    float4 tangent;         // xyz and bitangent sign; (1, 0, 0, 1) without MESH_TANGENT
    float2 uv[2];           // per uv set; set 1 is zero without MESH_UV1
    float4 color;           // 1 without MESH_COLOR
    uint4 joints;           // MESH_SKIN only
    float4 weights;         // MESH_SKIN only; unorm16 codes that sum to 65535
}

public PageHeader load_page_header(uint8_t* page)
{
    return *(PageHeader*)page;
}

// Where cluster `cluster` of a page is stored.
public Cluster* cluster_at(uint8_t* page, uint cluster)
{
    return (Cluster*)(page + 144) + cluster;
}

public Cluster load_cluster(uint8_t* page, uint cluster)
{
    return *cluster_at(page, cluster);
}

// Whether the page holds high halves of its grid offsets.
bool has_highs(PageHeader h)
{
    return h.highs_offset != h.attrs_offset;
}

// The largest grid offset a vertex of the page holds: 16 bits, or with high halves 24 bits,
// the span of grid positions within 2^23 of zero, where `anchor + local` is exact in an f32.
uint local_limit(PageHeader h)
{
    return has_highs(h) ? 0xFFFFFF : 0xFFFF;
}

// Grid offsets of a vertex from the cluster's anchor.
public uint3 load_local(uint8_t* page, PageHeader h, Cluster c, uint i)
{
    uint at = (c.vertex_first + i) * 3;
    uint16_t* low = (uint16_t*)(page + h.positions_offset) + at;
    uint3 local = uint3(low[0], low[1], low[2]);
    if (has_highs(h))
    {
        uint16_t* high = (uint16_t*)(page + h.highs_offset) + at;
        local |= uint3(high[0], high[1], high[2]) << 16;
    }
    return local;
}

// Mesh-space position: (anchor + local) x step, step = 2^k (`grid_step`). Bit for bit
// `orr_pack::mesh::PageView::position`.
public float3 load_position(uint8_t* page, PageHeader h, Cluster c, uint i, float step)
{
    return grid_position(c.anchor, load_local(page, h, c, i), step);
}

float2 load_uv(uint q, Cluster c, uint set)
{
    return c.uv_offset[set] + float2(q & 0xFFFF, q >> 16) * c.uv_step[set];
}

// `attributes` is the mesh's `MeshHeader.attributes`.
public VertexAttributes load_attributes(uint8_t* page, PageHeader h, Cluster c, uint i, uint attributes)
{
    uint* a = (uint*)(page + h.attrs_offset + (c.vertex_first + i) * h.attr_stride);
    VertexAttributes v;
    v.normal = oct_decode_snorm16(a[0]);
    uint at = 1;
    v.tangent = float4(1.0, 0.0, 0.0, 1.0);
    if ((attributes & MESH_TANGENT) != 0)
        v.tangent = oct_decode_tangent(a[at++]);
    v.uv[0] = load_uv(a[at++], c, 0);
    v.uv[1] = float2(0.0);
    if ((attributes & MESH_UV1) != 0)
        v.uv[1] = load_uv(a[at++], c, 1);
    v.color = float4(1.0);
    if ((attributes & MESH_COLOR) != 0)
    {
        v.color = float4(unpack_half2x16(a[at]), unpack_half2x16(a[at + 1]));
        at += 2;
    }
    v.joints = uint4(0);
    v.weights = float4(0.0);
    if ((attributes & MESH_SKIN) != 0)
    {
        uint j = a[at];
        v.joints = uint4(j, j >> 8, j >> 16, j >> 24) & 0xFF;
        v.weights = unpack_unorm4x16(uint2(a[at + 1], a[at + 2]));
    }
    return v;
}

// The uv sets of vertex `i` and, with `colored`, its color, as `load_attributes` gives them: what
// an alpha test reads of a corner.
public void load_coverage_attributes(uint8_t* page, PageHeader h, Cluster c, uint i, uint attributes, bool colored, out float2 uv[2], out float4 color)
{
    uint* a = (uint*)(page + h.attrs_offset + (c.vertex_first + i) * h.attr_stride);
    uint at = (attributes & MESH_TANGENT) != 0 ? 2 : 1;
    uv[0] = load_uv(a[at++], c, 0);
    uv[1] = float2(0.0);
    if ((attributes & MESH_UV1) != 0)
        uv[1] = load_uv(a[at++], c, 1);
    color = float4(1.0);
    if (colored && (attributes & MESH_COLOR) != 0)
        color = float4(unpack_half2x16(a[at]), unpack_half2x16(a[at + 1]));
}

// Cluster-local corners of triangle `t`; triangles from `alpha_first` on are alpha-tested.
public uint3 load_triangle(uint8_t* page, PageHeader h, Cluster c, uint t)
{
    uint8_t* p = page + h.tris_offset + c.tri_first + t * 3;
    return uint3(p[0], p[1], p[2]);
}

// Micromap index of alpha-tested triangle `t` (at least `alpha_first`) of a cluster whose
// `omm_first` is not CLUSTER_NO_OMM: an entry of the page's micromap, or negative for a
// special index.
public int load_omm_index(uint8_t* page, PageHeader h, Cluster c, uint t)
{
    int16_t* p = (int16_t*)(page + h.omm_offset + c.omm_first);
    return int(p[t - c.alpha_first]);
}

// Subdivision levels from a card's shading fragments down to its micro-triangles
// (orr_pack::mesh::CARD_SUPER_SAMPLE).
public static const uint CARD_SUPER_SAMPLE = 2;
// The largest occlusion ratio a card record holds (orr_pack::mesh::CARD_AO_SCALE).
public static const float CARD_AO_SCALE = 4.0;
// A card record's normal that stands for none: the bake met no source along its fragment.
static const uint CARD_NO_NORMAL = 0x03ffffffu;
// The record's bit set where the source shows its back (orr_pack::mesh::CARD_SOURCE_BACK).
static const uint CARD_SOURCE_BACK = 1u << 26;

// The micro-triangle of a micromap at `level` that barycentrics `bary` (of corners 1 and 2) fall
// in, in the order of Vulkan's opacity micromaps (orr_shaders' Metal trace finds it alike).
public uint micro_triangle(float2 bary, uint level)
{
    uint n = 1u << level;
    float2 at = saturate(bary) * float(n);
    uint u = min(uint(at.x), n - 1u);
    uint v = min(uint(at.y), n - 1u);
    // A point on the edge across from corner 0 can fall past it.
    if (u + v >= n)
        u = n - 1u - v;
    uint w = ~(u + v);
    bool upper = (at.x - float(u)) + (at.y - float(v)) >= 1.0;
    if (upper && u + v < n - 1u)
        w--;
    uint low = ~(u ^ w) & (n - 1u);
    uint t = (u ^ v) & low;
    uint f = t;
    f ^= f >> 1;
    f ^= f >> 2;
    f ^= f >> 4;
    f ^= f >> 8;
    uint high = ((f ^ u) & ~low) | t;
    uint2 b = uint2(low, high) & (n - 1u);
    b = (b | (b << 8)) & 0x00ff00ffu;
    b = (b | (b << 4)) & 0x0f0f0f0fu;
    b = (b | (b << 2)) & 0x33333333u;
    b = (b | (b << 1)) & 0x55555555u;
    return b.x | (b.y << 1);
}

// What shades a card triangle at a point (orr_pack::mesh::CardEntry and CardRecord).
public struct CardShade
{
    uint section_offset; // from `section`
    uint section;        // the section the record's offset counts from
    float2 uv;           // uv set 0 of the source
    float3 normal;       // in the card's frame turned to the side seen: tangent, bitangent, normal
    bool has_normal;
    bool source_back;    // the source shows its back to the side seen
    float ao;            // the source's ambient occlusion over the card's, in (0, CARD_AO_SCALE]; 0 for none
    uint rotation;       // the triangle's corner j is the card's corner (j + rotation) % 3
}

// Card triangle `t` of a CLUSTER_CARDS cluster at barycentrics `bary` (of the triangle's corners
// 1 and 2), its front (`front`, the side its counter-clockwise corners face) or back: false
// where the fragment's block stored no record, which leaves the hit to the card's geometry.
public bool load_card(uint8_t* page, PageHeader h, Cluster c, uint t, float2 bary, bool front, out CardShade s)
{
    s = CardShade();
    uint entries = 0;
    for (uint l = 0; l < 13; l++)
        entries += h.omm_usage[l] + h.card_usage[l];
    uint i = uint(load_omm_index(page, h, c, t));
    uint8_t* region = page + h.omm_offset;
    uint2 e = *(uint2*)(region + 8 * entries + 8 * i);
    uint level = (e.y >> 16) & 0xff;
    s.rotation = e.y >> 24;
    s.section = e.y & 0xffff;
    // The card's own barycentrics: its corner k is the triangle's corner (k - rotation) % 3.
    float3 w = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
    float3 card = s.rotation == 0 ? w : s.rotation == 1 ? w.zxy : w.yzx;
    uint fragment = micro_triangle(card.yz, level);
    uint2* blocks = (uint2*)(region + e.x);
    uint2 block = blocks[fragment >> 5];
    if (block.y == 0)
        return false;
    // A fragment without a record shades with the next one of its block that has, else its last.
    uint lane = fragment & 31u;
    uint below = block.y & ((1u << lane) - 1u);
    uint index = (block.y >> lane) != 0 ? countbits(below) : countbits(block.y) - 1u;
    uint block_count = ((1u << (2 * level)) + 31u) >> 5;
    uint4 r = *(uint4*)((uint8_t*)(blocks + block_count) + 16 * (block.x + index));
    uint2 side = front ? r.xy : r.zw;
    s.section_offset = side.x >> 28;
    s.source_back = (side.x & CARD_SOURCE_BACK) != 0;
    uint oct = side.x & CARD_NO_NORMAL;
    s.has_normal = oct != CARD_NO_NORMAL;
    if (s.has_normal)
    {
        // 13 bits a coordinate of the octahedron, x low.
        float max_q = float((1u << 12) - 1u);
        float2 q = float2(float(oct & 0x1fffu), float(oct >> 13)) - max_q;
        s.normal = oct_unwrap(q / max_q);
    }
    s.uv = float2(float(side.y & 0xfffu), float((side.y >> 12) & 0xfffu)) / 4095.0;
    s.ao = float(side.y >> 24) / 255.0 * CARD_AO_SCALE;
    return true;
}

// Whether card triangle `t` of a CLUSTER_CARDS cluster is there at barycentrics `bary`: its
// 2-state micromap's state, as a trace that meets the micromap finds it.
public bool card_present(uint8_t* page, PageHeader h, Cluster c, uint t, float2 bary)
{
    uint i = uint(load_omm_index(page, h, c, t));
    uint8_t* region = page + h.omm_offset;
    uint2 e = *(uint2*)(region + 8 * i);
    uint m = micro_triangle(bary, e.y & 0xffffu);
    return ((uint(region[e.x + (m >> 3)]) >> (m & 7u)) & 1u) != 0;
}

// Writes the cluster-local corners of triangle `t`. Pointing two corners at one vertex removes
// the triangle from raster and ray tracing.
public void store_triangle(uint8_t* page, PageHeader h, Cluster c, uint t, uint3 corners)
{
    uint8_t* p = page + h.tris_offset + c.tri_first + t * 3;
    p[0] = uint8_t(corners.x);
    p[1] = uint8_t(corners.y);
    p[2] = uint8_t(corners.z);
}

// Writes a vertex's grid offsets from the cluster's anchor, each at most `local_limit`.
void store_local(uint8_t* page, PageHeader h, Cluster c, uint i, uint3 local)
{
    uint at = (c.vertex_first + i) * 3;
    uint16_t* low = (uint16_t*)(page + h.positions_offset) + at;
    low[0] = uint16_t(local.x);
    low[1] = uint16_t(local.y);
    low[2] = uint16_t(local.z);
    if (has_highs(h))
    {
        uint16_t* high = (uint16_t*)(page + h.highs_offset) + at;
        high[0] = uint16_t(local.x >> 16);
        high[1] = uint16_t(local.y >> 16);
        high[2] = uint16_t(local.z >> 16);
    }
}

// Moves cluster `cluster`'s anchor, its vertices staying where they are. A kernel lowers it to
// make room before moving a vertex below it. An edit's rebuild puts it back at the lowest vertex.
public void store_anchor(uint8_t* page, PageHeader h, uint cluster, int3 anchor)
{
    Cluster* at = cluster_at(page, cluster);
    Cluster c = *at;
    int3 shift = c.anchor - anchor;
    for (uint i = 0; i < c.vertex_count; i++)
        store_local(page, h, c, i, uint3(clamp(int3(load_local(page, h, c, i)) + shift, int3(0), int3(local_limit(h)))));
    at.anchor = anchor;
}

// Moves a vertex to the grid point nearest mesh-space `position`, within `local_limit` grid
// steps above the cluster's anchor (see `store_anchor`): 65,535, or 2^24 - 1 on a page with
// high halves. A move farther than that stops at their edge.
public void store_position(uint8_t* page, PageHeader h, Cluster c, uint i, float3 position, float step)
{
    int3 at = int3(round(position / step)) - c.anchor;
    store_local(page, h, c, i, uint3(clamp(at, int3(0), int3(local_limit(h)))));
}
