// Adds the view's visible smoke clusters to the froxels, and notes whether any reaches past them
// for media apply: one workgroup per cluster. Each triangle adds to the froxel of each column cell
// it covers, at the distance of the part it covers, an optical depth that keeps the mean
// transmittance of the cell: -ln(1 - coverage x opacity), with its look (`smoke_look`) read at
// the triangle's uv and vertex color centroid. A cluster of two triangles on a shared edge counts as one
// quad, since two disjoint parts of a cell let through 1 - (c1 + c2) x opacity, not
// (1 - c1 x opacity) x (1 - c2 x opacity).
//
// A workgroup's lanes first place its polygons in the columns, then share the cells of all of them
// evenly, so one wide polygon and many small ones both keep every lane busy.
#include "orr_root.h"
import orr_color.luminance;
import orr_lighting.media;
import orr_lighting.froxels;
import orr_scene.particles;
import orr_scene.producer;
import orr_scene.surface;
import orr_shaders.math;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT(FroxelRoot);

// In front of this distance along the view's axis, m, a triangle is clipped away.
static const float SMOKE_NEAR = 0.01;

static const uint SMOKE_LANES = 64;

// A quad clipped to the near plane takes up to one corner more.
static const uint POLYGON_CORNERS = 5;

// A polygon's coverage of a cell below this share of the widths its edges cross there is rounding.
static const float COVERAGE_ROUNDING = 1e-6;

// The most opacity a cell takes from one triangle, so its optical depth stays finite.
static const float SMOKE_MAX_OPACITY = 0.999;

// The workgroup's polygons. Their fields are arrays of their own rather than one of a struct, whose
// array of corners Metal's compiler has read wrong.
// Corners in column coordinates, POLYGON_CORNERS a polygon, and how many of them it has.
groupshared float2 shared_corners[MAX_CLUSTER_TRIANGLES * POLYGON_CORNERS];
groupshared uint shared_corner_count[MAX_CLUSTER_TRIANGLES];
// The unit normal of its plane in view space and the plane's distance from the eye along it; the
// zero normal of a polygon without area.
groupshared float4 shared_plane[MAX_CLUSTER_TRIANGLES];
// Bounds of its distances from the eye.
groupshared float2 shared_reach[MAX_CLUSTER_TRIANGLES];
// The first cell of the box of cells it may cover, the box's width, and the cells in it.
groupshared uint3 shared_box[MAX_CLUSTER_TRIANGLES];
groupshared uint shared_cells[MAX_CLUSTER_TRIANGLES];
// Albedo and opacity, then emission and anisotropy.
groupshared float4 shared_tint[MAX_CLUSTER_TRIANGLES];
groupshared float4 shared_glow[MAX_CLUSTER_TRIANGLES];

void add_smoke(FroxelRoot r, uint3 f, float3 tint, float3 emission, float anisotropy, float depth)
{
    uint first = smoke_index(r, f);
    float3 scatter = tint * depth * SMOKE_DEPTH_SCALE;
    float3 light = emission * depth * SMOKE_EMISSION_SCALE;
    InterlockedAdd(r.smoke[first], uint(depth * SMOKE_DEPTH_SCALE + 0.5));
    for (uint c = 0; c < 3; c++)
        InterlockedAdd(r.smoke[first + 1 + c], uint(scatter[c] + 0.5));
    if (any(light > 0.0))
    {
        for (uint c = 0; c < 3; c++)
            InterlockedAdd(r.smoke[first + 4 + c], uint(light[c] + 0.5));
    }
    InterlockedAdd(r.smoke[first + 7], uint(luminance_rec2020(scatter) * 0.5 * (1.0 + anisotropy) + 0.5));
}

// Places polygon `p` of the workgroup, planar with view-space corners `q`, `count` of them in order
// around it, in the columns: clipped to the near plane, with the box of cells it may cover, whose
// count it returns, and in `far` whether it reaches past the froxels; 0 and false where no pixel sees
// it.
uint place_polygon(FroxelRoot r, uint p, float3 q[4], uint count, out bool far)
{
    far = false;
    uint n = 0;
    float lo = positive_infinity();
    float hi = 0.0;
    float2 low = float2(positive_infinity());
    float2 high = -low;
    for (uint i = 0; i < count; i++)
    {
        float3 a = q[i];
        float3 b = q[i + 1 == count ? 0 : i + 1];
        bool a_in = a.z < -SMOKE_NEAR;
        bool b_in = b.z < -SMOKE_NEAR;
        for (uint k = 0; k < 2; k++)
        {
            if (k == 0 ? !a_in : a_in == b_in)
                continue;
            float3 x = k == 0 ? a : lerp(a, b, (a.z + SMOKE_NEAR) / (a.z - b.z));
            float2 c = view_column(r.volume.grid.xy, r.view, x);
            shared_corners[p * POLYGON_CORNERS + n++] = c;
            low = min(low, c);
            high = max(high, c);
            lo = min(lo, -x.z);
            hi = max(hi, length(x));
        }
    }
    float near_range = r.scene.near_range;
    if (n < 3 || smoke_hidden(r, low, high, lo))
        return 0;
    far = hi >= near_range;
    if (!(lo < near_range))
        return 0;
    float2 grid = float2(r.volume.grid.xy);
    int2 first = int2(clamp(floor(low + 0.5), 0.0, grid));
    int2 last = int2(clamp(floor(high + 0.5), -1.0, grid - 1.0));
    int2 size = max(last - first + 1, int2(0));
    float3 normal = unit_direction(cross(q[1] - q[0], q[2] - q[0]), float3(0.0));
    shared_corner_count[p] = n;
    shared_plane[p] = float4(normal, dot(normal, q[0]));
    shared_reach[p] = float2(lo, hi);
    shared_box[p] = uint3(uint2(first), uint(size.x));
    return uint(size.x * size.y);
}

// The area of the part of polygon `p` in the cell of column `cell`, a square of side 1 around it,
// or 0 where that is only rounding, and in `center` that part's centroid in column coordinates. By
// Green's theorem both are sums over the polygon's edges of integrals along x of the height of the
// cell below the edge, which is linear in up to three stretches: where the edge runs below the
// cell, through it and above it.
float cell_coverage(uint p, float2 cell, out float2 center)
{
    float2 corner = cell - 0.5;
    uint n = shared_corner_count[p];
    float3 sum = float3(0.0);
    float crossed = 0.0;
    float2 a = shared_corners[p * POLYGON_CORNERS + n - 1] - corner;
    for (uint i = 0; i < n; i++)
    {
        float2 b = shared_corners[p * POLYGON_CORNERS + i] - corner;
        float x0 = saturate(a.x);
        float x1 = saturate(b.x);
        if (x0 != x1)
        {
            float slope = (b.y - a.y) / (b.x - a.x);
            float y0 = a.y + (x0 - a.x) * slope;
            float y1 = b.y + (x1 - b.x) * slope;
            float rise = y1 - y0;
            float2 cuts = rise != 0.0 ? saturate(float2(-y0, 1.0 - y0) / rise) : float2(0.0, 1.0);
            float4 t = float4(0.0, min(cuts.x, cuts.y), max(cuts.x, cuts.y), 1.0);
            float4 x = lerp(float4(x0), float4(x1), t);
            float4 h = saturate(lerp(float4(y0), float4(y1), t));
            float3 dx = x.yzw - x.xyz;
            float3 h0 = h.xyz;
            float3 h1 = h.yzw;
            crossed += abs(x1 - x0);
            sum.x += dot(dx, h0 + h1) / 2.0;
            sum.y += dot(dx, x.xyz * (2.0 * h0 + h1) + x.yzw * (h0 + 2.0 * h1)) / 6.0;
            sum.z += dot(dx, h0 * h0 + h0 * h1 + h1 * h1) / 6.0;
        }
        a = b;
    }
    center = corner + saturate(sum.yz / sum.x);
    return abs(sum.x) > COVERAGE_ROUNDING * crossed ? abs(sum.x) : 0.0;
}

// Adds polygon `p`'s part in cell `i` of its box to the cell's froxel.
void splat_cell(FroxelRoot r, uint p, uint i)
{
    uint3 box = shared_box[p];
    uint row = i / box.z;
    uint2 cell = box.xy + uint2(i - row * box.z, row);
    float near_range = r.scene.near_range;
    float2 reach = shared_reach[p];
    if (!smoke_seen(r, cell, uint(froxel_slice(reach.x, r.volume.grid.z, near_range))))
        return;
    float2 center;
    float coverage = cell_coverage(p, float2(cell), center);
    if (!(coverage > 0.0))
        return;
    float4 plane = shared_plane[p];
    float along = dot(plane.xyz, normalize(unjittered_ray(r.view, column_pixel(r, center))));
    float t = abs(along) > 1e-6 ? plane.w / along : 0.5 * (reach.x + reach.y);
    t = clamp(t, reach.x, reach.y);
    if (!(t < near_range))
        return;
    uint slice = min(uint(froxel_slice(t, r.volume.grid.z, near_range)), r.volume.grid.z - 1);
    float4 tint = shared_tint[p];
    float4 glow = shared_glow[p];
    float depth = -log(1.0 - min(coverage * tint.w, SMOKE_MAX_OPACITY));
    add_smoke(r, uint3(cell, slice), tint.xyz, glow.xyz, glow.w, depth);
}

// The corners of a cluster of two triangles in order around their outline, when they share an
// edge, and in `middle` the barycentrics of that edge's middle on the first, else a triangle's
// centroid.
bool quad_outline(ProducerClusterGpu k, out uint4 outline, out float2 middle)
{
    outline = uint4(0);
    middle = float2(1.0 / 3.0);
    if (uint(k.tri_count) != 2)
        return false;
    uint3 a = cluster_corners(k, 0);
    uint3 b = cluster_corners(k, 1);
    for (uint i = 0; i < 3; i++)
    {
        uint u = a[i];
        uint v = a[(i + 1) % 3];
        if (any(b == u) && any(b == v))
        {
            outline = uint4(u, b.x + b.y + b.z - u - v, v, a[(i + 2) % 3]);
            middle = float2(i != 2 ? 0.5 : 0.0, i != 0 ? 0.5 : 0.0);
            return true;
        }
    }
    return false;
}

// Places the polygon over the cluster-local corners `corners`, `count` of them, as polygon `p` of
// the workgroup, with the look at their uv and vertex color centroid, or where its surface picks
// what it shows, at `middle` of triangle `p` of the cluster.
void place_corners(ParticleDraw d, uint p, uint4 corners, uint count, float2 middle)
{
    // Stays 0 where the polygon adds nothing.
    shared_cells[p] = 0;
    float3 q[4];
    float3 relative = float3(0.0);
    float2 uv = float2(0.0);
    float4 color = float4(0.0);
    for (uint i = 0; i < count; i++)
    {
        uint vertex = d.cluster.first_vertex + corners[i];
        float3 x = place(d.placement, d.batch.positions[vertex]);
        q[i] = view_from_relative(root.view, x);
        relative += x;
    }
    bool far;
    uint cells = place_polygon(root, p, q, count, far);
    if (cells == 0 && !far)
        return;
    for (uint i = 0; i < count; i++)
    {
        uint vertex = d.cluster.first_vertex + corners[i];
        uv += producer_uv(d.batch.attrs[vertex]);
        color += producer_vertex_color(d.batch, vertex);
    }
    float3 albedo, emission;
    float opacity, anisotropy;
    SurfaceInput i = particle_input(root.scene, d.vc.material, uv / float(count), color / float(count));
    i = smoke_input(root.scene, d.vc.instance, d.vc.cluster, p, middle, safe_normalize(relative), i);
    smoke_look<Surface>(i, albedo, emission, opacity, anisotropy);
    if (!(opacity > 0.0))
        return;
    shared_tint[p] = float4(albedo, opacity);
    shared_glow[p] = float4(emission, anisotropy);
    shared_cells[p] = cells;
    if (far)
        InterlockedOr(root.volume.lights.far_smoke, 1u);
}

[shader("compute")]
[numthreads(SMOKE_LANES, 1, 1)]
void main(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    ParticleDraw d;
    uint polygons = 0;
    if (smoke_draw(root.scene, root.view, root.raster, group, d))
    {
        uint4 outline;
        float2 middle;
        bool quad = quad_outline(d.cluster, outline, middle);
        polygons = quad ? 1 : uint(d.cluster.tri_count);
        for (uint p = lane; p < polygons; p += SMOKE_LANES)
            place_corners(d, p, quad ? outline : uint4(cluster_corners(d.cluster, p), 0), quad ? 4 : 3, middle);
    }
    GroupMemoryBarrierWithGroupSync();
    // Each lane finds its next cell before it adds it, so that lanes in different polygons add theirs
    // together.
    uint p = 0;
    for (uint i = lane;; i += SMOKE_LANES)
    {
        while (p < polygons && i >= shared_cells[p])
            i -= shared_cells[p++];
        if (p >= polygons)
            break;
        splat_cell(root, p, i);
    }
}
