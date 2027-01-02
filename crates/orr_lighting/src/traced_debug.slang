// What the debug kernels read of the traced scene: a ray's closest hit as the path rays meet
// opaque and alpha-tested geometry, named by its copy, mesh, cluster and the cut the copy's
// PTLAS instance holds, and the scene's sun. Only debug kernels import it.
module traced_debug;

import orr_shaders.abi;
import orr_shaders.random;
import orr_shaders.trace;
import orr_pack.mesh;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.lights;
import orr_scene.producer;
import orr_scene.surface;
import orr_scene.tables;
import orr_scene.visibility;
import orr_lighting.media;
import orr_lighting.path;

static const uint TRACED_NONE = 0xffffffff;

// A traced ray's closest hit.
public struct TracedHit
{
    uint hit;              // 0 on a miss
    uint class_id;         // CLASS_*
    uint instance_index;   // PTLAS instance index
    uint copy;             // slot copy, TRACED_NONE for producer entries
    int cluster_id;        // -1 outside cluster BLAS
    uint primitive;
    uint mesh_cluster;     // TRACED_NONE outside cluster BLAS
    uint model;
    uint mesh;
    uint rt_lod;           // SlotStateGpu.rt_lod of the copy's slot
    float t;
    float _pad;
    float4 normal;         // the hit's geometric normal, render space
}

// All traced views use the path rays' alpha test and two-state opacity micromaps.
Hit closest<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 origin, float3 dir, float t_max, uint mask, out HitContext context, out float3 positions[3])
{
    context = hit_context(HIT_SECONDARY, 1, RayCone(), 0.0);
    Alpha<S> a = { s, v, dir, context };
    return trace_closest(scene_traced(s), path_ray(origin, dir, t_max), mask, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, a, positions);
}

public TracedHit traced_hit<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 origin, float3 dir, float t_max, uint mask)
{
    HitContext context;
    float3 positions[3];
    Hit h = closest<S>(s, v, origin, dir, t_max, mask, context, positions);
    TracedHit o = TracedHit();
    o.copy = TRACED_NONE;
    o.mesh_cluster = TRACED_NONE;
    o.model = TRACED_NONE;
    o.mesh = TRACED_NONE;
    o.rt_lod = TRACED_NONE;
    o.cluster_id = -1;
    if (!h.hit)
        return o;
    o.hit = 1;
    o.class_id = h.class_id;
    o.instance_index = h.instance_index;
    o.cluster_id = h.cluster_id;
    o.primitive = h.primitive_index;
    o.t = h.t;
    uint copy;
    if (hit_copy(s, h.instance_index, copy))
    {
        o.copy = copy;
        InstanceGpu inst = traced_record(s, copy);
        o.model = inst.model;
        o.mesh = s.models[inst.model].mesh;
        o.mesh_cluster = s.clusters[h.cluster_id].mesh_cluster;
        o.rt_lod = s.slot_state[copy_slot(copy)].rt_lod;
    }
    SurfaceHit sh = resolve_hit<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, false, context);
    o.normal = float4(sh.surface.geometric_normal, 0.0);
    return o;
}

// A ray's closest hit as its triangle lies in the acceleration structure.
public struct TracedCorners
{
    bool hit;
    bool triangle;     // false on strands' swept spheres, which have no corners
    float3 corners[3]; // render space
    PathVertex vertex; // what rays leave the hit from
}

// The closest hit as `traced_hit` finds it, with the corners the structure holds for it.
public TracedCorners traced_corners<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 origin, float3 dir, bool lit)
{
    HitContext context;
    float3 positions[3];
    Hit h = closest<S>(s, v, origin, dir, positive_infinity(), MASK_OPAQUE | MASK_DIELECTRIC, context, positions);
    TracedCorners o = TracedCorners();
    o.hit = h.hit;
    if (!h.hit)
        return o;
    if (lit)
    {
        SurfaceHit sh = resolve_hit<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, false, context);
        o.vertex = hit_vertex(v, sh, dir);
    }
    if (!h.triangle)
        return o;
    Placement placement;
    uint entry;
    if (hit_producer(s, h.instance_index, entry))
    {
        // Strand tubes have fetched corners but no triangles in the entry's own batch.
        if (!producer_render_placement(s, s.producers[entry], placement))
            return o;
    }
    else
    {
        TracedTriangle tri;
        if (!traced_triangle(s, h.instance_index, uint(h.cluster_id), h.primitive_index, FRAME_NOW, tri))
            return o;
        placement = tri.placement;
        // A placed element's fetched positions are in its edit's space.
        if (tri.placed)
            positions = tri.corners.position;
    }
    o.triangle = true;
    for (uint i = 0; i < 3; i++)
        o.corners[i] = place(placement, positions[i]);
    return o;
}

// A hash that names cluster `cluster` of the producer entry at PTLAS index `index` by the place of its
// first vertex in the world: entries emit their clusters anew every frame, in any order.
uint emitted_name(SceneRoot* s, uint index, uint cluster)
{
    uint entry;
    if (!hit_producer(s, index, entry) || s.batches[entry].clusters == nullptr)
        return hash_combine(index, cluster);
    Placement placement;
    producer_render_placement(s, s.producers[entry], placement);
    ProducerBatch b = s.batches[entry];
    ProducerClusterGpu k = b.clusters[cluster];
    uint last = uint(k.vertex_count) - 1;
    float3 p0 = place(placement, b.positions[k.first_vertex]);
    float3 p1 = place(placement, b.positions[k.first_vertex + last / 2]);
    float3 p2 = place(placement, b.positions[k.first_vertex + last]);
    // Steps of up to a quarter of its size. Vertices often lie on a grid of powers of two, so the
    // steps' edges lie off it.
    float size = max(max(distance(p0, p1), distance(p1, p2)), max(distance(p2, p0), 1e-3));
    int level = int(ceil(log2(size))) - 3;
    int3 cell;
    float3 offset;
    world_cell(s.origin_cell.xyz, float3(0.0), p0, uint(s.origin_cell.w), cell, offset);
    uint3 at = pcg3d(uint3(int3(floor(offset * exp2(-float(level)) + 0.37))));
    uint3 c = pcg3d(uint3(cell));
    return hash_combine(hash_combine(hash_combine(entry, uint(level)), at.x), c.x);
}

// A ray's closest hit, with either the cluster's name or the shaded surface.
public struct TracedSurface
{
    bool hit;
    uint cluster;     // a hash that names it from frame to frame
    GSurface surface;
}

public TracedSurface traced_surface<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 origin, float3 dir, uint mask, bool clusters)
{
    HitContext context;
    float3 positions[3];
    Hit h = closest<S>(s, v, origin, dir, positive_infinity(), mask, context, positions);
    TracedSurface o = TracedSurface();
    o.hit = h.hit;
    if (!h.hit)
        return o;
    if (clusters)
    {
        uint copy;
        if (hit_copy(s, h.instance_index, copy))
            o.cluster = hash_combine(s.models[traced_record(s, copy).model].mesh, s.clusters[h.cluster_id].mesh_cluster);
        else
            o.cluster = emitted_name(s, h.instance_index, uint(h.cluster_id));
    }
    else
        o.surface = resolve_hit<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, false, context).surface;
    return o;
}

// The direction toward the scene's first directional light; false without one.
public bool sun_direction(SceneRoot* s, out float3 dir)
{
    dir = float3(0.0);
    for (uint i = 0; i < s.light_capacity; i++)
    {
        if (s.lights[i].kind == LIGHT_DIRECTIONAL)
        {
            dir = s.lights[i].direction;
            return true;
        }
    }
    return false;
}
