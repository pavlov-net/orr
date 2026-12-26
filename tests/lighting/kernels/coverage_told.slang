// What a linked surface's coverage is told of the triangles along rays, by the inline handlers and as
// the pipeline's any-hit shaders ask it.
#include "orr_root.h"
import orr_shaders.random;
import orr_shaders.trace;
import orr_scene.hit;

static uint told_cluster;
static uint told_element;

// Another coverage wherever something that every candidate has is another.
struct Told : ISurface
{
    override static bool coverage(SurfaceInput i, out float coverage)
    {
        told_cluster = i.cluster;
        told_element = i.element;
        uint4 triangle = uint4(i.instance, i.element, i.cluster, i.primitive);
        uint4 rest = uint4(i.material, i.user_tag, asuint(i.barycentrics));
        coverage = unit_float(pcg4d(pcg4d(triangle) ^ rest).x);
        return true;
    }

    override static uint coverage_reads(SurfaceInput i)
    {
        return 0;
    }
}

typealias ToldSurface = Surfaces<Told, Told>;

struct Both : IAnyHit
{
    SceneRoot* scene;
    ViewConstants* view;
    float3 dir;
    HitContext context;
    uint* told;

    bool accept(Candidate c)
    {
        if (c.cluster_id < 0)
            return false;
        uint section;
        float by_query = resolve_presence_section<ToldSurface>(scene, view, dir, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, context, false, section);
        if (section == MATERIAL_NONE || scene.materials[section].surface == 0)
            return false;
        if (told_cluster != 0)
            InterlockedAdd(told[2], 1);
        if (told_element != NO_ELEMENT)
            InterlockedAdd(told[3], 1);
        float by_record = record_presence<ToldSurface>(scene, view, dir, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, context, section, 0, true, false, CandidateRay());
        InterlockedAdd(told[by_query == by_record ? 0 : 1], 1);
        return false;
    }
}

struct Root
{
    SceneRoot* scene;
    ViewConstants* view;
    float4* origins;
    // The candidates told alike, those told otherwise, those of a cluster other than 0 and those of
    // an element.
    uint* told;
    float4 dir;
    uint count;
    uint _pad1;
    uint64_t _pad2;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.count)
        return;
    float3 dir = root.dir.xyz;
    RayCone cone = { 0.0, 0.0 };
    Both both = { root.scene, root.view, dir, hit_context(HIT_SECONDARY, 1, cone, 0.0), root.told };
    RayDesc ray = { root.origins[id.x].xyz, 0.0, dir, 20.0 };
    trace_any(scene_traced(root.scene), ray, MASK_OPAQUE, RAY_FLAG_FORCE_NON_OPAQUE, both);
}
