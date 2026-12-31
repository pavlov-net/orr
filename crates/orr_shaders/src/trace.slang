/// Inline ray tracing. This is the only module that names `RayQuery`: kernels trace through
/// the functions below and never hold a query themselves.
///
/// A hit is any committed status other than none. Linear swept sphere hits commit with a
/// status that is neither triangle nor procedural, so `Hit.triangle` is false for them and
/// their cluster id is -1. Their primitive index is the segment's.
module trace;

import orr_shaders.abi;
import orr_shaders.features;
import orr_shaders.metal_triangle;

/// TLAS instance mask bits.
[Host] public static const uint MASK_OPAQUE = 0x01;     // opaque and alpha-tested geometry, as the rays a path scatters see it
[Host] public static const uint MASK_PARTICLE = 0x02;   ///< particle batches, and Gaussian splats for shadow rays
[Host] public static const uint MASK_MEDIUM = 0x04;     ///< medium proxies (AABBs)
public static const uint MASK_LIGHT = 0x08;      ///< sphere and rect light proxies (AABBs)
[Host] public static const uint MASK_DIELECTRIC = 0x80; ///< dielectric and presence surfaces
/// Geometry of the dielectric class, which bounds an interior where its material is solid: the
/// glass a manifold walk may cross. Its instances carry MASK_DIELECTRIC too.
[Host] public static const uint MASK_INTERIOR = 0x40;
/// Opaque and alpha-tested geometry as shadow rays see it: an entry can show shadow rays and
/// camera rays another form, or none.
[Host] public static const uint MASK_SHADOW = 0x10;
/// Opaque and alpha-tested geometry as camera rays see it, as `MASK_SHADOW`.
[Host] public static const uint MASK_CAMERA = 0x20;
/// Opaque and alpha-tested geometry as any ray sees it.
public static const uint MASK_OPAQUE_KINDS = MASK_OPAQUE | MASK_SHADOW | MASK_CAMERA;

/// What an any-hit shader does with its candidate: ignore it, accept it, or accept it and end the
/// search.
public static const uint ANY_HIT_IGNORE = 0;
public static const uint ANY_HIT_ACCEPT = 1; ///< accept the candidate and go on searching
public static const uint ANY_HIT_END = 2;    ///< accept the candidate and end the search

/// Candidate classes. An instance with a custom index holds its class there; under one with custom
/// index 0, whose mask covers every class it shows, each cluster has its own (`ITraced`) and other
/// geometry is CLASS_OPAQUE.
public static const uint CLASS_OPAQUE = 0; // opaque or alpha-tested
/// glass and other refracting dielectrics
[Host] public static const uint CLASS_DIELECTRIC = 1;
/// surfaces of MATERIAL_PRESENCE materials, which rays see in proportion to their presence
public static const uint CLASS_PRESENCE = 2;
public static const uint CLASS_PARTICLE = 3; ///< particles
public static const uint CLASS_MEDIUM = 4;   ///< medium proxies
public static const uint CLASS_LIGHT = 5;    ///< light proxies
/// Gaussian splats (AABBs), which rays stop at in proportion to their opacity
[Host] public static const uint CLASS_SPLAT = 6;

/// What a trace traverses, and where its candidates' classes come from beside the custom index.
public interface ITraced
{
    /// The structure the trace traverses.
    Tlas tlas();
    /// The CLASS_* of cluster `cluster_id` on instance `instance_index`, whose custom index is 0.
    uint cluster_class(uint instance_index, uint cluster_id);
    /// Called with the instance of each trace's committed hit, and of each candidate that takes some of
    /// the light in `trace_transmittance`.
    void met(uint instance_index);
}

/// A TLAS whose cluster geometry under custom index 0 is all CLASS_OPAQUE: a structure that holds
/// no scene's classes.
public struct OpaqueClusters : ITraced
{
    Tlas at;  ///< the structure

    /// The structure the trace traverses: `at`.
    Tlas tlas()
    {
        return at;
    }

    /// CLASS_OPAQUE for every cluster.
    uint cluster_class(uint instance_index, uint cluster_id)
    {
        return CLASS_OPAQUE;
    }

    /// Nothing.
    void met(uint instance_index)
    {
    }
}

/// `OpaqueClusters` over `tlas`.
public OpaqueClusters opaque_clusters(Tlas tlas)
{
    OpaqueClusters t = { tlas };
    return t;
}

/// The class of a candidate or hit of `traced` on instance `instance_index`, from its custom index
/// and its cluster (-1 outside cluster geometry).
public uint class_of<T : ITraced>(T traced, uint custom_index, uint instance_index, int cluster_id)
{
    if (custom_index != 0)
        return custom_index;
    return cluster_id < 0 ? CLASS_OPAQUE : traced.cluster_class(instance_index, uint(cluster_id));
}

/// The mask bit of candidate class `class_id`. Other classes pass every mask.
public uint class_mask(uint class_id)
{
    switch (class_id)
    {
    case CLASS_OPAQUE:
        return MASK_OPAQUE_KINDS;
    case CLASS_DIELECTRIC:
        return MASK_DIELECTRIC | MASK_INTERIOR;
    case CLASS_PRESENCE:
        return MASK_DIELECTRIC;
    case CLASS_PARTICLE:
        return MASK_PARTICLE;
    // Shadow rays look for splats among what they weigh, so a ray for opaque casters alone passes them.
    case CLASS_SPLAT:
        return MASK_OPAQUE | MASK_CAMERA | MASK_PARTICLE;
    case CLASS_MEDIUM:
        return MASK_MEDIUM;
    case CLASS_LIGHT:
        return MASK_LIGHT;
    default:
        return 0xff;
    }
}

/// Ray flags beside Slang's `RAY_FLAG_*`: opacity micromaps forced to two states. Builds
/// without micromaps drop it.
[Host] public static const uint RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE = 0x400;

/// A non-opaque candidate as the candidate handlers see it.
public struct Candidate
{
    uint instance_index; ///< TLAS or PTLAS instance index
    uint custom_index;   ///< the instance's custom index
    uint geometry_index; ///< a cluster's section, or its producer cluster's material
    uint class_id;       ///< CLASS_*
    uint primitive_index;    ///< the triangle or AABB in its geometry
    int cluster_id;      ///< -1 outside cluster BLAS
    bool triangle;       ///< false for procedural (AABB) candidates
    float t;             ///< triangle candidates only
    float2 barycentrics; ///< triangle candidates only
    bool front_face;     ///< triangle candidates only
    float3 object_origin;    ///< the ray's origin in the instance's object space
    float3 object_direction; ///< the ray's direction in the instance's object space
    /// Object-space corner positions where the handler asked for them (zero elsewhere). The
    /// BLAS must allow data access.
    float3 object_positions[3];
}

/// The committed hit of a trace. On a miss the index fields are zero and `cluster_id` is -1.
public struct Hit
{
    bool hit;             ///< false on a miss
    bool triangle;        ///< false for swept sphere hits
    float t;              ///< the distance along the ray, in units of its direction
    uint instance_index;  ///< TLAS or PTLAS instance index
    uint custom_index;    ///< the instance's custom index
    uint geometry_index; ///< as `Candidate.geometry_index`
    uint class_id;  ///< CLASS_*
    uint primitive_index; ///< the triangle or swept segment in its geometry
    int cluster_id; ///< -1 outside cluster BLAS and on swept sphere hits
    float2 barycentrics;  ///< triangle hits only
    bool front_face;      ///< triangle hits only
}

/// Decides non-opaque triangle candidates for closest and any-hit traces. Implementations
/// are pure functions of the candidate that read only GPU data.
public interface IAnyHit
{
    /// True commits the candidate as a hit.
    bool accept(Candidate c);
}

/// Decides procedural candidates as well, for `trace_closest_boxes`. A handler may keep state across
/// the candidates of one trace.
public interface IBoxHit : IAnyHit
{
    /// Whether `ray` hits what the procedural candidate `c` holds, and at which distance `t`.
    [mutating]
    bool box(Candidate c, RayDesc ray, out float t);
}

/// Commits every non-opaque triangle candidate.
public struct AcceptAll : IAnyHit
{
    /// True: every candidate commits.
    bool accept(Candidate c)
    {
        return true;
    }
}

/// Gives the transmittance of each non-opaque candidate for `trace_transmittance`. A
/// handler may keep state across the candidates of one trace.
public interface ICandidate
{
    /// Whether `transmittance` reads the candidate's `object_positions`.
    bool positions(Candidate c);
    /// 0 blocks the ray, 1 lets it through unchanged. `counted` is false for candidates
    /// that do not count toward the trace's `max_candidates`.
    [mutating]
    float3 transmittance(Candidate c, out bool counted);
}

/// Decides candidates for `trace_resolve_translucent`: translucent layers resolve in depth
/// order in front of the hit; other candidates commit or not through `accept`.
public interface ITranslucent : IAnyHit
{
    /// A translucent layer: premultiplied radiance in rgb, coverage in a; coverage 0 with
    /// radiance above 0 is a layer that only emits. A procedural candidate's layer sets its
    /// distance in `c.t`. All zero means the candidate is not a layer: a triangle goes to
    /// `accept`, and a procedural candidate is never committed.
    float4 layer(inout Candidate c);
}

/// The closest hit, with non-opaque triangle candidates committed where `any_hit` accepts
/// them. Procedural candidates are skipped.
[ForceInline]
public Hit trace_closest<T : ITraced, A : IAnyHit>(T traced, RayDesc ray, uint mask, uint flags, A any_hit)
{
    float3 positions[3];
    return closest(traced, ray, mask, flags, any_hit, false, positions);
}

/// As above, and the object-space corner positions of a triangle hit, whose BLAS must allow
/// data access. On any other hit the first position is the object-space hit point and the
/// others are zero.
[ForceInline]
public Hit trace_closest<T : ITraced, A : IAnyHit>(T traced, RayDesc ray, uint mask, uint flags, A any_hit, out float3 positions[3])
{
    return closest(traced, ray, mask, flags, any_hit, true, positions);
}

/// The closest hit as `trace_closest`, procedural candidates among them where `any_hit` says the ray
/// hits them.
[ForceInline]
public Hit trace_closest_boxes<T : ITraced, A : IBoxHit>(T traced, RayDesc ray, uint mask, uint flags, inout A any_hit)
{
    float3 positions[3];
    return closest_boxes(traced, ray, mask, flags, any_hit, false, positions);
}

/// As above, with the object-space positions of a triangle hit's corners, as `trace_closest` gives
/// them.
[ForceInline]
public Hit trace_closest_boxes<T : ITraced, A : IBoxHit>(T traced, RayDesc ray, uint mask, uint flags, inout A any_hit, out float3 positions[3])
{
    return closest_boxes(traced, ray, mask, flags, any_hit, true, positions);
}

/// True when anything is hit; the first accepted hit ends the search.
[ForceInline]
public bool trace_any<T : ITraced, A : IAnyHit>(T traced, RayDesc ray, uint mask, uint flags, A any_hit)
{
    RayQuery<RAY_FLAG_NONE> q;
    begin(q, traced.tlas(), ray, mask, flags | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH);
    while (q.Proceed())
    {
        if (undecided(q, traced.tlas(), flags) && q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            Candidate c = candidate(q, traced);
            if (takes(c, mask) && any_hit.accept(c))
                q.CommitNonOpaqueTriangleHit();
        }
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING)
        return false;
    traced.met(ptlas_instance(q.CommittedInstanceIndex(), traced));
    return true;
}

// The PTLAS's own name for the instance that a ray query calls `index`.
uint ptlas_instance<T : ITraced>(uint index, T traced)
{
    __target_switch
    {
    case metal:
        return traced.tlas().ptlas_instance(index);
    default:
        return CLUSTER_STRUCTURES ? index : traced.tlas().ptlas_instance(index);
    }
}

/// The product of the transmittance of every non-opaque candidate along the ray, never
/// committing one. An opaque hit gives 0. A counted candidate past the first
/// `max_candidates` ends the trace with the product so far and sets `overflow`.
[ForceInline]
public float3 trace_transmittance<T : ITraced, H : ICandidate>(T traced, RayDesc ray, uint mask, uint flags, inout H handler, uint max_candidates, out bool overflow)
{
    uint committed_class;
    float committed_t;
    return trace_transmittance(traced, ray, mask, flags, handler, max_candidates, overflow, committed_class, committed_t);
}

/// As above, and in `committed_class` and `committed_t` the CLASS_* and distance of the opaque hit
/// that gave 0, or ~0 and +inf for none.
[ForceInline]
public float3 trace_transmittance<T : ITraced, H : ICandidate>(T traced, RayDesc ray, uint mask, uint flags, inout H handler, uint max_candidates, out bool overflow, out uint committed_class, out float committed_t)
{
    overflow = false;
    committed_class = ~0u;
    committed_t = asfloat(0x7f800000u);
    float3 product = 1;
    uint count = 0;
    RayQuery<RAY_FLAG_NONE> q;
    begin(q, traced.tlas(), ray, mask, flags);
    while (q.Proceed())
    {
        if (!undecided(q, traced.tlas(), flags))
            continue;
        Candidate c = candidate(q, traced);
        if (c.triangle && !takes(c, mask))
            continue;
        if (c.triangle && handler.positions(c))
            candidate_positions(q, c.object_positions);
        bool counted;
        float3 t = handler.transmittance(c, counted);
        if (any(t != 1.0))
            traced.met(c.instance_index);
        if (counted)
        {
            if (count == max_candidates)
            {
                overflow = true;
                q.Abort();
                break;
            }
            count++;
        }
        product *= t;
        if (all(product == 0))
        {
            q.Abort();
            break;
        }
    }
    if (q.CommittedStatus() != COMMITTED_NOTHING)
    {
        product = 0;
        Hit h = committed(q, traced);
        committed_class = h.class_id;
        committed_t = h.t;
    }
    return product;
}

/// The number of depth-ordered layers `trace_resolve_translucent` keeps; further layers
/// composite in arrival order behind them.
public static const uint TRANSLUCENT_BINS = 4;

/// What the layers `trace_resolve_translucent` composited cover along its ray, as it composited
/// them: each depth-ordered layer's distance and coverage, and the tail's as one layer at the
/// nearest distance of its own.
public struct LayerCover
{
    float depth[TRANSLUCENT_BINS];    ///< each depth-ordered layer's distance along the ray
    float coverage[TRANSLUCENT_BINS]; ///< each depth-ordered layer's coverage, in [0, 1]
    float tail_depth;  ///< the nearest distance of the layers behind the depth-ordered ones
    float tail_coverage;              ///< those layers' coverage as one layer

    /// The share of the light from `s` along the ray that passes the layers in front of it.
    float passed(float s)
    {
        float passed = s > tail_depth ? 1.0 - tail_coverage : 1.0;
        for (uint i = 0; i < TRANSLUCENT_BINS; i++)
        {
            if (s > depth[i])
                passed *= 1.0 - coverage[i];
        }
        return passed;
    }
}

/// A cover of no layers.
public LayerCover uncovered()
{
    LayerCover c;
    for (uint i = 0; i < TRANSLUCENT_BINS; i++)
    {
        c.depth[i] = asfloat(0x7f800000u);
        c.coverage[i] = 0.0;
    }
    c.tail_depth = asfloat(0x7f800000u);
    c.tail_coverage = 0.0;
    return c;
}

/// The closest hit as `trace_closest`, and the translucent layers in front of it composited
/// into `layers` (premultiplied radiance in rgb, total coverage in a), procedural candidates
/// among them. The nearest `TRANSLUCENT_BINS` layers composite in depth order, later ones in
/// arrival order behind them; the arrival-order tail is dropped only when all of it lies
/// behind the hit, so a ray that holds every opaque hit out with `TMax` keeps none behind
/// one. At most `max_candidates` candidates are visited.
[ForceInline]
public Hit trace_resolve_translucent<T : ITraced, H : ITranslucent>(T traced, RayDesc ray, uint mask, uint flags, H handler, uint max_candidates, out float4 layers)
{
    float3 positions[3];
    LayerCover cover;
    return translucent(traced, ray, mask, flags, handler, max_candidates, false, positions, layers, cover);
}

/// As above, and in `cover` what the layers cover along the ray.
[ForceInline]
public Hit trace_resolve_translucent<T : ITraced, H : ITranslucent>(T traced, RayDesc ray, uint mask, uint flags, H handler, uint max_candidates, out float4 layers, out LayerCover cover)
{
    float3 positions[3];
    return translucent(traced, ray, mask, flags, handler, max_candidates, false, positions, layers, cover);
}

/// As the first, with the hit's corner positions as in `trace_closest`.
[ForceInline]
Hit trace_resolve_translucent<T : ITraced, H : ITranslucent>(T traced, RayDesc ray, uint mask, uint flags, H handler, uint max_candidates, out float4 layers, out float3 positions[3])
{
    LayerCover cover;
    return translucent(traced, ray, mask, flags, handler, max_candidates, true, positions, layers, cover);
}

[ForceInline]
Hit closest<T : ITraced, A : IAnyHit>(T traced, RayDesc ray, uint mask, uint flags, A any_hit, bool fetch, out float3 positions[3])
{
    RayQuery<RAY_FLAG_NONE> q;
    begin(q, traced.tlas(), ray, mask, flags);
    while (q.Proceed())
    {
        if (undecided(q, traced.tlas(), flags) && q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            Candidate c = candidate(q, traced);
            if (takes(c, mask) && any_hit.accept(c))
                q.CommitNonOpaqueTriangleHit();
        }
    }
    Hit h = committed(q, traced);
    committed_positions(q, fetch, h, positions);
    return h;
}

[ForceInline]
Hit closest_boxes<T : ITraced, A : IBoxHit>(T traced, RayDesc ray, uint mask, uint flags, inout A any_hit, bool fetch, out float3 positions[3])
{
    RayQuery<RAY_FLAG_NONE> q;
    begin(q, traced.tlas(), ray, mask, flags);
    while (q.Proceed())
    {
        if (!undecided(q, traced.tlas(), flags))
            continue;
        Candidate c = candidate(q, traced);
        if (!takes(c, mask))
            continue;
        if (c.triangle)
        {
            if (any_hit.accept(c))
                q.CommitNonOpaqueTriangleHit();
            continue;
        }
        float t;
        if (any_hit.box(c, ray, t) && t >= ray.TMin && t < q.CommittedRayT())
            q.CommitProceduralPrimitiveHit(t);
    }
    Hit h = committed(q, traced);
    committed_positions(q, fetch, h, positions);
    return h;
}

[ForceInline]
Hit translucent<T : ITraced, H : ITranslucent>(T traced, RayDesc ray, uint mask, uint flags, H handler, uint max_candidates, bool fetch, out float3 positions[3], out float4 layers, out LayerCover cover)
{
    float4 bins[TRANSLUCENT_BINS];
    float depth[TRANSLUCENT_BINS];
    for (uint i = 0; i < TRANSLUCENT_BINS; i++)
    {
        bins[i] = 0;
        depth[i] = ray.TMax;
    }
    float4 tail = 0;
    float tail_near = ray.TMax;
    uint count = 0;
    RayQuery<RAY_FLAG_NONE> q;
    begin(q, traced.tlas(), ray, mask, flags);
    while (q.Proceed())
    {
        if (!undecided(q, traced.tlas(), flags))
            continue;
        if (count == max_candidates)
        {
            q.Abort();
            break;
        }
        Candidate c = candidate(q, traced);
        // A splat is a hit, never a layer.
        if (c.class_id == CLASS_SPLAT)
            continue;
        count++;
        if (c.triangle && !takes(c, mask))
            continue;
        float4 layer = handler.layer(c);
        if (any(layer != 0))
        {
            // Insert in depth order; whatever falls off the last bin joins the tail.
            float t = c.t;
            for (uint i = 0; i < TRANSLUCENT_BINS; i++)
            {
                if (t < depth[i])
                {
                    float4 v = bins[i];
                    float d = depth[i];
                    bins[i] = layer;
                    depth[i] = t;
                    layer = v;
                    t = d;
                }
            }
            if (any(layer != 0))
            {
                tail = over(tail, layer);
                tail_near = min(tail_near, t);
            }
        }
        else if (c.triangle && handler.accept(c))
        {
            q.CommitNonOpaqueTriangleHit();
        }
    }
    Hit h = committed(q, traced);
    committed_positions(q, fetch, h, positions);
    float limit = h.hit ? h.t : ray.TMax;
    layers = 0;
    cover = uncovered();
    for (uint i = 0; i < TRANSLUCENT_BINS; i++)
    {
        if (depth[i] < limit)
        {
            layers = over(layers, bins[i]);
            cover.depth[i] = depth[i];
            cover.coverage[i] = bins[i].a;
        }
    }
    if (tail_near < limit)
    {
        layers = over(layers, tail);
        cover.tail_depth = tail_near;
        cover.tail_coverage = tail.a;
    }
    return h;
}

// `back` composited behind `front`, both premultiplied.
float4 over(float4 front, float4 back)
{
    return front + (1 - front.a) * back;
}

[ForceInline]
void begin(inout RayQuery<RAY_FLAG_NONE> q, Tlas tlas, RayDesc ray, uint mask, uint flags)
{
    __target_switch
    {
    case metal:
        metal_begin(q, tlas.get(), ray.Origin, ray.Direction, ray.TMin, ray.TMax, mask, flags);
    default:
        // `undecided` turns away what this flag culls.
        if (!CLUSTER_STRUCTURES)
            flags &= ~RAY_FLAG_CULL_NON_OPAQUE;
        if (MICROMAPS)
        {
            spirv_asm
            {
                OpCapability RayTracingOpacityMicromapKHR;
                OpExtension "SPV_KHR_opacity_micromap"
            };
            q.TraceRayInline(tlas.get(), flags, mask, ray);
        }
        else
            q.TraceRayInline(tlas.get(), flags & ~RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, mask, ray);
    }
}

// Slang's own Metal flag mapping drops RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH.
void metal_begin(inout RayQuery<RAY_FLAG_NONE> q, RaytracingAccelerationStructure tlas, float3 origin, float3 direction, float t_min, float t_max, uint mask, uint flags)
{
    __requirePrelude(R"(
inline metal::raytracing::intersection_params orr_ray_params(uint flags)
{
    metal::raytracing::intersection_params p;
    orr_ray_set_flags(p, flags);
    return p;
}
)");
    __intrinsic_asm "($0)->reset(metal::raytracing::ray($2, $3, $4, $5), $1, $6, orr_ray_params($7))";
}

[ForceInline]
Candidate candidate<T : ITraced>(inout RayQuery<RAY_FLAG_NONE> q, T traced)
{
    Candidate c;
    c.instance_index = q.CandidateInstanceIndex();
    c.custom_index = q.CandidateInstanceID();
    c.geometry_index = q.CandidateGeometryIndex();
    c.primitive_index = q.CandidatePrimitiveIndex();
    c.triangle = q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE;
    c.t = c.triangle ? q.CandidateTriangleRayT() : 0;
    c.barycentrics = c.triangle ? q.CandidateTriangleBarycentrics() : float2(0);
    c.front_face = c.triangle && q.CandidateTriangleFrontFace();
    c.object_origin = q.CandidateObjectRayOrigin();
    c.object_direction = q.CandidateObjectRayDirection();
    c.object_positions[0] = 0;
    c.object_positions[1] = 0;
    c.object_positions[2] = 0;
    __target_switch
    {
    case metal:
        c.cluster_id = -1;
        if (c.triangle && metal_cluster_instance(c.custom_index))
        {
            uint* d = (uint*)metal_candidate_data(q);
            c.cluster_id = metal_triangle_cluster(d);
            c.geometry_index = metal_triangle_geometry(d);
            c.primitive_index = metal_triangle_index(d);
        }
        c.custom_index &= 0xffffff;
        c.instance_index = traced.tlas().ptlas_instance(c.instance_index);
    default:
        if (CLUSTER_STRUCTURES)
        {
            c.cluster_id = q.CandidateClusterID();
        }
        else
        {
            c.cluster_id = -1;
            if (c.triangle)
            {
                ClusterTriangle at = traced.tlas().cluster_triangle(c.instance_index, c.geometry_index, c.primitive_index);
                c.cluster_id = at.cluster_id;
                c.primitive_index = at.triangle;
            }
            c.instance_index = traced.tlas().ptlas_instance(c.instance_index);
        }
    }
    c.class_id = class_of(traced, c.custom_index, c.instance_index, c.cluster_id);
    return c;
}

// Metal has no cluster acceleration structures and fetches no corners from hits. The backend
// gives every triangle primitive data that leads to both (`orr_shaders::abi::METAL_TRIANGLE_WORDS`),
// and marks the instances of its stand-ins for cluster BLAS in their user ID.
bool metal_cluster_instance(uint user)
{
    __intrinsic_asm "((($0) & ORR_INSTANCE_CLUSTER) != 0u)";
}

uint64_t metal_candidate_data(inout RayQuery<RAY_FLAG_NONE> q)
{
    __intrinsic_asm "reinterpret_cast<ulong>(($0)->get_candidate_primitive_data())";
}

uint64_t metal_committed_data(inout RayQuery<RAY_FLAG_NONE> q)
{
    __intrinsic_asm "reinterpret_cast<ulong>(($0)->get_committed_primitive_data())";
}

/// Whether a ray with mask `mask` takes a triangle candidate of class `class_id`. An instance's
/// mask covers every class it shows, so a ray whose mask misses a class still meets that class's
/// clusters in a mixed BLAS, where the cluster's class turns away its non-opaque candidates. Solid
/// glass is opaque in the AS, so it commits before any screening and stops a ray that reaches it,
/// unless the ray or its instance forces it non-opaque. A ray that takes both opaque and
/// dielectric geometry has no class to turn away.
[ForceInline]
public bool class_taken(uint class_id, uint mask)
{
    return ((mask & MASK_OPAQUE_KINDS) != 0 && (mask & MASK_DIELECTRIC) != 0) || (class_mask(class_id) & mask) != 0;
}

[ForceInline]
bool takes(Candidate c, uint mask)
{
    return class_taken(c.class_id, mask);
}

// Whether the candidate a query of flags `flags` stopped at is the trace's handler's to decide. Two
// kinds of query stop at others, where the triangle's and the ray's opacity decide first and an
// opaque triangle commits here: Metal's, which know no micromaps (`orr_shaders::abi::METAL_TRACE`),
// and those without `CLUSTER_STRUCTURES`, where a geometry with one non-opaque triangle has none
// the query takes for opaque.
[ForceInline]
bool undecided(inout RayQuery<RAY_FLAG_NONE> q, Tlas tlas, uint flags)
{
    __target_switch
    {
    case metal:
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
            return !metal_ignores_box(q, flags);
        uint opacity = metal_triangle_opacity(q, flags);
        if (metal_commits(opacity))
            q.CommitNonOpaqueTriangleHit();
        return metal_asks(opacity);
    default:
        if (CLUSTER_STRUCTURES)
            return true;
        if (q.CandidateType() != CANDIDATE_NON_OPAQUE_TRIANGLE)
        {
            // NVIDIA's compiler crashes where a box's opacity goes straight into a `||`.
            uint culled_by = q.CandidateProceduralPrimitiveNonOpaque() ? RAY_FLAG_CULL_NON_OPAQUE : 0;
            return (flags & culled_by) == 0;
        }
        ClusterTriangle at = tlas.cluster_triangle(q.CandidateInstanceIndex(), q.CandidateGeometryIndex(), q.CandidatePrimitiveIndex());
        if (!at.opaque_to(flags))
            return (flags & RAY_FLAG_CULL_NON_OPAQUE) == 0;
        if ((flags & RAY_FLAG_CULL_OPAQUE) == 0)
            q.CommitNonOpaqueTriangleHit();
        return false;
    }
}

uint metal_triangle_opacity(inout RayQuery<RAY_FLAG_NONE> q, uint flags)
{
    __intrinsic_asm "orr_ray_triangle_opacity(($0)->get_candidate_primitive_data(), ($0)->get_candidate_triangle_barycentric_coord(), ($0)->get_candidate_user_instance_id(), $1)";
}

bool metal_commits(uint opacity)
{
    __intrinsic_asm "(($0) == ORR_RAY_COMMITS)";
}

bool metal_asks(uint opacity)
{
    __intrinsic_asm "(($0) == ORR_RAY_ASKS)";
}

bool metal_ignores_box(inout RayQuery<RAY_FLAG_NONE> q, uint flags)
{
    __intrinsic_asm "(orr_ray_opacity(!($0)->is_candidate_non_opaque_bounding_box(), $1) == ORR_RAY_IGNORES)";
}

[ForceInline]
Hit committed<T : ITraced>(inout RayQuery<RAY_FLAG_NONE> q, T traced)
{
    Hit h;
    uint status = q.CommittedStatus();
    h.hit = status != COMMITTED_NOTHING;
    h.triangle = status == COMMITTED_TRIANGLE_HIT;
    h.t = q.CommittedRayT();
    h.instance_index = h.hit ? q.CommittedInstanceIndex() : 0;
    h.custom_index = h.hit ? q.CommittedInstanceID() : 0;
    h.geometry_index = h.hit ? q.CommittedGeometryIndex() : 0;
    h.primitive_index = h.hit ? q.CommittedPrimitiveIndex() : 0;
    h.barycentrics = h.triangle ? q.CommittedTriangleBarycentrics() : float2(0);
    h.front_face = h.triangle && q.CommittedTriangleFrontFace();
    __target_switch
    {
    case metal:
        h.cluster_id = -1;
        if (h.triangle && metal_cluster_instance(h.custom_index))
        {
            uint* d = (uint*)metal_committed_data(q);
            h.cluster_id = metal_triangle_cluster(d);
            h.geometry_index = metal_triangle_geometry(d);
            h.primitive_index = metal_triangle_index(d);
        }
        h.custom_index &= 0xffffff;
    default:
        if (CLUSTER_STRUCTURES)
        {
            h.cluster_id = h.hit ? q.CommittedClusterID() : -1;
        }
        else
        {
            h.cluster_id = -1;
            if (h.triangle)
            {
                ClusterTriangle at = traced.tlas().cluster_triangle(h.instance_index, h.geometry_index, h.primitive_index);
                h.cluster_id = at.cluster_id;
                h.primitive_index = at.triangle;
            }
        }
    }
    if (h.hit)
        h.instance_index = ptlas_instance(h.instance_index, traced);
    h.class_id = class_of(traced, h.custom_index, h.instance_index, h.cluster_id);
    if (h.hit)
        traced.met(h.instance_index);
    return h;
}

[ForceInline]
void candidate_positions(inout RayQuery<RAY_FLAG_NONE> q, inout float3 p[3])
{
    __target_switch
    {
    case metal:
        if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE)
            p = metal_triangle_corners((uint*)metal_candidate_data(q));
    default:
        p = q.CandidateGetIntersectionTriangleVertexPositions();
    }
}

// Triangle hits fetch their corners; other hits have none to fetch, and give their point.
[ForceInline]
void committed_positions(inout RayQuery<RAY_FLAG_NONE> q, bool fetch, Hit h, out float3 p[3])
{
    p[0] = 0;
    p[1] = 0;
    p[2] = 0;
    __target_switch
    {
    case metal:
        if (fetch && h.triangle)
            p = metal_triangle_corners((uint*)metal_committed_data(q));
        else if (fetch && h.hit)
            p[0] = q.CommittedObjectRayOrigin() + h.t * q.CommittedObjectRayDirection();
    default:
        if (fetch && h.triangle)
            p = q.CommittedGetIntersectionTriangleVertexPositions();
        else if (fetch && h.hit)
            p[0] = q.CommittedObjectRayOrigin() + h.t * q.CommittedObjectRayDirection();
    }
}
