// Rays as jobs. A client that wants rays traced writes one job per ray, the tracer's whole input:
// lane i of a tracer reads job i and nothing of the client's, so one tracer serves every client.
// The tracer writes a result record per job at the job's index.
//
// A tracer is thin: it handles the candidates that are cheap and common itself (the alpha test
// where micromaps leave one, presence layers, particles, a linked surface's coverage, a medium
// proxy without a volume) and flags a ray that meets one it does not resolve, without
// approximating it. Its client lists the flagged rays and retraces each with the full handling
// (`surface_visibility`), which writes the same result whole. A flagged ray that the thin trace
// finds blocked ends at 0 there, since nothing the full handling adds lets light through an opaque
// hit.
//
// Shadow rays are the one kind built: `trace_shadow` is the thin tracer, `rays/shadow.slang` its
// kernel. Neither record names how the tracer runs, so a ray tracing pipeline whose raygen reads
// job i and whose any-hit takes `ThinShadow`'s candidates could serve the same lists.
module rays;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.scene_may;
import orr_scene.splats;
import orr_scene.visibility;
import orr_lighting.media;
import orr_lighting.shadow;
import orr_lighting.specialize;

// Jobs per workgroup of a tracer, one per lane.
public static const uint RAY_GROUP = 32;

// Workgroups per row of a list's indirect dispatch. A dispatch covers whole rows, so a short row
// leaves few workgroups idle past the list's end.
static const uint RAY_ROW = 1024;

// The bits of `RayJob.word` under the JOB_* ones: the client's index, so a list's jobs come from
// this many records of the client at most.
[Host] public static const uint JOB_USER_BITS = 26;
// The ray goes to the environment, whose map holds the linked medium.
public static const uint JOB_ENVIRONMENT = 1u << 26;
// A shadow ray of a light surfaces cast no shadow from: it meets medium proxies alone.
public static const uint JOB_MEDIA_ONLY = 1u << 27;
// A ray whose light may come through the surfaces of solid glass, which a manifold walk takes
// where the ray meets solid glass: the client's, which the tracer does not read.
public static const uint JOB_WALKS = 1u << 28;
// A walking job whose light's other chains seeded walks look for wherever its ray goes: the
// client's.
public static const uint JOB_SEEDS = 1u << 29;
// A froxel's job toward a shadowed light that walks first from the start direction of a chain its
// froxel took of late, as its own walk, which `RayJob.extra` holds: the client's.
public static const uint JOB_RECALL = 1u << 30;
// Of those, one whose chain is a neighbor's, recalled only in a frame its seeds run: the client's.
public static const uint JOB_RECALL_SEEDED = 1u << 31;

// No job.
public static const uint NO_JOB = 0xffffffff;

// One ray to trace, 32 bytes. What every job shares is the tracer's: `SHADOW_JOB_FLAGS`, the mode
// SHADOW_UNBENT and `shadow_job_context`.
public struct RayJob
{
    float3 origin;
    float t_max;
    float2 way;          // the unit direction, as `oct_wrap` codes it
    uint extra;          // the client's; `shadow_job` sets 0
    uint word;           // the client's index in the low JOB_USER_BITS, JOB_* above

    public float3 direction()
    {
        return oct_unwrap(way);
    }

    public uint user()
    {
        return word & ((1u << JOB_USER_BITS) - 1);
    }

    // Whether the job has a bit of `flags`, of JOB_*.
    public bool has(uint flags)
    {
        return (word & flags) != 0;
    }
}

// The ray flags of a shadow job's ray.
public static const uint SHADOW_JOB_FLAGS = RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE;

// The path depth of a shadow job's hit context.
public static const uint SHADOW_JOB_DEPTH = 1;

// `ShadowResult.status`.
static const uint SHADOW_THIN = 0;    // the thin tracer's: the candidates' product along a ray that crosses no interior surface
public static const uint SHADOW_FLAGGED = 1; // left to the full handling
public static const uint SHADOW_FULL = 2;    // the full handling's, whole in `ShadowFull` at the job's index
public static const uint SHADOW_WALKS = 3;   // left by the full handling to the client's walk (JOB_WALKS), which writes it
public static const uint SHADOW_WALKED = 4;  // as SHADOW_FULL, of a job a manifold walk took
public static const uint SHADOW_WALKED_SEEDS_LIT = 5; // and a chain its seeded walks found took light

// What a shadow job's ray lets through, 8 bytes: a thin result's product of the candidates as three
// halves, of which `thin_outcome` gives what the full handling would make, and in the top half of
// `status_z` the status.
public struct ShadowResult
{
    uint xy;
    uint status_z;

    public __init(float3 transmittance, uint status)
    {
        xy = pack_half2x16(transmittance.xy);
        status_z = pack_half(transmittance.z) | (status << 16);
    }

    public float3 transmittance()
    {
        return float3(unpack_half2x16(xy), unpack_half(status_z));
    }

    // SHADOW_*.
    public uint status()
    {
        return status_z >> 16;
    }

    // Whether `ShadowFull` holds the job's result.
    public bool full()
    {
        return status() == SHADOW_FULL || status() >= SHADOW_WALKED;
    }
}

// What the full handling finds for a shadow job, 32 bytes: what its ray lets through past the
// interiors' optical depth along it, which it holds apart, and for a job a manifold walk took, the
// depth along its chain's first leg and, as `oct_encode_snorm16` codes them, the direction the chain
// leaves its origin along and the start direction of the first chain other than the straight way
// that took light, NO_CHAIN for none.
public struct ShadowFull
{
    float3 transmittance;
    uint arrival;
    float3 depth;
    uint chain;
}

// A code `oct_encode_snorm16` never makes.
public static const uint NO_CHAIN = 0x80008000u;

// A compacted list's count and the indirect dispatch over it, in rows of RAY_ROW workgroups of
// RAY_GROUP lanes.
public struct RayList
{
    uint groups_x;
    uint groups_y;
    uint groups_z;
    uint count;
}

// The thin shadow tracer's root (`rays/shadow.slang`), over a client's shadow rays: a lane per
// job of `lists[0]`, whose results it writes and whose flagged jobs' indices it appends to
// `flagged`, counted and dispatched by `lists[1]`. The client's full handling writes `full`. Those
// two are null where no ray can be flagged: the scene holds no layer and no medium proxy.
public struct ShadowTraceRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    uint* overflows;         // shadow rays past SHADOW_CANDIDATES non-opaque candidates
    RayJob* jobs;
    ShadowResult* results;
    ShadowFull* full;
    uint* flagged;
    RayList* lists;          // the jobs', then the flagged jobs'
}

// A shadow job: a ray from `origin` along unit `direction` to `t_max`, for the client's `user`.
public RayJob shadow_job(float3 origin, float3 direction, float t_max, uint user)
{
    RayJob j;
    j.origin = origin;
    j.t_max = t_max;
    j.way = oct_wrap(direction);
    j.extra = 0;
    j.word = user;
    return j;
}

// What the candidates of a shadow job's ray take: no cone, and hits the camera does not see, which a
// shadow ray's are in either tracer (`ShadowCover.context`).
public HitContext shadow_job_context()
{
    RayCone cone = { 0.0, 0.0 };
    return hit_context(HIT_SECONDARY, SHADOW_JOB_DEPTH, cone, 0.0);
}

// Appends this lane to `list`'s count where `take`, with one atomic per wave: the index it takes,
// and in `end` the end of the wave's entries. Every lane of the wave takes part.
public uint wave_append(RayList* list, bool take, out uint end)
{
    uint one = take ? 1u : 0u;
    uint n = WaveActiveSum(one);
    uint base = 0;
    if (WaveIsFirstLane() && n > 0)
        InterlockedAdd(list.count, n, base);
    // The other lanes' base stays 0, so the largest is the first lane's.
    base = WaveActiveMax(base);
    end = base + n;
    return base + WavePrefixSum(one);
}

// The dispatch and count of a nonempty list.
public RayList list_dispatch(uint end)
{
    uint groups = (end + RAY_GROUP - 1) / RAY_GROUP;
    RayList list = { min(groups, RAY_ROW), (groups - 1) / RAY_ROW + 1, 1, end };
    return list;
}

// Grows `list`'s dispatch to cover `end` entries, from the wave's first lane. It grows with
// `end`, so its largest is the final count's.
public void cover(RayList* list, uint end)
{
    if (!WaveIsFirstLane() || end == 0)
        return;
    RayList dispatch = list_dispatch(end);
    InterlockedMax(list.groups_x, dispatch.groups_x);
    InterlockedMax(list.groups_y, dispatch.groups_y);
}

// The entry of a list that lane `lane` of workgroup `group` of a dispatch `cover` sized takes.
public uint list_index(uint3 group, uint lane)
{
    return (group.y * RAY_ROW + group.x) * RAY_GROUP + lane;
}

// The thin tracer's candidates of one shadow ray, as `ShadowCandidates` takes them in the mode
// SHADOW_UNBENT, except those it flags: a medium proxy with a volume to march and a dielectric surface
// the ray crosses. A flagged candidate passes the ray and counts as the full handling counts it.
struct ThinShadow<S : ISurfaces> : ICandidate
{
    SceneRoot* scene;
    ViewConstants* view;
    float3 origin;
    float3 dir;
    float t_max;
    bool flagged;

    bool positions(Candidate c)
    {
        return false;
    }

    [mutating]
    float3 transmittance(Candidate c, out bool counted)
    {
        counted = false;
        if (!c.triangle)
        {
            if (may(MAY_PARTICLES) && c.class_id == CLASS_PARTICLE)
                return point_shadow(scene, c.instance_index, c.primitive_index, origin, dir, t_max, counted);
            if (may2(MAY2_SPLATS) && c.class_id == CLASS_SPLAT)
                return splat_shadow(scene, view, c, origin, dir, t_max);
            if (c.class_id != CLASS_MEDIUM)
                return float3(1.0);
            counted = true;
            float3 t;
            MediumProxyGpu p;
            float t0, t1;
            if (proxy_unmarched(scene, c, t_max, t, p, t0, t1))
                return t;
            flagged = true;
            return float3(1.0);
        }
        if (c.cluster_id < 0)
            return float3(1.0);
        uint found;
        float3 t = thin_candidate<S>(scene, view, shadow_job_context(), SHADOW_UNBENT, dir, c.class_id, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, may(MAY_LAYERS), may(MAY_PARTICLES), counted, found);
        if ((found & SHADOW_CROSSES) != 0)
            flagged = true;
        return t;
    }
}

// The thin tracer of a shadow ray from `origin` along unit `dir` to `t_max`, through medium proxies
// alone where `media_only`: `surface_visibility`'s traces in the mode SHADOW_UNBENT with ray flags
// `ray_flags`, the cheap candidates handled and the rest flagged. A thin result holds the candidates'
// product, 0 where the ray is blocked; a flagged one holds nothing. A ray past SHADOW_CANDIDATES
// non-opaque candidates in one of its traces adds 1 to `overflows` where its result is thin, and the
// full handling counts it otherwise.
public ShadowResult trace_shadow<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 origin, float3 dir, float t_max, uint ray_flags, bool media_only, uint* overflows)
{
    ThinShadow<S> h = { s, v, origin, dir, t_max, false };
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = t_max;
    uint flags = ray_flags | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    float3 product = float3(1.0);
    bool overflow = false;
    bool flagged = false;
    uint mask = media_only ? MASK_MEDIUM : SHADOW_MASK & ~MASK_DIELECTRIC;
    uint pass_flags = flags;
    for (uint pass = 0; pass < 2 && (!media_only || may(MAY_PROXIES)); pass++)
    {
        bool more;
        uint c;
        float c_t;
        float3 p = trace_transmittance(scene_traced(s), ray, mask, pass_flags, h, SHADOW_CANDIDATES, more, c, c_t);
        product *= p;
        overflow = overflow || more;
        flagged = h.flagged && !all(product == 0.0);
        if (pass == 1 || media_only)
            break;
        // Solid glass that the first trace commits takes the full handling's second trace of
        // everything forced non-opaque; the full handling retraces the dielectrics of a flagged
        // ray with the rest.
        flagged = flagged || c == CLASS_DIELECTRIC;
        if (flagged || all(product == 0.0))
            break;
        mask = MASK_DIELECTRIC;
        pass_flags = flags | RAY_FLAG_FORCE_NON_OPAQUE;
    }
    if (overflow && !flagged && overflows != nullptr)
        InterlockedAdd(*overflows, 1u);
    return ShadowResult(flagged ? float3(0.0) : product, flagged ? SHADOW_FLAGGED : SHADOW_THIN);
}

// What thin result `r` of a shadow job that reaches `t_max` lets through to the job's origin, inside the interiors of `inside` there, as the full handling gives it, with in
// `depth` the interiors' optical depth, which means nothing where the transmittance is 0.
public float3 thin_outcome(SceneRoot* s, float t_max, ShadowResult r, Interior inside, out float3 depth)
{
    float scale;
    depth = straight_depth(s, inside, t_max, true, scale);
    return r.transmittance() * scale;
}

// Lane `lane` of workgroup `group` of a thin shadow tracer: traces its job where it
// has one and appends it to the flagged list where the full handling takes it. Every lane of the
// wave takes part.
public void trace_shadow_lane<S : ISurfaces>(ShadowTraceRoot r, uint3 group, uint lane)
{
    uint i = list_index(group, lane);
    bool flagged = false;
    if (i < r.lists[0].count)
    {
        RayJob job = r.jobs[i];
        ShadowResult s = trace_shadow<S>(r.scene, r.view, job.origin, job.direction(), job.t_max, SHADOW_JOB_FLAGS, job.has(JOB_MEDIA_ONLY), r.overflows);
        r.results[i] = s;
        flagged = s.status() == SHADOW_FLAGGED;
    }
    uint end;
    RayList* flagged_list = r.lists + 1;
    uint at = wave_append(flagged_list, flagged, end);
    cover(flagged_list, end);
    if (flagged)
        r.flagged[at] = i;
}
