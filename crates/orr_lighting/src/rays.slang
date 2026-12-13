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
// kernel. A closest-hit kind would take its own value of JOB_KIND, its instance mask from the
// job and its presence draw from `RayJob.extra`, and write a result record of its own. Neither
// record names how the tracer runs, so a ray tracing pipeline whose raygen reads job i and
// whose any-hit takes `ThinShadow`'s candidates could serve the same lists.
module rays;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.visibility;
import orr_lighting.media;
import orr_lighting.shadow;
import orr_lighting.specialize;

// Jobs per workgroup of a tracer, one per lane.
public static const uint RAY_GROUP = 32;

// Workgroups per row of a list's indirect dispatch. A dispatch covers whole rows, so a short row
// leaves few workgroups idle past the list's end.
static const uint RAY_ROW = 1024;

// `RayJob.flags`: the ray flags (RAY_FLAG_*, with RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE),
// the instance mask a kind that takes one traces, the kind, a shadow ray's SHADOW_* mode and
// these bits.
static const uint JOB_RAY_FLAGS = 0x7ff;
static const uint JOB_MASK_SHIFT = 11;
static const uint JOB_KIND_SHIFT = 19;
static const uint JOB_MODE_SHIFT = 21;
// The ray goes to the environment, whose map holds the linked medium.
static const uint JOB_ENVIRONMENT = 1u << 23;
// A ray whose light may come through the surfaces of solid glass, which a manifold walk takes
// where the ray meets solid glass: the client's, which the tracer does not read.
public static const uint JOB_WALKS = 1u << 24;
// A walking job whose light's other chains seeded walks look for wherever its ray goes: the
// client's.
public static const uint JOB_SEEDS = 1u << 28;
// A froxel's job toward a shadowed light that walks first from the start direction of a chain its
// froxel took of late, as its own walk, which `RayJob.extra` holds: the client's.
public static const uint JOB_RECALL = 1u << 29;
// Of those, one whose chain is a neighbor's, recalled only in a frame its seeds run: the client's.
public static const uint JOB_RECALL_SEEDED = 1u << 30;
// The hit context's texture feedback.
static const uint JOB_FEEDBACK = 1u << 26;
// A shadow ray of a light surfaces cast no shadow from: it meets medium proxies alone.
public static const uint JOB_MEDIA_ONLY = 1u << 27;

// Job kinds.
static const uint RAY_SHADOW = 0;

// No job.
public static const uint NO_JOB = 0xffffffff;

// One ray to trace, 48 bytes. The cone is the hit context's at the origin, which every candidate
// of the ray takes, in the top halves of its f32s (`pack_top16`); its tap is hardware filtering.
public struct RayJob
{
    float3 origin;
    float t_max;
    float3 direction;    // unit
    uint flags;          // JOB_*
    uint cone;           // the cone's width at the origin (m) in the low half, its spread (rad) in the high half
    uint extra;          // a closest ray's presence draw; 0 for a shadow ray, but the client's
    uint depth;          // the hit context's path depth
    uint user;           // the client's
}

// `ShadowResult.status`.
static const uint SHADOW_THIN = 0;    // the thin tracer's: the candidates' product along a ray that crosses no interior surface
static const uint SHADOW_FLAGGED = 1; // left to the full handling
public static const uint SHADOW_FULL = 2;    // the full handling's, with `ShadowFull` at the job's index
public static const uint SHADOW_WALKS = 3;   // left by the full handling to the client's walk (JOB_WALKS), which writes it

// What a shadow job's ray lets through, 16 bytes. A thin result holds the product of the
// candidates; `thin_outcome` gives what the full handling would make of it.
public struct ShadowResult
{
    float3 transmittance;
    uint status;             // SHADOW_*
}

// The rest of what the full handling finds for a shadow job: the interiors' optical depth along
// the ray, and for a job a manifold walk took (`walked` holds WALKED), that along its chain's first
// leg, the direction the chain leaves its origin along, and the start direction of the first chain
// other than the straight way that took light, as `oct_encode_snorm16` codes it, NO_CHAIN for none.
public struct ShadowFull
{
    float3 depth;
    uint walked;         // WALKED_*, 0 where no walk took the job
    float3 arrival;
    uint chain;
}

// `ShadowFull.walked`: a manifold walk took the job, and a chain its seeded walks found took light.
public static const uint WALKED = 1;
public static const uint WALKED_SEEDS_LIT = 2;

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
// `flagged`, counted and dispatched by `lists[1]`. The client's full handling writes `full`.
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

// A shadow job: a ray from `origin` along unit `direction` to `t_max`, with ray flags
// `ray_flags`, in mode `mode` (SHADOW_*), whose candidates take `context` (its cone at the
// origin, no tap) as hits the camera does not see, which a shadow ray's are in either tracer
// (`ShadowCover.context`).
public RayJob shadow_job(float3 origin, float3 direction, float t_max, uint ray_flags, uint mode, HitContext context, bool environment, uint user)
{
    RayJob j;
    j.origin = origin;
    j.t_max = t_max;
    j.direction = direction;
    j.flags = (ray_flags & JOB_RAY_FLAGS) | (RAY_SHADOW << JOB_KIND_SHIFT) | (mode << JOB_MODE_SHIFT)
        | (environment ? JOB_ENVIRONMENT : 0)
        | (context.feedback ? JOB_FEEDBACK : 0);
    j.cone = pack_top16(context.cone_width) | (pack_top16(context.cone_spread) << 16);
    j.extra = 0;
    j.depth = context.depth;
    j.user = user;
    return j;
}

public uint job_ray_flags(RayJob j)
{
    return j.flags & JOB_RAY_FLAGS;
}

uint job_mode(RayJob j)
{
    return (j.flags >> JOB_MODE_SHIFT) & 3;
}

public bool job_environment(RayJob j)
{
    return (j.flags & JOB_ENVIRONMENT) != 0;
}

public HitContext job_context(RayJob j)
{
    RayCone cone = { unpack_top16(j.cone & 0xffff), unpack_top16(j.cone >> 16) };
    return hit_context(HIT_SECONDARY, j.depth, cone, 0.0, float2(-1.0), (j.flags & JOB_FEEDBACK) != 0);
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

// The thin tracer's candidates of one shadow ray, as `ShadowCandidates` takes them in mode
// `mode`, except those it flags: a medium proxy with a volume to march and a dielectric surface
// that a SHADOW_PATH ray takes as a window or a SHADOW_UNBENT ray crosses. A flagged candidate
// passes the ray and counts as the full handling counts it.
struct ThinShadow<S : ISurfaces> : ICandidate
{
    SceneRoot* scene;
    ViewConstants* view;
    float3 origin;
    float3 dir;
    float t_max;
    HitContext context;
    uint mode;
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
        float3 t = thin_candidate<S>(scene, view, context, mode, dir, c.class_id, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, may(MAY_LAYERS), may(MAY_PARTICLES), counted, found);
        if ((found & SHADOW_CROSSES) != 0)
            flagged = true;
        return t;
    }
}

// The thin tracer of shadow job `job`: `surface_visibility`'s traces in the job's mode with the
// cheap candidates handled and the rest flagged. A thin result holds the candidates' product, 0
// where the ray is blocked; a flagged one holds nothing. A ray past SHADOW_CANDIDATES non-opaque
// candidates in one of its traces adds 1 to `overflows` where its result is thin, and the full
// handling counts it otherwise.
ShadowResult trace_shadow<S : ISurfaces>(SceneRoot* s, ViewConstants* v, RayJob job, uint* overflows)
{
    uint mode = job_mode(job);
    HitContext context = job_context(job);
    ThinShadow<S> h = { s, v, job.origin, job.direction, job.t_max, context, mode, false };
    RayDesc ray;
    ray.Origin = job.origin;
    ray.Direction = job.direction;
    ray.TMin = 0.0;
    ray.TMax = job.t_max;
    uint flags = job_ray_flags(job) | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    float3 product = float3(1.0);
    bool overflow = false;
    bool flagged = false;
    bool media_only = (job.flags & JOB_MEDIA_ONLY) != 0;
    uint mask = media_only ? MASK_MEDIUM : mode == SHADOW_UNBENT ? SHADOW_MASK & ~MASK_DIELECTRIC : SHADOW_MASK;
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
        if (pass == 1 || media_only || mode != SHADOW_UNBENT)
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
    ShadowResult r;
    r.transmittance = flagged ? float3(0.0) : product;
    r.status = flagged ? SHADOW_FLAGGED : SHADOW_THIN;
    return r;
}

// What thin result `r` of a shadow job that reaches `t_max` in mode `mode` lets through to the
// job's origin, inside the interiors of `inside` there, as the full handling gives it, with in
// `depth` the interiors' optical depth, which means nothing where the transmittance is 0.
public float3 thin_outcome(SceneRoot* s, float t_max, uint mode, ShadowResult r, Interior inside, out float3 depth)
{
    float scale;
    depth = straight_depth(s, inside, t_max, mode == SHADOW_UNBENT, scale);
    return r.transmittance * scale;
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
        ShadowResult s = trace_shadow<S>(r.scene, r.view, r.jobs[i], r.overflows);
        r.results[i] = s;
        flagged = s.status == SHADOW_FLAGGED;
    }
    uint end;
    RayList* flagged_list = r.lists + 1;
    uint at = wave_append(flagged_list, flagged, end);
    cover(flagged_list, end);
    if (flagged)
        r.flagged[at] = i;
}
