// The path tracer's raygen: a path from its start to its end. Per vertex it traces the pending
// shadow job, whose light it adds where the ray met nothing, then the path's ray into a hit object, and runs
// the shader the hit's record names after a reorder by it. It holds the slot's address and the
// path's flags across those, and nothing else of the path.
module raygen;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.trace;
import orr_shaders.pipeline;
import orr_pack.mesh;
import orr_scene.hit;
import orr_scene.lights;
import orr_scene.runs;
import orr_scene.candidates;
import orr_lighting.media;
import orr_lighting.environment;
import orr_lighting.light_sampling;
import orr_lighting.learned_light;
import orr_lighting.shadow;
import orr_lighting.specialize;
import orr_lighting.world_cache;
import orr_lighting.path;
import orr_lighting.path.common;
import orr_lighting.path.state;
import orr_lighting.path.vertex;
import orr_lighting.path.manifold;
import orr_color.luminance;
import orr_lighting.interiors;
import orr_lighting.spectrum;
import orr_lighting.subsurface;
import orr_scene.material;
import orr_lighting.path.boundary;
import orr_lighting.caustics;
import orr_lighting.froxels;
import orr_lighting.rays;

// A path's ray, its shadow ray, and the manifold walks that run as a miss.
static const uint MISS_SCATTER = 0;
static const uint MISS_SHADOW = 1;
static const uint MISS_WALK = 2;
// What the walks' stage runs (its payload's first word): a job's estimate, with its ray's cover
// word in the second and ESTIMATE_* flags in the third; or whether
// an estimate owns the light of a tracked ray along the direction in the last three, of the
// photon that arrived, or of a checked job (MANIFOLD_JOB_CHECK) toward the point in the last
// three, which it answers in the first word.
static const uint WALK_CALL_ESTIMATE = 0;
static const uint WALK_CALL_RAY = 1;
static const uint WALK_CALL_PHOTON = 2;
static const uint WALK_CALL_POINT = 3;
// Which sphere and rect lights an estimate owns the light of that a ray tracked past an ideal
// surface meets up to the distance in the second word (`path_manifold_walk`).
static const uint WALK_CALL_LIGHTS = 4;
// An estimate's flags: its target is a point drawn on a light; its seeded walks alone estimate it,
// its straight way meeting no solid glass (`seeds_on`, `froxel_retrace`).
static const uint ESTIMATE_POINT = 1;
static const uint ESTIMATE_SEEDS = 2;
// Its walk's first ray aims at the point the model word holds (`share_owned`).
static const uint ESTIMATE_AIMED = 4;
// A froxel's job whose own walk starts along the direction its through word holds, the start of a
// chain its froxel took of late (JOB_RECALL), where its straight way meets no solid glass.
static const uint ESTIMATE_RECALL = 8;
// Its recalled chain is its seeds', which weigh by the reciprocal of their chance (JOB_RECALL_SEEDED).
static const uint ESTIMATE_RECALL_SEEDED = 16;
// The callable that runs a path's first vertex from the G-buffer, the one of a debug view of the
// first vertex alone, which a pipeline that may show a debug view holds, and the one that starts
// a path in the interiors around the eye, which one whose paths may lie in one holds, and the
// one of a path's vertex at a scatter in an interior's medium, which one whose interiors may
// scatter holds.
static const uint CALL_FIRST = 0;
static const uint CALL_FIRST_VIEW = 1;
static const uint CALL_EYE_INTERIOR = 2;
static const uint CALL_MEDIUM = 3;
// The callable of the vertex where a subsurface walk leaves, which a pipeline whose surfaces may
// walk holds.
static const uint CALL_EXIT = 4;
// The callable that takes what a path's ray meets on its way to its hit, which a pipeline whose
// paths may meet particles, sphere and rect lights or a linked medium holds.
static const uint CALL_FRONT = 7;
// The callable that marches the medium proxies with a volume a shadow ray passed, which a pipeline
// whose scene may hold medium proxies holds.
static const uint CALL_PROXY_MARCH = 8;
// The callable that starts a thin lens's path in the interiors at the lens's point, which a
// pipeline whose view traces its camera rays through one and whose paths may lie in an interior
// holds.
static const uint CALL_EYE_LENS = 9;
// The callable that runs a path's first vertex where the G-buffer's surface is a strand of hair,
// which a pipeline whose scene may have one holds.
static const uint CALL_FIRST_HAIR = 18;

// Whether `pixel` lies on a tile whose layers the layer guides traced, which a camera ray meets
// before the G-buffer's surface.
bool layered(PathRoot r, uint2 pixel)
{
    return may(MAY_LAYERS) && r.layers != nullptr && pixel_traced(r, pixel);
}

// The G-buffer's depth at `pixel`, 0 at the sky.
float gbuffer_depth(PathRoot r, uint2 pixel)
{
    return r.gbuffer.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
}

// The ray in hot words `at`.
RayDesc hot_ray(PathWords at)
{
    return path_ray(asfloat(load_coherent(at).xyz), oct_decode_snorm16(load_coherent(at + 1).x), positive_infinity());
}

// The callable that runs the first vertex of `slot`'s path.
uint first_callable(PathRoot r, uint slot)
{
    return may2(MAY2_HAIR) && gbuffer_hair(*r.gbuffer, slot_pixel(r, slot)) ? CALL_FIRST_HAIR : CALL_FIRST;
}

// Whether a path's first vertex on a G-buffer surface runs in a launch of its own
// (`first_vertices`), before the one that takes the path on from there.
bool splits_first()
{
    return !may_any(MAY_WHOLE);
}

// Whether a raygen's loop may start on a first vertex: under `splits_first`, that of a path behind
// the layers of its pixel.
bool runs_first()
{
    return !splits_first() || may(MAY_LAYERS);
}

// Whether hit `h` is on a dielectric or presence layer, as its record's class says.
bool layer_record(Traced h)
{
    uint class_id = h.record<HitData>().class_id();
    return class_id == CLASS_DIELECTRIC || class_id == CLASS_PRESENCE;
}

// Starts the path of `pixel`, the slice's `slot`th, in hot words `at` on its camera ray, which its
// throughput `throughput` rides: its first vertex is the G-buffer's surface, and a pixel whose
// G-buffer holds none sees the sky, which its ray of no length misses into. On a `layers` tile the
// ray reaches up to the G-buffer's surface, and the path starts in the interiors at the near plane,
// which its cold words `cold` take: true where those are not empty and its camera ray takes their
// medium, which it does where the frame has no froxels to hold the ray's segment. A path `behind`
// the layers starts on the G-buffer's surface inside the interiors there. A path that `splits`
// may split by wavelength (`PathSpectral.splits`).
bool start_path(PathRoot r, uint slot, uint2 pixel, PathWords at, uint4* cold, float throughput, bool layers, bool behind, bool splits = false)
{
    PathStart s = pinhole_start(r.view, r.gbuffer, pixel, true);
    RayCone cone = camera_cone(r.view);
    PathHot p;
    p.origin = s.origin;
    p.flags = HOT_RAY | HOT_CAMERA | (path_counted(r, 0) ? HOT_COUNTED : 0);
    bool carried = false;
    if (may_any(MAY_LAYERS | MAY_INTERIORS))
    {
        // A camera inside an interior starts its path in it, through a callable, as does a path
        // behind the layers.
        carried = may(MAY_INTERIORS) && (behind || layers && !r.layers[pixel.y * r.gbuffer.extent.x + pixel.x].near_interior.empty());
        if (!carried)
        {
            store_coherent(cold, uint4(MATERIAL_NONE));
            store_coherent(cold + interior_list_words(), uint4(0));
        }
        if (may(MAY_SCATTERING))
            store_coherent(cold + cold_entered_word(), uint4(NO_ENTRY));
    }
    // No surface left a ray of the path that may start a track (`manifold_track`).
    if (may2(MAY2_MANIFOLDS) && path_manifolds(r))
        store_coherent(path_manifold(r, slot) + MANIFOLD_TRACK_WORD + 2, uint4(~0u));
    p.dir = s.dir;
    p.pdf = 0.0;
    p.throughput = float3(throughput);
    p.run = 1.0;
    p.cone = float2(cone.width, cone.spread);
    p.normal = s.dir;
    p.radiance = float3(0.0);
    p.light = NO_LIGHT;
    p.shadow_origin = float3(0.0);
    p.shadow_target = float3(0.0);
    p.shadow_light = float3(0.0);
    store_hot(at, p);
    // Its wavelengths are drawn at the first dispersive layer it meets.
    if (path_disperses(r))
        reset_spectral(path_spectral(r, slot), splits);
    start_walked(r, slot, 0);
    if (carried)
    {
        Payload eye;
        eye.words = uint4(behind ? 1 : 0, 0, 0, 0);
        call(CALL_EYE_INTERIOR, eye);
        carried = eye.words.x != 0;
    }
    // The camera ray's reach, in the lane of the cone's word where a vertex's ray keeps its
    // origin's offset.
    if (layers)
    {
        uint4 w2 = load_coherent(at + 2);
        store_coherent(at + 2, uint4(w2.xy, asuint(s.t_max), w2.w));
    }
    return carried;
}

// Starts `slot`'s companion, which its list entry's `start` names (`companion_start`), in hot
// words `at` from its hero's snapshot past the split vertex: the hero's state there, along the
// companion's own direction, from its own origin where the hero's ray leaves along its own line,
// with the companion's wavelength, value and density, and none of the light the hero gathered
// before.
void start_companion(PathRoot r, uint slot, PathWords at, uint start)
{
    CompanionList* list = r.launch.companions;
    uint4* shot = companion_snapshot(list, start_snapshot(start));
    uint k = start_wavelength(start);
    uint4 w0 = shot[SNAPSHOT_HOT];
    uint4 w1 = shot[SNAPSHOT_HOT + 1];
    uint4 w2 = shot[SNAPSHOT_HOT + 2];
    uint4 surface = shot[SNAPSHOT_SURFACE];
    uint4 companion = *companion_own(list, start);
    float3 wi = oct_decode_snorm16(companion.x);
    float3 point = asfloat(surface.xyz);
    float3 origin = asfloat(w0.xyz);
    // Near grazing its own line runs far from the hero's offset, so it keeps the hero's origin.
    if (surface.w != 0)
    {
        float3 n = asfloat(shot[SNAPSHOT_NORMAL].xyz);
        float3 off = origin - point;
        if (abs(dot(off, n)) <= 8.0 * abs(dot(wi, n)) * length(off))
            origin = own_line_origin(point, n, origin, wi);
    }
    if (may(MAY_INTERIORS) && (w0.w & HOT_INTERIOR) != 0)
        w2.z = pack_signed9e5(origin - point);
    store_coherent(at, uint4(asuint(origin), w0.w));
    store_coherent(at + 1, uint4(companion.x, w1.yzw));
    store_coherent(at + 2, w2);
    copy_snapshot(r, slot, shot, 3, false);
    float4 spectral = asfloat(shot[SNAPSHOT_SPECTRAL]);
    float sample = companion_sample(spectral.x, k);
    float3 weighted = single_transfer(sample, asfloat(companion.yzw));
    store_alone(path_spectral(r, slot), sample, weighted, spectral.y, float3(0.0));
    start_walked(r, slot, shot[SNAPSHOT_SPECTRAL].z);
    start_feeds(r, slot, at, false);
}

// Turns the camera ray of the path in hot words `at`, which `start_path` started, into a thin
// lens's, `s`, whose draws left the path's sampler at `dimension`: its first vertex is the ray's
// hit. Where the pipeline's paths may lie in an interior and `interiors` holds, the path starts in
// those at the lens's point, which the camera's medium and the surfaces between the eye and that
// point give (`lens_interior`), through a callable; else in none.
void lens_ray(PathWords at, PathStart s, uint dimension, bool interiors)
{
    uint4 w0 = load_coherent(at);
    uint4 w1 = load_coherent(at + 1);
    uint dir = oct_encode_snorm16(s.dir);
    store_coherent(at, uint4(asuint(s.origin), hot_flags(w0.w, dimension)));
    store_coherent(at + 1, uint4(dir, dir, w1.zw));
    if (may(MAY_INTERIORS) && interiors)
    {
        Payload eye;
        eye.words = uint4(0);
        call(CALL_EYE_LENS, eye);
    }
}

// The walk starts from the job in the path's hot words. Only its cover and flags travel back.
struct ShadowWalk
{
    bool walks;
    uint cover;
    uint flags;
}

ShadowWalk no_shadow_walk()
{
    ShadowWalk s = { false, 0, 0 };
    return s;
}

// Traces a visibility ray to its first hit and marks a miss in the payload, as the shadow miss
// shader would, without running a stage. Returns the PTLAS instance it hit, or
// 0xffffffff, which is no copy's.
uint trace_visibility(PathRoot r, uint mask, RayDesc ray, inout Payload p)
{
    Traced h = trace_hit(r.scene.tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, mask, RAY_TYPE_SHADOW, RAY_TYPES, MISS_SHADOW, ray, p);
    if (h.hit())
        mark_met(r.scene, h.instance_index());
    if (h.miss())
        p.words.w |= SHADOW_MISSED;
    return h.hit() ? h.instance_index() : 0xffffffff;
}

// A caster may be visible only to shadow rays. They report in the same squares as the path's hits.
bool shadow_feedback(PathRoot r, uint slot)
{
    return may2(MAY2_STREAMS) && texture_feedback_drawn(slot_pixel(r, slot), r.frame);
}

// Each leg starts with unit transmittance and keeps the job's depth and feedback choice.
ShadowCover shadow_segment(uint word)
{
    ShadowCover c = { float3(1.0), word };
    return c;
}

static const uint WALK_DRAW_STREAM = 0x3A8F05C5;

// Whether the manifold walks of `r`'s jobs run at a chance their place gives (`draw_walk`).
bool draws_walks(PathRoot r)
{
    return may2(MAY2_MANIFOLDS) && from_view(r) && !path_reference(r);
}

// The count of the walks about the vertex and toward the light of a job whose word MANIFOLD_FROM_WORD
// is `from`.
uint2 job_walk_count(PathRoot r, uint4 from)
{
    return walk_count(r.cache, r.scene, asfloat(from.xyz), from.w >> MANIFOLD_LIGHT_SHIFT);
}

// Counts the walks of the estimate in manifold words `words`, `lit` where they found its light, for
// the chance of later ones (`draw_walk`).
void count_estimate(PathRoot r, uint4* words, bool lit)
{
    if (draws_walks(r))
        count_walk(r.cache, job_walk_count(r, load_coherent(words + MANIFOLD_FROM_WORD)), lit ? roulette_weight(load_coherent(words + WALK_START).w) : 0);
}

// The walk `s` of `slot`'s job, or none: a view's walks run at a chance that follows how often those
// about the vertex found their light (`walk_chance`), whose light then weighs its reciprocal.
ShadowWalk draw_walk(PathRoot r, uint slot, ShadowWalk s)
{
    if (!draws_walks(r))
        return s;
    uint4* words = path_manifold(r, slot);
    uint4 from = load_coherent(words + MANIFOLD_FROM_WORD);
    float chance = walk_chance(r.cache, job_walk_count(r, from));
    if (chance >= 1.0)
        return s;
    if (!(unit_float(pcg3d(uint3(slot, hash_combine(r.seed ^ WALK_DRAW_STREAM, r.frame), from.x ^ from.z)).y) < chance))
        return no_shadow_walk();
    uint4 light = load_coherent(words + MANIFOLD_BENT_WORD + 3);
    store_coherent(words + MANIFOLD_BENT_WORD + 3, uint4(asuint(asfloat(light.xyz) / chance), light.w));
    return s;
}

// Traces the pending shadow job of `slot`'s path in hot words `at`: any hit ends it, and where
// it met nothing the job's light, times what the ray's candidates let through, is the path's. The
// ray's shaders know nothing of the path: they read and write the payload alone. The thin walls
// it crosses lie in a medium of IOR `exterior` where the job's vertex said, else 0. Where a
// directional light may reach the paths through the surfaces of solid glass, a directional job
// whose vertex left the words of a manifold walk traces into a hit object, which says whether
// it ended at something: solid glass nearer than what it ended at bends the light past it, and
// the job's light comes by the manifold walk that solid glass starts (`path_manifold_walk`); one
// that starts in an interior and meets nothing left that interior through none of its surfaces:
// it lies in no closed interior and takes no light. Every other job's ray marks a miss
// in the payload. Returns the walk the job asks for, which the caller runs. With `directional` it
// traces the directional job that waits in the same words (JOB_BESIDE_DIRECTIONAL).
ShadowWalk trace_shadow(PathRoot r, uint slot, PathWords at, uint flags, float exterior, bool directional = false)
{
    uint4 w2 = load_coherent(at + 2);
    bool beside = beside_directional(w2.w);
    directional = beside && directional;
    uint word = w2.w;
    if (beside)
        word = directional ? JOB_FIRST_DIRECTIONAL : word & ~JOB_BESIDE_DIRECTIONAL;
    uint job = job_light_id(word);
    bool walks = may2(MAY2_MANIFOLDS) && (job == MANIFOLD_JOB_INSIDE || job == MANIFOLD_JOB_OUTSIDE) && path_manifolds(r);
    bool checked = may2(MAY2_MANIFOLDS) && may(MAY_LOCAL_LIGHTS) && job == MANIFOLD_JOB_CHECK;
    bool far = directional || (flags & HOT_SHADOW_FAR) != 0;
    // Separate visibility, ownership checks and each side of the glass before tracing.
    if (may2(MAY2_MANIFOLDS) && may(MAY_LOCAL_LIGHTS) && !UNIFORM_REORDER && !from_update(r))
    {
        uint kind = walks ? (job == MANIFOLD_JOB_INSIDE ? 3 : 2) : uint(checked);
        reorder((kind << 1) | uint(far), 3);
    }
    uint4 w4 = load_coherent(at + 4);
    uint4 w5 = load_coherent(at + 5);
    float3 origin = asfloat(w4.xyz);
    float3 target = asfloat(w5.xyz);
    float3 light = asfloat(uint3(w4.w, w5.w, w2.y));
    if (beside)
        light = unpack_rgbe(directional ? w5.w : w4.w);
    if (directional)
    {
        origin += unpack_signed9e5(w2.z);
        target = oct_decode_snorm16(w2.y);
    }
    float3 dir = target;
    float t_max = positive_infinity();
    if (!far)
    {
        // The ray stops short of the point drawn on its light by the point's rounding.
        float3 to = target - origin;
        float reach;
        dir = unit_and_length(to, reach);
        t_max = ray_reach(target, reach);
    }
    // Surfaces cast no shadow from some lights, whose rays meet the medium proxies alone.
    uint mask = SHADOW_MASK;
    if (may2(MAY2_UNSHADOWED_LIGHTS))
    {
        if (job < r.scene.light_capacity && (r.scene.lights[job].flags & LIGHT_UNSHADOWED) != 0)
            mask = MASK_MEDIUM;
    }
    ShadowCover cover = shadow_cover(SHADOW_PATH, mask, context_depth(r, slot, flags), shadow_feedback(r, slot));
    cover.product = light;
    Payload p;
    p.words = cover.words();
    RayDesc ray = path_ray(origin, dir, t_max);
    bool cell_owns = false;
    float3 aim = float3(0.0);
    if (walks)
    {
        // A job inside an interior toward a directional light takes its light by the walk alone:
        // the light the interior bends reaches the point at a slant its own ray need not leave by
        // (`path_manifold_end`). A point drawn on a light may lie in the interior itself, which
        // its ray reaches through no surface.
        bool estimates = job == MANIFOLD_JOB_INSIDE && far;
        bool seeds_only = false;
        // Where the vertex's gather drew a point of the cell it read (`path_gather`), the estimate
        // takes its chains' light through the vertex's diffuse lobes where it would own them there,
        // and the rest where it owns them at the vertex; where it owns them at that point alone, its
        // walk's first ray aims at the glass that point's way met.
        bool owns = estimates;
        uint4* words = path_manifold(r, slot);
        uint4 drawn = load_coherent(words + WALK_START);
        bool placed = may(MAY_CAUSTICS) && drawn.w == GATHER_POINT;
        if (placed)
            cell_owns = gather_owns(r, slot, at, flags, asfloat(drawn.xyz), target, estimates, cover.word, aim);
        if (!estimates)
        {
            // Without ending at the first hit it finds, the ray ends at solid glass wherever any
            // lies nearer than the nearest opaque surface: the search takes every candidate short
            // of the nearest hit so far, and commits the nearest that blocks (SHADOW_NEAREST). The
            // walk's probe then finds the nearest surface.
            p.words.w |= SHADOW_NEAREST;
            Traced h = trace_hit(r.scene.tlas, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, SHADOW_MASK, RAY_TYPE_SHADOW, RAY_TYPES, MISS_SHADOW, ray, p);
            if (h.hit())
            {
                mark_met(r.scene, h.instance_index());
                // Where something opaque ends the straight way to a point drawn on a light whose
                // estimate owns every chain to it, the chains through the glass about the vertex
                // (an interior around it, or ahead of an outside job: `glass_along`) are its seeded
                // walks' alone.
                if (h.record<HitData>().class_id() != CLASS_DIELECTRIC)
                {
                    if (seeds_on(r, slot, at, flags))
                        seeds_only = true;
                    else if (!cell_owns)
                        return no_shadow_walk();
                }
                else
                    owns = true;
                estimates = true;
            }
        }
        if (estimates)
        {
            ShadowWalk s = { true, cover.word, far ? 0 : seeds_only ? ESTIMATE_POINT | ESTIMATE_SEEDS : ESTIMATE_POINT };
            if (placed)
                share_owned(words, owns || seeds_only, cell_owns, aim, s);
            return s;
        }
        // A hit object's trace runs no miss shader, whose mark the ray takes here.
        p.words.w |= SHADOW_MISSED;
    }
    else if (!may(MAY_PROXIES) && mask == MASK_MEDIUM)
        p.words.w |= SHADOW_MISSED;
    else
        trace_visibility(r, mask, ray, p);
    if ((p.words.w & SHADOW_MISSED) == 0)
    {
        path_shadow_blocked(r, slot, word);
        return no_shadow_walk();
    }
    float3 passed = asfloat(p.words.xyz);
    // Thin walls the ray passed let through what they pass straight, walked one after the other.
    if (may2(MAY2_THIN_DIELECTRICS) && ShadowCover.of_words(p.words).has(SHADOW_CROSSES) && any(passed > 0.0))
        passed *= cross_walls(r, slot, at, flags, ray, exterior);
    if (may(MAY_PROXIES) && ShadowCover.of_words(p.words).has(SHADOW_VOLUME) && any(passed > 0.0))
        passed *= march_proxies(ray);
    // The reference's environment job drew its direction and light from the baked map, which its
    // exact radiance there replaces.
    if (path_reference(r) && job == feedback_environment(r.set) && any(passed > 0.0))
    {
        float3 baked = environment_map(r.set.environment, dir);
        Sampler rng = path_sampler(r, slot_pixel(r, slot));
        rng.dimension = flags >> HOT_DIMENSION_SHIFT;
        passed *= select(baked > 0.0, sky_call(dir, rng.next_bits() ^ SKY_JOB_STREAM) / baked, float3(0.0));
    }
    // A checked job's light is the path's where no estimate owns its chain: the walk from where
    // the ray's track starts toward the point drawn on the light says.
    if (checked && any(passed > 0.0))
    {
        uint light = load_coherent(path_manifold(r, slot) + MANIFOLD_CHECK_WORD).y;
        if (walk_owns(uint4(WALK_CALL_POINT, asuint(target))))
            return no_shadow_walk();
        path_feedback(r, slot, light, add_walked(r, slot, passed) * luminance_rec2020(passed));
    }
    path_shadow_add(r, slot, word, passed);
    // The straight way is one chain of a light whose estimate owns every chain to it: its seeds
    // look for the others. Where the vertex's gather drew a point whose way meets solid glass, the
    // estimate there would own the chains its cell's photons left to it, whose light through the
    // diffuse lobes the vertex's walk takes.
    if (walks && seeds_on(r, slot, at, flags))
    {
        ShadowWalk s = { true, cover.word, ESTIMATE_POINT | ESTIMATE_SEEDS };
        return s;
    }
    else if (walks && cell_owns)
    {
        ShadowWalk s = { true, cover.word, far ? 0 : ESTIMATE_POINT };
        share_owned(path_manifold(r, slot), false, true, aim, s);
        return s;
    }
    return no_shadow_walk();
}

// Whether a directional job waits beside the one of the path in hot words `at` that
// `trace_shadow` just ran, unless that one was `directional` itself.
bool next_shadow(PathWords at, bool directional)
{
    return directional_apart() && !directional && beside_directional(load_coherent(at + 2).w);
}

// Local lights mix point targets and ownership checks into the view's directional jobs.
// Regroup those paths in raygen as shorter walks finish. Without that mix, keep the smaller
// raygen and use the miss stage, as updates and seeded estimates do. Under UNIFORM_REORDER
// the whole group reaches the invoke together.
void run_shadow_walk(PathRoot r, uint slot, ShadowWalk s)
{
    if (!may2(MAY2_MANIFOLDS))
        return;
    if (s.walks)
        s = draw_walk(r, slot, s);
    if (!UNIFORM_REORDER && !s.walks)
        return;
    if (!UNIFORM_REORDER && !from_update(r) && may(MAY_LOCAL_LIGHTS) && !seeds_chains(r, path_manifold(r, slot), false))
    {
        reorder(s.flags, 3);
        PathWords at = path_hot(r, slot);
        uint4* words = path_manifold(r, slot);
        start_estimate(r, slot, at, may(MAY_LOCAL_LIGHTS) && (s.flags & ESTIMATE_POINT) != 0, false, (s.flags & ESTIMATE_AIMED) != 0);
        settle_walk(r, slot, words);
        bool lit = manifold_walk<WalkReorder>(r, slot, at, s.cover, false, true) == STEP_LIT;
        count_estimate(r, words, lit);
        if (lit)
        {
            reorder(load_coherent(words + MANIFOLD_BENT_WORD + 2).w, 2);
            take_chain(r, slot, false, 0.0, false);
        }
        return;
    }
    Traced h = traced_nothing();
    if (s.walks)
        h = traced_miss(MISS_WALK, path_ray(float3(0.0), float3(0.0, 0.0, 1.0), 0.0));
    Payload e;
    e.words = uint4(WALK_CALL_ESTIMATE, s.cover, s.flags, 0);
    reorder_invoke(h, e);
    if (s.walks)
        count_estimate(r, path_manifold(r, slot), e.words.x != 0);
}

// Whether the estimate of the walking job of `slot`'s path in hot words `at` with `flags`, toward
// `target`, would own its chains at the point `from` its gather drew (`path_gather`), off the
// surface as the job's ray leaves it, as `trace_shadow` and `check_starts` decide at the vertex:
// from inside an interior toward a directional light (`inside`), where that interior holds the
// point, which the segment from the job's origin to it says, and else where the point's way to the
// light, a shadow ray with cover word `word`, ends at solid glass, at the point `glass`, and an
// estimate there would draw the point on the light. A segment that leaves its interior through a
// surface of the only one the vertex lies in leaves the point in none.
bool gather_owns(PathRoot r, uint slot, PathWords at, uint flags, float3 from, float3 target, bool inside, uint word, out float3 glass)
{
    glass = float3(0.0);
    bool far = (flags & HOT_SHADOW_FAR) != 0;
    if (inside)
    {
        float3 origin = asfloat(load_coherent(at + 4).xyz);
        float3 to = from - origin;
        float reach;
        float3 toward = unit_and_length(to, reach);
        if (!(reach > 0.0))
            return true;
        Payload p;
        p.words = shadow_segment(word | SHADOW_NEAREST).words();
        Traced h = trace_hit(r.scene.tlas, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, SHADOW_MASK, RAY_TYPE_SHADOW, RAY_TYPES, MISS_SHADOW, path_ray(origin, toward, reach), p);
        if (h.hit())
            mark_met(r.scene, h.instance_index());
        if (!h.hit() || h.record<HitData>().class_id() != CLASS_DIELECTRIC || h.hit_kind() == HIT_KIND_TRIANGLE_FRONT_FACE || load_interior(path_cold(r, slot)).count != 1)
            return true;
    }
    if (may(MAY_LOCAL_LIGHTS) && !far && !drawn_from(r, path_manifold(r, slot), from, target))
        return false;
    float3 dir = target;
    float t_max = positive_infinity();
    if (!far)
    {
        float3 to = target - from;
        float reach;
        dir = unit_and_length(to, reach);
        t_max = short_of(from, dir, reach);
    }
    Payload p;
    p.words = shadow_segment(word | SHADOW_NEAREST).words();
    Traced h = trace_hit(r.scene.tlas, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, SHADOW_MASK, RAY_TYPE_SHADOW, RAY_TYPES, MISS_SHADOW, path_ray(from, dir, t_max), p);
    if (h.hit())
        mark_met(r.scene, h.instance_index());
    if (!h.hit() || h.record<HitData>().class_id() != CLASS_DIELECTRIC)
        return false;
    glass = from + dir * h.t();
    return true;
}

// Marks in manifold words `words` the share of the light a walking job's estimate, about to start
// with the walk `s`, takes: through the vertex's diffuse lobes where it `cell_owns` (the point its
// gather drew), the rest where it `owns` (the vertex), in the sign bits of its light's first two
// lanes, which `bent_add` reads; and where it owns the chains at that point alone, its walk's first
// ray aimed at the glass that point's way met.
void share_owned(uint4* words, bool owns, bool cell_owns, float3 aim, inout ShadowWalk s)
{
    uint4 light = load_coherent(words + MANIFOLD_BENT_WORD + 3);
    light.x = cell_owns ? light.x & 0x7fffffffu : light.x | 0x80000000u;
    light.y = owns ? light.y & 0x7fffffffu : light.y | 0x80000000u;
    store_coherent(words + MANIFOLD_BENT_WORD + 3, light);
    if (cell_owns && !owns)
    {
        store_coherent(words + WALK_MODEL, uint4(asuint(aim), 2));
        s.flags |= ESTIMATE_AIMED;
    }
}

// Whether the walking job of `slot`'s path in hot words `at` with `flags`, whose straight way met
// something opaque or nothing, starts its seeded walks alone: toward a point drawn on a light whose
// estimate owns every chain to it (`seeds_chains`), where its first seed may find one
// (`seed_meets`).
bool seeds_on(PathRoot r, uint slot, PathWords at, uint flags)
{
    if (!seeding_may() || (flags & HOT_SHADOW_FAR) != 0)
        return false;
    uint4* words = path_manifold(r, slot);
    return seeds_chains(r, words, false) && seed_meets(r, asfloat(load_coherent(words + MANIFOLD_FROM_WORD).xyz), asfloat(load_coherent(at + 4).xyz), asfloat(load_coherent(at + 5).xyz), 1);
}

// Separates an environment job's draw of the sky from the path's next draw.
static const uint SKY_JOB_STREAM = 0x5bd1e995;

// What the medium proxies with a volume that shadow ray `ray` passed let through, by their marches
// in a callable.
float3 march_proxies(RayDesc ray)
{
    ProxyMarch m;
    m.ray = uint4(asuint(ray.Origin), asuint(ray.TMax));
    m.dir = uint4(asuint(ray.Direction), 0);
    call(CALL_PROXY_MARCH, m);
    return asfloat(m.ray.xyz);
}

// Whether the solve of the job in manifold words `words` plays roulette (`goes_on`): in real time, at
// a vertex a diffuse lobe's ray reached or of an update path, whose noise the picture takes only
// spread over that lobe or through the world cache. A `froxel`'s doesn't, nor one whose seeds look
// for the other chains, which must know its own.
bool solve_plays(PathRoot r, uint4* words, bool froxel)
{
    if (froxel || path_reference(r))
        return false;
    return (from_update(r) || (load_coherent(words + MANIFOLD_BENT_WORD).w & HOT_DIFFUSE) != 0) && !seeds_chains(r, words, false);
}

// Starts the manifold estimate of `slot`'s job in hot words `at`, whose ray ended at something
// solid glass may lie in front of: the walk from the job's origin toward its light's direction, or
// the `point` drawn on it, with slopes drawn at where the job left it (`manifold_job`); a
// `froxel`'s as WALK_FROXEL, and toward a direction as WALK_OWN_LEG too; where it is `aimed`, its
// probe toward the point the model word holds (`share_owned`).
void start_estimate(PathRoot r, uint slot, PathWords at, bool point, bool froxel, bool aimed)
{
    uint4* words = path_manifold(r, slot);
    uint kind = (froxel ? WALK_FROXEL | (point ? 0 : WALK_OWN_LEG) : 0) | (aimed ? WALK_AIMED : 0) | (solve_plays(r, words, froxel) ? WALK_PLAYS : 0);
    store_coherent(words + WALK_START, uint4(load_coherent(at + 4).xyz, WALK_PROBE | WALK_ESTIMATES | (point ? WALK_POINT_TARGET : 0) | kind));
    store_coherent(words + WALK_TARGET, uint4(load_coherent(at + 5).xyz, 0));
    store_coherent(words + WALK_SLOPES, job_slopes(r, asfloat(load_coherent(words + MANIFOLD_FROM_WORD).xyz)));
}

void settle_walk(PathRoot r, uint slot, uint4* words)
{
    Interior list = sole_source(MAY_PHOTON) ? load_interior(path_cold(r, slot)) : settle_list(r, slot, words);
    float ior = interior_ior(r.scene, list.innermost());
    uint4* bent = words + MANIFOLD_START_IOR;
    store_coherent(bent, uint4(load_coherent(bent).xyz, asuint(ior)));
}

// Only raygen can reorder. A miss shader cannot even reference the instruction.
interface IWalkOrder
{
    static void group(uint step);
}

struct WalkReorder : IWalkOrder
{
    static void group(uint step) { reorder(step, 7); }
}

struct WalkInPlace : IWalkOrder
{
    static void group(uint step) {}
}

// Walks the manifold walk that `slot`'s manifold words start, until it
// reaches its light or no chain does: its probe from its start (`start_probe`), then walks of face
// rays from its start, each to the surface a step left it at (or, past the last, to nothing) and
// the steps between. The step at a surface runs in the surface's hit, and the end step, where a
// leg met no surface a walk crosses or a face step past the probe found no way on, in a callable,
// which may step the solve back. A leg out of every interior most likely meets nothing more,
// which its shadow ray (`leg_shadow`, with cover word `word`, which holds the depth of the walk's
// rays), traced first, shows, so the end step
// then needs no face ray; a check's walk traces it too, so it meets what its estimate's does, an
// ideal thin wall such a ray passes among it. Each leg of a weighed walk takes a shadow ray, whose
// candidates' transmittance goes into the walk's through word beside what the steps weighed: one
// out of every interior first, as above; one inside an interior,
// whose face ray found nothing opaque short of the surface, only where shadow rays meet what face
// rays pass (`legs_meet_more`); and the first leg of a chain the probe's surface weighed in place
// (STEP_INNER), which no face ray traced, after the leg past it. A `check`'s walk weighs
// nothing. The loop keeps the walk's state in its words, so little of it is live across a trace. A
// walk that `probes` starts with its probe, any other along the direction its words hold
// (`seeded_start`). Returns the last step's answer: STEP_LIT, STEP_FOUND or STEP_DARK.
uint manifold_walk<O : IWalkOrder>(PathRoot r, uint slot, PathWords at, uint word, bool check, bool probes)
{
    uint4 answer;
    if (probes)
        answer = start_probe(r, slot);
    else
    {
        Payload e;
        e.words = uint4(MET_NONE, 0, 0, 0);
        call(CALL_MANIFOLD_END, e);
        answer = e.words;
        if ((answer.x & STEP_STATUS) != STEP_RESTART)
            return STEP_DARK;
    }
    for (uint k = 0; k < MANIFOLD_TRACES; k++)
    {
        if (k != 0)
            O.group(answer.x);
        uint4* words = path_manifold(r, slot);
        // A walk's first ray aims at the point its start's model gave, where it says so.
        float3 origin = asfloat(answer.yzw);
        uint4 model = load_coherent(words + WALK_MODEL);
        float3 dir = model.w == 2 ? normalize(asfloat(model.xyz) - origin) : asfloat(load_coherent(words + WALK_DIR).xyz);
        uint state = load_coherent(words + WALK_START).w;
        // A leg toward a point on a light reaches no farther than where it passes the point.
        float reach = positive_infinity();
        if (may(MAY_LOCAL_LIGHTS) && (state & WALK_POINT_TARGET) != 0)
            reach = short_of(origin, dir, max(dot(asfloat(load_coherent(words + WALK_TARGET).xyz) - origin, dir), 0.0));
        RayDesc ray = path_ray(origin, dir, reach);
        bool weighs = !check && (answer.x & STEP_WEIGHS) != 0;
        bool inner = weighs && (answer.x & STEP_INNER) != 0;
        bool settled = weighs && (answer.x & STEP_SETTLED) != 0;
        bool probe = (state & WALK_PHASE) == WALK_PROBE;
        // The IOR of the medium the leg lies in, which the thin walls along it take, before the
        // face step moves the walk past its surface.
        float ior = asfloat(load_coherent(words + WALK_TARGET).w);
        bool missed = false;
        if ((answer.x & STEP_OUT) != 0)
            missed = leg_shadow(r, slot, at, ray, word, ior, weighs, false);
        float t = positive_infinity();
        uint met = MET_NONE;
        if (!missed)
            met = face_ray(r, ray, shadow_segment(word).context(), t, answer);
        bool failed = met == MET_FACE && !probe && (answer.x & STEP_STATUS) == STEP_DARK;
        if (missed && settled)
        {
            // The chain the probe's surface weighed in place converged, and its leg out met
            // nothing more: the step left what the end step would weigh it by.
            uint4* through = words + MANIFOLD_THROUGH_WORD;
            float4 passed = asfloat(load_coherent(through));
            float4 end = asfloat(load_coherent(words + WALK_MEDIUM));
            store_coherent(through, asuint(float4(passed.xyz * end.xyz, end.w)));
            answer = uint4(STEP_LIT, 0, 0, 0);
        }
        else if (met != MET_FACE || failed)
        {
            Payload e;
            e.words = uint4(failed ? MET_FAILED : met, 0, 0, 0);
            call(CALL_MANIFOLD_END, e);
            answer = e.words;
        }
        // The shadow rays of the first leg of a chain weighed in place and of the leg just traced
        // of a weighed walk, at one site. A weighed walk that does not converge walks again, so a
        // leg nothing passes leaves the walk going; one that walks again or ends dark rewrites or
        // drops what its legs passed.
        uint status = answer.x & STEP_STATUS;
        bool goes = status == STEP_ON || status == STEP_LIT;
        bool traced = weighs && !missed && legs_meet_more() && goes;
        if (met != MET_NONE)
            ray.TMax = short_of(ray.Origin, ray.Direction, t);
        [loop]
        for (uint j = 0; j < 2; j++)
        {
            if (!(j == 0 ? inner && goes : traced))
                continue;
            float leg_ior = ior;
            RayDesc leg = j == 0 ? inner_leg(r, slot, leg_ior) : ray;
            leg_shadow(r, slot, at, leg, word, leg_ior, true, true);
        }
        if (status != STEP_ON && status != STEP_RESTART)
            return status;
    }
    return STEP_DARK;
}

// Whether a shadow ray may meet what a face ray passes, which a leg's face ray then leaves its
// shadow ray to weigh: particles, medium proxies and smoke, splats, triangles that are not opaque
// in traversal, thin walls.
bool legs_meet_more()
{
    return may(MAY_PARTICLES) || may(MAY_PROXIES) || may(MAY_SMOKE) || may2(MAY2_SPLATS) || may(MAY_COVERAGE) || may2(MAY2_THIN_DIELECTRICS);
}

// The first leg of the chain that the probe's surface of `slot`'s weighed walk weighed in place
// (STEP_INNER), from the walk's start up to where the chain meets that surface, which the model
// word holds, with in `ior` the IOR of the interior the walk starts in.
RayDesc inner_leg(PathRoot r, uint slot, out float ior)
{
    uint4* words = path_manifold(r, slot);
    float3 start = asfloat(load_coherent(words + WALK_START).xyz);
    float3 to = asfloat(load_coherent(words + WALK_MODEL).xyz) - start;
    float reach;
    float3 dir = unit_and_length(to, reach);
    ior = asfloat(load_coherent(words + MANIFOLD_START_IOR).w);
    return path_ray(start, dir, short_of(start, dir, reach));
}

// The shadow ray of leg `ray` of `slot`'s manifold walk, whose path's hot words are `at`, with
// cover word `word`, past thin walls in the medium of IOR `ior` the leg lies in: whether it met
// nothing. Where it `weighs`, what the candidates along it let through goes into the walk's
// through word, 0 where it met something and `blocks`: a leg out of every interior is traced
// before its face ray, and one that meets solid glass there goes on to that glass's face.
bool leg_shadow(PathRoot r, uint slot, PathWords at, RayDesc ray, uint word, float ior, bool weighs, bool blocks)
{
    Payload p;
    p.words = shadow_segment(word).words();
    Traced h = trace_hit(r.scene.tlas, RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, SHADOW_MASK, RAY_TYPE_SHADOW, RAY_TYPES, MISS_SHADOW, ray, p);
    if (h.hit())
        mark_met(r.scene, h.instance_index());
    bool missed = !h.hit();
    if (!weighs || !(missed || blocks))
        return missed;
    float3 passed = float3(0.0);
    if (missed)
    {
        passed = asfloat(p.words.xyz);
        // Thin walls the leg passed let through what they pass straight, walked one after the
        // other in the medium the leg lies in.
        if (may2(MAY2_THIN_DIELECTRICS) && ShadowCover.of_words(p.words).has(SHADOW_CROSSES) && any(passed > 0.0))
            passed *= cross_walls(r, slot, at, load_coherent(at).w, ray, ior);
        if (may(MAY_PROXIES) && ShadowCover.of_words(p.words).has(SHADOW_VOLUME) && any(passed > 0.0))
            passed *= march_proxies(ray);
    }
    uint4* through = path_manifold(r, slot) + MANIFOLD_THROUGH_WORD;
    float4 t = asfloat(load_coherent(through));
    store_coherent(through, asuint(float4(t.xyz * passed, t.w)));
    return missed;
}

// How far a ray from `origin` along unit `dir` reaches toward a hit `t` m on: short of it by the
// hit's rounding.
float short_of(float3 origin, float3 dir, float t)
{
    return ray_reach(origin + dir * t, t);
}

// What the face ray `ray` of the walk met (MET_*), and in `t` where, under its shadow context:
// the nearest opaque surface or solid glass. A dielectric's hit runs the face hit of its run's
// record of the shadow ray type in place of its path record's shader (`path_face_hit`), which
// steps the walk at its surface, and its answer goes in `answer`; a record with no face hit
// leaves STEP_DARK.
uint face_ray(PathRoot r, RayDesc ray, HitContext context, out float t, out uint4 answer)
{
    answer = uint4(STEP_DARK, 0, 0, 0);
    Payload p;
    p.words = path_payload(new_path_cover(MASK_SHADOW | MASK_DIELECTRIC, COVER_STACK, PRESENCE_NONE, 0, context));
    Traced h = trace_hit(r.scene.tlas, RAY_FLAG_NONE, MASK_SHADOW | MASK_DIELECTRIC, RAY_TYPE_PATH, RAY_TYPES, MISS_SCATTER, ray, p);
    if (h.hit())
        mark_met(r.scene, h.instance_index());
    t = h.t();
    if (!h.hit())
        return MET_NONE;
    if (h.record<HitData>().class_id() != CLASS_DIELECTRIC)
        return MET_OTHER;
    h.set_record_index(h.record_index() - RAY_TYPE_PATH + RAY_TYPE_SHADOW);
    p.words = uint4(STEP_DARK, context.depth, 0, 0);
    h.invoke(p);
    answer = p.words;
    return MET_FACE;
}


// Runs again the vertex that left `slot`'s bent job, from what it kept (`manifold_job`), to weigh
// the light the walk brought along the bent direction: a ray's hit by its ray, traced again in the
// few ulps around the hit with the cover it had, and the others by their callables, each with the
// re-run's mark.
void bent_rerun(PathRoot r, uint slot)
{
    uint4* kept = path_manifold(r, slot) + MANIFOLD_BENT_WORD;
    uint4 input = load_coherent(kept + 1);
    uint4 b = load_coherent(kept + 2);
    Payload p;
    p.words = input;
    if (b.w == BENT_HIT)
    {
        // The ray's cover takes the draw its hit's invoke took out of the payload again.
        p.words.y = cover_draw(r, slot_pixel(r, slot), path_cover(input).context.depth);
        float t = asfloat(b.z);
        RayDesc ray = path_ray(asfloat(load_coherent(kept).xyz), oct_decode_snorm16(b.x), asfloat(asuint(t) + 4));
        ray.TMin = asfloat(asuint(t) - 4);
        uint mask = input.x & 0xff;
        Traced h = trace_hit(r.scene.tlas, (mask & MASK_CAMERA) != 0 ? RAY_FLAG_NONE : RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, mask, RAY_TYPE_PATH, RAY_TYPES, MISS_SCATTER, ray, p);
        if (h.hit())
            mark_met(r.scene, h.instance_index());
        p.words.xzw = input.xzw;
        if (h.hit())
            invoke_path<false>(h, INVOKE_RERUN, p);
        return;
    }
    p.words.y = b.w == BENT_MEDIUM ? input.y | MEDIUM_BENT : PAYLOAD_BENT;
    call(b.w == BENT_FIRST ? first_callable(r, slot) : b.w == BENT_EXIT ? CALL_EXIT : CALL_MEDIUM, p);
}

// Runs the miss shader of `slot`'s path ray in hot words `at`, which met nothing, with payload `p`
// where the ray is tracked past the surfaces of solid glass (`PDF_TRACKED`), telling it in the
// second word whether an estimate owns the light of the directional light it meets: false for any
// other ray, and where this launch can't ask that (`path_manifolds`), whose miss the caller runs.
bool manifold_miss(PathRoot r, uint slot, PathWords at, inout Payload p)
{
    if (!path_manifolds(r) || !(asfloat(load_coherent(at + 3)).w <= PDF_TRACKED))
        return false;
    RayDesc ray = hot_ray(at);
    bool disc = false;
    for (uint k = 0; k < r.set.directional_count; k++)
        disc = disc || any(disc_radiance(r.set, r.set.directional_ids[k], ray.Direction) > 0.0);
    uint mode = disc && walk_owns(uint4(WALK_CALL_RAY, asuint(ray.Direction))) ? INVOKE_OWNED : INVOKE_VERTEX;
    Traced m = traced_miss(MISS_SCATTER, ray);
    invoke_path<false>(m, mode, p);
    return true;
}

// What the walks' stage answers to `words` (WALK_CALL_*).
uint4 walk_call(uint4 words)
{
    Payload p;
    p.words = words;
    traced_miss(MISS_WALK, path_ray(float3(0.0), float3(0.0, 0.0, 1.0), 0.0)).invoke(p);
    return p.words;
}

// Whether an estimate owns the light that the walks' stage asks of with `words` (WALK_CALL_RAY or
// WALK_CALL_PHOTON).
bool walk_owns(uint4 words)
{
    return walk_call(words).x != 0;
}

// The walks the walks' stage runs in turn, all at one site of `manifold_walk`: the start of its
// job, or of the check of the next light a ray tracked past an ideal surface meets (RUN_NEXT); an
// estimate's own walk (RUN_ESTIMATE); a check's (RUN_CHECK); and where the estimate owns every
// chain to its light (`seeds_chains`), the solve from a seed (RUN_SEED), the seeds that find the
// chain it converged on again (RUN_FIND) and that chain's weighed walk (RUN_WEIGH).
static const uint RUN_NEXT = 0;
static const uint RUN_ESTIMATE = 1;
static const uint RUN_CHECK = 2;
static const uint RUN_SEED = 3;
static const uint RUN_FIND = 4;
static const uint RUN_WEIGH = 5;

// The stage of `slot`'s manifold walks, which runs what `words` asks (WALK_CALL_*) and answers in
// them: a job's estimate, where it reaches the light weighed at the vertex's re-run along the bent
// direction (`bent_rerun`), with its weighed walk's shadow rays taking the job ray's cover word,
// or a check. A froxel's job only estimates, with no re-run, and the first word answers whether
// its walk reached the light. A job's walk and a ray's check settle the interior list they start in
// (`settle_list`), as a photon's check does where the pipeline runs anything but photons: its
// list is the cold list it arrived in, which a pipeline of photons alone reads in place, so its
// stage holds none of the crossings; a job's or a photon's walk starts in the IOR of
// that list's innermost interior, as a ray's track keeps its own.
// For a ray tracked past surfaces of solid glass whose last is ideal (WALK_CALL_LIGHTS), which
// takes the light of a sphere or rect light it meets whole where no estimate owns its chain to the
// point it meets the light at, the stage decides the lights the ray meets past the distance in
// the third word, up to the hit in the second, nearest first, and lists in the first bent words
// those an estimate owns: where it would list more than MANIFOLD_OWNED, it stops at
// the owned light past them, and answers in the second word where it stopped, before which it
// decided every light; else the hit.
// An estimate that owns every chain to its light adds the light of a chain other than the one its
// own walk converged on by a seeded walk (Zeltner et al. 2020): a solve from a seed (`seed_way`)
// that converges on another chain weighs it by the count of seeds it takes to find that chain
// again, which draws the reciprocal of the chance a seed finds it, so the sum over draws is each
// chain's light once in expectation; a seed that finds the estimate's own chain counts as one that
// does not. The first seed and those that look again draw alike and find a chain alike, by a solve
// that converges on it, so the count's chance is the first seed's. Past SEED_TRIALS seeds the count
// goes on by roulette, which reaches seed k with a chance of SEED_TRIALS / k: its weights then grow
// as slowly as the count, so the count's variance stays finite however rarely a seed finds the
// chain, where a fixed survival chance s leaves it infinite for chains a seed finds less often than
// 1 - s, and the seeds a chain takes to find again cost at most about SEED_TRIALS (1 + ln(1 /
// (SEED_TRIALS p))) for a chain a seed finds with chance p, where the count alone would take 1 / p.
// The chain weighs as the estimate's own does (`take_chain`). Where the cells limit what a chain
// weighs (`feeds_cells`), the seeds stop at the count that reaches the limit.
public void path_manifold_walk(PathRoot r, uint slot, inout uint4 words)
{
    // A photon only checks, and a path's ray never does what a photon asks. A froxel's job only
    // estimates. A ray tracked past an ideal surface checks each sphere and rect light it meets in
    // turn, at the one site of a check. Little is kept across the walks, in three words: the
    // state word; the cover word; how far the lights a tracked ray meets reach, or what the seeds
    // that look for a chain again count. The job's target is the walk's, and the light a check
    // asks of and how far the lights it decided reach lie beside the probability of next-event
    // estimation at its start (`MANIFOLD_START_NEE`).
    bool photon = from_photon(r);
    bool lights = may(MAY_LOCAL_LIGHTS) && !photon && words.x == WALK_CALL_LIGHTS;
    bool estimates = !photon && (from_froxel(r) || words.x == WALK_CALL_ESTIMATE);
    uint4* manifold = path_manifold(r, slot);
    if (lights)
    {
        for (uint k = 0; k < MANIFOLD_OWNED / 4; k++)
            store_coherent(manifold + MANIFOLD_BENT_WORD + k, uint4(NO_LIGHT));
        store_coherent(manifold + MANIFOLD_START_NEE, uint4(0, NO_LIGHT, words.z, 0));
    }
    else if (!photon && !estimates)
        store_coherent(manifold + WALK_TARGET, uint4(words.yzw, 0));
    bool point = may(MAY_LOCAL_LIGHTS) && (estimates ? (words.z & ESTIMATE_POINT) != 0 : words.x == WALK_CALL_POINT || lights);
    uint state = RUN_NEXT | (lights ? STATE_LIGHTS : 0) | (estimates ? STATE_ESTIMATES : 0) | (point ? STATE_POINT : 0);
    uint word = words.y;
    uint carried = lights ? words.y : 0;
    for (;;)
    {
        PathWords at = path_hot(r, slot);
        manifold = path_manifold(r, slot);
        photon = from_photon(r);
        bool froxel = from_froxel(r);
        lights = may(MAY_LOCAL_LIGHTS) && (state & STATE_LIGHTS) != 0;
        estimates = (state & STATE_ESTIMATES) != 0;
        uint run = state & STATE_RUN;
        if (run == RUN_NEXT)
        {
            float3 target = asfloat(load_coherent(manifold + WALK_TARGET).xyz);
            uint4 decided = load_coherent(manifold + MANIFOLD_START_NEE);
            if (lights)
            {
                float3 origin = asfloat(load_coherent(at).xyz);
                float3 dir = oct_decode_snorm16(load_coherent(at + 1).x);
                float reach = asfloat(carried);
                NextLight n = { r.set, r.scene.light_base, r.scene.light_capacity, origin, dir, asfloat(decided.z), reach, NO_LIGHT };
                bool overflow;
                trace_transmittance(scene_traced(r.scene), path_ray(origin, dir, reach), MASK_LIGHT, RAY_FLAG_NONE, n, 0xffffffffu, overflow);
                if (n.id == NO_LIGHT)
                {
                    words = uint4(WALK_CALL_LIGHTS, carried, 0, 0);
                    return;
                }
                decided = uint4(0, n.id, asuint(n.t), 0);
                uint4* track = manifold + MANIFOLD_TRACK_WORD;
                uint crossed = track_crossed(load_coherent(track + 1));
                store_coherent(manifold + MANIFOLD_CHECK_WORD, uint4(lane(load_coherent(track + 3), crossed - 1), n.id, crossed, 0));
                target = origin + dir * n.t;
            }
            uint depth;
            point = may(MAY_LOCAL_LIGHTS) && (state & STATE_POINT) != 0;
            if (photon)
                depth = start_photon_check(r, slot, at);
            else if (estimates)
            {
                start_estimate(r, slot, at, point, froxel, (words.z & ESTIMATE_AIMED) != 0);
                depth = word >> 21;
            }
            else
            {
                depth = start_ray_check(r, slot, target, point);
                if (lights)
                {
                    uint4* nee = manifold + MANIFOLD_START_NEE;
                    uint4 k = load_coherent(nee);
                    store_coherent(nee, uint4(k.x, decided.yz, k.w));
                }
            }
            settle_walk(r, slot, manifold);
            if (!estimates)
                word = shadow_cover(SHADOW_PATH, SHADOW_MASK, depth, !photon && shadow_feedback(r, slot)).word;
            run = estimates ? RUN_ESTIMATE : RUN_CHECK;
            // An estimate whose straight way meets no solid glass has no walk of its own: its
            // seeds look for every chain but the straight way's. A froxel's job that recalls a
            // chain walks first from that chain's start as its own walk.
            if (seeding_may() && estimates && (words.z & ESTIMATE_SEEDS) != 0)
            {
                if (froxel_source_may() && (words.z & ESTIMATE_RECALL) != 0)
                {
                    seeded_start(manifold, asfloat(load_coherent(manifold + MANIFOLD_THROUGH_WORD).xyz), true);
                    state |= STATE_RECALL;
                }
                else
                {
                    store_coherent(manifold + MANIFOLD_THROUGH_WORD, uint4(0));
                    run = RUN_SEED;
                }
            }
        }
        // A check walks only where the estimate it asks of walks, and where that estimate owns
        // every chain to its light, it owns the check's without a walk. A seeded walk starts from
        // its seed, and the weighed walk along the chain it found.
        uint step = STEP_DARK;
        bool walks = true;
        if (run == RUN_CHECK)
        {
            walks = check_starts(r, slot, word);
            if (walks && track_seeds(r, slot, manifold))
            {
                walks = false;
                step = STEP_MATCH;
            }
        }
        if (seeding_may() && run >= RUN_SEED)
        {
            // A seed's solve, or the weighed walk of the chain the seeds found. Each seed that
            // looks for the chain again counts, the one that finds it among them; past
            // SEED_TRIALS each runs by roulette and counts by the reciprocal of its chance of
            // running, SEED_TRIALS over its count among those that look again. A seed whose walk's
            // first ray meets no glass ends dark without it (`seed_way`).
            uint4 through = load_coherent(manifold + MANIFOLD_THROUGH_WORD);
            float3 aim = asfloat(through.xyz);
            if (run != RUN_WEIGH)
            {
                uint seeds = (state >> STATE_COUNT_SHIFT) + 1;
                state += 1u << STATE_COUNT_SHIFT;
                uint4 bits = seed_bits(r, manifold, seeds);
                if (run == RUN_FIND)
                {
                    float weight = 1.0;
                    if (seeds > SEED_TRIALS + 1)
                    {
                        float survival = float(seeds - 2) / float(seeds - 1);
                        weight = float(seeds - 1) / float(SEED_TRIALS);
                        if (unit_float(pcg4d(bits ^ SEED_ROULETTE).x) >= survival)
                            run = RUN_WEIGH;
                    }
                    if (run == RUN_FIND)
                    {
                        float count = asfloat(carried) + weight;
                        carried = asuint(count);
                        if (count >= float(through.w >> THROUGH_LIMIT_SHIFT))
                            run = RUN_WEIGH;
                    }
                }
                if (run != RUN_WEIGH)
                {
                    float3 from = asfloat(load_coherent(manifold + MANIFOLD_FROM_WORD).xyz);
                    float3 origin = asfloat(load_coherent(manifold + WALK_START).xyz);
                    float3 target = asfloat(load_coherent(manifold + WALK_TARGET).xyz);
                    walks = seed_way(r.scene, bits, from, origin, target, (state & STATE_POINT) != 0, aim);
                }
            }
            seeded_start(manifold, aim, run == RUN_WEIGH);
        }
        state = (state & ~STATE_RUN) | run;
        if (walks)
            step = manifold_walk<WalkInPlace>(r, slot, at, word, run == RUN_CHECK, run <= RUN_CHECK && (state & STATE_RECALL) == 0);
        at = path_hot(r, slot);
        manifold = path_manifold(r, slot);
        froxel = from_froxel(r);
        lights = may(MAY_LOCAL_LIGHTS) && (state & STATE_LIGHTS) != 0;
        run = state & STATE_RUN;
        if (run == RUN_ESTIMATE || run == RUN_WEIGH)
        {
            if (step == STEP_LIT)
            {
                if (run == RUN_WEIGH)
                {
                    float4 t = asfloat(load_coherent(manifold + MANIFOLD_THROUGH_WORD));
                    store_coherent(manifold + MANIFOLD_THROUGH_WORD, asuint(float4(t.xyz, t.w * asfloat(carried))));
                }
                float2 u = unit_floats(seed_bits(r, manifold, 0)).xy;
                // Of a scatter's light on an update path, the share that no froxel's own walk takes:
                // what the seeds found, and of its chain's what a froxel leaves.
                float stray = 0.0;
                bool feeds = feeds_cells(r, manifold);
                if (feeds || (may(MAY_SCATTERING) && froxel && run == RUN_ESTIMATE && asfloat(load_coherent(manifold + FROXEL_SEED_WORD).z) != 0.0))
                {
                    float4 t = asfloat(load_coherent(manifold + MANIFOLD_THROUGH_WORD));
                    float straight = straight_density(manifold, may(MAY_LOCAL_LIGHTS) && (state & STATE_POINT) != 0);
                    t.w = min(t.w, (feeds ? CELL_FOCUS : FROXEL_FOCUS) * straight);
                    store_coherent(manifold + MANIFOLD_THROUGH_WORD, asuint(t));
                    if (feeds)
                        stray = run == RUN_WEIGH ? 1.0 : 1.0 - min(1.0, FROXEL_FOCUS * straight / t.w);
                }
                bool strays = stray > 0.0;
                float3 gathered = strays ? asfloat(load_coherent(at + 3).xyz) : float3(0.0);
                take_chain(r, slot, froxel, run == RUN_WEIGH ? u.y : u.x, run == RUN_WEIGH || (froxel && (words.z & ESTIMATE_RECALL_SEEDED) != 0));
                state |= STATE_LIT;
                if (strays)
                {
                    uint4* kept = path_record(r, slot) + UPDATE_VERTEX_AT + 2;
                    float3 strayed = asfloat(load_coherent(kept).yzw) + stray * (asfloat(load_coherent(path_hot(r, slot) + 3).xyz) - gathered);
                    store_coherent(kept, uint4(UPDATE_AT_SCATTER, asuint(strayed)));
                }
            }
            manifold = path_manifold(r, slot);
            if (!seeding_may() || run == RUN_WEIGH || !seeds_chains(r, manifold, from_froxel(r)))
                break;
            // The seeds look for chains other than the estimate's own, which the through word
            // then holds (zeros for none).
            uint4 bend = load_coherent(manifold + MANIFOLD_BEND_WORD);
            store_coherent(manifold + MANIFOLD_THROUGH_WORD, step == STEP_LIT ? uint4(bend.xyz, walk_crossed(manifold)) : uint4(0));
            state = (state & ~STATE_RUN) | RUN_SEED;
            continue;
        }
        // A walk's chain is the one the through word holds where it converged on it.
        uint4 through = load_coherent(manifold + MANIFOLD_THROUGH_WORD);
        uint4 bend = load_coherent(manifold + MANIFOLD_BEND_WORD);
        bool same = step == STEP_MATCH || (step == STEP_FOUND && walk_crossed(manifold) == (through.w & THROUGH_CROSSED) && length(asfloat(bend.xyz) - asfloat(through.xyz)) < MANIFOLD_OWNS);
        uint next = RUN_NEXT;
        if (run == RUN_SEED)
        {
            if (step != STEP_FOUND || same)
                break;
            // The chain the seed found, which its seeds look for again.
            float limit = THROUGH_LIMIT;
            if (feeds_cells(r, manifold))
                limit = min(limit, ceil(CELL_FOCUS * straight_density(manifold, may(MAY_LOCAL_LIGHTS) && (state & STATE_POINT) != 0) / asfloat(bend.w)));
            store_coherent(manifold + MANIFOLD_THROUGH_WORD, uint4(bend.xyz, walk_crossed(manifold) | uint(limit) << THROUGH_LIMIT_SHIFT));
            next = RUN_FIND;
        }
        else if (run == RUN_FIND)
            next = same ? RUN_WEIGH : RUN_FIND;
        else if (!lights)
        {
            words = uint4(same ? 1 : 0, 0, 0, 0);
            return;
        }
        else if (same)
        {
            uint4 decided = load_coherent(manifold + MANIFOLD_START_NEE);
            uint count = state >> STATE_COUNT_SHIFT;
            if (count == MANIFOLD_OWNED)
            {
                words = uint4(WALK_CALL_LIGHTS, decided.z, 0, 0);
                return;
            }
            uint4* w = manifold + MANIFOLD_BENT_WORD + count / 4;
            store_coherent(w, with_lane(load_coherent(w), count % 4, decided.y));
            state += 1u << STATE_COUNT_SHIFT;
        }
        state = (state & ~STATE_RUN) | next;
    }
    if (from_froxel(r) && (state & STATE_LIT) != 0)
        froxel_end(path_manifold(r, slot));
    words = uint4((state & STATE_LIT) != 0 ? 1 : 0, 0, 0, 0);
}

// The walks' stage's state word (`path_manifold_walk`): its run in the low bits; whether it
// estimates, whether it decides the lights a tracked ray meets, whether its target is a point
// drawn on a light, whether its estimate reached its light and whether its own walk starts along
// a recalled chain; and above them the count of owned lights it listed or of the seeds it took.
static const uint STATE_RUN = 7;
static const uint STATE_ESTIMATES = 8;
static const uint STATE_LIGHTS = 16;
static const uint STATE_POINT = 32;
static const uint STATE_LIT = 64;
// The estimate's own walk starts along the chain its job recalls (ESTIMATE_RECALL).
static const uint STATE_RECALL = 128;
static const uint STATE_COUNT_SHIFT = 8;

// What the last lane of the through word of a chain that seeds look for again holds: the surfaces it
// crosses, and above them the count past which the seeds stop, as the cells take no more of a chain
// that weighs by it.
static const uint THROUGH_CROSSED = 7;
static const uint THROUGH_LIMIT_SHIFT = 3;
static const float THROUGH_LIMIT = 268435456.0;

// Seeded walks' trials before roulette, and what separates the roulette's draw from the seeds'.
static const uint SEED_TRIALS = 16;
static const uint4 SEED_ROULETTE = uint4(0x2c1b3c6d, 0x297a2d39, 0x9e3779b1, 0x85ebca6b);

// Whether the pipeline may run seeded walks (`seeds_chains`): its paths may meet sphere, point or
// rect lights, its update or reference paths may scatter in an interior's medium, or it runs the
// froxels' walks.
bool seeding_may()
{
    return may(MAY_LOCAL_LIGHTS) || (may(MAY_SCATTERING) && may_any(MAY_UPDATE | MAY_REFERENCE)) || froxel_source_may();
}

// Whether the job whose estimate starts in manifold words `at` left a scatter in an interior's
// medium. Every way its light takes crosses the interior's surface, so the estimate always walks.
bool job_scatters(uint4* at)
{
    return may(MAY_SCATTERING) && load_coherent(at + MANIFOLD_BENT_WORD + 2).w == BENT_MEDIUM && load_coherent(at + MANIFOLD_BENT_WORD + 1).y == MEDIUM_SCATTERS;
}

// Whether that estimate's light goes into the world cache's cells of the medium, which take no more
// than CELL_FOCUS times the density of the straight way from a chain.
bool feeds_cells(PathRoot r, uint4* at)
{
    return from_update(r) && job_scatters(at);
}

// Whether the ray track that a check of `slot` starts from in manifold words `at` left such a scatter.
bool track_scatters(PathRoot r, uint slot, uint4* at)
{
    if (!may(MAY_SCATTERING) || (load_coherent(at + MANIFOLD_TRACK_WORD + 1).w & TRACK_MEDIUM) == 0)
        return false;
    // Only the reference scatters in the linked medium, outside every interior.
    return !(may(MAY_REFERENCE) && may(MAY_MEDIUM)) || start_list(r, slot, at).count != 0;
}

// Whether the estimate in manifold words `at` owns every chain to its light, which seeded walks find
// beside its own (`path_manifold_walk`): a froxel's job, whose light no other technique brings; that
// of a scatter in an interior's medium (`seeds_scatters`); and a point light's where no caustic
// photons run, which no ray meets and no photon carries (`seeds_point`).
bool seeds_chains(PathRoot r, uint4* at, bool froxel)
{
    if (froxel)
        return asfloat(load_coherent(at + FROXEL_SEED_WORD).x) != 0.0;
    return seeds_scatters(r) && job_scatters(at) || seeds_point(r, at);
}

// Whether the estimate that a check of `slot` starts from in manifold words `at` does.
bool track_seeds(PathRoot r, uint slot, uint4* at)
{
    return seeds_scatters(r) && track_scatters(r, slot, at) || seeds_point(r, at);
}

// Whether `r`'s paths' scatters in an interior's medium do, where no photon lands and whose rays
// meet a small light too rarely: the reference's and update paths', whose cells hold that light for
// real time's other paths.
bool seeds_scatters(PathRoot r)
{
    return may(MAY_SCATTERING) && !from_photon(r) && (from_update(r) || path_reference(r));
}

bool seeds_point(PathRoot r, uint4* at)
{
    uint id;
    return may(MAY_LOCAL_LIGHTS) && !from_photon(r) && !path_caustics(r) && walk_light(at, id) && r.scene.lights[id].kind == LIGHT_POINT;
}

// The draw `n` of the seeded walks of the estimate in manifold words `at`, keyed on where its walk
// starts and `r`'s frame.
uint4 seed_bits(PathRoot r, uint4* at, uint n)
{
    return seed_bits_at(r, asfloat(load_coherent(at + MANIFOLD_FROM_WORD).xyz), n);
}

// Starts a seeded walk of the estimate in manifold words `at` along unit `aim` from where the
// estimate's walk starts: a solve from a seed, or where it `weighs`, the weighed walk of the chain
// the seeds found. The end step restarts it there, as it does a probe sent again
// (`path_manifold_end`).
void seeded_start(uint4* at, float3 aim, bool weighs)
{
    uint4 start = load_coherent(at + WALK_START);
    uint state = (start.w & (WALK_POINT_TARGET | WALK_FROXEL | WALK_OWN_LEG)) | (weighs ? WALK_ESTIMATES : 0);
    store_coherent(at + WALK_START, uint4(start.xyz, WALK_PROBE | state | (1u << WALK_PROBES_SHIFT)));
    store_coherent(at + WALK_DIR, uint4(asuint(aim), 0));
}

// Takes the light of the chain `slot`'s weighed walk reached: what the light emits along its last
// leg (`point_end`), then the vertex's re-run along its start (`bent_rerun`), or for a `froxel`'s
// job its share of the froxel's sum (`froxel_chain`), kept where `u` says, a `seeded` walk's
// weighed by the chance its seeds ran at.
void take_chain(PathRoot r, uint slot, bool froxel, float u, bool seeded)
{
    if (may(MAY_LOCAL_LIGHTS))
        point_end(r, slot);
    if (froxel)
        froxel_chain(path_manifold(r, slot), u, seeded);
    else
        bent_rerun(r, slot);
}

// A froxel job's walk tracks no ray: the track's first word holds the reciprocal of the chance its
// seeded walks run at (`FroxelRays.seeding`), 0 where they do not run, and that of the chance its
// froxel walks at (`FroxelRays.walk_weight`) and whether the world cache's cells hold what its own
// walk leaves (`FroxelRays.reads_cells`), and its second the start direction of the first chain that
// took light (`ShadowFull.chain`) and whether a chain the seeds found took light.
static const uint FROXEL_SEED_WORD = MANIFOLD_TRACK_WORD;
static const uint FROXEL_CHAIN_WORD = MANIFOLD_TRACK_WORD + 1;

// Adds the light of the chain the weighed walk in manifold words `at` reached, what it lets
// through times its density, to a froxel job's sum in the first bent word, and keeps its first
// leg's length beside the sum and its start in the second word, beside the sum's luminance,
// with a chance of its share of that luminance by `u`, so the one kept stands for the chains'
// first legs and arrivals weighed by their light, as the froxels blend them. A chain weighs by the
// reciprocal of the chance the froxel walks at, and a `seeded` walk's by that of the chance the
// seeds ran at too (`FROXEL_SEED_WORD`), and marks that the seeds' work took light, which their
// chance follows (`seed_chance`). The first chain taken leaves its start for the froxel to recall
// (FROXEL_CHAIN_WORD).
void froxel_chain(uint4* at, float u, bool seeded)
{
    float4 t = asfloat(load_coherent(at + MANIFOLD_THROUGH_WORD));
    float2 weights = asfloat(load_coherent(at + FROXEL_SEED_WORD).xy);
    float3 light = t.xyz * (t.w * weights.y);
    uint4 chain = load_coherent(at + FROXEL_CHAIN_WORD);
    if (seeded)
    {
        light *= weights.x;
        chain.y = 1;
    }
    if (chain.x == NO_CHAIN)
        chain.x = oct_encode_snorm16(asfloat(load_coherent(at + MANIFOLD_BEND_WORD).xyz));
    store_coherent(at + FROXEL_CHAIN_WORD, chain);
    float4 sum = asfloat(load_coherent(at + MANIFOLD_BENT_WORD));
    float4 kept = asfloat(load_coherent(at + MANIFOLD_BENT_WORD + 1));
    float l = luminance_rec2020(light);
    float total = kept.w + l;
    bool keeps = u * total < l;
    float leg = keeps ? asfloat(load_coherent(at + WALK_POINT).w) : sum.w;
    float3 arrival = keeps ? asfloat(load_coherent(at + MANIFOLD_BEND_WORD).xyz) : kept.xyz;
    store_coherent(at + MANIFOLD_BENT_WORD, asuint(float4(sum.xyz + light, leg)));
    store_coherent(at + MANIFOLD_BENT_WORD + 1, asuint(float4(arrival, total)));
}

// How many times the density of the straight way to the light a chain may weigh: what the surfaces it
// crosses focus it to, times the count of seeds that find it (`path_manifold_walk`). Next to a caustic
// one point finds many times its neighbors' light. A froxel that reads the world cache's cells takes
// no more than its share itself, and the cells hold the rest, which many samples even out. A sample
// past the cells' own shows as a glow for as long as the cell remembers it, and it is SCATTER_WALKS
// times as bright, as one in so many looks for the light. So what the cells hold is that much too dark
// beside a caustic, and wherever a wavy surface sends light along chains that seeds rarely find.
static const float FROXEL_FOCUS = 2.0;
static const float CELL_FOCUS = 8.0;

// The density of the straight way from the point of the walk in manifold words `at` to its light, a
// `point` or directional one.
float straight_density(uint4* at, bool point)
{
    float3 to = asfloat(load_coherent(at + WALK_TARGET).xyz) - asfloat(load_coherent(at + MANIFOLD_FROM_WORD).xyz);
    return point ? 1.0 / dot(to, to) : 1.0;
}

// Leaves a froxel job's chains in manifold words `at` as one walk's (`path_froxel_walks`): their sum
// as the through word's light at density 1, and the kept chain's first leg and start.
void froxel_end(uint4* at)
{
    float4 sum = asfloat(load_coherent(at + MANIFOLD_BENT_WORD));
    float4 kept = asfloat(load_coherent(at + MANIFOLD_BENT_WORD + 1));
    store_coherent(at + MANIFOLD_THROUGH_WORD, asuint(float4(sum.xyz, 1.0)));
    store_coherent(at + WALK_POINT, uint4(0, 0, 0, asuint(sum.w)));
    store_coherent(at + MANIFOLD_BEND_WORD, uint4(asuint(kept.xyz), 0));
}

// Starts the walk of `slot`'s path that asks whether an estimate at the vertex where its ray track
// starts owns the light that the ray met past the surfaces it crossed (`manifold_track`): of a
// directional light along `target`, or where `point` of the point `target` drawn on a sphere,
// point or rect light toward which a checked job left (MANIFOLD_JOB_CHECK), whose chain crosses
// the surface of the job's vertex too, at the slope and to the count its check word holds. The
// walk goes from the ray's origin toward the target, from the list there (`settle_list`), with the
// slopes the ray crossed at. The depth of the walk's rays.
uint start_ray_check(PathRoot r, uint slot, float3 target, bool point)
{
    uint4* words = path_manifold(r, slot);
    uint4* track = words + MANIFOLD_TRACK_WORD;
    uint4 k = load_coherent(track + 1);
    uint4 slopes = load_coherent(track + 3);
    uint crossed = track_crossed(k);
    uint light = 0;
    if (point)
    {
        uint4 check = load_coherent(words + MANIFOLD_CHECK_WORD);
        crossed = check.z;
        slopes = with_lane(slopes, crossed - 1, check.x);
        light = (check.y + 1) << MANIFOLD_LIGHT_SHIFT;
    }
    // The ray's chain leaves its origin, which the walk's does too.
    uint3 origin = load_coherent(track).xyz;
    store_coherent(words + WALK_START, uint4(origin, WALK_PROBE | (point ? WALK_POINT_TARGET : 0)));
    store_coherent(words + WALK_TARGET, uint4(asuint(target), 0));
    store_coherent(words + WALK_SLOPES, slopes);
    store_coherent(words + MANIFOLD_FROM_WORD, uint4(origin, MANIFOLD_LIST_TRACK | light));
    store_coherent(words + MANIFOLD_START_NEE, uint4(asuint(abs(halves(k.w).x)), 0, 0, 0));
    // A start that drew its directional lights with no normal bends them across planes facing its
    // normal on the side its ray left it on, as its estimate does.
    bool normal = (k.w & TRACK_MEDIUM) == 0;
    float3 n = oct_decode_snorm16(k.y);
    float facing = 1.0;
    if ((k.w & TRACK_ANY_SIDE) != 0)
    {
        n = dot(n, oct_decode_snorm16(k.x)) < 0.0 ? -n : n;
        facing = WALK_MIRRORS;
    }
    store_coherent(words + WALK_DIR, normal ? uint4(asuint(n), asuint(facing)) : uint4(0));
    store_coherent(words + MANIFOLD_THROUGH_WORD, uint4(asuint(oct_decode_snorm16(k.x)), crossed));
    return ((k.w >> TRACK_DEPTH_SHIFT) & 0x7fu) + 1;
}

// Whether a vertex with shading normal `normal` may draw direction `dir` from a directional light.
bool disc_drawn(LightSetGpu* set, float3 normal, float3 dir)
{
    for (uint k = 0; k < set.directional_count; k++)
    {
        uint id = set.directional_ids[k];
        if (directional_weight(set, id, normal) > 0.0 && directional_pdf(set.scene.lights[id], dir) > 0.0)
            return true;
    }
    return false;
}

// Whether the check whose walk `slot`'s manifold words start, with cover word `word`, asks of an
// estimate that walks (`manifold_walk`), which then owns the chain the walk follows, the one the
// through word holds: the vertex there runs next-event estimation, its estimate draws the point on
// a sphere, point or rect light a chain to it reaches (`point_drawn`) or may draw the directional
// light, the light lies on the side of a surface start that the ray left it on, whose chains its
// estimate takes (`path_vertex` leaves that side where the start is a layer), but for a point light
// whose seeds own its chains from either side (`seeds_chains`), and where its job's
// ray goes toward such a point or leaves no interior, that ray ends at solid glass, which starts
// the estimate's walk (`trace_shadow`); a ray behind the start's surface meets that surface.
bool check_starts(PathRoot r, uint slot, uint word)
{
    uint4* words = path_manifold(r, slot);
    if (!(asfloat(load_coherent(words + MANIFOLD_START_NEE).x) > 0.0))
        return false;
    if (may(MAY_LOCAL_LIGHTS) && !point_drawn(r, slot))
        return false;
    uint4 start = load_coherent(words + WALK_START);
    bool point = may(MAY_LOCAL_LIGHTS) && (start.w & WALK_POINT_TARGET) != 0;
    float3 origin = asfloat(start.xyz);
    float3 target = asfloat(load_coherent(words + WALK_TARGET).xyz);
    if (!from_photon(r))
    {
        uint4 k = load_coherent(words + MANIFOLD_TRACK_WORD + 1);
        bool kept = k.z != TRACK_NO_FACE;
        float3 ng = oct_decode_snorm16(k.z & ~(TRACK_FACE_FRONT | TRACK_FACE_CHECKS));
        float3 face = (k.z & TRACK_FACE_FRONT) != 0 ? ng : -ng;
        // A start seeds a point light's chains from its view's side to a point behind it too
        // (`seeds_reach`), but where the ray that reached it checks its jobs past it.
        if (kept && !(dot(point ? target - origin : target, face) > 0.0))
        {
            if (!point || (k.z & TRACK_FACE_CHECKS) != 0 || !(seeding_may() && track_seeds(r, slot, words)))
                return false;
        }
        // A start with a normal draws a directional light by n.l at the light's center
        // (`directional_weight`), so never one behind it, and makes a job only toward a direction
        // its shading and geometric normals agree on (`sides_agree`). One that drew with none
        // takes a light on either side: inside an interior along the direction its walk bends it
        // to, and on a thin wall (`two_sided_nee`) where those normals agree, which a start off
        // every face a walk crosses keeps no geometric normal to test.
        if (!point && (k.w & (TRACK_MEDIUM | TRACK_ANY_SIDE)) == 0)
        {
            float3 n = oct_decode_snorm16(k.y);
            bool agree = kept ? sides_agree(n, ng, target) : dot(target, n) > 0.0;
            if (!agree || !disc_drawn(r.set, n, target))
                return false;
        }
    }
    if (!point && start_list(r, slot, words).count != 0)
        return true;
    // An estimate that owns every chain to its light owns them whatever its straight way meets:
    // its seeds look for them (`seeds_reach`).
    if (seeding_may() && point && track_seeds(r, slot, words))
        return true;
    float3 dir = target;
    float t_max = positive_infinity();
    if (point)
    {
        float3 to = target - origin;
        float reach;
        dir = unit_and_length(to, reach);
        t_max = short_of(origin, dir, reach);
    }
    Payload p;
    p.words = shadow_segment(word | SHADOW_NEAREST).words();
    Traced h = trace_hit(r.scene.tlas, RAY_FLAG_SKIP_CLOSEST_HIT_SHADER, SHADOW_MASK, RAY_TYPE_SHADOW, RAY_TYPES, MISS_SHADOW, path_ray(origin, dir, t_max), p);
    if (h.hit())
        mark_met(r.scene, h.instance_index());
    return h.hit() && h.record<HitData>().class_id() == CLASS_DIELECTRIC;
}

// The nearest sphere or rect light past `after` that the ray from `origin` along unit `dir` meets
// before `t_max`, as `trace_transmittance` hands it the lights' proxies: in `id`, NO_LIGHT for
// none, and `t`.
struct NextLight : ICandidate
{
    LightSetGpu* set;
    uint base;
    uint capacity;
    float3 origin;
    float3 dir;
    float after;
    float t;
    uint id;

    bool positions(Candidate c)
    {
        return false;
    }

    [mutating]
    float3 transmittance(Candidate c, out bool counted)
    {
        counted = false;
        uint light = c.instance_index - base;
        float hit;
        float3 radiance;
        if (!c.triangle && c.class_id == CLASS_LIGHT && light < capacity && light_proxy_hit(set, light, origin, dir, t, hit, radiance) && hit > after && any(radiance > 0.0))
        {
            t = hit;
            id = light;
        }
        return float3(1.0);
    }
}

// The surfaces the walk in manifold words `words` crossed.
uint walk_crossed(uint4* words)
{
    return (load_coherent(words + WALK_START).w >> WALK_CROSSED_SHIFT) & 0x7;
}

// What the thin walls along `ray`, the shadow ray of `slot`'s path in hot words `at` with flags
// `flags`, let straight through: a trace over the dielectrics commits the nearest past the last
// crossing, and the wall's hit, invoked with a window payload, hands back what it lets through.
// Solid glass ended the shadow trace, so every dielectric along the ray is a thin wall. The walls
// lie in the medium the ray does: of IOR `job` where the vertex that left the job said, else the
// path's.
float3 cross_walls(PathRoot r, uint slot, PathWords at, uint flags, RayDesc ray, float job)
{
    float exterior = job;
    if (!(exterior > 0.0))
    {
        exterior = 1.0;
        if (may(MAY_INTERIORS) && (flags & HOT_INTERIOR) != 0)
            exterior = interior_ior(r.scene, innermost_of(load_coherent(path_cold(r, slot))));
    }
    float2 cone = halves(load_coherent(at + 2).x);
    RayCone c = { cone.x, cone.y };
    uint4 cover = path_payload(new_path_cover(MASK_DIELECTRIC, COVER_ALPHA, PRESENCE_NONE, 0, hit_context(HIT_SECONDARY, 1, c, 0.0)));
    float3 through = float3(1.0);
    for (;;)
    {
        Payload w;
        w.words = cover;
        Traced h = trace_hit(r.scene.tlas, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, MASK_DIELECTRIC, RAY_TYPE_PATH, RAY_TYPES, MISS_SCATTER, ray, w);
        if (h.hit())
            mark_met(r.scene, h.instance_index());
        if (!h.hit())
            break;
        ray.TMin = past(h.t());
        w.words = window_payload(exterior, cone);
        h.invoke(w);
        through *= asfloat(w.words.xyz);
        if (!any(through > 0.0))
            break;
    }
    return through;
}

// What the raygen keeps of a path across its traces: what decides where its rays inside an
// interior walk.
struct PathTrail
{
    bool chain;     // its last vertex was a layer, a scatter in a medium or a walk's way out
    bool walked;    // it walked
    uint rays;      // the rays it traced, which a debug view may show
    float exterior; // the IOR its pending shadow job's ray lies in, where its vertex said
    bool gathers;   // its last vertex left a gather of the caustic photons to run

    uint snapshot;  // 1 past its snapshot where its last vertex split it, else 0

    // Keeps `slot`'s path as `run_path` leaves it, with what the raygen runs `next` and
    // whether the path `starts_inside` an interior, for the launch that takes it on. No debug view
    // runs its paths so, and `rays` counts for those alone.
    void store(PathRoot r, uint slot, uint next, bool starts_inside)
    {
        uint bits = uint(chain) | (uint(walked) << 1) | (uint(gathers) << 2) | (uint(starts_inside) << 3) | (next << 4);
        *path_packed(r, slot) = uint4(bits, snapshot, asuint(exterior), 0);
    }

    // The trail of `slot`'s path as `store` kept it.
    static PathTrail load(PathRoot r, uint slot, out uint next, out bool starts_inside)
    {
        uint4 w = *path_packed(r, slot);
        PathTrail t = {};
        t.chain = (w.x & 1) != 0;
        t.walked = (w.x & 2) != 0;
        t.gathers = (w.x & 4) != 0;
        starts_inside = (w.x & 8) != 0;
        next = w.x >> 4;
        t.snapshot = w.y;
        t.exterior = asfloat(w.z);
        return t;
    }

    // Takes from a vertex's `payload` what it left for the raygen beside what the path does next.
    [mutating]
    void take(inout Payload payload)
    {
        gathers = may(MAY_CAUSTICS) && (payload.words.y & PAYLOAD_GATHERS) != 0;
        snapshot = may(MAY_DISPERSION) ? payload.words.y >> PAYLOAD_SNAPSHOT_SHIFT : 0;
        payload.words.y &= PAYLOAD_NEXT;
    }

    // Runs the first vertex of `slot`'s path, on the G-buffer's surface, and takes what it left.
    [mutating]
    void first(PathRoot r, uint slot)
    {
        Payload p;
        p.words = uint4(0);
        call(first_callable(r, slot), p);
        take(p);
    }

    // Runs the gather its last vertex left, which adds to the path's radiance and may move the
    // start of its shadow job's walk (`path_gather`), so it comes before the job.
    [mutating]
    void gather()
    {
        if (may(MAY_CAUSTICS) && gathers)
        {
            Payload p;
            p.words = uint4(0);
            call(CALL_GATHER, p);
            gathers = false;
        }
    }

    // Keeps `slot`'s path for its companions where its last vertex split it, past the gather,
    // whose light they take too. The path's record holds the hero's light feedback alone.
    [mutating]
    void keep(PathRoot r, uint slot)
    {
        if (may(MAY_DISPERSION) && snapshot != 0)
        {
            copy_snapshot(r, slot, companion_snapshot(r.launch.companions, snapshot - 1), 0, true);
            snapshot = 0;
        }
    }
}

// The depth of the context a hit of a ray of `slot`'s path takes, whose first hot word's flags are
// `flags`: the vertices before it, its scatters and the layers it met alike.
uint context_depth(PathRoot r, uint slot, uint flags)
{
    uint depth = (flags >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    if (may(MAY_LAYERS))
        depth += met_layers(path_cold(r, slot));
    return depth;
}

// Counts a ray of `trail`'s path where the root's view shows rays per pixel.
void count_ray(PathRoot r, inout PathTrail trail)
{
    if (may(MAY_DEBUG) && path_mode(r) == PATH_RAYS)
        trail.rays++;
}

// What the raygen runs next of a path, past its pending shadow job. Each runs at one site of the
// raygen's loop, which holds a heavy body once.
static const uint NEXT_RAY = 0;        // the path's ray where it has one, else nothing: it ends
static const uint NEXT_FIRST = 1;      // its first vertex, on the G-buffer's surface
static const uint NEXT_EXIT = 2;       // the vertex where a subsurface walk leaves at its cap
static const uint NEXT_WALK = 3;       // the subsurface walk its last vertex started
static const uint NEXT_INTERIOR = 4;   // the walk through an interior's dense medium its ray scattered into

// The cover of a ray of `slot`'s path in hot words `at`, under instance mask `mask`, as a
// scattered ray's.
uint4 scattered_cover(PathRoot r, uint slot, PathWords at, uint mask)
{
    uint2 pixel = slot_pixel(r, slot);
    float2 cone = halves(load_coherent(at + 2).x);
    uint depth = context_depth(r, slot, load_coherent(at).w);
    RayCone c = { cone.x, cone.y };
    return path_payload(new_path_cover(mask, COVER_LAYERS, PRESENCE_DRAWN, cover_draw(r, pixel, depth),
        hit_context(HIT_SECONDARY, depth, c, 0.0, float2(-1.0), texture_feedback_drawn(pixel, r.frame))));
}

// What the shader of a path ray's hit or miss runs for (`invoke_path`): the ray's vertex or miss;
// the vertex's re-run, which weighs its bent job's light; the miss of a tracked ray whose
// directional light an estimate owns; and the vertex that goes on past the world cache
// (`end_bounces`).
static const uint INVOKE_VERTEX = 0;
static const uint INVOKE_RERUN = 1;
static const uint INVOKE_OWNED = 2;
static const uint INVOKE_PAST = 3;

// Runs the shader of `h`, which a path ray's trace with payload `p` found, for `mode`, after a reorder
// by it where `REORDER`. The payload's second word, where the trace left its cover's draw, says what
// for: so no shader takes a draw for the raygen's word. A thin wall's window question writes its
// whole payload (`window_payload`). Inline, so the hit object is not copied.
[ForceInline]
void invoke_path<let REORDER : bool>(Traced h, uint mode, inout Payload p)
{
    p.words.y = mode == INVOKE_RERUN ? PAYLOAD_BENT : mode == INVOKE_PAST ? PAYLOAD_MISSED : mode == INVOKE_OWNED ? 1 : 0;
    if (REORDER)
        reorder_invoke(h, p);
    else
        h.invoke(p);
}

// Ends `slot`'s path in hot words `at`: its ray and shadow job gone.
void end_path(PathWords at)
{
    uint4 w0 = load_coherent(at);
    store_coherent(at, uint4(0, 0, 0, w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA)));
}

// Where an interior's real-time walk met the surface it walks in from inside and stopped there: the
// length of the step there, the walk's throughput there and, where that step started at a scatter
// (`scattered`), the direction the walk reached the scatter along and the walk's throughput there
// over the chance of the step (`walk_unattenuated`).
struct Meeting
{
    bool met;
    bool scattered;
    float t;
    float3 reached;
    float3 into;
    float3 unattenuated;
}

// Runs walk `e` of `slot`'s path in hot words `at` to its end, a trace a step, whose hits run no
// shader: in interior `owner`, a material, where `interior`, else on copy `owner`. `last` is the
// hit its last step met, along `way` from the walk's origin: each step goes along a direction the
// path's words hold exactly, so a re-run that weighs the light of a job a manifold walk bent traces
// it again to the same hit. A walk stopped at its cap keeps its throughput, and `way` holds the
// direction its last step went along: outside the reference the vertex where it leaves takes the
// share the walk would yet carry out (`capped_exit`). Where a step meets a surface that the
// interior hides, the walk goes on past it. Where one meets the interior's own
// surface from inside, the reference's walk ends there, which shades as the hit of a ray from
// inside, and a real-time walk stops there (`meeting`), whose surface's stage then draws what the
// walk does from the surface's BSDF there. Its first query starts `clear` from its origin
// (`walk_query`).
void walk_traced(PathRoot r, uint slot, PathWords at, inout Walk e, float3 clear, bool interior, uint owner, inout PathTrail trail, out Traced last, out uint way, out Meeting meeting)
{
    bool share = !path_reference(r);
    uint mask = interior ? MASK_OPAQUE | MASK_DIELECTRIC : MASK_OPAQUE;
    uint4 cover = scattered_cover(r, slot, at, mask);
    last = traced_nothing();
    way = oct_encode_snorm16(e.dir);
    meeting = { false, false, 0.0, float3(0.0), float3(0.0), float3(0.0) };
    // A fresh interior's walk starts at a scatter on the path's ray, whose direction its words
    // keep.
    bool scattered = interior && e.step == 0;
    float3 into = float3(0.0);
    if (scattered)
        into = asfloat(load_coherent(path_cold(r, slot) + cold_into_word()).xyz);
    // A walk that goes on from where it met its surface takes a step at least, so it stops at its
    // cap at a scatter.
    for (uint cap = max(r.sss_max_steps, e.step + 1); e.step < cap; e.step++)
    {
        WalkDraw d;
        if (!walk_draw(e, d))
            return;
        WalkQuery q = walk_query(e, d, clear);
        way = oct_encode_snorm16(q.dir);
        q.dir = oct_decode_snorm16(way);
        // Past its first query, which starts past its entry's rounding, a walk steps along its
        // queries, whose way the words keep.
        bool first = any(clear != 0.0);
        clear = float3(0.0);
        if (!first)
            e.dir = q.dir;
        Payload p;
        p.words = cover;
        last = trace_hit(r.scene.tlas, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, mask, RAY_TYPE_PATH, RAY_TYPES, MISS_SCATTER, path_ray(q.origin, q.dir, q.length), p);
        if (last.hit())
            mark_met(r.scene, last.instance_index());
        count_ray(r, trail);
        if (!last.hit())
        {
            float3 travel = e.dir;
            // A walk stopped at its cap arrived at its last scatter along its step.
            if (first)
                way = oct_encode_snorm16(travel);
            if (!walk_scattered(e, d, share))
                return;
            into = travel;
            scattered = true;
            continue;
        }
        Boundary b = boundary_of(last);
        if (may3(MAY3_PRIORITIES) && interior && b.triangle)
        {
            uint4* cold = path_cold(r, slot);
            Interior list = load_interior(cold);
            if (list.hides(r.scene, b.material))
            {
                // How far an exponential flight still goes doesn't depend on how far it came, so
                // the next step draws that anew, along the same direction.
                float3 n = boundary_normal(r.scene, last, b, q.dir);
                SurfaceOrigin o = { 0.0, 0.0, max_component(abs(q.origin)) };
                WalkMeet on = WalkMeet(WALK_REFLECT);
                on.origin = ray_origin(q.origin + q.dir * b.t, n, q.dir, o);
                on.dir = q.dir;
                if (!walk_met(e, d, q, b.t, on))
                    return;
                list.cross(r.scene, b.material, dot(n, q.dir) < 0.0);
                store_list(cold, list);
                scattered = false;
                // A walk stops at its cap at a scatter.
                cap++;
                continue;
            }
        }
        WalkMeet met = WalkMeet(WALK_BOUNDARY);
        if (!interior)
            met = WalkMeet(on_instance(r.scene, b.instance, owner) ? WALK_BOUNDARY : WALK_NONE);
        else if (share && b.triangle && b.material == owner && dot(boundary_normal(r.scene, last, b, q.dir), q.dir) > 0.0)
        {
            meeting.met = walk_reached(e, d, b.t, meeting.reached);
            if (!meeting.met)
            {
                walk_end(e);
                return;
            }
            meeting.scattered = scattered;
            meeting.t = b.t;
            meeting.into = into;
            meeting.unattenuated = walk_unattenuated(e, d, b.t);
            // The meeting is a step of the walk, which goes on past it.
            e.step++;
            return;
        }
        walk_met(e, d, q, b.t, met);
        return;
    }
    e.kind = all(e.throughput == 0.0) ? WALK_NONE : WALK_CAP;
}

// Runs the walk of `slot`'s path in hot words `at` that its cold words hold: a subsurface walk its
// last vertex started on hit `h`, or on the G-buffer's surface where `gbuffer`, or, `interior`,
// one through the dense medium of the interior the path lies in, from where its ray scattered. What
// the raygen runs next: a walk's way out of an interior at its cap runs its vertex here. Where the
// shader of hit `h`, the walk's last step's, runs next it `invokes` it with payload `p`.
uint run_walk(PathRoot r, uint slot, PathWords at, bool interior, inout PathTrail trail, out Traced h, out Payload p, out bool invokes)
{
    invokes = false;
    p.words = uint4(0);
    uint4* cold = path_cold(r, slot);
    uint owner;
    Walk e = load_walk(cold, r.frame, owner);
    // A subsurface walk's words hold where its first query starts, past the rounding of the
    // surface it entered; the medium starts at that surface, whose point the exit words hold from
    // the vertex that started the walk (`exit_vertex_of`), so its steps count from there.
    float3 clear = float3(0.0);
    if (!interior && e.step == 0)
    {
        float3 entry = asfloat(load_coherent(cold + cold_exit_word()).xyz);
        clear = e.origin - entry;
        e.origin = entry;
    }
    // The walk starts from the path's throughput scaled to a mean of 1, so its steps draw their
    // channel by the path's throughput times the walk's, as Cycles' walk does, and its channels
    // sum to 3 at most. From 1, a path's walks can push one channel past the hot words' halves.
    float3 path = hot_throughput(load_coherent(at + 1));
    float sum = path.x + path.y + path.z;
    e.throughput = sum > 0.0 ? path * (3.0 / sum) : float3(0.0);
    float scale = sum * (1.0 / 3.0);
    Meeting meeting;
    uint way;
    walk_traced(r, slot, at, e, clear, interior, owner, trail, h, way, meeting);
    trail.walked = true;
    uint4 w0 = load_coherent(at);
    uint4 w1 = load_coherent(at + 1);
    // At a meeting the path takes the walk's throughput where it reached the surface, which the
    // surface's draw there weighs.
    float3 throughput = scale * (meeting.met ? meeting.reached : e.throughput);
    bool capped = e.kind == WALK_CAP;
    bool reference = path_reference(r);
    if (capped && reference)
        InterlockedAdd(r.set.reference_counts[0], 1u);
    // The reference ends a path whose walk reached its cap, and so does a walk of an interior the
    // path did not enter through a surface.
    if (e.kind == WALK_NONE || (capped && (reference || (interior && load_coherent(cold + cold_entered_word()).x == NO_ENTRY))) || !carries(throughput))
    {
        end_path(at);
        return NEXT_RAY;
    }
    uint flags = w0.w & ~(HOT_RAY | HOT_SHADOW | HOT_SHADOW_FAR | HOT_CAMERA | HOT_MEDIUM | HOT_DIFFUSE | HOT_WINDOW | HOT_ANY_SIDE);
    // What the ends below store, each word packed at one site.
    uint2 carried = uint2(as_halves(throughput.xy), as_halves(float2(throughput.z, !interior || meeting.met ? halves(w1.w).y : 0.0)));
    uint payload = PAYLOAD_EXIT;
    if (!interior)
    {
        // The walk leaves through the face its last step met, whose shader resolves it for the
        // vertex there, or at its cap by `capped_exit`, with the surface it entered by, which
        // the vertex that started it left.
        store_coherent(at, uint4(asuint(e.origin), flags));
        store_coherent(at + 1, uint4(way, w1.y, carried));
        trail.chain = false;
        if (capped)
            return NEXT_EXIT;
    }
    else if (meeting.met)
    {
        // The walk met its surface, whose stage runs the vertex there from the walk's words, its
        // step's, which the hot words hold as a ray to the surface, and its throughput there, and
        // says whether the walk goes on.
        store_coherent(cold + cold_walk_word() + 3, uint4(e.rng.seed, way, e.rng.dimension, e.step));
        store_coherent(cold + cold_into_word(), uint4(asuint(meeting.into), asuint(meeting.scattered ? meeting.t : -1.0)));
        store_coherent(cold + cold_step_word(), asuint(float4(scale * meeting.unattenuated, meeting.t)));
        store_coherent(at, uint4(asuint(e.origin), flags));
        store_coherent(at + 1, uint4(way, 0, carried));
    }
    else if (e.kind == WALK_BOUNDARY)
    {
        // The walk met another surface inside, or in the reference its own: it shades as the hit
        // of a ray from the walk's last point, which the walk weighed to it.
        store_coherent(at, uint4(asuint(e.origin), flags | HOT_RAY | HOT_MEDIUM | HOT_DIFFUSE));
        store_coherent(at + 1, uint4(way, 0, carried));
        store_coherent(at + 2, uint4(load_coherent(at + 2).x, 0, 0, NO_LIGHT));
        float4 gathered = asfloat(load_coherent(at + 3));
        store_coherent(at + 3, asuint(float4(gathered.xyz, 0.0)));
        payload = PAYLOAD_WEIGHED;
    }
    else
    {
        // The way out at its cap (`capped_exit`), where the callable crosses.
        store_coherent(at, uint4(asuint(e.origin), flags));
        store_coherent(at + 1, uint4(way, 0, carried));
        Payload leave;
        leave.words = uint4(0, MEDIUM_CAPPED, 0, 0);
        call(CALL_MEDIUM, leave);
        trail.chain = true;
        return NEXT_RAY;
    }
    uint mask = interior ? MASK_OPAQUE | MASK_DIELECTRIC : MASK_OPAQUE;
    p.words = scattered_cover(r, slot, at, mask) | uint4(payload, 0, 0, 0);
    invokes = true;
    return NEXT_RAY;
}

// How many scatters a stretch of the medium around the reference's eye holds from which its paths walk
// it (`scatter_segment`).
static const float REFERENCE_WALK_DEPTHS = 5.0;

// The segment of the ray of `slot`'s path in hot words `at`, whose first word is `w0`, inside
// the interior the path lies in, `t` m on to its hit: a draw of where it scatters, by one
// channel's extinction picked uniformly and weighed by the channels' mean density, along the ray
// from the surface point its origin lies off. A ray that reaches its hit takes the share of the draw that the
// hit's transmittance leaves out; one that scatters runs its vertex here, or leaves the walk it
// starts in its cold words. What the raygen runs next, NEXT_RAY with `on` where the ray goes on to
// its hit.
// A scatter on a ray that left a layer or a scatter, in a medium dense along the ray, walks the
// medium, but outside the reference on a path that walked already. In real time one in a medium
// dense through the interior's depth walks too (`MEDIUM_WALKS_DEEP`), as where a ray crosses a
// corner of a solid: the vertex of one that doesn't takes the world cache's light. In the reference
// it goes on as a path.
//
// A walk looks for no light behind the surfaces it leaves by, so the sun would reach the medium
// around the eye by rare hits alone, each a bright dot. There the reference walks only where the
// medium is REFERENCE_WALK_DEPTHS dense along the ray, and real time nowhere the world cache's cells
// hold the medium's light (`cache_medium_resolves`), in which its paths end.
uint scatter_segment(PathRoot r, uint slot, PathWords at, uint4 w0, float t, inout PathTrail trail, out bool on)
{
    on = true;
    uint4* cold = path_cold(r, slot);
    float4 scatter = asfloat(load_coherent(cold + cold_scatter_word()));
    float3 sigma_s = scatter.xyz;
    if (!any(sigma_s > 0.0))
        return NEXT_RAY;
    float3 sigma_t = interior_sigma(cold);
    if (!path_scatters(r, sigma_t, asfloat(w0.xyz)))
        return NEXT_RAY;
    // The ray's stretch in the medium runs from the surface its origin lies off.
    uint4 w1 = load_coherent(at + 1);
    float3 dir = oct_decode_snorm16(w1.x);
    float3 offset = ray_offset(at);
    float span = length(offset + dir * t);
    uint depth = (w0.w >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK;
    bool may_walk = !from_update(r) && trail.chain && (path_reference(r) || !trail.walked) && depth < max_bounces(r);
    float walks_from = 1.0;
    if (may_walk && r.camera_medium != MATERIAL_NONE && load_interior(cold).innermost() == r.camera_medium)
    {
        if (path_reference(r))
            walks_from = REFERENCE_WALK_DEPTHS;
        else if (may(MAY_CACHE) && (r.cache_flags & CACHE_TERMINATE) != 0)
            may_walk = !cache_medium_resolves(r.cache, r.scene, asfloat(w0.xyz), sigma_t);
    }
    uint kind = MEDIUM_SCATTERS;
    if (may_walk && max_component(sigma_s) * span >= walks_from)
        kind = MEDIUM_WALKS;
    else if (may_walk && !path_reference(r))
        kind = MEDIUM_WALKS_DEEP;
    Sampler rng = path_sampler(r, slot_pixel(r, slot));
    rng.dimension = w0.w >> HOT_DIMENSION_SHIFT;
    float sampled = free_flight(sigma_t, rng);
    bool scattered = sampled < span;
    float3 throughput = hot_throughput(w1);
    if (scattered)
    {
        float3 tr = beer(sigma_t, sampled);
        float pdf = dot(sigma_t * tr, float3(1.0 / 3.0));
        throughput *= pdf > 0.0 ? sigma_s * tr / pdf : float3(0.0);
    }
    else
    {
        float p = dot(select(sigma_t > 0.0, beer(sigma_t, span), float3(1.0)), float3(1.0 / 3.0));
        throughput *= p > 0.0 ? 1.0 / p : 0.0;
    }
    uint flags = w0.w;
    // A scatter's vertex lies its distance along the ray from that surface point.
    float3 from = asfloat(w0.xyz) - (scattered ? offset : float3(0.0));
    store_coherent(at, uint4(asuint(from), hot_flags(flags, rng.dimension)));
    store_coherent(at + 1, uint4(w1.xy, as_halves(throughput.xy), as_halves(float2(throughput.z, halves(w1.w).y))));
    if (!scattered)
        return NEXT_RAY;
    on = false;
    // The callable runs the scatter's vertex, or leaves the walk the scatter starts.
    Payload p;
    p.words = uint4(asuint(sampled), kind, 0, trail.walked ? 1 : 0);
    call(CALL_MEDIUM, p);
    trail.chain = true;
    return p.words.y == MEDIUM_WALKS ? NEXT_INTERIOR : NEXT_RAY;
}

// The instance mask of what the ray of `slot`'s path, whose first hot word is `w0`, sees in front
// of its hit beside what covers it: particles for a
// view path's rays that leave a layer, a scatter or a walk's way out (`chain`) and for the first
// vertex's ray, and for every ray whose light counts the proxies of sphere and rect lights, which
// cover nothing. The camera ray sees neither.
uint path_front_mask(PathRoot r, uint slot, uint4 w0, bool view, bool chain)
{
    if ((w0.w & HOT_CAMERA) != 0)
        return 0;
    bool particles = may(MAY_PARTICLES) && view && r.set.particle_entries > 0 && (chain || context_depth(r, slot, w0.w) == 1);
    bool lights = may(MAY_LOCAL_LIGHTS) && r.set.local_lights > 0 && path_mode(r) != PATH_NEE_ONLY && (w0.w & HOT_COUNTED) != 0;
    return (particles ? MASK_PARTICLE : 0) | (lights ? MASK_LIGHT : 0);
}

static const uint SPARSE_END_STREAM = 0x68E31DA4;
static const uint SPARSE_FEED_STREAM = 0x1D8E4E27;

// Marks the view path in hot words `at` to feed the cell of the opaque vertex its ray reaches
// (`HOT_ARRIVED`), which the vertex records: a full path (`full_feeds`), of every one it reaches.
void sparse_feeds(PathWords at)
{
    uint4 now = load_coherent(at);
    store_coherent(at, uint4(now.xyz, now.w | HOT_ARRIVED));
}

// Under sparse paths, whether the view path of `pixel` in hot words `at`, which traced ray `ray`
// from words `w0` to `h` with payload `p` and cone `c`, ends at the hit in its cell's
// premultiplied light, without its shader: any path but a full one that feeds the cache
// (`full_feeds`), on its first vertex's bounce ray, at an opaque, lit triangle whose shader would
// add nothing but what the cell holds, where the ray left a diffuse lobe, its footprint outgrew the
// cell, or its lobe is rough (SPARSE_ROUGHNESS) and it long enough for the pixel's draw. Where
// neither the cell nor the CACHE_UP_LEVELS cells above it have settled the hit runs its shader, and
// the path feeds those cells (`sparse_feed`), as a full path that feeds the cache does at every
// opaque vertex; it doesn't where it leaves manifold walks to full paths (LIGHT_WALKS_APART), as it
// gathers none of their light. There the full paths that feed the cache go on where another would
// end, for their own pixel alone (`walk_alone`).
bool sparse_end(PathRoot r, uint slot, uint2 pixel, bool feedback, PathWords at, uint4 w0, PathTrail trail, Traced h, Payload p, RayDesc ray, RayCone c)
{
    bool walks = walks_for_block(r);
    if (companion_launch(r) || feedback || (full_launch(r) && !walks))
        return false;
    if (((w0.w >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK) != 1 || (w0.w & HOT_CAMERA) != 0 || trail.chain || trail.walked)
        return false;
    // The vertex weighs an interior's stretch itself.
    if (may(MAY_INTERIORS) && (w0.w & HOT_INTERIOR) != 0)
        return false;
    // An unlit surface shows its emission alone, which the hit has none of: its cell's light, or
    // a coarser cell's from its neighbors, would light it.
    Boundary b = boundary_of(h);
    if (!b.triangle || b.material == MATERIAL_NONE || (b.flags & HIT_CLASS_MASK) != CLASS_OPAQUE || (b.flags & (HIT_EMITS | HIT_UNLIT)) != 0)
        return false;
    // A card shows the material and normal its record names, which only its shader reads: the
    // record is its cluster's, whose id a hit object doesn't give the raygen on Vulkan.
    if (may2(MAY2_CARDS) && (h.record<HitData>().attributes & MESH_CARDS) != 0)
        return false;
    // A walk may spread light below the surface there, which a cell's mean doesn't show.
    if (may(MAY_WALK) && (b.flags & HIT_LOBED) != 0)
    {
        uint lobes = r.scene.materials[b.material].lobes;
        if (b.back != MATERIAL_NONE)
            lobes |= r.scene.materials[b.back].lobes;
        if ((lobes & MATERIAL_LOBE_SUBSURFACE) != 0)
            return false;
    }
    bool goes_on = walks && full_feeds(r, pixel);
    bool counts = !replays_paths(r);
    count_add(r.cache.counters + COUNT_SPARSE_CANDIDATES, !goes_on && counts);
    // The hit in render space, and its geometric normal facing the ray: 0 for a degenerate
    // triangle, never NaN. The cell takes only the normal's bucket, so the care
    // `boundary_normal` takes over scale for walks' crossings would cost here for nothing.
    float t = b.t;
    float3 position = ray.Origin + t * ray.Direction;
    float3 corners[3] = h.corners();
    float3x3 linear = h.object_to_world();
    float3 e = cross(mul(linear, corners[1] - corners[0]), mul(linear, corners[2] - corners[0]));
    float3 n = e * rsqrt(max(dot(e, e), 1e-30));
    if (dot(n, ray.Direction) > 0.0)
        n = -n;
    Sampler rng = Sampler(pixel, r.frame, r.seed ^ SPARSE_END_STREAM);
    CacheCell cell = cache_cell(r.cache, r.scene, position, n, rng.next4().xyz, true);
    if ((w0.w & HOT_DIFFUSE) == 0 && !(cone_width(c, t) > cell.size))
    {
        // The lobe spread the camera's cone, which the path keeps as a half, by twice its alpha, its
        // roughness squared. The shorter the ray, the less often it ends, however rough its lobe: a
        // fold's or a corner's reflection of itself would show the light on the rest of the cell.
        float camera = f16tof32(f32tof16(camera_cone(r.view).spread));
        float rough = sqrt(0.5 * max(c.spread - camera, 0.0));
        float ends = min(rough / SPARSE_ROUGHNESS, 1.0) * min(t / (CACHE_MIN_RAY_CELLS * cell.size), 1.0);
        if (!(rng.next() < ends))
            return false;
    }
    float3 cached;
    bool found = cache_read_premultiplied(r.cache, cell.key, cached);
    // Each coarser cell's lookup jitters across its own voxel with a draw of its own, as ORCA
    // dithers each scale's lookup anew.
    for (uint k = 1; k <= CACHE_UP_LEVELS && !found; k++)
    {
        CacheCell above;
        if (!cache_cell_up(r.cache, r.scene, cell, position, n, k, rng.next2(), above))
            break;
        found = cache_read_premultiplied(r.cache, above.key, cached);
    }
    if (goes_on)
    {
        if (found)
            walk_alone(r, slot);
        return false;
    }
    if (!found)
    {
        // A path that split by wavelength gathers light of its own wavelengths alone, which no cell
        // takes (`start_spectral`).
        if ((full_launch(r) || !walks_apart(r)) && (!path_disperses(r) || (load_coherent(path_spectral(r, slot) + 5).w & SPECTRAL_ON) == 0))
            sparse_feeds(at);
        return false;
    }
    // The linked medium's transmittance over a stretch no march weighed, which the vertex would
    // have taken.
    if (may(MAY_MEDIUM) && (p.words.x & PAYLOAD_WEIGHED) == 0)
    {
        Payload f;
        f.words = uint4(asuint(t), 0, 1, MARCH_TRANSMIT);
        call(CALL_FRONT, f);
    }
    if ((w0.w & HOT_COUNTED) != 0)
    {
        float4 gathered = asfloat(load_coherent(at + 3));
        float3 throughput = hot_throughput(load_coherent(at + 1));
        store_coherent(at + 3, asuint(float4(gathered.xyz + throughput * cached, gathered.w)));
    }
    // As the hit's shader would have.
    if (may2(MAY2_PIXEL_CHAINS) && counts)
        count_traced_pixel(r.scene, b.instance, pixel);
    count_add(r.cache.counters + COUNT_SPARSE_ENDS, counts);
    end_path(at);
    return true;
}

// Under sparse paths, feeds each cell the view path of `pixel`, whose record is `record`, recorded
// at an opaque vertex what the path gathered past that vertex, as E / pi over its albedo, now that
// it gathered `radiance` in all.
void sparse_feed(PathRoot r, uint2 pixel, uint4* record, float3 radiance)
{
    bool full = full_launch(r);
    uint4* feeds = record + (full ? FULL_FEEDS_AT : SPARSE_FEED_AT);
    uint count = full ? SPARSE_FEEDS : 1;
    for (uint i = 0; i < count; i++)
    {
        uint4 b = load_coherent(feeds + i * SPARSE_FEED_WORDS + 1);
        if ((b.w & SPARSE_FEED_SET) == 0)
            continue;
        uint4 a = load_coherent(feeds + i * SPARSE_FEED_WORDS);
        float3 weight = float3(unpack_half2x16(a.w), unpack_half(b.w & 0xffff));
        // A channel of no albedo adds 0, as an update path's does.
        float3 sample = select(weight > 0.0, (radiance - asfloat(b.xyz)) / weight, float3(0.0));
        uint2 key = a.xy;
        uint carry = b.w >> SPARSE_FEED_CARRY_SHIFT;
        if ((b.w & SPARSE_FEED_GBUFFER) != 0)
        {
            ViewConstants* v = r.view;
            float2 uv = (float2(pixel) + 0.5) / float2(v.extent);
            float3 position = render_from_view(v, view_position(v, uv, gbuffer_depth(r, pixel)));
            Sampler rng = Sampler(pixel, r.frame, r.seed ^ SPARSE_FEED_STREAM);
            CacheCell cell = cache_cell(r.cache, r.scene, position, cache_normal_decode(a.x), float3(0.5, 0.5, rng.next()), false);
            key = cell.key;
            carry = cell.carry;
        }
        // The cells above it too, as update paths add to them.
        cache_add_up(r.cache, r.scene, key, carry, r.frame, sample, unpack_rgb9e5(a.z), full && i == 0);
    }
}

// Under sparse paths, readies the view path in `slot`, whose hot words are `at`, as it starts: it
// has fed no cell yet, and a block's full path, where it `feeds`, feeds that of every opaque vertex
// it reaches.
void start_feeds(PathRoot r, uint slot, PathWords at, bool feeds)
{
    if (!sparse_paths(r))
        return;
    bool full = full_launch(r);
    uint count = full ? SPARSE_FEEDS : 1;
    for (uint i = 0; i < count; i++)
        store_coherent(sparse_feed_words(r, slot, i + 1, full) + 1, uint4(0));
    if (full && feeds)
        sparse_feeds(at);
}

// Traces the ray in hot words `at`, whose first word is `w0`, into `h`, with payload `p`, and says
// what the raygen runs next: the shader of what it met where it `invokes` it. A camera ray has no
// length where the path starts on the G-buffer's surface, which a sky pixel alone traces it on; on
// a layered tile it looks for layers up to that surface, and the path starts there where it meets
// none; through a lens it is the ray the camera sees along. Its hit is a primary one in either. The
// camera sees the hits of a view path's later rays through the smooth interfaces before them until
// their cone spreads (`seen_kind`), but past a walk, whose rays a medium's scattering turns. A
// layered tile's ray takes only layers, since the G-buffer holds the opaque surface the camera
// sees. Update paths, which start on the G-buffer's surface or at a scatter before it (`start_update`)
// and are no `VIEW`'s, have camera rays that look for none and see no particles. Every ray of a
// view's or an update path inside an interior may scatter (`path_scatters`). What the ray meets in
// front of its hit or its scatter runs in a callable first (`path_front_mask`), and so does the
// march of the linked medium's in-scatter along the way to a hit outside every interior, past the
// camera ray: through the view's froxels for a ray that left a layer, a scatter or a walk's way out
// and for one whose hit the camera sees through smooth interfaces alone, both by a draw where little
// of the medium lies along them (`inscatter_chance`); for the rest where it is long. A `PHOTON`'s
// rays see particles as a view path's do, take the medium's transmittance alone, and report no
// texture feedback.
uint trace_ray<M : IMedium, let VIEW : bool, let PHOTON : bool>(PathRoot r, uint slot, PathWords at, uint4 w0, inout PathTrail trail, out Traced h, out Payload p, out bool invokes)
{
    uint4 w1 = load_coherent(at + 1);
    // After the shadow jobs split up, group the continuing rays by medium and lobe, then
    // by the top two bits of each coordinate of the octahedral direction.
    if (VIEW && !UNIFORM_REORDER && may2(MAY2_MANIFOLDS) && may(MAY_LOCAL_LIGHTS) && (w0.w & HOT_CAMERA) == 0)
    {
        uint kind = (uint((w0.w & HOT_INTERIOR) != 0) << 2) | (uint(trail.chain) << 1) | uint((w0.w & HOT_DIFFUSE) != 0);
        uint direction = ((w1.x >> 28) & 12) | ((w1.x >> 14) & 3);
        reorder((kind << 4) | direction, 7);
    }
    uint4 w2 = load_coherent(at + 2);
    float2 cone = halves(w2.x);
    bool camera = (w0.w & HOT_CAMERA) != 0;
    uint2 pixel = slot_pixel(r, slot);
    // A camera ray reaches as far as its path's start says where the paths start on the
    // G-buffer's surface.
    float reach = asfloat(w2.z);
    bool layers = VIEW && may(MAY_LAYERS) && camera && reach > 0.0;
    // The lane keeps a ray's origin offset for the shader it reaches, which a camera ray has none of.
    if (layers)
        store_coherent(at + 2, uint4(w2.xy, 0, w2.w));
    // A thin lens's camera ray looks for the surface the camera sees itself.
    bool lens = VIEW && may_any(MAY_REFERENCE | MAY_BACKGROUND) && camera && lens_paths(r);
    bool primary = lens || layers;
    // An entry a hook draws keeps its geometry from the camera's bit, so a lens's ray looks at
    // every kind where the scene may hold one.
    uint kinds = !lens ? MASK_OPAQUE : may2(MAY2_PRODUCERS) ? MASK_OPAQUE_KINDS : MASK_CAMERA;
    uint mask = layers ? MASK_DIELECTRIC : kinds | (may(MAY_LAYERS) ? MASK_DIELECTRIC : 0);
    // What the ray sees in front of its hit it meets in its own trace, whose any-hits mark the
    // payload where it met one; the callable that takes them runs for those rays alone.
    uint front = 0;
    if (may_any(MAY_PARTICLES | MAY_LOCAL_LIGHTS))
        front = path_front_mask(r, slot, w0, VIEW || PHOTON, trail.chain);
    mask |= front;
    float t_max = camera && !lens ? reach : positive_infinity();
    // What the camera sees of an alpha-tested triangle is its coverage itself; a scattered
    // ray, and a layered tile's, which the layer guides trace alike, take the micromap's two
    // states for it.
    uint flags = lens ? RAY_FLAG_NONE : RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE;
    uint depth = context_depth(r, slot, w0.w);
    RayCone c = { cone.x, cone.y };
    uint kind = primary ? HIT_PRIMARY : VIEW && !trail.walked ? seen_kind(r.view, c) : HIT_SECONDARY;
    // The light a seen hit emits is weighed against light sampling's but where the ray's vertex
    // drew it from a delta lobe, its density 0, or went straight on through glass past the
    // dielectric depth, which light sampling serves none of.
    bool weighed = false;
    if (kind == HIT_THROUGH)
    {
        float left_pdf = asfloat(load_coherent(at + 3).w);
        weighed = left_pdf != 0.0 && !meets_no_disc(left_pdf);
    }
    // A texture-feedback pixel's hits report the footprints they read.
    bool feedback = !PHOTON && texture_feedback_drawn(pixel, r.frame);
    // A presence layer is there where the ray's draw falls below its opacity.
    PathCover cover = new_path_cover(mask, COVER_LAYERS, PRESENCE_DRAWN, cover_draw(r, pixel, depth),
        hit_context(kind, depth, c, 0.0, float2(-1.0), feedback, weighed));
    RayDesc ray = path_ray(asfloat(w0.xyz), oct_decode_snorm16(w1.x), t_max);
    // A model that mixes classes holds opaque geometry a layered tile's mask can't turn away, and
    // a lens's ray may meet surfaces the camera does not see: the search goes on past either, and
    // keeps whether the ray met something in front.
    uint met_front = 0;
    CameraSearch search = CameraSearch();
    for (;;)
    {
        p.words = path_payload(cover);
        h = trace_hit(r.scene.tlas, flags | search.flags, mask, RAY_TYPE_PATH, RAY_TYPES, MISS_SCATTER, ray, p);
        if (h.hit())
            mark_met(r.scene, h.instance_index());
        count_ray(r, trail);
        p.words.x |= met_front;
        if (!primary)
            break;
        bool back = false;
        if (h.hit())
        {
            bool seen = layer_record(h);
            if (lens)
            {
                HitData d = h.record<HitData>();
                back = h.hit_kind() == HIT_KIND_TRIANGLE_BACK_FACE && !d.has(HIT_STRAND);
                seen = camera_sees(r.scene, h.instance_index(), d.material, seen, back);
            }
            if (seen)
                break;
        }
        if (!search.next(ray, h.hit(), h.t(), back))
            break;
        met_front = p.words.x & FRONT_MET;
    }
    invokes = false;
    // The reference's view rays outside every interior fly through the linked medium.
    bool flies = VIEW && !PHOTON && path_flies(r)
        && !(may(MAY_INTERIORS) && (w0.w & HOT_INTERIOR) != 0);
    // A thin lens's camera ray writes what its pixel shows first: for a view, how far from the eye
    // it lies, and for the background layer, how deep along the view's axis.
    if (lens && h.hit())
    {
        uint4* record = path_record(r, slot);
        StoredViewLights lights = reinterpret<StoredViewLights>(load_coherent(record));
        float3 from_eye = ray.Origin + ray.Direction * h.t() - r.view.eye_render.xyz;
        lights.first_distance = from_background(r) ? -dot(r.view.view_from_world_rotation[2].xyz, from_eye) : length(from_eye);
        store_coherent(record, reinterpret<uint4>(lights));
    }
    if (may_any(MAY_PARTICLES | MAY_LOCAL_LIGHTS | MAY_MEDIUM))
    {
        bool met = may_any(MAY_PARTICLES | MAY_LOCAL_LIGHTS) && (p.words.x & FRONT_MET) != 0;
        p.words.x &= ~FRONT_MET;
        uint march = MARCH_NONE;
        if (may(MAY_MEDIUM) && !PHOTON && h.hit() && !camera && !(may(MAY_INTERIORS) && (w0.w & HOT_INTERIOR) != 0) && !flies)
        {
            if (trail.chain || (kind == HIT_THROUGH && has_froxels(r)))
            {
                // The numbers past those the march takes of the same draw.
                Sampler rng = path_sampler(r, pixel);
                rng.dimension = w0.w >> HOT_DIMENSION_SHIFT;
                if (rng.next4().z < inscatter_chance(clear_transmittance<M>(r.scene.medium, ray.Origin, ray.Direction, h.t())))
                    march = MARCH_FROXELS;
            }
            else if (h.t() >= INSCATTER_SEGMENT)
                march = MARCH_PLAIN;
        }
        // A ray tracked past an ideal surface asks which lights it meets an estimate owns, in
        // rounds of MANIFOLD_OWNED owned ones: each round but the last takes its lights' light
        // alone, the last with the rest of what the ray meets. A path that runs again keeps the
        // lights' light alone, so there the last round is one of theirs too, and the rest of what the
        // ray meets comes with none. One that can't ask leaves them.
        bool tracked = may(MAY_LOCAL_LIGHTS) && tracks_may() && met && (front & MASK_LIGHT) != 0 && asfloat(load_coherent(at + 3).w) == PDF_TRACKED;
        if (tracks_may() && tracked && !path_manifolds(r))
            leave_light(r, slot);
        else if (may(MAY_LOCAL_LIGHTS) && may2(MAY2_MANIFOLDS) && tracked)
        {
            float reach = h.hit() ? h.t() : positive_infinity();
            uint4* check = path_manifold(r, slot) + MANIFOLD_CHECK_WORD;
            float lo = 0.0;
            for (;;)
            {
                // A round goes on from the light the one before stopped at.
                uint after = lo > 0.0 ? asuint(lo) - 1 : 0;
                float hi = asfloat(walk_call(uint4(WALK_CALL_LIGHTS, asuint(reach), after, 0)).y);
                // The span the round decided, which the front's callable takes lights from.
                store_coherent(check, uint4(0, 0, asuint(lo), asuint(hi)));
                bool last = !(hi < reach);
                if (last && !replays_paths(r))
                    break;
                Payload f;
                f.words = uint4(asuint(reach), front, (VIEW ? 1 : 0) | 2, MARCH_NONE);
                call(CALL_FRONT, f);
                if (last)
                {
                    store_coherent(check, uint4(0, 0, asuint(positive_infinity()), asuint(positive_infinity())));
                    break;
                }
                lo = hi;
            }
        }
        if (met || march != MARCH_NONE)
        {
            // The callable resolves translucent hits and marches the medium independently.
            if (!UNIFORM_REORDER && VIEW && may(MAY_LOCAL_LIGHTS))
                reorder((uint(met) << 2) | march, 3);
            Payload f;
            f.words = uint4(asuint(h.hit() ? h.t() : positive_infinity()), met ? front : 0, VIEW ? 1 : 0, march);
            call(CALL_FRONT, f);
            // What covers the ray in front of its hit may leave the path no light to carry on.
            if (f.words.x == 0)
            {
                end_path(at);
                return NEXT_RAY;
            }
            if (march != MARCH_NONE)
                p.words.x |= PAYLOAD_WEIGHED;
        }
    }
    if (!PHOTON && may(MAY_SCATTERING) && (w0.w & HOT_INTERIOR) != 0)
    {
        bool on;
        uint next = scatter_segment(r, slot, at, w0, h.hit() ? h.t() : positive_infinity(), trail, on);
        if (!on)
            return next;
    }
    // To its hit, or where it escapes to the scene's `near_range`, past which the environment
    // holds the medium; where it scatters, the medium's callable runs the vertex there instead.
    if (flies)
    {
        if (fly(h.hit() ? h.t() : r.scene.near_range, !h.hit()))
        {
            trail.chain = true;
            return NEXT_RAY;
        }
        // The flight weighed the linked medium up to the hit.
        p.words.x |= PAYLOAD_WEIGHED;
    }
    // A layered camera ray that met no layer reaches the G-buffer's surface.
    if (!h.hit() && layers && isfinite(t_max))
        return NEXT_FIRST;
    // An environment that holds the medium shows it as if nothing shaded it: the reference's rays,
    // and in real time those the camera sees through smooth interfaces and those past a layer or a
    // scatter, take out what geometry blocks from where they leave, where the view has far shadows.
    // Media apply does so for camera rays.
    if (may(MAY_MEDIUM) && VIEW && !PHOTON && !h.hit() && !(may(MAY_INTERIORS) && (w0.w & HOT_INTERIOR) != 0)
        && (flies || !camera && has_froxels(r) && (trail.chain || kind == HIT_THROUGH) && r.froxels.blocked.index != IMAGE_NONE))
    {
        Payload f;
        f.words = uint4(asuint(positive_infinity()), 0, 1, MARCH_SKY);
        call(CALL_FRONT, f);
    }
    if (VIEW && !PHOTON && sparse_paths(r) && sparse_end(r, slot, pixel, feedback, at, w0, trail, h, p, ray, c))
        return NEXT_RAY;
    invokes = true;
    return NEXT_RAY;
}

// The free flight of the path's ray through the linked medium over its first `t` m, which
// `escapes` the scene there, in the medium's callable: whether it scattered, and the callable ran
// the vertex there (`linked_flight`).
bool fly(float t, bool escapes)
{
    Payload f;
    f.words = uint4(asuint(t), MEDIUM_FLIGHT, escapes ? 1 : 0, 0);
    call(CALL_MEDIUM, f);
    return f.words.z != 0;
}

// Notes what light settles at the first surface of `slot`'s path, in hot words `at` that begin with
// `w0`, where that leaves light to a network: what the path has once its shadow rays are done.
void settle_first(PathRoot r, uint slot, PathWords at, uint4 w0)
{
    if (!notes_learned(r) || ((w0.w >> HOT_DEPTH_SHIFT) & HOT_DEPTH_MASK) != 1)
        return;
    uint2 pixel = slot_pixel(r, slot);
    uint state = learned_state(r, pixel);
    if ((state & (LEARNED_KEPT | LEARNED_SETTLED)) != LEARNED_KEPT)
        return;
    store_learned_light(r, pixel, path_radiance(r, slot, at));
    add_learned_state(r, pixel, LEARNED_SETTLED);
    if (!walks_for_block(r) || learned_warms(learned_data(r)))
        return;
    // The other pixels of its block take the light of walks past here from the network too, but for what
    // the surface's reflections bring, which the end of the path adds to that of walks up to here.
    if ((state & LEARNED_SHINES) == 0)
        walk_alone(r, slot);
    else
    {
        float pre_exposure = r.view.exposure[r.view.exposure_slot].pre_exposure;
        store_block_light(r, pixel, { pre_exposure * path_walked(r, slot), 0.0 });
        start_walked(r, slot, 0);
    }
}

// Whether a view's paths run in the loop of a launch whose groups may leave some: `packs_paths` in
// `specialize.rs`.
bool packs_paths()
{
    return UNIFORM_REORDER && splits_first()
        && (may_any(MAY_LAYERS | MAY_INTERIORS | MAY_SCATTERING | MAY_DISPERSION) || may2(MAY2_MANIFOLDS));
}

// Whether the root's launch may leave paths for the next one. A group of threads runs until its
// longest path ends, so the few it is left with run on packed into full groups.
bool leaves_paths(PathRoot r) { return packs_paths() && r.launched == PATHS_LEFT; }

// The threads of a group of 64 below which it leaves its paths. Leaving more costs more than their
// idle threads do.
static const uint LEAVES_BELOW = 48;

// Whether the path in hot words `at` has work left for `run_path`, at the start of a round.
bool path_goes_on(PathWords at, uint next, PathTrail trail)
{
    return (load_coherent(at).w & (HOT_RAY | HOT_SHADOW)) != 0 || next != NEXT_RAY || trail.gathers || trail.snapshot != 0;
}

// Runs the view path in hot words `at` from `next`, NEXT_FIRST where it starts on the G-buffer's
// surface, with `trail`, where `live`: to its end, or where the launch `leaves` paths, until few of
// its group go on. Whether it goes on, and `next` and `trail` as the launch that takes it on needs
// them. Where it is not live, under UNIFORM_REORDER, the thread runs its group's loop with nothing
// to invoke.
bool run_path<M : IMedium>(PathRoot r, uint slot, PathWords at, inout uint next, inout PathTrail trail, bool live, bool leaves)
{
    // The hit of the path's ray or of a walk's last step, which the trace that met it records: a
    // hit object is never copied.
    Traced h = traced_nothing();
    for (uint round = 0;; round++)
    {
        if (packs_paths())
        {
            live = live && path_goes_on(at, next, trail);
            uint going = group_count(live);
            if (going == 0)
                break;
            if (leaves && round != 0 && going < LEAVES_BELOW)
                return live;
        }
        else if (UNIFORM_REORDER && !group_any(live))
            break;
        Payload p;
        bool invokes = false;
        uint4 w0 = uint4(0);
        ShadowWalk walk = no_shadow_walk();
        if (!UNIFORM_REORDER || live)
        {
            trail.gather();
            trail.keep(r, slot);
            w0 = load_coherent(at);
            if ((w0.w & HOT_SHADOW) != 0)
            {
                bool directional = false;
                do
                {
                    walk = trace_shadow(r, slot, at, w0.w, trail.exterior, directional);
                    count_ray(r, trail);
                    directional = next_shadow(at, directional);
                }
                while (directional);
            }
            trail.exterior = 0.0;
        }
        run_shadow_walk(r, slot, walk);
        if (!UNIFORM_REORDER || live)
        {
            settle_first(r, slot, at, w0);
            // A vertex that runs in a callable is its iteration's step, which invokes nothing.
            bool called = false;
            if (may(MAY_WALK) && next == NEXT_EXIT)
            {
                p.words = uint4(1, 0, 0, 0);
                call(CALL_EXIT, p);
                trail.take(p);
                next = NEXT_RAY;
                if (!UNIFORM_REORDER)
                    continue;
                called = true;
            }
            if (runs_first() && next == NEXT_FIRST)
            {
                // Layered tiles reach the G-buffer only where the camera ray missed every layer.
                if (!UNIFORM_REORDER && may(MAY_LAYERS) && may(MAY_LOCAL_LIGHTS))
                    reorder(0, 1);
                p.words = uint4(0);
                call(first_callable(r, slot), p);
                trail.take(p);
                trail.chain = false;
                next = may(MAY_WALK) && p.words.y == PAYLOAD_WALKS ? NEXT_WALK : NEXT_RAY;
                if (!UNIFORM_REORDER)
                    continue;
                called = true;
            }
            if (!called)
            {
                bool walked = may_any(MAY_WALK | MAY_SCATTERING) && (next == NEXT_WALK || next == NEXT_INTERIOR);
                if (walked)
                    next = run_walk(r, slot, at, may(MAY_SCATTERING) && next == NEXT_INTERIOR, trail, h, p, invokes);
                else if ((w0.w & HOT_RAY) == 0)
                {
                    if (!UNIFORM_REORDER)
                        break;
                    live = false;
                    p.words = uint4(0);
                }
                else
                    next = trace_ray<M, true, false>(r, slot, at, w0, trail, h, p, invokes);
                if (!invokes)
                {
                    if (!UNIFORM_REORDER)
                        continue;
                    h = traced_nothing();
                }
                // A hit past a walk takes it as walked, but where a walk leaves.
                if (trail.walked && (p.words.x & PAYLOAD_EXIT) == 0)
                    p.words.x |= PAYLOAD_WALKED;
                // A miss whose ray is tracked past the surfaces of solid glass is told whether an
                // estimate at the vertex before them owns its directional light, which a walk from
                // there says; where one does, the miss runs no shader.
                if (may2(MAY2_MANIFOLDS))
                {
                    if (!walked && h.miss() && manifold_miss(r, slot, at, p))
                    {
                        trail.chain = false;
                        path_sky_after_miss(r, slot, at, p.words);
                        if (!UNIFORM_REORDER)
                            continue;
                        invokes = false;
                    }
                }
            }
        }
        if (UNIFORM_REORDER && !invokes)
        {
            h = traced_nothing();
            p.words = uint4(0);
        }
        invoke_path<true>(h, INVOKE_VERTEX, p);
        if (UNIFORM_REORDER && !invokes)
            continue;
        bool hit = h.hit();
        bool layer = hit && may(MAY_LAYERS) && layer_record(h);
        if (!hit)
        {
            trail.chain = false;
            path_sky_after_miss(r, slot, at, p.words);
            continue;
        }
        // A hit shader zeroes the cover word, which a trace never leaves zero. A hit whose record
        // names no shader ran none, and its path would trace the same ray again: it ends here.
        if (p.words.x != 0)
        {
            end_path(at);
            if (!UNIFORM_REORDER)
                break;
            live = false;
            continue;
        }
        trail.take(p);
        trail.chain = layer;
        if (layer && may(MAY_INTERIORS) && may2(MAY2_THIN_DIELECTRICS))
            trail.exterior = asfloat(p.words.z);
        if (may(MAY_WALK) && p.words.y == PAYLOAD_WALKS)
            next = NEXT_WALK;
        // An interior's walk that met its surface goes on inside where the surface's draw says.
        if (may(MAY_SCATTERING) && p.words.y == PAYLOAD_GOES_ON)
            next = NEXT_INTERIOR;
        // The vertex where a walk leaves runs in its callable from the surface its hit resolved.
        if (may(MAY_WALK) && p.words.y == PAYLOAD_EXITS)
        {
            Payload e;
            e.words = uint4(0);
            call(CALL_EXIT, e);
            trail.take(e);
        }
    }
    return false;
}

// Whether `first_vertices` starts the view path of `pixel`, whose G-buffer depth is `depth`.
bool starts_first(PathRoot r, uint2 pixel, float depth)
{
    return splits_first() && depth > 0.0 && !layered(r, pixel) && runs_path(r, pixel);
}

// Whether `pixel`'s near-plane point lies in an interior that scatters light, whose froxels read the
// world cache's cells of points in a medium, and in `im` its medium.
bool eye_in_medium(PathRoot r, uint2 pixel, out InteriorMedium im)
{
    im = InteriorMedium();
    if (!may(MAY_SCATTERING) || !has_froxels(r) || !layered(r, pixel))
        return false;
    Interior near = Interior(r.layers[pixel.y * r.gbuffer.extent.x + pixel.x].near_interior);
    im = interior_medium(r.scene, near.innermost(), near.point(near.innermost()));
    return any(im.sigma_s > 0.0);
}

// Whether `pixel` starts an update path.
bool starts_update(PathRoot r, uint2 pixel)
{
    InteriorMedium im;
    return gbuffer_depth(r, pixel) != 0.0 || eye_in_medium(r, pixel, im);
}

// What a view's path records before its first vertex.
StoredViewLights new_view_lights(PathRoot r, uint2 pixel)
{
    StoredViewLights lights = { NO_LIGHT, 0.0, pcg3d(uint3(pixel, hash_combine(path_stream(r), r.frame))).x & ~FED_BITS, 0.0 };
    return lights;
}

// Whether a view's path splits by wavelength.
bool splits_wavelengths(PathRoot r)
{
    return may(MAY_DISPERSION) && path_disperses(r) && r.launch.companions != nullptr && !path_reference(r) && !path_layer_view(r)
        && (!may(MAY_DEBUG) || path_mode(r) == PATH_FULL);
}

// Starts the update path of `slot` and runs its first vertex: on its pixel's G-buffer surface, or
// where the camera ray scatters before it in the medium around the eye, which feeds the cells the
// froxels there read. False where the ray does neither.
bool start_update(PathRoot r, uint slot, uint2 pixel, inout PathTrail trail)
{
    store_coherent(path_record(r, slot) + UPDATE_CELL_AT, uint4(0));
    PathWords at = path_hot(r, slot);
    uint4* cold = path_cold(r, slot);
    InteriorMedium im;
    if (eye_in_medium(r, pixel, im))
    {
        PathStart s = pinhole_start(r.view, r.gbuffer, pixel, true);
        if (path_scatters(r, im.sigma_t, s.origin))
        {
            FroxelVolume* volume = r.froxels;
            uint2 column = min(uint2((float2(pixel) + 0.5) / froxel_spacing(r.gbuffer.extent, volume.grid.xy) + 0.5), volume.grid.xy - 1);
            float end = volume.eye[column.y * volume.grid.x + column.x].end;
            Sampler rng = path_sampler(r, pixel);
            float sampled = free_flight(im.sigma_t, rng);
            if (sampled < min(end - length(s.origin - r.view.eye_render.xyz), s.t_max))
            {
                start_path(r, slot, pixel, at, cold, 1.0, true, false);
                uint4 w0 = load_coherent(at);
                store_coherent(at, uint4(w0.xyz, hot_flags((w0.w & ~HOT_INTERIOR_HELD) | HOT_INTERIOR, rng.dimension)));
                Payload p;
                p.words = uint4(asuint(sampled), MEDIUM_SCATTERS, 0, 0);
                call(CALL_MEDIUM, p);
                trail.chain = true;
                return true;
            }
        }
        if (gbuffer_depth(r, pixel) == 0.0)
        {
            store_coherent(at, uint4(0));
            return false;
        }
    }
    start_path(r, slot, pixel, at, cold, 1.0, false, layered(r, pixel));
    trail.first(r, slot);
    return true;
}

// The raygen of the first vertices of a view's paths, or of its update paths, where a launch of
// their own runs them (`splits_first`): it leaves each path its shadow job and its next ray, where
// `view_paths` and `update_paths` take it on.
public void first_vertices(PathRoot r)
{
    uint slot = launch_index().x;
    if (slot >= r.slice_count)
        return;
    // Empties the lists that the launches after it fill (`list_path`).
    if (UNIFORM_REORDER && slot == 0 && from_view(r) && r.launch.bounce_list != nullptr)
    {
        RayList none = { 0, 1, 1, 0 };
        for (uint k = 0; k < PATH_BOUNCE_LAUNCHES; k++)
            r.launch.bounce_list[k] = none;
    }
    uint2 pixel = full_launch(r) ? start_full_pixel(r, slot) : slot_pixel(r, slot);
    PathTrail trail = {};
    if (from_update(r))
    {
        // `update_paths` runs the gather, once it has recorded the vertex.
        if (starts_update(r, pixel) && start_update(r, slot, pixel, trail) && trail.gathers)
            store_coherent(path_record(r, slot) + UPDATE_CELL_AT, uint4(0, 0, 0, 1));
        return;
    }
    if (!launch_runs(r, pixel) || !starts_first(r, pixel, gbuffer_depth(r, pixel)))
        return;
    store_coherent(path_record(r, slot), reinterpret<uint4>(new_view_lights(r, pixel)));
    start_path(r, slot, pixel, path_hot(r, slot), path_cold(r, slot), 1.0 / r.pixel_fraction, false, false, splits_wavelengths(r));
    start_feeds(r, slot, path_hot(r, slot), full_feeds(r, pixel));
    trail.first(r, slot);
    trail.gather();
}

// The slots of the paths that go on past bounce `bounce`, or that a launch leaves (0), which it lists
// (`list_path`) and the launches after it read, while they list those that go on past them.
uint* bounce_slots(PathRoot r, uint bounce)
{
    return (uint*)(r.launch.bounce_list + PATH_BOUNCE_LAUNCHES) + (bounce & 1) * r.slice_count;
}

// Lists the path of `slot`, where it `goes_on`, as one that goes on past bounce `bounce`, or that
// the launch leaves (0). Every lane of the wave takes part.
void list_path(PathRoot r, uint bounce, uint slot, bool goes_on)
{
    RayList* list = r.launch.bounce_list + bounce;
    uint end;
    uint place = wave_append(list, goes_on, end);
    if (goes_on)
        bounce_slots(r, bounce)[place] = slot;
    if (WaveIsFirstLane() && end != 0)
        InterlockedMax(list.groups_x, end);
}

// The slot of the path this thread of a launch over those that go on past bounce `bounce` takes,
// and runs as from here on. False where it takes none.
bool listed_slot(PathRoot r, uint bounce, out uint slot)
{
    slot = 0;
    if (!launch_inside())
        return false;
    slot = bounce_slots(r, bounce)[launch_index().x];
    launch_as(uint3(slot, 0, 0));
    return true;
}

// The slot of the path this thread takes through the root's bounce: its own in the first, and one
// that went on past the bounce before in the others. False where it takes none.
bool bounce_slot(PathRoot r, out uint slot)
{
    if (r.launched > 0)
        return listed_slot(r, r.launched - 1, slot);
    slot = launch_index().x;
    return slot < r.slice_count;
}

// The first of the launches over a bounce of a view's paths, after `first_vertices` or the bounce
// before: the raygen that traces each path's shadow job and its ray, and keeps what the ray hit.
public void trace_bounces<M : IMedium>(PathRoot r)
{
    uint slot;
    if (!bounce_slot(r, slot))
        return;
    bool starts = true;
    if (r.launched == 0)
    {
        uint2 pixel = slot_pixel(r, slot);
        starts = launch_runs(r, pixel) && starts_first(r, pixel, gbuffer_depth(r, pixel));
    }
    Traced h = traced_nothing();
    Payload p;
    p.words = uint4(0);
    if (starts)
    {
        PathWords at = path_hot(r, slot);
        uint4 w0 = load_coherent(at);
        if ((w0.w & HOT_SHADOW) != 0)
        {
            bool directional = false;
            do
            {
                trace_shadow(r, slot, at, w0.w, 0.0, directional);
                directional = next_shadow(at, directional);
            }
            while (directional);
        }
        settle_first(r, slot, at, w0);
        if ((w0.w & HOT_RAY) == 0)
            end_path(at);
        else
        {
            PathTrail trail = {};
            bool invokes;
            trace_ray<M, true, false>(r, slot, at, w0, trail, h, p, invokes);
            if (!invokes)
                h = traced_nothing();
        }
    }
    uint4* bounce = path_bounce(r, slot);
    KeptTraced kept = keep_traced(h);
    bounce[0] = kept.w0;
    bounce[1] = kept.w1;
    bounce[2] = p.words;
}

// The hit `trace_bounces` kept of the path of `slot`, and its payload.
Traced kept_bounce(PathRoot r, uint slot, out Payload p)
{
    uint4* bounce = path_bounce(r, slot);
    KeptTraced kept = { bounce[0], bounce[1] };
    p.words = bounce[2];
    return kept_traced(r.scene.tlas, hot_ray(path_hot(r, slot)), kept);
}

// The second: the raygen that runs each ray's miss, and of its hit's vertex what ends the path
// there, by stages without MAY_GO_ON. It lists the paths that go on.
public void end_bounces(PathRoot r)
{
    uint slot;
    Traced h = traced_nothing();
    Payload p;
    p.words = uint4(0);
    if (bounce_slot(r, slot))
        h = kept_bounce(r, slot, p);
    if (!group_any(!h.empty()))
        return;
    invoke_path<true>(h, INVOKE_VERTEX, p);
    PathWords at = path_hot(r, slot);
    bool goes_on = false;
    if (h.miss())
        path_sky_after_miss(r, slot, at, p.words);
    else if (h.hit())
    {
        // As in `run_path`, a hit that ran no shader ends its path.
        if (p.words.x != 0)
            end_path(at);
        else
            goes_on = p.words.y == PAYLOAD_GOES_PAST;
    }
    list_path(r, r.launched, slot, goes_on);
}

// The last: the raygen that runs the whole vertex of each listed path's hit, and leaves the path
// its shadow job and its next ray.
public void run_bounces(PathRoot r)
{
    uint slot;
    bool own = listed_slot(r, r.launched, slot);
    Traced h = traced_nothing();
    Payload p;
    p.words = uint4(0);
    if (own)
    {
        h = kept_bounce(r, slot, p);
        // Its vertex reported its texture feedback in `end_bounces`.
        p.words = without_feedback(p.words);
    }
    invoke_path<true>(h, INVOKE_PAST, p);
    if (!own)
        return;
    PathTrail trail = {};
    trail.take(p);
    trail.gather();
}

// Lists `pixel`, whose path left a light it can't ask about, for its path to run again
// (LIGHT_REPLAYS).
void list_replay(PathRoot r, uint2 pixel)
{
    ReplayList* list = r.launch.replays;
    uint at;
    InterlockedAdd(list.count, 1u, at);
    list.pixels[at] = pixel.x | (pixel.y << 16);
    InterlockedMax(list.extents[at / list.slots].groups_x, at % list.slots + 1);
}

// Adds `light`, which the path of `pixel` took as it ran again, to what the view's launch wrote: the
// first pass's to the texel, and that of the pass the frosted-glass term blurs (`blurred`) to the
// layer memory's luminance.
void add_replay(PathRoot r, uint2 pixel, float3 light, bool second, bool blurred)
{
    if (!second)
        add_radiance(r, pixel, light);
    if (frost_pass(r) && blurred)
        *layer_background(r, pixel) += guide_luminance(light);
}

// A pixel and its companions enter the same inlined path loop. Only the pixel starts at the
// camera, runs a frost pass or writes the view's outputs. A path that runs again does all the first
// did but write them (`add_replay`). Where a launch leaves paths for another (`leaves_paths`), the
// one that ends a path does all that comes after it.
public void view_paths<M : IMedium>(PathRoot r)
{
    uint slot = launch_index().x;
    bool companion = companion_launch(r);
    CompanionList* list = r.launch.companions;
    bool replays = replays_paths(r);
    bool own = companion || replays ? launch_inside() : slot < r.slice_count;
    bool leaves = leaves_paths(r);
    bool resumes = packs_paths() && r.launched == PATHS_RESUMED;
    if (resumes)
        own = listed_slot(r, 0, slot);
    uint item = r.slice_base + slot;
    bool full = own && !companion && full_slots(r);
    uint2 pixel = full ? start_full_pixel(r, slot) : item_pixel(r, item);
    if (!companion && !replays)
        own = own && launch_runs(r, pixel);
    // Under UNIFORM_REORDER a thread past the slice, or on a pixel of another launch, runs its
    // group's loops with no path of its own, where it would return.
    if (!own && !UNIFORM_REORDER)
        return;
    bool primary = own && !companion;
    PathWords at = path_hot(r, slot);
    if (companion && own)
    {
        // The last nonempty slice gives the exact end even if a rejected reservation advanced count.
        if (slot == 0)
            list.resolve = list_dispatch(r.slice_base + launch_size().x);
        start_companion(r, slot, at, list.entries[item].y);
    }
    // A debug view of the first vertex alone runs no path; its callable writes the pixel.
    if (may(MAY_DEBUG) && !companion && first_vertex_mode(r))
    {
        if (own)
        {
            Payload p;
            p.words = uint4(0);
            call(CALL_FIRST_VIEW, p);
            if (full && walks_for_block(r))
                store_block_light(r, pixel, BlockLight());
        }
        return;
    }
    ViewConstants* v = r.view;
    uint4* record = path_record(r, slot);
    StoredViewLights lights = new_view_lights(r, pixel);
    float3 radiance = float3(0.0);
    BlockLight kept = BlockLight();
    bool left = false;
    bool shows_light = true;
    // A thin lens's camera ray is traced from a point of the lens in every pixel: its hit writes the
    // record's distance and takes the view's share of pixels on from there.
    bool lens = thin_lens(r);
    bool layers = primary && !lens && layered(r, pixel);
    float depth = 0.0;
    if (primary && !lens)
        depth = gbuffer_depth(r, pixel);
    bool surface = !lens && depth > 0.0;
    bool started = primary && !replays && starts_first(r, pixel, depth);
    if (primary && !started && !resumes)
        store_coherent(record, reinterpret<uint4>(lights));
    bool carried = false;
    bool goes_on = false;
    uint rays = 0;
    // A surface's path runs on the view's share of pixels; the sky shows in all.
    bool everywhere = lens || depth == 0.0;
    bool runs = own && (companion || everywhere || runs_path(r, pixel));
    // The second path starts at the G-buffer's surface behind the pixel's layers. The layer memory
    // keeps its luminance, which the frosted-glass term blurs.
    bool two = !companion && runs && frosted_twice(r, pixel, surface);
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    float3 walked = float3(0.0);
    uint index = pixel.y * r.gbuffer.extent.x + pixel.x;
    if (primary && path_layer_view(r))
        store_coherent(path_debug(r, slot), uint4(0));
    // A real-time view's path splits by wavelength at its first ideal refraction by a dispersive
    // layer (`PathSpectral.splits`): each companion that lives past it runs in a launch of its own
    // after the view's paths, from the hero's snapshot there, and adds to the pixel's texel in
    // the compute resolve. The light feedback, the first distance and the layer view follow the
    // hero's path. A thin lens's background layer and the debug views do not split.
    bool splits = splits_wavelengths(r);
    for (uint pass = 0; pass < 2; pass++)
    {
        bool second = pass == 1;
        if (second && (!frost_pass(r) || !group_any(two)))
            break;
        // A thread without a second path still reaches its group's invokes.
        bool live = second ? two : runs;
        if (UNIFORM_REORDER || live)
        {
            bool starts_inside = false;
            uint next = surface && (second || !layers && !started) ? NEXT_FIRST : NEXT_RAY;
            PathTrail trail = {};
            if (resumes && !second)
            {
                if (live)
                    trail = PathTrail.load(r, slot, next, starts_inside);
            }
            else if (!companion && (!UNIFORM_REORDER || live) && (second || !started))
            {
                starts_inside = start_path(r, slot, pixel, at, path_cold(r, slot), surface && !second ? 1.0 / r.pixel_fraction : 1.0, layers && !second, second, splits && !second);
                if (lens)
                {
                    Sampler rng = path_sampler(r, pixel);
                    // A pinhole's ray starts at the near plane, as the G-buffer's surfaces do.
                    float from = r.aperture_radius > 0.0 ? 0.0 : v.clip_from_view[2][3];
                    PathStart s = lens_start(r, pixel, r.aperture_radius, r.focus_distance, from, rng);
                    lens_ray(at, s, rng.dimension, true);
                    starts_inside = may(MAY_INTERIORS) && (load_coherent(at).w & HOT_INTERIOR) != 0;
                }
                start_feeds(r, slot, at, !second && full_feeds(r, pixel));
            }
            if (run_path<M>(r, slot, at, next, trail, live, leaves && !second))
            {
                trail.store(r, slot, next, starts_inside);
                goes_on = true;
                live = false;
                own = false;
                two = false;
            }
            rays = trail.rays;
            if (!UNIFORM_REORDER || live)
            {
                // A path that `packs_paths` ends on its first surface, with no ray left to trace, has
                // yet to settle.
                if (packs_paths() && !second)
                    settle_first(r, slot, at, load_coherent(at));
                radiance = path_radiance(r, slot, at);
                walked = pre_exposure * path_walked(r, slot);
                if (!second && notes_learned(r) && (learned_state(r, pixel) & LEARNED_SETTLED) != 0 && learned_whole(r, pixel))
                {
                    // The light past the first surface, which teaches the network and, once that
                    // answers for the pixel, stays out of its texel.
                    float3 past = radiance - load_learned_light(r, pixel);
                    bool warms = learned_warms(learned_data(r));
                    if ((learned_state(r, pixel) & LEARNED_SHINES) != 0)
                    {
                        float3 matte = load_learned_matte(r, pixel);
                        past *= matte;
                        if (walks_for_block(r) && !warms)
                            walked = block_light(r, pixel).light + (1.0 - matte) * walked;
                    }
                    store_learned_light(r, pixel, past);
                    add_learned_state(r, pixel, LEARNED_LIT);
                    if (!warms)
                        radiance -= past;
                }
                left = left || left_light(r, slot);
                if (!companion && !second)
                {
                    if (sparse_paths(r) && !replays)
                        sparse_feed(r, pixel, record, asfloat(load_coherent(at + 3).xyz));
                    carried = starts_inside;
                    lights = reinterpret<StoredViewLights>(load_coherent(record));
                }
            }
        }
        if (companion)
        {
            if (own)
                *companion_own(list, list.entries[item].y) = uint4(asuint(apply_hdr_ceiling(pre_exposure * radiance)), pack_signed9e5(apply_hdr_ceiling(walked), 0.5));
            return;
        }
        if (replays)
        {
            if (live)
                add_replay(r, pixel, walked, second, second == two);
            continue;
        }
        if (second)
        {
            if (two)
            {
                *layer_background(r, pixel) = guide_luminance(pre_exposure * radiance);
                kept.background = guide_luminance(walked);
            }
            break;
        }
        if (!own)
            continue;
        float2 uv = (float2(pixel) + 0.5) / float2(v.extent);
        // The layer a layered pixel's camera ray met first, as far from the eye as the record says.
        float layer_distance = layers ? lights.first_distance : 0.0;
        float first_distance = lens || layer_distance > 0.0 ? lights.first_distance : surface ? length(view_position(v, uv, depth)) : 0.0;
        // Where the camera segment through the linked medium ends, for the media's apply: at the
        // layer the pixel shows, at its G-buffer surface or the sky (0), or nowhere where the path
        // carries it through an interior. A lens's camera ray wrote the layer it met first
        // (`first_layer`).
        if (layers)
            r.layers[index].medium_end = carried ? -1.0 : layer_distance;
        else if (lens && carried)
            r.layers[index].medium_end = -1.0;
        // The reference's RGBA32F target takes every sample as it is, so a NaN or one past the
        // ceiling shows in the image.
        bool exact = path_reference(r);
        // One draw of what geometry blocks of the sky's light (`sky_blocked`) can be over the light
        // a channel of the environment brought; the reference's mean takes such draws as they are.
        float3 lit = pre_exposure * (exact ? radiance : max(radiance, 0.0));
        kept = { walked, guide_luminance(walked) };
        float4 texel = float4(exact ? lit : apply_hdr_ceiling(lit), first_distance > 0.0 ? 1.0 : 0.0);
        if (may(MAY_DEBUG) && path_mode(r) == PATH_RAYS)
        {
            texel.xyz = float3(float(rays), all(isfinite(radiance)) ? 0.0 : 1.0, 0.0);
            kept.light = float3(0.0);
            shows_light = false;
        }
        else if (path_layer_view(r))
        {
            // A pixel whose first vertex was a layer shows the layer's shares and the layers the
            // path met.
            uint4 d = load_coherent(path_debug(r, slot));
            if (d.w != 0)
            {
                float2 own = asfloat(d.xy);
                uint layers = may(MAY_LAYERS) ? met_layers(path_cold(r, slot)) : 0;
                texel = float4(own / max(own.x + own.y, 1e-6), float(layers) / float(max(r.dielectric_depth, 1u)), 1.0);
                kept.light = float3(0.0);
                shows_light = false;
            }
        }
        r.radiance.store(pixel, exact ? texel : float4(quantize_half(texel.rgb, 0.5), texel.a));
        r.feedback.store(pixel, uint2(lights.feedback, fed_word(first_distance, lights.state)));
        if ((r.light_flags & LIGHT_FEEDBACK_COUNT) != 0 && lights.feedback != NO_LIGHT)
            count_feedback(r.set, lights.feedback);
        if (frost_pass(r) && !two)
            *layer_background(r, pixel) = guide_luminance(pre_exposure * radiance);
    }
    if (leaves)
        list_path(r, 0, slot, goes_on);
    if (full && !goes_on && walks_for_block(r))
        store_block_light(r, pixel, kept);
    if (tracks_may() && left && shows_light)
        list_replay(r, pixel);
}

// The raygen of a view's background layer: on a pixel its mask marks, the path of a thin lens's
// camera ray past the mask's depth, at the view path's settings but its mode and its share of
// pixels; its texel the pre-exposed radiance and the reverse-Z depth of its first hit, or past
// a miss the sky the camera sees, at depth 0. A pixel the mask leaves out writes (0, 0, 0, -1).
public void background_paths<E : IEnvironment, M : IMedium>(PathRoot r)
{
    uint slot = launch_index().x;
    uint2 extent = r.gbuffer.extent;
    // Under UNIFORM_REORDER a thread with no path runs its group's loop, where it would return.
    bool own = true;
    if (slot >= r.slice_count || r.slice_base + slot >= extent.x * extent.y)
    {
        if (!UNIFORM_REORDER)
            return;
        own = false;
    }
    uint2 pixel = slot_pixel(r, slot);
    PathWords at = path_hot(r, slot);
    uint4* record = path_record(r, slot);
    // Read only where `own`, which Slang's flow analysis doesn't follow.
    PathStart s = {};
    if (own)
    {
        Sampler rng = path_sampler(r, pixel);
        if (background_path_start(r, pixel, rng, s))
        {
            store_coherent(record, reinterpret<uint4>(new_view_lights(r, pixel)));
            start_path(r, slot, pixel, at, path_cold(r, slot), 1.0, false, false);
            lens_ray(at, s, rng.dimension, false);
        }
        else
        {
            if (!UNIFORM_REORDER)
                return;
            own = false;
        }
    }
    uint next = NEXT_RAY;
    PathTrail trail = {};
    run_path<M>(r, slot, at, next, trail, own, false);
    if (!own)
        return;
    float3 radiance = path_radiance(r, slot, at);
    float depth = reinterpret<StoredViewLights>(load_coherent(record)).first_distance;
    ViewConstants* v = r.view;
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    float near = v.clip_from_view[2][3];
    float4 texel;
    if (!(depth > 0.0))
        texel = float4(apply_hdr_ceiling(pre_exposure * sky_radiance<E, M>(r.set, v.eye_render.xyz, s.dir, sky_jitter(r, pixel))), 0.0);
    else
        texel = float4(apply_hdr_ceiling(pre_exposure * radiance), near / depth);
    r.dof_background.store(pixel, float4(quantize_half(texel.rgb, 0.5), texel.a));
}

// Counts a photon's hit on PTLAS instance `instance` where that may be in the light's way otherwise than
// when photons last ran, while every light and caster rests: a copy that is new, has moved, or is
// posed or skinned, and a producer without casters, whose surfaces no print holds, that was built or
// moved.
void watch_mover(PathRoot r, uint instance)
{
    if (maps_photons(r.caustics))
        return;
    SceneRoot* s = r.scene;
    bool moves = false;
    uint copy, entry;
    if (hit_copy(s, instance, copy))
    {
        uint slot = copy_slot(copy);
        moves = uint(s.slot_state[slot].stable_frames) <= MOVER_FRAMES + CAUSTIC_PAUSE_MOST || copy_posed(s, copy, false)
            || (s.copies[slot].flags & INSTANCE_SKINNED) != 0;
    }
    else if (hit_producer(s, instance, entry))
        moves = s.producer_state[entry].stable_frames <= CAUSTIC_PAUSE_MOST
            && r.caustics.source.entries[s.producers[entry].emissive].count == 0;
    if (moves)
        count_moved(r.caustics);
}

// Traces the ray of `slot`'s photon toward its light from its hot words `at`, where its start left
// it in the shadow job's words: it ends at every surface it commits and at every dielectric
// (SHADOW_PHOTON). What its candidates and the medium proxies with a volume it passed let through
// becomes the photon's throughput, and the job's flags go. False where none reaches the light.
bool photon_light_reaches(PathRoot r, PathWords at)
{
    uint4 w4 = load_coherent(at + 4);
    uint4 w5 = load_coherent(at + 5);
    // A photon of a light surfaces cast no shadow from meets the medium proxies alone.
    uint mask = may2(MAY2_UNSHADOWED_LIGHTS) && w5.w == PHOTON_UNSHADOWED ? MASK_MEDIUM : SHADOW_MASK;
    RayDesc ray = path_ray(asfloat(w4.xyz), asfloat(w5.xyz), asfloat(w4.w));
    ShadowCover cover = shadow_cover(SHADOW_PHOTON, mask, 0, false);
    cover.product = float3(1.0);
    Payload p;
    p.words = cover.words();
    if (!may(MAY_PROXIES) && mask == MASK_MEDIUM)
        p.words.w |= SHADOW_MISSED;
    else
        watch_mover(r, trace_visibility(r, mask, ray, p));
    if ((p.words.w & SHADOW_MISSED) == 0)
        return false;
    float3 passed = asfloat(p.words.xyz);
    if (may(MAY_PROXIES) && ShadowCover.of_words(p.words).has(SHADOW_VOLUME) && any(passed > 0.0))
        passed *= march_proxies(ray);
    uint4 w0 = load_coherent(at);
    uint4 w1 = load_coherent(at + 1);
    store_coherent(at, uint4(w0.xyz, w0.w & ~(HOT_SHADOW | HOT_SHADOW_FAR)));
    store_coherent(at + 1, uint4(w1.xy, as_halves(passed.xy), as_halves(float2(passed.z, 0.0))));
    return carries(passed);
}

// Starts the walk that asks whether an estimate at the vertex where `slot`'s photon in hot words
// `at` deposits owns its light, which it brought from its light across the surfaces of solid glass
// it tracked (`photon_track`): from there toward the light, crossing the photon's surfaces back
// with its slopes in reverse, beside what its deposit left (`leave_deposit`), whose through word
// holds the chain it checks, the direction the photon came from and the surfaces it tracked, at
// least one. The depth of the walk's rays.
uint start_photon_check(PathRoot r, uint slot, PathWords at)
{
    uint4* words = path_manifold(r, slot);
    uint4* track = words + MANIFOLD_TRACK_WORD;
    uint crossed = load_coherent(words + MANIFOLD_THROUGH_WORD).w;
    uint4 slopes = load_coherent(track + 3);
    uint4 reversed = uint4(0);
    for (uint k = 0; k < crossed; k++)
        reversed = with_lane(reversed, k, lane(slopes, crossed - 1 - k));
    store_coherent(words + WALK_TARGET, uint4(load_coherent(track).xyz, 0));
    store_coherent(words + WALK_SLOPES, reversed);
    return context_depth(r, slot, load_coherent(at).w) + 1;
}

// The froxel source: each thread walks, a launch's width apart, the froxels' jobs whose light comes
// through the surfaces of solid glass (`froxel_sample_rays`, `froxel_retrace`) from its froxel's
// sample point,
// in the interiors around it, as a job at a point in a medium walks, and writes the job's result:
// what the chain lets through times its density, and for a sphere, point or rect light what the
// light emits along the chain's last leg, with the optical depth of the medium along its first
// leg, which a shadowed light's job keeps apart for the froxels' distance in the column's interior
// and a winner's takes in; and the direction it leaves along. A job no walk reaches is dark.
public void path_froxel_walks(PathRoot r)
{
    uint slot = launch_index().x;
    FroxelRoot* f = (FroxelRoot*)r.source_data;
    uint count = f.walks.list.count;
    // Under UNIFORM_REORDER a thread past the jobs, or past the launch, reaches its group's walks
    // with nothing to invoke.
    bool inside = launch_inside();
    for (uint n = slot; group_any(inside && n < count); n += launch_size().x)
    {
        bool live = inside && n < count;
        uint i = 0;
        if (live)
            i = f.walks.jobs[n];
        froxel_walk_job(r, slot, f, live, i);
    }
}

// Whether froxel job `job` traces toward a point drawn on its light rather than a direction.
bool froxel_job_point(RayJob job)
{
    return may(MAY_LOCAL_LIGHTS) && !job.has(JOB_RECALL) && job.extra != 0;
}

// Walks froxel job `i` in `slot` (`path_froxel_walks`) where `live`. Every thread of the group
// reaches the one reorder, a thread with no job with nothing to invoke. Only `i` is held across
// it: the job and its interiors are read again past it, and the straight way's result is the
// bent word's, which only a chain that took light changes.
void froxel_walk_job(PathRoot r, uint slot, FroxelRoot* f, bool live, uint i)
{
    uint4* words = path_manifold(r, slot);
    Payload e;
    e.words = uint4(0);
    Traced h = traced_nothing();
    if (live)
    {
        RayJob job = f.trace.jobs[i];
        float3 dir = job.direction();
        FroxelRays rays = f.rays[job.user()];
        Interior around = froxel_around(f.around, job.user());
        bool point = froxel_job_point(job);
        // A winner's ray stops short of the point drawn on its light by a part in 10^4.
        float3 target = point ? job.origin + dir * (job.t_max / (1.0 - 1e-4)) : dir;
        PathWords at = path_hot(r, slot);
        store_coherent(at, uint4(0));
        store_coherent(at + 2, uint4(0));
        store_coherent(at + 4, uint4(asuint(job.origin), 0));
        store_coherent(at + 5, uint4(asuint(target), 0));
        bool inside = around.count > 0;
        if (inside)
            store_list(words + MANIFOLD_LIST_WORD, around);
        uint source = (inside ? MANIFOLD_LIST_JOB : MANIFOLD_LIST_NONE) | (point ? job.extra << MANIFOLD_LIGHT_SHIFT : 0);
        store_coherent(words + MANIFOLD_FROM_WORD, uint4(asuint(job.origin), source));
        store_coherent(words + WALK_DIR, uint4(0));
        // A job whose seeds look for its light's chains where its ray met no solid glass has its
        // straight way's result from the thin tracer or the full handling: that way's light
        // starts the chains' sum, as the walk's would, and stands for their first legs as one of
        // them, with no leg in the froxel's interior, which a straight way leaving it meets solid
        // glass on.
        float3 straight = float3(0.0);
        ShadowResult traced = f.trace.results[i];
        bool own = traced.status() == SHADOW_WALKS;
        bool recalls = job.has(JOB_RECALL) && !own;
        bool seeds_only = (job.has(JOB_SEEDS) || recalls) && !own;
        if (seeds_only)
        {
            float3 depth;
            float3 t = thin_outcome(r.scene, job.t_max, traced, around, depth);
            if (traced.full())
            {
                ShadowFull full = f.trace.full[i];
                t = full.transmittance;
                depth = full.depth;
            }
            if (any(t > 0.0))
                straight = t * exp(-depth) * (point ? rays.radiance() : float3(1.0));
        }
        float chance = rays.seeding();
        store_coherent(words + FROXEL_SEED_WORD, uint4(asuint(chance > 0.0 ? 1.0 / chance : 0.0), asuint(float(rays.walk_weight())), asuint(rays.reads_cells() ? 1.0 : 0.0), 0));
        store_coherent(words + MANIFOLD_BENT_WORD, asuint(float4(straight, 0.0)));
        store_coherent(words + MANIFOLD_BENT_WORD + 1, asuint(float4(dir, luminance_rec2020(straight))));
        store_coherent(words + FROXEL_CHAIN_WORD, uint4(NO_CHAIN, 0, 0, 0));
        if (recalls)
            store_coherent(words + MANIFOLD_THROUGH_WORD, uint4(asuint(oct_decode_snorm16(job.extra)), 0));
        e.words = uint4(WALK_CALL_ESTIMATE, shadow_cover(SHADOW_PATH, SHADOW_MASK, SHADOW_JOB_DEPTH, false).word, (point ? ESTIMATE_POINT : 0) | (seeds_only ? ESTIMATE_SEEDS : 0) | (recalls ? ESTIMATE_RECALL : 0) | (recalls && job.has(JOB_RECALL_SEEDED) ? ESTIMATE_RECALL_SEEDED : 0), 0);
        h = traced_miss(MISS_WALK, path_ray(job.origin, dir, 0.0));
    }
    reorder_invoke(h, e);
    if (!live)
        return;
    words = path_manifold(r, slot);
    float4 bent = asfloat(load_coherent(words + MANIFOLD_BENT_WORD));
    float4 start = asfloat(load_coherent(words + MANIFOLD_BENT_WORD + 1));
    uint4 chain = load_coherent(words + FROXEL_CHAIN_WORD);
    ShadowFull full = { bent.xyz, 0, float3(0.0), chain.x };
    float3 arrival = start.xyz;
    if (e.words.x != 0)
    {
        float4 through = asfloat(load_coherent(words + MANIFOLD_THROUGH_WORD));
        full.transmittance = through.xyz * through.w;
        RayJob job = f.trace.jobs[i];
        if (!froxel_job_point(job))
        {
            uint inner = froxel_around(f.around, job.user()).innermost();
            float3 sigma = interior_medium(r.scene, inner).sigma_t;
            full.depth = select(sigma > 0.0, sigma * asfloat(load_coherent(words + WALK_POINT).w), float3(0.0));
        }
        arrival = asfloat(load_coherent(words + MANIFOLD_BEND_WORD).xyz);
    }
    full.arrival = oct_encode_snorm16(arrival);
    f.trace.results[i] = ShadowResult(float3(0.0), chain.y != 0 ? SHADOW_WALKED_SEEDS_LIT : SHADOW_WALKED);
    f.trace.full[i] = full;
}

// The raygen of the frame's caustic photons: `slot`'s photon from its start (`path_photon_start`),
// its ray toward its light, then its first vertex, which its first ray reaches on the caster as the
// light's own ray would, and each vertex past it, whose shader runs it adjoint. Where a vertex
// leaves a deposit, the deposit's callable takes it, unless next-event estimation takes the
// photon's light there across the surfaces of solid glass it crossed. A photon that met nothing is gone. One
// that deposited where the view read counts toward its caster cluster's aim cell.
public void photon_paths(PathRoot r)
{
    uint slot = launch_index().x;
    // Under UNIFORM_REORDER a thread with no photon reaches its group's reorder points with
    // nothing to invoke, where it would return, and so does one whose photon ended (`live`).
    bool own = true;
    if (slot >= r.slice_count)
    {
        if (!UNIFORM_REORDER)
            return;
        own = false;
    }
    Payload start;
    start.words = uint4(0);
    if (own)
        call(CALL_PHOTON_START, start);
    PathWords at = path_hot(r, slot);
    if (own && (start.words.x == 0 || !photon_light_reaches(r, at)))
    {
        if (!UNIFORM_REORDER)
            return;
        own = false;
    }
    bool live = own;
    PathTrail trail = {};
    Traced h;
    {
        Payload p;
        if (live)
        {
            uint4 w0 = load_coherent(at);
            uint4 w1 = load_coherent(at + 1);
            RayCone cone = { 0.0, 0.0 };
            uint mask = MASK_OPAQUE | (may(MAY_LAYERS) ? MASK_DIELECTRIC : 0);
            p.words = path_payload(new_path_cover(mask, COVER_ALPHA, PRESENCE_NONE, 0, hit_context(HIT_SECONDARY, 0, cone, 0.0)));
            // What the light sees of an alpha-tested caster is its coverage itself.
            h = trace_hit(r.scene.tlas, RAY_FLAG_NONE, mask, RAY_TYPE_PATH, RAY_TYPES, MISS_SCATTER, path_ray(asfloat(w0.xyz), oct_decode_snorm16(w1.x), asfloat(start.words.y)), p);
            if (h.hit())
                mark_met(r.scene, h.instance_index());
            if (!h.hit() || (may2(MAY2_SPLATS) && h.record<HitData>().class_id() == CLASS_SPLAT))
            {
                if (!UNIFORM_REORDER)
                    return;
                live = false;
                h = traced_nothing();
            }
        }
        else
        {
            h = traced_nothing();
            p.words = uint4(0);
        }
        if (live)
            watch_mover(r, h.instance_index());
        invoke_path<true>(h, INVOKE_VERTEX, p);
        if (live)
        {
            if (p.words.x != 0)
            {
                if (!UNIFORM_REORDER)
                    return;
                live = false;
            }
            trail.chain = may(MAY_LAYERS) && layer_record(h);
        }
    }
    // Whether an estimate owned a deposit of the photon (1) and whether it left one no estimate
    // owned (2): a photon deposits at each vertex its diffuse lobes reach, and only one whose every
    // deposit an estimate owned leaves its cluster's photons started.
    uint deposits = 0;
    // The luminance of the flux it brought where the view reads.
    float brought = 0.0;
    for (;;)
    {
        if (UNIFORM_REORDER && !group_any(live))
            break;
        uint4 w0 = uint4(0);
        if (live)
        {
            w0 = load_coherent(at);
            if ((w0.w & HOT_ARRIVED) != 0)
            {
                store_coherent(at, uint4(w0.xyz, w0.w & ~HOT_ARRIVED));
                // A photon that tracked surfaces asks the walks' stage whether an estimate owns
                // its light (`start_photon_check`).
                // An owned photon's callable counts its arrival alone.
                bool owned = may2(MAY2_MANIFOLDS) && load_coherent(path_manifold(r, slot) + MANIFOLD_THROUGH_WORD).w != 0 && walk_owns(uint4(WALK_CALL_PHOTON, 0, 0, 0));
                deposits |= owned ? 1u : 2u;
                Payload d;
                d.words = uint4(owned ? 1 : 0, 0, 0, 0);
                call(CALL_DEPOSIT, d);
                brought += asfloat(d.words.x);
            }
            if ((w0.w & HOT_RAY) == 0)
            {
                if (!UNIFORM_REORDER)
                    break;
                live = false;
            }
        }
        Payload p;
        if (live)
        {
            bool invokes;
            trace_ray<NoMedium, false, true>(r, slot, at, w0, trail, h, p, invokes);
            if (!invokes || !h.hit())
            {
                if (!UNIFORM_REORDER)
                    break;
                live = false;
                h = traced_nothing();
            }
        }
        else
        {
            h = traced_nothing();
            p.words = uint4(0);
        }
        if (live)
            watch_mover(r, h.instance_index());
        invoke_path<true>(h, INVOKE_VERTEX, p);
        if (!live)
            continue;
        if (p.words.x != 0)
        {
            if (!UNIFORM_REORDER)
                break;
            live = false;
            continue;
        }
        trail.chain = may(MAY_LAYERS) && layer_record(h);
    }
    if (!own)
        return;
    uint cell = load_coherent(path_record(r, slot)).w;
    if ((cell & PHOTON_SEEN) != 0)
        count_seen(r.caustics, cell & ~PHOTON_SEEN, brought * asfloat(start.words.z));
    if (may2(MAY2_MANIFOLDS) && deposits == 1)
        count_owned(r.caustics.source, cell & ~PHOTON_SEEN);
}

// The raygen of a view's update paths: the path of a block's pixel, which adds to the world
// cache's cell of each of its first opaque vertices the light that vertex scattered. On a tile the
// layer guides traced it starts inside the interiors around its G-buffer surface.
public void update_paths(PathRoot r)
{
    uint slot = launch_index().x;
    // Under UNIFORM_REORDER a thread with no path runs its group's loop with nothing to invoke,
    // where it would return, and so does one whose path ended (`live`).
    bool own = true;
    if (slot >= r.slice_count)
    {
        if (!UNIFORM_REORDER)
            return;
        own = false;
    }
    uint2 pixel = slot_pixel(r, slot);
    if (own && !starts_update(r, pixel))
    {
        if (!UNIFORM_REORDER)
            return;
        own = false;
    }
    PathWords at = path_hot(r, slot);
    uint4* record = path_record(r, slot);
    CacheUpdate update = CacheUpdate();
    uint state = pcg3d(uint3(pixel, hash_combine(path_stream(r), r.frame))).y;
    PathTrail trail = {};
    if (own && splits_first())
        trail.gathers = may(MAY_CAUSTICS) && load_coherent(record + UPDATE_CELL_AT).w != 0;
    else if (own && !start_update(r, slot, pixel, trail))
    {
        if (!UNIFORM_REORDER)
            return;
        own = false;
    }
    bool live = own;
    Traced h;
    for (;;)
    {
        if (UNIFORM_REORDER && !group_any(live))
            break;
        uint4 w0 = uint4(0);
        ShadowWalk walk = no_shadow_walk();
        if (live)
        {
            w0 = load_coherent(at);
            if ((w0.w & HOT_ARRIVED) != 0)
            {
                // The vertex the path's last shader left, with the radiance the path arrived with.
                uint4 a = load_coherent(record + UPDATE_VERTEX_AT);
                uint4 b = load_coherent(record + UPDATE_VERTEX_AT + 1);
                uint kind = may(MAY_SCATTERING) ? load_coherent(record + UPDATE_VERTEX_AT + 2).x : UPDATE_AT_SURFACE;
                state = pcg(state);
                uint3 fed;
                float4 gathered = asfloat(load_coherent(at + 3));
                if (may(MAY_SCATTERING) && kind == UPDATE_AT_END)
                {
                    update.reached(gathered.xyz);
                    store_coherent(at + 3, asuint(float4(gathered.xyz + asfloat(b.xyz), gathered.w)));
                }
                else if (update.vertex(r, asfloat(b.xyz), b.w, asfloat(a.xyz), cache_normal_decode(a.w), gathered.xyz, unit_float(state), may(MAY_SCATTERING) && kind == UPDATE_AT_SCATTER ? a.w : MATERIAL_NONE, fed))
                    store_coherent(record + UPDATE_CELL_AT, uint4(fed, 0));
                // The ray's stretch through a medium stores the flags it is handed.
                w0.w &= ~HOT_ARRIVED;
                store_coherent(at, w0);
            }
            // Past the vertex's record, so that its cell takes the caustic photons' light.
            trail.gather();
            if ((w0.w & HOT_SHADOW) != 0)
                walk = trace_shadow(r, slot, at, w0.w, trail.exterior);
            trail.exterior = 0.0;
        }
        run_shadow_walk(r, slot, walk);
        if (may(MAY_SCATTERING) && may2(MAY2_MANIFOLDS) && live && walk.walks)
        {
            // A layer the path meets next may leave a job that walks too, whose light is no stray.
            uint4* kept = record + UPDATE_VERTEX_AT + 2;
            update.strayed(asfloat(load_coherent(kept).yzw));
            store_coherent(kept, uint4(0));
        }
        if (live && (w0.w & HOT_RAY) == 0)
        {
            if (!UNIFORM_REORDER)
                break;
            live = false;
        }
        Payload p;
        bool invokes;
        if (live)
        {
            trace_ray<NoMedium, false, false>(r, slot, at, w0, trail, h, p, invokes);
            // The froxels leave the environment's light to the cells.
            if (may(MAY_SCATTERING) && invokes && h.miss())
                update.reached(asfloat(load_coherent(at + 3).xyz));
            // What covered the ray in front of its hit may have ended the path.
            if (!invokes)
            {
                if (!UNIFORM_REORDER)
                    continue;
                h = traced_nothing();
            }
            if (may2(MAY2_MANIFOLDS))
            {
                if (h.miss() && manifold_miss(r, slot, at, p))
                {
                    if (!UNIFORM_REORDER)
                        continue;
                    invokes = false;
                    h = traced_nothing();
                }
            }
        }
        else
        {
            invokes = false;
            h = traced_nothing();
            p.words = uint4(0);
        }
        invoke_path<true>(h, INVOKE_VERTEX, p);
        if (UNIFORM_REORDER && !invokes)
            continue;
        if (h.hit())
            trail.take(p);
        if (h.hit() && p.words.x != 0)
            end_path(at);
        else if (h.hit() && may(MAY_LAYERS) && layer_record(h) && may(MAY_INTERIORS) && may2(MAY2_THIN_DIELECTRICS))
            trail.exterior = asfloat(p.words.z);
    }
    if (own)
        update.finish(r, asfloat(load_coherent(at + 3).xyz));
}
