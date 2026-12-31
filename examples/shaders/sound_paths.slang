// Energy echoes of point sources at a listener: paths leave the listener, bounce diffusely and
// connect to the sources at every bounce. Results are fixed point, by source, time bin, band and
// direction channel (1, x, y, z of the arrival direction), relative to the direct sound at 1 m.
#include "orr_root.h"
import orr_shaders;
import orr_scene;

extern struct Surface : ISurfaces = StandardSurface;

[Host] public static const uint BINS = 200;
[Host] public static const uint BIN_VALUES = 12;
[Host] public static const uint SOURCES = 16;
[Host] public static const float FIXED_ONE = 1048576.0;
[Host] public static const uint FLAG_CUTOUTS = 1; // test leaf and fence holes instead of taking them as solid
[Host] public static const uint FLAG_NO_WRITES = 2;
static const float SOUND_SPEED = 343.0;
static const float BIN_SECONDS = 0.01;

struct Vertex
{
    float3 position;
    float distance;    // m along the path from the listener; negative: no vertex
    float3 normal;
    uint arrival;      // the path's first direction
    float3 throughput; // by band
    float pad0;
}

struct Root
{
    SceneRoot* scene;
    ViewConstants* view;
    float4* sources;    // xyz: m from the view's eye
    float4* absorption; // by band, of material index % 64
    int* bins;
    uint* counters;     // path rays, source rays, vertices, connections made
    Vertex* vertices;   // paths * bounces
    uint paths;
    uint bounces;
    uint source_count;
    uint picks;         // sources connected to at each bounce, 0 for all
    uint flags;
    uint seed;
}
ORR_ROOT(Root);

struct Cutouts : IAnyHit
{
    SceneRoot* s;
    ViewConstants* v;
    float3 d;
    HitContext context;

    bool accept(Candidate c)
    {
        return c.cluster_id >= 0 && resolve_alpha<Surface>(s, v, d, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, context);
    }
}

Cutouts cutouts(float3 d)
{
    Cutouts a;
    a.s = root.scene;
    a.v = root.view;
    a.d = d;
    a.context = hit_context(HIT_SECONDARY, 1, cone_after_hit(camera_cone(root.view), 1.0, 0.0), 0.0);
    return a;
}

RayDesc segment(float3 origin, float3 dir, float t_max)
{
    RayDesc r;
    r.Origin = origin;
    r.Direction = dir;
    r.TMin = 0.0;
    r.TMax = t_max;
    return r;
}

static const uint MASK = MASK_OPAQUE | MASK_DIELECTRIC;

bool blocked(float3 from, float3 dir, float t)
{
    if ((root.flags & FLAG_CUTOUTS) != 0)
        return trace_any(scene_traced(root.scene), segment(from, dir, t), MASK, RAY_FLAG_NONE, cutouts(dir));
    return trace_any(scene_traced(root.scene), segment(from, dir, t), MASK, RAY_FLAG_FORCE_OPAQUE, AcceptAll());
}

// Moves the path in `x` to its next surface. False when it leaves the scene.
bool advance(inout Vertex x, inout float3 dir)
{
    float3 positions[3];
    Hit h;
    if ((root.flags & FLAG_CUTOUTS) != 0)
        h = trace_closest(scene_traced(root.scene), segment(x.position, dir, 1e4), MASK, RAY_FLAG_NONE, cutouts(dir), positions);
    else
        h = trace_closest(scene_traced(root.scene), segment(x.position, dir, 1e4), MASK, RAY_FLAG_FORCE_OPAQUE, AcceptAll(), positions);
    float3 n;
    uint material;
    if (!h.hit || h.cluster_id < 0 || !hit_geometry(root.scene, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, n, material))
        return false;
    n = dot(n, dir) > 0.0 ? -n : n;
    float3 p = x.position + dir * h.t;
    x.position = p + n * (1e-3 + 1e-5 * length(p));
    x.distance += h.t;
    x.normal = n;
    x.throughput *= 1.0 - root.absorption[material % 64].xyz;
    return true;
}

void scatter(Vertex x, inout Sampler rng, out float3 dir)
{
    float3 t, b;
    orthonormal_basis(x.normal, t, b);
    float3 l = sample_cosine_hemisphere(rng.next2());
    dir = t * l.x + b * l.y + x.normal * l.z;
}

bool connect_source(Vertex x, uint source, float weight, inout Sampler rng)
{
    float3 to = root.view.eye_render.xyz + root.sources[source].xyz - x.position;
    float r2 = dot(to, to);
    float r = sqrt(r2);
    float3 l = to / r;
    float c = dot(l, x.normal);
    uint bin = uint((x.distance + r) / (SOUND_SPEED * BIN_SECONDS));
    if (c <= 0.0 || bin >= BINS)
        return false;
    if (blocked(x.position, l, r))
        return true;
    if ((root.flags & FLAG_NO_WRITES) != 0 && bin != 0)
        return true;
    float3 arrival = oct_decode_snorm16(x.arrival);
    float3 e = x.throughput * (4.0 * c / max(r2, 0.25) * weight * FIXED_ONE / float(root.paths));
    float u = rng.next();
    uint at = (source * BINS + bin) * BIN_VALUES;
    for (uint band = 0; band < 3; band++)
    {
        int4 v = int4(floor(e[band] * float4(1.0, arrival) + u));
        for (uint k = 0; k < 4; k++)
            InterlockedAdd(root.bins[at + band * 4 + k], v[k]);
    }
    return true;
}

Vertex listener(inout Sampler rng, out float3 dir)
{
    dir = sample_uniform_sphere(rng.next2());
    Vertex x = Vertex();
    x.position = root.view.eye_render.xyz;
    x.throughput = float3(1.0);
    x.arrival = oct_encode_snorm16(dir);
    return x;
}

// Whole paths, with their connections, in one thread each.
[shader("compute")]
[numthreads(64, 1, 1)]
void whole(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.paths)
        return;
    Sampler rng = Sampler(uint2(id.x, 0), root.seed);
    float3 dir;
    Vertex x = listener(rng, dir);
    uint path_rays = 0;
    uint source_rays = 0;
    uint vertices = 0;
    uint connections = root.picks == 0 ? root.source_count : root.picks;
    float weight = float(root.source_count) / float(connections);
    for (uint b = 0; b < root.bounces; b++)
    {
        path_rays++;
        if (!advance(x, dir))
            break;
        vertices++;
        for (uint k = 0; k < connections; k++)
        {
            uint source = root.picks == 0 ? k : min(uint(rng.next() * float(root.source_count)), root.source_count - 1);
            source_rays += connect_source(x, source, weight, rng) ? 1 : 0;
        }
        scatter(x, rng, dir);
    }
    InterlockedAdd(root.counters[0], path_rays);
    InterlockedAdd(root.counters[1], source_rays);
    InterlockedAdd(root.counters[2], vertices);
}

// The paths alone, their vertices kept for `connect`.
[shader("compute")]
[numthreads(64, 1, 1)]
void walk(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.paths)
        return;
    Sampler rng = Sampler(uint2(id.x, 0), root.seed);
    float3 dir;
    Vertex x = listener(rng, dir);
    uint path_rays = 0;
    uint vertices = 0;
    bool alive = true;
    for (uint b = 0; b < root.bounces; b++)
    {
        if (alive)
        {
            path_rays++;
            alive = advance(x, dir);
            vertices += alive ? 1 : 0;
            if (alive)
                scatter(x, rng, dir);
            else
                x.distance = -1.0;
        }
        root.vertices[b * root.paths + id.x] = x;
    }
    InterlockedAdd(root.counters[0], path_rays);
    InterlockedAdd(root.counters[2], vertices);
}

// One vertex of `walk` to one source (y), or to one picked source.
[shader("compute")]
[numthreads(64, 1, 1)]
void connect(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.paths * root.bounces)
        return;
    Vertex x = root.vertices[id.x];
    if (x.distance < 0.0)
        return;
    Sampler rng = Sampler(id.xy, root.seed, 1);
    uint source = id.y;
    float weight = 1.0;
    if (root.picks != 0)
    {
        source = min(uint(rng.next() * float(root.source_count)), root.source_count - 1);
        weight = float(root.source_count) / float(root.picks);
    }
    if (connect_source(x, source, weight, rng))
        InterlockedAdd(root.counters[1], 1);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    if (id.x < SOURCES * BINS * BIN_VALUES)
        root.bins[id.x] = 0;
    if (id.x < 4)
        root.counters[id.x] = 0;
}
