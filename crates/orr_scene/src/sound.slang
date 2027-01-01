// How the scene carries sound from its sources to a listener, by band: what comes straight through
// whatever stands between (`direct`), what bends around it (`bend`), and the echoes, as energy over
// the time they arrive.
//
// Echo paths leave the listener and bounce (`walk`), and every bounce connects to sources
// (`connect`), as sound carries the same energy either way along a path. A frame walks each path
// STEPS bounces and the next one goes on from there, so a frame's work is even and a path can be
// long: the paths are in BLOCKS blocks, where block `b` holds those that bounced `b * STEPS` times
// before. Later blocks hold fewer, the first ones of the block before. `resolve` blends a frame's
// estimate into the ones before it.
//
// Sound bends along the shortest way around what blocks it. An echo path whose legs are all open is a
// way around too, only longer than it need be: `bend` moves the bends of a short one onto the edges it
// passes, and holds on to the shortest it has had while the listener, the source and the scene move.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.material;
import orr_scene.surface;
import orr_scene.tables;

extern struct Surface : ISurfaces = StandardSurface;

/// The octave bands, `orr_pack::sound::BANDS`.
static const uint BANDS = 8;
/// The times of arrival echoes are told apart by, from that of the sound itself on, and how long
/// each is.
[Host] static const uint BINS = 200;
[Host] static const float BIN_SECONDS = 0.01;
/// In m/s, in air of 20 °C.
[Host] static const float SPEED = 343.0;
static const float REACH = float(BINS) * BIN_SECONDS * SPEED;

[Host] static const uint STEPS = 8;
[Host] static const uint BLOCKS = 32;
static const uint FIRST_PATHS = 512;
static const uint LEAST_PATHS = 32;
/// The paths of all blocks.
[Host] static const uint PATHS = 1856;
/// The sources each bounce connects to at most, drawn from all.
[Host] static const uint CONNECTIONS = 8;
/// The rays from the listener to each source.
[Host] static const uint DIRECT_RAYS = 8;
/// A path this much quieter than it set out, 70 dB, ends.
static const float QUIET = 1e-7;

// A bin's sums: the energy by band, then the energy of all bands times the direction it comes from.
static const uint BIN_VALUES = 11;
/// What the bins of one source hold in all: after the echoes' the sum of `direct`.
[Host] static const uint SOURCE_VALUES = (BINS + 1) * BIN_VALUES;

/// The most points of a way: the listener, a path's bounces and the source, and where those two were
/// the frame before.
static const uint POINTS = STEPS + 4;
/// The most bends that are kept.
static const uint BENDS = POINTS - 4;
/// The rays that a group of `bend` traces side by side.
static const uint SIDE_BY_SIDE = 32;
/// The most triangles that a frame goes along to where a surface ends.
static const uint TRIANGLES = 32;
/// About how many sources a frame looks for a shorter way to, when there are more.
static const uint SHORTENED = 32;
/// m. A tenth of the shortest wavelength: what is shorter by less sounds the same.
static const float FINE = 0.004;
/// m. How far bends stay off the edges they go around, or further where coordinates round by more.
static const float GAP = 0.25 * FINE;

/// The most surfaces a source is heard through, and the most solids a ray is inside of at once.
static const uint WALLS = 16;
static const uint NESTED = 4;

/// The concentration of the lobe around the mirror direction, a spread of 10°. A reflection spreads
/// by about the wavelength over the size of what it meets: 10° for 1 kHz at 2 m.
static const float MIRROR = 33.0;

/// A source of a listener.
struct SoundSourceGpu
{
    float3 position;   ///< render space
    float radius;      ///< m
    float alpha;       ///< the share of this frame in what is kept; 1: nothing is from before
    float way_alpha;   ///< the same for what bends around
    uint slot;         ///< of what is kept
    uint _pad;         ///< padding
}

/// `orr_pack::sound::SoundValues` of a type.
struct SoundValuesGpu
{
    float absorption[BANDS]; ///< by band
    float scattering;        ///< the share that leaves in all directions
    float density;           ///< kg/m³; 0: sound passes
    float thickness;         ///< m, of a sheet
    float _pad;              ///< padding
}

/// The echoes of a source that arrive at a listener in one stretch of time.
struct SoundEchoGpu
{
    /// By band of `orr_pack::sound::BANDS`, the energy beside that of the source's own sound
    /// 1 m away in the open.
    float energy[BANDS];
    /// The direction they come from in world axes, times the energy of all bands: shorter the more
    /// they come from all around.
    float3 arrival;
    float _pad;              ///< padding
}

/// The sound of a source that reaches a listener around what stands between.
struct SoundAroundGpu
{
    /// By band of `orr_pack::sound::BANDS`, the share of the energy that would arrive in a clear view.
    float share[BANDS];
    /// The direction it comes from in world axes, times the shares of all bands added up.
    float3 arrival;
    float _pad;              ///< padding
}

/// What a listener hears of a source.
struct SoundHeardGpu
{
    float direct[BANDS];     ///< the share that comes straight through what stands between
    SoundAroundGpu around;   ///< the share that bends around it
    SoundEchoGpu echoes[BINS];  ///< by time of arrival
}

/// The way around that `bend` holds on to, from the listener to the source.
struct SoundWay
{
    float4 points[POINTS]; ///< render space; w: the radius that hides nothing
    uint2 faces[POINTS];   ///< normals of the surfaces a bend goes around, see `face_code`
    uint count;            ///< 0: none
    uint _pad[3];          ///< padding
}

// The code of a surface facing along unit `n`, which is never 0. That stands for one not known.
uint face_code(float3 n)
{
    return oct_encode_snorm16(n) ^ 0x80008000;
}

float3 face_normal(uint code)
{
    return oct_decode_snorm16(code ^ 0x80008000);
}

static const uint REFLECTED = 1;
static const uint PASSED = 2;

/// A bounce of a path: how it goes on from where it is.
struct SoundVertex
{
    float3 position;         ///< render space
    float distance;          ///< m along the path from the listener; 0: the path has ended
    float3 normal;           ///< of the side the path goes on from
    float scattering;        ///< the share that leaves in all directions
    float3 axis;             ///< the direction the rest gathers around
    uint arrival;            ///< the path's first direction, `oct_encode_snorm16`
    uint met;                ///< REFLECTED and PASSED, once it has
    float throughput[BANDS]; ///< by band
}

struct SoundRoot
{
    SceneRoot* scene;
    SoundSourceGpu* sources;
    SoundValuesGpu* values;  ///< by `orr_pack::sound::SoundMaterial`
    SoundVertex* vertices;   ///< PATHS * STEPS, each block's bounce by bounce
    SoundVertex* before;     ///< the frame before's
    float* bins;             ///< SOURCE_VALUES a source, of this frame
    SoundHeardGpu* kept;     ///< by slot
    SoundWay* ways;          ///< by slot
    uint* found;             ///< by source, the bounce that ends this frame's way around, see `connect`
    uint source_count;
    uint blocks;             ///< the blocks whose paths have set out
    float4 listener;         ///< render space; w: its radius in m
    float4 shift;            ///< xyz: from the render space of `before` to this frame's
    float4 air[BANDS / 4];   ///< by band, what air takes of the energy, 1/m
    uint seed;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(SoundRoot);

// The paths of block `b`.
uint block_paths(uint b)
{
    return max(FIRST_PATHS >> b, LEAST_PATHS);
}

// The block of path `path` of all, its first path in `first`.
uint block_of(uint path, out uint first)
{
    first = 0;
    uint b = 0;
    while (path - first >= block_paths(b))
    {
        first += block_paths(b);
        b++;
    }
    return b;
}

float band_hz(uint b)
{
    return 62.5 * float(1u << b);
}

// The share of energy that passes a layer of `mass` kg/m² in band `b`, by the mass law for sound
// that arrives from all directions: a loss of 20 lg(f m) - 47 dB.
float passed(float mass, uint b)
{
    return min(1.0, 50118.72 / pow2(band_hz(b) * mass));
}

float pow2(float x)
{
    return x * x;
}

// The share of energy that `distance` m of air leaves of band `b`.
float air_passed(uint b, float distance)
{
    return exp(-root.air[b / 4][b % 4] * distance);
}

uint sound_type(uint material)
{
    return (root.scene.materials[material].flags & MATERIAL_SOUND_MASK) >> MATERIAL_SOUND_SHIFT;
}

// Takes the holes of fences and leaves as open, and with them the leaves, hair and blades that sound
// passes.
struct Solid : IAnyHit
{
    float3 dir;

    bool accept(Candidate c)
    {
        uint section;
        uint strands;
        return c.cluster_id >= 0
            && !hit_strand(root.scene, c.instance_index, strands)
            && resolve_presence_section<Surface>(root.scene, nullptr, dir, c.instance_index, uint(c.cluster_id), c.primitive_index, c.barycentrics, unseen_context(), true, section) > 0.0
            && root.values[sound_type(section)].density > 0.0;
    }
}

// What a ray meets that sound does not pass whole.
struct Met
{
    bool hit;
    bool front;    // it meets the outside of the surface
    float t;       // m
    float3 normal; // toward the ray
    uint type;     // of `SoundRoot.values`
    uint instance; // with the next two, the triangle
    uint cluster;
    uint primitive;
}

// The type of what the surface of material `material` shows at a hit, where it picks another. A surface
// that sound passes, it passes whatever that shows, and leaves shown on the ground do not open it.
uint shown_type(Hit h, float3 dir, uint material)
{
    uint own = sound_type(material);
    SurfaceInput i;
    if (root.values[own].density == 0.0 || !picking_input(root.scene, material, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, dir, i))
        return own;
    Surface.pick(i);
    uint shown = sound_type(i.material);
    return root.values[shown].density > 0.0 ? shown : own;
}

// Where a ray that met a surface `t` m along at `p` goes on behind it.
float behind(float3 p, float t)
{
    return t + ray_clearance(max(max_component(abs(p)), t));
}

static const uint MET = MASK_OPAQUE | MASK_DIELECTRIC;
static const uint FLAGS = RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE;

// Whether a hit is on hair or blades, which sound passes.
bool on_strand(Hit h)
{
    uint entry;
    return h.cluster_id < 0 || hit_strand(root.scene, h.instance_index, entry);
}

// The first surface between `near` and `far` m from `from` along unit `dir`. Only a ray that meets
// what sound passes has every triangle behind that ask `Solid`.
Met meet(float3 from, float3 dir, float near, float far)
{
    Met m = Met();
    Solid solid;
    solid.dir = dir;
    uint flags = FLAGS;
    for (uint pass = 0; pass < 2 && near < far; pass++)
    {
        RayDesc ray;
        ray.Origin = from;
        ray.Direction = dir;
        ray.TMin = near;
        ray.TMax = far;
        float3 positions[3];
        Hit h = trace_closest(scene_traced(root.scene), ray, MET, flags, solid, positions);
        if (!h.hit)
            break;
        float3 n;
        uint material;
        if (!on_strand(h) && hit_geometry(root.scene, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, n, material))
        {
            uint type = shown_type(h, dir, material);
            if (root.values[type].density > 0.0)
            {
                m.hit = true;
                m.front = h.front_face;
                m.t = h.t;
                m.normal = dot(n, dir) > 0.0 ? -n : n;
                m.type = type;
                m.instance = h.instance_index;
                m.cluster = uint(h.cluster_id);
                m.primitive = h.primitive_index;
                break;
            }
        }
        near = h.t;
        flags |= RAY_FLAG_FORCE_NON_OPAQUE;
    }
    return m;
}

// Whether `meet` meets anything, for less.
bool blocked(float3 from, float3 dir, float far)
{
    if (far <= 0.0)
        return false;
    Solid solid;
    solid.dir = dir;
    RayDesc ray;
    ray.Origin = from;
    ray.Direction = dir;
    ray.TMin = 0.0;
    ray.TMax = far;
    Hit h = trace_closest(scene_traced(root.scene), ray, MET, FLAGS | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, solid);
    if (!h.hit)
        return false;
    if (!on_strand(h))
    {
        uint material = traced_material(root.scene, h.instance_index, uint(h.cluster_id));
        if (material != MATERIAL_NONE && root.values[sound_type(material)].density > 0.0)
            return true;
    }
    return trace_any(scene_traced(root.scene), ray, MET, FLAGS | RAY_FLAG_FORCE_NON_OPAQUE, solid);
}

// The direction the path of `x` goes on in. What of the lobe lies below the surface folds up
// over it, so a bounce keeps its energy at any angle.
float3 leave(SoundVertex x, inout Sampler rng)
{
    float2 u = rng.next2();
    if (rng.next() < x.scattering)
    {
        float3 t, b;
        orthonormal_basis(x.normal, t, b);
        return from_local(sample_cosine_hemisphere(u), t, b, x.normal);
    }
    float3 l = sample_vmf(x.axis, MIRROR, u);
    float c = dot(l, x.normal);
    return c < 0.0 ? l - 2.0 * c * x.normal : l;
}

// The density of `leave` at unit `l`, by solid angle.
float leave_density(SoundVertex x, float3 l)
{
    float c = dot(l, x.normal);
    if (c <= 0.0)
        return 0.0;
    float mirrored = vmf_pdf(MIRROR, dot(x.axis, l)) + vmf_pdf(MIRROR, dot(x.axis, l - 2.0 * c * x.normal));
    return lerp(mirrored, c * INV_PI, x.scattering);
}

// What `thickness` m of `v` lets pass in band `b`, never more than what does not come back.
float ahead(SoundValuesGpu v, float thickness, uint b)
{
    return min(passed(v.density * thickness, b), v.absorption[b]);
}

// Takes the path of `x` along unit `dir` to its next bounce, after `bounces`, on the side it came from or
// through what it met; the path ends where nothing is left to hear.
void advance(inout SoundVertex x, float3 dir, float near, uint bounces, inout Sampler rng)
{
    float before = x.distance;
    x.distance = 0.0;
    Met m = Met();
    SoundValuesGpu v = SoundValuesGpu();
    float thickness = 0.0;
    float chance = 0.0;
    bool through = false;
    [loop]
    for (uint k = 0; k < 2; k++)
    {
        Met found = meet(x.position, dir, near, REACH - before);
        if (k == 1)
        {
            // The inside behind the surface it passes, where that closes a solid.
            if (found.hit && !found.front && found.type == m.type)
            {
                thickness = (found.t - m.t) * abs(dot(dir, m.normal));
                m = found;
            }
            break;
        }
        if (!found.hit)
            return;
        m = found;
        v = root.values[m.type];
        thickness = v.thickness;
        // Through it by how much a sheet of its type passes, and often enough to hear the next room
        // through a heavy wall. But less and less often, or few paths would stay in a room for as long as
        // it echoes.
        float on = 0.0;
        float back = 0.0;
        [ForceUnroll]
        for (uint b = 0; b < BANDS; b++)
        {
            on += ahead(v, thickness, b);
            back += 1.0 - v.absorption[b];
        }
        chance = clamp(on / (on + back), 1.0 / (16.0 + 4.0 * float(bounces)), 15.0 / 16.0);
        through = rng.next() < chance;
        if (!through || !m.front)
            break;
        near = behind(x.position + dir * m.t, m.t);
    }
    float loudest = 0.0;
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
    {
        x.throughput[b] *= through ? ahead(v, thickness, b) / chance : (1.0 - v.absorption[b]) / (1.0 - chance);
        loudest = max(loudest, x.throughput[b]);
    }
    float3 p = x.position + dir * m.t;
    x.normal = through ? -m.normal : m.normal;
    x.position = p + x.normal * ray_clearance(max(max_component(abs(p)), m.t));
    x.axis = through ? dir : reflect(dir, x.normal);
    x.scattering = v.scattering;
    x.met |= through ? PASSED : REFLECTED;
    float distance = before + m.t;
    if (loudest >= QUIET && distance < REACH)
        x.distance = distance;
}

// A value (x) of a source (y), which it leaves at 0.
[shader("compute")]
[numthreads(64, 1, 1)]
void clear(uint3 id: SV_DispatchThreadID)
{
    if (id.x < SOURCE_VALUES)
        root.bins[id.y * SOURCE_VALUES + id.x] = 0.0;
    if (id.x == 0)
        root.found[id.y] = 0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void walk(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= PATHS)
        return;
    static_assert(PATHS == 2 * (FIRST_PATHS - LEAST_PATHS) + (BLOCKS - 4) * LEAST_PATHS, "blocks halve until they hold LEAST_PATHS");
    uint first;
    uint b = block_of(id.x, first);
    uint i = id.x - first;
    uint n = block_paths(b);
    Sampler rng = Sampler(uint2(id.x, 0), root.seed);
    SoundVertex x = SoundVertex();
    bool start = b == 0;
    if (start)
    {
        x.position = root.listener.xyz;
        [ForceUnroll]
        for (uint k = 0; k < BANDS; k++)
            x.throughput[k] = 1.0;
    }
    else if (b < root.blocks)
    {
        uint n_before = block_paths(b - 1);
        x = root.before[(first - n_before) * STEPS + (STEPS - 1) * n_before + i];
        x.position += root.shift.xyz;
    }
    for (uint k = 0; k < STEPS; k++)
    {
        SoundVertex* to = root.vertices + first * STEPS + k * n + i;
        if (start)
        {
            float3 dir = sample_uniform_sphere(rng.next2());
            x.arrival = oct_encode_snorm16(dir);
            x.axis = dir;
        }
        if (start || x.distance > 0.0)
            advance(x, start ? x.axis : leave(x, rng), start ? root.listener.w : 0.0, b * STEPS + k, rng);
        start = false;
        if (x.distance > 0.0)
            *to = x;
        else
            to.distance = 0.0;
    }
}

// One bounce (x) to one source, drawn from the y-th part of them.
[shader("compute")]
[numthreads(64, 1, 1)]
void connect(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= PATHS * STEPS)
        return;
    SoundVertex* from = root.vertices + id.x;
    // What has only passed through walls is in `direct`.
    if (from.distance <= 0.0 || (from.met & REFLECTED) == 0)
        return;
    SoundVertex x = *from;
    uint first;
    uint paths = block_paths(block_of(id.x / STEPS, first));
    Sampler rng = Sampler(id.xy, root.seed, 1);
    uint picks = min(root.source_count, CONNECTIONS);
    float share = float(root.source_count) / float(picks);
    uint pick = min(uint((float(id.y) + rng.next()) * share), root.source_count - 1);
    SoundSourceGpu s = root.sources[pick];
    float r;
    float3 l = unit_and_length(s.position - x.position, r);
    float distance = x.distance + r;
    // A path that began before the listener moved can be shorter than the straight one.
    float later = max(distance - length(s.position - root.listener.xyz), 0.0);
    uint bin = uint(later / (SPEED * BIN_SECONDS));
    float density = leave_density(x, l);
    if (density <= 0.0 || bin >= BINS || blocked(x.position, l, r - s.radius))
        return;
    // The first block's paths are whole in this frame. The shortest way is not always the one that
    // is shortest once it is tight, so others get a turn.
    static_assert(FIRST_PATHS * STEPS <= 1u << 12, "a bounce of the first block fits 12 bits");
    if (id.x < FIRST_PATHS * STEPS && (x.met & PASSED) == 0)
    {
        float near = saturate(1.0 - distance * (1.0 + rng.next()) / (4.0 * REACH));
        InterlockedMax(root.found[pick], uint(near * 1048575.0) << 12 | id.x);
    }
    // A direction's share of a whole sphere gives the energy of sound that came along it alone.
    float e = 4.0 * PI * density * share / (max(r * r, s.radius * s.radius) * float(paths));
    float sum = 0.0;
    uint at = pick * SOURCE_VALUES + bin * BIN_VALUES;
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
    {
        float band = e * x.throughput[b] * air_passed(b, distance);
        sum += band;
        atomic_add_f32(root.bins + at + b, band);
    }
    float3 arrival = oct_decode_snorm16(x.arrival) * sum;
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
        atomic_add_f32(root.bins + at + BANDS + k, arrival[k]);
}

void hold_back(inout float gain[BANDS], uint type, float thickness)
{
    float density = root.values[type].density;
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
        gain[b] *= passed(density * thickness, b);
}

// One ray (x) from the listener to a point of a source (y), through the walls between.
[shader("compute")]
[numthreads(DIRECT_RAYS, 4, 1)]
void direct(uint3 id: SV_DispatchThreadID)
{
    if (id.y >= root.source_count)
        return;
    SoundSourceGpu s = root.sources[id.y];
    Sampler rng = Sampler(id.xy, root.seed, 2);
    float r;
    float3 dir = unit_and_length(s.position - root.listener.xyz, r);
    float gain[BANDS];
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
        gain[b] = 1.0;
    if (r > s.radius + root.listener.w)
    {
        float3 t, b;
        orthonormal_basis(dir, t, b);
        float2 disk = sample_disk_concentric(rng.next2()) * s.radius;
        float reach;
        dir = unit_and_length(dir * r + t * disk.x + b * disk.y, reach);
        float near = root.listener.w;
        // Where it went into the solids it is inside of.
        Met open[NESTED];
        [ForceUnroll]
        for (uint j = 0; j < NESTED; j++)
            open[j] = Met();
        uint inside = 0;
        uint k = 0;
        for (; k < WALLS; k++)
        {
            Met m = meet(root.listener.xyz, dir, near, reach - s.radius);
            if (!m.hit)
                break;
            near = behind(root.listener.xyz + dir * m.t, m.t);
            if (m.front && inside < NESTED)
            {
                open[inside++] = m;
                continue;
            }
            float thickness = root.values[m.type].thickness;
            if (!m.front)
            {
                // The innermost of its type it leaves, unless that is a sheet.
                uint of = inside;
                for (uint j = 0; j < inside; j++)
                {
                    if (open[j].type == m.type)
                        of = j;
                }
                if (of < inside)
                {
                    thickness = (m.t - open[of].t) * abs(dot(dir, open[of].normal));
                    inside--;
                    for (uint j = of; j < inside; j++)
                        open[j] = open[j + 1];
                }
            }
            hold_back(gain, m.type, thickness);
        }
        if (k == WALLS)
            return;
        for (uint j = 0; j < inside; j++)
            hold_back(gain, open[j].type, root.values[open[j].type].thickness);
    }
    uint at = id.y * SOURCE_VALUES + BINS * BIN_VALUES;
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
        atomic_add_f32(root.bins + at + b, gain[b] / float(DIRECT_RAYS));
}

// Whether sound goes straight from `a` to `b`. Asks `Solid` at every triangle, which is slower than
// `blocked` but half its code, and there are few of these rays.
bool open(float4 a, float4 b)
{
    float r;
    float3 dir = unit_and_length(b.xyz - a.xyz, r);
    if (a.w >= r - b.w)
        return true;
    Solid solid;
    solid.dir = dir;
    RayDesc ray;
    ray.Origin = a.xyz;
    ray.Direction = dir;
    ray.TMin = a.w;
    ray.TMax = r - b.w;
    return !trace_any(scene_traced(root.scene), ray, MET, FLAGS | RAY_FLAG_FORCE_NON_OPAQUE, solid);
}

/// The ways a frame tries for each source, at most.
static const uint TRIES = 5;

// By attempt, a bit for each thread that found something in the way.
groupshared uint shut[TRIES];

// Takes `w` by the points that are still in sight of each other, past as many as it can, or straight
// to its end, which only the first attempt looks at. Leaves it with none where it is blocked.
void follow(inout SoundWay w, uint attempt, uint lane)
{
    // The last lane looks straight, and the others along each leg, past each point and past each two.
    // Where an end moves, its point from before and a bend beside it can go at once.
    static const uint LEGS = POINTS - 1;
    static_assert(3 * LEGS - 2 < SIDE_BY_SIDE, "each has a lane");
    bool straight = lane == SIDE_BY_SIDE - 1;
    uint last = w.count - 1;
    uint hop = lane / LEGS + 1;
    uint from = straight ? 0 : lane % LEGS;
    uint to = straight ? last : from + hop;
    bool blocked = to <= last;
    if (blocked && (straight ? attempt == 0 : from > 0 || to < last))
        blocked = !open(w.points[from], w.points[to]);
    InterlockedOr(shut[attempt], uint(blocked) << lane);
    GroupMemoryBarrierWithGroupSync();
    uint clear = ~shut[attempt];
    if (clear >> SIDE_BY_SIDE - 1 != 0)
    {
        w.points[1] = w.points[last];
        w.count = 2;
        return;
    }
    // By hop, the points it can set out from, and in `leads` those that the end can be reached from.
    uint by[3] = { clear, clear >> LEGS, clear >> 2 * LEGS };
    uint leads = 1u << last;
    for (uint i = last; i-- > 0;)
        leads |= ((by[0] & leads >> 1 | by[1] & leads >> 2 | by[2] & leads >> 3) >> i & 1) << i;
    w.count = leads & 1;
    for (uint i = 0; i < last && w.count != 0;)
    {
        i += ((by[2] & leads >> 3) >> i & 1) != 0 ? 3 : ((by[1] & leads >> 2) >> i & 1) != 0 ? 2 : 1;
        w.points[w.count] = w.points[i];
        w.faces[w.count++] = w.faces[i];
    }
}

// The point of the line through `p` along unit `e` at which a string from `a` to `c` crosses it.
float3 crossing(float3 p, float3 e, float3 a, float3 c)
{
    float za = dot(a - p, e);
    float zc = dot(c - p, e);
    float ra = length(a - p - e * za);
    float rc = length(c - p - e * zc);
    return p + e * ((za * rc + zc * ra) / max(ra + rc, 1e-6));
}

// What the rays of a group meet: a unit normal, and how far along it the surface lies from `settle`'s
// origin. All 0 where they meet nothing.
groupshared float4 planes[SIDE_BY_SIDE];
// Whether that is the outside of a solid.
groupshared bool outside[SIDE_BY_SIDE];
// By bend, where it goes: one point, two, or none, with how many in the first one's `w`.
groupshared float4 moved[2 * BENDS];

bool is_plane(float4 m)
{
    return any(m.xyz != 0.0);
}

// Where the line from `p` to `q` meets plane `m`.
float3 onto(float3 p, float3 q, float4 m)
{
    return p + (q - p) * ((m.w - dot(m.xyz, p)) / dot(m.xyz, q - p));
}

// The edge that planes `m` and `n` meet in, `gap` m clear of what lies behind both: a point of it and its
// unit direction. False where they are all but parallel.
bool edge_of(float4 m, float4 n, float gap, out float3 p, out float3 e)
{
    e = cross(m.xyz, n.xyz);
    float l = dot(e, e);
    p = float3(0.0);
    if (l < 1e-4)
        return false;
    p = (cross(n.xyz, e) * (m.w + gap) + cross(e, m.xyz) * (n.w + gap)) / l;
    e /= sqrt(l);
    return true;
}

// How far `b` is off the line from `a` to `c`, and which way.
float3 aside(float3 a, float3 b, float3 c)
{
    float3 e = safe_normalize(c - a, float3(0.0));
    return b - a - e * dot(b - a, e);
}

// The bends of the shortest way from `a` to `c` around what `enter`, `leave` and `over` close in, see
// `settle`, on the side that `b` is on. Gives how many there are, 0 where the planes tell of none.
uint corners(float3 a, float3 b, float3 c, float4 enter, float4 leave, float4 over, float gap, out float3 x, out float3 y)
{
    x = float3(0.0);
    y = float3(0.0);
    float3 p, e, q, f;
    if (edge_of(enter, leave, gap, p, e))
    {
        x = crossing(p, e, a, c);
        if (dot(over.xyz, x) <= over.w + 2.0 * gap && dot(aside(a, x, c), aside(a, b, c)) > 0.0)
            return 1;
    }
    if (!is_plane(over) || !edge_of(enter, over, gap, p, e) || !edge_of(over, leave, gap, q, f))
        return 0;
    y = crossing(q, f, a, c);
    [ForceUnroll]
    for (uint k = 0; k < 8; k++)
    {
        x = crossing(p, e, a, y);
        y = crossing(q, f, x, c);
    }
    return 2;
}

// Where the way from `a` to `c` past the end of the surface between them bends, in `x`: triangle by
// triangle from `start`, a point just behind it, toward `by`. False where it finds none.
//
// Where the way through a point is blocked, the next point is the one behind the edge that the triangle in
// the way ends in.
bool past_rim(float4 a, float4 c, float3 start, float3 by, float u, float gap, out float3 x)
{
    x = start;
    float whole;
    float3 up = unit_and_length(by - start, whole);
    if (whole <= 0.0)
        return false;
    // Further on than `start` it has fewer triangles to go, if it is not past the end there.
    float along = u * whole;
    bool met = false;
    for (uint k = 0; k < TRIANGLES; k++)
    {
        float3 at = start + up * along;
        float4 view = a;
        Met m = Met();
        [loop]
        for (uint end = 0; end < 2 && !m.hit; end++)
        {
            view = end == 0 ? a : c;
            float r;
            float3 dir = unit_and_length(at - view.xyz, r);
            m = meet(view.xyz, dir, view.w, r);
        }
        if (!m.hit)
        {
            if (met || along == 0.0)
                return met;
            along = 0.0;
            continue;
        }
        TracedTriangle t;
        if (!traced_triangle(root.scene, m.instance, m.cluster, m.primitive, false, t))
            return false;
        // Across the plane of the view and the line that `x` goes along, and in it across that line.
        float3 side = cross(view.xyz - start, up);
        float3 off = cross(up, side);
        float high = dot(view.xyz - start, off);
        float next = along;
        float3 corner = place(t.placement, t.corners.position[2]);
        [ForceUnroll]
        for (uint i = 0; i < 3; i++)
        {
            float3 from = corner;
            corner = place(t.placement, t.corners.position[i]);
            float d0 = dot(from - view.xyz, side);
            float d1 = dot(corner - view.xyz, side);
            if ((d0 > 0.0) == (d1 > 0.0))
                continue;
            float3 p = lerp(from, corner, d0 / (d0 - d1)) - view.xyz;
            float down = -dot(p, off);
            if (down <= 0.0)
                continue;
            float l = dot(view.xyz + p * (high / down) - start, up);
            if (l > next)
            {
                next = l;
                float3 edge = normalize(corner - from);
                float3 off_edge = cross(edge, m.normal);
                x = crossing(from, edge, a.xyz, c.xyz) + off_edge * (dot(off_edge, up) < 0.0 ? -gap : gap);
            }
        }
        if (next == along)
            return false;
        met = true;
        along = next + gap;
    }
    return false;
}

// Moves the bends of `w` that `some` has a bit for onto the edges they go around. The legs of what it
// gives may be blocked. Whether any moved.
//
// Between the two points beside a bend, the straight line enters what is in the way through one surface
// and leaves it through another, and a third may close it toward where the way goes by. Their planes meet
// in its edges. A single sheet has no such planes: there it goes along the surface to where that ends.
bool settle(inout SoundWay w, uint some, float u, float gap, uint lane)
{
    SoundWay old = w;
    float3 origin = old.points[1].xyz;
    for (uint i = 0; i < old.count; i++)
        old.points[i].xyz -= origin;
    // Only what is between the ends bends.
    some &= (1u << old.count - 1) - 2;
    // One loop, as each place that calls `meet` holds all of it.
    [loop]
    for (uint turn = 0; turn < 2; turn++)
    {
        uint i = turn == 0 ? lane / 2 + 1 : lane + 1;
        float4 from = float4(0.0);
        float4 to = float4(0.0);
        if (i <= BENDS && (some >> i & 1) != 0)
        {
            float4 a = old.points[i - 1];
            float4 c = old.points[i + 1];
            if (turn == 0)
            {
                bool back = (lane & 1) != 0;
                from = back ? c : a;
                to = back ? a : c;
            }
            else if (outside[2 * lane] && outside[2 * lane + 1])
            {
                // From where the way goes by, to halfway between where the line enters and leaves.
                float4 enter = planes[2 * lane];
                float4 leave = planes[2 * lane + 1];
                to.xyz = 0.5 * (onto(a.xyz, c.xyz, enter) + onto(a.xyz, c.xyz, leave));
                float3 across = leave.xyz - enter.xyz;
                float3 b = old.points[i].xyz;
                float4 end = dot(b - to.xyz, across) > 0.0 ? a : c;
                from.xyz = lerp(b, end.xyz, saturate(dot(to.xyz - b, across) / dot(end.xyz - b, across)));
                // From beyond what is there at that end.
                float3 off = from.xyz - end.xyz;
                float inside = pow2(end.w) - dot(off, off);
                if (inside > 0.0)
                {
                    float back = dot(off, normalize(to.xyz - from.xyz));
                    from.w = sqrt(pow2(back) + inside) - back;
                }
            }
        }
        float far;
        float3 dir = unit_and_length(to.xyz - from.xyz, far);
        Met m = Met();
        if (far > 0.0)
            m = meet(from.xyz + origin, dir, from.w, far - to.w);
        uint at = turn * 2 * BENDS + lane;
        if (at < 3 * BENDS)
        {
            planes[at] = m.hit ? float4(m.normal, dot(m.normal, from.xyz + dir * m.t)) : float4(0.0);
            outside[at] = m.hit && m.front;
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane < BENDS)
    {
        uint i = lane + 1;
        float3 x = float3(0.0);
        float3 y = float3(0.0);
        uint n = 0;
        float4 enter = planes[2 * lane];
        if ((some >> i & 1) != 0 && is_plane(enter))
        {
            float4 a = old.points[i - 1];
            float4 b = old.points[i];
            float4 c = old.points[i + 1];
            if (outside[2 * lane] && outside[2 * lane + 1])
                n = corners(a.xyz, b.xyz, c.xyz, enter, planes[2 * lane + 1], planes[2 * BENDS + lane], gap, x, y);
            if (n == 0)
            {
                // Just behind the surface, so that the rays to it cross what is next to the triangle.
                float3 start = onto(a.xyz, c.xyz, enter) - enter.xyz * gap;
                n = uint(past_rim(w.points[i - 1], w.points[i + 1], start + origin, w.points[i].xyz, u, gap, x));
                x -= origin;
            }
        }
        moved[2 * lane] = float4(x, float(n));
        moved[2 * lane + 1] = float4(y, 0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    bool any_moved = false;
    w.count = 1;
    [loop]
    for (uint i = 1; i + 1 < old.count; i++)
    {
        uint n = uint(moved[2 * i - 2].w);
        if (n == 0 || w.count + n + old.count - i - 1 > POINTS)
        {
            w.faces[w.count] = old.faces[i];
            w.points[w.count++] = float4(old.points[i].xyz + origin, old.points[i].w);
            continue;
        }
        any_moved |= n == 2 || length(moved[2 * i - 2].xyz - old.points[i].xyz) > gap;
        float3 enter = planes[2 * i - 2].xyz;
        float3 leave = planes[2 * i - 1].xyz;
        uint3 faces = uint3(
            face_code(enter),
            face_code(planes[2 * BENDS + i - 1].xyz),
            // A single sheet has nothing but its two sides.
            face_code(any(leave != 0.0) ? leave : -enter));
        for (uint k = 0; k < n; k++)
        {
            w.faces[w.count] = n == 1 ? faces.xz : k == 0 ? faces.xy : faces.yz;
            w.points[w.count++] = float4(moved[2 * i - 2 + k].xyz + origin, 0.0);
        }
    }
    float4 source = old.points[old.count - 1];
    w.points[w.count++] = float4(source.xyz + origin, source.w);
    return any_moved;
}

// `w` with its bends further out from what they go around, which may have moved over them.
SoundWay widened(SoundWay w)
{
    SoundWay wide = w;
    for (uint i = 1; i + 1 < w.count; i++)
    {
        float3 b = w.points[i].xyz;
        float room = min(length(b - w.points[0].xyz), length(w.points[w.count - 1].xyz - b));
        wide.points[i].xyz += safe_normalize(aside(w.points[i - 1].xyz, b, w.points[i + 1].xyz), float3(0.0)) * room / 16.0;
    }
    return wide;
}

// The length of `w` up to its point `last`.
float way_to(SoundWay w, uint last)
{
    float sum = 0.0;
    for (uint i = 0; i < last && i + 1 < w.count; i++)
        sum += length(w.points[i + 1].xyz - w.points[i].xyz);
    return sum;
}

float way_length(SoundWay w)
{
    return way_to(w, w.count);
}

// Whether `w` goes along a surface from bend `i`, the first being 0, to the next.
bool is_along(SoundWay w, uint i, float gap)
{
    uint2 faces = uint2(w.faces[i + 1].y, w.faces[i + 2].x);
    float3 m = face_normal(faces.x);
    float3 leg = w.points[i + 2].xyz - w.points[i + 1].xyz;
    return all(faces != 0) && dot(m, face_normal(faces.y)) > 0.99 && abs(dot(m, leg)) <= 0.03 * length(leg) + 2.0 * gap;
}

// How sound goes around an edge.
struct Corner
{
    float4 terms; ///< the factors of the four terms of `corner_left`
    float4 reach; ///< by term, its argument at a wavelength of 1 m
    float sharp;  ///< more, the more this bend takes
}

// The lanes that work on a wall, which is known by the first bend around it.
static const uint EACH = SIDE_BY_SIDE / BENDS;
/// How far past an edge, and off the wall around it, a ray starts that looks whether the wall goes on, in m:
/// half the shortest wavelength, as sound takes no notice of what is smaller.
static const float PAST = 0.02;

// By bend, its `Corner`, by wall that of a sheet in its place, and by wall the two of `across`. With each, the
// share it leaves of each band.
groupshared Corner corners_of[SIDE_BY_SIDE];
groupshared float left[SIDE_BY_SIDE][BANDS];
static const uint SHEETS = BENDS;
static const uint ACROSS = 2 * BENDS;
// m. Thicker than this, the longest wave takes a wall for solid.
static const float THICK = 2.0 * SPEED / 62.5;
// By wall, how thick it is along the normals of the surfaces at its first bend.
groupshared float thick[2 * BENDS];
// By wall, the other side of the opening that two bends go through, as in `planes`, and the edges it ends in,
// from the first bend. w: 0 for none.
groupshared float4 sides[BENDS];
groupshared float4 across[2 * BENDS];

// The angle of `u` around an edge, from a surface facing along `n` that leads away from it along `along`.
float angle_from(float3 n, float3 along, float3 u, bool seen)
{
    float a = atan2(dot(u, n), dot(u, along));
    return seen && a < -1e-3 ? a + 2.0 * PI : max(a, 0.0);
}

// `angle`, or next to it where a term of `corner_of` has no value but the same on either side.
float off_steps(float angle, float around)
{
    float nearest = abs(angle - PI) < abs(angle + PI - 2.0 * around) ? PI : 2.0 * around - PI;
    return abs(angle - nearest) < 1e-3 ? nearest + 1e-3 : angle;
}

// The edge along unit `e` between surfaces facing along `m` and `n` from `u` to `v`, unit directions from the
// bend to what comes before and after it, which are `before` and `after` m away along the way.
//
// Kouyoumjian and Pathak, "A Uniform Geometrical Theory of Diffraction for an Edge in a Perfectly
// Conducting Surface", 1974, with surfaces that reflect all sound.
//
// What is `seen` past the edge in a straight line goes less than half a turn around it, and only the edge's own
// share counts.
Corner corner_of(float3 u, float3 v, float3 m, float3 n, float3 e, float before, float after, bool seen)
{
    // Both point away from the edge.
    float3 inner = seen ? -m - n : u + v;
    float3 along_m = cross(m, e);
    float3 along_n = cross(n, e);
    along_m *= dot(along_m, inner) < 0.0 ? -1.0 : 1.0;
    along_n *= dot(along_n, inner) < 0.0 ? -1.0 : 1.0;
    // Angles from either face, of all that is open around the edge.
    float around = 2.0 * PI - acos(clamp(dot(along_m, along_n), -1.0, 1.0));
    float from = angle_from(m, along_m, u, seen);
    float to = around - angle_from(n, along_n, v, seen);
    float turn = clamp(to - from, PI + 1e-3, around);
    float sum = min(turn + 2.0 * from, 2.0 * around - PI - 1e-3);
    if (seen)
    {
        turn = off_steps(abs(to - from), around);
        sum = off_steps(to + from, around);
    }
    float steep = saturate(1.0 - pow2(dot(u, e)));
    float apart = sqrt(steep * before * after / max(before + after, 1e-6));
    Corner c;
    float4 angle = float4(turn, turn, sum, sum);
    float4 side = float4(PI, -PI, PI, -PI);
    float4 off = abs(cos(around * round((angle + side) / (2.0 * around)) - 0.5 * angle));
    float4 half_turn = 0.5 * PI / around * (PI + float4(1.0, -1.0, 1.0, -1.0) * angle);
    c.terms = off * cos(half_turn) / sin(half_turn) * PI / (sqrt(2.0) * around);
    c.reach = 2.0 * sqrt(2.0) * apart * off;
    c.sharp = apart * (turn - PI);
    return c;
}

// The share of the energy that `c` leaves at `wavelength`, where `nearer` is how far its edge reaches for
// another next to it.
float corner_left(Corner c, float wavelength, float nearer)
{
    // The auxiliary functions of Fresnel's integrals: Abramowitz and Stegun, 7.3.32 and 7.3.33.
    float4 x = c.reach * (nearer / sqrt(wavelength));
    float4 f = (1.0 + 0.926 * x) / (2.0 + x * (1.792 + x * 3.104));
    float4 g = 1.0 / (2.0 + x * (4.142 + x * (3.492 + x * 6.670)));
    return pow2(dot(c.terms, f)) + pow2(dot(c.terms, g));
}

// What is kept of `old` and a frame's `now`. What was never kept is not read.
float blended(float old, float now, float alpha)
{
    return alpha >= 1.0 ? now : lerp(old, now, alpha);
}

// The shortest way from the listener to a source (the group) around what stands between, and what of
// the sound is left along it, blended into what is kept.
[shader("compute")]
[numthreads(SIDE_BY_SIDE, 1, 1)]
void bend(uint3 group: SV_GroupID, uint lane: SV_GroupIndex)
{
    if (group.x >= root.source_count)
        return;
    if (lane < TRIES)
        shut[lane] = 0;
    GroupMemoryBarrierWithGroupSync();
    SoundSourceGpu s = root.sources[group.x];
    SoundWay* way = root.ways + s.slot;
    float* direct = root.bins + group.x * SOURCE_VALUES + BINS * BIN_VALUES;
    uint held = s.alpha < 1.0 ? way.count : 0;
    uint found = root.found[group.x];
    float gap = max(GAP, ray_clearance(max(max_component(abs(root.listener.xyz)), max_component(abs(s.position)))));
    Sampler rng = Sampler(uint2(s.slot, 0), root.seed, 3);
    bool shortens = rng.next_bits() % ((root.source_count + SHORTENED - 1) / SHORTENED) == 0;
    bool looks = shortens && rng.next() < 0.5;
    uint some = rng.next() < 0.5 ? 0x55555555 : 0xaaaaaaaa;
    float u = rng.next();
    SoundWay w = SoundWay();
    SoundWay other = SoundWay();
    // Only what does not come through goes around, so a source in clear view has nothing to add.
    bool clear = true;
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
        clear = clear && direct[b] >= 1.0;
    if (clear)
    {
        w.points[0] = root.listener;
        w.points[1] = float4(s.position, s.radius);
        w.count = 2;
    }
    [loop]
    for (uint attempt = 0; attempt < TRIES && w.count != 2; attempt++)
    {
        SoundWay next = SoundWay();
        if (attempt < 3)
        {
            // The way from before, or straight. If something has moved into it, the same a little further
            // out. And one of this frame's paths, where there is none yet or a shorter one is looked for.
            if (attempt == 1 && (w.count != 0 || held < 3))
                continue;
            if (attempt == 2 && (found == 0 || (w.count != 0 && !looks)))
                continue;
            next.points[0] = root.listener;
            next.count = 1;
            float4 source = float4(s.position, s.radius);
            if (attempt == 2)
            {
                uint bounce = found & (FIRST_PATHS * STEPS - 1);
                for (uint at = bounce % FIRST_PATHS; at <= bounce; at += FIRST_PATHS)
                    next.points[next.count++] = float4(root.vertices[at].position, 0.0);
            }
            else
            {
                // By where the listener and the source were, if they have moved, as it was open from there.
                for (uint i = 0; i < held; i++)
                {
                    float4 p = way.points[i] + float4(root.shift.xyz, 0.0);
                    bool end = i == 0 || i + 1 == held;
                    if (!end)
                        next.faces[next.count] = way.faces[i];
                    if (!end || (attempt == 0 && any(p.xyz != (i == 0 ? next.points[0] : source).xyz)))
                        next.points[next.count++] = p;
                }
            }
            next.points[next.count++] = source;
            if (attempt == 1)
                next = widened(next);
        }
        else
        {
            // That path made shorter, or else the way there is. A path has the further to go, so it has
            // both turns. Bends side by side take turns, as each goes by where the others are.
            if (!shortens || w.count == 0 || (attempt == 4 && other.count == 0))
                break;
            next = other.count != 0 ? other : w;
            if (!settle(next, next.count == 3 ? ~0u : some << (attempt & 1), u, gap, lane))
                continue;
        }
        follow(next, attempt, lane);
        if (next.count == 0 || next.count > POINTS - 2)
            continue;
        if (attempt == 2 || other.count != 0)
            other = next;
        // A way that is new, or that bends where an end was, is made shorter before another is looked for.
        if (attempt < 3 && (attempt > 0 || next.count > held))
        {
            shortens = true;
            looks = false;
        }
        // Made shorter, a way that is as short may be the nearer to where it will be tight. Another has to
        // sound different to take its place.
        float most = way_length(w) + (other.count == 0 ? gap : -FINE);
        if (w.count == 0 || way_length(next) < most)
            w = next;
    }
    if (lane < w.count)
        // Only what is at an end now has its size.
        way.points[lane] = float4(w.points[lane].xyz, lane == 0 || lane + 1 == w.count ? w.points[lane].w : 0.0);
    if (lane < w.count)
        way.faces[lane] = w.faces[lane];
    float whole = way_length(w);
    uint bends = max(w.count, 2) - 2;
    // Bends with surfaces between them go around one wall. By bend, whether the next is of the same.
    uint joined = 0;
    for (uint i = 0; i + 1 < bends; i++)
        joined |= uint(is_along(w, i, gap)) << i;
    // Four lanes look at each wall, known by the first bend around it: at how thick it is where that is the only
    // bend, and at the other side of the opening where two go through one.
    uint wall = lane / EACH;
    uint part = lane % EACH;
    // Around it, seen from that bend: the points before and after, the surfaces in turn, and the last bend.
    bool first = wall < bends && (wall == 0 || (joined >> wall - 1 & 1) == 0);
    bool twice = first && (joined >> wall & 3) == 1;
    uint end = wall + uint(twice);
    float3 here = first ? w.points[wall + 1].xyz : float3(0.0);
    float4 a = float4(0.0);
    float4 c = float4(0.0);
    float3 faces[3] = { float3(0.0), float3(0.0), float3(0.0) };
    float3 over = float3(0.0);
    bool known = false;
    if (first && (joined >> end & 1) == 0)
    {
        a = float4(w.points[wall].xyz - here, w.points[wall].w);
        c = float4(w.points[end + 2].xyz - here, w.points[end + 2].w);
        over = w.points[end + 1].xyz - here;
        uint3 codes = uint3(w.faces[wall + 1], w.faces[end + 1].y);
        known = all(codes != 0);
        for (uint k = 0; k < 3; k++)
            faces[k] = face_normal(codes[k]);
        // A single sheet has no thickness to look for.
        known = known && dot(faces[0], faces[1]) > -0.99;
    }
    if (lane < 2 * BENDS)
    {
        thick[lane] = THICK;
        across[lane] = float4(0.0);
    }
    GroupMemoryBarrierWithGroupSync();
    if (known && twice && part == 0)
        thick[2 * wall] = abs(dot(faces[0], over));
    bool looks_across = known && twice && part < 2;
    float4 x = float4(0.0);
    // One loop, as each place that calls `meet` holds all of it. First how thick a wall with one bend is, from
    // within along either surface, or what is on the other side of the opening that two bends go through. Then
    // whether the wall goes on there, and whether the way past its edges is open.
    [loop]
    for (uint turn = 0; turn < 3; turn++)
    {
        float3 from = float3(0.0);
        float3 dir = float3(0.0);
        float near = 0.0;
        float far = 0.0;
        if (turn == 0)
        {
            if (known && !twice && part < 2)
            {
                from = -3.0 * gap * (faces[0] + faces[1]);
                dir = -faces[part];
                far = THICK;
            }
            else if (looks_across && part == 0)
            {
                from = 0.5 * over;
                dir = faces[1];
                far = whole;
            }
        }
        else if (turn == 1)
        {
            float4 side = planes[lane - part];
            float3 p, e;
            float3 face = faces[2 * part];
            if (looks_across && is_plane(side) && outside[lane - part] && edge_of(side, float4(face, dot(face, over) * float(part) - gap), gap, p, e))
            {
                x = float4(crossing(p, e, a.xyz, c.xyz), 1.0);
                from = x.xyz + (face - side.xyz) * PAST;
                dir = -face;
                far = 2.0 * PAST;
            }
        }
        else if (known && twice)
        {
            float4 edge = across[2 * wall + part / 2];
            float4 to = (part & 1) == 0 ? a : c;
            if (edge.w > 0.0)
            {
                from = to.xyz;
                dir = unit_and_length(edge.xyz - to.xyz, far);
                near = to.w;
            }
        }
        Met m = Met();
        if (far > 0.0)
            m = meet(from + here, dir, near, far);
        planes[lane] = m.hit ? float4(m.normal, dot(m.normal, from + dir * m.t)) : float4(0.0);
        outside[lane] = m.hit && m.front;
        if (turn == 0 && m.hit && !twice)
            thick[2 * wall + part] = -dot(faces[part], from + dir * m.t);
        if (turn == 0 && twice && part == 0)
            sides[wall] = planes[lane];
        if (turn == 1 && looks_across && m.hit && m.front && dot(m.normal, dir) < -0.9)
            across[2 * wall + part] = x;
        GroupMemoryBarrierWithGroupSync();
    }
    // Then a lane works on a bend, on the sheet in place of a wall, or on an edge of `across`.
    uint i = lane < ACROSS ? lane % BENDS : (lane - ACROSS) / 2;
    uint kind = min(lane / BENDS, 2);
    uint last = i;
    while ((joined >> last & 1) != 0)
        last++;
    bool is_first = i < bends && (i == 0 || (joined >> i - 1 & 1) == 0);
    bool works = i < bends && (kind == 0 || is_first) && (kind < 2 || across[lane % ACROSS].w > 0.0);
    // Both legs past an edge of `across` have to be open.
    uint legs = EACH * i + 2 * (lane & 1);
    if (kind == 2 && (is_plane(planes[legs]) || is_plane(planes[legs + 1])))
        works = false;
    float before = way_to(w, i + 1);
    // Where the wall would stand if it had no thickness.
    float middle = 0.5 * (before + way_to(w, last + 1));
    float longer = 0.0;
    corners_of[lane] = Corner();
    if (works)
    {
        uint to = kind == 0 ? i : last;
        float3 here = w.points[i + 1].xyz;
        float3 u = safe_normalize(w.points[i].xyz - here, float3(0.0));
        float3 v = safe_normalize(w.points[i + 2].xyz - here, float3(0.0));
        // A tight string makes the same angle with the edge on both sides.
        float3 m = safe_normalize(u - v, float3(0.0));
        float3 n = -m;
        uint2 faces = w.faces[i + 1];
        if (all(faces != 0))
        {
            m = face_normal(faces.x);
            n = face_normal(faces.y);
        }
        float3 e = cross(m, n);
        e = safe_normalize(dot(e, e) > 1e-4 ? e : cross(m, u + v), float3(0.0));
        float2 reach = float2(before, whole - before);
        if (kind == 1)
        {
            reach = float2(middle, whole - middle);
            if (last > i)
            {
                here = 0.5 * (here + w.points[last + 1].xyz);
                m = safe_normalize(m - face_normal(w.faces[last + 1].y), m);
            }
            else
            {
                float2 along = float2(thick[2 * i], thick[2 * i + 1]);
                bool rear = along.y < along.x;
                float least = min(along.x, along.y);
                here -= (rear ? n : m) * (least < THICK ? 0.5 * least : 0.0);
                // The way comes from the other side of the surface it leaves along.
                m = rear ? -n : m;
            }
            n = -m;
        }
        if (kind == 2)
        {
            here += across[lane % ACROSS].xyz;
            m = (lane & 1) == 0 ? m : face_normal(w.faces[last + 1].y);
            n = sides[i].xyz;
            e = safe_normalize(cross(m, n), float3(0.0));
        }
        if (kind != 0)
        {
            u = w.points[i].xyz - here;
            v = w.points[to + 2].xyz - here;
        }
        if (kind == 2)
        {
            reach = float2(way_to(w, i) + length(u), whole - way_to(w, to + 2) + length(v));
            longer = reach.x + reach.y;
        }
        corners_of[lane] = corner_of(safe_normalize(u, float3(0.0)), safe_normalize(v, float3(0.0)), m, n, e, reach.x, reach.y, kind == 2);
    }
    GroupMemoryBarrierWithGroupSync();
    // Of two edges, the one that takes less is only as far from its other side as the next is. That gives all
    // edges together the spread of one way. And so do all walls.
    float nearer = 1.0;
    if (works)
    {
        uint other = i - 1;
        if (kind != 0)
        {
            while (other < i && other > 0 && (joined >> other - 1 & 1) != 0)
                other--;
        }
        uint of = kind == 0 ? 0 : SHEETS;
        uint next = kind == 0 ? i + 1 : last + 1;
        float at = kind == 0 ? before : middle;
        float sharp = corners_of[of + i].sharp;
        if (i > 0 && corners_of[of + other].sharp >= sharp)
        {
            float leg = at - way_to(w, i);
            nearer *= leg * whole / max(at * (whole - at + leg), 1e-6);
        }
        if (next < bends && corners_of[of + next].sharp > sharp)
        {
            float leg = way_to(w, next + 1) - at;
            nearer *= leg * whole / max((at + leg) * (whole - at), 1e-6);
        }
        nearer = sqrt(saturate(nearer));
    }
    // Sound that goes along a surface from edge to edge counts once, not as what it reflects too.
    float counts = kind == 0 && last > i ? 0.25 : kind == 2 ? pow2(whole / max(longer, 1e-6)) : 1.0;
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
        left[lane][b] = works ? counts * corner_left(corners_of[lane], SPEED / band_hz(b), nearer) : 0.0;
    GroupMemoryBarrierWithGroupSync();
    if (lane != 0)
        return;
    way.count = w.count;
    float spread = whole > 0.0 ? pow2(length(s.position - root.listener.xyz) / whole) : 1.0;
    // A source where the listener is comes from nowhere.
    float3 toward = safe_normalize(w.points[1].xyz - root.listener.xyz, float3(0.0));
    SoundHeardGpu* kept = root.kept + s.slot;
    float3 arrival = float3(0.0);
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
    {
        float share = w.count != 0 ? spread * air_passed(b, whole) * saturate(1.0 - direct[b]) : 0.0;
        float3 from = toward;
        float passes = 1.0;
        for (uint i = bends; i-- > 0;)
        {
            passes *= left[i][b];
            if (i > 0 && (joined >> i - 1 & 1) != 0)
                continue;
            // Long waves don't tell a wall from a sheet.
            float thin = left[SHEETS + i][b];
            float waves = min(thick[2 * i], thick[2 * i + 1]) * band_hz(b) / SPEED;
            if ((joined >> i & 1) != 0)
                passes *= thin / max(length(float2(thin, passes)), 1e-30);
            else
                passes = lerp(thin, passes, saturate(0.5 * waves));
            // Nor does the other side of an opening as thin add anything.
            uint at = ACROSS + 2 * i;
            at += uint(left[at + 1][b] > left[at][b]);
            float more = left[at][b] * saturate(1.25 * waves - 0.25);
            if (i == 0 && more > 0.0)
            {
                float3 past = w.points[1].xyz + across[at - ACROSS].xyz - root.listener.xyz;
                from = lerp(toward, safe_normalize(past, toward), more / (passes + more));
            }
            share *= passes + more;
            passes = 1.0;
        }
        arrival += from * share;
        kept.around.share[b] = blended(kept.around.share[b], share, s.way_alpha);
    }
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
        kept.around.arrival[k] = blended(kept.around.arrival[k], arrival[k], s.way_alpha);
}

// A bin (x) of a source (y), and after the last the sound that comes straight.
[shader("compute")]
[numthreads(67, 1, 1)]
void resolve(uint3 id: SV_DispatchThreadID)
{
    SoundSourceGpu s = root.sources[id.y];
    float* sums = root.bins + id.y * SOURCE_VALUES + id.x * BIN_VALUES;
    SoundHeardGpu* kept = root.kept + s.slot;
    if (id.x == BINS)
    {
        float r = length(s.position - root.listener.xyz);
        [ForceUnroll]
        for (uint b = 0; b < BANDS; b++)
            kept.direct[b] = blended(kept.direct[b], sums[b] * air_passed(b, r), s.alpha);
        return;
    }
    SoundEchoGpu old = kept.echoes[id.x];
    SoundEchoGpu e = SoundEchoGpu();
    [ForceUnroll]
    for (uint b = 0; b < BANDS; b++)
        e.energy[b] = blended(old.energy[b], sums[b], s.alpha);
    [ForceUnroll]
    for (uint k = 0; k < 3; k++)
        e.arrival[k] = blended(old.arrival[k], sums[BANDS + k], s.alpha);
    kept.echoes[id.x] = e;
}
