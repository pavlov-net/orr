// How the scene carries sound from its sources to a listener, by band: what comes straight through
// whatever stands between (`direct`), and the echoes, as energy over the time they arrive.
//
// Echo paths leave the listener and bounce (`walk`), and every bounce connects to sources
// (`connect`), as sound carries the same energy either way along a path. A frame walks each path
// STEPS bounces and the next one goes on from there, so a frame's work is even and a path can be
// long: the paths are in BLOCKS blocks, where block `b` holds those that bounced `b * STEPS` times
// before. Later blocks hold fewer, the first ones of the block before. `resolve` blends a frame's
// estimate into the ones before it.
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
/// What the bins of one source hold in all, the sum of `direct` after the echoes'.
[Host] static const uint SOURCE_VALUES = (BINS + 1) * BIN_VALUES;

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
    float alpha;       ///< the share of this frame in what is kept
    uint slot;         ///< of what is kept
    uint _pad[2];      ///< padding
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

/// What a listener hears of a source.
struct SoundHeardGpu
{
    float direct[BANDS];     ///< the share that comes straight through what stands between
    SoundEchoGpu echoes[BINS];  ///< by time of arrival
}

/// A bounce of a path: how it goes on from where it is.
struct SoundVertex
{
    float3 position;         ///< render space
    float distance;          ///< m along the path from the listener; 0: the path has ended
    float3 normal;           ///< of the side the path goes on from
    float scattering;        ///< the share that leaves in all directions
    float3 axis;             ///< the direction the rest gathers around
    uint arrival;            ///< the path's first direction, `oct_encode_snorm16`
    uint reflected;          ///< 1 once it has, rather than only passed through surfaces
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

// The share of energy that passes a layer of `mass` kg/m² in band `b`, by the mass law for sound
// that arrives from all directions: a loss of 20 lg(f m) - 47 dB.
float passed(float mass, uint b)
{
    float f = 62.5 * float(1u << b);
    return min(1.0, 50118.72 / pow2(f * mass));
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
                break;
            }
        }
        near = h.t;
        flags |= RAY_FLAG_FORCE_NON_OPAQUE;
    }
    return m;
}

// Whether `meet` from 0 to `far` m meets anything, for less.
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
    x.reflected |= uint(!through);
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
    if (from.distance <= 0.0 || from.reflected == 0)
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
        gain[b] = air_passed(b, r);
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

// What is kept of `old` and a frame's `now`. What was never kept is not read.
float blended(float old, float now, float alpha)
{
    return alpha >= 1.0 ? now : lerp(old, now, alpha);
}

// A bin (x) of a source (y), and the sound that comes straight after the last.
[shader("compute")]
[numthreads(67, 1, 1)]
void resolve(uint3 id: SV_DispatchThreadID)
{
    SoundSourceGpu s = root.sources[id.y];
    float* sums = root.bins + id.y * SOURCE_VALUES + id.x * BIN_VALUES;
    SoundHeardGpu* kept = root.kept + s.slot;
    if (id.x == BINS)
    {
        [ForceUnroll]
        for (uint b = 0; b < BANDS; b++)
            kept.direct[b] = blended(kept.direct[b], sums[b], s.alpha);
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
