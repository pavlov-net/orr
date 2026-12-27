// Light selection and sampling. Directional lights are a reserved share of every vertex's
// candidates, weighted by n.l; the scene's other lights (sphere and rect lights, emissive
// entries and the baked environment) are drawn from a selection CDF into presampled light
// tiles each frame, and vertices take candidates from the tiles. The selection blends
// emitted power with the light feedback of earlier frames, and a view's first vertices may
// also draw from the lights that fed back in a screen tile near them.
module light_sampling;

import orr_shaders.sampling;
import orr_shaders.abi;
import orr_shaders.math;
import orr_color.luminance;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.trace;
import orr_pack.mesh;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.lights;
import orr_scene.material;
import orr_scene.producer;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.bsdf;
import orr_lighting.media;
import orr_lighting.environment;
import orr_lighting.specialize;

// Presampled light tiles: `TILE_COUNT` tiles of `TILE_SIZE` samples, redrawn every frame.
public static const uint TILE_COUNT = 128;
public static const uint TILE_SIZE = 1024;
// Pixels per side of the screen blocks that share one tile in a frame.
static const uint TILE_BLOCK = 8;
// A block's tile moves by this many tiles each frame; odd, so a block visits every tile.
static const uint TILE_FRAME_STEP = 37;

// Share of a vertex's candidates taken from the directional lights, when at least one of
// them lights the vertex and the tiles hold other lights. A path's vertex takes one by a chance of
// its own (`directional_chance`), and weighs its light against its BSDF rays' as if by this share.
static const float DIRECTIONAL_SHARE = 0.5;
// Share of tile samples drawn from the environment when other lights are present.
public static const float ENVIRONMENT_SHARE = 0.25;

// Each frame the selection's feedback weights keep this share of their value and add the
// pixel counts of the frame before.
public static const float FEEDBACK_HISTORY = 0.5;
// Pixels per side of the screen tiles that share one local sampler.
public static const uint LOCAL_TILE = 16;
// Slots one local sampler holds.
public static const uint LOCAL_LIGHTS = 32;
// Entries of a local sampler's table from light to slots, twice its slots so that the table is
// at most half full.
[Host] public static const uint LOCAL_LOOKUP = 64;
// Marks a lookup entry of a light that several slots hold: the entry holds its first slot in
// the low 16 bits and its slot count above them, not a gain.
[Host] public static const uint LOOKUP_RUN = 0x80000000u;
// Samples a view draws every frame of the mixture of each of its local samplers and the light
// tiles, for the vertices that read them ready drawn.
public static const uint LOCAL_DRAWS = 128;

// The offset in pixels of the local samplers' tile grid in path frame `frame` of stream `seed`:
// the grid moves each frame, so the edges between tiles' samplers fall somewhere new.
public uint2 local_tile_offset(uint frame, uint seed)
{
    uint h = hash_combine(seed ^ 0x6c6f6361u, frame);
    return uint2(h, h >> 8) % LOCAL_TILE;
}

// The side in pixels of the square around a pixel that it takes its local sampler from. A tile's
// pixels pick from the same LOCAL_DRAWS samples, and noise they share passes for detail in a
// denoiser: those that read one tile lie scattered among others that read its neighbors.
static const uint LOCAL_SPREAD = 2 * LOCAL_TILE;

// The local sampler of the screen tile `pixel` lies in, among `local`'s, `columns` to a row, in path
// frame `frame` of stream `seed`.
public LocalLights* own_tile_local_lights(LocalLights* local, uint columns, uint frame, uint seed, uint2 pixel)
{
    uint2 t = (pixel + local_tile_offset(frame, seed)) / LOCAL_TILE;
    return local + t.y * columns + t.x;
}

// The local sampler `pixel` of an image of `extent` pixels reads, among `local`'s, `columns` to a
// row, in path frame `frame` of stream `seed`: that of the screen tile of a pixel drawn near it, or
// its own tile's where that one has no share. Null where `local` is.
public LocalLights* tile_local_lights(LocalLights* local, uint columns, uint frame, uint seed, uint2 pixel, uint2 extent)
{
    if (local == nullptr)
        return nullptr;
    uint2 drawn = pcg3d(uint3(pixel, hash_combine(seed ^ 0x73707264u, frame))).xy % LOCAL_SPREAD;
    int2 near = clamp(int2(pixel + drawn) - int(LOCAL_SPREAD / 2), int2(0), int2(extent) - 1);
    LocalLights* l = own_tile_local_lights(local, columns, frame, seed, uint2(near));
    return l.share > 0.0 ? l : own_tile_local_lights(local, columns, frame, seed, pixel);
}

// `LightSample` kinds (bits 0-1), and the kind of a directional candidate.
public static const uint LIGHT_SAMPLE_ENVIRONMENT = 0;
public static const uint LIGHT_SAMPLE_SPHERE = 1;
public static const uint LIGHT_SAMPLE_RECT = 2;
public static const uint LIGHT_SAMPLE_EMISSIVE = 3;
public static const uint LIGHT_SAMPLE_DIRECTIONAL = 4;
// The kind of a candidate of a point light, which a sphere sample of it resolves to: one that
// no ray meets, so next-event estimation weighs it whole.
public static const uint LIGHT_SAMPLE_POINT = 5;
// `LightSample.bits`: the light emits from both faces.
static const uint LIGHT_SAMPLE_TWO_SIDED = 4;
// `LightSample.bits`: the emissive sample's side has a coat or fuzz, which the radiance seen
// along the shadow ray passes through (`emitter_view_layer`).
static const uint LIGHT_SAMPLE_VIEW = 8;
// `LightSample.bits`, and a flag on a resolved candidate's kind: surfaces cast no shadow from the
// sphere, point or rect light (LIGHT_UNSHADOWED), so no ray meets it and no shadow ray is traced
// toward it.
public static const uint LIGHT_SAMPLE_UNSHADOWED = 16;
// `LightSample.bits` of an emissive sample: a point's (`ProducerDesc::points`), a sphere whose
// center is `point`, whose render-space radius `normal` holds as f32 bits and whose place in the
// disc facing the vertex `triangle` holds as 2x16 snorm (`PointCone`). Its direction is drawn at
// resolve, where the disc faces the vertex.
static const uint LIGHT_SAMPLE_ROUND = 32;
// `LightSample.bits` of a sample drawn for a local sampler that holds its light: the light reached
// the tile in the last frame.
static const uint LIGHT_SAMPLE_REACHED = 64;

// What a light candidate counts whose light reached none of its tile's first vertices in the last
// frame. Such a light is likely hidden, and wins less often against those that arrive. Lower makes
// the lights it is wrong about rarer and brighter.
public static const float UNREACHED_WEIGHT = 0.3;

// What lighting's scene pass derives per directional light each frame.
public struct DirectionalState
{
    // Multiplies the disc profile's shape to give its radiance.
    float3 radiance_scale;
    // Luminance of the illuminance at the scene's first focus after the medium: the light's selection
    // weight before n.l.
    float weight;
    // `DISC_TEXTURED`: `textured_disc_integral`; 0 otherwise.
    float3 integral;
    float _pad0;
    // The medium's transmittance from the focus toward the light.
    float3 transmittance;
    float _pad1;
}

// Selection state of one emissive list entry: its list of clusters, in the order of its
// cooked set's tree for an instance entry, with a fixed-point CDF over them.
public struct EmissiveSelection
{
    // Probability that a tile sample comes from this entry.
    float probability;
    // Positions in its list; 0 for none.
    uint count;
    // Nodes of its cooked set's tree; 0 without one.
    uint node_count;
    uint _pad;
    // Per position: the inclusive sum of the weights in fixed point, the last 0xffffffff. A
    // position's probability is its step over 0xffffffff; a step of 0 is never drawn.
    uint* cdf;
    // Per position: an instance entry's mesh cluster in a cooked set, its cluster id in a
    // gathered list; null for a producer entry, whose position is the cluster's index in its
    // batch.
    uint* clusters;
    // A cooked set's (mesh cluster, position), ascending by cluster; null for a gathered list,
    // which hits search in `clusters`.
    uint2* index;
    // The cooked set's SetNode heap, mesh space.
    uint8_t* nodes;
}

// One presampled light sample, 40 B, in render space. Its density includes the selection
// probability: per m² of the light for rect and emissive samples, per sr (stored negated)
// for the environment; a sphere sample holds the sphere, whose point is drawn at resolve, or a
// point light, and an emissive point's (LIGHT_SAMPLE_ROUND) its sphere and its place in the disc.
public struct LightSample
{
    // Environment: unit direction. Sphere, point: center. Rect, emissive: a point on the light;
    // an emissive point's center.
    float3 point;
    // Octahedral 2x16 snorm: the normal of the side that emits (rect, emissive); an emissive
    // point's render-space radius as f32 bits.
    uint normal;
    // Emitted radiance, nits, or a point light's intensity, cd: shared-exponent rgb
    // (`pack_rgb9e5`), times 2^(bits 8-15 - 128). A sphere's, point's or rect's unshaped.
    uint radiance;
    // Environment: -(probability per sr). Rect, emissive: probability per m². Sphere, point,
    // emissive point: the light's selection probability. 0: no sample.
    float pdf;
    // The light's feedback id (`feedback_environment`).
    uint light;
    // Bits 0-1: LIGHT_SAMPLE_*. Bit 2: LIGHT_SAMPLE_TWO_SIDED. Bit 3: LIGHT_SAMPLE_VIEW. Bit 4:
    // LIGHT_SAMPLE_UNSHADOWED. Bit 5: LIGHT_SAMPLE_ROUND. Bit 6: LIGHT_SAMPLE_REACHED.
    // Bits 8-15: the radiance exponent + 128. A sphere's radius is its light's.
    uint bits;
    // Emissive: the position drawn in its entry's list; 0 for other lights.
    uint position;
    // Emissive: the triangle drawn in the position's cluster, or an emissive point's place in its
    // disc as 2x16 snorm; 0 for other lights.
    uint triangle;
}

// The scene's light set as lighting's scene pass leaves it each frame.
public struct LightSetGpu
{
    SceneRoot* scene;
    EnvironmentGpu* environment;
    // By LightId; valid for the lights in `directional_ids`.
    DirectionalState* directional;
    // The scene's directional lights in LightId order.
    uint* directional_ids;
    // Selection weights over the candidates (sphere and rect lights by LightId, then the
    // emissive list), as inclusive sums.
    float* cdf;
    // By LightId: probability that a tile sample comes from that sphere or rect light.
    float* light_probability;
    // By emissive list entry.
    EmissiveSelection* emissive;
    // Null until a scene pass finds something a tile sample can name (`light_tiles`).
    LightSample* tiles;
    // Per feedback id, the pixels whose feedback named it this frame; the next scene pass
    // reads and clears them.
    uint* feedback_counts;
    // Shadow rays this frame past `SHADOW_CANDIDATES` non-opaque candidates; the next scene
    // pass reads and clears it.
    uint* shadow_overflows;
    // Reference walks this frame that reached `PathRoot.sss_max_steps`, then reference photon
    // map deposits this frame that found their map full; the next scene pass reads and clears
    // them.
    uint* reference_counts;
    uint directional_count;
    uint candidate_count;
    // The last value of `cdf`.
    float candidate_total;
    // Probability that a tile sample comes from the environment.
    float environment_probability;
    // rgb: the summed illuminance at the scene's first focus, after the medium, of every directional
    // light.
    float4 directional_illuminance;
    uint frame;
    // Sphere and rect lights with non-zero power: paths' BSDF rays look for their proxies.
    uint local_lights;
    // Producer entries whose PTLAS instance takes MASK_PARTICLE rays: with none, no ray is
    // traced for particles alone.
    uint particle_entries;
    uint _pad0;
}

// Counts and statistics of one frame's scene pass, read back by the CPU.
public struct LightSetStats
{
    SkyStats sky;
    uint directional_lights;
    // Sphere and rect lights with non-zero power.
    uint local_lights;
    // Emissive entries with a non-zero selection probability.
    uint emissive_entries;
    // Clusters in their CDFs.
    uint emissive_clusters;
    float environment_probability;
    // Pixels whose feedback named a light in the frame before.
    uint feedback_pixels;
    // Shadow rays of the frame before that met more non-opaque candidates than they multiply.
    uint shadow_overflows;
    // Reference walks of the frame before that reached their step cap.
    uint capped_walks;
    // Reference photon map deposits of the frame before that found their map full.
    uint photon_overflows;
}

// One slot of a local sampler: a light that fed back in its tile, or for an emissive entry a
// range of its list's positions, and the probability of drawing it.
public struct LocalLight
{
    // Feedback id.
    uint id;
    // An emissive entry's positions `first`..`first + count`; 0 and 1 for other lights.
    uint first;
    uint count;
    // Inclusive fixed-point sum over the slots, the last 0xffffffff.
    uint cdf;
    // The slot's probability over the probability the light's own distribution gives its
    // range: what a point's density in the light takes for the slot's.
    float gain;
}

// The lights that fed back in one screen tile of a view in its last frame, as a selection,
// refined toward the tile's surfaces where an entry's cooked set has a tree.
public struct LocalLights
{
    // Sorted by light, then first position.
    LocalLight lights[LOCAL_LIGHTS];
    uint count;
    // Probability that a tile-light candidate of the tile's first vertices comes from here.
    float share;
    // The gain of the environment's slot, 0 where no slot holds it.
    float environment_gain;
    // Share of the directional light the tile's first vertices took in the last frame that reached
    // them, as an estimate of at least `SEEN_MIN` and less than 1: a half where they took none. A
    // pixel reads its own tile's, as the one it draws its lights from may lie across a shadow's edge.
    float directional_seen;
    // The tile's surfaces this frame, where a slot's entry holds a tree: a sphere around their
    // points (render space, radius in w; radius below 0 for none or not bounded) and a cone
    // around their normals (axis, cosine of its half angle in w).
    float4 receiver;
    float4 normal;
    // Open-addressed hash table from feedback id to slots, probed linearly from
    // `local_lookup_index`, empty entries NO_LIGHT: per light its id, then the gain of its one
    // slot, or for a light that several slots hold `LOOKUP_RUN`, their count and its first slot.
    uint2 lookup[LOCAL_LOOKUP];
    // What the view draws for the tile's vertices this frame, where it draws it and the sampler has
    // a share (`local_draw`).
    LightSample samples[LOCAL_DRAWS];
}

// A receiver of next-event estimation.
public struct NeeVertex
{
    // Render space.
    float3 position;
    // The shading normal; zero for a point in a medium, which every direction lights.
    float3 normal;
    // The pixel the path belongs to; it picks the tile.
    uint2 pixel;
    // The local sampler the pixel reads (`tile_local_lights`), or null.
    LocalLights* local;
    // `directional_share` at `normal`: every candidate reads them.
    float share;
    float total;
}

// One light candidate at a vertex, before visibility.
public struct ResolvedLightSample
{
    // Unit direction from the vertex toward the light.
    float3 dir;
    // Distance to the light's surface; +inf for the environment and directional lights.
    float distance;
    // Incident radiance along `dir`: 0 when the light faces away; a directional light's
    // carries the medium's transmittance at the scene's first focus. A point light's is its illuminance
    // on a surface facing it.
    float3 radiance;
    // Density per sr of this candidate in the vertex's mixture, or a point light's probability
    // in it; 0 when there is none.
    float pdf;
    // LIGHT_SAMPLE_*, a sphere's, point's or rect's with LIGHT_SAMPLE_UNSHADOWED.
    uint kind;
    // LIGHT_SAMPLE_DIRECTIONAL: the light's LightId; otherwise its feedback id, or NO_LIGHT
    // without a candidate.
    uint light;
    // Emissive: the position in its entry's list and the triangle in its cluster; 0 for
    // other lights.
    uint position;
    uint triangle;
    // Emissive: LIGHT_SAMPLE_VIEW, the radiance not yet through the side's coat and fuzz.
    bool view;
    // Rect, sphere, point, emissive: the point on the light, render space.
    float3 point;
    // Whether its light reached the vertex's tile in the last frame, as far as known.
    bool reached;
}

// Root of the scene pass over directional lights.
public struct DirectionalRoot
{
    SceneRoot* scene;
    DirectionalState* states;
    uint* ids;
    // The pass writes `directional_count` and `directional_illuminance`.
    LightSetGpu* set;
    // The scene's first focus in render space.
    float4 focus;
}

// 1 - cos and sin of a cone's half angle, accurate for small cones.
struct Cone
{
    float one_minus_cos;
    float sin_max;

    __init(float angular_radius)
    {
        float h = sin(0.5 * angular_radius);
        one_minus_cos = 2.0 * h * h;
        sin_max = sin(angular_radius);
    }
}

// A direction drawn uniformly from the cone around unit `axis` with 1 - cos of its half
// angle `one_minus_cos`.
float3 cone_direction(float3 axis, float one_minus_cos, float2 u)
{
    float3 t, b;
    orthonormal_basis(axis, t, b);
    return normalize(from_local(sample_cone(u, one_minus_cos), t, b, axis));
}

// Squared distance from the disc center of direction `dir`, on the unit disc, or a value above
// 1 outside the disc.
float disc_r2(LightGpu l, float3 dir)
{
    float3 s = cross(l.direction, dir);
    float sin_max = Cone(l.radius).sin_max;
    return dot(l.direction, dir) > 0.0 ? dot(s, s) / (sin_max * sin_max) : 2.0;
}

// Neckel and Labs (1994) fifth-order limb darkening at 680, 550 and 440 nm for Rec.2020's
// red, green and blue, center intensity 1, at `mu` = cos of the angle from the disc normal.
float3 limb_darkening(float mu)
{
    float3 a0 = float3(0.34685, 0.26073, 0.15248);
    float3 a1 = float3(1.37539, 1.27428, 1.38517);
    float3 a2 = float3(-2.04425, -1.30352, -1.49615);
    float3 a3 = float3(2.70493, 1.47085, 1.99886);
    float3 a4 = float3(-1.94290, -0.96618, -1.48155);
    float3 a5 = float3(0.55999, 0.26384, 0.44119);
    return a0 + mu * (a1 + mu * (a2 + mu * (a3 + mu * (a4 + mu * a5))));
}

// The disc mean of `limb_darkening`, 2 x integral of I(mu) mu dmu.
static const float3 LIMB_DARKENING_MEAN = float3(0.835987476, 0.800152857, 0.759599952);

// Right and up axes of a disc as seen from a receiver looking along its direction.
void disc_frame(LightGpu l, out float3 right, out float3 up)
{
    float3 axis = l.direction;
    up = l.up - dot(l.up, axis) * axis;
    if (dot(up, up) > 1e-12)
    {
        up = normalize(up);
        right = cross(axis, up);
    }
    else
    {
        orthonormal_basis(axis, right, up);
    }
}

// Unscaled radiance of a `Textured` disc at point `p` of the unit disc (+x right, +y up):
// albedo x the sum over its `lit_by` lights of E_i max(0, n.l_i) / pi, with n the sphere
// normal there.
float3 textured_shape(SceneRoot* scene, LightGpu l, float3 right, float3 up, float2 p)
{
    float mu = sqrt(max(0.0, 1.0 - dot(p, p)));
    float3 n = p.x * right + p.y * up - mu * l.direction;
    float3 lit = float3(0.0);
    for (uint i = 0; i < 4; i++)
    {
        uint j = l.lit_by[i];
        if (j >= scene.light_capacity)
            continue;
        LightGpu s = scene.lights[j];
        if (s.kind == LIGHT_DIRECTIONAL && s.disc != DISC_TEXTURED)
            lit += s.color * max(0.0, dot(n, s.direction));
    }
    if (l.albedo.index == IMAGE_NONE)
        return lit * INV_PI;
    Texture2D<float4> albedo = l.albedo.get_nonuniform<Texture2D<float4>>();
    uint2 size;
    albedo.GetDimensions(size.x, size.y);
    float2 q = float2(0.5 + 0.5 * p.x, 0.5 - 0.5 * p.y) * float2(size) - 0.5;
    int2 i0 = int2(floor(q));
    float2 f = q - float2(i0);
    int2 last = int2(size) - 1;
    float3 a00 = albedo.Load(int3(clamp(i0, 0, last), 0)).rgb;
    float3 a10 = albedo.Load(int3(clamp(i0 + int2(1, 0), 0, last), 0)).rgb;
    float3 a01 = albedo.Load(int3(clamp(i0 + int2(0, 1), 0, last), 0)).rgb;
    float3 a11 = albedo.Load(int3(clamp(i0 + int2(1, 1), 0, last), 0)).rgb;
    float3 a = lerp(lerp(a00, a10, f.x), lerp(a01, a11, f.x), f.y);
    return a * lit * INV_PI;
}

// The fixed 64-point disc pattern: 4 rings at the Gauss-Legendre nodes in r^2 (equal area),
// 16 angles each, every other ring turned by half a step. Returns the point and its weight;
// the weights sum to 1.
float2 disc_point(uint k, out float weight)
{
    static const float RING_R2[4] = { 0.0694318442, 0.3300094782, 0.6699905218, 0.9305681558 };
    static const float RING_WEIGHT[4] = { 0.1739274226, 0.3260725774, 0.3260725774, 0.1739274226 };
    uint ring = k >> 4;
    float phi = TWO_PI * (float(k & 15) + 0.5 * float(ring & 1)) / 16.0;
    weight = RING_WEIGHT[ring] / 16.0;
    return sqrt(RING_R2[ring]) * float2(cos(phi), sin(phi));
}

// Illuminance the `Textured` directional light `index` of the scene emits before the medium
// when its illuminance is zero: the integral of its unscaled radiance over the disc's cone,
// weighted by the cosine to its axis, over the 64-point pattern. Lighting's scene pass calls
// this; scene compute kernels call it for the same value.
public float3 textured_disc_integral(SceneRoot* scene, uint index)
{
    LightGpu l = scene.lights[index];
    float3 right, up;
    disc_frame(l, right, up);
    float3 sum = float3(0.0);
    for (uint k = 0; k < 64; k++)
    {
        float weight;
        float2 p = disc_point(k, weight);
        sum += weight * textured_shape(scene, l, right, up, p);
    }
    float sin_max = Cone(l.radius).sin_max;
    return PI * sin_max * sin_max * sum;
}

// Radiance scale per channel of a light's disc, so that the cosine-weighted integral of its
// radiance over the cone is its illuminance; for a `Textured` disc with zero illuminance the
// scale is 1, so the disc emits `integral`.
float3 radiance_scale(LightGpu l, float3 integral)
{
    float sin_max = Cone(l.radius).sin_max;
    float projected = PI * sin_max * sin_max;
    switch (l.disc)
    {
    case DISC_LIMB_DARKENED:
        return l.color / (projected * LIMB_DARKENING_MEAN);
    case DISC_TEXTURED:
        if (all(l.color == 0.0))
            return float3(1.0);
        return select(integral > 0.0, l.color / integral, float3(0.0));
    default:
        return l.color / projected;
    }
}

// Illuminance a directional light emits before the medium, with `integral` its disc's
// `textured_disc_integral`: the integral for a `Textured` light of zero illuminance, else its
// illuminance.
float3 emitted_illuminance(LightGpu l, float3 integral)
{
    return l.disc == DISC_TEXTURED && all(l.color == 0.0) ? integral : l.color;
}

// The state of directional light `index` at the focus, with `transmittance` the medium's
// toward it, and in `focus_illuminance` its illuminance there.
DirectionalState directional_state(SceneRoot* scene, uint index, float3 transmittance, out float3 focus_illuminance)
{
    LightGpu l = scene.lights[index];
    DirectionalState s = {};
    s.integral = l.disc == DISC_TEXTURED ? textured_disc_integral(scene, index) : float3(0.0);
    s.radiance_scale = radiance_scale(l, s.integral);
    focus_illuminance = emitted_illuminance(l, s.integral) * transmittance;
    s.weight = luminance_rec2020(focus_illuminance);
    s.transmittance = transmittance;
    return s;
}

static groupshared float3 directional_sums[64];
static groupshared uint directional_flags[64];

// The scene pass over directional lights for one 64-lane workgroup: every directional
// light's state, their LightIds in order, and their summed focus illuminance.
public void directional_pass<M : IMedium>(DirectionalRoot r, uint lane)
{
    SceneRoot* s = r.scene;
    float3 sum = float3(0.0);
    uint count = 0;
    for (uint base = 0; base < s.light_capacity; base += 64)
    {
        uint i = base + lane;
        bool directional = i < s.light_capacity && s.lights[i].kind == LIGHT_DIRECTIONAL;
        if (directional)
        {
            float3 dir = s.lights[i].direction;
            float3 t = medium_transmittance<M>(s.medium, r.focus.xyz, dir, positive_infinity());
            float3 e;
            r.states[i] = directional_state(s, i, t, e);
            sum += e;
        }
        directional_flags[lane] = directional ? 1 : 0;
        GroupMemoryBarrierWithGroupSync();
        uint before = 0;
        uint chunk = 0;
        for (uint k = 0; k < 64; k++)
        {
            before += k < lane ? directional_flags[k] : 0;
            chunk += directional_flags[k];
        }
        if (directional)
            r.ids[count + before] = i;
        count += chunk;
        GroupMemoryBarrierWithGroupSync();
    }
    directional_sums[lane] = sum;
    GroupMemoryBarrierWithGroupSync();
    for (uint k = 32; k > 0; k >>= 1)
    {
        if (lane < k)
            directional_sums[lane] += directional_sums[lane + k];
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0)
    {
        r.set.directional_count = count;
        r.set.directional_illuminance = float4(directional_sums[0], 0.0);
    }
}

// Radiance of directional light `id`'s disc in direction `dir`, before the medium; 0 outside
// it.
public float3 disc_radiance(LightSetGpu* set, uint id, float3 dir)
{
    LightGpu l = set.scene.lights[id];
    float r2 = disc_r2(l, dir);
    if (r2 > 1.0)
        return float3(0.0);
    float3 shape;
    switch (l.disc)
    {
    case DISC_LIMB_DARKENED:
        shape = limb_darkening(sqrt(max(0.0, 1.0 - r2)));
        break;
    case DISC_TEXTURED:
    {
        float3 right, up;
        disc_frame(l, right, up);
        float2 p = float2(dot(dir, right), dot(dir, up)) / Cone(l.radius).sin_max;
        shape = textured_shape(set.scene, l, right, up, p);
        break;
    }
    default:
        shape = float3(1.0);
        break;
    }
    return shape * set.directional[id].radiance_scale;
}

// Radiance of directional light `id`'s disc in direction `dir` reaching `position` through the
// linked medium `M`. Next-event estimation and BSDF hits both call this.
public float3 directional_disc<M : IMedium>(LightSetGpu* set, uint id, float3 position, float3 dir)
{
    float3 l = disc_radiance(set, id, dir);
    if (all(l == 0.0))
        return l;
    return l * medium_transmittance<M>(set.scene.medium, position, dir, positive_infinity());
}

// How far f32 rounding moves a drawn direction across its cone's axis, and the cross product that
// measures it in `disc_r2`: 5 and 2 roundings of unit components, on 3 axes.
static const float DISC_ROUNDING = 1.7320508 * 7.0 * 5.9604645e-8;

// A direction drawn uniformly from directional light `l`'s cone, with its density per sr. Draws
// stop short of the rim by what rounding could carry past it, where `directional_pdf` is 0.
public float3 directional_sample(LightGpu l, float2 u, out float pdf)
{
    Cone c = Cone(l.radius);
    pdf = cone_pdf(c.one_minus_cos);
    u.x = min(u.x, 1.0 - 2.0 * DISC_ROUNDING / c.sin_max);
    return cone_direction(l.direction, c.one_minus_cos, u);
}

// Density of `directional_sample` for light `l` in direction `dir`.
public float directional_pdf(LightGpu l, float3 dir)
{
    return disc_r2(l, dir) <= 1.0 ? cone_pdf(Cone(l.radius).one_minus_cos) : 0.0;
}

// Radiance of a primary sky pixel looking along `dir` from `eye`, beyond the scene's
// `near_range`: the linked environment `E`, which carries the medium past it, and the scene's
// domes, plus every directional disc through the linked medium `M` from it on. Media apply adds
// the froxels' term over the first `near_range`.
public float3 sky_radiance<E : IEnvironment, M : IMedium>(LightSetGpu* set, float3 eye, float3 dir)
{
    float3 l = E.radiance(set.scene.environment, dir, eye) + scene_domes(set.scene, dir);
    float3 from = eye + dir * set.scene.near_range;
    for (uint k = 0; k < set.directional_count; k++)
        l += directional_disc<M>(set, set.directional_ids[k], from, dir);
    return l;
}

// Directional light `id`'s weight at a vertex with shading normal `normal`.
public float directional_weight(LightSetGpu* set, uint id, float3 normal)
{
    float w = set.directional[id].weight;
    if (any(normal != 0.0))
        w *= max(0.0, dot(normal, set.scene.lights[id].direction));
    return w;
}

// Whether a tile sample can name a light. A scene that has held no sphere or rect light, no
// emissive list entry and no environment that may radiate has no tiles: `LightSetGpu.tiles` is
// null.
public bool light_tiles(LightSetGpu* set)
{
    return set.environment_probability > 0.0 || set.candidate_total > 0.0;
}

// Share of a vertex's candidates drawn from directional lights, and the sum of their
// weights there.
public float directional_share(LightSetGpu* set, float3 normal, out float total)
{
    total = 0.0;
    for (uint k = 0; k < set.directional_count; k++)
        total += directional_weight(set, set.directional_ids[k], normal);
    if (!(total > 0.0))
        return 0.0;
    return light_tiles(set) ? DIRECTIONAL_SHARE : 1.0;
}

// The chance by which a vertex takes its directional candidate over the rest of its light, where
// they would bring it `directional` and `rest` unshadowed and the directional light reaches such
// vertices with probability `seen`: the one that makes the variance of the light taken, relative
// to the square of the light that arrives, least on average over whether the directional light
// does. Unshadowed directional light gives 1 where there is no other, and tends to 0 with
// `seen` elsewhere, so a tile in shadow draws the light that reaches it.
public float directional_chance(float directional, float rest, float seen)
{
    if (!(rest > 0.0))
        return 1.0;
    float d = directional / (directional + rest);
    float a = sqrt(seen) * d;
    float b = sqrt(seen * (1.0 - d) * (1.0 - d) + 1.0 - seen);
    return a / (a + b);
}

// The least `LocalLights.directional_seen`: a light that misses every vertex of a tile in one frame
// may not in the next, and those that draw it seldom would weigh it many times over.
public static const float SEEN_MIN = 0.05;
// The vertices the light is taken to have reached, and as many to have missed, beside a tile's own.
// So few leave a tile it reaches everywhere near 1, where nearly every vertex draws it: each that
// draws the far fainter rest in its place is a dark pixel in full light.
public static const float SEEN_PRIOR = 0.1;

// The second word of a pixel's light feedback: the camera distance of its first vertex, 0 for
// none, whether that vertex took a directional light, and whether the light reached it.
// The last two are FED_DIRECTIONAL and FED_SEEN in `vertex`, whose other bits it drops.
// `fed_distance`, `fed_directional` and `fed_seen` read the word; the distance loses its last bit.
public uint fed_word(float distance, uint vertex)
{
    return (asuint(distance) & ~FED_BITS) | (vertex & FED_BITS);
}

public float fed_distance(uint word)
{
    return asfloat(word & ~FED_BITS);
}

public bool fed_directional(uint word)
{
    return (word & FED_DIRECTIONAL) != 0;
}

public bool fed_seen(uint word)
{
    return (word & FED_SEEN) != 0;
}

// The sign and the last bit of the distance, whose sign is never set.
public static const uint FED_DIRECTIONAL = 1u << 31;
public static const uint FED_SEEN = 1;
public static const uint FED_BITS = FED_DIRECTIONAL | FED_SEEN;

// Probability that a vertex with `normal` draws directional light `id`, among all its
// candidates.
public float directional_probability(LightSetGpu* set, float3 normal, uint id)
{
    float total;
    float share = directional_share(set, normal, total);
    return share > 0.0 ? share * directional_weight(set, id, normal) / total : 0.0;
}

// Shared-exponent radiance, rounded at random by `u`, and its exponent byte (`LightSample.bits` 8-15).
uint2 encode_radiance(float3 c, float u)
{
    float m = max(c.r, max(c.g, c.b));
    if (!(m > 0.0) || !isfinite(m))
        return uint2(0, 128);
    int e = int((asuint(m) >> 23) & 0xff) - 127;
    // 2^-k and 2^k stay normal f32s, which the encode and decode scale by.
    int k = clamp(e - 14, -126, 127);
    return uint2(pack_rgb9e5(c * exp2(float(-k)), u), uint(k + 128));
}

float3 decode_radiance(LightSample s)
{
    int k = int((s.bits >> 8) & 0xff) - 128;
    return unpack_rgb9e5(s.radiance) * exp2(float(k));
}

// A sample of `light` drawn with `u`, which also rounds its radiance: its channels keep their values
// over samples, where each alone holds them to the steps of the brightest one's exponent.
LightSample light_sample(uint kind, uint light, float3 point, float3 normal, float3 radiance, float pdf, float2 u)
{
    uint2 r = encode_radiance(radiance, pcg_float(asuint(u.x) ^ pcg(asuint(u.y))));
    LightSample s;
    s.point = point;
    s.normal = oct_encode_snorm16(normal);
    s.radiance = r.x;
    s.pdf = pdf;
    s.light = light;
    s.bits = kind | (r.y << 8);
    s.position = 0;
    s.triangle = 0;
    return s;
}

// The balance weight of a candidate of LIGHT_SAMPLE_* `kind` and density `pdf` against a scatter
// that draws its direction with density `scatter_pdf`: whole for a point light and a light
// surfaces cast no shadow from, which no ray meets.
public float nee_weight(uint kind, float pdf, float scatter_pdf)
{
    bool unmet = kind == LIGHT_SAMPLE_POINT || (kind & LIGHT_SAMPLE_UNSHADOWED) != 0;
    return mis_balance(pdf, unmet ? 0.0 : scatter_pdf);
}

// `x` x `total`, kept below `total`.
public float below(float x, float total)
{
    return min(x * total, asfloat(asuint(total) - 1));
}

// The luminance of the light cluster `c` of producer entry `producer`'s batch emits
// (`cluster_light`) through the entry's render-space placement, or point `c` of a point entry
// (`point_light`); 0 where its group hides it.
public float producer_cluster_weight(SceneRoot* s, uint producer, uint c)
{
    ProducerGpu p = s.producers[producer];
    ProducerBatch b = s.batches[producer];
    if (may2(MAY2_POINTS) && b.points != 0)
    {
        float area;
        float y = luminance_rec2020(point_light(s, producer, c, area));
        return y > 0.0 ? y : 0.0;
    }
    ProducerClusterGpu k = b.clusters[c];
    uint material = producer_material(p, k);
    Placement pl;
    if (material == MATERIAL_NONE || !producer_render_placement(s, p, pl))
        return 0.0;
    float area;
    float y = luminance_rec2020(cluster_light(s, b, k, material, pl.linear, area));
    return y > 0.0 ? y : 0.0;
}

// What section material `material` emits per channel on its front, or with `back` from a back
// of its own, and none from a back without one. Light sampling takes the back of a
// double-sided surface without one from its front (`LIGHT_SAMPLE_TWO_SIDED`).
float3 side_light_emission(SceneRoot* s, uint material, bool back)
{
    MaterialGpu* m = s.materials + material;
    if (!back)
        return material_light_emission(m);
    if ((m.flags & MATERIAL_HAS_BACK) != 0)
        return material_light_emission(s.materials + m.back);
    return float3(0.0);
}

// Probability that light sampling takes the side of section material `material` that `back`
// names: 1 for its front unless it has a back of its own, whose sides it takes by their
// emission's luminance.
float side_probability(SceneRoot* s, uint material, bool back)
{
    MaterialGpu* m = s.materials + material;
    if ((m.flags & MATERIAL_HAS_BACK) == 0)
        return back ? 0.0 : 1.0;
    float f = luminance_rec2020(side_light_emission(s, material, false));
    float b = luminance_rec2020(side_light_emission(s, material, true));
    if (!(f + b > 0.0))
        return 0.0;
    return (back ? b : f) / (f + b);
}

// Probability of position `p` of an entry's list among all of it: its fixed-point step.
public float list_step(EmissiveSelection e, uint p)
{
    return float(range_mass(e, p, 1)) / 4294967295.0;
}

// The mass of positions `first`..`first + count` of an entry's list, fixed point.
public uint range_mass(EmissiveSelection e, uint first, uint count)
{
    return e.cdf[first + count - 1] - (first > 0 ? e.cdf[first - 1] : 0u);
}

// The position of an instance entry's list that holds the cluster of cluster id `id`, mesh
// cluster `mesh_cluster`, or its count where none does: a lower bound on a cooked set's index,
// a search of a gathered list.
public uint list_position(EmissiveSelection e, uint id, uint mesh_cluster)
{
    if (e.index != nullptr)
    {
        uint lo = 0;
        uint hi = e.count;
        while (lo < hi)
        {
            uint mid = (lo + hi) / 2;
            if (e.index[mid].x < mesh_cluster)
                lo = mid + 1;
            else
                hi = mid;
        }
        return lo < e.count && e.index[lo].x == mesh_cluster ? e.index[lo].y : e.count;
    }
    for (uint k = 0; k < e.count; k++)
    {
        if (e.clusters[k] == id)
            return k;
    }
    return e.count;
}

// The PTLAS instance and cluster id that rays meet position `p` of emissive entry `entry`
// on, its triangle count and, on a copy, its first alpha-tested triangle. A copy's cluster on
// an animated part of a copy holding a part run is traced by that run's part instance.
public bool list_cluster(SceneRoot* s, EmissiveSelection e, uint entry, uint p, out uint instance_index, out uint cluster_id, out uint triangles, out uint alpha_first)
{
    instance_index = 0;
    cluster_id = 0;
    triangles = 0;
    alpha_first = 0;
    EmissiveGpu g = s.emissive[entry];
    if (g.kind == EMISSIVE_PRODUCER)
    {
        ProducerBatch b = s.batches[g.source];
        if (p >= emitted_clusters(b))
            return false;
        instance_index = s.producer_base + g.source;
        cluster_id = p;
        triangles = b.clusters[p].tri_count;
        return true;
    }
    uint slot = g.source;
    InstanceGpu inst = traced_record(s, slot);
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    cluster_id = e.index != nullptr ? mesh_cluster_id(s, mesh, e.clusters[p]) : e.clusters[p];
    ClusterRef r = s.clusters[cluster_id];
    Cluster c = load_cluster(r.page, r.local);
    instance_index = cluster_instance(s, slot, inst, mesh, c);
    triangles = c.tri_count;
    alpha_first = c.alpha_first;
    return true;
}

// Sample of emissive entry `entry` from its list positions `first`..`first + count`, the entry
// chosen with `probability`: a position by its fixed-point step from `bits.x`, a triangle
// uniform by index from `bits.y`, a point uniform in it from `u`, and the side light leaves:
// the front, or a side of a surface with a back of its own by the luminance of each side's
// emission, from the rest of `bits.y`. A triangle's front face winds counter-clockwise. The
// density is that of the point among the entry's whole list, whatever range drew it, and the
// sample carries what a ray sees at the point, on the side that faces the way it leaves: what
// the surface emits there, in the share a presence layer shows and none where an alpha test
// leaves a hole, which only the triangles traversal tests take, and the share of a chain fade
// the copy's nearer step shows.
LightSample emissive_sample<S : ISurfaces>(LightSetGpu* set, uint entry, uint first, uint count, uint2 bits, float2 u, float probability)
{
    SceneRoot* s = set.scene;
    EmissiveSelection e = set.emissive[entry];
    LightSample none = {};
    if (count == 0 || first + count > e.count)
        return none;
    uint base = first > 0 ? e.cdf[first - 1] : 0u;
    uint mass = range_mass(e, first, count);
    if (mass == 0)
        return none;
    uint p = first + upper_bound(e.cdf + first, count, base + mulhi(bits.x, mass));
    if (may2(MAY2_POINTS))
    {
        EmissiveGpu owner = s.emissive[entry];
        if (owner.kind == EMISSIVE_PRODUCER && s.batches[owner.source].points != 0)
            return point_sample<S>(set, entry, owner.source, p, u, probability * list_step(e, p));
    }
    uint instance_index, cluster_id, triangles, alpha_first;
    if (!list_cluster(s, e, entry, p, instance_index, cluster_id, triangles, alpha_first) || triangles == 0)
        return none;
    uint triangle = mulhi(bits.y, triangles);
    // The side drawn from what is left of `bits.y` once the triangle took its share, where the
    // section has a back of its own (`emissive_at`).
    uint fraction = bits.y * triangles;
    float su = sqrt(u.x);
    float2 bary = float2(u.y * su, su - u.y * su);
    return emissive_at<S>(set, entry, p, instance_index, cluster_id, triangles, alpha_first, triangle, fraction, bary, probability, u);
}

// Sample of triangle `triangle` of the `triangles` of position `p` of emissive entry `entry`,
// which rays meet on instance `instance_index` and cluster `cluster_id` (`list_cluster`, with its
// first alpha-tested triangle `alpha_first`), at barycentrics `bary`, the entry chosen with
// `probability`: `emissive_sample` past its draws. A section with a back of its own shows it where
// `fraction` falls below the back's share of 2^32; `u` dithers the radiance's rounding.
LightSample emissive_at<S : ISurfaces>(LightSetGpu* set, uint entry, uint p, uint instance_index, uint cluster_id, uint triangles, uint alpha_first, uint triangle, uint fraction, float2 bary, float probability, float2 u)
{
    SceneRoot* s = set.scene;
    EmissiveSelection e = set.emissive[entry];
    LightSample none = {};
    TracedTriangle t;
    if (!traced_triangle(s, instance_index, cluster_id, triangle, false, t))
        return none;
    float3 n;
    float area = traced_area(t, n);
    if (!(area > 0.0))
        return none;
    MaterialGpu* section = s.materials + t.material;
    bool back = false;
    float side = 1.0;
    if ((section.flags & MATERIAL_HAS_BACK) != 0)
    {
        side = side_probability(s, t.material, true);
        back = float(fraction) < side * 4294967296.0;
        side = back ? side : 1.0 - side;
    }
    float3 facing = back ? -n : n;
    SurfaceInput i = emitter_input(s, t, triangle, bary, -facing);
    MaterialGpu* own = s.materials + i.material;
    float3 emitted = decal_emission(surface_decals(i), shown_emission<S>(i));
    bool tested;
    EmissiveGpu held = s.emissive[entry];
    if (held.kind == EMISSIVE_PRODUCER)
        tested = producer_tested(s.producers[held.source], section);
    else
    {
        tested = (section.flags & MATERIAL_ALPHA_TESTED) != 0 && triangle >= alpha_first;
        SlotStateGpu st = s.slot_state[held.source];
        emitted *= step_presence(st, chain_near(st));
    }
    // A presence layer's and an alpha test's coverage is the section material's on both sides.
    SurfaceInput c = i;
    c.material = t.material;
    c.surface = section.surface;
    c.data = consumer_data(s, section);
    bool presence = (section.flags & MATERIAL_PRESENCE) != 0;
    if (presence || tested)
    {
        float present = S.coverage(c, presence, false);
        emitted *= presence ? saturate(present) : present;
    }
    float pdf = probability * list_step(e, p) / float(triangles) / area * side;
    LightSample r = light_sample(LIGHT_SAMPLE_EMISSIVE, s.light_capacity + entry, i.position, facing, emitted, pdf, u);
    r.position = p;
    r.triangle = triangle;
    if ((section.flags & (MATERIAL_DOUBLE_SIDED | MATERIAL_HAS_BACK)) == MATERIAL_DOUBLE_SIDED)
        r.bits |= LIGHT_SAMPLE_TWO_SIDED;
    if (may2(MAY2_COATED_EMITTERS) && (own.lobes & (MATERIAL_LOBE_COAT | MATERIAL_LOBE_FUZZ)) != 0)
        r.bits |= LIGHT_SAMPLE_VIEW;
    return r;
}

// Sample of point `v` of point entry `producer`, of emissive entry `entry`, drawn with
// `probability`: its place in the disc that will face the vertex, uniform from `u`, and what a ray
// sees there: its emission (`point_emission`) times its opacity (`point_opacity`). The density per
// sr is drawn at resolve (LIGHT_SAMPLE_ROUND).
LightSample point_sample<S : ISurfaces>(LightSetGpu* set, uint entry, uint producer, uint v, float2 u, float probability)
{
    return point_at<S>(set, entry, producer, v, sample_disk_concentric(u), probability, u);
}

// `point_sample` at place `q` in the disc; `u` dithers the radiance's rounding.
LightSample point_at<S : ISurfaces>(LightSetGpu* set, uint entry, uint producer, uint v, float2 q, float probability, float2 u)
{
    SceneRoot* s = set.scene;
    LightSample none = {};
    float3 center;
    float radius;
    if (!render_point(s, producer, v, false, center, radius))
        return none;
    float3 emitted = point_emission<S>(s, producer, v, q) * point_opacity(s, producer, v, q);
    LightSample r = light_sample(LIGHT_SAMPLE_EMISSIVE, s.light_capacity + entry, center, float3(0.0, 0.0, 1.0), emitted, probability, u);
    r.normal = asuint(radius);
    r.position = v;
    r.triangle = pack_snorm2x16(q);
    r.bits |= LIGHT_SAMPLE_ROUND;
    return r;
}

// The emitter hit a ray from `from` along unit `dir` finds on point `v` of point entry `producer`:
// facing the ray at the center's distance, its density such that `nee_emissive_pdf` gives the
// density per sr `point_sample` draws `dir` with, the point's step times cos / (π sin²) over the
// cone toward the sphere, with cos the angle `dir` makes with the cone's axis and sin its half
// angle's sine. No emitter where light sampling never draws the point or `dir` leaves its cone.
public EmitterHit point_emitter_hit(LightSetGpu* set, uint producer, uint v, float3 from, float3 dir)
{
    SceneRoot* s = set.scene;
    uint entry = s.producers[producer].emissive;
    float3 center;
    float radius;
    if (v >= set.emissive[entry].count || !render_point(s, producer, v, false, center, radius))
        return no_emitter();
    PointCone k;
    if (!point_cone(center, radius, from, k))
        return no_emitter();
    float cos_axis = dot(dir, k.axis);
    if (!(cos_axis > 0.0) || cos_axis * cos_axis < 1.0 - k.sin_max * k.sin_max)
        return no_emitter();
    EmitterHit h;
    h.light = s.light_capacity + entry;
    h.position = v;
    h.point = from + dir * k.distance;
    h.normal = -dir;
    // Per unit area at the hit, which `nee_emissive_pdf` turns back to per sr.
    h.density = list_step(set.emissive[entry], v) * point_cone_density(k, cos_axis) / (k.distance * k.distance);
    return h;
}

// In `coords`, the coordinates of `v` along edges `e1` and `e2`, by least squares in their plane
// (so exact for `v` in it, for any angle between them); false where the edges are parallel.
bool plane_coords(float3 e1, float3 e2, float3 v, out float2 coords)
{
    float size = unit_factor(max(abs(e1), abs(e2)));
    e1 *= size;
    e2 *= size;
    v *= size;
    float d11 = dot(e1, e1);
    float d12 = dot(e1, e2);
    float d22 = dot(e2, e2);
    float v1 = dot(v, e1);
    float v2 = dot(v, e2);
    float det = d11 * d22 - d12 * d12;
    coords = float2(d22 * v1 - d12 * v2, d11 * v2 - d12 * v1) / det;
    return det > 0.0;
}

// What the coat and fuzz of emissive candidate `c`'s side pass of its emission toward the
// vertex, whose medium has IOR `exterior_ior`: the `Bsdf.emission_layer` of a BSDF ray along
// `c.dir`. The point's barycentrics come back from the traced corners it was drawn from, to
// rounding.
public float3 emitter_view_layer<S : ISurfaces>(LightSetGpu* set, ResolvedLightSample c, float exterior_ior)
{
    // No sample is drawn with LIGHT_SAMPLE_VIEW where no emitter has a coat or fuzz.
    if (!may2(MAY2_COATED_EMITTERS))
        return float3(1.0);
    SceneRoot* s = set.scene;
    uint entry = c.light - s.light_capacity;
    uint instance_index, cluster_id, triangles, alpha_first;
    TracedTriangle t;
    if (!list_cluster(s, set.emissive[entry], entry, c.position, instance_index, cluster_id, triangles, alpha_first)
        || !traced_triangle(s, instance_index, cluster_id, c.triangle, false, t))
        return float3(0.0);
    float3 p0 = traced_point(t, float2(0.0));
    float2 bary;
    plane_coords(traced_point(t, float2(1.0, 0.0)) - p0, traced_point(t, float2(0.0, 1.0)) - p0, c.point - p0, bary);
    SurfaceInput i = emitter_input(s, t, c.triangle, bary, c.dir);
    GSurface g = S.emitter_surface(i);
    return bsdf_emission_layer(g.bsdf, g.normal, g.geometric_normal, -c.dir, exterior_ior);
}

// What a ray finds of the emissive list on the side of a traced triangle it hit: the entry's
// feedback id, the position, the render-space point and the unit normal of the side shown, and
// the point's density per m^2 among its entry's list, before the light's selection; 0 where
// light sampling never draws it: a far chain step, a cluster outside the list, a step of 0,
// or a side it takes no light from.
public struct EmitterHit
{
    uint light;
    uint position;
    float density;
    float3 point;
    float3 normal;
}

// The emitter hit at barycentrics `bary` of triangle `primitive` of cluster `cluster_id` on
// PTLAS instance `instance_index`, its side shown being its back with `back`.
public EmitterHit emitter_hit(LightSetGpu* set, uint instance_index, uint cluster_id, uint primitive, float2 bary, bool back)
{
    uint entry, p, triangles;
    TracedTriangle t;
    if (!emitter_entry(set, instance_index, cluster_id, entry, p, triangles) || !traced_triangle(set.scene, instance_index, cluster_id, primitive, false, t))
        return no_emitter();
    float3 n;
    float area = traced_area(t, n);
    return emitter_on(set, entry, p, triangles, t.material, area, n, traced_point(t, bary), back);
}

// `emitter_hit` of a ray's hit `sh` on PTLAS instance `instance_index`, cluster `cluster_id`,
// whose triangle as light sampling reads it is `traced`.
public EmitterHit emitter_hit_of(LightSetGpu* set, SurfaceHit sh, HitTriangle traced, uint instance_index, uint cluster_id)
{
    uint entry, p, triangles;
    if (!emitter_entry(set, instance_index, cluster_id, entry, p, triangles))
        return no_emitter();
    return emitter_on(set, entry, p, triangles, sh.section, traced.area, traced.normal, traced.position, sh.swapped);
}

// A hit on no point light sampling draws.
public EmitterHit no_emitter()
{
    EmitterHit h = EmitterHit();
    h.light = NO_LIGHT;
    return h;
}

// The emissive entry whose list may hold cluster `cluster_id` on PTLAS instance
// `instance_index`, the cluster's position `p` in it and the cluster's triangle count. False
// where light sampling draws no point of the cluster.
bool emitter_entry(LightSetGpu* set, uint instance_index, uint cluster_id, out uint entry, out uint p, out uint triangles)
{
    SceneRoot* s = set.scene;
    entry = 0;
    p = 0;
    triangles = 0;
    uint producer;
    if (hit_producer(s, instance_index, producer))
    {
        ProducerBatch b = s.batches[producer];
        if (cluster_id >= emitted_clusters(b))
            return false;
        entry = s.producers[producer].emissive;
        p = cluster_id;
        triangles = b.clusters[cluster_id].tri_count;
    }
    else
    {
        uint copy;
        if (!hit_copy(s, instance_index, copy) || (copy & COPY_FAR) != 0)
            return false;
        InstanceGpu inst = traced_record(s, copy);
        ModelGpu* model = s.models + inst.model;
        uint pool;
        uint element = traced_element(s, instance_index, cluster_id, copy, s.meshes + model.mesh, pool);
        // A shape mesh's sections are never ranked as emissive: copies that emit keep their own
        // clusters.
        MeshGpu* mesh = cluster_mesh(s, model, element).mesh;
        ClusterRef r = s.clusters[cluster_id];
        Cluster c = load_cluster(r.page, r.local);
        if (mesh.emissive.count == 0 || inst.first_emissive == NO_EMISSIVE)
            return false;
        uint rank = mesh.emissive.ranks[c.section];
        if (rank >= inst.emissive_count)
            return false;
        entry = inst.first_emissive + rank;
        p = list_position(set.emissive[entry], cluster_id, r.mesh_cluster);
        triangles = c.tri_count;
    }
    return p < set.emissive[entry].count && triangles > 0;
}

// The emitter hit at position `p` of emissive entry `entry`'s list, on one of its cluster's
// `triangles` triangles, of section material `material`, render-space `area` and unit front-face
// normal `n`, at render-space `point`, its back shown with `back`.
EmitterHit emitter_on(LightSetGpu* set, uint entry, uint p, uint triangles, uint material, float area, float3 n, float3 point, bool back)
{
    SceneRoot* s = set.scene;
    float side = side_probability(s, material, back);
    EmitterHit h;
    h.light = s.light_capacity + entry;
    h.position = p;
    h.point = point;
    h.normal = back ? -n : n;
    h.density = area > 0.0 ? list_step(set.emissive[entry], p) / float(triangles) / area * side : 0.0;
    return h;
}

// Sample of sphere, point or rect light `id` from `u`, the light chosen with `probability`:
// one that `candidate` weighs, so a sphere is a `sphere_light`.
LightSample local_sample(LightSetGpu* set, uint id, float2 u, float probability)
{
    LightGpu l = set.scene.lights[id];
    if (l.kind == LIGHT_RECT)
    {
        float3 n = cross(l.edge_x, l.edge_y);
        float area = length(n);
        float3 x = l.position + (u.x - 0.5) * l.edge_x + (u.y - 0.5) * l.edge_y;
        LightSample rect = light_sample(LIGHT_SAMPLE_RECT, id, x, n / area, l.color, probability / area, u);
        rect.bits |= (l.flags & LIGHT_UNSHADOWED) != 0 ? LIGHT_SAMPLE_UNSHADOWED : 0;
        return rect;
    }
    float r2;
    float3 radiance = l.color;
    if (l.kind == LIGHT_SPHERE)
        sphere_light(l, r2, radiance);
    LightSample sphere = light_sample(LIGHT_SAMPLE_SPHERE, id, l.position, float3(0.0, 0.0, 1.0), radiance, probability, u);
    sphere.bits |= (l.flags & LIGHT_UNSHADOWED) != 0 ? LIGHT_SAMPLE_UNSHADOWED : 0;
    return sphere;
}

// The environment's feedback id. Sphere and rect lights take their LightId, and emissive
// entries the light capacity plus their entry, so an entry's id and the environment's are a
// frame's: an entry's moves when the light table grows, and the environment's when that or the
// emissive list does.
public uint feedback_environment(LightSetGpu* set)
{
    return set.candidate_count;
}

// Probability that a tile sample comes from the light with feedback id `id`.
public float global_selection(LightSetGpu* set, uint id)
{
    if (id == feedback_environment(set))
        return set.environment_probability;
    uint lights = set.scene.light_capacity;
    return id < lights ? set.light_probability[id] : set.emissive[id - lights].probability;
}

// The entry of a local sampler's lookup table where the probe for feedback id `id` starts: a
// Fibonacci hash, which spreads consecutive ids apart, its top bits indexing the table.
public uint local_lookup_index(uint id)
{
    return (id * 0x9E3779B1u) >> (32 - firstbitlow(LOCAL_LOOKUP));
}

// The gain of the slot of local sampler `local` that holds position `position` of the light with
// feedback id `id`, 0 where no slot does. A light that one slot holds has the slot's gain in its
// lookup entry: one slot covers the whole light, and callers pass positions inside it. A light
// that several slots hold, an emissive entry `refine` split, has its slots searched by first
// position.
public float local_gain(LocalLights* local, uint id, uint position)
{
    uint h = local_lookup_index(id);
    uint2 e = uint2(NO_LIGHT, 0);
    [loop]
    for (uint i = 0; i < LOCAL_LOOKUP; i++)
    {
        e = local.lookup[h];
        if (e.x == NO_LIGHT || e.x == id)
            break;
        h = (h + 1) % LOCAL_LOOKUP;
    }
    if (e.x != id)
        return 0.0;
    if ((e.y & LOOKUP_RUN) == 0)
        return asfloat(e.y);
    // Only emissive entries split.
    if (!may(MAY_EMISSIVE))
        return 0.0;
    uint first = e.y & 0xffffu;
    uint lo = first;
    uint hi = first + ((e.y & ~LOOKUP_RUN) >> 16);
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        if (local.lights[mid].first <= position)
            lo = mid + 1;
        else
            hi = mid;
    }
    if (lo == first)
        return 0.0;
    LocalLight k = local.lights[lo - 1];
    return position - k.first < k.count ? k.gain : 0.0;
}

// Probability that a tile-light candidate of a vertex reading `local` (null for none) is
// position `position` of the light with feedback id `id` (0 for lights without positions), over
// the probability the light's own distribution gives the position: the local sampler's slot
// gain in its share, and the light's global selection in the rest.
float light_selection(LightSetGpu* set, LocalLights* local, uint id, uint position)
{
    float g = global_selection(set, id);
    if (local == nullptr)
        return g;
    return local.share * local_gain(local, id, position) + (1.0 - local.share) * g;
}

// `light_selection` of the environment.
float environment_selection(LightSetGpu* set, LocalLights* local)
{
    float g = set.environment_probability;
    if (local == nullptr)
        return g;
    return local.share * local.environment_gain + (1.0 - local.share) * g;
}

// Sample of the light with feedback id `id` from `bits` and `u`, the light chosen with
// `probability`; an emissive entry draws from its list positions `first`..`first + count`.
public LightSample tile_light_sample<S : ISurfaces>(LightSetGpu* set, uint id, uint first, uint count, uint2 bits, float4 u, float probability)
{
    if (id == feedback_environment(set))
    {
        float pdf;
        float3 d = environment_sample(set.environment, float3(u.z, u.xy), pdf);
        return light_sample(LIGHT_SAMPLE_ENVIRONMENT, id, d, float3(0.0, 0.0, 1.0),
                            environment_map(set.environment, d), -probability * pdf, u.xy);
    }
    uint lights = set.scene.light_capacity;
    if (id < lights)
    {
        if (may(MAY_LOCAL_LIGHTS))
            return local_sample(set, id, u.xy, probability);
    }
    else if (may(MAY_EMISSIVE))
        return emissive_sample<S>(set, id - lights, first, count, bits, u.xy, probability);
    LightSample none = {};
    return none;
}

// Tile sample `index` of `frame`, drawn from the light set's selection.
public LightSample presample_light<S : ISurfaces>(LightSetGpu* set, uint index, uint frame)
{
    uint4 h0 = pcg4d(uint4(index, frame, 0x6c69u, 1u));
    uint4 h1 = pcg4d(uint4(index, frame, 0x6c69u, 2u));
    float x = unit_float(h0.x);
    float4 u = float4(unit_float(h1.x), unit_float(h1.y), unit_float(h1.z), unit_float(h1.w));
    float env = set.environment_probability;
    uint id = feedback_environment(set);
    if (!(x < env))
    {
        float total = set.candidate_total;
        if (!(total > 0.0))
        {
            LightSample none = {};
            return none;
        }
        id = upper_bound(set.cdf, set.candidate_count, below((x - env) / (1.0 - env), total));
    }
    uint lights = set.scene.light_capacity;
    uint count = id >= lights && id != feedback_environment(set) ? set.emissive[id - lights].count : 0;
    return tile_light_sample<S>(set, id, 0, count, h0.zw, u, global_selection(set, id));
}

// A sample of local sampler `local`: a slot by its fixed-point step from `pick`, then a sample
// of its range, with the density of its point alone (the light chosen with probability 1).
LightSample local_sample<S : ISurfaces>(LightSetGpu* set, LocalLights* local, uint pick, uint2 bits, float4 u)
{
    uint n = min(local.count, LOCAL_LIGHTS);
    uint target = mulhi(pick, 0xffffffffu);
    uint lo = 0;
    uint hi = n - 1;
    while (lo < hi)
    {
        uint mid = (lo + hi) / 2;
        if (local.lights[mid].cdf > target)
            hi = mid;
        else
            lo = mid + 1;
    }
    LocalLight k = local.lights[lo];
    return tile_light_sample<S>(set, k.id, k.first, k.count, bits, u, 1.0);
}

// A sample of the mixture of local sampler `local` (null for none) and the light set, with its
// density there (`light_selection`): the sampler's by `pick`, `bits` and `u` where `choice` in
// [0, 1) falls in its share, else sample `index` of the light tiles, or none where the set has
// no tiles.
public LightSample mixture_sample<S : ISurfaces>(LightSetGpu* set, LocalLights* local, float choice, uint index, uint pick, uint2 bits, float4 u)
{
    bool drawn = local != nullptr && choice < local.share && local.count > 0;
    LightSample s = LightSample();
    if (drawn)
        s = local_sample<S>(set, local, pick, bits, u);
    else if (light_tiles(set))
        s = set.tiles[index];
    if (local != nullptr && s.pdf != 0.0)
    {
        s.pdf *= light_selection(set, local, s.light, s.position) / (drawn ? 1.0 : global_selection(set, s.light));
        bool environment = (s.bits & 3) == LIGHT_SAMPLE_ENVIRONMENT;
        if (local.count > 0 && (environment ? local.environment_gain : local_gain(local, s.light, s.position)) > 0.0)
            s.bits |= LIGHT_SAMPLE_REACHED;
    }
    return s;
}

// Entry `index` of `local.samples`, one of LOCAL_DRAWS evenly spaced over the mixture of `local`
// and the light tiles.
public LightSample local_draw<S : ISurfaces>(LightSetGpu* set, LocalLights* local, uint index, inout Sampler rng)
{
    float choice = (float(index) + rng.next()) / float(LOCAL_DRAWS);
    uint pick = rng.next_bits();
    uint2 bits = uint2(rng.next_bits(), rng.next_bits());
    float4 u = rng.next4();
    return mixture_sample<S>(set, local, choice, mulhi(pick, TILE_COUNT * TILE_SIZE), pick, bits, u);
}

// Adds one pixel whose feedback names `id` to the scene's feedback counts.
public void count_feedback(LightSetGpu* set, uint id)
{
    InterlockedAdd(set.feedback_counts[id], 1u);
}

// Experiment: a surface that ready-drawn samples are resampled for, with a rough stand-in for its
// BSDF: Lambert's and a GGX lobe.
public struct DrawSurface
{
    float3 position;
    float3 normal;
    float3 wo;
    float diffuse;
    float specular;
    float a2;

    // The light the resolved sample `c` brings.
    public float target(ResolvedLightSample c)
    {
        float cos_l = dot(normal, c.dir);
        float f = 0.0;
        if (cos_l > 0.0)
        {
            f += diffuse * INV_PI * cos_l;
            if (specular > 0.0)
            {
                float nh = saturate(dot(normal, normalize(wo + c.dir)));
                float d = nh * nh * (a2 - 1.0) + 1.0;
                f += specular * a2 / (PI * d * d * 4.0 * max(dot(normal, wo), 0.05));
            }
        }
        return f * luminance_rec2020(c.radiance);
    }
}

public DrawSurface draw_surface(GSurface g, float3 eye)
{
    DrawSurface s;
    float base = luminance_rec2020(g.bsdf.base_color);
    float a = max(g.bsdf.specular_roughness * g.bsdf.specular_roughness, 0.05);
    s.position = g.position;
    s.normal = g.normal;
    s.wo = normalize(eye - g.position);
    s.diffuse = base * (1.0 - g.bsdf.metalness);
    s.specular = lerp(0.04, base, g.bsdf.metalness);
    s.a2 = a * a;
    return s;
}

// The share of a resampled draw that takes any sample offered: the surfaces around take the draw
// too, and what lies in the dark for one may light another.
static const float RESAMPLE_ANY = 0.1;

// One ready-drawn sample being resampled for a `DrawSurface`.
public struct ResampledDraw
{
    // Kept by weight, and by chance alone, each with its weight.
    LightSample kept;
    float kept_weight;
    LightSample any;
    float any_weight;
    float sum;
    uint count;

    public static ResampledDraw none()
    {
        ResampledDraw r;
        r.kept = LightSample();
        r.kept_weight = 0.0;
        r.any = LightSample();
        r.any_weight = 0.0;
        r.sum = 0.0;
        r.count = 0;
        return r;
    }

    // Offers `s`, drawn `drawn` times as often as its density says, by the uniforms `keep`; `point`
    // draws its point, and `seen` is how much of its light is thought to arrive.
    [mutating]
    public void add(LightSetGpu* set, DrawSurface at, LightSample s, float drawn, float2 point, float2 keep, float seen)
    {
        ResolvedLightSample c = resolve_light_sample(set, s, at.position, point);
        float w = c.pdf > 0.0 ? seen * at.target(c) / (c.pdf * drawn) : 0.0;
        if (!(w > 0.0) || !isfinite(w))
            w = 0.0;
        sum += w;
        count++;
        if (keep.x * sum < w)
        {
            kept = s;
            kept_weight = w;
        }
        if (keep.y * float(count) < 1.0)
        {
            any = s;
            any_weight = w;
        }
    }

    // The sample kept of those offered, by the uniform `u`, which says how often it is drawn over its
    // density (`drawn_ratio`). An offered sample's own draw may already differ from its density,
    // which its bits hold.
    public LightSample finish(float u)
    {
        bool takes_any = !(sum > 0.0) || u < RESAMPLE_ANY;
        LightSample s = takes_any ? any : kept;
        float w = takes_any ? any_weight : kept_weight;
        // How likely the sample was to be kept, times as many as were offered.
        float ratio = sum > 0.0 ? (1.0 - RESAMPLE_ANY) * w * float(count) / sum + RESAMPLE_ANY : 1.0;
        s.bits = (s.bits & 0xffff) | ratio_bits(ratio * drawn_ratio(s));
        return s;
    }
}

public ResolvedLightSample no_candidate()
{
    ResolvedLightSample r;
    r.dir = float3(0.0, 0.0, 1.0);
    r.distance = 0.0;
    r.radiance = float3(0.0);
    r.pdf = 0.0;
    r.kind = LIGHT_SAMPLE_ENVIRONMENT;
    r.light = NO_LIGHT;
    r.point = float3(0.0);
    r.position = 0;
    r.triangle = 0;
    r.view = false;
    r.reached = true;
    return r;
}

// The cone a sphere of squared radius `r2` subtends from `d2` m² from its center, as 1 - the
// cosine of its half angle; false from inside the sphere, or where the cone is narrower than f32
// holds and so has no density: samples, densities and references all agree on that, so BSDF rays
// take such a light whole.
bool sphere_cone(float r2, float d2, out float one_minus_cos)
{
    one_minus_cos = 0.0;
    if (!(d2 > r2))
        return false;
    float sin2 = r2 / d2;
    one_minus_cos = sin2 / (1.0 + sqrt(1.0 - sin2));
    return one_minus_cos >= F32_MIN_NORMAL;
}

// Bits 16-31 of `LightSample.bits` for a sample drawn `ratio` times as often as its density says:
// its logarithm in 1/1024ths, from 2^-32 on. 0 stands for 1.
public uint ratio_bits(float ratio)
{
    return uint(clamp(round((log2(ratio) + 32.0) * 1024.0), 1.0, 65535.0)) << 16;
}

// How often sample `s` is drawn over what its density says.
public float drawn_ratio(LightSample s)
{
    uint k = s.bits >> 16;
    return k == 0 ? 1.0 : exp2(float(k) / 1024.0 - 32.0);
}

// Light sample `s` of `set` seen from `x`: a sphere's point is drawn here with `u`, uniform
// over the cone the sphere subtends. The density is the sample's, without the vertex's
// directional share. A sphere, point or rect light's radiance is shaped along the way it leaves
// toward `x`.
public ResolvedLightSample resolve_light_sample(LightSetGpu* set, LightSample s, float3 x, float2 u)
{
    if (s.pdf == 0.0)
        return no_candidate();
    ResolvedLightSample r = no_candidate();
    uint kind = s.bits & 3;
    uint unshadowed = may2(MAY2_UNSHADOWED_LIGHTS) ? s.bits & LIGHT_SAMPLE_UNSHADOWED : 0;
    r.kind = kind | unshadowed;
    r.light = s.light;
    r.position = s.position;
    r.triangle = s.triangle;
    r.view = (s.bits & LIGHT_SAMPLE_VIEW) != 0;
    float3 l = decode_radiance(s);
    if (kind == LIGHT_SAMPLE_ENVIRONMENT)
    {
        r.dir = s.point;
        r.distance = positive_infinity();
        r.radiance = l;
        r.pdf = -s.pdf;
        return r;
    }
    if (may(MAY_LOCAL_LIGHTS) && kind == LIGHT_SAMPLE_SPHERE)
    {
        LightGpu* light = set.scene.lights + s.light;
        if (light.kind == LIGHT_POINT)
        {
            float3 v = s.point - x;
            float d2 = dot(v, v);
            if (!(d2 > 0.0))
                return no_candidate();
            r.kind = LIGHT_SAMPLE_POINT | unshadowed;
            r.dir = unit_and_length(v, r.distance);
            r.point = s.point;
            r.radiance = l * light_shaping(light, -r.dir) / d2;
            r.pdf = s.pdf;
            return r;
        }
        float3 to_center = s.point - x;
        float d2 = dot(to_center, to_center);
        float r2 = light.radius * light.radius;
        float one_minus_cos;
        if (!sphere_cone(r2, d2, one_minus_cos))
            return no_candidate();
        float3 axis = to_center * rsqrt(d2);
        r.dir = cone_direction(axis, one_minus_cos, u);
        float b = dot(to_center, r.dir);
        float3 h = to_center - b * r.dir;
        r.distance = b - sqrt(max(0.0, r2 - dot(h, h)));
        r.point = x + r.dir * r.distance;
        r.radiance = l * light_shaping(light, -r.dir);
        r.pdf = s.pdf * cone_pdf(one_minus_cos);
        return r;
    }
    if (may2(MAY2_POINTS) && (s.bits & LIGHT_SAMPLE_ROUND) != 0)
    {
        // The point's place in the disc facing `x`, at the ray's nearest approach to its center.
        PointCone k;
        if (!point_cone(s.point, asfloat(s.normal), x, k))
            return no_candidate();
        float cos_axis;
        r.dir = point_direction(k, unpack_snorm2x16(s.triangle), cos_axis);
        r.distance = k.distance * cos_axis;
        r.point = x + r.dir * r.distance;
        r.radiance = l;
        r.pdf = s.pdf * point_cone_density(k, cos_axis);
        r.triangle = 0;
        return r;
    }
    float3 v = s.point - x;
    float d2 = dot(v, v);
    if (!(d2 > 0.0))
        return no_candidate();
    r.dir = unit_and_length(v, r.distance);
    r.point = s.point;
    float cos_light = -dot(oct_decode_snorm16(s.normal), r.dir);
    if (cos_light == 0.0)
        return no_candidate();
    bool lit = cos_light > 0.0 || (s.bits & LIGHT_SAMPLE_TWO_SIDED) != 0;
    r.radiance = lit ? l : float3(0.0);
    if (kind == LIGHT_SAMPLE_RECT && lit)
        r.radiance *= light_shaping(set.scene.lights + s.light, -r.dir);
    r.pdf = s.pdf * d2 / abs(cos_light);
    return r;
}

// The tile that pixel `pixel`'s block reads in `frame`.
public uint light_tile(uint2 pixel, uint frame)
{
    uint2 b = pixel / TILE_BLOCK;
    return (pcg(b.x | (b.y << 16)) + frame * TILE_FRAME_STEP) % TILE_COUNT;
}

// The receiver at `position` with shading normal `normal`, for pixel `pixel` and local sampler
// `local`.
public NeeVertex nee_vertex(LightSetGpu* set, float3 position, float3 normal, uint2 pixel, LocalLights* local)
{
    float total;
    float share = directional_share(set, normal, total);
    NeeVertex v = { position, normal, pixel, local, share, total };
    return v;
}

// A directional light chosen from `pick` by weight x n.l at a vertex with shading normal
// `normal`, whose weights there sum to `total`, and a direction in its cone from `u`; its density
// is `probability`, the directional lights' share of the mixture, times the light's and the
// direction's. Its radiance is the mean luminance of the light's disc: a vertex that takes the
// light evaluates `disc_radiance` along it.
ResolvedLightSample directional_draw(LightSetGpu* set, float3 normal, float total, float probability, uint pick, float2 u)
{
    float target = unit_float(pick) * total;
    uint id = NO_LIGHT;
    float w = 0.0;
    float sum = 0.0;
    for (uint k = 0; k < set.directional_count; k++)
    {
        uint j = set.directional_ids[k];
        float wj = directional_weight(set, j, normal);
        if (wj > 0.0)
        {
            id = j;
            w = wj;
            if (target < sum + wj)
                break;
        }
        sum += wj;
    }
    ResolvedLightSample r = no_candidate();
    float cone_pdf;
    r.dir = directional_sample(set.scene.lights[id], u, cone_pdf);
    r.distance = positive_infinity();
    r.radiance = float3(set.directional[id].weight * cone_pdf);
    r.pdf = probability * w / total * cone_pdf;
    r.kind = LIGHT_SAMPLE_DIRECTIONAL;
    r.light = id;
    return r;
}

// One next-event candidate for vertex `v`: with the vertex's directional share, a directional
// light chosen by weight x n.l and a direction in its cone; otherwise a light candidate
// (`light_candidate`). The density is the candidate's in the vertex's whole mixture. Draws five
// sampler dimensions.
public ResolvedLightSample nee_candidate<S : ISurfaces>(LightSetGpu* set, NeeVertex v, inout Sampler rng)
{
    float choice = rng.next();
    if (choice < v.share)
        return nee_directional_draw(set, v, rng);
    return light_candidate<S>(set, v, (choice - v.share) / (1.0 - v.share), rng);
}

// `nee_candidate` given that it draws a directional light, its density still the whole
// mixture's. Draws four sampler dimensions.
public ResolvedLightSample nee_directional_draw(LightSetGpu* set, NeeVertex v, inout Sampler rng)
{
    uint pick = rng.next_bits();
    rng.dimension += 2;
    float2 u = rng.next2();
    return directional_draw(set, v.normal, v.total, v.share, pick, u);
}

// The sample `pick` falls on among those its view drew for vertex `v`'s local sampler
// (`local_draw`) where `LOCAL` and `local_sampler` hold and the sampler has a share, else in the
// vertex's light tile; none without light tiles.
public LightSample nee_tile_sample<let LOCAL : bool>(LightSetGpu* set, NeeVertex v, bool local_sampler, uint pick)
{
    // `v.local` is read only where the local sampler is on: a pointer the kernel's form makes a
    // constant null would reach Metal as a member access of `nullptr_t`.
    if (LOCAL && local_sampler && v.local != nullptr && v.local.share > 0.0)
        return v.local.samples[mulhi(pick, LOCAL_DRAWS)];
    if (light_tiles(set))
        return set.tiles[light_tile(v.pixel, set.frame) * TILE_SIZE + mulhi(pick, TILE_SIZE)];
    return LightSample();
}

// The point a sphere's sample `s` takes in its cone (`resolve_light_sample`), drawn from `rng`
// and kept to 16 bits a lane so a first light's record (`FirstLight`) holds it exactly; none for
// other lights. One sampler dimension.
public uint nee_sample_point(LightSample s, inout Sampler rng)
{
    if (!(may(MAY_LOCAL_LIGHTS) && (s.bits & 3) == LIGHT_SAMPLE_SPHERE))
    {
        rng.dimension += 1;
        return 0;
    }
    return sample_word(rng.next2());
}

// The word `sample_point` reads, of the cone point `u` in [0, 1)^2: the 16-bit cell it falls in.
uint sample_word(float2 u)
{
    uint2 q = min(uint2(u * 65536.0), 65535u);
    return q.x | (q.y << 16);
}

// The cone point `nee_sample_point` kept.
public float2 sample_point(uint word)
{
    return (float2(uint2(word & 0xFFFF, word >> 16)) + 0.5) / 65536.0;
}

// A view pixel's first-vertex light, which light reuse (`restir`) resampled ahead of the path:
// a sample as `nee_tile_sample` and `nee_sample_point` draw it, with this pixel's density, and
// the scale that turns the path's weight for it as a lone candidate into its resampled weight,
// negated where the pixel's reservoir does not keep the sample. A sample of no density holds no
// light.
public struct FirstLight
{
    LightSample sample;
    uint point;
    float scale;
}

// A pixel's reservoir of light reuse (`restir`), 24 B: a light sample by reference.
public struct Reservoir
{
    LightRef light;
    // The unbiased contribution weight, per unit of the reference's measure; 0 for none.
    float weight;
    // The confidence, in samples' worth.
    float confidence;
}

// The reservoirs a view keeps from frame to frame, one per pixel at the G-buffer's extent
// `extent`, which lie past its first lights.
public Reservoir* kept_reservoirs(FirstLight* first_lights, uint2 extent)
{
    return (Reservoir*)(first_lights + extent.x * extent.y);
}

// `light_candidate` from samples ready drawn (`nee_tile_sample`), or from `given`, the vertex's
// first light where it has one. The sample is resolved at one site, so a kernel holds one copy of
// it. One sampler dimension.
public ResolvedLightSample nee_tile_candidate<let LOCAL : bool>(LightSetGpu* set, NeeVertex v, bool local_sampler, uint pick, inout Sampler rng, FirstLight* given = nullptr, LightSample* placed = nullptr, uint placed_count = 0)
{
    LightSample s;
    uint point;
    if (given != nullptr)
    {
        s = given.sample;
        point = given.point;
        rng.dimension += 1;
    }
    else
    {
        if (placed != nullptr)
            s = placed[mulhi(pick, placed_count)];
        else
            s = nee_tile_sample<LOCAL>(set, v, local_sampler, pick);
        point = nee_sample_point(s, rng);
    }
    // Resolved as a candidate of the vertex's light tile's share.
    ResolvedLightSample r = resolve_light_sample(set, s, v.position, sample_point(point));
    r.pdf *= 1.0 - v.share;
    if (LOCAL && local_sampler && given == nullptr && v.local != nullptr && v.local.share > 0.0)
        r.reached = (s.bits & LIGHT_SAMPLE_REACHED) != 0;
    return r;
}

// A light candidate from local sampler or tile by `choice` in [0, 1); four sampler dimensions.
ResolvedLightSample light_candidate<S : ISurfaces>(LightSetGpu* set, NeeVertex v, float choice, inout Sampler rng)
{
    uint pick = rng.next_bits();
    uint2 bits = uint2(rng.next_bits(), rng.next_bits());
    float4 u = rng.next4();
    uint index = light_tile(v.pixel, set.frame) * TILE_SIZE + mulhi(pick, TILE_SIZE);
    LightSample s = mixture_sample<S>(set, v.local, choice, index, pick, bits, u);
    ResolvedLightSample r = resolve_light_sample(set, s, v.position, u.xy);
    r.pdf *= 1.0 - v.share;
    return r;
}

// Densities per sr of the candidates of a vertex with `normal` and local sampler `local`
// (null for none) in direction `dir`, for weighting BSDF samples against next-event
// estimation: from the environment, from directional light `id`, from sphere or rect light
// `id` seen from `x`, and from an emitter hit `h` `distance` m from the vertex whose side
// shown makes `cos_light` with the direction from the vertex.
public float nee_environment_pdf(LightSetGpu* set, LocalLights* local, float3 normal, float3 dir)
{
    float total;
    float share = directional_share(set, normal, total);
    float p = environment_selection(set, local);
    return (1.0 - share) * p * environment_pdf(set.environment, dir);
}

public float nee_directional_pdf(LightSetGpu* set, float3 normal, uint id, float3 dir)
{
    return directional_probability(set, normal, id) * directional_pdf(set.scene.lights[id], dir);
}

public float nee_local_light_pdf(LightSetGpu* set, LocalLights* local, float3 normal, uint id, float3 x, float3 dir)
{
    float total;
    float share = directional_share(set, normal, total);
    return (1.0 - share) * light_selection(set, local, id, 0) * local_light_density(set, id, x, dir);
}

public float nee_emissive_pdf(LightSetGpu* set, LocalLights* local, float3 normal, EmitterHit h, float distance, float cos_light)
{
    if (!(h.density > 0.0))
        return 0.0;
    float total;
    float share = directional_share(set, normal, total);
    float p = light_selection(set, local, h.light, h.position);
    return (1.0 - share) * p * h.density * distance * distance / abs(cos_light);
}

// Density per sr of the samples of sphere or rect light `id` seen from `x` in direction `dir`,
// the light given: uniform over a sphere's cone, uniform over a rect's area; 0 when `dir`
// misses the light.
public float local_light_density(LightSetGpu* set, uint id, float3 x, float3 dir)
{
    LightGpu l = set.scene.lights[id];
    float r2;
    float3 emitted;
    if (sphere_light(l, r2, emitted))
    {
        float3 to_center = l.position - x;
        float d2 = dot(to_center, to_center);
        float b = dot(to_center, dir);
        float3 h = to_center - b * dir;
        float one_minus_cos;
        if (b <= 0.0 || dot(h, h) > r2 || !sphere_cone(r2, d2, one_minus_cos))
            return 0.0;
        return cone_pdf(one_minus_cos);
    }
    if (l.kind != LIGHT_RECT)
        return 0.0;
    float3 n = cross(l.edge_x, l.edge_y);
    float area = length(n);
    n /= area;
    float dn = dot(dir, n);
    if (dn == 0.0)
        return 0.0;
    float t = dot(l.position - x, n) / dn;
    float3 q = x + t * dir - l.position;
    float ex = dot(q, l.edge_x) / dot(l.edge_x, l.edge_x);
    float ey = dot(q, l.edge_y) / dot(l.edge_y, l.edge_y);
    if (t <= 0.0 || abs(ex) > 0.5 || abs(ey) > 0.5)
        return 0.0;
    return t * t / (area * abs(dn));
}

// Where a ray from `origin` along unit `dir` first meets sphere or rect light `id`, before
// `t_max`, and the radiance it sees there, shaped along `-dir`: a rect's front alone. False on
// a miss.
public bool light_proxy_hit(LightSetGpu* set, uint id, float3 origin, float3 dir, float t_max, out float t, out float3 radiance)
{
    LightGpu l = set.scene.lights[id];
    t = 0.0;
    radiance = float3(0.0);
    float r2;
    float3 emitted;
    if (sphere_light(l, r2, emitted))
    {
        float3 oc = origin - l.position;
        float b = dot(oc, dir);
        float3 h = oc - b * dir;
        float disc = r2 - dot(h, h);
        if (!(disc >= 0.0))
            return false;
        float q = sqrt(disc);
        t = -b - q;
        if (t <= 0.0)
            t = -b + q;
        if (!(t > 0.0) || !(t < t_max))
            return false;
        radiance = emitted * light_shaping(set.scene.lights + id, -dir);
        return true;
    }
    if (l.kind != LIGHT_RECT)
        return false;
    float3 n = cross(l.edge_x, l.edge_y);
    float dn = dot(dir, n);
    if (dn == 0.0)
        return false;
    t = dot(l.position - origin, n) / dn;
    float3 q = origin + t * dir - l.position;
    float ex = dot(q, l.edge_x) / dot(l.edge_x, l.edge_x);
    float ey = dot(q, l.edge_y) / dot(l.edge_y, l.edge_y);
    if (!(t > 0.0) || !(t < t_max) || abs(ex) > 0.5 || abs(ey) > 0.5)
        return false;
    radiance = dn < 0.0 ? l.color * light_shaping(set.scene.lights + id, -dir) : float3(0.0);
    return true;
}

// Illuminance of directional light `id` before the medium.
public float3 directional_illuminance(LightSetGpu* set, uint id)
{
    return emitted_illuminance(set.scene.lights[id], set.directional[id].integral);
}

// Light point `x` of the linked medium `M`, sampled as `m`, emits and scatters back along
// unit `dir` per m, toward a view that runs from `view_origin`: its emission and every
// directional light, unshadowed.
public float3 medium_source<M : IMedium>(LightSetGpu* set, MediumPoint m, float3 x, float3 dir, float3 view_origin)
{
    uint64_t data = set.scene.medium;
    float3 source = m.emission;
    if (!any(m.sigma_s > 0.0))
        return source;
    for (uint j = 0; j < set.directional_count; j++)
    {
        uint id = set.directional_ids[j];
        float3 to_light = set.scene.lights[id].direction;
        float3 e = directional_illuminance(set, id);
        source += m.sigma_s * e * (M.light_scattering(data, m, x, to_light, dir, view_origin) + M.multiple_scattering(data, x, to_light, dir));
    }
    return source;
}

// Multiply-scattered radiance per unit `sigma_s` that point `x` of the linked medium `M` scatters
// toward a view along unit `dir`, from every directional light.
public float3 multiple_scattered<M : IMedium>(LightSetGpu* set, float3 x, float3 dir)
{
    float3 light = float3(0.0);
    for (uint j = 0; j < set.directional_count; j++)
    {
        uint id = set.directional_ids[j];
        light += directional_illuminance(set, id) * M.multiple_scattering(set.scene.medium, x, set.scene.lights[id].direction, dir);
    }
    return light;
}

// Light the linked medium `M` scatters toward `origin` along the `t` m segment from `origin`
// along unit `dir`, from every directional light and the medium's own emission, marched in
// `steps` steps offset by `jitter` in [0, 1); `transmittance` is the segment's. Traces no
// rays.
public float3 segment_inscatter<M : IMedium>(LightSetGpu* set, float3 origin, float3 dir, float t, uint steps, float jitter, out float3 transmittance)
{
    return segment_inscatter<M>(set, origin, dir, t, steps, jitter, uncovered(), transmittance);
}

// As above, where the layers of `cover` lie across the segment: each step's light takes the share
// of the layers in front of it that passes them.
public float3 segment_inscatter<M : IMedium>(LightSetGpu* set, float3 origin, float3 dir, float t, uint steps, float jitter, LayerCover cover, out float3 transmittance)
{
    uint64_t data = set.scene.medium;
    float dt = t / float(max(steps, 1u));
    float3 inscatter = float3(0.0);
    transmittance = float3(1.0);
    for (uint k = 0; k < max(steps, 1u); k++)
    {
        float s = (float(k) + jitter) * dt;
        float3 x = origin + dir * s;
        MediumPoint m = M.sample(data, x);
        float3 source = medium_source<M>(set, m, x, dir, origin) * cover.passed(s);
        march_step(m.sigma_t, source, dt, inscatter, transmittance);
    }
    transmittance = medium_transmittance<M>(data, origin, dir, t);
    return inscatter;
}

// A light sample by what it lies on rather than where, for reuse across pixels and frames
// (`restir`): the environment by direction, a sphere, point or rect light by its id and a point
// on it, an emissive triangle by its copy or producer entry, cluster and barycentrics, so that a
// reference keeps naming its sample while light, emissive and cluster tables are rebuilt, and an
// emissive point (LIGHT_SAMPLE_ROUND) by its entry, which only the frame that drew it can read.
// Rebuilt with `ref_sample`, which re-reads the light.
public struct LightRef
{
    // REF_LIGHT: the light's id. REF_EMISSIVE: the copy's slot or producer entry. REF_ROUND: the
    // entry.
    uint a;
    // Two unorm16, x low: REF_LIGHT a rect's uv, or the octahedral direction from a sphere's
    // center to the point; REF_EMISSIVE barycentrics. The octahedral direction (snorm16) for
    // REF_ENVIRONMENT; REF_ROUND the place in the disc (snorm16).
    uint u;
    // REF_EMISSIVE: the mesh cluster or the cluster's index in the producer's batch. REF_ROUND:
    // the point.
    uint b;
    // REF_* in bits 0-2, REF_BACK, REF_PRODUCER, and REF_EMISSIVE's triangle in bits 8-15 and a
    // copy's section rank in bits 16-31; REF_LIGHT's light kind (LIGHT_*) in bits 8-31.
    uint bits;
}

public static const uint REF_NONE = 0;
public static const uint REF_ENVIRONMENT = 1;
public static const uint REF_LIGHT = 2;
public static const uint REF_EMISSIVE = 3;
public static const uint REF_ROUND = 4;
static const uint REF_KIND = 7;
// An emissive triangle's back, where its section has a back of its own.
static const uint REF_BACK = 8;
// REF_EMISSIVE: `a` is a producer entry and `b` the cluster's index in its batch; otherwise `a` is
// a copy's slot, `b` the mesh cluster and bits 16-31 the section's rank (`EmissiveGpu.rank`).
static const uint REF_PRODUCER = 16;

public uint ref_kind(LightRef r) { return r.bits & REF_KIND; }

// The reference to tile sample `s` (`nee_tile_sample`), which `c` resolved; none for no sample.
public LightRef light_ref(LightSetGpu* set, LightSample s, ResolvedLightSample c)
{
    LightRef r = LightRef();
    if (s.pdf == 0.0)
        return r;
    if ((s.bits & 3) == LIGHT_SAMPLE_ENVIRONMENT)
    {
        r.bits = REF_ENVIRONMENT;
        r.u = oct_encode_snorm16(s.point);
        return r;
    }
    SceneRoot* scene = set.scene;
    uint lights = scene.light_capacity;
    if (s.light < lights)
    {
        if (!may(MAY_LOCAL_LIGHTS))
            return r;
        LightGpu l = scene.lights[s.light];
        r.bits = REF_LIGHT | (l.kind << 8);
        r.a = s.light;
        if (l.kind == LIGHT_RECT)
        {
            float2 u;
            if (!plane_coords(l.edge_x, l.edge_y, s.point - l.position, u))
                return LightRef();
            r.u = pack_unorm2x16(u + 0.5);
        }
        else if (l.kind == LIGHT_SPHERE)
            r.u = oct_encode_snorm16(normalize(c.point - l.position));
        return r;
    }
    if (!may(MAY_EMISSIVE))
        return r;
    uint entry = s.light - lights;
    if (may2(MAY2_POINTS) && (s.bits & LIGHT_SAMPLE_ROUND) != 0)
    {
        r.bits = REF_ROUND;
        r.a = entry;
        r.b = s.position;
        r.u = s.triangle;
        return r;
    }
    uint instance_index, cluster_id, triangles, alpha_first;
    if (!list_cluster(scene, set.emissive[entry], entry, s.position, instance_index, cluster_id, triangles, alpha_first))
        return r;
    TracedTriangle t;
    if (!traced_triangle(scene, instance_index, cluster_id, s.triangle, false, t))
        return r;
    float3 p0 = traced_point(t, float2(0.0));
    float2 bary;
    if (!plane_coords(traced_point(t, float2(1.0, 0.0)) - p0, traced_point(t, float2(0.0, 1.0)) - p0, s.point - p0, bary))
        return r;
    float3 n;
    traced_area(t, n);
    bool back = dot(oct_decode_snorm16(s.normal), n) < 0.0;
    // Named by what outlives this frame's tables: the copy's slot or the producer entry, the
    // section's rank and the mesh cluster, or the cluster's index in the producer's batch.
    EmissiveGpu g = scene.emissive[entry];
    EmissiveSelection e = set.emissive[entry];
    bool producer = g.kind == EMISSIVE_PRODUCER;
    r.bits = REF_EMISSIVE | (back ? REF_BACK : 0) | (producer ? REF_PRODUCER : 0) | (s.triangle << 8) | (producer ? 0 : g.rank << 16);
    r.a = g.source;
    r.b = s.position;
    if (!producer)
        r.b = e.index != nullptr ? e.clusters[s.position] : scene.clusters[cluster_id].mesh_cluster;
    r.u = pack_unorm2x16(bary);
    return r;
}

// Emissive reference `r`'s entry and position in its list as the tables are now, reading only
// tables it names that are live: false where its copy, producer entry, section or cluster is
// gone.
bool ref_entry(LightSetGpu* set, LightRef r, out uint entry, out uint p)
{
    SceneRoot* s = set.scene;
    entry = 0;
    p = 0;
    uint entries = set.candidate_count - s.light_capacity;
    if ((r.bits & REF_PRODUCER) != 0)
    {
        if (!may2(MAY2_PRODUCERS) || r.a >= s.proxy_base - s.producer_base)
            return false;
        entry = s.producers[r.a].emissive;
        p = r.b;
        return entry < entries && s.emissive[entry].kind == EMISSIVE_PRODUCER && s.emissive[entry].source == r.a
            && p < emitted_clusters(s.batches[r.a]) && p < set.emissive[entry].count;
    }
    if (r.a >= s.part_base)
        return false;
    InstanceGpu inst = traced_record(s, r.a);
    uint rank = r.bits >> 16;
    if (inst.first_emissive == NO_EMISSIVE || rank >= inst.emissive_count)
        return false;
    entry = inst.first_emissive + rank;
    if (entry >= entries)
        return false;
    EmissiveGpu g = s.emissive[entry];
    if (g.kind == EMISSIVE_PRODUCER || g.source != r.a || g.rank != rank)
        return false;
    EmissiveSelection e = set.emissive[entry];
    if (e.index != nullptr)
    {
        p = list_position(e, 0, r.b);
        return p < e.count;
    }
    // A gathered list holds cluster ids, all resident: search it for the id the mesh cluster has
    // where resident, and read the cluster found to see it is that mesh cluster.
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    if (r.b >= mesh.cluster_count)
        return false;
    p = list_position(e, mesh_cluster_id(s, mesh, r.b), r.b);
    return p < e.count && s.clusters[e.clusters[p]].mesh_cluster == r.b;
}

// The tile sample (`LightSample`) that reference `r` names, re-read from the light as it is now,
// with the density a vertex reading local sampler `local` (null for none) draws it with from its
// tiles or its sampler (`light_selection`); none where the light is gone.
public LightSample ref_sample<S : ISurfaces>(LightSetGpu* set, LocalLights* local, LightRef r)
{
    LightSample none = {};
    SceneRoot* scene = set.scene;
    uint kind = ref_kind(r);
    if (kind == REF_ENVIRONMENT)
    {
        float3 d = oct_decode_snorm16(r.u);
        float pdf = environment_selection(set, local) * environment_pdf(set.environment, d);
        return light_sample(LIGHT_SAMPLE_ENVIRONMENT, feedback_environment(set), d, float3(0.0, 0.0, 1.0), environment_map(set.environment, d), -pdf, unpack_unorm2x16(r.u));
    }
    if (kind == REF_LIGHT)
    {
        // A light whose id now names another kind of light is gone.
        if (!may(MAY_LOCAL_LIGHTS) || r.a >= scene.light_capacity || scene.lights[r.a].kind != r.bits >> 8)
            return none;
        return local_sample(set, r.a, unpack_unorm2x16(r.u), light_selection(set, local, r.a, 0));
    }
    if (!may(MAY_EMISSIVE))
        return none;
    uint lights = scene.light_capacity;
    if (kind == REF_ROUND)
    {
        if (!may2(MAY2_POINTS) || r.a >= set.candidate_count - lights)
            return none;
        EmissiveGpu owner = scene.emissive[r.a];
        float probability = light_selection(set, local, lights + r.a, r.b) * list_step(set.emissive[r.a], r.b);
        float2 q = unpack_snorm2x16(r.u);
        return point_at<S>(set, r.a, owner.source, r.b, q, probability, q * 0.5 + 0.5);
    }
    if (kind != REF_EMISSIVE)
        return none;
    uint entry, p;
    if (!ref_entry(set, r, entry, p))
        return none;
    uint instance_index, cluster_id, triangles, alpha_first;
    if (!list_cluster(scene, set.emissive[entry], entry, p, instance_index, cluster_id, triangles, alpha_first))
        return none;
    uint triangle = (r.bits >> 8) & 0xff;
    if (triangle >= triangles)
        return none;
    float2 bary = unpack_unorm2x16(r.u);
    float probability = light_selection(set, local, lights + entry, p);
    return emissive_at<S>(set, entry, p, instance_index, cluster_id, triangles, alpha_first, triangle, (r.bits & REF_BACK) != 0 ? 0u : 0xffffffffu, bary, probability, bary);
}

// The point on sphere light `light` that reference `r` (REF_LIGHT) names, seen from `x`: in `on`
// the point, `v` the way to it from `x`, `cos_light` the cosine at the light and `one_minus_cos`
// the cone the sphere subtends; false where the point does not face `x` or the cone has no
// density.
bool sphere_ref(LightGpu* light, LightRef r, float3 center, float3 x, out float3 on, out float3 v, out float cos_light, out float one_minus_cos)
{
    float3 n = oct_decode_snorm16(r.u);
    on = center + light.radius * n;
    v = on - x;
    cos_light = -dot(n, v) * rsqrt(dot(v, v));
    one_minus_cos = 0.0;
    if (!(cos_light > 0.0))
        return false;
    float3 to_center = center - x;
    return sphere_cone(light.radius * light.radius, dot(to_center, to_center), one_minus_cos);
}

// `ref_sample`'s sample `s` of reference `r` seen from `x`, without the vertex's directional
// share, and in `geometry` what turns a density per sr into one per unit of the reference's
// measure (m² of the light; 1 for the environment, a point light and an emissive point), 0
// where the reference's point does not face `x`. A sphere's point is the reference's, and `point`
// takes the place in the cone toward the sphere from `x` that `nee_sample_point` would have drawn
// for it.
public ResolvedLightSample ref_resolve(LightSetGpu* set, LightRef r, LightSample s, float3 x, out float geometry, out uint point)
{
    geometry = 0.0;
    point = 0;
    if (s.pdf == 0.0)
        return no_candidate();
    uint kind = s.bits & 3;
    if (may(MAY_LOCAL_LIGHTS) && kind == LIGHT_SAMPLE_SPHERE && ref_kind(r) == REF_LIGHT)
    {
        LightGpu* light = set.scene.lights + s.light;
        if (light.kind != LIGHT_POINT)
        {
            float3 on, v;
            float cos_light, one_minus_cos;
            if (!sphere_ref(light, r, s.point, x, on, v, cos_light, one_minus_cos))
                return no_candidate();
            float d2 = dot(v, v);
            float3 axis = normalize(s.point - x);
            float3 t, b;
            orthonormal_basis(axis, t, b);
            float3 dir = v * rsqrt(d2);
            float lx = dot(dir, t);
            float ly = dot(dir, b);
            float one_minus_z = (lx * lx + ly * ly) / (1.0 + dot(dir, axis));
            float phi = atan2(ly, lx) * (0.5 / PI);
            float2 u = float2(one_minus_z / one_minus_cos, phi < 0.0 ? phi + 1.0 : phi);
            point = sample_word(u);
            geometry = cos_light / d2;
            return resolve_light_sample(set, s, x, sample_point(point));
        }
    }
    ResolvedLightSample c = resolve_light_sample(set, s, x, float2(0.5));
    if (c.pdf > 0.0)
        geometry = drawn_geometry(s, c);
    return c;
}

// `ref_resolve` for a target alone: a sphere's point is the reference's own rather than the
// place in the cone it rounds to, which spares mapping it into the cone and back.
public ResolvedLightSample ref_light(LightSetGpu* set, LightRef r, LightSample s, float3 x, out float geometry)
{
    geometry = 0.0;
    if (s.pdf != 0.0 && may(MAY_LOCAL_LIGHTS) && (s.bits & 3) == LIGHT_SAMPLE_SPHERE && ref_kind(r) == REF_LIGHT)
    {
        LightGpu* light = set.scene.lights + s.light;
        if (light.kind != LIGHT_POINT)
        {
            float3 on, v;
            float cos_light, one_minus_cos;
            if (!sphere_ref(light, r, s.point, x, on, v, cos_light, one_minus_cos))
                return no_candidate();
            ResolvedLightSample c = no_candidate();
            c.kind = LIGHT_SAMPLE_SPHERE | (may2(MAY2_UNSHADOWED_LIGHTS) ? s.bits & LIGHT_SAMPLE_UNSHADOWED : 0);
            c.light = s.light;
            c.dir = unit_and_length(v, c.distance);
            c.point = on;
            c.radiance = decode_radiance(s) * light_shaping(light, -c.dir);
            c.pdf = s.pdf * cone_pdf(one_minus_cos);
            geometry = cos_light / (c.distance * c.distance);
            return c;
        }
    }
    uint point;
    return ref_resolve(set, r, s, x, geometry, point);
}

// Of tile sample `s`, which `c` resolved, what `ref_resolve` gives in `geometry` for its
// reference.
public float drawn_geometry(LightSample s, ResolvedLightSample c)
{
    uint kind = s.bits & 3;
    if (kind == LIGHT_SAMPLE_SPHERE && (c.kind & ~LIGHT_SAMPLE_UNSHADOWED) != LIGHT_SAMPLE_POINT)
    {
        float3 n = normalize(c.point - s.point);
        return -dot(n, c.dir) / (c.distance * c.distance);
    }
    bool area = (kind == LIGHT_SAMPLE_RECT || kind == LIGHT_SAMPLE_EMISSIVE) && (s.bits & LIGHT_SAMPLE_ROUND) == 0;
    return area ? s.pdf / c.pdf : 1.0;
}
