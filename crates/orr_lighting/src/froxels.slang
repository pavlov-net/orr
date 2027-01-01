// A view's froxel volume (`media`'s layout): each frame `froxel_inject` writes the linked
// medium per froxel, `froxel_list` lists the froxels in front of the view's surfaces whose turn it
// is and carries the others' light over from the last frame, the light pass lights each listed
// froxel, blended over frames, and `froxel_integrate` the in-scatter and transmittance from the eye
// along each column; media apply (`camera_media`) composes them with every pixel's radiance.
//
// The light pass runs as kernels joined by records, so the ones that wait on traversal stay thin
// (`rays`): `froxel_walk` finds the interiors around each listed froxel's sample point,
// `froxel_sample_rays` draws its light and writes its shadow rays as jobs, the thin shadow tracer
// traces them, `froxel_retrace` retraces the rays it flagged with the full handling, the path
// pipeline's froxel source walks the jobs whose light comes through the surfaces of solid glass
// (`froxel_walks`), and `froxel_accumulate` combines each froxel's results into its light. A
// shadowed directional light's job from inside an interior walks alone, since no straight ray
// leaves the interior toward it; any other job walks where its ray meets solid glass. No other
// technique brings a froxel's light through glass, so its walks own every chain to their light,
// and seeded walks look for those past the one a job's own walk finds, by a chance that follows
// where the chains they found took light of late (`seed_chance`), and whenever it is lit inside the
// interior the eye's column lies in. A job outside every interior whose froxel took a chain of
// late walks first from that chain's start (`froxel_recall`). All of those run once per batch of
// the listed froxels (`FroxelBatch`), one batch after the other in the same records, which then
// need room for half the volume.
//
// A smoke entry's triangles add to `FroxelRoot.smoke`, kept apart from the linked medium because
// they scatter with their own phase function and because the integrate alone reads them: other
// rays see those triangles themselves, as shadow rays do through their opacity.
//
// A froxel's light is isotropic incident radiance (resampled tile lights and the environment,
// one shadow ray) plus one visibility per shadowed directional light, so the phase function
// applies per view direction at integration.
//
// When a column's near-plane point lies in a dielectric's interior (the eye below a water
// surface), `froxel_eye_columns` finds what of the column that interior holds, and those slices
// take its absorption and scattering in place of the linked medium. Its homogeneous coefficients
// come from the material at integration, in rgb, so `froxel_material` holds nothing there. Their
// shadowed lights keep, beside the visibility, the distance each light's chain spends in the
// interior before it leaves, since the light's color at a froxel depends on it, and the direction
// it arrives along, which the phase function takes, each times that visibility: blocked rays say
// nothing of either, and they blend alike.
//
// Past `near_range`, `aerial_build` writes the aerial-perspective LUT (`media`'s layout) from
// the linked medium and the directional lights, unshadowed; media apply composes surfaces
// beyond `near_range` through it to the view's `ap_range` and marches the rest. That light changes
// slowly across the view, but its shadows do not, so they are kept apart, at the froxels' columns
// (`media`'s far shadows): `far_light` writes what each shell of a coarse column would send
// straight from each shadowed light and of the light the medium scattered before, `far_trace` the
// share of each that reaches each shell, by a shadow ray a frame blended over frames, and
// `far_integrate` adds up along each column what is blocked, which every lookup of the light past
// `near_range` takes out of it (`far_fog`), the sky's among them (`far_sky_blocked`).
module froxels;

import orr_shaders.abi;
import orr_shaders.atomic;
import orr_shaders.math;
import orr_color.luminance;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.trace;
import orr_scene.lights;
import orr_scene.tables;
import orr_scene.view;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.visibility;
import orr_lighting.media;
import orr_lighting.environment;
import orr_lighting.light_sampling;
import orr_lighting.shadow;
import orr_lighting.world_cache;
import orr_lighting.interiors;
import orr_lighting.rays;
import orr_lighting.specialize;

// Separates the froxels' samples from the paths' of the same pixel.
static const uint FROXEL_STREAM = 0x85EBCA6B;

// A froxel's history keeps at least this share of each sample.
static const float FROXEL_BLEND = 1.0 / 16.0;

// Each frame a froxel lies behind the surfaces the view sees leaves this much of what it holds: what
// it held before weighs no more once it is seen again than in a froxel seen all along.
static const float FROXEL_FADE = 1.0 - FROXEL_BLEND;

// The least share of a full history a filtered lookup of the froxels' light or of the far shadows
// takes anything from, a quarter of one frame's: less is what those long out of sight have left.
public static const float FROXEL_LEAST_HELD = 0.25 * FROXEL_BLEND;

// Listed froxels per workgroup in the light pass's kernels, one per lane, as the lists of `rays`
// take them.
public static const uint FROXEL_LIGHT_GROUP = RAY_GROUP;

// Resampled tile-light candidates per froxel, beside one directional candidate.
static const uint FROXEL_TILE_CANDIDATES = 4;

// The shadowed light order changes only when another light outweighs a shadowed one by this.
static const float FROXEL_ORDER_HYSTERESIS = 2.0;

// Largest incident radiance a froxel stores, nits (RGBA16F).
static const float FROXEL_INCIDENT_MAX = 65000.0;

// `FroxelRoot.smoke` holds these 32-bit words per froxel, added to atomically: the optical depth
// of the smoke in it, that optical depth times albedo (rgb) and times emission in nits (rgb), and
// the optical depth times the albedo's luminance times (1 + g) / 2 for Henyey-Greenstein
// anisotropy g: its scatter's mean g (`smoke_anisotropy`), which keeps the mean cosine of the mix
// of phase functions.
static const uint SMOKE_WORDS = 8;
public static const float SMOKE_DEPTH_SCALE = 65536.0;
public static const float SMOKE_EMISSION_SCALE = 1024.0;

// One frame's froxel counts. The passes add to them in device memory, and the CPU reads a copy.
public struct MediaStatsGpu
{
    // Medium proxies in the view's frustum.
    uint proxies;
    // Columns whose near-plane point lies in a dielectric's interior.
    uint eye_columns;
    // Of the light pass's walks, those that start along a recalled chain where the job's ray met
    // no solid glass (JOB_RECALL), those that run only for their seeds (JOB_SEEDS), and those whose
    // froxel's seeds run this frame, then the count of those at full chance (`seed_chance`).
    uint recalled_walks;
    uint seed_only_walks;
    uint seeding_walks;
    uint certain_seeding_walks;
}

// Batches of the light pass, which take its list in order, `batch_froxels` each: the second, beside
// every froxel at its turn (`froxel_turn`), what the first had no room for.
[Host] public static const uint FROXEL_BATCHES = 2;

// The light pass's lists of one batch this frame: the froxels it lights (`froxel_list`); its shadow
// rays' jobs, the shadowed lights' first and the local winners' after them; the jobs the thin tracer
// flagged; the winners' count; and the jobs that walk.
public struct FroxelBatch
{
    RayList froxels;
    RayList jobs;
    RayList flagged;
    RayList winners;
    RayList walks;
}

// The light pass's lists this frame and the frame's counts.
public struct FroxelQueue
{
    RayList froxels; // the froxels the light pass lights, by its count alone
    FroxelBatch batches[FROXEL_BATCHES];
    MediaStatsGpu counts;
}

public struct FroxelRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    LightSetGpu* set;
    RasterGpu* raster;
    uint* smoke;                         // SMOKE_WORDS per froxel; null without smoke entries
    FroxelVolume* volume;                // the froxels as passes read them; no columns without froxels
    WImage3D<float4> sigma;              // froxel_material, RGBA16F
    WImage3D<uint4> words;               // froxel_material, RGBA32_UINT
    // This frame's light and the last frame's, each times how much of a full history its froxel
    // holds: so a filtered lookup divided by that, filtered too, weighs each froxel by what it
    // measured, and one no frame has lit yet counts for nothing.
    WImage3D<float4> incident;           // incident light, and the first shadowed light's visibility in a, RGBA16F
    TextureIndex incident_history;
    WImage3D<float4> visibility;         // that share of a full history, then the other shadowed lights' visibility
    TextureIndex visibility_history;
    WImage3D<float4> integrated;         // RGBA16F
    WImage3D<float4> integrated_rgb;     // `volume.integrated_rgb`
    SamplerIndex sampler;                // linear, clamped
    uint shadowed;                       // the view's froxel_shadowed_lights
    uint frame;
    uint seed;
    uint held;                           // 1 where the froxels' histories hold the last frame's
    WImage3D<float4> aerial;             // the aerial-perspective LUT, RGBA16F
    WImage3D<float4> aerial_rgb;         // `volume.aerial_rgb`
    float ap_range;                      // m, the view's; the LUT's far end
    uint camera_medium;                  // the view's, MATERIAL_NONE for none
    uint far_held;                       // 1 where the far shadows' history holds the last frame's
    // The scene's, null where it has none or the view's paths take no bounces.
    WorldCacheGpu* cache;
    // Per shell of AERIAL_SIZE x AERIAL_SIZE columns, what it sends to `near_range` of the light
    // the medium scattered before, pre-exposed, RGBA16F with the luminance of what of it the
    // environment holds in a, and past those shells along z what it sends straight from each light
    // of the far shadows, one light's shells after another's.
    WImage3D<float4> far_light;
    TextureIndex far_light_read;
    // Per column and shell, RGBA8: how much of a full history it holds in r, and times that the
    // share of the light the medium scattered before that reaches it in g and of each light of the
    // far shadows in the rest.
    WImage3D<float4> far_visibility;
    TextureIndex far_visibility_read;
    TextureIndex far_visibility_history;
    WImage3D<float4> blocked;            // `volume.blocked`
    // Per shadowed light, the unit direction its chain arrives along toward it in rgb and the m it
    // spends in the column's interior in a, each times its visibility, RGBA16F, kept as `incident`;
    // light j's slices follow light j - 1's along z (`arrival_texel`). NONE until the view needs it.
    WImage3D<float4> arrival;
    TextureIndex arrival_history;
    // Per froxel, the share of the frames its seeded walks ran in where a chain they found took
    // light, R16F, which decays to FROXEL_BLEND and past it (`seed_chance`); NONE where the
    // light pass walks none of its jobs.
    WImage3D<float> seed_yield;
    TextureIndex seed_yield_history;
    // Per shadowed light, the unit start direction of the chain other than the straight way that
    // took light in rgb and 1 in a, each where one did, RGBA16F, kept and laid out as `arrival`
    // (`froxel_recall`); NONE where the light pass walks none of its jobs.
    WImage3D<float4> chain;
    TextureIndex chain_history;
    FroxelQueue* queue;
    FroxelBatch* batch;                  // the root's batch in `queue`: the light pass has a root per batch, every other pass takes the first
    uint* lit;                           // the froxels the batch lights, `batch.froxels.count` of them, as `froxel_index`; the next batch's after
    EyeInterior* around;                 // per listed froxel, the interiors around its sample point; null where the frame can hold none, whose `froxel_walk` doesn't run
    FroxelRays* rays;                    // per listed froxel
    float3* view_layers;                 // per listed froxel, what its local winner's coat and fuzz pass of its emission (`froxel_view`); null where the scene has no emitter with either
    ShadowTraceRoot* trace;              // the shadow rays' jobs, light j's of listed froxel k at j x `batch.froxels.count` + k and the local winners' after; its lists `batch.jobs` and `batch.flagged`
    FroxelWalkList* walks;               // null where the frame walks none of its jobs
    // Per column, the surfaces of interiors its ray crosses (`froxel_eye_column`), EYE_CROSSINGS
    // of them at most, nearest first, each as its distance from the eye and its material with
    // EYE_FRONT where the ray meets the front, and after them the distance up to which they are
    // all of them with MATERIAL_NONE, +inf where the search reached its end: EYE_CROSSING_SLOTS
    // two-word entries a column. Null where `around` is.
    uint* crossings;
}

// The light pass's jobs that walk (`froxel_walks`): their list, `batch.walks`; each one's job; and
// the extent of their launch in the first three words (`froxel_walk_slices`), of `slots` walks at
// most; `launches` is 1.
public struct FroxelWalkList
{
    RayList* list;
    uint* jobs;
    RayList* slices;
    uint slots;
    private uint launches;
}

// The view-space ray through point `p` of the view's unjittered image, in render pixels,
// scaled to z = -1.
public float3 unjittered_ray(ViewConstants* v, float2 p)
{
    float2 ndc = p / float2(v.extent) * 2.0 - 1.0;
    float4x4 m = v.clip_from_view;
    return float3((ndc.x + m[0][2]) / m[0][0], (ndc.y + m[1][2]) / m[1][1], -1.0);
}

// The unit render-space direction through point `p` of the view's unjittered image, in
// render pixels.
public float3 unjittered_direction(ViewConstants* v, float2 p)
{
    return render_direction(v, normalize(unjittered_ray(v, p)));
}

// Render pixels between neighboring column rays, so lookups interpolate everywhere.
public float2 column_spacing(FroxelRoot r)
{
    return froxel_spacing(r.view.extent, r.volume.grid.xy);
}

// The image point, in render pixels, of column coordinate `c`: column k's ray is at k.
public float2 column_pixel(FroxelRoot r, float2 c)
{
    return c * column_spacing(r);
}

// The texture coordinates of image point `p`, in render pixels, in a `grid` of columns over an
// `extent` image.
float2 grid_coord(uint2 extent, uint2 grid, float2 p)
{
    return (p / froxel_spacing(extent, grid) + 0.5) / float2(grid);
}

// The froxel texture coordinates of image point `p` in render pixels.
float2 column_coord(FroxelRoot r, float2 p)
{
    return grid_coord(r.view.extent, r.volume.grid.xy, p);
}

// The ray of column `column` of the aerial-perspective LUT.
float3 aerial_direction(ViewConstants* v, uint2 column)
{
    return unjittered_direction(v, float2(column) * froxel_spacing(v.extent, uint2(AERIAL_SIZE)));
}

// The ray of froxel column `column`.
float3 column_direction(FroxelRoot r, uint2 column)
{
    return unjittered_direction(r.view, column_pixel(r, float2(column)));
}

// The froxels of a block of 2 a side take turns at the light pass: of each pair of frames, one lights
// the half of them on one color of a checkerboard and the other the rest, and each walks in one of
// TURN_PAIRS pairs. The orders are drawn anew as they run out: in a fixed one, a point that passes
// from froxel to froxel under a moving view could meet each off its turn.
static const uint TURN_PAIRS = 4;

// Separates the draws of the froxels' turns from their other draws.
static const uint TURN_STREAM = 0x3c6ef372;

// Whether this frame is froxel `f`'s turn to be lit (`froxel_steady`).
bool froxel_turn(FroxelRoot r, uint3 f)
{
    uint first = pcg4d(uint4(f / 2, hash_combine(r.seed ^ TURN_STREAM, r.frame / 2))).x;
    return ((f.x ^ f.y ^ f.z ^ first ^ r.frame) & 1) == 0;
}

// Whether froxel `f` walks at its turn in this pair of frames (`walk_weight`).
bool froxel_walk_turn(FroxelRoot r, uint3 f)
{
    uint pair = r.frame / 2;
    uint order = pcg4d(uint4(f / 2, hash_combine(r.seed ^ TURN_STREAM, pair / TURN_PAIRS))).y;
    return (((f.z % 2 * 2 + f.y % 2) ^ order ^ pair) & (TURN_PAIRS - 1)) == 0;
}

// The samples of froxel `f` at this frame. Its turns take consecutive ones of its sequence and the
// frames between take the other half's, so those of its turns are even by themselves.
Sampler froxel_sampler(FroxelRoot r, uint3 f)
{
    uint index = r.frame / 2 | (froxel_turn(r, f) ? 0 : 1u << 31);
    return Sampler(uint2(f.x, f.y * r.volume.grid.z + f.z), index, r.seed ^ FROXEL_STREAM);
}

// How far along the ray through image point `p` of view `v`, in render pixels, points lie in front
// of the opaque surface the G-buffer `g` holds at that pixel, +inf where it holds none: up to the
// plane through the point its depth holds, at the pixel's center, with its geometric normal, which
// the ray through `p` meets where the surface's slope across the pixel puts it.
float front_distance(GBufferGpu* g, ViewConstants* v, float2 p)
{
    int2 pixel = clamp(int2(p), int2(0), int2(g.extent) - 1);
    float depth = g.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    if (!(depth > 0.0))
        return positive_infinity();
    float3 center = view_position(v, (float2(pixel) + 0.5) / float2(g.extent), depth);
    float3x4 rotation = v.view_from_world_rotation;
    uint2 b = g.b.get<Texture2D<uint2>>().Load(int3(pixel, 0));
    float3 n = mul(float3x3(rotation[0].xyz, rotation[1].xyz, rotation[2].xyz), oct_decode_snorm8(b.y & 0xffff));
    float3 ray = unjittered_ray(v, p);
    // A ray that never meets the plane ahead of the eye stays in front of it.
    float s = dot(center, n) / dot(ray, n);
    if (!(s > 0.0) || isinf(s))
        return positive_infinity();
    float surface = s * length(ray);
    return surface - ray_clearance(surface);
}

// Lateral draws of `froxel_sample`, its column's ray last.
static const uint FROXEL_SAMPLE_TRIES = 4;

// The render-space point froxel `f` samples this frame, at a distance jittered across its slice:
// the first of three draws between the neighboring columns' rays, then the column's own ray,
// that lies in front of the opaque surface its pixel sees. Where a froxel straddles a surface,
// the eye's rays at that distance pass through its part in front alone, which takes its light;
// one no draw puts in front of a surface takes the first. Draws two sampler dimensions.
float3 froxel_sample(FroxelRoot r, uint3 f, inout Sampler rng)
{
    float4 u = rng.next4();
    float4 more = rng.next4();
    float t = froxel_distance(float(f.z) + u.z, r.volume.grid.z, r.scene.near_range);
    ViewConstants* v = r.view;
    float2 p = column_pixel(r, float2(f.xy) + u.xy - 0.5);
    for (uint i = 0; i < FROXEL_SAMPLE_TRIES; i++)
    {
        float2 draw = i == 0 ? u.xy : i == 1 ? more.xy : i == 2 ? more.zw : float2(0.5);
        float2 q = column_pixel(r, float2(f.xy) + draw - 0.5);
        if (t < front_distance(r.gbuffer, v, q))
        {
            p = q;
            break;
        }
    }
    return v.eye_render.xyz + unjittered_direction(v, p) * t;
}

// The farthest distance of an opaque surface seen through the 8 x 8 tiles of every pixel
// whose lookup reads column `column` (those within one column spacing of its ray): +inf
// where sky shows.
float farthest_surface(FroxelRoot r, uint2 column)
{
    GBufferGpu* g = r.gbuffer;
    if (g.hzb.mips <= 3)
        return positive_infinity();
    Texture2D<float> hzb = g.hzb.depths.get<Texture2D<float>>();
    uint w, h, levels;
    hzb.GetDimensions(3, w, h, levels);
    ViewConstants* v = r.view;
    float2 center = column_pixel(r, float2(column));
    float2 spacing = column_spacing(r);
    float2 lo = max(center - spacing, 0.0);
    float2 hi = min(center + spacing, float2(v.extent));
    int2 first = min(int2(lo / float(FROXEL_TILE)), int2(w, h) - 1);
    int2 last = min(int2(hi / float(FROXEL_TILE)), int2(w, h) - 1);
    float depth = 1.0;
    for (int y = first.y; y <= last.y; y++)
    {
        for (int x = first.x; x <= last.x; x++)
            depth = min(depth, hzb.Load(int3(x, y, 3)));
    }
    return surface_distance(v, depth, lo, hi);
}

// How far from the eye a surface at reverse-Z `depth` lies at most, seen through a pixel of the image
// between points `lo` and `hi`, in render pixels: +inf for sky.
float surface_distance(ViewConstants* v, float depth, float2 lo, float2 hi)
{
    if (!(depth > 0.0))
        return positive_infinity();
    // Reverse Z with an infinite far plane: depth = near / view distance along the axis.
    // The most oblique ray of the region turns that into distance.
    float axial = v.clip_from_view[2][3] / depth;
    float2 far = max(abs(unjittered_ray(v, lo).xy), abs(unjittered_ray(v, hi).xy));
    return axial * sqrt(1.0 + dot(far, far));
}

// Where the point `from_eye` from the eye lay in the last frame's view: the froxel columns' texture
// coordinates and its distance `t` from that eye; false behind it.
bool history_column(FroxelRoot r, float3 from_eye, out float2 xy, out float t)
{
    ViewConstants* v = r.view;
    float3 relative = from_eye + v.eye_motion.xyz;
    float3 view = mul(v.prev_view_from_world_rotation, float4(relative, 0.0));
    float4 clip = mul(v.prev_clip_from_view, float4(view, 1.0));
    xy = float2(0.0);
    t = length(relative);
    if (!(clip.w > 0.0))
        return false;
    xy = column_coord(r, (clip.xy / clip.w * 0.5 + 0.5) * float2(v.extent));
    return true;
}

// Where the render-space point `p` of this frame lay in the last frame's froxel volume, as
// texture coordinates; false outside it.
bool froxel_history_coord(FroxelRoot r, float3 p, out float3 coord)
{
    float t;
    coord = float3(0.0);
    if (!history_column(r, p - r.view.eye_render.xyz, coord.xy, t))
        return false;
    coord.z = froxel_slice(t, r.volume.grid.z, r.scene.near_range) / float(r.volume.grid.z);
    return all(coord >= 0.0) && all(coord <= 1.0) && t <= r.scene.near_range;
}

// Whether proxy `p`'s box can reach view `v`'s image: false when all its corners lie outside
// one side of the frustum, with room for the view's jitter.
bool proxy_in_frustum(SceneRoot* s, ViewConstants* v, MediumProxyGpu p)
{
    float3 center = proxy_render_center(s, p) - v.eye_render.xyz;
    uint outside = 0x1F;
    for (uint i = 0; i < 8; i++)
    {
        float3 corner = center;
        corner += ((i & 1u) != 0 ? 1.0 : -1.0) * p.axis_x;
        corner += ((i & 2u) != 0 ? 1.0 : -1.0) * p.axis_y;
        corner += ((i & 4u) != 0 ? 1.0 : -1.0) * p.axis_z;
        float3 d = mul(v.view_from_world_rotation, float4(corner, 0.0));
        float4 c = mul(v.clip_from_view, float4(d, 1.0));
        float w = 1.01 * c.w;
        uint sides = (c.x > w ? 1u : 0u) | (c.x < -w ? 2u : 0u) | (c.y > w ? 4u : 0u) | (c.y < -w ? 8u : 0u) | (c.w <= 0.0 ? 16u : 0u);
        outside &= sides;
    }
    return outside == 0;
}

// The view's shadowed directional lights this frame: the brightest by selection weight,
// kept in order until another light outweighs one of them by FROXEL_ORDER_HYSTERESIS. Also
// counts the medium proxies in the view's frustum.
public void froxel_order(FroxelRoot r)
{
    LightSetGpu* set = r.set;
    FroxelLights* out = r.volume.lights;
    uint limit = min(min(r.shadowed, MAX_FROXEL_SHADOWED_LIGHTS), set.directional_count);
    uint ids[MAX_FROXEL_SHADOWED_LIGHTS];
    uint count = 0;
    // The last frame's lights that still exist, in their slots.
    for (uint j = 0; j < min(out.count, limit); j++)
    {
        for (uint k = 0; k < set.directional_count; k++)
        {
            if (set.directional_ids[k] == out.ids[j] && set.directional[out.ids[j]].weight > 0.0)
            {
                ids[count++] = out.ids[j];
                break;
            }
        }
    }
    bool changed = count != out.count;
    // Fill free slots with the brightest others, then swap in any that outweighs the
    // dimmest shadowed light by the hysteresis.
    for (uint round = 0; round < 2 * MAX_FROXEL_SHADOWED_LIGHTS && limit > 0; round++)
    {
        uint best = NO_LIGHT;
        float best_weight = 0.0;
        for (uint k = 0; k < set.directional_count; k++)
        {
            uint id = set.directional_ids[k];
            bool taken = false;
            for (uint j = 0; j < count; j++)
                taken = taken || ids[j] == id;
            float w = set.directional[id].weight;
            if (!taken && w > best_weight)
            {
                best = id;
                best_weight = w;
            }
        }
        if (best == NO_LIGHT)
            break;
        if (count < limit)
        {
            ids[count++] = best;
            changed = true;
            continue;
        }
        uint dimmest = 0;
        for (uint j = 1; j < count; j++)
        {
            if (set.directional[ids[j]].weight < set.directional[ids[dimmest]].weight)
                dimmest = j;
        }
        if (best_weight <= FROXEL_ORDER_HYSTERESIS * set.directional[ids[dimmest]].weight)
            break;
        ids[dimmest] = best;
        changed = true;
    }
    for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
        out.ids[j] = j < count ? ids[j] : NO_LIGHT;
    out.count = count;
    out.changed = changed ? 1 : 0;
    uint proxies = 0;
    for (uint i = 0; i < r.scene.proxy_capacity; i++)
    {
        MediumProxyGpu p = r.scene.proxies[i];
        if ((p.flags & PROXY_LIVE) != 0 && proxy_in_frustum(r.scene, r.view, p))
            proxies++;
    }
    out.proxies = proxies;
    out.far_smoke = 0;
    out.eye = 0;
    FroxelQueue q = FroxelQueue();
    for (uint b = 0; b < FROXEL_BATCHES; b++)
    {
        q.batches[b].froxels.groups_z = 1;
        q.batches[b].jobs.groups_z = 1;
        q.batches[b].flagged.groups_z = 1;
        q.batches[b].walks.groups_z = 1;
    }
    q.counts.proxies = proxies;
    *r.queue = q;
}

// Most surfaces a column's ray passes looking for the one leaving its interior, and most of the
// interiors' surfaces it keeps for the light pass (`FroxelRoot.crossings`).
static const uint EYE_CROSSINGS = 8;

// A column's entries in `FroxelRoot.crossings`: its kept crossings and the end of their list.
static const uint EYE_CROSSING_SLOTS = EYE_CROSSINGS + 1;

// A kept crossing's material word: the ray meets the surface's front.
static const uint EYE_FRONT = 1u << 31;

// Whether anything can lie in an interior at the near plane this frame: the view says the eye
// does, a layer rastered before the near plane, or the G-buffer has no layer tiles to say.
bool eye_may_be_inside(FroxelRoot r)
{
    uint* marks = r.gbuffer.layer_tiles;
    return r.camera_medium != MATERIAL_NONE || marks == nullptr || marks[layer_tile_count(r.gbuffer.extent)] != 0;
}

// Finds what of column `column` the interior at its near-plane point holds: rays from the eye,
// to the near plane until they are inside an interior and on to `near_range` from there. A body
// of another material inside that interior does not end it. For the light pass, which finds what
// holds each listed froxel's point from them (`froxel_walk`), it keeps the interiors' surfaces the
// column's ray crosses as far as its listed froxels reach (`FroxelRoot.crossings`). The rays look
// only where the column meets the box of solid glass (`glass_span`), as no interior's surface lies
// outside it.
public void froxel_eye_column<S : ISurfaces>(FroxelRoot r, uint2 column)
{
    EyeColumn out = EyeColumn();
    out.interior = EyeInterior();
    out.end = positive_infinity();
    out.seen = farthest_surface(r, column);
    uint index = column.y * r.volume.grid.x + column.x;
    bool near = eye_may_be_inside(r);
    uint kept = 0;
    // How far the kept crossings are all of those the column's ray meets: past EYE_CROSSINGS
    // surfaces the search stops short of its end.
    float complete = positive_infinity();
    if (near || r.crossings != nullptr)
    {
        SceneRoot* s = r.scene;
        ViewConstants* v = r.view;
        float3 dir = column_direction(r, column);
        float3 eye = v.eye_render.xyz;
        HitContext context = hit_context(HIT_PRIMARY, 0, camera_cone(v), 0.0);
        float t_near = v.clip_from_view[2][3] * length(unjittered_ray(v, column_pixel(r, float2(column))));
        Interior list = Interior();
        if (r.camera_medium != MATERIAL_NONE)
            list.cross(r.scene, r.camera_medium, true);
        float2 span;
        bool meets = glass_span(s, eye, dir, s.near_range, span);
        float keeps = r.crossings != nullptr && meets ? min(span.y, column_reach(r, column)) : 0.0;
        float at = span.x;
        bool ended = !meets;
        for (uint k = 0; meets && k < EYE_CROSSINGS; k++)
        {
            // To the near plane for the list there, on to `near_range` from inside an interior for
            // the surface leaving it, and as far as the light pass keeps surfaces.
            float looks = near ? (list.count > 0 && isinf(out.end) ? s.near_range : t_near) : 0.0;
            float t_max = min(max(looks, keeps), span.y) - at;
            float step;
            uint m;
            bool front;
            if (!(t_max > 0.0) || !next_surface<S>(s, v, context, eye + dir * at, dir, t_max, step, m, front))
            {
                ended = true;
                break;
            }
            float crossing = at + step;
            at = crossing + 1e-4 * (1.0 + crossing);
            if (m == MATERIAL_NONE)
                continue;
            if (crossing <= keeps && kept < EYE_CROSSINGS)
            {
                uint* c = r.crossings + 2 * (index * EYE_CROSSING_SLOTS + kept);
                c[0] = asuint(crossing);
                c[1] = m | (front ? EYE_FRONT : 0);
                kept++;
            }
            if (!near)
                continue;
            if (crossing < t_near)
            {
                uint before = list.innermost();
                list.cross(s, m, front);
                if (list.innermost() != before)
                    out.start = crossing;
            }
            else if (isinf(out.end) && m == list.innermost() && !front)
                out.end = crossing;
        }
        if (!ended)
            complete = at;
        if (near)
        {
            out.interior = EyeInterior(list);
            if (list.count > 0)
            {
                InterlockedOr(r.volume.lights.eye, 1u);
                InterlockedAdd(r.queue.counts.eye_columns, 1u);
            }
        }
    }
    if (r.crossings != nullptr)
    {
        uint* c = r.crossings + 2 * (index * EYE_CROSSING_SLOTS + kept);
        c[0] = asuint(complete);
        c[1] = MATERIAL_NONE;
    }
    r.volume.eye[index] = out;
}

// How far from the eye the points the light pass's froxels of column `column` sample may lie: to
// the far boundary of the last slice it lists (`froxel_list`).
float column_reach(FroxelRoot r, uint2 column)
{
    float near_range = r.scene.near_range;
    float far = farthest_surface(r, column);
    if (!(far < near_range))
        return near_range;
    return froxel_distance(min(floor(froxel_slice(far, r.volume.grid.z, near_range)) + 1.0, float(r.volume.grid.z)), r.volume.grid.z, near_range);
}

// The interiors that hold the point `t` m along column `column`'s ray, from the eye's and the
// surfaces its ray crosses before it (`froxel_eye_column`), as far as the column kept them all: in
// `complete` the distance past which the caller finds the rest.
Interior column_interiors(FroxelRoot r, uint2 column, float t, out float complete)
{
    Interior list = Interior();
    if (r.camera_medium != MATERIAL_NONE)
        list.cross(r.scene, r.camera_medium, true);
    uint* c = r.crossings + 2 * ((column.y * r.volume.grid.x + column.x) * EYE_CROSSING_SLOTS);
    complete = positive_infinity();
    for (uint i = 0; i < EYE_CROSSING_SLOTS; i++)
    {
        uint m = c[2 * i + 1];
        if (m == MATERIAL_NONE)
        {
            complete = asfloat(c[2 * i]);
            break;
        }
        if (!(asfloat(c[2 * i]) < t))
            break;
        list.cross(r.scene, m & ~EYE_FRONT, (m & EYE_FRONT) != 0);
    }
    return list;
}

// Sets column `column`'s `slices`. A pixel's own surface may lie past its neighbors', so a
// column's interior reaches as far as theirs in the same interior within one column spacing, as
// active froxels reach past their tiles' surfaces.
public void froxel_eye_reach(FroxelRoot r, uint2 column)
{
    uint index = column.y * r.volume.grid.x + column.x;
    EyeColumn* eye = r.volume.eye;
    EyeColumn c = eye[index];
    uint slices = 0;
    if (!c.interior.empty())
    {
        float end = c.end;
        int2 last = int2(r.volume.grid.xy) - 1;
        for (int y = max(int(column.y) - 1, 0); y <= min(int(column.y) + 1, last.y); y++)
        {
            for (int x = max(int(column.x) - 1, 0); x <= min(int(column.x) + 1, last.x); x++)
            {
                EyeColumn other = eye[uint(y) * r.volume.grid.x + uint(x)];
                if (other.interior.innermost() == c.interior.innermost())
                    end = max(end, other.end);
            }
        }
        float near_range = r.scene.near_range;
        slices = end < near_range ? min(uint(ceil(froxel_slice(end, r.volume.grid.z, near_range))), r.volume.grid.z) : r.volume.grid.z;
    }
    eye[index].slices = slices;
}

// Whether column `c`'s interior holds its slice `k`, of `slices` to `near_range`.
bool eye_holds(EyeColumn c, uint k, uint slices, float near_range)
{
    return k < c.slices && froxel_distance(float(k + 1), slices, near_range) > c.start;
}

// Whether slice `k` of column `c`, of `slices` to `near_range`, starts in front of the farthest
// surface its lookups see, so that the light pass lights it.
bool eye_sees(EyeColumn c, uint k, uint slices, float near_range)
{
    return froxel_distance(float(k), slices, near_range) < c.seen;
}

// Whether froxel `f`, in column `c`, keeps the distance its chains spend in the eye's interior
// over their visibility (`FroxelRoot.arrival`).
bool froxel_keeps_arrival(FroxelRoot r, EyeColumn c, uint3 f)
{
    return r.arrival.index != IMAGE_NONE && eye_holds(c, f.z, r.volume.grid.z, r.scene.near_range);
}

// Whether froxel `f`, whose column's interior is `c`, takes from the world cache all
// the light that reaches it but the lights' along the straight way or the chain its own walks find:
// what the interior scatters more than once or its surfaces send back, the environment's, which they
// bend, and the lights' other chains, which one froxel's seeds find too rarely to show evenly. Update
// paths bring the cells these (`CacheUpdate`) where the interior scatters and cells resolve it at
// the eye, which they start from (`path_scatters`).
bool froxel_reads_cells(FroxelRoot r, EyeColumn c, uint3 f)
{
    if (!may(MAY_SCATTERING) || r.cache == nullptr || !froxel_keeps_arrival(r, c, f))
        return false;
    InteriorMedium im = interior_medium(r.scene, c.interior.innermost());
    return any(im.sigma_s > 0.0) && cache_medium_resolves(r.cache, r.scene, r.view.eye_render.xyz, im.sigma_t);
}

// The Henyey-Greenstein anisotropy of a froxel's smoke from the luminance of its scatter words
// and its anisotropy word: 0 for no scatter. The words round apart, so the ratio can stray past
// ±1 by their rounding; it is kept in a particle's range (`particle_anisotropy`).
float smoke_anisotropy(float scatter, uint word)
{
    return scatter > 0.0 ? particle_anisotropy(2.0 * float(word) / scatter - 1.0) : 0.0;
}

// The first of froxel `f`'s words in `FroxelRoot.smoke`.
public uint smoke_index(FroxelRoot r, uint3 f)
{
    return SMOKE_WORDS * froxel_index(r, f);
}

// Writes froxel `f`'s medium and clears its smoke.
public void froxel_inject<M : IMedium>(FroxelRoot r, uint3 f)
{
    Sampler rng = froxel_sampler(r, f);
    float3 x = froxel_sample(r, f, rng);
    FroxelMaterial m = FroxelMaterial();
    if (!eye_holds(r.volume.eye[f.y * r.volume.grid.x + f.x], f.z, r.volume.grid.z, r.scene.near_range))
        m = froxel_material(M.sample(r.scene.medium, x));
    r.sigma.store(f, quantize_half(m.sigma, float4(0.5)));
    r.words.store(f, m.words);
    if (r.smoke != nullptr)
    {
        uint first = smoke_index(r, f);
        for (uint i = 0; i < SMOKE_WORDS; i++)
            r.smoke[first + i] = 0;
    }
}

// Whether a pixel may see smoke in slice `k` of column `cell`: where a surface hides it, only one of
// the view's background layer.
public bool smoke_seen(FroxelRoot r, uint2 cell, uint k)
{
    return r.volume.layered != 0 || eye_sees(r.volume.eye[cell.y * r.volume.grid.x + cell.x], k, r.volume.grid.z, r.scene.near_range);
}

// Whether no pixel sees any of the smoke that lies between column coordinates `low` and `high` and
// no nearer than `near` along the view's axis: neither in the froxels it adds to, which every pixel
// within one column of theirs reads up to the slice its surface lies in, nor on the pixels' own rays
// past `near_range`.
public bool smoke_hidden(FroxelRoot r, float2 low, float2 high, float near)
{
    if (r.volume.layered != 0)
        return false;
    ViewConstants* v = r.view;
    float2 spacing = column_spacing(r);
    float2 lo = low * spacing;
    float2 hi = high * spacing;
    // A froxel reaches half a column past its ray.
    float2 from = max(lo - 1.5 * spacing, 0.0);
    float2 to = min(hi + 1.5 * spacing, float2(v.extent));
    float seen = surface_distance(v, farthest_depth(v, r.gbuffer.hzb, from, to), from, to);
    // The least oblique ray that may meet the smoke.
    float2 a = unjittered_ray(v, lo).xy;
    float2 b = unjittered_ray(v, hi).xy;
    float2 q = clamp(float2(0.0), min(a, b), max(a, b));
    float t = near * sqrt(1.0 + dot(q, q));
    float near_range = r.scene.near_range;
    uint slices = r.volume.grid.z;
    return (t < near_range ? froxel_distance(floor(froxel_slice(t, slices, near_range)), slices, near_range) : t) >= seen;
}

bool froxel_shadowed(FroxelLights* lights, uint id)
{
    bool found = false;
    for (uint j = 0; j < lights.count; j++)
        found = found || lights.ids[j] == id;
    return found;
}

float3 limit_incident(float3 c)
{
    float m = max_component(c);
    return !all(isfinite(c)) ? float3(0.0) : m > FROXEL_INCIDENT_MAX ? c * (FROXEL_INCIDENT_MAX / m) : c;
}

// The winner of `froxel_local`'s resampling and what its shadow ray multiplies.
struct FroxelLocal
{
    // The winner; `traced` false where no candidate had weight.
    ResolvedLightSample chosen;
    bool traced;
    // Its radiance, and the resampling's weight sum over its target.
    float3 radiance;
    float scale;
    float t_max;
}

// Light reaching point `x` of froxel `f`'s tile from the scene's lights other than the
// shadowed directional ones, as mean radiance over the sphere once its shadow ray's visibility
// multiplies it: FROXEL_TILE_CANDIDATES tile samples, one direction of the environment drawn
// uniformly over the sphere and one unshadowed directional light by selection weight, resampled
// by luminance. The tiles draw the environment where it is brighter than its mean alone, which
// the uniform direction covers; the two weigh the environment by the balance heuristic. A froxel
// that takes the environment from the world cache draws none of it (`cells`).
FroxelLocal froxel_local(FroxelRoot r, uint3 f, float3 x, bool cells, inout Sampler rng)
{
    FroxelLocal local;
    local.chosen = no_candidate();
    local.traced = false;
    local.radiance = float3(0.0);
    local.scale = 0.0;
    local.t_max = 0.0;
    LightSetGpu* set = r.set;
    bool tiles = light_tiles(set);
    uint tile = light_tile(uint2(column_pixel(r, float2(f.xy))), set.frame);
    ResolvedLightSample chosen = no_candidate();
    float chosen_target = 0.0;
    float sum = 0.0;
    bool sky = set.environment.mean.a > 0.0;
    // The tile candidates' density of the environment over its own (`environment_pdf`).
    float tile_sky = tiles ? float(FROXEL_TILE_CANDIDATES) * global_selection(set, feedback_environment(set)) : 0.0;
    for (uint i = 0; i < FROXEL_TILE_CANDIDATES; i++)
    {
        float pick = rng.next();
        float2 u = rng.next2();
        float u_choose = rng.next();
        if (!tiles)
            continue;
        uint index = min(uint(pick * float(TILE_SIZE)), TILE_SIZE - 1);
        ResolvedLightSample c = resolve_light_sample(set, set.tiles[tile * TILE_SIZE + index], x, u);
        float target = c.pdf > 0.0 ? luminance_rec2020(c.radiance) : 0.0;
        bool environment = c.kind == LIGHT_SAMPLE_ENVIRONMENT && sky;
        float w = target / (float(FROXEL_TILE_CANDIDATES) * c.pdf + (environment ? INV_FOUR_PI : 0.0));
        if (!(w > 0.0) || !isfinite(w) || (cells && c.kind == LIGHT_SAMPLE_ENVIRONMENT))
            continue;
        sum += w;
        if (u_choose * sum < w)
        {
            chosen = c;
            chosen_target = target;
        }
    }
    float2 u_sky = rng.next2();
    float u_sky_choose = rng.next();
    if (sky && !cells)
    {
        ResolvedLightSample c = no_candidate();
        c.dir = sample_uniform_sphere(u_sky);
        c.distance = positive_infinity();
        c.radiance = environment_map(set.environment, c.dir);
        c.pdf = INV_FOUR_PI;
        c.light = feedback_environment(set);
        float target = luminance_rec2020(c.radiance);
        float w = target / (tile_sky * environment_pdf(set.environment, c.dir) + INV_FOUR_PI);
        if (w > 0.0 && isfinite(w))
        {
            sum += w;
            if (u_sky_choose * sum < w)
            {
                chosen = c;
                chosen_target = target;
            }
        }
    }
    // The unshadowed directional lights, drawn by weight.
    float pick = rng.next();
    float2 u = rng.next2();
    float u_choose = rng.next();
    float total = 0.0;
    for (uint k = 0; k < set.directional_count; k++)
    {
        uint id = set.directional_ids[k];
        if (!froxel_shadowed(r.volume.lights, id))
            total += set.directional[id].weight;
    }
    if (total > 0.0)
    {
        float target_weight = pick * total;
        float acc = 0.0;
        uint id = NO_LIGHT;
        for (uint k = 0; k < set.directional_count; k++)
        {
            uint j = set.directional_ids[k];
            float wj = froxel_shadowed(r.volume.lights, j) ? 0.0 : set.directional[j].weight;
            if (wj > 0.0)
            {
                id = j;
                if (target_weight < acc + wj)
                    break;
            }
            acc += wj;
        }
        ResolvedLightSample c = no_candidate();
        float cone_pdf;
        c.dir = directional_sample(set.scene.lights[id], u, cone_pdf);
        c.distance = positive_infinity();
        c.radiance = disc_radiance(set, id, c.dir) * set.directional[id].transmittance;
        c.pdf = set.directional[id].weight / total * cone_pdf;
        c.kind = LIGHT_SAMPLE_DIRECTIONAL;
        c.light = id;
        float target = luminance_rec2020(c.radiance);
        float w = target / c.pdf;
        if (w > 0.0 && isfinite(w))
        {
            sum += w;
            if (u_choose * sum < w)
            {
                chosen = c;
                chosen_target = target;
            }
        }
    }
    if (!(sum > 0.0))
        return local;
    local.chosen = chosen;
    local.traced = true;
    local.radiance = chosen.kind == LIGHT_SAMPLE_DIRECTIONAL ? disc_radiance(set, chosen.light, chosen.dir) : chosen.radiance;
    local.scale = sum / chosen_target;
    local.t_max = isfinite(chosen.distance) ? chosen.distance * (1.0 - 1e-4) : chosen.distance;
    return local;
}

// The index of froxel `f` in the volume, x fastest.
uint froxel_index(FroxelRoot r, uint3 f)
{
    return f.x + r.volume.grid.x * (f.y + r.volume.grid.y * f.z);
}

// The froxel of index `i`.
uint3 indexed_froxel(FroxelRoot r, uint i)
{
    uint row = i / r.volume.grid.x;
    uint slice = row / r.volume.grid.y;
    return uint3(i - row * r.volume.grid.x, row - slice * r.volume.grid.y, slice);
}

// The texel of froxel `f` of a volume of `slices` slices for the view's shadowed light `j` in a
// froxel arrival volume (`FroxelRoot.arrival`).
uint3 arrival_texel(uint3 f, uint j, uint slices)
{
    return uint3(f.xy, f.z + j * slices);
}

// The texture coordinates in an arrival volume of `lights` lights' slices for light `j` of froxel
// volume coordinates `coord` (`froxel_coord`) of a volume of `slices` slices, kept within light
// j's slices so that filtering reads no other light's.
public float3 arrival_coord(float3 coord, uint j, uint slices, uint lights)
{
    float z = clamp(coord.z * float(slices), 0.5, float(slices) - 0.5);
    return float3(coord.xy, (z + float(j * slices)) / float(lights * slices));
}

// What the last frame's volume holds at froxel `f`'s center, `coord` there (`froxel_history_coord`):
// how much of a full history in x, 0 for none, and in the rest the visibility of the shadowed lights
// past the first, times that (`FroxelRoot.visibility`).
float4 froxel_held(FroxelRoot r, uint3 f, out float3 coord)
{
    coord = float3(0.0);
    float3 center = r.view.eye_render.xyz + column_direction(r, f.xy) * froxel_distance(float(f.z) + 0.5, r.volume.grid.z, r.scene.near_range);
    if (r.held == 0 || !froxel_history_coord(r, center, coord))
        return float4(0.0);
    return r.visibility_history.get<Texture3D<float4>>().SampleLevel(r.sampler.get(), coord, 0.0);
}

// How much of a full history one that `held` as much holds with a new sample, which adds FROXEL_BLEND
// and once the history is full takes the place of as much of it.
float history_with(float held)
{
    return min(held, 1.0 - FROXEL_BLEND) + FROXEL_BLEND;
}

// What of it such a history keeps beside the sample: all of it until it is full.
float history_keep(float held)
{
    return held > 1.0 - FROXEL_BLEND ? (1.0 - FROXEL_BLEND) / held : 1.0;
}

// Whether a history that `held` as much of a full one is full but for a sample, give or take what
// its texels round.
bool history_full(float held)
{
    return held > 1.0 - 1.5 * FROXEL_BLEND;
}

// Whether a froxel that `held` as much of one is lit at its turns alone (`froxel_turn`) and holds its
// light over the frame between. A sample weighs the same in its history as in one lit every frame,
// which keeps its light as even and has it follow a change in twice the frames. In the first frames
// it is seen, or where the shadowed lights change, it is lit whatever its turn.
bool froxel_steady(FroxelRoot r, float held)
{
    return r.volume.lights.changed == 0 && history_full(held);
}

// The rest of what a froxel held in the last frame at `coord`, times how much of a full history that
// is (`froxel_held`): isotropic incident light with the first of the view's `lights` shadowed lights'
// visibility, each one's arrival (`FroxelRoot.arrival`) and chain (`FroxelRoot.chain`); and its
// seeded walks' yield (`FroxelRoot.seed_yield`). All zero where it `held` nothing.
void froxel_history(FroxelRoot r, bool held, float3 coord, uint lights, out float4 incident, out float4 arrival[MAX_FROXEL_SHADOWED_LIGHTS], out float4 chain[MAX_FROXEL_SHADOWED_LIGHTS], out float yield)
{
    incident = float4(0.0);
    yield = 0.0;
    for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
    {
        arrival[j] = float4(0.0);
        chain[j] = float4(0.0);
    }
    if (!held)
        return;
    SamplerState s = r.sampler.get();
    if (r.arrival.index != IMAGE_NONE)
    {
        // Unrolled, so each light's arrival keeps registers rather than a run-time indexed array.
        [unroll]
        for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
        {
            if (j < lights)
                arrival[j] = r.arrival_history.get<Texture3D<float4>>().SampleLevel(s, arrival_coord(coord, j, r.volume.grid.z, r.shadowed), 0.0);
        }
    }
    if (r.chain.index != IMAGE_NONE)
    {
        [unroll]
        for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
        {
            if (j < lights)
                chain[j] = r.chain_history.get<Texture3D<float4>>().SampleLevel(s, arrival_coord(coord, j, r.volume.grid.z, r.shadowed), 0.0);
        }
    }
    incident = r.incident_history.get<Texture3D<float4>>().SampleLevel(s, coord, 0.0);
    if (r.seed_yield.index != IMAGE_NONE)
        yield = r.seed_yield_history.get<Texture3D<float4>>().SampleLevel(s, coord, 0.0).x;
}

// Separates the numbers froxels round their history by from their samples.
static const uint FROXEL_ROUND_STREAM = 0x68E31DA4;

// Four numbers froxel `f` rounds its `k`th texel of history by.
float4 froxel_round(FroxelRoot r, uint3 f, uint k)
{
    uint4 h = pcg4d(uint4(f.xy, f.z + r.volume.grid.z * k, hash_combine(r.seed ^ FROXEL_ROUND_STREAM, r.frame)));
    return float4(unit_float(h.x), unit_float(h.y), unit_float(h.z), unit_float(h.w));
}

// What texels of 8 bits, or of 16 where `halves`, hold of `held`, whose rest is multiplied by its x,
// how much of a full history it is: each value rounded at random by `u` to one of the two around it,
// the rest by what x rounds to, which leaves them the same over it.
float4 round_held(float4 held, float4 u, bool halves = false)
{
    float x = halves ? quantize_half(held.x, u.x) : floor(held.x * 255.0 + u.x) / 255.0;
    float3 rest = held.x > 0.0 ? held.yzw * (x / held.x) : float3(0.0);
    return float4(x, halves ? quantize_half(rest, u.yzw) : floor(rest * 255.0 + u.yzw) / 255.0);
}

// Writes what froxel `f` holds, as `froxel_held` and `froxel_history` read it, for `lights` shadowed
// lights. Each value rounds at random to one of the two its texel can hold around it: a frame moves
// a history by a small share of what its light has left to go, which rounded any other way would
// stop short of it.
void froxel_store(FroxelRoot r, uint3 f, uint lights, float4 visibility, float4 incident, float4 arrival[MAX_FROXEL_SHADOWED_LIGHTS], float4 chain[MAX_FROXEL_SHADOWED_LIGHTS], float yield)
{
    // 8 bits where no chain takes a visibility past 1.
    float4 rounded = round_held(visibility, froxel_round(r, f, 1), r.chain.index != IMAGE_NONE);
    r.visibility.store(f, rounded);
    float per = visibility.x > 0.0 ? rounded.x / visibility.x : 0.0;
    if (r.chain.index != IMAGE_NONE)
    {
        [unroll]
        for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
        {
            if (j < lights)
                r.chain.store(arrival_texel(f, j, r.volume.grid.z), quantize_half(chain[j] * per, froxel_round(r, f, 3 + j)));
        }
    }
    r.incident.store(f, quantize_half(incident * per, froxel_round(r, f, 0)));
    if (r.seed_yield.index != IMAGE_NONE)
        r.seed_yield.store(f, quantize_half(yield, froxel_round(r, f, 2).x));
    if (r.arrival.index != IMAGE_NONE)
    {
        [unroll]
        for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
        {
            if (j < lights)
                r.arrival.store(arrival_texel(f, j, r.volume.grid.z), quantize_half(arrival[j] * per, froxel_round(r, f, 3 + MAX_FROXEL_SHADOWED_LIGHTS + j)));
        }
    }
}

// The most froxels a batch lights.
uint batch_froxels(FroxelRoot r)
{
    return (r.volume.grid.x * r.volume.grid.y * r.volume.grid.z + FROXEL_BATCHES - 1) / FROXEL_BATCHES;
}

// Lists froxel `f` for the light pass where it lies in front of the farthest surface that the
// pixels whose lookups read its column see, unless it waits for its turn (`froxel_steady`), and
// carries what any other holds over from the last frame, which fades where no pixel sees it
// (FROXEL_FADE). Every lane of a wave takes part, those past the volume with `valid` false.
public void froxel_list(FroxelRoot r, uint3 f, bool valid)
{
    bool lit = false;
    if (valid)
    {
        bool seen = eye_sees(r.volume.eye[f.y * r.volume.grid.x + f.x], f.z, r.volume.grid.z, r.scene.near_range);
        lit = seen && froxel_turn(r, f);
        float3 coord = float3(0.0);
        float4 visibility = float4(0.0);
        if (!lit)
        {
            visibility = froxel_held(r, f, coord);
            lit = seen && !froxel_steady(r, visibility.x);
        }
        if (!lit)
        {
            uint lights = r.volume.lights.count;
            // Other shadowed lights than the last frame's leave it none of what it held of those.
            float kept = seen ? 1.0 : r.volume.lights.changed != 0 ? 0.0 : FROXEL_FADE;
            visibility *= kept;
            float4 incident;
            float4 arrival[MAX_FROXEL_SHADOWED_LIGHTS];
            float4 chain[MAX_FROXEL_SHADOWED_LIGHTS];
            float yield;
            froxel_history(r, visibility.x > 0.0, coord, lights, incident, arrival, chain, yield);
            for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
            {
                arrival[j] *= kept;
                chain[j] *= kept;
            }
            froxel_store(r, f, lights, visibility, incident * kept, arrival, chain, yield * kept);
        }
    }
    uint end;
    // The queue and each batch start with their froxels' list, whose address Metal takes no other way.
    uint at = wave_append((RayList*)r.queue, lit, end);
    if (lit)
        r.lit[at] = froxel_index(r, f);
    uint most = batch_froxels(r);
    for (uint b = 0; b < FROXEL_BATCHES; b++)
    {
        RayList* froxels = (RayList*)(r.batch + b);
        uint own = min(max(end, b * most) - b * most, most);
        cover(froxels, own);
        if (WaveIsFirstLane() && own > 0)
            InterlockedMax(froxels.count, own);
    }
}

// The listed froxel that lane `lane` of workgroup `group` of a light pass kernel takes, as its
// index in the list; false past the list.
bool listed_froxel(FroxelRoot r, uint3 group, uint lane, out uint k)
{
    k = list_index(group, lane);
    return k < r.batch.froxels.count;
}

// The light pass's kernels by lane: `froxel_walk`, `froxel_sample_rays` and `froxel_accumulate`
// over the listed froxels in workgroups of FROXEL_LIGHT_GROUP, `froxel_retrace` over the flagged
// rays in workgroups of RAY_GROUP.
public void froxel_walk_lane<S : ISurfaces>(FroxelRoot r, uint3 group, uint lane)
{
    uint k;
    bool inside = false;
    if (listed_froxel(r, group, lane, k))
        inside = froxel_walk<S>(r, k);
    // A shadowed light's job from inside an interior walks at once (`froxel_sample_rays`): its
    // froxel appends one per light.
    if (!inside)
        return;
    uint count = r.volume.lights.count;
    uint at;
    InterlockedAdd(r.walks.list.count, count, at);
    uint active = r.batch.froxels.count;
    for (uint j = 0; j < count; j++)
        r.walks.jobs[at + j] = j * active + k;
}

public void froxel_sample_lane<S : ISurfaces>(FroxelRoot r, uint3 group, uint lane)
{
    uint k;
    bool valid = listed_froxel(r, group, lane, k);
    froxel_sample_rays<S>(r, k, valid);
}

// Weighs the coat and fuzz of listed froxel `k`'s winner's emitter where its sample kernel left
// them (`FroxelRays.scale`): the winner's point on the emitter is where its job's ray, which
// stops short of it by a part in 10^4, would reach it.
public void froxel_view_lane<S : ISurfaces>(FroxelRoot r, uint3 group, uint lane)
{
    uint k;
    if (!may2(MAY2_COATED_EMITTERS) || !listed_froxel(r, group, lane, k))
        return;
    FroxelRays rays = r.rays[k];
    if (!(rays.scale < 0.0))
        return;
    RayJob job = r.trace.jobs[rays.winner];
    float3 dir = job.direction();
    uint3 kept = asuint(r.view_layers[k]);
    ResolvedLightSample c = no_candidate();
    c.dir = dir;
    c.light = kept.x;
    c.position = kept.y;
    c.triangle = kept.z;
    c.point = job.origin + dir * (job.t_max / (1.0 - 1e-4));
    r.view_layers[k] = emitter_view_layer<S>(r.set, c, interior_ior(r.scene, froxel_around(r.around, k).innermost()));
    r.rays[k].scale = -rays.scale;
}

public void froxel_retrace_lane<S : ISurfaces, M : IMedium>(FroxelRoot r, uint3 group, uint lane)
{
    uint n = list_index(group, lane);
    if (n < r.trace.lists[1].count)
        froxel_retrace<S, M>(r, r.trace.flagged[n]);
}

// Appends the job that lane `lane` of workgroup `group` takes to the jobs that walk where its
// retrace left it to its walk (SHADOW_WALKS) and its froxel walks at this frame (`walk_weight`), it
// recalls a chain (JOB_RECALL) or its seeds look for chains (JOB_SEEDS), which a kernel of its own
// does so that the retrace holds nothing across its trace for it. Every lane of the wave takes part.
public void froxel_walk_append_lane(FroxelRoot r, uint3 group, uint lane)
{
    uint i = list_index(group, lane);
    bool walks = false;
    bool recalled = false;
    bool seed_only = false;
    float seeding = 0.0;
    if (i < r.trace.lists[0].count)
    {
        RayJob job = r.trace.jobs[i];
        bool left = r.trace.results[i].status() == SHADOW_WALKS;
        bool starts = job.has(JOB_SEEDS | JOB_RECALL);
        if (left || starts)
        {
            FroxelRays rays = r.rays[job.user()];
            bool own = left && rays.walk_weight() > 0;
            walks = own || starts;
            recalled = !own && job.has(JOB_RECALL);
            seed_only = starts && !own && !recalled;
            if (walks)
                seeding = rays.seeding();
        }
    }
    froxel_walk_append(r, walks, i);
    uint4 counts = uint4(WaveActiveCountBits(recalled), WaveActiveCountBits(seed_only), WaveActiveCountBits(seeding > 0.0), WaveActiveCountBits(seeding == 1.0));
    if (WaveIsFirstLane() && any(counts != 0))
    {
        InterlockedAdd(r.queue.counts.recalled_walks, counts.x);
        InterlockedAdd(r.queue.counts.seed_only_walks, counts.y);
        InterlockedAdd(r.queue.counts.seeding_walks, counts.z);
        InterlockedAdd(r.queue.counts.certain_seeding_walks, counts.w);
    }
}

public void froxel_accumulate_lane<M : IMedium>(FroxelRoot r, uint3 group, uint lane)
{
    uint k;
    if (listed_froxel(r, group, lane, k))
        froxel_accumulate<M>(r, k);
}

// Appends job `i` to the jobs that walk where `take`. Every lane of the wave takes part.
void froxel_walk_append(FroxelRoot r, bool take, uint i)
{
    if (r.walks == nullptr)
        return;
    uint end;
    uint at = wave_append(r.walks.list, take, end);
    if (take)
        r.walks.jobs[at] = i;
}

// The extent of the launch of the jobs that walk: one walk per slot, `slots` at most, each slot's
// thread walking the jobs a launch's width apart (`path_froxel_walks`).
public void froxel_walk_slices(FroxelRoot r)
{
    FroxelWalkList* w = r.walks;
    RayList l = { min(w.list.count, w.slots), 1, 1, 0 };
    w.slices[0] = l;
}

// What the light pass keeps of a listed froxel between its kernels, 20 bytes: its local winner's job
// and what that ray's visibility multiplies, and how its jobs walk.
public struct FroxelRays
{
    uint winner;         // the local winner's job, NO_JOB for none
    // The winner's resampling weight sum over its target. A winner whose emitter's coat or fuzz the
    // view kernel has yet to weigh (`froxel_view`) holds it negated, and its light, list position and
    // triangle in `FroxelRoot.view_layers`.
    float scale;
    float peak;          // the largest component of the winner's radiance
    uint tint_xy;        // the radiance over `peak` as halves
    uint tint_z;         // the last of them; `seeding` times 255 from bit 16; `walk_weight` from bit 24; `reads_cells` in bit 31

    public __init(uint winner, float scale, float3 radiance, float seeding, uint walk_weight, bool reads_cells)
    {
        this.winner = winner;
        this.scale = scale;
        peak = max_component(radiance);
        float3 tint = peak > 0.0 ? radiance / peak : float3(0.0);
        tint_xy = pack_half2x16(tint.xy);
        tint_z = pack_half(tint.z) | (pack_unorm8(seeding) << 16) | (walk_weight << 24) | (reads_cells ? 1u << 31 : 0);
    }

    // The winner's radiance.
    public float3 radiance()
    {
        return peak * float3(unpack_half2x16(tint_xy), unpack_half(tint_z));
    }

    // The chance its seeded walks run at this frame (`seed_chance`), 0 where they do not run.
    public float seeding()
    {
        return unpack_unorm8(tint_z >> 16);
    }

    // `walk_weight` of its froxel.
    public uint walk_weight()
    {
        return (tint_z >> 24) & 0x7f;
    }

    // `froxel_reads_cells` of its froxel.
    public bool reads_cells()
    {
        return (tint_z >> 31) != 0;
    }
}

// How many times over lit froxel `f`, which `held` as much of a full history, takes the light that
// comes through the surfaces of solid glass at this frame, the reciprocal of the chance it walks
// toward it, or 0 where it doesn't walk. A steady one walks in one of TURN_PAIRS of the frames it is
// lit in. It walks in each where a frame weighs more, and where it keeps its chains' distance in the
// eye's interior over its visibility (`FroxelRoot.arrival`), whose ratio that light would sway.
uint walk_weight(FroxelRoot r, uint3 f, float held)
{
    if (r.walks == nullptr)
        return 0;
    if (!froxel_steady(r, held) || froxel_keeps_arrival(r, r.volume.eye[f.y * r.volume.grid.x + f.x], f))
        return 1;
    return froxel_walk_turn(r, f) ? TURN_PAIRS : 0;
}

// The interiors around listed froxel `k`'s sample point, from `FroxelRoot.around`.
public Interior froxel_around(EyeInterior* around, uint k)
{
    return may(MAY_INTERIORS) && around != nullptr ? Interior(around[k]) : Interior();
}

// Finds the interiors around the point listed froxel `k` samples this frame. A light at a finite
// distance can lie in the interiors around it with no surface between to name them. Past those
// the walk finds what holds the point from the back faces its rays leave through. Whether the
// froxel lies in an interior and its jobs walk: wherever the frame walks, since the froxels a
// column reads take their light from the whole of each slice it reads, and the slice that holds a
// surface of an interior holds points on both sides of it. True where its shadowed lights' jobs walk
// at once: inside an interior, at a frame it walks at (`walk_weight`).
bool froxel_walk<S : ISurfaces>(FroxelRoot r, uint k)
{
    uint3 f = indexed_froxel(r, r.lit[k]);
    float3 eye = r.view.eye_render.xyz;
    Sampler rng = froxel_sampler(r, f);
    float3 x = froxel_sample(r, f, rng);
    float from_eye = length(x - eye);
    Interior around = Interior();
    if (may(MAY_INTERIORS))
    {
        // Past the crossings the column kept, the surfaces on its ray up to the point's distance
        // flip the list. The jitter carries `x` off the column's ray, and can carry it across an
        // interior's surface: the surfaces between the ray's point at its distance and `x` flip
        // the list there into its own. One site traces both, as each inlines its traces.
        float complete;
        around = column_interiors(r, f.xy, from_eye, complete);
        float3 column_dir = column_direction(r, f.xy);
        float3 on_ray = eye + column_dir * from_eye;
        float lateral = length(x - on_ray);
        [loop]
        for (uint pass = 0; pass < 2; pass++)
        {
            bool along = pass == 0;
            float reach = along ? from_eye - complete : lateral;
            float3 way = along ? column_dir : (x - on_ray) / lateral;
            if (reach > 0.0 && (along || glass_within(r.scene, on_ray, way, lateral)))
                surface_crossings<S>(r.scene, r.view, along ? eye + column_dir * complete : on_ray, way, reach, around);
        }
    }
    r.around[k] = EyeInterior(around);
    bool walks = r.walks != nullptr;
    bool inside = around.count > 0 && walks;
    // What `froxel_sample_rays` reads of it before it writes the froxel's record.
    r.rays[k].winner = walks ? FROXEL_WALKS | (inside ? FROXEL_INSIDE : 0) : 0;
    if (!inside)
        return false;
    float3 coord;
    return walk_weight(r, f, froxel_held(r, f, coord).x) > 0;
}

// The walk kernel's word for `froxel_sample_rays` in a listed froxel's record: its jobs walk, and it
// lies in an interior, whose shadowed lights' jobs walk at once.
static const uint FROXEL_WALKS = 1;
static const uint FROXEL_INSIDE = 2;

// Marks walking job `job`, toward a point drawn on a light where `point`, to walk whatever its ray
// meets where its first seed may find a chain (`seed_meets`): a froxel's walks own every chain to
// their light, so where its ray meets no solid glass, its seeds look for the chains past the
// straight way's (`froxel_walk_append`). The seed's draw is the walks' own.
void froxel_seeds(FroxelRoot r, inout RayJob job, bool point)
{
    float3 dir = job.direction();
    float3 target = point ? job.origin + dir * (job.t_max / (1.0 - 1e-4)) : dir;
    if (seed_meets(r.scene, r.frame, r.seed, job.origin, job.origin, target, point, 1))
        job.word |= JOB_SEEDS;
}

// Separates the draw of whether a froxel's seeded walks run from its other draws.
static const uint SEED_RUN_STREAM = 0x68e31da5;

// The chance the seeded walks of a froxel run at this frame, which `held` as much of a full history,
// from its yield at `coord` of the last frame (`FroxelRoot.seed_yield`). 1 where a chain the seeds
// found took light in a frame the yield's blend still holds at its full weight, falling as seeded
// frames without one follow, though never below what the frame's sample weighs in its light: that
// keeps the walks unbiased where they took no light of late, and a chain they then find weighs
// no more in the froxel's light than a whole sample. The chains the seeds take weigh by its
// reciprocal, so the froxel's light is the same in expectation, and the seeds' work follows where
// it brings light: where it does, as at the edges of a beam, which a seed finds rarely and so
// weighs heavily, or where a froxel's light comes by more than one chain, they run at full
// chance. A neighbor's chain a froxel recalls in a frame its seeds run is the seeds' work too. A
// chain the froxel's own walk or its own recalled chain finds takes its light without them, so
// where that one chain is all there is, its seeds run at the least chance. A multiple of 1 / 255, as
// `FroxelRays` keeps it, so that they run at the chance their chains are weighed by.
float seed_chance(FroxelRoot r, float held, float3 coord)
{
    float yield = held > 0.0 ? r.seed_yield_history.get<Texture3D<float4>>().SampleLevel(r.sampler.get(), coord, 0.0).x : 0.0;
    return unpack_unorm8(pack_unorm8(max(yield / FROXEL_BLEND, FROXEL_BLEND / history_with(held))));
}

// The least weight of a froxel's chain toward a shadowed light (`FroxelRoot.chain`) that its job
// recalls: a chain taken at half the blend's own weight in one frame.
static const float RECALL_FLOOR = 0.5 * FROXEL_BLEND;

// Marks job `job` toward shadowed light `j` of a froxel whose center the last frame held at
// `coord` to walk first from the start direction of the chain the froxel took of late
// (`FroxelRoot.chain`), as its own walk (JOB_RECALL): a chain past the straight way, which seeds
// find with a chance and weigh by its reciprocal, is then found again in each frame its froxel
// keeps it, at weight 1, wherever its walk converges. A froxel that took none recalls, in a frame
// its seeds run (`seeding`), the chain of the neighbor along a volume axis that took one most, so
// a beam's chain spreads through the froxels it lights from the first that found it, including
// those whose sample points a seed's basin holds rarely, as at the beam's edges, while the
// froxels beside the beam, whose walks from it find nothing, try it no more often than their
// seeds run; the chain such a walk takes is then the seeds', weighed by the reciprocal of their
// chance (JOB_RECALL_SEEDED). Any start leaves the froxel's light the same in expectation, as the
// seeds take every chain but the one the walk found.
void froxel_recall(FroxelRoot r, float3 coord, uint j, bool seeding, inout RayJob job)
{
    Texture3D<float4> chains = r.chain_history.get<Texture3D<float4>>();
    SamplerState s = r.sampler.get();
    float4 c = chains.SampleLevel(s, arrival_coord(coord, j, r.volume.grid.z, r.shadowed), 0.0);
    uint flags = JOB_RECALL;
    if (seeding && c.w < RECALL_FLOOR)
    {
        flags |= JOB_RECALL_SEEDED;
        float3 texel = 1.0 / float3(r.volume.grid);
        for (uint n = 0; n < 6; n++)
        {
            float3 step = float3(n / 2 == 0 ? texel.x : 0.0, n / 2 == 1 ? texel.y : 0.0, n / 2 == 2 ? texel.z : 0.0);
            float4 next = chains.SampleLevel(s, arrival_coord(coord + ((n & 1) != 0 ? -step : step), j, r.volume.grid.z, r.shadowed), 0.0);
            if (next.w > c.w)
                c = next;
        }
    }
    if (c.w >= RECALL_FLOOR && any(c.xyz != 0.0))
    {
        job.word |= flags;
        job.extra = oct_encode_snorm16(normalize(c.xyz));
    }
}

// Draws the light reaching listed froxel `k`, where `valid`: its sample point, the light that
// takes no shadow ray, the local winner and the shadowed lights' directions, and writes its
// shadow rays as jobs, light j's at j x `active` + k and the winner's appended after the
// shadowed lights'. The ray of a winner surfaces cast no shadow from meets media alone. Where the
// frame walks, a shadowed light's job from inside an interior walks at once, and its ray reaches
// nothing; a winner's toward a directional light or a sphere, point or rect light walks where its
// ray meets solid glass, with the light's id plus 1 in the job's `extra` for the latter. Every
// lane of a wave takes part.
void froxel_sample_rays<S : ISurfaces>(FroxelRoot r, uint k, bool valid)
{
    uint count = r.volume.lights.count;
    uint active = r.batch.froxels.count;
    float3 radiance = float3(0.0);
    float scale = 0.0;
    float chance = 0.0;
    uint weight = 0;
    bool cells = false;
    RayJob winner = RayJob();
    bool traced = false;
    bool inside = false;
    bool walks = false;
    if (valid)
    {
        uint3 f = indexed_froxel(r, r.lit[k]);
        Sampler rng = froxel_sampler(r, f);
        float3 x = froxel_sample(r, f, rng);
        EyeColumn column = r.volume.eye[f.y * r.volume.grid.x + f.x];
        cells = froxel_reads_cells(r, column, f);
        FroxelLocal local = froxel_local(r, f, x, cells, rng);
        // Whether the froxel's jobs walk and it lies in an interior, as the walk kernel found.
        uint walking = may(MAY_INTERIORS) && r.around != nullptr ? r.rays[k].winner : r.walks != nullptr ? FROXEL_WALKS : 0;
        walks = (walking & FROXEL_WALKS) != 0;
        inside = (walking & FROXEL_INSIDE) != 0;
        // Its seeded walks run this frame by their chance (`seed_chance`), outside every interior
        // where they walk where no walk of the froxel's own would, and inside one after each job's
        // own walk. Inside the interior the eye's column lies in, they run only where the world cache
        // brings no light of the chains they find, and then always: there the froxel keeps the
        // distance each chain spends in the interior over its visibility (`FroxelRoot.arrival`),
        // whose ratio a chain a seed meets rarely, weighing more in the frames it meets it, would
        // sway. In a frame the froxel doesn't walk at none run.
        bool seeding = false;
        float3 coord = float3(0.0);
        float held = walks ? froxel_held(r, f, coord).x : 0.0;
        weight = walks ? walk_weight(r, f, held) : 0;
        if (weight > 0)
        {
            chance = cells ? 0.0 : froxel_keeps_arrival(r, column, f) ? 1.0 : seed_chance(r, held, coord);
            seeding = unit_float(pcg3d(uint3(r.lit[k], r.frame, r.seed ^ SEED_RUN_STREAM)).x) < chance;
            chance = seeding ? chance : 0.0;
        }
        for (uint j = 0; j < count; j++)
        {
            float2 u = rng.next2();
            float cone_pdf;
            float3 to_light = directional_sample(r.scene.lights[r.volume.lights.ids[j]], u, cone_pdf);
            RayJob job = shadow_job(x, to_light, positive_infinity(), k);
            if (walks)
                job.word |= JOB_WALKS;
            if (inside)
                job.t_max = 0.0;
            else
            {
                if (held > 0.0 && weight > 0 && r.chain.index != IMAGE_NONE)
                    froxel_recall(r, coord, j, seeding, job);
                if (seeding)
                    froxel_seeds(r, job, false);
            }
            r.trace.jobs[j * active + k] = job;
        }
        traced = local.traced;
        if (traced)
        {
            // The baked environment carries the medium, as next-event estimation takes it.
            uint kind = local.chosen.kind;
            winner = shadow_job(x, local.chosen.dir, local.t_max, k);
            if (kind == LIGHT_SAMPLE_ENVIRONMENT)
                winner.word |= JOB_ENVIRONMENT;
            if (may2(MAY2_UNSHADOWED_LIGHTS) && (kind & LIGHT_SAMPLE_UNSHADOWED) != 0)
                winner.word |= JOB_MEDIA_ONLY;
            bool point = kind == LIGHT_SAMPLE_SPHERE || kind == LIGHT_SAMPLE_RECT || kind == LIGHT_SAMPLE_POINT;
            if (walks && (point || kind == LIGHT_SAMPLE_DIRECTIONAL))
            {
                winner.word |= JOB_WALKS;
                winner.extra = point ? local.chosen.light + 1 : 0;
                if (seeding)
                    froxel_seeds(r, winner, point);
            }
            radiance = local.radiance;
            scale = local.scale;
            // The winner's coat and fuzz are weighed in a kernel of their own, whose surface
            // evaluation holds registers this one keeps none of.
            if (may2(MAY2_COATED_EMITTERS) && r.view_layers != nullptr)
            {
                float3 layer = float3(1.0);
                if (local.chosen.view)
                {
                    layer = asfloat(uint3(local.chosen.light, local.chosen.position, local.chosen.triangle));
                    scale = -scale;
                }
                r.view_layers[k] = layer;
            }
        }
    }
    uint end;
    uint at = wave_append(&r.batch.winners, traced, end);
    // Waves that append grow the jobs' count past the shadowed lights', and the first covers them.
    if (end > 0 || WaveActiveMax(k == 0 ? 1u : 0u) != 0)
    {
        uint jobs = count * active + end;
        if (WaveIsFirstLane() && jobs > 0)
            InterlockedMax(r.trace.lists[0].count, jobs);
        cover(r.trace.lists, jobs);
    }
    if (!valid)
        return;
    uint job = NO_JOB;
    if (traced)
    {
        job = count * active + at;
        r.trace.jobs[job] = winner;
    }
    r.rays[k] = FroxelRays(job, scale, radiance, chance, weight, cells);
}

// Retraces job `i`, which the thin tracer flagged, with the full handling from the interiors around
// its froxel's sample point, and leaves it to its walk where its ray meets solid glass
// (SHADOW_WALKS), which writes its result again. A job whose seeds look for chains (JOB_SEEDS)
// walks too, and takes its straight way's result beside theirs.
void froxel_retrace<S : ISurfaces, M : IMedium>(FroxelRoot r, uint i)
{
    RayJob job = r.trace.jobs[i];
    float3 depth;
    bool glass;
    float3 t = surface_visibility<S, M, SHADOW_UNBENT>(r.scene, r.view, job.origin, job.direction(), job.t_max, SHADOW_JOB_FLAGS, shadow_job_context(), job.has(JOB_ENVIRONMENT), froxel_around(r.around, job.user()), r.set.shadow_overflows, depth, glass, job.has(JOB_MEDIA_ONLY));
    // The job's bits again, past the trace, so that nothing of them is held across it.
    r.trace.results[i] = ShadowResult(float3(0.0), glass && r.trace.jobs[i].has(JOB_WALKS) ? SHADOW_WALKS : SHADOW_FULL);
    ShadowFull full = { t, 0, depth, NO_CHAIN };
    r.trace.full[i] = full;
}

// What job `i`'s ray, which reaches `t_max`, lets through from the interiors of `around` at its
// origin: in `depth` the interiors' optical depth, which a walked job's takes only for its chain's
// first leg, where it walked (`walked`) the direction its chain left along in `arrival`, the
// first chain past the straight way that took light (`ShadowFull.chain`) in `chain`, as
// `FroxelRoot.chain` holds it, and whether a chain its seeds found took light (`seeds_lit`).
float3 froxel_outcome(FroxelRoot r, float t_max, uint i, Interior around, out float3 depth, out bool walked, out float3 arrival, out float4 chain, out bool seeds_lit)
{
    ShadowResult result = r.trace.results[i];
    walked = false;
    seeds_lit = false;
    arrival = float3(0.0);
    chain = float4(0.0);
    // Left to a walk its froxel doesn't take at this frame (`walk_weight`).
    if (result.status() == SHADOW_WALKS)
    {
        depth = float3(0.0);
        return float3(0.0);
    }
    if (!result.full())
        return thin_outcome(r.scene, t_max, result, around, depth);
    ShadowFull full = r.trace.full[i];
    depth = full.depth;
    walked = result.status() >= SHADOW_WALKED;
    seeds_lit = result.status() == SHADOW_WALKED_SEEDS_LIT;
    if (walked)
        arrival = oct_decode_snorm16(full.arrival);
    if (full.chain != NO_CHAIN)
        chain = float4(oct_decode_snorm16(full.chain), 1.0);
    return full.transmittance;
}

// Combines listed froxel `k`'s shadow rays into one sample of the light reaching it, blended into
// its history. A walked job's transmittance holds its chain's density and, for a sphere, point or
// rect light, what the light emits along the chain's last leg.
void froxel_accumulate<M : IMedium>(FroxelRoot r, uint k)
{
    uint3 f = indexed_froxel(r, r.lit[k]);
    float near_range = r.scene.near_range;
    FroxelLights lights = *r.volume.lights;
    uint active = r.batch.froxels.count;
    EyeColumn eye_column = r.volume.eye[f.y * r.volume.grid.x + f.x];
    float3 eye_sigma = interior_medium(r.scene, eye_column.interior.innermost()).sigma_t;
    Interior around = froxel_around(r.around, k);
    FroxelRays rays = r.rays[k];
    float3 l = float3(0.0);
    float stands = 1.0;
    bool took = false;
    if (rays.winner != NO_JOB)
    {
        RayJob job = r.trace.jobs[rays.winner];
        float3 tau;
        bool walked;
        float3 arrival;
        float4 chain;
        float3 t = froxel_outcome(r, job.t_max, rays.winner, around, tau, walked, arrival, chain, took);
        // `visibility` of the ray: the interiors' depth and the linked medium in it.
        if (!all(t == 0.0))
        {
            t *= exp(-tau);
            if (!job.has(JOB_ENVIRONMENT))
                t *= medium_transmittance<M>(r.scene.medium, job.origin, job.direction(), job.t_max);
        }
        if (may2(MAY2_COATED_EMITTERS) && r.view_layers != nullptr && any(t > 0.0))
            t *= r.view_layers[k];
        l += (walked && job.extra != 0 ? t : rays.radiance() * t) * rays.scale * INV_FOUR_PI;
        if (walked)
            stands = float(rays.walk_weight());
    }
    bool inside = froxel_keeps_arrival(r, eye_column, f);
    // Inside an interior the shadowed lights' light comes by their walks alone.
    bool dark = r.walks != nullptr && rays.walk_weight() == 0 && around.count > 0;
    float vis[MAX_FROXEL_SHADOWED_LIGHTS];
    float4 arrival_now[MAX_FROXEL_SHADOWED_LIGHTS];
    float4 chain_now[MAX_FROXEL_SHADOWED_LIGHTS];
    for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
    {
        vis[j] = 1.0;
        arrival_now[j] = float4(0.0);
        chain_now[j] = float4(0.0);
    }
    for (uint j = 0; j < lights.count; j++)
    {
        uint i = j * active + k;
        float3 tau;
        bool walked;
        float3 arrival;
        bool seeds_lit;
        float3 t = froxel_outcome(r, positive_infinity(), i, around, tau, walked, arrival, chain_now[j], seeds_lit);
        took = took || seeds_lit;
        if (dark)
            t = float3(0.0);
        // The column's interior takes its share of the optical depth as a distance. A blocked
        // ray's depth can run to infinity, and weighs nothing.
        float d = 0.0;
        if (any(t > 0.0))
        {
            if (inside && any(eye_sigma > 0.0))
            {
                d = dot(tau, eye_sigma) / dot(eye_sigma, eye_sigma);
                tau = max(tau - eye_sigma * d, 0.0);
            }
            t *= exp(-tau);
        }
        vis[j] = (t.x + t.y + t.z) / 3.0;
        float3 arrives = walked ? arrival : r.scene.lights[lights.ids[j]].direction;
        arrival_now[j] = vis[j] * float4(arrives, d);
    }
    // A walk stands for the frames its froxel doesn't walk at too, so the limit is of its light in one.
    l = limit_incident(l / stands) * stands;
    if (rays.reads_cells())
    {
        Sampler rng = froxel_sampler(r, f);
        l += cache_medium_indirect(r.cache, r.scene, froxel_sample(r, f, rng), eye_column.interior.innermost());
    }
    float3 coord;
    float4 visibility = froxel_held(r, f, coord);
    float4 incident;
    float4 arrival[MAX_FROXEL_SHADOWED_LIGHTS];
    float4 chain[MAX_FROXEL_SHADOWED_LIGHTS];
    float yield;
    froxel_history(r, visibility.x > 0.0, coord, lights.count, incident, arrival, chain, yield);
    float keep = history_keep(visibility.x);
    float holds = history_with(visibility.x);
    // Other shadowed lights than the last frame's take this frame's rays alone.
    bool starts = lights.changed != 0;
    float keep_vis = starts ? 0.0 : keep;
    float blend_vis = starts ? holds : FROXEL_BLEND;
    // A frame its seeded walks ran in adds whether a chain they found took light to the yield.
    if (rays.seeding() > 0.0)
        yield = lerp(yield, took ? 1.0 : 0.0, FROXEL_BLEND);
    incident.rgb = limit_incident((incident.rgb * keep + l * FROXEL_BLEND) / holds) * holds;
    incident.a = incident.a * keep_vis + vis[0] * blend_vis;
    visibility = float4(holds, visibility.yzw * keep_vis + float3(vis[1], vis[2], vis[3]) * blend_vis);
    for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
    {
        arrival[j] = arrival[j] * keep_vis + arrival_now[j] * blend_vis;
        if (rays.walk_weight() > 0)
            chain[j] = chain[j] * keep_vis + chain_now[j] * blend_vis;
    }
    froxel_store(r, f, lights.count, visibility, incident, arrival, chain, yield);
}

// Light point `x` of a froxel, sampled as `m`, emits and scatters back along unit `dir` per
// m, toward a view that runs from `view_origin`: its emission, its isotropic `incident` light
// and the shadowed `lights` by the visibility in `incident.a` and past x in `visibility`. The
// incident light holds the environment's, which carries the light the linked medium scatters more
// than once, so the medium's own multiple scattering is not added. Its smoke's `smoke_scatter` takes
// the same light with a Henyey-Greenstein response of `anisotropy`. A froxel of a dielectric's
// interior `im` takes `im`'s phase function and its shadowed lights through their distance in it
// along the direction they arrive along, by `arrival` (`FroxelRoot.arrival`) over their visibility.
float3 froxel_source<M : IMedium>(LightSetGpu* set, FroxelLights* lights, MediumPoint m, float3 smoke_scatter, float anisotropy, float4 incident, float4 visibility, float3 x, float3 dir, float3 view_origin, bool in_interior = false, InteriorMedium im = InteriorMedium(), float4 arrival[MAX_FROXEL_SHADOWED_LIGHTS] = {})
{
    uint64_t data = set.scene.medium;
    float3 medium_light = float3(0.0);
    float3 smoke_light = float3(0.0);
    for (uint j = 0; j < lights.count; j++)
    {
        uint id = lights.ids[j];
        float3 to_light = set.scene.lights[id].direction;
        float vis = j == 0 ? incident.a : visibility[j];
        if (vis > 0.0)
        {
            float3 arrives = to_light;
            float3 arriving = directional_illuminance(set, id) * vis;
            if (in_interior)
            {
                arrives = any(arrival[j].xyz != 0.0) ? normalize(arrival[j].xyz) : to_light;
                arriving *= beer(im.sigma_t, arrival[j].w / vis);
            }
            float cos_theta = dot(arrives, dir);
            float3 through = in_interior || any(smoke_scatter > 0.0) ? medium_transmittance<M>(data, x, to_light, positive_infinity()) : float3(0.0);
            medium_light += arriving * (in_interior ? through * hg_phase(im.anisotropy, cos_theta) : M.light_scattering(data, m, x, to_light, dir, view_origin));
            smoke_light += arriving * through * hg_phase(anisotropy, cos_theta);
        }
    }
    return m.emission + m.sigma_s * (incident.rgb + medium_light) + smoke_scatter * (incident.rgb + smoke_light);
}

// The column coordinate (column k's ray at k) of view-space point `d` with `d.z` < 0, in a
// `grid` of columns and rows seen from view `v`: the inverse of `unjittered_ray`.
public float2 view_column(uint2 grid, ViewConstants* v, float3 d)
{
    float4x4 m = v.clip_from_view;
    float2 q = d.xy / -d.z;
    float2 ndc = float2(q.x * m[0][0] - m[0][2], q.y * m[1][1] - m[1][2]);
    return (ndc * 0.5 + 0.5) * float2(v.extent) / froxel_spacing(v.extent, grid);
}

// The column coordinate of render-space point `x` in a `grid` of columns and rows seen from
// view `v`, and its distance from the eye; false behind the eye.
bool froxel_column(uint2 grid, ViewConstants* v, float3 x, out float2 c, out float t)
{
    c = float2(0.0);
    float3 relative = x - v.eye_render.xyz;
    t = length(relative);
    float3 d = mul(v.view_from_world_rotation, float4(relative, 0.0));
    if (!(d.z < 0.0))
        return false;
    c = view_column(grid, v, d);
    return true;
}

// The froxel of a `grid` of columns, rows and slices, seen from view `v`, that holds
// render-space point `x`; false outside the volume.
public bool froxel_at(uint3 grid, ViewConstants* v, float near_range, float3 x, out uint3 f)
{
    f = uint3(0);
    float2 c;
    float t;
    if (!froxel_column(grid.xy, v, x, c, t) || !(t < near_range))
        return false;
    c = round(c);
    if (any(c < 0.0) || any(c > float2(grid.xy) - 1.0))
        return false;
    f = uint3(uint2(c), min(uint(froxel_slice(t, grid.z, near_range)), grid.z - 1));
    return true;
}

// The texture coordinates of render-space point `x` in the froxel volume of a `grid` seen
// from view `v`, which filtered lookups read between froxel centers; false outside the
// volume.
public bool froxel_coord(uint3 grid, ViewConstants* v, float near_range, float3 x, out float3 coord)
{
    coord = float3(0.0);
    float2 c;
    float t;
    if (!froxel_column(grid.xy, v, x, c, t) || !(t < near_range))
        return false;
    coord = float3((c + 0.5) / float2(grid.xy), froxel_slice(t, grid.z, near_range) / float(grid.z));
    return all(c >= -0.5) && all(c <= float2(grid.xy) - 0.5);
}

// The medium froxel `f` of `v` holds.
MediumPoint volume_point(FroxelVolume v, uint3 f)
{
    FroxelMaterial fm = { v.sigma.get<Texture3D<float4>>().Load(int4(f, 0)), v.words.get<Texture3D<uint4>>().Load(int4(f, 0)) };
    return froxel_point(fm, v.chromatic());
}

// The light at lit froxel `f` of `v` with the first shadowed light's visibility in a, in `visibility`
// the others' past x, and what the froxel's texels are multiplied by for the light they hold (`per`).
float4 volume_light(FroxelVolume v, uint3 f, out float4 visibility, out float per)
{
    visibility = v.visibility.get<Texture3D<float4>>().Load(int4(f, 0));
    per = visibility.x > 0.0 ? 1.0 / visibility.x : 0.0;
    visibility *= per;
    return v.incident.get<Texture3D<float4>>().Load(int4(f, 0)) * per;
}

// The optical depth at which `froxel_segment_inscatter` stops: about a thousandth of the light past
// it comes through.
static const float MARCH_DEPTH = 7.0;

// The length, m, from which a segment lies under the open sky, whatever shades a point of it.
static const float OPEN_SEGMENT = 500.0;

// What the scene's surfaces and proxies let through to `x` from `t_max` along unit `dir`. The thin
// tracer alone keeps its callers small: what it flags, solid glass and medium proxies with a
// volume, passes the light. It stops at the first solid glass it commits, so a second trace looks
// for what blocks the light past it, taking everything as non-opaque.
float3 thin_visibility<S : ISurfaces>(LightSetGpu* set, ViewConstants* v, float3 x, float3 dir, float t_max)
{
    uint ray_flags = SHADOW_JOB_FLAGS;
    ShadowResult r;
    for (uint pass = 0; pass < 2; pass++)
    {
        r = trace_shadow<S>(set.scene, v, x, dir, t_max, ray_flags, false, set.shadow_overflows);
        if (r.status() != SHADOW_FLAGGED)
            break;
        ray_flags |= RAY_FLAG_FORCE_NON_OPAQUE;
    }
    return r.status() == SHADOW_FLAGGED ? float3(1.0) : r.transmittance();
}

// How far `scattered_ray` looks for what blocks a ray, m.
static const float SCATTERED_RANGE = 128000.0;

// Draws of `scattered_ray`, half from the environment and half from the medium's phase function.
static const uint SCATTERED_DRAWS = 4;

// A ray from `x` in the linked medium `M`, sampled as `m`, toward light that the medium scattered
// before and `x` scatters toward a view along unit `dir`: its direction by the light the
// environment `E` shows there times the phase function, and in `t_max` how far that light has come
// since it last scattered, a free flight, so that air in front of what blocks the ray sends its
// share, or SCATTERED_RANGE where it came straight through all of that. Light from a ground whose
// light `E` holds leaves `x` level with that ground, as far as the ground lies: what stands on it
// blocks the ray, and the ground itself does not. False where no such light arrives. With `flies` the
// medium is the accumulation reference's (`IMedium.flight`), as in the functions below.
bool scattered_ray<M : IMedium, E : IEnvironment>(LightSetGpu* set, MediumPoint m, float3 x, float3 dir, inout Sampler rng, out float3 to_light, out float t_max, bool flies = false)
{
    uint64_t data = set.scene.medium;
    to_light = float3(0.0);
    t_max = 0.0;
    float total = 0.0;
    bool environment = set.environment_probability > 0.0;
    float4 pick = rng.next4();
    for (uint i = 0; i < SCATTERED_DRAWS; i++)
    {
        float3 u = rng.next4().xyz;
        float pdf;
        bool by_environment = (i & 1) == 0 && environment;
        float3 d = by_environment ? environment_sample(set.environment, u, pdf) : M.sample_phase(data, m, dir, u, pdf);
        float cos_theta = dot(d, dir);
        // The other technique's density, where there are two.
        float other = by_environment ? M.phase_pdf(data, m, cos_theta) : environment ? environment_pdf(set.environment, d) : pdf;
        float density = 0.5 * (pdf + other);
        if (!(density > 0.0))
            continue;
        float w = luminance_rec2020(environment_map(set.environment, d) * M.phase(data, m, cos_theta)) / density;
        if (!(w > 0.0))
            continue;
        total += w;
        if (pick[i] * total < w)
            to_light = d;
    }
    if (!(total > 0.0))
        return false;
    float2 u = rng.next2();
    uint channel = min(uint(u.x * 3.0), 2u);
    float3 passed;
    t_max = min(SCATTERED_RANGE, flies ? M.flight(data, x, to_light, SCATTERED_RANGE, channel, u.y, rng.next_bits(), passed)
                                       : M.distance(data, x, to_light, SCATTERED_RANGE, channel, -log(1.0 - u.y)));
    float3 ground;
    float end = E.medium_end(set.scene.environment, x, to_light, ground);
    if (any(ground != 0.0))
    {
        t_max = end < t_max ? min(end, SCATTERED_RANGE) : t_max;
        to_light = safe_normalize(to_light - ground * dot(to_light, ground));
    }
    return true;
}

// Where the steps of `sky_blocked` stop growing evenly with distance and grow with its logarithm,
// m.
static const float SKY_BLOCKED_NEAR = 100.0;

// The directional light that sent what the linked medium `M` scatters at `x` along unit `dir`, or
// NO_LIGHT for light the medium scattered before: drawn by `u` by what each brings there
// unshadowed that the environment `E` holds.
uint light_scattered<M : IMedium, E : IEnvironment>(LightSetGpu* set, float3 x, float3 dir, float u, bool flies)
{
    MediumPoint m = medium_point<M>(set.scene.medium, x, flies);
    uint light = NO_LIGHT;
    float before = 0.0;
    float sum = 0.0;
    for (uint j = 0; j < set.directional_count; j++)
    {
        uint id = set.directional_ids[j];
        float3 multiple;
        float share = E.light_share(set.scene.environment, id);
        float w = share * luminance_rec2020(directional_source<M>(set, m, x, dir, x, id, multiple, flies));
        before += share * luminance_rec2020(multiple);
        if (w > 0.0 && pick_takes(u, w, sum))
            light = id;
    }
    return u * (sum + before) < before ? NO_LIGHT : light;
}

// What the scene's geometry blocks of the light that the linked medium `M` scatters toward `origin`
// along unit `dir`, straight from the directional lights and what it scattered before, over the
// first `range` m of what the environment `E` holds of the medium there (`shaded_sky_end`): what
// `E` shows too much of along a ray that leaves the scene. One draw: a step and a light, picked out
// of `steps` steps by what they add, whose shadow rays follow light the medium scattered before
// back over up to `scatters` scatterings.
public float3 sky_blocked<S : ISurfaces, M : IMedium, E : IEnvironment>(ViewConstants* v, LightSetGpu* set, float3 origin, float3 dir, float range, uint steps, uint scatters, bool flies, inout Sampler rng)
{
    uint64_t data = set.scene.medium;
    float end = shaded_sky_end<E>(set.scene.environment, origin, dir, range);
    if (!(end > 0.0))
        return float3(0.0);
    steps = max(steps, 1u);
    float2 u = rng.next2();
    float grows = log(1.0 + end / SKY_BLOCKED_NEAR);
    float3 picked = float3(0.0);
    float weights = 0.0;
    float3 from = float3(0.0);
    // The directional light picked, or NO_LIGHT for the light the medium scattered before.
    uint light = NO_LIGHT;
    for (uint k = 0; k < steps; k++)
    {
        float e = exp(grows * (float(k) + u.x) / float(steps));
        float s = SKY_BLOCKED_NEAR * (e - 1.0);
        float ds = SKY_BLOCKED_NEAR * grows * e / float(steps);
        float3 x = origin + dir * s;
        MediumPoint m = medium_point<M>(data, x, flies);
        if (!any(m.sigma_s > 0.0))
            continue;
        float3 weight = clear_transmittance<M>(data, origin, dir, s, flies) * ds;
        if (!any(weight > 0.0))
            continue;
        float3 before = float3(0.0);
        for (uint j = 0; j <= set.directional_count; j++)
        {
            bool scattered = j == set.directional_count;
            uint id = NO_LIGHT;
            float3 c = weight * before;
            if (!scattered)
            {
                id = set.directional_ids[j];
                float3 multiple;
                float share = E.light_share(set.scene.environment, id);
                c = weight * share * directional_source<M>(set, m, x, dir, origin, id, multiple, flies);
                before += share * multiple;
            }
            float w = luminance_rec2020(c);
            if (!(w >= F32_MIN_NORMAL))
                continue;
            if (pick_takes(u.y, w, weights))
            {
                picked = c / w;
                from = x;
                light = id;
            }
        }
    }
    if (!(weights > 0.0))
        return float3(0.0);
    float3 passes = float3(1.0);
    for (uint i = 0; i < scatters; i++)
    {
        float3 to_light;
        float t_max = positive_infinity();
        float pdf;
        if (light != NO_LIGHT)
            to_light = directional_sample(set.scene.lights[light], rng.next2(), pdf);
        else if (!scattered_ray<M, E>(set, medium_point<M>(data, from, flies), from, dir, rng, to_light, t_max, flies))
            break;
        passes *= thin_visibility<S>(set, v, from, to_light, t_max);
        if (light != NO_LIGHT || !(t_max < SCATTERED_RANGE) || !any(passes > 0.0) || i + 1 == scatters)
            break;
        from += to_light * t_max;
        dir = -to_light;
        light = light_scattered<M, E>(set, from, dir, rng.next(), flies);
    }
    return picked * weights * (1.0 - passes);
}

// One step of picking an item by its weight `w` > 0 with one uniform number `u`, which keeps what
// the step leaves of it: whether this item takes the place of the last pick, `sum` holding the
// weights.
bool pick_takes(inout float u, float w, inout float sum)
{
    sum += w;
    float p = w / sum;
    bool takes = u < p;
    u = takes ? u / p : (u - p) / (1.0 - p);
    return takes;
}

// The light the linked medium `M` scatters toward `origin` along the `t` m segment from it along
// unit `dir`, and the segment's `transmittance`, marched in `steps` steps offset by `u.x` as far as
// light comes through (MARCH_DEPTH). Steps in the lit froxels of `volume`, those of view `v`, take
// their froxel's medium and light. The others, out of the view or behind what it sees, take the
// medium's emission and its directional lights, through one shadow ray for them all: from the step
// and toward the light that `u.y` picks by what they add. It shades what the medium scattered before
// too, as under a roof, but less so the longer the segment (OPEN_SEGMENT). The layers of `cover` lie
// across the segment: each step's light takes the share of the layers in front of it that passes
// them.
public float3 froxel_segment_inscatter<S : ISurfaces, M : IMedium>(FroxelVolume* volume, ViewConstants* v, LightSetGpu* set, float3 origin, float3 dir, float t, uint steps, float2 u, LayerCover cover, out float3 transmittance)
{
    SceneRoot* scene = set.scene;
    uint64_t data = scene.medium;
    float near_range = scene.near_range;
    uint3 grid = volume.grid;
    FroxelLights* lights = volume.lights;
    transmittance = clear_transmittance<M>(data, origin, dir, t);
    float end = t;
    if (all(transmittance < exp(-MARCH_DEPTH)))
    {
        end = 0.0;
        for (uint c = 0; c < 3; c++)
            end = max(end, min(t, M.distance(data, origin, dir, t, c, MARCH_DEPTH)));
    }
    float under_sky = saturate(t / OPEN_SEGMENT);
    under_sky *= under_sky;
    uint n = max(steps, 1u);
    float3 inscatter = float3(0.0);
    float3 through = float3(1.0);
    // The step outside the lit froxels and the directional light there that the shadow ray stands
    // for: what they add over their weight, and the sum of every one's weight.
    float3 picked = float3(0.0);
    float weights = 0.0;
    float3 from = float3(0.0);
    uint light = NO_LIGHT;
    for (uint k = 0; k < n; k++)
    {
        float2 s = M.step(data, origin, dir, end, k, n, u.x);
        float3 x = origin + dir * s.x;
        float3 passed = cover.passed(s.x);
        uint3 f;
        bool lit = froxel_at(grid, v, near_range, x, f);
        if (lit)
        {
            // These segments lie outside every interior, so an interior's slices do not serve them.
            EyeColumn column = volume.eye[f.y * grid.x + f.x];
            lit = eye_sees(column, f.z, grid.z, near_range) && !eye_holds(column, f.z, grid.z, near_range);
        }
        MediumPoint m;
        if (lit)
            m = volume_point(*volume, f);
        else
            m = M.sample(data, x);
        float3 source = m.emission;
        if (any(m.sigma_s > 0.0))
        {
            if (lit)
            {
                float4 visibility;
                float per;
                float4 incident = volume_light(*volume, f, visibility, per);
                source = froxel_source<M>(set, lights, m, float3(0.0), 0.0, incident, visibility, x, dir, origin);
            }
            else
            {
                float3 weight = through * passed * attenuated_length(m.sigma_t, s.y);
                for (uint j = 0; j < set.directional_count; j++)
                {
                    uint id = set.directional_ids[j];
                    float3 multiple;
                    float3 e = directional_source<M>(set, m, x, dir, origin, id, multiple);
                    source += multiple * under_sky;
                    e = weight * (e + multiple * (1.0 - under_sky));
                    float w = luminance_rec2020(e);
                    if (!(w >= F32_MIN_NORMAL))
                        continue;
                    if (pick_takes(u.y, w, weights))
                    {
                        picked = e / w;
                        from = x;
                        light = id;
                    }
                }
            }
        }
        march_step(m.sigma_t, source * passed, s.y, inscatter, through);
    }
    if (light != NO_LIGHT)
        inscatter += picked * weights * thin_visibility<S>(set, v, from, scene.lights[light].direction, positive_infinity());
    return inscatter;
}

// In-scatter and transmittance from the eye along column `column` to the far boundary of
// each slice: in-scatter pre-exposed in rgb and transmittance's luminance in a of
// `integrated`, rgb transmittance in `integrated_rgb` where it is kept.
public void froxel_integrate<M : IMedium>(FroxelRoot r, uint2 column)
{
    ViewConstants* v = r.view;
    LightSetGpu* set = r.set;
    float near_range = r.scene.near_range;
    float3 eye = v.eye_render.xyz;
    float3 dir = column_direction(r, column);
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    FroxelVolume volume = *r.volume;
    FroxelLights* lights = r.volume.lights;
    uint index = column.y * volume.grid.x + column.x;
    EyeColumn eye_column = volume.eye[index];
    InteriorMedium im = interior_medium(r.scene, eye_column.interior.innermost());
    bool keep_rgb = r.integrated_rgb.index != IMAGE_NONE;
    float3 inscatter = float3(0.0);
    float3 transmittance = float3(1.0);
    for (uint k = 0; k < volume.grid.z; k++)
    {
        uint3 f = uint3(column, k);
        float t0 = froxel_distance(float(k), volume.grid.z, near_range);
        float t1 = froxel_distance(float(k + 1), volume.grid.z, near_range);
        float3 x = eye + dir * (0.5 * (t0 + t1));
        MediumPoint m = volume_point(volume, f);
        float dt = t1 - t0;
        float3 smoke_scatter = float3(0.0);
        float smoke_g = 0.0;
        if (r.smoke != nullptr)
        {
            uint* w = r.smoke + smoke_index(r, f);
            m.sigma_t += float(w[0]) / (SMOKE_DEPTH_SCALE * dt);
            float3 scatter = float3(w[1], w[2], w[3]);
            smoke_scatter = scatter / (SMOKE_DEPTH_SCALE * dt);
            m.emission += float3(w[4], w[5], w[6]) / (SMOKE_EMISSION_SCALE * dt);
            smoke_g = smoke_anisotropy(luminance_rec2020(scatter), w[7]);
        }
        bool inside = eye_holds(eye_column, k, volume.grid.z, near_range);
        if (inside)
        {
            m.sigma_t += im.sigma_t;
            m.sigma_s = im.sigma_s;
        }
        float3 source = m.emission;
        if (any(m.sigma_s > 0.0) || any(smoke_scatter > 0.0))
        {
            float4 visibility;
            float per;
            float4 incident = volume_light(volume, f, visibility, per);
            float4 arrival[MAX_FROXEL_SHADOWED_LIGHTS];
            for (uint j = 0; j < MAX_FROXEL_SHADOWED_LIGHTS; j++)
            {
                arrival[j] = float4(0.0);
                if (inside && volume.arrival.index != IMAGE_NONE && j < lights.count)
                    arrival[j] = volume.arrival.get<Texture3D<float4>>().Load(int4(arrival_texel(f, j, volume.grid.z), 0)) * per;
            }
            source = froxel_source<M>(set, lights, m, smoke_scatter, smoke_g, incident, visibility, x, dir, eye, inside, im, arrival);
        }
        march_step(m.sigma_t, source, dt, inscatter, transmittance);
        r.integrated.store(f, quantize_half(float4(apply_hdr_ceiling(inscatter * pre_exposure), luminance_rec2020(transmittance)), float4(0.5)));
        if (keep_rgb)
            r.integrated_rgb.store(f, float4(r.arrival.index != IMAGE_NONE ? quantize_half(transmittance, 0.5) : transmittance, 1.0));
    }
}

// The in-scatter (pre-exposed) and transmittance from the eye to distance `t` (clamped to
// `near_range`) along the ray through image point `p`, in render pixels, of a view of `extent`,
// from `volume` read through linear sampler `sampler`.
public float3 integrated_fog(FroxelVolume* volume, SamplerIndex sampler, uint2 extent, float near_range, float2 p, float t, out float3 transmittance)
{
    uint3 grid = volume.grid;
    float2 xy = grid_coord(extent, grid.xy, p);
    return shell_fog(volume.integrated, volume.integrated_rgb, sampler, xy, froxel_slice(t, grid.z, near_range), grid.z, transmittance);
}

// The in-scatter (pre-exposed) and transmittance a volume of `shells` squared shells holds at
// texture coordinates `xy` and slice coordinate `c`: in-scatter in rgb and transmittance's
// luminance in a of `inscatter`, rgb transmittance in `rgb` (NONE for the luminance), texel k
// holding the far boundary of shell k, slice coordinate k + 1. Inside a shell the optical
// depth grows linearly with distance and the in-scatter with it, as through a homogeneous
// shell, so dense shells keep their transmittance.
float3 shell_fog(TextureIndex inscatter, TextureIndex rgb, SamplerIndex sampler, float2 xy, float c, uint shells, out float3 transmittance)
{
    // Shell k and the share of its distance before c; boundary distances grow as c^2.
    float k = min(floor(c), float(shells) - 1.0);
    float f = saturate((c * c - k * k) / (2.0 * k + 1.0));
    SamplerState s = sampler.get();
    Texture3D<float4> fog = inscatter.get<Texture3D<float4>>();
    bool chromatic = rgb.index != IMAGE_NONE;
    float4 lo = float4(0.0, 0.0, 0.0, 1.0);
    float3 t_lo = float3(1.0);
    if (k > 0.0)
    {
        float3 coord = float3(xy, (k - 0.5) / float(shells));
        lo = fog.SampleLevel(s, coord, 0.0);
        t_lo = chromatic ? rgb.get<Texture3D<float4>>().SampleLevel(s, coord, 0.0).rgb : float3(lo.a);
    }
    float3 coord = float3(xy, (k + 0.5) / float(shells));
    float4 hi = fog.SampleLevel(s, coord, 0.0);
    float3 t_hi = chromatic ? rgb.get<Texture3D<float4>>().SampleLevel(s, coord, 0.0).rgb : float3(hi.a);
    return shell_mix(lo.rgb, t_lo, hi.rgb, t_hi, f, transmittance);
}

// Share `f` of the distance through a shell between in-scatter `s_lo` and transmittance `t_lo` at
// its near boundary and `s_hi` and `t_hi` at its far one, as through a homogeneous shell.
float3 shell_mix(float3 s_lo, float3 t_lo, float3 s_hi, float3 t_hi, float f, out float3 transmittance)
{
    float3 ratio = clamp(t_hi / max(t_lo, 1e-30), 1e-30, 1.0);
    float3 part = pow(ratio, float3(f));
    transmittance = t_lo * part;
    float3 share = select(ratio < 0.9999, (1.0 - part) / (1.0 - ratio), float3(f));
    return s_lo + (s_hi - s_lo) * share;
}

// In-scatter (pre-exposed) and transmittance from the eye.
public struct Fog
{
    float3 inscatter;
    float3 transmittance;
}

// The integrated volume at the far boundary of slice `k` of column `column`; k -1 is the eye.
Fog column_boundary(TextureIndex integrated, TextureIndex rgb, uint2 column, int k)
{
    Fog g = { float3(0.0), float3(1.0) };
    if (k < 0)
        return g;
    int4 at = int4(column, k, 0);
    float4 v = integrated.get<Texture3D<float4>>().Load(at);
    g.inscatter = v.rgb;
    g.transmittance = rgb.index != IMAGE_NONE ? rgb.get<Texture3D<float4>>().Load(at).rgb : float3(v.a);
    return g;
}

// Distance per unit of source that reaches the near end of `t` m of extinction `sigma_t`; 0 where
// the extinction is 0, since such a channel also scatters nothing.
float3 attenuated_length(float3 sigma_t, float t)
{
    return select(sigma_t > 0.0, (1.0 - beer(sigma_t, t)) / max(sigma_t, 1e-30), float3(0.0));
}

// What froxel column `column` holds to `t` m, of `shells` slices to `near_range`. Past `held` > 0
// slices in an interior of `sigma_t`, the last one goes on to `t` through the same medium.
Fog column_fog(TextureIndex integrated, TextureIndex rgb, uint2 column, uint shells, float near_range, uint held, float3 sigma_t, float t)
{
    float limit = held > 0 ? froxel_distance(float(held), shells, near_range) : near_range;
    float c = froxel_slice(min(t, limit), shells, near_range);
    float k = min(floor(c), float(shells) - 1.0);
    Fog lo = column_boundary(integrated, rgb, column, int(k) - 1);
    Fog hi = column_boundary(integrated, rgb, column, int(k));
    Fog g;
    g.inscatter = shell_mix(lo.inscatter, lo.transmittance, hi.inscatter, hi.transmittance, saturate((c * c - k * k) / (2.0 * k + 1.0)), g.transmittance);
    if (held == 0 || !(t > limit))
        return g;
    // The last slice's in-scatter over what its medium lets through per unit source gives the
    // source per m.
    lo = column_boundary(integrated, rgb, column, int(held) - 2);
    hi = column_boundary(integrated, rgb, column, int(held) - 1);
    float dt = limit - froxel_distance(float(held) - 1.0, shells, near_range);
    float3 per_source = lo.transmittance * attenuated_length(sigma_t, dt);
    float3 source = select(per_source > 1e-20, (hi.inscatter - lo.inscatter) / max(per_source, 1e-20), float3(0.0));
    g.inscatter += g.transmittance * source * attenuated_length(sigma_t, t - limit);
    g.transmittance *= beer(sigma_t, t - limit);
    return g;
}

// The froxels' fog to `t` m along the ray through image point `p`, in render pixels, whose camera
// segment starts in interior `medium` of extinction `sigma_t`, or outside every interior for
// MATERIAL_NONE: filtered over the columns around it that start in the same medium, so nothing
// crosses a waterline. A pixel with no such column beside it takes the interior's absorption alone.
public Fog eye_fog(FroxelVolume* volume, uint2 extent, float near_range, float2 p, uint medium, float3 sigma_t, float t)
{
    uint3 grid = volume.grid;
    float2 c = p / froxel_spacing(extent, grid.xy);
    uint2 base = min(uint2(c), max(grid.xy, 2u) - 2u);
    float2 w = saturate(c - float2(base));
    Fog sum = { float3(0.0), float3(0.0) };
    float total = 0.0;
    for (uint i = 0; i < 4; i++)
    {
        uint2 at = min(base + uint2(i & 1u, i >> 1), grid.xy - 1u);
        float weight = ((i & 1u) != 0 ? w.x : 1.0 - w.x) * ((i >> 1) != 0 ? w.y : 1.0 - w.y);
        EyeColumn column = volume.eye[at.y * grid.x + at.x];
        if (column.interior.innermost() != medium || !(weight > 0.0))
            continue;
        Fog g = column_fog(volume.integrated, volume.integrated_rgb, at, grid.z, near_range, column.slices, sigma_t, t);
        sum.inscatter += weight * g.inscatter;
        sum.transmittance += weight * g.transmittance;
        total += weight;
    }
    if (total > 0.0)
    {
        sum.inscatter /= total;
        sum.transmittance /= total;
        return sum;
    }
    Fog alone = { float3(0.0), beer(sigma_t, t) };
    return alone;
}

// The in-scatter (pre-exposed) and transmittance from the scene's `near_range` to distance
// `t` (clamped to [near_range, ap_range]) along the ray through image point `p`, in render
// pixels, of a view of `extent`, from `volume`'s LUT read through linear sampler `sampler`,
// unshadowed: `far_fog` is what a view sees.
float3 aerial_fog(FroxelVolume* volume, SamplerIndex sampler, uint2 extent, float near_range, float ap_range, float2 p, float t, out float3 transmittance)
{
    float2 xy = grid_coord(extent, uint2(AERIAL_SIZE), p);
    return shell_fog(volume.aerial, volume.aerial_rgb, sampler, xy, aerial_slice(t, near_range, ap_range), AERIAL_SIZE, transmittance);
}

// March steps per shell of the aerial-perspective LUT.
static const uint AERIAL_STEPS = 8;

// The aerial-perspective LUT's column `column`: each shell marched through the linked medium
// `M` lit by every directional light, unshadowed, and its multiple scattering, weighted by the
// exact transmittance from `near_range`; each texel holds the shells up to its own, in-scatter
// pre-exposed in rgb and transmittance's luminance in a of `aerial`, rgb transmittance in
// `aerial_rgb` where it is kept.
public void aerial_build<M : IMedium>(FroxelRoot r, uint2 column)
{
    ViewConstants* v = r.view;
    uint64_t data = r.scene.medium;
    float near_range = r.scene.near_range;
    float3 dir = aerial_direction(v, column);
    float3 start = v.eye_render.xyz + dir * near_range;
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    float3 inscatter = float3(0.0);
    float d0 = 0.0;
    for (uint k = 0; k < AERIAL_SIZE; k++)
    {
        float d1 = aerial_distance(float(k + 1), near_range, r.ap_range) - near_range;
        float dt = (d1 - d0) / float(AERIAL_STEPS);
        for (uint j = 0; j < AERIAL_STEPS; j++)
        {
            float d = d0 + float(j) * dt;
            float3 x = start + dir * (d + 0.5 * dt);
            MediumPoint m = M.sample(data, x);
            float3 through = clear_transmittance<M>(data, start, dir, d);
            march_step(m.sigma_t, medium_source<M>(r.set, m, x, dir, start), dt, inscatter, through);
        }
        float3 transmittance = clear_transmittance<M>(data, start, dir, d1);
        uint3 texel = uint3(column, k);
        r.aerial.store(texel, quantize_half(float4(apply_hdr_ceiling(inscatter * pre_exposure), luminance_rec2020(transmittance)), float4(0.5)));
        if (r.aerial_rgb.index != IMAGE_NONE)
            r.aerial_rgb.store(texel, float4(quantize_half(transmittance, 0.5), 1.0));
        d0 = d1;
    }
}

// March steps per far shell.
static const uint FAR_STEPS = 2;

// Separates the far shadows' samples from the froxels'.
static const uint FAR_STREAM = 0x5BD1E995;

// The `froxel_round` texel of the far shadows, past those `froxel_store` rounds.
static const uint FAR_ROUND = 3 + 2 * MAX_FROXEL_SHADOWED_LIGHTS;

// The texel that holds `light`, whose a is the luminance of what of it the environment holds.
float4 far_texel(float4 light)
{
    float3 c = apply_hdr_ceiling(light.rgb);
    float y = luminance_rec2020(light.rgb);
    return quantize_half(float4(c, y > 0.0 ? light.a / y * luminance_rec2020(c) : 0.0), float4(0.5));
}

// The lights of the far shadows this frame: the first of the froxels' shadowed lights.
uint far_lights(FroxelRoot r)
{
    return min(r.volume.lights.count, MAX_FAR_LIGHTS);
}

// What each far shell of coarse column `column`, spread as the aerial-perspective LUT's are, sends
// to the scene's `near_range` of the light the medium scattered before and straight from each light
// of the far shadows, unshadowed, with what of each the environment `E` holds.
public void far_light<M : IMedium, E : IEnvironment>(FroxelRoot r, uint2 column)
{
    ViewConstants* v = r.view;
    uint64_t data = r.scene.medium;
    float near_range = r.scene.near_range;
    float shadow_range = r.volume.shadow_range;
    float3 eye = v.eye_render.xyz;
    float3 dir = aerial_direction(v, column);
    float3 start = eye + dir * near_range;
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    uint lights = far_lights(r);
    float t0 = near_range;
    for (uint k = 0; k < FAR_SHELLS; k++)
    {
        float4 light[MAX_FAR_LIGHTS + 1];
        for (uint j = 0; j <= MAX_FAR_LIGHTS; j++)
            light[j] = float4(0.0);
        for (uint i = 0; i < FAR_STEPS; i++)
        {
            float t1 = far_distance(float(k) + float(i + 1) / float(FAR_STEPS), near_range, shadow_range);
            float3 x = eye + dir * (0.5 * (t0 + t1));
            MediumPoint m = M.sample(data, x);
            float3 through = clear_transmittance<M>(data, start, dir, t0 - near_range) * attenuated_length(m.sigma_t, t1 - t0) * pre_exposure;
            for (uint n = 0; n < r.set.directional_count; n++)
            {
                uint id = r.set.directional_ids[n];
                float share = E.light_share(r.scene.environment, id);
                float3 multiple;
                float3 direct = through * directional_source<M>(r.set, m, x, dir, start, id, multiple);
                multiple *= through;
                light[0] += float4(multiple, share * luminance_rec2020(multiple));
                for (uint j = 0; j < lights; j++)
                {
                    if (r.volume.lights.ids[j] == id)
                        light[j + 1] += float4(direct, share * luminance_rec2020(direct));
                }
            }
            t0 = t1;
        }
        for (uint j = 0; j <= lights; j++)
            r.far_light.store(uint3(column, k + j * FAR_SHELLS), far_texel(light[j]));
    }
}

// Where the point `from_eye` from the eye lay in the last frame's far shadows, as texture
// coordinates, the first shell's where it lies in front of them; false outside the view.
bool far_history_coord(FroxelRoot r, float3 from_eye, out float3 coord)
{
    float t;
    coord = float3(0.0);
    if (r.far_held == 0 || r.volume.lights.changed != 0 || !history_column(r, from_eye, coord.xy, t))
        return false;
    coord.z = far_shell(t, r.scene.near_range, r.volume.shadow_range) / float(FAR_SHELLS);
    return all(coord.xy >= 0.0) && all(coord.xy <= 1.0);
}

// The share of the light the linked medium `M` scatters at `x` along unit `dir` that reached `x` in
// the last frame's far shadows; 1 outside the view.
float far_lit<M : IMedium>(FroxelRoot r, float3 x, float3 dir)
{
    float3 coord;
    if (!far_history_coord(r, x - r.view.eye_render.xyz, coord))
        return 1.0;
    float4 held = r.far_visibility_history.get<Texture3D<float4>>().SampleLevel(r.sampler.get(), coord, 0.0);
    // Never traced there, or not of late.
    if (held.x < FROXEL_LEAST_HELD)
        return 1.0;
    float least = held.y;
    for (uint j = 0; j < far_lights(r); j++)
        least = min(least, held[j + 2]);
    if (least >= held.x)
        return 1.0;
    held.yzw /= held.x;
    MediumPoint m = M.sample(r.scene.medium, x);
    float w = luminance_rec2020(m.sigma_s * multiple_scattered<M>(r.set, x, dir));
    float lit = w * held.y;
    for (uint j = 0; j < far_lights(r); j++)
    {
        float3 multiple;
        float direct = luminance_rec2020(directional_source<M>(r.set, m, x, dir, x, r.volume.lights.ids[j], multiple));
        w += direct;
        lit += direct * held[j + 2];
    }
    return w > 0.0 ? lit / w : 1.0;
}

// The share of each far light, and of the light the medium scattered before, that reaches shell
// `f.z` of froxel column `f.xy`: a shadow ray toward each from a point of the shell in front of the
// surface the point's pixel sees, blended with the last frames'. A shell with a full history takes
// its rays every other frame, as froxels do, and one behind every surface seen through its column
// takes none, and what it holds fades (FROXEL_FADE).
public void far_trace<S : ISurfaces, M : IMedium, E : IEnvironment>(FroxelRoot r, uint3 f)
{
    ViewConstants* v = r.view;
    float near_range = r.scene.near_range;
    float shadow_range = r.volume.shadow_range;
    uint lights = far_lights(r);
    float t0 = far_distance(float(f.z), near_range, shadow_range);
    float t1 = far_distance(float(f.z + 1), near_range, shadow_range);
    float3 coord;
    float4 held = float4(0.0);
    if (far_history_coord(r, column_direction(r, f.xy) * far_distance(float(f.z) + 0.5, near_range, shadow_range), coord))
        held = r.far_visibility_history.get<Texture3D<float4>>().SampleLevel(r.sampler.get(), coord, 0.0);
    bool seen = t0 < r.volume.eye[f.y * r.volume.grid.x + f.x].seen;
    bool traces = lights > 0 && seen && (froxel_turn(r, f) || !history_full(held.x));
    if (!seen)
        held *= FROXEL_FADE;
    if (traces)
    {
        Sampler rng = Sampler(uint2(f.x, f.y * FAR_SHELLS + f.z), r.frame, r.seed ^ FAR_STREAM);
        float4 u = rng.next4();
        float2 more = rng.next2();
        float2 p = float2(0.0);
        float front = 0.0;
        // A point off the column's ray may see a surface in front of the shell where others do not.
        for (uint i = 0; i < 3 && !(front > t0); i++)
        {
            p = column_pixel(r, float2(f.xy) + (i == 0 ? u.xy - 0.5 : i == 1 ? more - 0.5 : float2(0.0)));
            front = front_distance(r.gbuffer, v, p);
        }
        if (front > t0)
        {
            float t = lerp(t0, min(t1, front), u.z);
            float3 dir = unjittered_direction(v, p);
            float3 x = v.eye_render.xyz + dir * t;
            float4 sample = float4(1.0);
            // Each light, then what the medium scattered before: one call site traces them all.
            for (uint j = 0; j <= lights; j++)
            {
                bool scattered = j == lights;
                if (scattered && !any(multiple_scattered<M>(r.set, x, dir) > 0.0))
                    break;
                float3 to_light;
                float t_max = positive_infinity();
                bool sends = true;
                if (scattered)
                    sends = scattered_ray<M, E>(r.set, M.sample(r.scene.medium, x), x, dir, rng, to_light, t_max);
                else
                {
                    float pdf;
                    to_light = directional_sample(r.scene.lights[r.volume.lights.ids[j]], rng.next2(), pdf);
                }
                float3 vis = float3(1.0);
                if (sends)
                    vis = thin_visibility<S>(r.set, v, x, to_light, t_max);
                // Light the air at the ray's end scattered is as shaded as that air.
                if (scattered && sends && t_max < SCATTERED_RANGE)
                    vis *= far_lit<M>(r, x + to_light * t_max, -to_light);
                uint channel = scattered ? 1 : j + 2;
                sample[channel] = (vis.x + vis.y + vis.z) / 3.0;
            }
            held = held * history_keep(held.x) + sample * FROXEL_BLEND;
        }
    }
    // Rounded at random, as `froxel_store` rounds, so that a small share moves an 8-bit history.
    r.far_visibility.store(f, round_held(held, froxel_round(r, f, FAR_ROUND)));
}

// What the scene's geometry blocks along froxel column `column` from `near_range` to the far end of
// each far shell.
public void far_integrate(FroxelRoot r, uint2 column)
{
    float2 xy = grid_coord(r.view.extent, uint2(AERIAL_SIZE), column_pixel(r, float2(column)));
    uint lights = far_lights(r);
    uint slabs = min(r.shadowed, MAX_FAR_LIGHTS) + 1;
    SamplerState s = r.sampler.get();
    Texture3D<float4> light = r.far_light_read.get<Texture3D<float4>>();
    Texture3D<float4> visibility = r.far_visibility_read.get<Texture3D<float4>>();
    float4 blocked = float4(0.0);
    for (uint k = 0; k < FAR_SHELLS; k++)
    {
        float4 vis = visibility.Load(int4(column, k, 0));
        for (uint j = 0; j <= lights; j++)
        {
            float shaded = vis.x - vis[j + 1];
            if (shaded > 0.0)
                blocked += shaded / vis.x * light.SampleLevel(s, float3(xy, (float(k + j * FAR_SHELLS) + 0.5) / float(slabs * FAR_SHELLS)), 0.0);
        }
        r.blocked.store(uint3(column, k), far_texel(blocked));
    }
}

// The light (pre-exposed) that the scene's geometry blocks between the scene's `near_range` and
// distance `t` along the ray through image point `p`, in render pixels, of a view of `extent`, as
// it would reach `near_range`, and in a the luminance of what of it the environment holds.
float4 far_blocked(FroxelVolume* volume, SamplerIndex sampler, uint2 extent, float near_range, float2 p, float t)
{
    if (volume.blocked.index == IMAGE_NONE || !(t > near_range))
        return float4(0.0);
    float2 xy = grid_coord(extent, volume.grid.xy, p);
    float c = far_shell(t, near_range, volume.shadow_range);
    // Texel k holds the far end of shell k, and nothing is blocked where the first begins.
    return min(c, 1.0) * volume.blocked.get<Texture3D<float4>>().SampleLevel(sampler.get(), float3(xy, (max(c, 1.0) - 0.5) / float(FAR_SHELLS)), 0.0);
}

// What an environment that holds the medium to `t` m has too much of along that ray: of
// `far_blocked`, the lights the environment holds.
public float3 far_sky_blocked(FroxelVolume* volume, SamplerIndex sampler, uint2 extent, float near_range, float2 p, float t)
{
    float4 blocked = far_blocked(volume, sampler, extent, near_range, p, t);
    float y = luminance_rec2020(blocked.rgb);
    return y > 0.0 ? blocked.rgb * (blocked.a / y) : float3(0.0);
}

// The in-scatter (pre-exposed), less what the scene's geometry blocks of it, and the transmittance
// from the scene's `near_range` to distance `t` along the ray through image point `p`, as
// `aerial_fog` takes them. Past `ap_range` the LUT holds neither: `past` is what the caller marched
// from there to `t`, pre-exposed, and `transmittance` reaches `ap_range`.
public float3 far_fog(FroxelVolume* volume, SamplerIndex sampler, uint2 extent, float near_range, float ap_range, float2 p, float t, float3 past, out float3 transmittance)
{
    transmittance = float3(1.0);
    float3 inscatter = float3(0.0);
    if (ap_range > near_range)
        inscatter = aerial_fog(volume, sampler, extent, near_range, ap_range, p, t, transmittance);
    inscatter += transmittance * past;
    return max(inscatter - far_blocked(volume, sampler, extent, near_range, p, t).rgb, 0.0);
}
