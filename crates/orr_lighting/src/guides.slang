// Ray reconstruction guides. Per pixel: diffuse and specular albedo from the surface's BSDF,
// with its pre-exposed emission added to the diffuse albedo, world normal and linear roughness,
// depth and motion from the G-buffer, and specular motion. Pixels with a dielectric or presence
// layer blend in its guide by its weight, and take its depth and motion where it dominates.
// A primary surface that is a near-mirror follows its mirror chain and takes the guides of
// the first surface past it, seen through the chain; a dielectric the chain meets gives the
// guides of its reflection and refraction chain, as a pixel's first layer does. Pixels
// smoother than the specular-motion roughness trace the mirror direction and find where the last
// frame showed what it meets, by the surface's curvature.
module guides;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_color.luminance;
import orr_shaders.trace;
import orr_lighting.media;
import orr_scene.hit;
import orr_scene.visibility;
import orr_scene.scene_may;
import orr_scene.splats;
import orr_lighting.bsdf;
import orr_lighting.path;
import orr_lighting.shadow;
import orr_lighting.interiors;
import orr_lighting.specialize;

// `GuideRoot.debug`: which guide the radiance image shows.
static const uint GUIDE_NONE = 0;
static const uint GUIDE_DIFFUSE_ALBEDO = 1;
static const uint GUIDE_SPECULAR_ALBEDO = 2;
static const uint GUIDE_NORMAL = 3;          // 0.5 n + 0.5
static const uint GUIDE_ROUGHNESS = 4;
static const uint GUIDE_SPECULAR_MOTION = 5; // uv in rg

// Surfaces smoother than this whose specular albedo exceeds their diffuse albedo are
// near-mirrors: their guides come from what they reflect.
static const float NEAR_DELTA_ROUGHNESS = 0.05;

// Mirror bounces a guide chain follows.
static const uint MIRROR_CHAIN = 4;

static const float SKY_DIFFUSE_ALBEDO = 0.5;

public struct GuideRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    // This frame's layer memory (`layer_tile_bits`); null for none.
    LayerGuide* layers;
    // The view's, written only on pixels brighter than `glow_radiance` and for a GUIDE_* debug view.
    RWImage2D<float4> radiance;
    WImage2D<float4> diffuse_albedo;     // RGBA16F
    WImage2D<float4> specular_albedo;    // RGBA16F
    WImage2D<float4> normal_roughness;   // RGBA16F
    WImage2D<float2> specular_motion;    // RG16F
    WImage2D<float> depth;               // R32F
    WImage2D<float2> motion;             // RG16F
    // R16F depth-of-field guide, cleared on every pixel for the frosted-glass term; NONE
    // writes none.
    WImage2D<float> dof_guide;
    // R16F linear roughness, for a reconstruction that takes it apart from the normal; NONE
    // writes none.
    WImage2D<float> roughness;
    // R16F m from each pixel's surface to what its mirror reflection hits, where the guides
    // follow the reflection (below `motion_roughness`, or a dominant layer's); infinite toward
    // the sky, 0 elsewhere and on sky pixels, as `specular_motion` there is the surface's own.
    // NONE writes none.
    WImage2D<float> specular_hit_distance;
    // What media apply wrote of the linked medium's layer (`MediaApplyRoot.medium_guide`); NONE
    // where it wrote none.
    TextureIndex medium_guide;
    float motion_roughness;              // specular motion below this roughness
    uint debug;                          // GUIDE_*
    uint dielectric_depth;               // layers a dielectric's refraction chain crosses
    // `GlowRange`: the largest channel of the diffuse albedo, 0 to stop both albedos at 1 and leave
    // the radiance; what divides both; and the largest channel of a glowing pixel's radiance.
    float glow_albedo;
    float glow_divisor;
    float glow_radiance;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}

// A view's overlay front words, and the targets `guides/overlay_front` resolves them into.
public struct OverlayFrontRoot
{
    uint64_t* words;             // per pixel, in rows of `width`
    WImage2D<float> depth;       // R32F
    WImage2D<float2> motion;     // RG16F
    WImage2D<float> weight;      // R16F
    TextureIndex overlay;        // the premultiplied overlay; NONE without one
    uint width;
    uint height;
    uint* turning;               // `GBufferGpu.turning`, or null
    uint _pad0;
    uint _pad1;
}

// `c`, scaled where its largest channel is over `limit` so that it lands there.
float3 fit_channels(float3 c, float limit)
{
    return c * (limit / max(max_component(c), limit));
}

// The frosted-glass term: on each pixel whose dominant layer is rough transmission, the
// transmission times the background's mean over the disc its lobes blur it by, less the
// background there, added into ray reconstruction's depth-of-field guide, which holds
// `guide_luminance(after - before)` for each blur.
public struct FrostRoot
{
    // The layer memory (`layer_tile_bits`) of a view dispatch with DIELECTRIC_FROST at
    // `width` x `height`, which keeps every pixel's background (`layer_backgrounds`).
    LayerGuide* layers;
    RWImage2D<float> guide;      // R16F
    uint width;
    uint height;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}

// Pixels the frosted-glass term's disc reaches at most.
public static const float FROST_MAX_RADIUS = 64.0;

// Background reads over the disc.
static const uint FROST_TAPS = 24;

// The radius in pixels of the disc the frosted-glass term reads for a guide's `frost`, 0 where it
// adds nothing: every read of a disc under half a pixel rounds to its own pixel.
float frost_radius(uint frost)
{
    float radius = unpack_half(frost);
    return radius >= 0.5 && unpack_half(frost >> 16) > 0.0 ? radius : 0.0;
}

// Marks the tiles that hold a pixel the term reads (TILE_BLURRED), from the `frost` of each lane's
// `pixel`, 0 for a lane without one. Every lane of the wave takes part.
public void mark_blurred(LayerGuide* layers, uint2 extent, uint2 pixel, uint frost)
{
    float radius = frost_radius(frost);
    int reach = int(round(radius));
    int2 low = WaveActiveMin(radius > 0.0 ? int2(pixel) - reach : int2(0x7fffffff));
    int2 high = WaveActiveMax(radius > 0.0 ? int2(pixel) + reach : int2(-1));
    if (high.x < 0 || !WaveIsFirstLane())
        return;
    uint2 first = uint2(max(low, int2(0))) / LAYER_TILE;
    uint2 last = min(uint2(high), extent - 1) / LAYER_TILE;
    uint* tiles = layer_tile_bits(layers, extent);
    for (uint y = first.y; y <= last.y; y++)
    {
        for (uint x = first.x; x <= last.x; x++)
            InterlockedOr(tiles[y * layer_tile_columns(extent) + x], TILE_BLURRED);
    }
}

public void frost_body(FrostRoot r, uint2 pixel)
{
    uint2 extent = uint2(r.width, r.height);
    uint index = pixel.y * r.width + pixel.x;
    if ((pixel_tile_bits(r.layers, extent, pixel) & TILE_TRACED) == 0)
        return;
    uint frost = r.layers[index].frost;
    float radius = frost_radius(frost);
    if (radius == 0.0)
        return;
    float* backgrounds = layer_backgrounds(r.layers, extent);
    // A Vogel disc, the same on every pixel and frame, so the term holds still.
    float sum = 0.0;
    for (uint k = 0; k < FROST_TAPS; k++)
    {
        float d = radius * sqrt((float(k) + 0.5) / float(FROST_TAPS));
        float a = float(k) * GOLDEN_ANGLE;
        int2 q = clamp(int2(pixel) + int2(round(d * float2(cos(a), sin(a)))), int2(0), int2(r.width, r.height) - 1);
        sum += backgrounds[q.y * r.width + q.x];
    }
    r.guide.get()[pixel] += unpack_half(frost >> 16) * (sum / float(FROST_TAPS) - backgrounds[index]);
}

public struct Guides
{
    float3 diffuse;
    float3 specular;
    float3 normal;
    float roughness;
    // Pre-exposed emission, which the diffuse albedo guide adds.
    float3 emission;
}

// A surface's guides from its BSDF `b`: subsurface pixels add the subsurface share in the
// subsurface color to the diffuse albedo. `exposure` scales its emission to pre-exposed units.
Guides surface_guides<B : IBsdf>(GSurface s, B b, float exposure)
{
    return surface_guides(s, b, b.albedo(), exposure);
}

// As above, with `a` the albedo of `b`.
Guides surface_guides<B : IBsdf>(GSurface s, B b, LobeAlbedo a, float exposure)
{
    Guides g;
    g.diffuse = a.diffuse + a.subsurface * s.bsdf.subsurface_color;
    g.specular = a.specular;
    g.normal = s.normal;
    g.roughness = s.bsdf.specular_roughness;
    g.emission = exposure * b.emission_layer() * s.bsdf.emission;
    return g;
}

// `surface_guides` of the vertex `x`, whose BSDF is `b`, of albedo `a`, where it isn't a strand of
// hair.
Guides vertex_guides(SceneRoot* s, PathVertex x, Bsdf b, LobeAlbedo a, float exposure)
{
    if (shades_hair(x.surface))
        return surface_guides(x.surface, strand_bsdf(s, x), exposure);
    return surface_guides(x.surface, b, a, exposure);
}

// The guides of splat `splat` of PTLAS instance `instance`, met by a ray from `origin` along `dir`.
Guides splat_guides(SceneRoot* s, uint instance, uint splat, float3 origin, float3 dir, float exposure)
{
    GSurface g = splat_met(s, instance, splat, origin);
    return surface_guides(g, bsdf_prepare(g.bsdf, g.normal, g.geometric_normal, -dir), exposure);
}

Guides sky_guides()
{
    Guides g;
    g.diffuse = float3(SKY_DIFFUSE_ALBEDO);
    g.specular = float3(0.0);
    g.normal = float3(0.0);
    g.roughness = 0.0;
    g.emission = float3(0.0);
    return g;
}

bool near_delta(Guides g)
{
    return g.roughness < NEAR_DELTA_ROUGHNESS && luminance_rec2020(g.specular) > luminance_rec2020(g.diffuse);
}

// Previous uv minus current uv, unjittered, of a point at eye-relative render-space position
// `q` that was at `previous_q` last frame, relative to this frame's eye (`w` 1), or of the
// direction `q` at infinity (`w` 0, `previous_q` = `q`).
public float2 moved_motion(ViewConstants* v, float3 q, float3 previous_q, float w)
{
    float4 current = mul(v.clip_from_view, float4(view_from_relative(v, q), w));
    float3 p = previous_q + v.eye_motion.xyz * w;
    float4 previous = mul(v.prev_clip_from_view, float4(mul(v.prev_view_from_world_rotation, float4(p, 0.0)), w));
    return motion_between(previous, current);
}

// The linear depth in m of `moved_motion`'s point in the last frame's view, less that in this one.
public float moved_depth_change(ViewConstants* v, float3 q, float3 previous_q)
{
    float3 previous = mul(v.prev_view_from_world_rotation, float4(previous_q + v.eye_motion.xyz, 0.0));
    return view_from_relative(v, q).z - previous.z;
}

// `moved_motion` of the static point seen `distance` m along `dir` from the eye, infinite toward
// the sky.
public float2 seen_motion(ViewConstants* v, float3 dir, float distance)
{
    bool ends = isfinite(distance);
    float3 q = ends ? dir * distance : dir;
    return moved_motion(v, q, q, ends ? 1.0 : 0.0);
}

// The direction from the last frame's eye, not unit, toward what a mirror shows along the unit
// camera ray `dir`, to first order in the eye's move `eye` from this frame to the last: the mirror
// lies `s` m along the ray, faces it with unit normal `mirror` that changes by `change` times a step
// over it (`normal_change`), and shows a point `t` m on, infinite toward the sky. Exact where the
// mirror is flat.
//
// With S = 2 c K the curvature a mirror of curvature K gives a wavefront across the ray, c being the
// ray's cosine, a ray that leaves the eye moved by o turned by a passes the point by
// (1 + t S) o + (s + t + s t S) a, which is 0 for the ray that sees it. S and what follows are scaled
// by c, which a grazing ray takes to 0.
float3 mirrored_direction(float3 dir, float3 mirror, float3x3 change, float s, float t, float3 eye)
{
    float c = -dot(dir, mirror);
    float3 b1, b2;
    orthonormal_basis(dir, b1, b2);
    // Steps over the mirror that show as `b1` and `b2` across the ray, times c.
    float3 m1 = c * b1 + dot(b1, mirror) * dir;
    float3 m2 = c * b2 + dot(b2, mirror) * dir;
    float3 n1 = mul(change, m1);
    float3 n2 = mul(change, m2);
    // Symmetric matrices as (xx, xy, yy).
    float3 one = float3(1.0, 0.0, 1.0);
    float3 at_eye = c / t * one + float3(2.0 * dot(m1, n1), dot(m1, n2) + dot(m2, n1), 2.0 * dot(m2, n2));
    float3 turned = c * one + s * at_eye;
    // The inverse of `turned` times its determinant, which a concave mirror takes below 0 past its
    // focus.
    float det = turned.x * turned.z - turned.y * turned.y;
    float3 inverse = float3(turned.z, -turned.y, turned.x);
    float2 o = float2(dot(eye, b1), dot(eye, b2));
    float2 r = float2(at_eye.x * o.x + at_eye.y * o.y, at_eye.y * o.x + at_eye.z * o.y);
    float2 a = float2(inverse.x * r.x + inverse.y * r.y, inverse.y * r.x + inverse.z * r.y);
    // Along the ray the image is as far as the mirror's mean curvature puts it.
    float mean = 0.5 * (inverse.x * at_eye.x + 2.0 * inverse.y * at_eye.y + inverse.z * at_eye.z);
    float3 to = (det - mean * dot(eye, dir)) * dir - a.x * b1 - a.y * b2;
    return det < 0.0 ? -to : to;
}

// `moved_motion` of the static point that a mirror shows along `dir` (`mirrored_direction`).
public float2 mirrored_motion(ViewConstants* v, float3 dir, float3 mirror, float3x3 change, float s, float t)
{
    return moved_motion(v, dir, unit_direction(mirrored_direction(dir, mirror, change, s, t, -v.eye_motion.xyz), dir), 0.0);
}

// A reflection through the plane of unit normal n is the half turn about n, negated, and half
// turns compose as the quaternions (n, 0) multiply: a chain of k reflections maps v to
// (-1)^k q v q* for their product q, which holds in four numbers what a matrix holds in nine.
float4 quat_mul(float4 a, float4 b)
{
    return float4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz));
}

float3 quat_rotate(float4 q, float3 v)
{
    float3 t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Guides `g` of what a chain of mirrors shows, with their emission in the diffuse albedo: seen by the
// chain's `throughput`, with the normal turned by its reflections `mirrors` (`quat_mul`), `side`
// being -1 where their number is odd, else 1.
Guides mirrored_guides(Guides g, float3 throughput, float4 mirrors, float side)
{
    Guides o = g;
    o.diffuse = (g.diffuse + g.emission) * throughput;
    o.specular *= throughput;
    o.emission = float3(0.0);
    o.normal = side * quat_rotate(mirrors, g.normal);
    return o;
}

// What the mirror direction of a pixel's surface reaches.
struct Reflection
{
    Guides guides;
    // m from the surface to what it reflects, infinite toward the sky.
    float distance;
}

// The refracted direction of a ray along `dir` through layer `l`, without roughness: straight
// through thin walls; false on total internal reflection.
bool layer_refraction(SceneRoot* s, LayerVertex l, Interior interior, float3 dir, out float3 out_dir)
{
    out_dir = dir;
    if (thin_walled(l.x.surface))
        return true;
    uint m = l.section;
    float outer = interior_ior(s, interior.outside(m, m));
    float inner = interior_ior(s, m);
    float3 n = l.front ? l.x.surface.normal : -l.x.surface.normal;
    float eta = l.front ? outer / inner : inner / outer;
    out_dir = refract(dir, n, eta);
    return any(out_dir != 0.0);
}

// What rough layer `x`, `s` m along a refraction chain, adds to `LayerChain.blur`.
float3 rough_widening(LayerVertex x, float s)
{
    float roughness = x.x.surface.bsdf.specular_roughness;
    if (roughness < MIRROR_ROUGHNESS)
        return float3(0.0);
    float w2 = roughness * roughness * roughness * roughness;
    return w2 * float3(1.0, s, s * s);
}

// What a dielectric layer shows ray reconstruction: its reflection, the surface itself, and
// what its transmission reaches along a roughness-free refraction chain, by throughput.
public struct LayerChain
{
    // The reflection's and the chain's guides added by their throughputs, with normal and
    // roughness weighed by `reflected` and `transmitted`, and emission in the diffuse albedo, as
    // ray reconstruction's guide holds it.
    Guides guides;
    // Luminance of the reflection's albedo with what the chain's interiors scatter, and of
    // the chain's throughput.
    float reflected;
    float transmitted;
    float3 through;
    // m along the chain to the surface it ends on; infinite where it reaches the sky or ends
    // without one.
    float traveled;
    // Over the chain's rough interfaces i at chain length s_i with widening w_i: sums of w^2,
    // s w^2 and s^2 w^2, which give sum (D - s_i)^2 w_i^2 at chain length D.
    float3 blur;
}

// Traces a ray of the guides from `from` along `dir`, the path's `bounce`-th, with presence
// layers taken by `presence` (PRESENCE_*). It takes the kind and the cone the path's ray would
// (`seen_kind`): `cone` is the ray's, and comes back as at the hit, whose context is `context`.
public Hit trace_guide_ray<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 from, float3 dir, uint bounce, uint presence, inout RayCone cone, out RayDesc ray, out float3 positions[3], out HitContext context)
{
    uint kind = seen_kind(v, cone);
    LayerAccept<S> a = { s, v, dir, hit_context(kind, bounce, cone, 0.0), 0, presence };
    ray = path_ray(from, dir, positive_infinity());
    Hit h = trace_closest_boxes(scene_traced(s), ray, MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, a, positions);
    if (h.hit)
        cone = cone_after_hit(cone, h.t, 0.0);
    context = hit_context(kind, bounce, cone, 0.0);
    return h;
}

// What a guide's ray met, shaded; of a splat, `guides` alone.
public struct GuideHit
{
    LayerVertex vertex;
    Bsdf bsdf;
    LobeAlbedo albedo;
    Guides guides;
    bool hidden; // a layer inside a solid of a higher priority (`Interior.hides`)
}

// Shades hit `h` of `ray` inside the interiors of `list`, a layer with its rough lobes collapsed
// where `collapse` and an opaque surface always so; false where the hit has no surface. `exposure`
// scales emission to pre-exposed units. It holds every linked surface and the whole BSDF, so a
// kernel calls it in one place, for all the rays its guides follow.
public bool shade_guide_hit<S : ISurfaces>(SceneRoot* s, ViewConstants* v, Hit h, float3 positions[3], HitContext context, RayDesc ray, Interior list, bool collapse, float exposure, out GuideHit m)
{
    m = GuideHit();
    float3 dir = ray.Direction;
    if (may2(MAY2_SPLATS) && h.class_id == CLASS_SPLAT)
    {
        m.guides = splat_guides(s, h.instance_index, h.primitive_index, ray.Origin, dir, exposure);
        return true;
    }
    SurfaceHit sh = resolve_hit<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, false, context);
    if (!sh.valid)
        return false;
    bool layer = is_layer(h);
    if (layer)
        m.vertex = layer_vertex(v, sh, dir);
    else
        m.vertex = opaque_vertex(hit_vertex(v, sh, dir));
    m.bsdf = prepare_vertex(s, m.vertex, list, !layer || collapse, true, false, 0.0);
    m.albedo = m.bsdf.albedo();
    // A hidden layer shows what lies past it alone.
    m.hidden = may3(MAY3_PRIORITIES) && layer && list.hides(s, m.vertex.section);
    if (m.hidden)
    {
        m.albedo = LobeAlbedo();
        m.albedo.transmission = float3(1.0);
    }
    m.guides = vertex_guides(s, m.vertex.x, m.bsdf, m.albedo, exposure);
    return true;
}

// The guides of layer `m` itself, facing the ray that met it, with its emission in the diffuse
// albedo.
public Guides layer_own_guides(GuideHit m)
{
    Guides g = m.guides;
    g.diffuse += g.emission;
    g.emission = float3(0.0);
    g.normal = m.vertex.front ? m.vertex.x.surface.normal : -m.vertex.x.surface.normal;
    return g;
}

// The walk along a dielectric layer's refraction chain, which gives its `LayerChain`: `begin` at
// the layer, then while the chain goes on, a ray from the last vertex along `dir`, `absorb`, and
// where it hits, `meet` a layer or `arrive` at what ends the chain. The caller traces, so that one
// place in a kernel shades the layer and what lies past it. Each rough interface widens the chain
// by its roughness squared per m beyond it (half the cone spread a rough lobe gives a path). `list`,
// the interiors around the ray, is the caller's as `dir` is, which shades the hits with it: a kernel
// that copies a list holds both in local memory, as their points are indexed at run time. The
// layer's own guides (`layer_own_guides`) are the caller's too, which may have no use for them.
public struct LayerWalk
{
    float3 through;
    float traveled;
    float3 blur;
    float length_so_far;
    Guides behind;
    float reflected;             // `LayerChain.reflected`

    // A chain that reaches nothing sees the sky.
    __init()
    {
        through = float3(0.0);
        traveled = positive_infinity();
        blur = float3(0.0);
        length_so_far = 0.0;
        behind = sky_guides();
        reflected = 0.0;
    }

    // Starts at dielectric layer `m`, met along `dir`, with `cone` the ray's cone there. False
    // where the chain ends there.
    [mutating]
    bool begin(SceneRoot* s, GuideHit m, inout float3 dir, inout Interior list, inout RayCone cone)
    {
        through = m.albedo.transmission;
        reflected = luminance_rec2020(m.albedo.specular + m.albedo.diffuse);
        return pass(s, m, dir, list, cone);
    }

    // Goes through layer `m`; false where nothing does.
    [mutating]
    private bool pass(SceneRoot* s, GuideHit m, inout float3 dir, inout Interior list, inout RayCone cone)
    {
        float3 bent = dir;
        bool open = any(through > 0.0) && (m.hidden || layer_refraction(s, m.vertex, list, dir, bent));
        dir = bent;
        if (!open)
        {
            through = float3(0.0);
            return false;
        }
        if (!m.hidden)
        {
            blur += rough_widening(m.vertex, length_so_far);
            cone.spread += m.bsdf.mirror_spread();
        }
        if (crosses_interior(s, m.vertex.section))
            list.cross(s, m.vertex.section, m.vertex.front, m.vertex.x.surface.medium_point);
        return true;
    }

    // Takes the interior the chain's ray crosses up to its hit `h`. Returns what it scatters, which
    // shows in its single-scattering color and joins the layer's own diffuse albedo.
    [mutating]
    float3 absorb(SceneRoot* s, Hit h, Interior list)
    {
        InteriorMedium im = interior_medium(s, list.innermost(), list.point(list.innermost()));
        float3 tr = beer(im.sigma_t, h.hit ? h.t : positive_infinity());
        float3 scattered = through * (1.0 - tr) * im.albedo();
        reflected += luminance_rec2020(scattered);
        through *= tr;
        return scattered;
    }

    // Takes layer `m`, which the chain met `t` m on along `dir`, where its ray's cone is `cone`;
    // false where the chain ends there.
    [mutating]
    bool meet(SceneRoot* s, GuideHit m, float t, inout float3 dir, inout Interior list, inout RayCone cone)
    {
        length_so_far += t;
        through *= m.albedo.transmission;
        return pass(s, m, dir, list, cone);
    }

    // Ends the chain at `m`, no layer, `t` m on. The caller leaves its loop right after, so that its
    // rays needn't hold what the chain reached.
    [mutating]
    void arrive(GuideHit m, float t)
    {
        behind = m.guides;
        traveled = length_so_far + t;
    }

    // The chain of a layer whose own guides are `own`, with what `absorb` returned.
    LayerChain end(Guides own)
    {
        LayerChain c;
        c.through = through;
        c.traveled = traveled;
        c.blur = blur;
        c.reflected = reflected;
        c.transmitted = luminance_rec2020(through);
        float wr = c.reflected;
        float wt = c.transmitted;
        c.guides.diffuse = own.diffuse + through * (behind.diffuse + behind.emission);
        c.guides.specular = own.specular + through * behind.specular;
        c.guides.emission = float3(0.0);
        float3 n = wr * own.normal + wt * behind.normal;
        c.guides.normal = dot(n, n) > 0.0 ? normalize(n) : own.normal;
        c.guides.roughness = wr + wt > 0.0 ? (wr * own.roughness + wt * behind.roughness) / (wr + wt) : own.roughness;
        return c;
    }
}

// Traces the mirror direction from `pixel`'s G-buffer surface `x1`, `surface_distance` m from the eye
// (guides `g1`, its reflection about `mirror`, `IBsdf.facing`, spreading a ray cone by `spread`,
// `Bsdf.mirror_spread`), meeting dielectrics and passing presence layers. With `chain`, keeps
// reflecting off near-mirrors for up to `MIRROR_CHAIN` bounces and returns the guides of the surface
// past the last one, or the `LayerChain` guides of the dielectric it meets, scaled by the chain's
// specular albedo, with the normal mirrored through the chain into the view; otherwise one bounce
// and `g1`. The chain's hits take the kind and the cone the path's rays in the mirror direction
// would. The virtual point lies past the surface by every bounce's length, and past a dielectric
// whose refraction chain carries more than its reflection, by that chain's length too or at
// infinity, as a pixel's first layer takes it.
Reflection mirror_chain<S : ISurfaces>(GuideRoot r, uint2 pixel, PathVertex x1, float surface_distance, Guides g1, float3 mirror, float spread, bool chain)
{
    SceneRoot* s = r.scene;
    ViewConstants* v = r.view;
    float exposure = v.exposure[v.exposure_slot].pre_exposure;
    // The chain's guides hold their emission in their diffuse albedo, as ray reconstruction's
    // guide takes it, so the trace carries no emission of its own.
    Reflection out;
    out.guides = g1;
    out.guides.diffuse += g1.emission;
    out.guides.emission = float3(0.0);
    out.distance = 0.0;
    float3 throughput = float3(1.0);
    // The chain's reflections as one quaternion (`quat_mul`), and -1 where their number is odd.
    float4 mirrors = float4(0.0, 0.0, 0.0, 1.0);
    float side = 1.0;
    float3 dir = reflect(-x1.view, mirror);
    float3 from = vertex_origin(x1, dir);
    if (chain)
    {
        throughput = g1.specular;
        mirrors = quat_mul(mirrors, float4(mirror, 0.0));
        side = -1.0;
    }
    RayCone cone = camera_cone(v);
    cone.width = cone_width(cone, surface_distance);
    cone.spread += spread;
    // Past the mirrors' last ray where it met a dielectric, the rays are of its refraction chain.
    bool refracts = false;
    LayerWalk walk = LayerWalk();
    Interior list = Interior();
    uint i = 0;
    uint rays = MIRROR_CHAIN;
    while (i < rays)
    {
        bool in_layer = may(MAY_LAYERS) && refracts;
        RayDesc ray;
        float3 positions[3];
        HitContext context;
        Hit h = trace_guide_ray<S>(s, v, from, dir, i + 1, in_layer ? PRESENCE_ANY : PRESENCE_NONE, cone, ray, positions, context);
        bool layer = is_layer(h);
        if (in_layer)
        {
            float3 scattered = walk.absorb(s, h, list);
            if (chain)
                out.guides.diffuse += scattered;
            if (!h.hit)
                break;
        }
        else
        {
            if (!h.hit)
            {
                if (chain)
                {
                    out.guides = sky_guides();
                    out.guides.diffuse *= throughput;
                }
                out.distance = positive_infinity();
                return out;
            }
            out.distance += h.t;
            if (!chain && !layer)
                return out;
        }
        if (layer && !in_layer)
        {
            // The chain's surfaces are opaque, so the interiors around the ray are x1's.
            list = gbuffer_interior<S>(s, v, r.layers, r.gbuffer.extent, pixel, pinhole_start(v, r.gbuffer, pixel, true));
        }
        GuideHit m;
        if (!shade_guide_hit<S>(s, v, h, positions, context, ray, list, !in_layer || i > 0, exposure, m))
        {
            if (in_layer)
                break;
            return out;
        }
        bool splat = may2(MAY2_SPLATS) && h.class_id == CLASS_SPLAT;
        i++;
        if (in_layer && !layer)
        {
            walk.arrive(m, h.t);
            break;
        }
        if (layer)
        {
            bool goes_on;
            if (in_layer)
                goes_on = walk.meet(s, m, h.t, dir, list, cone);
            else
            {
                // The layer's own guides, until its chain ends.
                if (chain)
                    out.guides = layer_own_guides(m);
                goes_on = walk.begin(s, m, dir, list, cone);
                refracts = true;
                i = 0;
                rays = r.dielectric_depth;
            }
            if (!goes_on)
                break;
            from = vertex_origin(m.vertex.x, dir);
            continue;
        }
        out.guides = mirrored_guides(m.guides, throughput, mirrors, side);
        if (splat || shades_hair(m.vertex.x.surface) || !near_delta(m.guides))
            return out;
        // The mirror's albedo and turn apply here, so that the next trace needn't hold them.
        float3 facing = m.bsdf.facing();
        throughput *= m.guides.specular;
        mirrors = quat_mul(mirrors, float4(facing, 0.0));
        side = -side;
        dir = reflect(-m.vertex.x.view, facing);
        from = vertex_origin(m.vertex.x, dir);
        cone.spread += m.bsdf.mirror_spread();
    }
    if (!may(MAY_LAYERS) || !refracts)
        return out;
    LayerChain c = walk.end(out.guides);
    if (c.transmitted > c.reflected)
        out.distance += c.traveled;
    if (chain)
        out.guides = mirrored_guides(c.guides, throughput, mirrors, side);
    return out;
}

// The guide resolve's body for `pixel`, hits shading through linked surface `S`.
public void guide_body<S : ISurfaces>(GuideRoot r, uint2 pixel)
{
    SceneRoot* s = r.scene;
    ViewConstants* v = r.view;
    GBufferGpu* gb = r.gbuffer;
    float depth = gb.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    float2 motion = gb.motion.get<Texture2D<float2>>().Load(int3(pixel, 0));
    Guides g = sky_guides();
    float2 specular_motion = motion;
    float specular_distance = 0.0;
    PathVertex x1;
    bool surface = gbuffer_vertex(s, v, gb, pixel, x1);
    if (surface)
    {
        Bsdf b = vertex_bsdf(x1, x1.surface.bsdf);
        // The G-buffer's emission is already pre-exposed.
        g = vertex_guides(s, x1, b, b.albedo(), 1.0);
        bool chain = near_delta(g);
        // Hair mirrors nothing: its round strands turn a ray every way.
        if (!shades_hair(x1.surface) && (chain || g.roughness < r.motion_roughness))
        {
            float surface_distance = eye_distance(v, x1);
            Reflection m = mirror_chain<S>(r, pixel, x1, surface_distance, g, b.facing(), b.mirror_spread(), chain);
            g = m.guides;
            uint index = pixel.y * gb.extent.x + pixel.x;
            uint64_t word = gb.visibility[index];
            VisibleCluster vc = load_visible(s, *gb, visibility_cluster(*gb, index, word));
            float3x3 change = visible_normal_change(s, v, vc, visibility_triangle(word), b.facing());
            specular_motion = mirrored_motion(v, -x1.view, b.facing(), change, surface_distance, m.distance);
            specular_distance = m.distance;
        }
    }
    // Layer guides hold their emission in their diffuse albedo.
    g.diffuse += g.emission;
    if (r.layers != nullptr)
    {
        LayerGuide guide = layer_guide(r.layers, gb.extent, pixel);
        if (guide.layered())
        {
            FirstLayerGuides l = guide.unpack();
            float w = l.weight;
            float3 n = w * l.normal + (1.0 - w) * g.normal;
            g.diffuse = lerp(g.diffuse, l.diffuse, w);
            g.specular = lerp(g.specular, l.specular, w);
            g.normal = dot(n, n) > 0.0 ? normalize(n) : l.normal;
            g.roughness = lerp(g.roughness, l.roughness, w);
            surface = true;
            if (guide.dominant())
            {
                depth = l.depth;
                motion = l.motion;
                specular_motion = l.specular_motion;
                specular_distance = l.specular_distance;
            }
        }
    }
    if (may3(MAY3_MEDIUM_LAYER) && r.medium_guide.index != IMAGE_NONE)
    {
        // The medium's light has no albedo to divide by, as the sky's has none.
        float4 medium = r.medium_guide.get<Texture2D<float4>>().Load(int3(pixel, 0));
        Guides none = sky_guides();
        g.diffuse = lerp(g.diffuse, none.diffuse, medium.w);
        g.specular = lerp(g.specular, none.specular, medium.w);
        if (medium.z > 0.0)
        {
            motion = medium.xy;
            depth = medium.z;
            specular_motion = motion;
            specular_distance = 0.0;
        }
    }
    float3 diffuse = saturate(g.diffuse);
    float3 specular = saturate(g.specular);
    if (r.glow_albedo > 0.0)
    {
        // A denoiser takes the albedos out of the light it averages. A flame many times brighter
        // than an albedo of 1 stays that much brighter than its neighbors, and is averaged away.
        diffuse = fit_channels(max(g.diffuse, 0.0), r.glow_albedo) / r.glow_divisor;
        specular /= r.glow_divisor;
        if (max_component(g.diffuse) > r.glow_radiance)
        {
            RWTexture2D<float4> radiance = r.radiance.get();
            float4 texel = radiance[pixel];
            if (max_component(texel.rgb) > r.glow_radiance)
                radiance[pixel] = float4(fit_channels(texel.rgb, r.glow_radiance), texel.a);
        }
    }
    r.diffuse_albedo.store(pixel, float4(diffuse, 1.0));
    r.specular_albedo.store(pixel, float4(specular, 1.0));
    r.normal_roughness.store(pixel, float4(g.normal, g.roughness));
    r.specular_motion.store(pixel, specular_motion);
    r.depth.store(pixel, depth);
    r.motion.store(pixel, motion);
    if (r.dof_guide.index != IMAGE_NONE)
        r.dof_guide.store(pixel, 0.0);
    if (r.roughness.index != IMAGE_NONE)
        r.roughness.store(pixel, g.roughness);
    if (r.specular_hit_distance.index != IMAGE_NONE)
        r.specular_hit_distance.store(pixel, specular_distance);

    float3 shown;
    switch (r.debug)
    {
    case GUIDE_DIFFUSE_ALBEDO: shown = g.diffuse; break;
    case GUIDE_SPECULAR_ALBEDO: shown = g.specular; break;
    case GUIDE_NORMAL: shown = 0.5 * g.normal + 0.5; break;
    case GUIDE_ROUGHNESS: shown = float3(g.roughness); break;
    case GUIDE_SPECULAR_MOTION: shown = float3(specular_motion, 0.0); break;
    default: return;
    }
    r.radiance.store(pixel, float4(shown, surface ? 1.0 : 0.0));
}
