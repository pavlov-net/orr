// Ray reconstruction guides. Per pixel: diffuse and specular albedo from the surface's BSDF,
// with its pre-exposed emission added to the diffuse albedo, world normal and linear roughness,
// depth and motion from the G-buffer, and specular motion. Pixels with a dielectric or presence
// layer blend in its guide by its weight, and take its depth and motion where it dominates.
// A primary surface that is a near-mirror follows its mirror chain and takes the guides of
// the first surface past it, seen through the chain; a dielectric the chain meets gives the
// guides of its reflection and refraction chain, as a pixel's first layer does. Pixels
// smoother than the specular-motion roughness trace the mirror direction and reproject the
// reflection's virtual point. The responsivity guide holds how much the light of the surface
// whose guides a pixel takes changed lately, as the world cache's cells there measure it.
module guides;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_color.luminance;
import orr_shaders.trace;
import orr_lighting.media;
import orr_scene.hit;
import orr_scene.visibility;
import orr_lighting.bsdf;
import orr_lighting.path;
import orr_lighting.shadow;
import orr_lighting.interiors;
import orr_lighting.world_cache;

// `GuideRoot.debug`: which guide the radiance image shows.
static const uint GUIDE_NONE = 0;
static const uint GUIDE_DIFFUSE_ALBEDO = 1;
static const uint GUIDE_SPECULAR_ALBEDO = 2;
static const uint GUIDE_NORMAL = 3;          // 0.5 n + 0.5
static const uint GUIDE_ROUGHNESS = 4;
static const uint GUIDE_SPECULAR_MOTION = 5; // uv in rg
static const uint GUIDE_RESPONSIVITY = 6;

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
    // This frame's layer memory (`traced_tiles`); null for none.
    LayerGuide* layers;
    // The scene's world cache, as the frame's paths left it; null for none.
    WorldCacheGpu* cache;
    WImage2D<float4> radiance;           // the view's, written only for a GUIDE_* debug view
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
    // R16F share of each pixel's light that changed lately, from the world cache cells at the
    // opaque surface whose guides it takes (`cache_surface_change`); 0 where it takes the sky's or
    // a mirrored dielectric's, and without a cache. A dominant layer keeps the value of the surface
    // behind it, which its transmission shows. NONE writes none.
    WImage2D<float> responsivity;
    float motion_roughness;              // specular motion below this roughness
    uint debug;                          // GUIDE_*
    uint dielectric_depth;               // layers a dielectric's refraction chain crosses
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
}

// The frosted-glass term: on each pixel whose dominant layer is rough transmission, the
// transmission times the background's mean over the disc its lobes blur it by, less the
// background there, added into ray reconstruction's depth-of-field guide, which holds
// `guide_luminance(after - before)` for each blur.
public struct FrostRoot
{
    // The layer memory (`traced_tiles`) of a view dispatch with DIELECTRIC_FROST at
    // `width` x `height`, which keeps every pixel's `background`.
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

public void frost_body(FrostRoot r, uint2 pixel)
{
    LayerGuide own = layer_guide(r.layers, uint2(r.width, r.height), pixel);
    float radius = unpack_half(own.frost);
    float weight = unpack_half(own.frost >> 16);
    if (radius < 0.5 || weight <= 0.0)
        return;
    // A Vogel disc, the same on every pixel and frame, so the term holds still.
    float sum = 0.0;
    for (uint k = 0; k < FROST_TAPS; k++)
    {
        float d = radius * sqrt((float(k) + 0.5) / float(FROST_TAPS));
        float a = float(k) * GOLDEN_ANGLE;
        int2 q = clamp(int2(pixel) + int2(round(d * float2(cos(a), sin(a)))), int2(0), int2(r.width, r.height) - 1);
        sum += r.layers[q.y * r.width + q.x].background;
    }
    r.guide.get()[pixel] += weight * (sum / float(FROST_TAPS) - own.background);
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
public Guides surface_guides(GSurface s, Bsdf b, float exposure)
{
    LobeAlbedo a = b.albedo();
    Guides g;
    g.diffuse = a.diffuse + a.subsurface * s.bsdf.subsurface_color;
    g.specular = a.specular;
    g.normal = s.normal;
    g.roughness = s.bsdf.specular_roughness;
    g.emission = exposure * b.emission_layer() * s.bsdf.emission;
    return g;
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

// `moved_motion` of a static point or a direction.
public float2 reprojected_motion(ViewConstants* v, float3 q, float w)
{
    return moved_motion(v, q, q, w);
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

// What the mirror direction of a pixel's surface reaches.
struct Reflection
{
    Guides guides;
    // The reflection's virtual point relative to the eye (`w` 1), or its direction at
    // infinity (`w` 0).
    float3 virtual_point;
    float w;
    // Render-space position and geometric normal of the opaque surface whose guides the chain
    // took: the first surface's where it took none. `seen_opaque` is false where it took the
    // sky's or a dielectric chain's.
    float3 seen;
    float3 seen_normal;
    bool seen_opaque;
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

// `LayerChain` of dielectric layer `l`, prepared as `b`, met along `dir` with `interior` the
// list around the ray before it and `cone` the ray's cone there; the chain crosses at most
// `depth` layers. `exposure` scales emission to pre-exposed units. Each rough interface widens
// the chain by its roughness squared per m beyond it (half the cone spread a rough lobe gives a
// path). The chain's hits take the kind and the cone the path's rays along it would
// (`seen_kind`).
public LayerChain layer_chain<S : ISurfaces>(SceneRoot* s, ViewConstants* v, LayerVertex l, Bsdf b, float3 dir, Interior interior, uint depth, RayCone cone, float exposure)
{
    LobeAlbedo a = b.albedo();
    Guides own = surface_guides(l.x.surface, b, exposure);
    // What of the layer's own the guides take past the chain, summed now so the chain carries
    // less.
    float3 reflection = a.specular + a.diffuse;
    float3 own_diffuse = own.diffuse + own.emission;
    float3 lean = l.front ? l.x.surface.normal : -l.x.surface.normal;
    LayerChain c;
    c.through = a.transmission;
    c.traveled = positive_infinity();
    c.blur = float3(0.0);
    Guides behind = sky_guides();
    float3 d = dir;
    Interior list = interior;
    LayerVertex x = l;
    float3 bent = d;
    bool open = any(c.through > 0.0) && layer_refraction(s, x, list, d, bent);
    d = bent;
    if (!open)
        c.through = float3(0.0);
    else if (crosses_interior(s, x.section))
        list.cross(x.section, x.front, x.x.surface.medium_point);
    float length_so_far = 0.0;
    // What the chain's interiors scatter, which shows in their single-scattering color.
    float3 scattered = float3(0.0);
    if (open)
    {
        c.blur += rough_widening(x, 0.0);
        cone.spread += b.mirror_spread();
    }
    for (uint k = 0; open && k < depth; k++)
    {
        uint kind = seen_kind(v, cone);
        LayerAccept<S> ta = { s, v, d, hit_context(kind, k + 1, cone, 0.0), 0, PRESENCE_ANY };
        float3 positions[3];
        Hit th = trace_closest(scene_traced(s), path_ray(vertex_origin(x.x, d), d, positive_infinity()), MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, ta, positions);
        InteriorMedium im = interior_medium(s, list.innermost(), list.point(list.innermost()));
        float3 tr = beer(im.sigma_t, th.hit ? th.t : positive_infinity());
        scattered += c.through * (1.0 - tr) * im.albedo();
        c.through *= tr;
        if (!th.hit || th.cluster_id < 0)
        {
            behind = sky_guides();
            break;
        }
        cone = cone_after_hit(cone, th.t, 0.0);
        SurfaceHit sh = resolve_hit<S>(s, v, d, th.instance_index, uint(th.cluster_id), th.primitive_index, th.barycentrics, positions, false, hit_context(kind, k + 1, cone, 0.0));
        if (!sh.valid)
            break;
        length_so_far += th.t;
        bool layer = is_layer(th);
        LayerVertex y = layer ? layer_vertex(v, sh, d) : opaque_vertex(hit_vertex(v, sh, d));
        if (!layer)
        {
            behind = surface_guides(y.x.surface, prepare_vertex(s, y, list, true, true, false, 0.0), exposure);
            c.traveled = length_so_far;
            break;
        }
        x = y;
        Bsdf xb = prepare_vertex(s, x, list, k > 0, true, false, 0.0);
        c.through *= xb.albedo().transmission;
        bent = d;
        bool bends = any(c.through > 0.0) && layer_refraction(s, x, list, d, bent);
        d = bent;
        if (!bends)
        {
            c.through = float3(0.0);
            break;
        }
        c.blur += rough_widening(x, length_so_far);
        cone.spread += xb.mirror_spread();
        if (crosses_interior(s, x.section))
            list.cross(x.section, x.front, x.x.surface.medium_point);
    }
    c.reflected = luminance_rec2020(reflection + scattered);
    c.transmitted = luminance_rec2020(c.through);
    float wr = c.reflected;
    float wt = c.transmitted;
    c.guides.diffuse = own_diffuse + scattered + c.through * (behind.diffuse + behind.emission);
    c.guides.specular = own.specular + c.through * behind.specular;
    c.guides.emission = float3(0.0);
    float3 n = wr * lean + wt * behind.normal;
    c.guides.normal = dot(n, n) > 0.0 ? normalize(n) : lean;
    c.guides.roughness = wr + wt > 0.0 ? (wr * own.roughness + wt * behind.roughness) / (wr + wt) : own.roughness;
    return c;
}

// Traces the mirror direction from `pixel`'s G-buffer surface `x1` (guides `g1`, its reflection
// spreading a ray cone by `spread`, `Bsdf.mirror_spread`), meeting dielectrics and passing
// presence layers. With `chain`, keeps reflecting off near-mirrors for up to `MIRROR_CHAIN`
// bounces and returns the guides of the surface past the last one, or the `LayerChain` guides of
// the dielectric it meets, scaled by the chain's specular albedo, with the normal mirrored
// through the chain into the view; otherwise one bounce and `g1`. The chain's hits take the kind
// and the cone the path's rays in the mirror direction would. The virtual point lies along the
// camera ray at the camera distance plus every bounce's length, and past a dielectric whose
// refraction chain carries more than its reflection, plus that chain's length or at infinity, as
// a pixel's first layer takes it.
Reflection mirror_chain<S : ISurfaces>(GuideRoot r, uint2 pixel, PathVertex x1, Guides g1, float spread, bool chain)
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
    out.seen = x1.surface.position;
    out.seen_normal = x1.surface.geometric_normal;
    out.seen_opaque = true;
    float3 camera_dir = -x1.view;
    float traveled = eye_distance(v, x1);
    float3 throughput = float3(1.0);
    // The chain's reflections as one quaternion (`quat_mul`).
    float4 mirrors = float4(0.0, 0.0, 0.0, 1.0);
    PathVertex x = x1;
    Guides g = g1;
    RayCone cone = camera_cone(v);
    cone.width = cone_width(cone, traveled);
    cone.spread += spread;
    for (uint i = 0; i < MIRROR_CHAIN; i++)
    {
        // The kind of the path's ray in the mirror direction, which alpha-tests as this trace does.
        uint kind = seen_kind(v, cone);
        float3 dir = reflect(-x.view, x.surface.normal);
        // The mirror's albedo and turn apply before the trace, which then holds neither.
        if (chain)
        {
            throughput *= g.specular;
            mirrors = quat_mul(mirrors, float4(x.surface.normal, 0.0));
        }
        HitContext trace_context = hit_context(kind, i + 1, cone, 0.0);
        LayerAccept<S> a = { s, v, dir, trace_context, 0, PRESENCE_NONE };
        float3 positions[3];
        Hit h = trace_closest(scene_traced(s), path_ray(vertex_origin(x, dir), dir, positive_infinity()), MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, a, positions);
        if (!h.hit || h.cluster_id < 0)
        {
            if (chain)
            {
                out.guides = sky_guides();
                out.guides.diffuse *= throughput;
                out.seen_opaque = false;
            }
            out.virtual_point = camera_dir;
            out.w = 0.0;
            return out;
        }
        traveled += h.t;
        out.virtual_point = camera_dir * traveled;
        out.w = 1.0;
        bool layer = is_layer(h);
        if (!chain && !layer)
            return out;
        cone = cone_after_hit(cone, h.t, 0.0);
        SurfaceHit sh = resolve_hit<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, positions, false, hit_context(kind, i + 1, cone, 0.0));
        if (!sh.valid)
            return out;
        if (layer)
        {
            // The chain's surfaces are opaque, so the interiors around the ray are x1's.
            Interior around = gbuffer_interior<S>(s, v, r.layers, r.gbuffer.extent, pixel, pinhole_start(v, r.gbuffer, pixel, true));
            LayerVertex l = layer_vertex(v, sh, dir);
            Bsdf lb = prepare_vertex(s, l, around, true, true, false, 0.0);
            LayerChain c = layer_chain<S>(s, v, l, lb, dir, around, r.dielectric_depth, cone, exposure);
            g = c.guides;
            out.seen_opaque = !chain;
            if (c.transmitted > c.reflected)
            {
                bool ends = isfinite(c.traveled);
                out.virtual_point = ends ? camera_dir * (traveled + c.traveled) : camera_dir;
                out.w = ends ? 1.0 : 0.0;
            }
            if (!chain)
                return out;
        }
        else
        {
            x = hit_vertex(v, sh, dir);
            Bsdf b = bsdf_prepare(bsdf_collapse(x.surface.bsdf), x.surface.normal, x.view);
            g = surface_guides(x.surface, b, exposure);
            cone.spread += b.mirror_spread();
            out.seen = x.surface.position;
            out.seen_normal = x.surface.geometric_normal;
        }
        out.guides = g;
        out.guides.diffuse = (g.diffuse + g.emission) * throughput;
        out.guides.specular *= throughput;
        out.guides.emission = float3(0.0);
        // The chain has made i + 1 reflections.
        out.guides.normal = ((i & 1) == 0 ? -1.0 : 1.0) * quat_rotate(mirrors, g.normal);
        if (layer || !near_delta(g))
            return out;
    }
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
    float responsivity = 0.0;
    PathVertex x1;
    bool surface = gbuffer_vertex(s, v, gb, pixel, x1);
    if (surface)
    {
        float3 seen = x1.surface.position;
        float3 seen_normal = x1.surface.geometric_normal;
        bool surface_seen = true;
        Bsdf b = bsdf_prepare(x1.surface.bsdf, x1.surface.normal, x1.view);
        // The G-buffer's emission is already pre-exposed.
        g = surface_guides(x1.surface, b, 1.0);
        bool chain = near_delta(g);
        if (chain || g.roughness < r.motion_roughness)
        {
            Reflection m = mirror_chain<S>(r, pixel, x1, g, b.mirror_spread(), chain);
            g = m.guides;
            specular_motion = reprojected_motion(v, m.virtual_point, m.w);
            specular_distance = m.w > 0.0 ? length(m.virtual_point) - eye_distance(v, x1) : positive_infinity();
            seen = m.seen;
            seen_normal = m.seen_normal;
            surface_seen = m.seen_opaque;
        }
        if (r.cache != nullptr && surface_seen && (r.responsivity.index != IMAGE_NONE || r.debug == GUIDE_RESPONSIVITY))
            responsivity = cache_surface_change(r.cache, s, seen, seen_normal);
    }
    // Layer guides hold their emission in their diffuse albedo.
    g.diffuse += g.emission;
    if (r.layers != nullptr)
    {
        LayerGuide l = layer_guide(r.layers, gb.extent, pixel);
        if (l.weight > 0.0)
        {
            float w = l.weight;
            float3 n = w * l.normal + (1.0 - w) * g.normal;
            g.diffuse = lerp(g.diffuse, l.diffuse, w);
            g.specular = lerp(g.specular, l.specular, w);
            g.normal = dot(n, n) > 0.0 ? normalize(n) : l.normal;
            g.roughness = lerp(g.roughness, l.roughness, w);
            surface = true;
            if (l.dominant != 0)
            {
                depth = l.depth;
                motion = l.motion;
                specular_motion = l.specular_motion;
                specular_distance = l.specular_distance;
            }
        }
    }
    r.diffuse_albedo.store(pixel, float4(saturate(g.diffuse), 1.0));
    r.specular_albedo.store(pixel, float4(saturate(g.specular), 1.0));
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
    if (r.responsivity.index != IMAGE_NONE)
        r.responsivity.store(pixel, responsivity);

    float3 shown;
    switch (r.debug)
    {
    case GUIDE_DIFFUSE_ALBEDO: shown = g.diffuse; break;
    case GUIDE_SPECULAR_ALBEDO: shown = g.specular; break;
    case GUIDE_NORMAL: shown = 0.5 * g.normal + 0.5; break;
    case GUIDE_ROUGHNESS: shown = float3(g.roughness); break;
    case GUIDE_SPECULAR_MOTION: shown = float3(specular_motion, 0.0); break;
    case GUIDE_RESPONSIVITY: shown = float3(responsivity); break;
    default: return;
    }
    r.radiance.store(pixel, float4(shown, surface ? 1.0 : 0.0));
}
