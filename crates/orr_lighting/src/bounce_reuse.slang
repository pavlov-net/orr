// Reuse of bounced light across pixels and frames: the bounce step of ReSTIR PT Enhanced (Lin,
// Kettunen and Wyman 2026) without its random replay, which is ReSTIR GI (Ouyang et al. 2021) with
// that paper's pairs, footprint threshold and duplication map. What the paths and the passes
// `path/bounce_temporal`, `path/bounce_shift`, `path/bounce_spatial` and `path/bounce_duplicates`
// share.
//
// A view's path that starts on the G-buffer leaves a record (`BounceRecord`): the point x2 its
// first bounce reached and the light that came back from there. Its image holds the rest: x1's own
// light, and what the bounce ray met on the way, the emission at x2 among it. The passes resample
// x2 between frames and between paired pixels and add the light to the image.
//
// A sample keeps x2 as a point, so moving it to another pixel is the identity in x2's area measure
// and its Jacobian is 1. Light is taken to leave x2 the same toward every x1.
module bounce_reuse;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.trace;
import orr_color.luminance;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.surface;
import orr_scene.tables;
import orr_scene.view;
import orr_lighting.bounce_record;
import orr_lighting.bsdf;
import orr_lighting.path;
import orr_lighting.restir;
import orr_lighting.shadow;
import orr_lighting.specialize;
import orr_lighting.subsurface;

// A light sample a pixel keeps, 48 B.
public struct BounceReservoir
{
    // x2 less the frame's eye.
    float3 q;
    // Its normal, as the record's.
    uint normal;
    // The light that leaves it, and what the pixel's surface makes of it (`BounceSurface.response`), as
    // `pack_ratio` packs them.
    uint2 light;
    uint2 response;
    // The unbiased contribution weight per unit of x2's area; 0 for no sample.
    float weight;
    float confidence;
    // Of the path that found it: two reservoirs with one seed hold one sample.
    uint seed;
    uint _pad;
}

// `BounceReuseRoot.flags`.
[Host] public static const uint BOUNCE_HISTORY = 1;

// The most pixels a pixel is paired with, each by a table of its own (`bounce_partner`).
[Host] public static const uint BOUNCE_PAIRS = 3;
// The tables' pixels on a side, which differ so that their repeats do not line up.
[Host] public static const uint BOUNCE_PAIR_SIZE_0 = 254;
[Host] public static const uint BOUNCE_PAIR_SIZE_1 = 230;
[Host] public static const uint BOUNCE_PAIR_SIZE_2 = 210;

public struct BounceReuseRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    GBufferGpu* gbuffer;
    BounceRecord* records;
    // The surfaces that share, this frame's and the last's.
    SurfaceRecord* surfaces;
    SurfaceRecord* previous_surfaces;
    // The temporal pass's, which are the next frame's history where no pixels are paired.
    BounceReservoir* temporal;
    // Last frame's until the spatial pass writes this frame's.
    BounceReservoir* history;
    // Per pixel and pair, what the pixel's surface makes of its partner's sample.
    uint2* shifts;
    // The seed of each pixel's kept sample, 0 for none.
    uint* seeds;
    // The pairing tables one after another: two 16-bit deltas a pixel.
    uint* pairs;
    SubsurfaceTableGpu* subsurface_table;
    RWImage2D<float4> radiance;
    uint dielectric_flags;
    uint sss_flags;
    uint width;
    uint frame;
    uint seed;
    uint neighbors;
    float confidence_cap;
    // Chance that a pixel shows its own path's light in place of the reused.
    float fresh;
    uint flags;
    // Chance that a ray from last frame's surface says whether it could have found the fresh sample.
    float back_rays;
    uint _pad;
}

// The white noise of the reuse's passes, apart from the paths' sequences: a reservoir carries what
// earlier frames drew, and resampling it is unbiased only with draws independent of those.
public Sampler bounce_sampler(BounceReuseRoot r, uint2 pixel, uint stream)
{
    return Sampler(pixel, 0, hash_combine(r.seed ^ stream, r.frame));
}

// The pixel that pair table `k` links `pixel` to this frame, which links back: the table repeats
// over the image, flipped, mirrored, transposed and moved by chance each frame (section 3.2).
public int2 bounce_partner(BounceReuseRoot r, uint k, uint2 pixel)
{
    static const uint SIZES[BOUNCE_PAIRS] = { BOUNCE_PAIR_SIZE_0, BOUNCE_PAIR_SIZE_1, BOUNCE_PAIR_SIZE_2 };
    static const uint STARTS[BOUNCE_PAIRS] = { 0, BOUNCE_PAIR_SIZE_0 * BOUNCE_PAIR_SIZE_0, BOUNCE_PAIR_SIZE_0 * BOUNCE_PAIR_SIZE_0 + BOUNCE_PAIR_SIZE_1 * BOUNCE_PAIR_SIZE_1 };
    uint size = SIZES[k];
    uint4 h = pcg4d(uint4(r.frame, r.seed, k, 0xB0C7));
    bool2 flip = bool2((h.x & 1) != 0, (h.x & 2) != 0);
    bool turn = (h.x & 4) != 0;
    uint2 at = turn ? pixel.yx : pixel;
    // A multiple of the size past every pixel, so that a flip stays positive.
    uint far = size * 256;
    at = select(flip, far - 1 - at, at);
    at = (at + h.yz % size) % size;
    uint w = r.pairs[STARTS[k] + at.y * size + at.x];
    int2 d = int2(int(w << 16) >> 16, int(w) >> 16);
    d = select(flip, -d, d);
    return int2(pixel) + (turn ? d.yx : d);
}

// Whether two surfaces that share are alike enough to share with each other: the same whichever is
// asked first.
public bool bounce_alike(SurfaceRecord a, SurfaceRecord b)
{
    float da = length(a.q);
    float db = length(b.q);
    return has_surface(a) && has_surface(b) && dot(record_normal(a), record_normal(b)) >= 0.9 && abs(da - db) <= 0.1 * max(da, db);
}

// The share of the primary ray's footprint a sample's must exceed (`c` of the paper's equation 5).
static const float FOOTPRINT_SHARE = 0.02 / 100.0;
// The highest density per sr of a direction that shares: a GGX lobe's peak at a roughness of 0.2,
// the paper's least, by which its supplemental lets a density stand in for a roughness.
static const float MOST_DENSITY = 2.0;

// A surface that shares, prepared toward the eye.
public struct BounceSurface
{
    PathVertex x;
    Bsdf b;
    float3 facing;
    bool passes;
    // The area a sample of it must stand for: the footprint threshold's right side.
    float footprint;

    // What the surface makes of light from `y`, a point of normal `ny`: BSDF x cos toward it, times
    // its cosine at `y` over the squared distance, with nothing between them. 0 where `y` does not
    // share with this surface.
    public float3 response(float3 y, float3 ny)
    {
        float3 to = y - x.surface.position;
        float d2 = max(dot(to, to), 1e-30);
        float3 wi = to * rsqrt(d2);
        float cos_y = -dot(ny, wi);
        if (!(cos_y > 0.0) || !scatters_along(x, facing, passes, wi))
            return float3(0.0);
        float pdf;
        float3 f = b.eval_and_pdf(wi, pdf);
        if (!shares(pdf, cos_y, d2))
            return float3(0.0);
        return max(f, 0.0) * (cos_y / d2);
    }

    // Whether a sample drawn at `pdf` per sr, of cosine `cos_y` a squared distance `d2` away, shares:
    // each stands for enough of x2's area that a neighbor's differs little from it, and the density
    // is that of no sharp lobe.
    public bool shares(float pdf, float cos_y, float d2)
    {
        return pdf > 0.0 && pdf <= MOST_DENSITY && d2 >= footprint * pdf * cos_y;
    }

    // 1 where nothing opaque and no layer lies between the surface and `y`.
    public float sees<S : ISurfaces>(BounceReuseRoot r, float3 y)
    {
        return bounce_sees<S>(r, vertex_origin(x, y - x.surface.position), y);
    }
}

public float bounce_sees<S : ISurfaces>(BounceReuseRoot r, float3 origin, float3 y)
{
    float3 to = y - origin;
    float t = length(to);
    if (!(t > 0.0))
        return 1.0;
    float3 dir = to / t;
    RayCone cone = { 0.0, 0.0 };
    Alpha<S> alpha = { r.scene, r.view, dir, hit_context(HIT_SECONDARY, 1, cone, 0.0) };
    return trace_any(scene_traced(r.scene), path_ray(origin, dir, ray_reach(y, t)), MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, alpha) ? 0.0 : 1.0;
}

// The surface of `pixel`'s first vertex; false where it shares none.
public bool bounce_surface(BounceReuseRoot r, uint2 pixel, out BounceSurface s)
{
    s = BounceSurface();
    if (!gbuffer_vertex(r.scene, r.view, r.gbuffer, pixel, s.x))
        return false;
    if (!first_vertex_bsdf(r.dielectric_flags, r.sss_flags, r.subsurface_table, r.view, s.x, s.b))
        return false;
    GSurface g = s.x.surface;
    s.facing = vertex_facing(s.x, s.b);
    s.passes = passes_light(g);
    float3 q = g.position - r.view.eye_render.xyz;
    s.footprint = FOOTPRINT_SHARE * 4.0 * PI * dot(q, q) / max(abs(dot(s.x.view, g.geometric_normal)), 0.01);
    return true;
}

// Adds a pixel's reused `light` to its texel, as `add_radiance` does.
public void bounce_add_light(BounceReuseRoot r, uint2 pixel, float3 light)
{
    if (!any(light > 0.0) || !all(isfinite(light)))
        return;
    float pre_exposure = r.view.exposure[r.view.exposure_slot].pre_exposure;
    RWTexture2D<float4> radiance = r.radiance.get();
    float4 texel = radiance[pixel];
    texel.rgb = quantize_half(apply_hdr_ceiling(texel.rgb + pre_exposure * light), 0.5);
    radiance[pixel] = texel;
}
