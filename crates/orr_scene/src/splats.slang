// Fields of Gaussian splats, each splat a 3D Gaussian that emits the light it was captured with. A
// ray stops at a splat with its opacity there as the chance, drawn anew each sample, so the mean of
// the frames is the field sorted and blended. The camera's rays see each splat flattened to face
// the camera, as the rasterizer that fields are trained with draws it (Kerbl et al. 2023), and
// every other ray sees the 3D Gaussian where it is densest along the ray.
module splats;

import orr_color.primaries;
import orr_color.transfer;
import orr_pack.splats;
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_shaders.trace;
import orr_scene.gbuffer;
import orr_scene.hit;
import orr_scene.producer;
import orr_scene.scene_may;
import orr_scene.tables;
import orr_scene.view;

// The opacity below which a splat ends (`orr_pack::splats::CUTOFF`), unorm16 as its peak is: what its
// box holds.
[Host] static const uint SPLAT_CUTOFF = 741;
// A flattened splat has no bound unless those whose centers lie too near or far outside the view are
// dropped: nearer than this in the field's units, as the reference implementation drops them, or
// this many times outside the view, as NVIDIA's vk_gaussian_splatting does.
static const float FLAT_NEAR = 0.2;
static const float FLAT_REACH = 1.2;

// What the spherical harmonics up to degree 2 and to degree 3 take per splat
// (`orr_pack::splats::harmonic_words`).
[Host] static const uint HARMONIC_WORDS_2 = 7;
[Host] static const uint HARMONIC_WORDS_3 = 12;

// A splat's axes, by columns.
float3x3 splat_axes(SplatGpu g)
{
    return quat_to_matrix(normalize(float4(unpack_snorm2x16(g.rotation.x), unpack_snorm2x16(g.rotation.y))));
}

// The most opacity splat `g` shows, at its center.
float splat_peak(SplatGpu* g)
{
    return unpack_unorm2x16(g.color.y).y;
}

// The opacity of splat `g` at `e` squared standard deviations from its center.
float splat_falloff(SplatGpu g, float e)
{
    float a = unpack_unorm2x16(g.color.y).y * exp(-0.5 * e);
    return a < SPLAT_CUTOFF / 65535.0 ? 0.0 : a;
}

// What splat `g` holds back of the ray $o + t d$, all in the field's space: its opacity where it is
// densest along the ray, at `t`.
float splat_opacity(SplatGpu g, float3 o, float3 d, out float t)
{
    float3x3 axes = splat_axes(g);
    float least = min(g.scale.x, min(g.scale.y, g.scale.z));
    float3 shrink = least / g.scale;
    float3 oc = mul(o - g.position, axes) * shrink;
    float3 dc = mul(d, axes) * shrink;
    float dd = dot(dc, dc);
    t = -dot(oc, dc) / dd;
    // The cross product keeps the distance across the ray to its own precision, however far off and
    // thin the splat is.
    float3 across = cross(oc, dc) / least;
    return splat_falloff(g, dot(across, across) / dd);
}

// What the camera of `v` sees of splat `g`, flattened onto the plane through its center that faces
// the camera, along the ray from `o` in the field's space whose unit world direction is `dir` and
// whose origin lies `from` m from the eye along it: its opacity, and where the ray meets the plane at
// `t`. `linear` takes the field's directions to the world.
public float splat_footprint(SplatGpu g, ViewConstants* v, float3x3 linear, float3 o, float3 dir, float from, out float t)
{
    float3x4 view = v.view_from_world_rotation;
    // The view's axes as they measure the field's vectors.
    float3 right = mul(view[0].xyz, linear);
    float3 up = mul(view[1].xyz, linear);
    float3 ahead = -mul(view[2].xyz, linear);
    float3 to = g.position - o;
    float3 ray = mul(view, float4(dir, 0.0));
    float3 c = float3(dot(right, to), dot(up, to), dot(ahead, to)) + from * float3(ray.xy, -ray.z);
    t = c.z / -ray.z - from;
    float4 clip = mul(v.clip_from_view, float4(c.xy, -c.z, 1.0));
    if (c.z <= FLAT_NEAR * length(ahead) || any(abs(clip.xy) > FLAT_REACH * clip.w))
        return 0.0;
    float3x3 axes = splat_axes(g);
    // The splat's axes on the plane, x and y apart, by the slope of the projection at its center.
    float3 z = mul(ahead, axes) * g.scale / c.z;
    float3 x = mul(right, axes) * g.scale - c.x * z;
    float3 y = mul(up, axes) * g.scale - c.y * z;
    float unit = unit_factor(max(abs(x), abs(y)));
    x *= unit;
    y *= unit;
    float2 p = ((t + from) * ray.xy - c.xy) * unit;
    // p^T C^-1 p of the covariance C = [x.x x.y; x.y y.y], as sums of squares, which don't cancel.
    float3 area = cross(x, y);
    float3 off = y * p.x - x * p.y;
    float e = dot(off, off) / dot(area, area);
    return splat_falloff(g, e);
}

// A seed of the ray from `o` along `d` in the view's sample.
uint3 splat_seed(SceneRoot* s, ViewConstants* v, float3 o, float3 d)
{
    uint4 h = pcg4d(uint4(asuint(d), ray_sample(s, v)));
    return pcg3d(h.xyz ^ asuint(o));
}

// Three random words of splat `splat` of producer entry `entry` for the ray of `seed`.
uint3 splat_draws(uint3 seed, uint entry, uint splat)
{
    return pcg3d(uint3(seed.x ^ entry, seed.y, splat));
}

// The number the ray from `o` along `d` draws against the opacity of splat `splat` of producer entry
// `entry` in the view's sample. Every shader that meets the splat along that ray draws the same one.
float splat_draw(SceneRoot* s, ViewConstants* v, float3 o, float3 d, uint entry, uint splat)
{
    return unit_float(splat_draws(splat_seed(s, v, o, d), entry, splat).x);
}

// Whether the ray $o + t d$ of the world, $oo + t od$ in the instance's space, stops at box
// `splat` of PTLAS instance `instance`, and where.
public bool splat_stops(SceneRoot* s, ViewConstants* v, uint instance, uint splat, float3 o, float3 d, float3 oo, float3 od, out float t)
{
    t = 0.0;
    uint entry;
    if (!may2(MAY2_SPLATS) || !hit_producer(s, instance, entry))
        return false;
    SplatGpu* g = s.batches[entry].splats + splat;
    float draw = splat_draw(s, v, o, d, entry, splat);
    return draw < splat_peak(g) && draw < splat_opacity(*g, oo, od, t);
}

// What takes the directions of splat entry `entry` to the world.
public float3x3 splat_linear(SceneRoot* s, uint entry)
{
    ProducerGpu* p = s.producers + entry;
    return affine_linear(group_transform(s.groups + p.group, p.group_index));
}

// As `splat_stops` for a camera ray that starts `from` m from the eye, which sees the splat flattened
// (`splat_footprint`).
public bool splat_shows(SceneRoot* s, ViewConstants* v, uint instance, uint splat, float3 o, float3 d, float3 oo, float from, out float t)
{
    t = 0.0;
    uint entry;
    if (!may2(MAY2_SPLATS) || !hit_producer(s, instance, entry))
        return false;
    SplatGpu* g = s.batches[entry].splats + splat;
    float draw = splat_draw(s, v, o, d, entry, splat);
    if (draw >= splat_peak(g))
        return false;
    return draw < splat_footprint(*g, v, splat_linear(s, entry), oo, d, from, t);
}

// Harmonic coefficient `k` of a splat, `k` from 0 for the first of degree 1: `words` holds a
// shared power of two in its first byte, then a snorm8 per channel and coefficient.
float3 harmonic(uint* words, uint k)
{
    float3 c;
    for (uint i = 0; i < 3; i++)
    {
        uint byte = 1 + 3 * k + i;
        c[i] = unpack_snorm8(words[byte / 4] >> (8 * (byte % 4)));
    }
    return c;
}

// The color of splat `splat` of batch `b` toward `-to` as the field holds it, before its transfer
// function and in Rec.709 with its white at 1: `to` is the direction in the field's space from what
// sees the splat to its center, of any length, and `linear` takes the field's directions to the
// world. The harmonics turn with the field and don't stretch with it.
float3 splat_signal(ProducerBatch b, uint splat, float3 to, float3x3 linear)
{
    SplatGpu g = b.splats[splat];
    float3 color = float3(unpack_half2x16(g.color.x), unpack_half(g.color.y & 0xffff));
    if (b.harmonic_words != 0)
    {
        float3x3 columns = transpose(linear);
        float3 stretch = float3(length(columns[0]), length(columns[1]), length(columns[2]));
        float3 d = unit_direction(mul(columns, mul(linear, to)) / stretch);
        float x = d.x, y = d.y, z = d.z;
        uint* w = b.harmonics + splat * b.harmonic_words;
        float3 sum = 0.48860251 * (z * harmonic(w, 1) - y * harmonic(w, 0) - x * harmonic(w, 2));
        if (b.harmonic_words >= HARMONIC_WORDS_2)
        {
            sum += 1.09254843 * (x * y * harmonic(w, 3) - y * z * harmonic(w, 4) - x * z * harmonic(w, 6));
            sum += 0.31539157 * (2.0 * z * z - x * x - y * y) * harmonic(w, 5);
            sum += 0.54627422 * (x * x - y * y) * harmonic(w, 7);
        }
        if (b.harmonic_words >= HARMONIC_WORDS_3)
        {
            sum -= 0.59004359 * (y * (3.0 * x * x - y * y) * harmonic(w, 8) + x * (x * x - 3.0 * y * y) * harmonic(w, 14));
            sum += 2.89061144 * x * y * z * harmonic(w, 9);
            sum -= 0.45704580 * (4.0 * z * z - x * x - y * y) * (y * harmonic(w, 10) + x * harmonic(w, 12));
            sum += 0.37317633 * z * (2.0 * z * z - 3.0 * x * x - 3.0 * y * y) * harmonic(w, 11);
            sum += 1.44530572 * z * (x * x - y * y) * harmonic(w, 13);
        }
        color += sum * exp2(float(w[0] & 0xff) - 128.0);
    }
    return max(color, 0.0);
}

// `splat_signal` in linear Rec.2020.
float3 splat_color(ProducerBatch b, uint splat, float3 to, float3x3 linear)
{
    float3 color = splat_signal(b, splat, to, linear);
    return mul(REC709_TO_REC2020, b.splat_linear != 0 ? color : srgb_decode(color));
}

// Where a ray stops among the scene's splats, and where four more along the same line do, each by draws of
// its own: `splat_blend` takes the light of the ray's own splat from them all. The splats are flat to a
// camera's ray (`splat_footprint`), which starts `from` m from the eye along unit `dir`.
//
// A trace's box test gives `box` every splat candidate, and commits what it answers: a distance past which
// no splat counts.
public struct SplatSearch
{
    SceneRoot* scene;
    ViewConstants* view;
    uint3 seed;
    float3 dir;
    float from;
    bool flat;
    float t;          // the ray's own stop, +inf for none
    uint instance;
    uint splat;
    float4 pick_t;    // the picks'
    uint4 pick_instance;
    uint4 pick_splat;

    [mutating]
    public bool box(Candidate c, float t_min, out float t)
    {
        t = 0.0;
        uint entry;
        if (!may2(MAY2_SPLATS) || c.class_id != CLASS_SPLAT || !hit_producer(scene, c.instance_index, entry))
            return false;
        SplatGpu* g = scene.batches[entry].splats + c.primitive_index;
        uint3 h = splat_draws(seed, entry, c.primitive_index);
        float own = unit_float(h.x);
        float4 draws = (float4(h.y & 0xffff, h.y >> 16, h.z & 0xffff, h.z >> 16) + 0.5) / 65536.0;
        float peak = splat_peak(g);
        if (own >= peak && all(draws >= peak))
            return false;
        float depth;
        float opacity = flat
            ? splat_footprint(*g, view, splat_linear(scene, entry), c.object_origin, dir, from, depth)
            : splat_opacity(*g, c.object_origin, c.object_direction, depth);
        if (depth < t_min)
            return false;
        if (own < opacity && depth < this.t)
        {
            this.t = depth;
            instance = c.instance_index;
            splat = c.primitive_index;
        }
        bool4 nearer = and(draws < opacity, depth < pick_t);
        pick_t = select(nearer, float4(depth), pick_t);
        pick_instance = select(nearer, uint4(c.instance_index), pick_instance);
        pick_splat = select(nearer, uint4(c.primitive_index), pick_splat);
        t = max(this.t, max(pick_t.x, pick_t.y));
        return isfinite(t);
    }
}

// The search of a ray from `o` along unit `dir`, seeing the splats flat from `from` m past the eye where
// `flat`.
public SplatSearch splat_search(SceneRoot* s, ViewConstants* v, float3 o, float3 dir, bool flat, float from)
{
    SplatSearch q;
    q.scene = s;
    q.view = v;
    q.seed = splat_seed(s, v, o, dir);
    q.dir = dir;
    q.from = from;
    q.flat = flat;
    q.t = asfloat(0x7f800000u);
    q.instance = 0;
    q.splat = 0;
    q.pick_t = float4(asfloat(0x7f800000u));
    q.pick_instance = uint4(0);
    q.pick_splat = uint4(0);
    return q;
}

// The two highest coefficients of the cubic through 0 and 1 that is nearest the sRGB decode there.
static const float DECODE_SQUARE = 0.667444;
static const float DECODE_CUBE = 0.314413;

// The light of a ray that stopped at `q`'s splat, of producer entry `entry`, with nothing else in its way
// before `end`: linear Rec.2020 with the field's white at 1. `eye` is where the splats' colors are seen
// from, in the field's space.
//
// Its mean over the draws is the light of the field's splats sorted and blended along the ray before their
// transfer function, as KHR_gaussian_splatting asks, over what they cover of it. The splat's own light
// can't give that, since the decode of a mean isn't the mean of decodes. But the mean of a product of colors
// drawn apart is the product of their means, so three of them give any cubic of the mean, and the decode is
// nearly one. The splat stands in for a color that no pick found.
public float3 splat_blend(SplatSearch q, uint entry, float end, float3 eye)
{
    ProducerBatch b = q.scene.batches[entry];
    float3x3 linear = splat_linear(q.scene, entry);
    float3 color = splat_signal(b, q.splat, b.splats[q.splat].position - eye, linear);
    if (b.splat_linear != 0)
        return mul(REC709_TO_REC2020, color);
    float3 sum = color, pairs = float3(0.0), product = color;
    uint next = 0;
    for (uint k = 0; k < 2; k++)
    {
        while (next < 4 && !(q.pick_t[next] < end && q.pick_instance[next] == q.instance))
            next++;
        float3 other = color;
        if (next < 4 && q.pick_splat[next] != q.splat)
            other = splat_signal(b, q.pick_splat[next], b.splats[q.pick_splat[next]].position - eye, linear);
        next++;
        pairs += sum * other;
        sum += other;
        product *= other;
    }
    float3 mean = sum / 3.0;
    float3 light = srgb_decode(mean) - DECODE_SQUARE * (mean * mean - pairs / 3.0) - DECODE_CUBE * (mean * mean * mean - product);
    return mul(REC709_TO_REC2020, max(light, 0.0));
}

// Any triangle ends the search, an alpha-tested one's holes too, which leaves fewer picks and never a wrong
// one.
struct SplatPicks : IBoxHit
{
    SplatSearch search;

    bool accept(Candidate c)
    {
        return true;
    }

    [mutating]
    bool box(Candidate c, RayDesc ray, out float t)
    {
        return search.box(c, ray.TMin, t);
    }
}

// `splat_blend` for a ray whose own trace stopped at splat `splat` of PTLAS instance `instance`, entry
// `entry`, `t` along: traces `ray` again for the picks.
public float3 splat_blend(SplatSearch q, uint entry, uint instance, uint splat, float t, RayDesc ray, float3 eye)
{
    q.t = t;
    q.instance = instance;
    q.splat = splat;
    float end = asfloat(0x7f800000u);
    if (q.scene.batches[entry].splat_linear == 0)
    {
        SplatPicks picks = { q };
        Hit h = trace_closest_boxes(scene_traced(q.scene), ray, q.flat ? MASK_CAMERA : MASK_OPAQUE, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, picks);
        q = picks.search;
        if (h.hit && h.class_id != CLASS_SPLAT)
            end = h.t;
    }
    return splat_blend(q, entry, end, eye);
}

// The normal a splat shows an eye that sees its center along `to`, both in the field's space and of
// any length: that of the plane where the rays from the eye cross the splat at its densest.
float3 splat_normal(SplatGpu g, float3 to)
{
    float3x3 axes = splat_axes(g);
    float3 shrink = min(g.scale.x, min(g.scale.y, g.scale.z)) / g.scale;
    return -mul(axes, mul(to, axes) * shrink * shrink);
}

// Where `o` lies in the space of the field `pl` places.
public float3 splat_eye(Placement pl, float3 o)
{
    return mul(linear_inverse(pl.linear), o - pl.translation);
}

// What the G-buffer holds of splat `splat` of batch `b`, its field placed by `pl`, seen from `eye` in the
// field's space in the color `color`: its light, in nits, and for the denoiser its color on a rough
// surface.
public GSurface splat_surface(ProducerBatch b, uint splat, Placement pl, float3 eye, float3 color)
{
    SplatGpu s = b.splats[splat];
    float3 to = s.position - eye;
    GSurface g = GSurface();
    g.bsdf.base_color = saturate(color);
    g.bsdf.specular_ior = 1.5;
    g.bsdf.specular_roughness = 1.0;
    g.bsdf.emission = b.splat_nits * color;
    g.normal = unit_direction(mul(unit_direction(splat_normal(s, to)), linear_inverse(pl.linear)));
    g.geometric_normal = g.normal;
    g.flags = GBUFFER_UNLIT;
    return g;
}

// `splat_surface` of splat `splat` of PTLAS instance `instance`, met by a ray from `o`, in its own color.
public GSurface splat_met(SceneRoot* s, uint instance, uint splat, float3 o)
{
    uint entry;
    Placement pl;
    if (!hit_producer(s, instance, entry) || !producer_render_placement(s, s.producers[entry], pl))
        return GSurface();
    ProducerBatch b = s.batches[entry];
    float3 eye = splat_eye(pl, o);
    return splat_surface(b, splat, pl, eye, splat_color(b, splat, b.splats[splat].position - eye, pl.linear));
}

// What the splat of procedural candidate `c` lets through of a shadow ray from `origin` along unit `dir`
// to `t_max`: all or nothing.
public float3 splat_shadow(SceneRoot* s, ViewConstants* v, Candidate c, float3 origin, float3 dir, float t_max)
{
    float t;
    bool stops = splat_stops(s, v, c.instance_index, c.primitive_index, origin, dir, c.object_origin, c.object_direction, t);
    return float3(stops && t > 0.0 && t < t_max ? 0.0 : 1.0);
}
