// The subsurface random walk: from a point just inside a surface, steps through the
// material's homogeneous interior medium until a step reaches the surface again. Each step
// draws its distance from one color channel's extinction, the channel chosen in proportion
// to the walk's throughput and weighted by the one-sample balance heuristic over the three
// channels, and traces one closest-hit query no longer than that distance. Scattering
// follows Henyey-Greenstein. What a step reaching a surface does is up to the `IWalkTrace`: it
// ends the walk there, ends it with nothing, reflects it back or lets it leave through the
// surface. A walk that takes `max_steps` steps without leaving stops there, keeping the
// subsurface table's share of what it would yet carry out where its caller asks. A caller may
// run a walk's steps in several calls, with a reorder between them.
module subsurface;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.random;
import orr_shaders.trace;
import orr_scene.hit;
import orr_lighting.bsdf;
import orr_lighting.media;

// `Walk.kind` and `WalkMeet.kind`.
public static const uint WALK_NONE = 0;     // nothing leaves
public static const uint WALK_BOUNDARY = 1; // `hit` is where the walk reaches the surface
public static const uint WALK_CAP = 2;      // the walk stopped at its step cap, `Walk` only
static const uint WALK_LEAVE = 3;    // the walk leaves along `dir` from `origin`, through a surface with outward `normal`
static const uint WALK_REFLECT = 4;  // the walk goes on along `dir` from `origin`, `WalkMeet` only
public static const uint WALK_RUNNING = 5;  // steps remain, `Walk` only

// Steps of a walk between two reorders.
public static const uint WALK_POINT_STEPS = 8;

// What a walk stopped at its step cap inside a semi-infinite medium would yet carry out through
// the surface, per unit throughput at the scatter it stopped at, as a natural log: for each of
// `iors` surface IORs, `anisotropies` anisotropies, `albedos` values of van de Hulst's `s` and
// `depths` transport depths, a row of `cosines` cosines of the direction the walk reached the
// scatter along to the outward normal, from -1 to 1. Anisotropy `j` is tanh(x) for x from
// -atanh(`g_max`) to atanh(`g_max`) in even steps; `s` is i / (`albedos` - 1); transport depth
// `k`, depth times the extinction times 1 - g albedo, is 2^(k/2) - 1; IOR `e`, against the
// outside's, has 1 - 1/ior^2 = `ior_share_max` x e / (`iors` - 1). After them, `iors` values hold
// each IOR's diffusion extrapolation distance in transport mean free paths.
public struct SubsurfaceTableGpu
{
    float* values;
    uint iors;
    float ior_share_max;
    uint anisotropies;
    float g_max;
    uint albedos;
    uint depths;
    uint cosines;
    uint _pad0;
    // The single-scattering albedo for which a walk entered through its surface from straight
    // above carries the subsurface color out of a semi-infinite medium, as van de Hulst's
    // s = sqrt((1 - albedo) / (1 - g albedo)): for each of `iors` surface IORs (as above),
    // `roughnesses` specular roughnesses k / (`roughnesses` - 1) of `color_anisotropies` rows (as
    // above) of `colors` values, color i / (`colors` - 1) fastest.
    float* color_values;
    uint colors;
    uint color_anisotropies;
    uint roughnesses;
    uint color_iors;
}

// What a step does at a surface it reaches: WALK_NONE, WALK_BOUNDARY, WALK_REFLECT or WALK_LEAVE,
// the last two weighing the walk's throughput by `weight`.
public struct WalkMeet
{
    uint kind;
    float3 origin;
    float3 dir;
    float3 normal;
    float weight;

    __init(uint k)
    {
        kind = k;
        origin = float3(0.0);
        dir = float3(0.0);
        normal = float3(0.0);
        weight = 1.0;
    }
}

// The geometry a walk steps through.
public interface IWalkTrace
{
    // One step's closest-hit query.
    Hit trace(float3 origin, float3 dir, float t_max, out float3 positions[3]);
    // What the step from `origin` along `dir` does at hit `h`.
    WalkMeet meet(Hit h, float3 origin, float3 dir, float3 positions[3], inout Sampler rng);
}

// A walk, from `walk_start` until `walk_steps` leaves its kind other than WALK_RUNNING. `Walk()` is
// a walk that never ran.
public struct Walk
{
    uint kind;                   // WALK_*
    float3 throughput;           // the walk's, times what it started from
    float3 dir;                  // the next step's direction; at the end the last step's, or the way out
    float3 origin;               // where the next step starts; WALK_LEAVE: where it leaves from; WALK_BOUNDARY: where the step that met the surface started its query
    float3 normal;               // WALK_LEAVE: the surface's outward normal
    Hit hit;                     // WALK_BOUNDARY: the query that reached the surface
    float3 positions[3];         // and its triangle's fetched object-space corners
    float ior;                   // the surface's IOR against the outside's where it reflects by it, else 1
    SubsurfaceVolume volume;
    Sampler rng;
    uint step;

    __init()
    {
        kind = WALK_NONE;
        throughput = float3(0.0);
        dir = float3(0.0);
        origin = float3(0.0);
        normal = float3(0.0);
        hit = Hit();
        positions = { float3(0.0), float3(0.0), float3(0.0) };
        ior = 1.0;
        volume = SubsurfaceVolume();
        rng = Sampler(uint2(0u), 0u);
        step = 0;
    }
}

float table_value(SubsurfaceTableGpu* t, uint e, uint j, uint i, uint k, uint m)
{
    return t.values[(((e * t.anisotropies + j) * t.albedos + i) * t.depths + k) * t.cosines + m];
}

float atanh(float x)
{
    return 0.5 * log((1.0 + x) / (1.0 - x));
}

// The entry below `x` clamped to [0, n - 1], and the fraction past it.
float lerp_index(float x, uint n, out uint i)
{
    float c = clamp(x, 0.0, float(n - 1));
    i = min(uint(c), n - 2);
    return c - float(i);
}

// The entry of the tables' IOR axis below `ior` against the outside's, `n` entries spanning
// 1 - 1/ior^2 evenly from 0 to `t.ior_share_max`, and the fraction past it.
float ior_index(SubsurfaceTableGpu* t, float ior, uint n, out uint e)
{
    return lerp_index(max(1.0 - 1.0 / (ior * ior), 0.0) / t.ior_share_max * float(n - 1), n, e);
}

// The entry of the tables' anisotropy axis below `g`, `n` entries spanning atanh(g) evenly from
// -atanh(`t.g_max`) to atanh(`t.g_max`), and the fraction past it.
float anisotropy_index(SubsurfaceTableGpu* t, float g, uint n, out uint j)
{
    float x_max = atanh(t.g_max);
    float x = atanh(clamp(g, -t.g_max, t.g_max));
    return lerp_index((x + x_max) / (2.0 * x_max) * float(n - 1), n, j);
}

// The weight of the lower (`d` 0) or upper (`d` 1) of two entries a lerp at fraction `f` between
// them takes.
float corner(float f, uint d)
{
    return d == 0 ? 1.0 - f : f;
}

// What leaves a sphere's surface by diffusion from a depth `y` diffusion lengths from its center,
// against its share at the center: (1 - e^(-2y)) / 2y.
float sphere_escape(float y)
{
    // Below 0.01 the series to its third term, off by y^3 / 3, where the difference would lose
    // digits.
    return y < 0.01 ? 1.0 - y * (1.0 - y * (2.0 / 3.0)) : (1.0 - exp(-2.0 * y)) / (2.0 * y);
}

// The share of its throughput that walk `e`, stopped at its step cap at the scatter at `p`, which
// it reached along unit `arrival`, would yet carry out through a surface of its IOR through
// `surface` with outward unit normal `normal` and mean curvature `curvature` (1/m, positive where
// convex). The surface stands as the sphere of that curvature, or the plane where it has none,
// and the walk at its depth below it and cosine to it there: the
// table's half space, its log interpolated linearly between entries, in transport depth past the
// last, and values outside the table taking its nearest; times what diffusion carries out of the
// sphere over the half space from that depth, with its boundary at the IOR's extrapolation
// distance. Inside a convex surface walks find it from every side and more leave; outside a
// concave one they may wander off and fewer do. At most 1.
public float3 capped_walk_share(SubsurfaceTableGpu* t, Walk e, float3 p, float3 arrival, float3 surface, float3 normal, float curvature)
{
    float3 q = p - surface;
    float k = curvature;
    // The sphere's outward normal nearest `p`, scaled by `p`'s distance from its center times `k`:
    // the plane's normal where `k` is 0.
    float3 radial = normal + k * q;
    float spread = length(radial);
    float depth = max((-2.0 * dot(q, normal) - k * dot(q, q)) / (1.0 + spread), 0.0);
    float cosine = dot(arrival, spread > 0.0 ? radial / spread : normal);
    uint ei, j, m;
    float fe = ior_index(t, e.ior, t.iors, ei);
    float g = e.volume.anisotropy;
    float fj = anisotropy_index(t, g, t.anisotropies, j);
    float fm = lerp_index((cosine + 1.0) * 0.5 * float(t.cosines - 1), t.cosines, m);
    // Each IOR's extrapolation distance follows the shares.
    float* extrapolations = t.values + t.iors * t.anisotropies * t.albedos * t.depths * t.cosines;
    float zb = lerp(extrapolations[ei], extrapolations[ei + 1], fe);
    // Outside a concave surface, the cavity's escape falls off over the distance from its center,
    // from the surface itself: one within the extrapolation distance would put that boundary past
    // the center. The same for every channel.
    float concave = 1.0 / (1.0 - min(k, 0.0) * depth);
    float3 sigma = walk_sigma(e);
    float3 share;
    for (uint c = 0; c < 3; c++)
    {
        float a = saturate(e.volume.albedo[c]);
        float transport = 1.0 - g * a;
        float s = sqrt(saturate((1.0 - a) / transport));
        float sigma_tr = sigma[c] * transport;
        float tau = depth * sigma_tr;
        uint i;
        float fi = lerp_index(s * float(t.albedos - 1), t.albedos, i);
        uint kd = min(uint(2.0 * log2(1.0 + tau)), t.depths - 2);
        // Depth nodes 2^(k/2) - 1 lie (1 + tau_k)(sqrt(2) - 1) apart.
        float fk = ((1.0 + tau) * exp2(-0.5 * float(kd)) - 1.0) / (sqrt(2.0) - 1.0);
        float r = 0.0;
        for (uint b = 0; b < 32; b++)
        {
            uint de = b & 1, dj = (b >> 1) & 1, dm = (b >> 2) & 1, di = (b >> 3) & 1, dk = b >> 4;
            float w = corner(fe, de) * corner(fj, dj) * corner(fm, dm) * corner(fi, di) * corner(fk, dk);
            r += w * table_value(t, ei + de, j + dj, i + di, kd + dk, m + dm);
        }
        float sphere = concave;
        if (k > 0.0)
        {
            // Inside a convex surface, the ratio of the sphere's escape to the half space's with
            // both boundaries at the extrapolation distance, in transport mean free paths, over
            // diffusion lengths 1 / (sqrt(3) s). Past a radius of 10^6 the sphere is the half space.
            float kappa = sqrt(3.0) * s;
            float rho = min(sigma_tr / k, 1e6);
            sphere = sphere_escape(kappa * max(rho - tau, 0.0)) / sphere_escape(kappa * (rho + zb));
        }
        // Near a tightly curved surface the diffusion ratio runs past what is left to carry out.
        share[c] = min(exp(r) * sphere, 1.0);
    }
    return share;
}

float color_value(SubsurfaceTableGpu* t, uint e, uint k, uint j, uint i)
{
    return t.color_values[((e * t.roughnesses + k) * t.color_anisotropies + j) * t.colors + i];
}

// The single-scattering albedo for which a walk entered from straight above through a surface of
// specular roughness `roughness` and IOR `ior` against the outside's carries per-channel `color`
// back out of a semi-infinite medium of anisotropy `g`: OpenPBR's definition of the subsurface
// color. Interpolated linearly between table entries; values outside the table take its nearest,
// so an IOR below 1 takes the index-matched entries. Past the anisotropy axis the edge's `s` holds
// with `g` itself in the conversion, which strong forward scattering keeps near the color (by
// similarity).
public float3 subsurface_albedo(SubsurfaceTableGpu* t, float3 color, float g, float roughness, float ior)
{
    uint e, k, j;
    float fe = ior_index(t, ior, t.color_iors, e);
    float fk = lerp_index(roughness * float(t.roughnesses - 1), t.roughnesses, k);
    float fj = anisotropy_index(t, g, t.color_anisotropies, j);
    float3 albedo;
    for (uint c = 0; c < 3; c++)
    {
        uint i;
        float fi = lerp_index(color[c] * float(t.colors - 1), t.colors, i);
        float s = 0.0;
        for (uint de = 0; de < 2; de++)
            for (uint dk = 0; dk < 2; dk++)
                for (uint dj = 0; dj < 2; dj++)
                    for (uint di = 0; di < 2; di++)
                    {
                        float w = (de == 0 ? 1.0 - fe : fe) * (dk == 0 ? 1.0 - fk : fk) * (dj == 0 ? 1.0 - fj : fj) * (di == 0 ? 1.0 - fi : fi);
                        s += w * color_value(t, e + de, k + dk, j + dj, i + di);
                    }
        albedo[c] = (1.0 - s * s) / (1.0 - g * s * s);
    }
    return albedo;
}

// The interior medium a walk through subsurface material `p` steps through: adobe's extinction
// and anisotropy, and `subsurface_albedo`'s albedo for its color behind `p`'s own specular surface
// in vacuum, where OpenPBR defines the color. A coat, fuzz or surrounding medium changes what the
// walk carries out, as layering on the slab does.
public SubsurfaceVolume walk_volume(SubsurfaceTableGpu* t, BsdfParams p)
{
    SubsurfaceVolume v = bsdf_subsurface_volume(p);
    v.albedo = subsurface_albedo(t, p.subsurface_color, v.anisotropy, p.specular_roughness, bsdf_base_ior(p));
    return v;
}

// Whether `h` lies on instance `instance`: a slot copy for cooked instances (part instances
// name their copy's), the PTLAS index for producer entries.
bool on_instance(SceneRoot* s, Hit h, uint instance)
{
    return on_instance(s, h.instance_index, instance);
}

// Whether a hit on PTLAS instance `instance_index` lies on instance `instance`.
public bool on_instance(SceneRoot* s, uint instance_index, uint instance)
{
    uint copy;
    if (!hit_copy(s, instance_index, copy))
        copy = instance_index;
    return copy == instance;
}

// The walk from `origin` (inside a surface) along `dir` (unit, into the medium) through `volume`.
// Draws from `rng` alone from here on.
public Walk walk_start(float3 origin, float3 dir, SubsurfaceVolume volume, float ior, Sampler rng)
{
    Walk e = Walk();
    e.kind = WALK_RUNNING;
    e.throughput = float3(1.0);
    e.origin = origin;
    e.dir = dir;
    e.ior = ior;
    e.volume = volume;
    e.rng = rng;
    return e;
}

// Ends walk `e` with nothing.
public void walk_end(inout Walk e)
{
    e.kind = WALK_NONE;
    e.throughput = float3(0.0);
}

// One step of a walk as `walk_draw` drew it: the share of each channel in the distance's
// draw, the distance and the numbers the scatter's direction takes.
public struct WalkDraw
{
    float3 choose;
    float t;
    float2 u;
}

// The closest-hit query of a walk's step: a walk entered through a surface counts its distances
// from that surface, but its first query starts past the surface's rounding and ends where the
// step does, so a step that finds no surface scatters at the point its query reached. Later
// queries start at the walk's scatters.
public struct WalkQuery
{
    float3 origin;
    float3 dir;
    float length;
    float scale;                 // the step's length per unit of the query's
}

// The query of step `d` of walk `e`, which starts `clear` from the walk's origin: past the
// rounding of the surface the walk entered for its first step, else 0.
public WalkQuery walk_query(Walk e, WalkDraw d, float3 clear)
{
    WalkQuery q = { e.origin + clear, e.dir, d.t, 1.0 };
    if (all(clear == 0.0))
        return q;
    float3 span = e.dir * d.t - clear;
    // A step that ends where its query starts traces nothing.
    q.length = length(span);
    if (q.length > 0.0)
    {
        q.dir = span / q.length;
        q.scale = d.t / q.length;
    }
    return q;
}

// The walk's densities, kept above 0.
float3 walk_sigma(Walk e)
{
    return max(e.volume.extinction, float3(1e-30));
}

// The densities against the least attenuated channel, so the hero channel's term stays above
// exp(-17).
float3 walk_excess(Walk e)
{
    float3 sigma = walk_sigma(e);
    return sigma - min(sigma.x, min(sigma.y, sigma.z));
}

// Draws the next step of running walk `e`; false where its throughput is gone, which ends it
// with nothing.
public bool walk_draw(inout Walk e, out WalkDraw d)
{
    d = { float3(0.0), 0.0, float2(0.0) };
    float total = e.throughput.x + e.throughput.y + e.throughput.z;
    // Division by a denormal has no precision bound, and a device may keep denormals.
    if (!(total >= F32_MIN_NORMAL) || !isfinite(total))
    {
        walk_end(e);
        return false;
    }
    d.choose = e.throughput / total;
    float4 u = e.rng.next4();
    uint hero = u.x < d.choose.x ? 0 : u.x < d.choose.x + d.choose.y ? 1 : 2;
    d.t = -log(1.0 - min(u.y, 0.99999994)) / walk_sigma(e)[hero];
    d.u = u.zw;
    return true;
}

// The throughput of walk `e` where its step `d` reaches a surface `t` along, before what it does
// there: false where the draw's mix of the channels is too small to divide by.
public bool walk_reached(Walk e, WalkDraw d, float t, out float3 reached)
{
    float3 a = exp(-walk_excess(e) * t);
    // The mix holds the hero's share times at least exp(-17), so it falls below the smallest
    // normal float only for a hero a sample of 0 drew at a share near none.
    float mix = dot(d.choose, a);
    reached = e.throughput * a / mix;
    return mix >= F32_MIN_NORMAL;
}

// The throughput of walk `e` over the chance that its step `d` reaches a surface `t` along, times
// the least dense channel's transmittance over the step: `walk_reached`'s throughput there before
// the transmittance `walk_excess` gives each channel.
public float3 walk_unattenuated(Walk e, WalkDraw d, float t)
{
    return e.throughput / dot(d.choose, exp(-walk_excess(e) * t));
}

// Step `d` of walk `e`, whose query `q` met a surface `t` along, did `met` there: true where the
// walk goes on, else it ended with `met.kind`, its origin and direction the query's.
public bool walk_met(inout Walk e, WalkDraw d, WalkQuery q, float t, WalkMeet met)
{
    float3 reached;
    if (met.kind == WALK_NONE || !walk_reached(e, d, t * q.scale, reached))
    {
        walk_end(e);
        return false;
    }
    e.throughput = reached * met.weight;
    if (met.kind == WALK_REFLECT)
    {
        e.origin = met.origin;
        e.dir = met.dir;
        return true;
    }
    e.kind = met.kind;
    // A ray from the step's query origin reaches the surface it met.
    if (met.kind == WALK_BOUNDARY)
    {
        e.origin = q.origin;
        e.dir = q.dir;
        return false;
    }
    if (met.kind == WALK_LEAVE)
        e.dir = met.dir;
    e.origin = met.origin;
    e.normal = met.normal;
    return false;
}

// The most a real-time walk that started from a throughput of mean 1 has left where it stops as at
// its cap: what `capped_walk_share` is off by weighs no more than this.
static const float WALK_LEFT = 0.1;

// Whether walk `e` has so little left that its caller takes the share it would yet carry out.
public bool walk_spent(Walk e)
{
    return max_component(e.throughput) < WALK_LEFT;
}

// Step `d` of walk `e` reached no surface and scatters at its end. Without `share` it goes on
// with the probability of its throughput's largest channel, divided by it: false where it ends
// with nothing.
public bool walk_scattered(inout Walk e, WalkDraw d, bool share)
{
    float3 sigma = walk_sigma(e);
    float3 a = exp(-walk_excess(e) * d.t);
    // The hero's share times its density times at least exp(-17).
    float mix = dot(d.choose, sigma * a);
    if (!(mix >= F32_MIN_NORMAL))
    {
        walk_end(e);
        return false;
    }
    e.throughput *= e.volume.albedo * sigma * a / mix;
    e.origin += e.dir * d.t;
    e.dir = sample_hg(e.volume.anisotropy, e.dir, d.u);
    if (share)
        return true;
    float q = min(1.0, max_component(e.throughput));
    // A sample of 0 passes a denormal `q` too, which nothing may divide by.
    if (!(e.rng.next() < q) || q < F32_MIN_NORMAL)
    {
        walk_end(e);
        return false;
    }
    e.throughput /= q;
    return true;
}

// Runs up to `steps` more steps of running walk `e`, each traced through `tracer`, and counts
// its queries in `rays`. Where `share`, a walk stops at its first scatter at or past `max_steps`
// steps, or with little left (`walk_spent`), keeping its throughput and the direction its last step
// went along, for its caller to take the share it would yet carry out (`capped_walk_share`); steps the tracer reflects don't
// stop it, so its reflections must end. Without `share`, a walk goes on past each scatter with
// the probability of its throughput's largest channel, divided by it, so its steps end by
// absorption unbiased rather than at the cap.
public void walk_steps<T : IWalkTrace>(inout Walk e, T tracer, uint steps, uint max_steps, bool share, inout uint rays)
{
    // A walk stops at its cap at a scatter, so one that reflected there takes a step more.
    for (uint end = min(e.step + steps, max(max_steps, e.step + 1)); e.step < end; e.step++)
    {
        WalkDraw d;
        if (!walk_draw(e, d))
            return;
        rays++;
        float3 positions[3];
        WalkQuery q = walk_query(e, d, float3(0.0));
        Hit h = tracer.trace(q.origin, q.dir, q.length, positions);
        if (h.hit)
        {
            WalkMeet met = tracer.meet(h, q.origin, q.dir, positions, e.rng);
            if (walk_met(e, d, q, h.t, met))
                continue;
            if (e.kind != WALK_NONE)
            {
                e.hit = h;
                e.positions = positions;
            }
            return;
        }
        float3 travel = e.dir;
        if (!walk_scattered(e, d, share))
            return;
        if (e.step + 1 >= max_steps || share && walk_spent(e))
        {
            e.step++;
            e.dir = travel;
            e.kind = all(e.throughput == 0.0) ? WALK_NONE : WALK_CAP;
            return;
        }
    }
}
