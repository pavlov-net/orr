// Fills the pixels a view traced no path for (`ViewLighting::pixel_fill`) from the paths of the
// pixels around them and from what the last frame showed there.
//
// One pixel of each block of 2 x 2 or 4 x 4 runs its path (`block_turn`). `gather` divides what each
// brought by its surface's albedo, `fill` weighs the 8 nearest such samples and the last frame's
// result, each by how well its surface agrees and by a factor a small network gives, and
// multiplies by the pixel's albedo. The network learns while frames render (`learn`): at pixels
// that ran a path it predicts from the others what theirs brought, whose noise is independent of
// theirs, so the least squared error is that of the true light.
module pixel_fill;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.view;
import orr_lighting.block_turn;
import orr_lighting.nn;
import orr_lighting.nn_learn;

/// `FillRoot.mode`: the network's factors, else all 1.
[Host] public static const uint FILL_NETWORK = 1;
/// Every pixel shows the filter's result, the ones that ran a path too.
[Host] public static const uint FILL_DENOISE = 2;
/// Nothing of the last frame.
[Host] public static const uint FILL_SPATIAL = 4;
/// The network is told how bright the last frame was where its neighbors are, not how bright their
/// samples are: weights that follow a sample's own noise lose light.
[Host] public static const uint FILL_GUIDED = 8;
/// `widen` goes on over the filled image, `FILL_LEVELS` times, and shows its result.
[Host] public static const uint FILL_WIDE = 16;
/// `widen` goes by its network.
[Host] public static const uint FILL_WIDE_NETWORK = 32;
/// The networks learn from `FillRoot.taught`, at any pixel, not from the frame's own samples.
[Host] public static const uint FILL_TAUGHT = 64;
/// Samples far brighter than their surface has been count for less.
[Host] public static const uint FILL_LIMIT = 128;
/// Keeps lights apart that belong to leaves a little farther from each other.
[Host] public static const uint FILL_LEAVES = 256;
/// With `FILL_GUIDED`, the network is told how far apart lights are and not which is brighter: told
/// that, it picks the darker ones, which hide noise, and the picture darkens.
[Host] public static const uint FILL_EVEN = 512;
/// The passes of `widen`.
[Host] public static const uint FILL_LEVELS = 3;

// The neighbors of a filled pixel.
static const int NEAR = 8;
[Host] public static const int FILL_I = 32;
[Host] public static const int FILL_H = 32;
[Host] public static const int FILL_L = 2;
[Host] public static const int FILL_O = 12;

// The other pixels a pass of `widen` mixes in.
static const int WIDE = 4;
[Host] public static const int WIDE_I = 24;
[Host] public static const int WIDE_O = 8;

/// What a block's path brought, or what a pixel showed.
public struct FillSample
{
    uint light;      ///< RGB9E5, over the surface's albedo
    uint more;       ///< of a block, a bit for each pixel that ran a path; of a pixel, `pack_past`
    uint normal;     ///< octahedral snorm16
    float z;         ///< m along the view axis; 0 for none
}

// What is known of a pixel's light besides it.
public struct Past
{
    float frames;    // behind it, up to 255
    float spread;    // of samples about it: the mean square of their distance over its own square
    float noise;     // left in it, in the same measure
}

uint pack_past(Past p)
{
    uint spread = uint(clamp((log2(max(p.spread, 1e-6)) + 20.0) * 100.0, 0.0, 4095.0));
    uint noise = uint(clamp((log2(max(p.noise, 1e-6)) + 20.0) * 100.0, 0.0, 4095.0));
    return uint(clamp(p.frames + 0.5, 0.0, 255.0)) | spread << 8 | noise << 20;
}

Past unpack_past(uint more)
{
    return { float(more & 0xFF), exp2(float(more >> 8 & 0xFFF) * 0.01 - 20.0), exp2(float(more >> 20) * 0.01 - 20.0) };
}

/// A pixel on its way through `widen`.
public struct WidePixel
{
    uint light;      ///< RGB9E5, over the surface's albedo
    uint own;        ///< as half floats, the share of it that its own path of this frame brought and `Past.noise`
}

/// What the reference shows at a pixel, summed over frames.
public struct Taught
{
    float3 radiance;
    float frames;
}

/// A pixel's own light and guides, for networks taught outside a frame.
public struct KeptPixel
{
    uint2 radiance;  ///< half floats; the last 0 for none, 0.75 where layers always run their path
    uint diffuse;    ///< RGB9E5
    uint specular;   ///< RGB9E5
    uint normal;     ///< octahedral snorm16
    float z;         ///< m along the view axis; 0 for none
    uint motion;     ///< half floats
    uint roughness;  ///< a half float
}

/// What a frame's kept pixels share, as many bytes as 4 of them.
public struct KeptHead
{
    float pre_exposure;
    float since_last;
    uint frame;
    uint seed;
    uint2 extent;
    uint2 origin;
    uint2 crop;
    uint home;                    ///< seen from where the reference was
    float focal;                  ///< `clip_from_view[1][1]`
    float3 corner;                ///< the view position 1 m deep at uv (0, 0)
    float3 across;                ///< from there to uv (1, 0)
    float3 down;                  ///< to uv (0, 1)
    float3 rotation[3];           ///< the rows of `view_from_world_rotation`
    uint2 reserved0;
}

public struct FillRoot
{
    KeptHead* kept;
    KeptPixel* kept_pixels;   // the crop's
    Taught* taught;           // or null
    ViewConstants* view;
    FillSample* samples;      // a block each
    FillSample* before;       // the last frame's pixels, or null
    FillSample* after;        // this frame's
    NetGpu* net;
    NetLearnGpu* learner;
    uint* shown_before;       // what the last frame showed, as RGB9E5 over albedo, or null
    uint* shown;              // this frame's
    WidePixel* wide;          // what `fill` or the pass of `widen` before left
    WidePixel* wider;         // what this one leaves
    TextureIndex radiance;
    WImage2D<float4> radiance_store;
    TextureIndex diffuse_albedo;
    TextureIndex specular_albedo;
    TextureIndex normal_roughness;
    TextureIndex depth;
    TextureIndex motion;
    uint frame;
    uint seed;
    uint side;                // pixels per side of a block
    uint mode;                // FILL_*
    uint stride;              // blocks a thread of `learn` picks one of
    uint level;               // of `widen`, from 0
    uint home;                // of `KeptHead`
    uint4 crop;               // its origin, then its size
}

public uint2 blocks(FillRoot r)
{
    return (r.view.extent + r.side - 1) / r.side;
}

float3 albedo_at(FillRoot r, uint2 pixel)
{
    float3 a = r.diffuse_albedo.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb + r.specular_albedo.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb;
    return max(a, 0.01);
}

float view_z(FillRoot r, uint2 pixel)
{
    float d = r.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    return d > 0.0 ? r.view.clip_from_view[2][3] / d : 0.0;
}

float pre_exposure(FillRoot r)
{
    return r.view.exposure[r.view.exposure_slot].pre_exposure;
}

// Brings light the last frame left to this frame's exposure.
float since_last(FillRoot r)
{
    ExposureState e = r.view.exposure[r.view.exposure_slot];
    return e.prev_pre_exposure > 0.0 ? e.pre_exposure / e.prev_pre_exposure : 1.0;
}

public void gather_body(FillRoot r, uint2 block)
{
    uint2 extent = r.view.extent;
    uint2 pixel = block_turn(r.frame, r.seed, r.side, block);
    FillSample s = FillSample();
    let radiance = r.radiance.get<Texture2D<float4>>();
    for (uint i = 0; i < r.side * r.side; i++)
    {
        uint2 p = block * r.side + uint2(i % r.side, i / r.side);
        if (all(p < extent) && radiance.Load(int3(p, 0)).a != 0.5)
            s.more |= 1u << i;
    }
    if (all(pixel < extent))
    {
        float4 c = radiance.Load(int3(pixel, 0));
        float z = view_z(r, pixel);
        if (c.a != 0.0 && z > 0.0)
        {
            s.light = pack_rgb9e5(c.rgb / albedo_at(r, pixel));
            s.normal = oct_encode_snorm16(normalize(r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0)).xyz));
            s.z = z;
        }
    }
    r.samples[block.y * blocks(r).x + block.x] = s;
}

// The spread of samples on a surface not seen before, until enough of them tell: a few that are all
// dark say nothing of their noise.
static const float SPREAD = 4.0;

// What a pixel is filled from, sorted by distance, and what the network is told of it.
public struct FillPixel
{
    float z;
    float3 albedo;
    float3 light[NEAR + 1];
    float weight[NEAR + 1];   // how well the surfaces agree; 0 for none
    Past past;                // of the last frame's light, the last of `light`
    float most;               // luminance a sample may have
    half x[FILL_I];
}

float agreement(float3 p, float3 n, float3 q, float3 m, float footprint)
{
    return exp(-abs(dot(n, q - p)) / footprint) * pow(saturate(dot(n, m)), 16.0);
}

// What the last frame showed at `at`, if it was the surface at `z` with the normal `n`.
FillSample kept(FillRoot r, int2 at, float z, float3 n, float slack)
{
    if (any(at < 0) || any(at >= int2(r.view.extent)))
        return FillSample();
    FillSample s = r.before[at.y * int(r.view.extent.x) + at.x];
    bool same = s.z > 0.0 && abs(s.z - z) < slack && dot(oct_decode_snorm16(s.normal), n) > 0.8;
    return same ? s : FillSample();
}

void recall(inout FillPixel f, FillSample s, float w, inout float sum)
{
    if (!(s.z > 0.0))
        return;
    sum += w;
    f.light[NEAR] += w * unpack_rgb9e5(s.light);
    Past p = unpack_past(s.more);
    f.past.frames += w * p.frames;
    f.past.spread += w * p.spread;
    f.past.noise += w * p.noise;
}

float3 limited(float3 light, float most)
{
    float l = luminance_rec2020(light);
    return l > most ? light * (most / l) : light;
}

// Keeps a rare sample far outside its surface's spread from glowing for as long as the light is
// kept. What all samples agree on isn't rare.
void limit(inout FillPixel f)
{
    float sum = 0.0;
    float number = 0.0;
    for (int k = 0; k < NEAR; k++)
    {
        sum += f.weight[k] * luminance_rec2020(f.light[k]);
        number += f.weight[k];
    }
    float held = luminance_rec2020(f.light[NEAR]);
    float most = 1.0 + 10.0 * sqrt(f.past.spread);
    f.most = max(held, sum / max(number, 1e-7)) * most;
    for (int k = 0; k < NEAR; k++)
    {
        float others = (sum - f.weight[k] * luminance_rec2020(f.light[k])) / max(number - f.weight[k], 1e-7);
        f.light[k] = limited(f.light[k], max(held, others) * most);
    }
}

FillPixel fill_pixel(FillRoot r, uint2 pixel, bool skip_own)
{
    FillPixel f = {};
    ViewConstants* v = r.view;
    float2 extent = float2(v.extent);
    f.z = view_z(r, pixel);
    if (!(f.z > 0.0))
        return f;
    f.albedo = albedo_at(r, pixel);
    float near = v.clip_from_view[2][3];
    float4 nr = r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0));
    float3 world_n = normalize(nr.xyz);
    float3 n = normalize(mul((float3x3)v.view_from_world_rotation, world_n));
    float3 p = view_position(v, (float2(pixel) + 0.5) / extent, near / f.z);
    float texel = 2.0 * f.z / (extent.y * abs(v.clip_from_view[1][1]));
    uint2 count = blocks(r);
    int2 block = int2(pixel / r.side);
    // The nearest first, by insertion.
    float near2[NEAR];
    int2 from[NEAR];
    uint found = 0;
    for (int i = 0; i < NEAR; i++)
    {
        near2[i] = 1e30;
        from[i] = int2(0);
    }
    for (int b = 0; b < 9; b++)
    {
        int2 at = block + int2(b % 3, b / 3) - 1;
        if (any(at < 0) || any(at >= int2(count)))
            continue;
        uint2 q = block_turn(r.frame, r.seed, r.side, uint2(at));
        if (skip_own && all(q == pixel))
            continue;
        FillSample s = r.samples[at.y * count.x + at.x];
        if (!(s.z > 0.0))
            continue;
        float2 d = float2(int2(q) - int2(pixel));
        float d2 = dot(d, d);
        float3 sp = view_position(v, (float2(q) + 0.5) / extent, near / s.z);
        float3 sn = mul((float3x3)v.view_from_world_rotation, oct_decode_snorm16(s.normal));
        float w = agreement(p, n, sp, sn, texel * float(r.side));
        float3 c = unpack_rgb9e5(s.light);
        int k = NEAR - 1;
        if (d2 >= near2[k])
            continue;
        for (; k > 0 && near2[k - 1] > d2; k--)
        {
            near2[k] = near2[k - 1];
            from[k] = from[k - 1];
            f.light[k] = f.light[k - 1];
            f.weight[k] = f.weight[k - 1];
        }
        near2[k] = d2;
        from[k] = int2(q) - int2(pixel);
        f.light[k] = c;
        // Where nothing agrees, as among leaves, the nearest and most alike stand for the rest.
        if ((r.mode & FILL_LEAVES) != 0)
            w = max(w, 1e-2 * sqrt(sqrt(w)) * exp(-d2 / float(r.side * r.side)));
        f.weight[k] = max(w, (r.mode & FILL_LEAVES) != 0 ? 1e-7 : 1e-4);
        found++;
    }
    // The last frame's, from the four pixels around where the surface was.
    float2 motion = r.motion.get<Texture2D<float2>>().Load(int3(pixel, 0));
    float2 was = ((float2(pixel) + 0.5) / extent + motion) * extent - 0.5;
    if (r.before != nullptr && (r.mode & FILL_SPATIAL) == 0 && all(was > -1.0) && all(was < extent))
    {
        int2 corner = int2(floor(was));
        float2 t = was - floor(was);
        // Leaves farther apart than this have light of their own.
        float slack = ((r.mode & FILL_LEAVES) != 0 ? 0.01 : 0.05) * f.z + 2.0 * texel / max(abs(n.z), 0.1);
        float sum = 0.0;
        for (int k = 0; k < 4; k++)
        {
            FillSample s = kept(r, corner + int2(k & 1, k >> 1), f.z, world_n, slack);
            float bilinear = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k >> 1) != 0 ? t.y : 1.0 - t.y);
            recall(f, s, bilinear, sum);
        }
        // Along an edge the jitter shows one surface, then the other: what this one had is beside it.
        if (sum <= 0.01)
        {
            for (int k = 0; k < 16; k++)
                recall(f, kept(r, corner + int2(k & 3, k >> 2) - 1, f.z, world_n, slack), 1.0, sum);
        }
        if (sum > 0.01)
        {
            f.light[NEAR] *= since_last(r) / sum;
            f.past.frames /= sum;
            f.past.spread /= sum;
            f.past.noise /= sum;
            f.weight[NEAR] = 1.0;
        }
    }
    if (f.weight[NEAR] == 0.0)
        f.past.spread = SPREAD;
    f.most = 1e30;
    if ((r.mode & FILL_LIMIT) != 0 && f.weight[NEAR] > 0.0)
        limit(f);
    // Told in logarithms about the mean, so that a change of exposure changes nothing.
    float mean = 0.0;
    float held = 0.0;
    for (int k = 0; k <= NEAR; k++)
    {
        float w = f.weight[k] > 0.0 ? 1.0 : 0.0;
        mean += w * luminance_rec2020(f.light[k]);
        held += w;
    }
    mean = mean / max(held, 1.0) + 1e-6;
    for (int k = 0; k <= NEAR; k++)
    {
        float l = f.weight[k] > 0.0 ? clamp(0.25 * log2((luminance_rec2020(f.light[k]) + 0.03 * mean) / mean), -1.0, 1.0) : -1.0;
        f.x[k] = half(l);
        f.x[NEAR + 1 + k] = half(f.weight[k]);
        if (k < NEAR)
            f.x[2 * NEAR + 2 + k] = half(near2[k] < 1e29 ? 1.0 / (1.0 + near2[k] / float(r.side)) : 0.0);
    }
    if ((r.mode & FILL_GUIDED) != 0)
    {
        bool known = f.weight[NEAR] > 0.0;
        float own = luminance_rec2020(f.light[NEAR]);
        float here = own + 0.03 * mean;
        for (int k = 0; k < NEAR; k++)
        {
            int2 at = int2(floor(was + 0.5)) + from[k];
            float l = 0.0;
            if (known && f.weight[k] > 0.0 && all(at >= 0) && all(at < int2(extent)))
            {
                int index = at.y * int(v.extent.x) + at.x;
                FillSample s = r.before[index];
                uint light = (r.mode & FILL_WIDE) != 0 ? r.shown_before[index] : s.light;
                l = s.z > 0.0 ? clamp(0.5 * log2((since_last(r) * luminance_rec2020(unpack_rgb9e5(light)) + 0.03 * mean) / here), -1.0, 1.0) : 1.0;
            }
            f.x[k] = half((r.mode & FILL_EVEN) != 0 ? abs(l) : l);
        }
        // Told whether its samples are brighter or darker than the last frame, a network would take
        // the one and leave the other, and the light would drift.
        f.x[NEAR] = half(0.0);
    }
    f.x[26] = half(f.past.frames / (f.past.frames + 4.0));
    f.x[27] = half(nr.w);
    f.x[28] = half(luminance_rec2020(r.specular_albedo.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb) / luminance_rec2020(f.albedo));
    f.x[29] = half(saturate(length(motion * extent) * 0.125));
    f.x[30] = half(abs(n.z));
    f.x[31] = half(0.0);
    return f;
}

// How much of a fill each light is before the network's say: how well its surface agrees, and for
// the last frame's more the more frames are behind it. Mixing in as much of the neighbors at every
// frame would blur it on and on.
void priors(FillPixel f, out float w[NEAR + 1])
{
    float age = min(f.past.frames, 32.0);
    for (int k = 0; k <= NEAR; k++)
        w[k] = f.weight[k] * (k == NEAR ? (1.0 + age) * (1.0 + age / 8.0) : 1.0);
}

// The lights' shares: their priors times e to the network's outputs, which can't lift the light of
// a surface that doesn't agree (1e-4) to one's that does.
void shares<let N : int, let O : int>(float prior[N], float z[O], out float w[N])
{
    float sum = 0.0;
    for (int k = 0; k < N; k++)
    {
        w[k] = prior[k] * exp(clamp(z[k], -4.0, 4.0));
        sum += w[k];
    }
    for (int k = 0; k < N; k++)
        w[k] = sum > 0.0 ? w[k] / sum : 0.0;
}

float3 filled<let N : int>(float3 light[N], float w[N])
{
    float3 c = float3(0.0);
    for (int k = 0; k < N; k++)
        c += w[k] * light[k];
    return c;
}

/// The squared error of the filled light against `target`, over the light itself.
public struct FillLoss<let N : int, let O : int> : INetLoss<O>
{
    float3 light[N];
    float prior[N];
    float3 target;
    float most;    // of an error
    public float slopes(float y[O], out float dy[O])
    {
        float w[N];
        shares(prior, y, w);
        float3 p = filled(light, w);
        float mean = 0.0;
        for (int k = 0; k < N; k++)
            mean += luminance_rec2020(light[k]) / float(N);
        // Over the light itself, so that shade counts as much as sunlight in any unit of light. Not
        // over the target: of the lights a pixel may have that would favor the darkest.
        float d = 1.0 / (luminance_rec2020(p) + 0.1 * mean + 1e-6);
        // A rare bright sample would swamp the batch. A clean target needs no more than this, and
        // where a shadow's edge or a speck in it is far brighter than the fill, more would lift all.
        float3 e = clamp((p - target) * d, -most, most);
        for (int k = 0; k < O; k++)
            dy[k] = k < N ? 2.0 * d * w[k] * dot(e, light[k] - p) : 0.0;
        return dot(e, e);
    }
}

/// Adds what a frame of the reference shows at `pixel`. A sample that is not a number counts as none:
/// it would leave the pixel without any light to teach.
public void teach_body(FillRoot r, uint2 pixel)
{
    Taught* t = r.taught + (pixel.y * r.view.extent.x + pixel.x);
    float3 light = r.radiance.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb / pre_exposure(r);
    if (!all(isfinite(light)))
        return;
    t.radiance += light;
    t.frames += 1.0;
}

/// Keeps the frame's paths and guides at `at` of the crop.
public void keep_body(FillRoot r, uint2 at)
{
    ViewConstants* v = r.view;
    if (all(at == 0))
    {
        KeptHead h = {};
        h.pre_exposure = pre_exposure(r);
        h.since_last = since_last(r);
        h.frame = r.frame;
        h.seed = r.seed;
        h.extent = v.extent;
        h.origin = r.crop.xy;
        h.crop = r.crop.zw;
        h.home = r.home;
        h.focal = abs(v.clip_from_view[1][1]);
        float near = v.clip_from_view[2][3];
        h.corner = view_position(v, float2(0.0), near);
        h.across = view_position(v, float2(1.0, 0.0), near) - h.corner;
        h.down = view_position(v, float2(0.0, 1.0), near) - h.corner;
        for (int k = 0; k < 3; k++)
            h.rotation[k] = v.view_from_world_rotation[k].xyz;
        *r.kept = h;
    }
    uint2 pixel = r.crop.xy + at;
    int3 p = int3(pixel, 0);
    float4 c = r.radiance.get<Texture2D<float4>>().Load(p);
    float4 nr = r.normal_roughness.get<Texture2D<float4>>().Load(p);
    float2 motion = r.motion.get<Texture2D<float2>>().Load(p);
    KeptPixel k;
    k.radiance = uint2(f32tof16(c.r) | f32tof16(c.g) << 16, f32tof16(c.b) | f32tof16(c.a) << 16);
    k.diffuse = pack_rgb9e5(r.diffuse_albedo.get<Texture2D<float4>>().Load(p).rgb);
    k.specular = pack_rgb9e5(r.specular_albedo.get<Texture2D<float4>>().Load(p).rgb);
    k.z = view_z(r, pixel);
    k.normal = k.z > 0.0 ? oct_encode_snorm16(normalize(nr.xyz)) : 0;
    k.motion = f32tof16(motion.x) | f32tof16(motion.y) << 16;
    k.roughness = f32tof16(nr.w);
    r.kept_pixels[at.y * r.crop.z + at.x] = k;
}

// A pixel for sample `i` of a step to learn at, and what its light should be. The reference smooths
// edges, so a pixel beside one teaches nothing.
bool lesson(FillRoot r, uint i, out uint2 pixel, out float3 light)
{
    uint2 extent = r.view.extent;
    uint at = pcg(i ^ pcg(r.frame ^ r.seed ^ (r.level + 1) * 0x9E3779B9)) % (extent.x * extent.y);
    pixel = uint2(at % extent.x, at / extent.x);
    Taught t = r.taught[at];
    light = pre_exposure(r) * t.radiance / max(t.frames, 1.0) / albedo_at(r, pixel);
    let normals = r.normal_roughness.get<Texture2D<float4>>();
    float z = view_z(r, pixel);
    float3 n = normalize(normals.Load(int3(pixel, 0)).xyz);
    bool flat = t.frames > 0.0 && z > 0.0 && all(pixel > 0) && all(pixel + 1 < extent);
    for (int k = 0; k < 4 && flat; k++)
    {
        uint2 q = uint2(int2(pixel) + int2((k & 1) * 2 - 1, (k & 2) - 1));
        flat = abs(view_z(r, q) - z) < 0.03 * z && dot(normalize(normals.Load(int3(q, 0)).xyz), n) > 0.95;
    }
    return flat;
}

public void learn_body(FillRoot r, uint i)
{
    if ((r.mode & FILL_TAUGHT) != 0)
    {
        uint2 pixel;
        float3 light;
        if (lesson(r, i, pixel, light))
            learn_at(r, pixel, all(block_turn(r.frame, r.seed, r.side, pixel / r.side) == pixel), light);
        return;
    }
    uint2 count = blocks(r);
    uint at = i * r.stride + pcg(i ^ pcg(r.frame ^ r.seed)) % r.stride;
    if (at >= count.x * count.y)
        return;
    uint2 block = uint2(at % count.x, at / count.x);
    FillSample own = r.samples[at];
    if (!(own.z > 0.0))
        return;
    learn_at(r, block_turn(r.frame, r.seed, r.side, block), true, unpack_rgb9e5(own.light));
}

void learn_at(FillRoot r, uint2 pixel, bool skip_own, float3 light)
{
    FillPixel f = fill_pixel(r, pixel, skip_own);
    float all = 0.0;
    for (int k = 0; k <= NEAR; k++)
        all += f.weight[k];
    if (!(f.z > 0.0) || all == 0.0)
        return;
    float prior[NEAR + 1];
    priors(f, prior);
    FillLoss<NEAR + 1, FILL_O> loss = { f.light, prior, light, (r.mode & FILL_TAUGHT) != 0 ? 2.0 : (r.mode & FILL_GUIDED) != 0 ? 32.0 : 8.0 };
    net_learn<FILL_I, FILL_H, FILL_L, FILL_O, FillLoss<NEAR + 1, FILL_O>>(r.learner, f.x, loss);
}

// What the pixel's own path brought, over its albedo; false where it ran none.
bool own_light(FillRoot r, uint2 pixel, float3 albedo, out float3 light)
{
    float4 c = r.radiance.get<Texture2D<float4>>().Load(int3(pixel, 0));
    light = c.rgb / albedo;
    return c.a == 1.0;
}

void show(FillRoot r, uint2 pixel, float3 light, float3 albedo)
{
    r.radiance_store.store(pixel, float4(quantize_half(apply_hdr_ceiling(light * albedo), 0.5), 1.0));
}

void ask<let I : int, let O : int>(NetGpu* net, half x[I], bool asks, out float z[O])
{
    half y[O] = {};
    if (asks)
        net_eval<I, FILL_H, FILL_L, O>(net, x, y);
    for (int k = 0; k < O; k++)
        z[k] = float(y[k]);
}

public void fill_body(FillRoot r, uint2 pixel)
{
    uint2 count = blocks(r);
    uint2 block = pixel / r.side;
    uint index = pixel.y * r.view.extent.x + pixel.x;
    bool turn = r.samples[block.y * count.x + block.x].z > 0.0 && all(block_turn(r.frame, r.seed, r.side, block) == pixel);
    FillPixel f = fill_pixel(r, pixel, turn);
    float z[FILL_O];
    ask(r.net, f.x, (r.mode & FILL_NETWORK) != 0, z);
    FillSample s = FillSample();
    WidePixel wide = WidePixel();
    if (f.z > 0.0)
    {
        float prior[NEAR + 1];
        float w[NEAR + 1];
        priors(f, prior);
        shares(prior, z, w);
        float3 c = filled(f.light, w);
        float3 own;
        float share = 0.0;
        bool ran = own_light(r, pixel, f.albedo, own);
        if (ran)
        {
            if (luminance_rec2020(own) > f.most)
            {
                own = limited(own, f.most);
                // For `widen`, which takes it out again.
                show(r, pixel, own, f.albedo);
            }
            // Its own sample joins those of its turns before, and at first those of its neighbors.
            float others = 0.0;
            for (int k = 0; k < NEAR; k++)
                others += f.weight[k];
            float turns = f.past.frames / float(r.side * r.side);
            float held = others / (1.0 + turns) + min(turns, 16.0);
            share = dot(c, float3(1.0)) > 0.0 ? 1.0 / (1.0 + held) : 1.0;
            c = lerp(c, own, share);
        }
        float mean = luminance_rec2020(c);
        float2 spread = float2(0.0);
        for (int k = 0; k < NEAR; k++)
        {
            float off = (luminance_rec2020(f.light[k]) - mean) / (mean + 1e-6);
            spread += prior[k] * float2(off * off, 1.0);
        }
        Past past;
        past.frames = f.past.frames + 1.0;
        past.spread = lerp(f.past.spread, spread.y > 0.0 ? spread.x / spread.y : f.past.spread, 1.0 / (2.0 + min(f.past.frames, 30.0)));
        // Of lights that know nothing of each other the noise adds by the squares of their shares.
        past.noise = w[NEAR] * w[NEAR] * f.past.noise;
        for (int k = 0; k < NEAR; k++)
            past.noise += w[k] * w[k] * past.spread;
        past.noise = (1.0 - share) * (1.0 - share) * past.noise + share * share * past.spread;
        s.light = pack_rgb9e5(c);
        s.normal = oct_encode_snorm16(normalize(r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0)).xyz));
        s.z = f.z;
        s.more = pack_past(past);
        wide.light = s.light;
        wide.own = pack_own(share, past.noise);
        if ((r.mode & FILL_WIDE) == 0 && (!ran || (r.mode & FILL_DENOISE) != 0))
            show(r, pixel, c, f.albedo);
    }
    r.after[index] = s;
    if ((r.mode & FILL_WIDE) != 0)
        r.wide[index] = wide;
}

uint pack_own(float share, float noise)
{
    return f32tof16(share) | f32tof16(min(noise, 6e4)) << 16;
}

// The pixels between the taps of `widen`. What a tap holds came from less than this far around it,
// so none of them holds anything of the pixel's own path.
int wide_step(FillRoot r)
{
    return int(2 * r.side) << r.level;
}

// What `widen` mixes at a pixel, its own light last, and what its network is told of it.
struct WideTaps
{
    float z;
    float3 albedo;
    float3 light[WIDE + 1];    // the pixel's without its own path's of this frame
    float prior[WIDE + 1];
    float3 with_own;           // the pixel's with it
    float own;                 // the share of that
    float noise;               // `Past.noise` in it
    half x[WIDE_I];
}

WideTaps wide_taps(FillRoot r, uint2 pixel)
{
    WideTaps t = {};
    ViewConstants* v = r.view;
    int2 extent = int2(v.extent);
    uint index = pixel.y * v.extent.x + pixel.x;
    FillSample s = r.after[index];
    t.z = s.z;
    if (!(s.z > 0.0))
        return t;
    t.albedo = albedo_at(r, pixel);
    WidePixel here = r.wide[index];
    t.with_own = unpack_rgb9e5(here.light);
    t.own = f16tof32(here.own & 0xFFFF);
    t.noise = f16tof32(here.own >> 16);
    float3 fresh;
    own_light(r, pixel, t.albedo, fresh);
    bool others = t.own < 0.9;
    float3 center = t.own > 0.0 && others ? max(t.with_own - t.own * fresh, 0.0) / (1.0 - t.own) : t.with_own;
    t.light[WIDE] = center;
    float frames = unpack_past(s.more).frames;
    t.prior[WIDE] = others ? 4.0 : 0.0;
    float near = v.clip_from_view[2][3];
    float4 nr = r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0));
    float3 n = normalize(mul((float3x3)v.view_from_world_rotation, normalize(nr.xyz)));
    float3 p = view_position(v, (float2(pixel) + 0.5) / float2(extent), near / s.z);
    float texel = 2.0 * s.z / (float(extent.y) * abs(v.clip_from_view[1][1]));
    float2 motion = r.motion.get<Texture2D<float2>>().Load(int3(pixel, 0)) * float2(extent);
    int2 was = int2(floor(float2(pixel) + 0.5 + motion));
    float shown = -1.0;
    if (r.shown_before != nullptr && all(was >= 0) && all(was < extent))
        shown = since_last(r) * luminance_rec2020(unpack_rgb9e5(r.shown_before[was.y * extent.x + was.x]));
    int stride = wide_step(r);
    float sum = luminance_rec2020(center);
    float number = 1.0;
    for (int k = 0; k < WIDE; k++)
    {
        int along = (k & 1) != 0 ? stride : -stride;
        int across = (k & 2) != 0 ? stride : -stride;
        int2 q = int2(pixel) + ((r.level & 1) != 0 ? int2(along, across) : (k & 2) != 0 ? int2(0, along) : int2(along, 0));
        if (any(q < 0) || any(q >= extent))
            continue;
        uint at = uint(q.y * extent.x + q.x);
        FillSample o = r.after[at];
        if (!(o.z > 0.0))
            continue;
        float3 op = view_position(v, (float2(q) + 0.5) / float2(extent), near / o.z);
        float3 on = mul((float3x3)v.view_from_world_rotation, oct_decode_snorm16(o.normal));
        t.prior[k] = max(agreement(p, n, op, on, texel * float(stride)), 1e-5);
        t.light[k] = unpack_rgb9e5(r.wide[at].light);
        sum += luminance_rec2020(t.light[k]);
        number += 1.0;
    }
    float least = 0.03 * sum / number + 1e-6;
    // Of the difference of two lights as noisy as this one.
    float noise = sqrt(2.0 * t.noise) + 0.01;
    float middle = luminance_rec2020(center) + least;
    for (int k = 0; k < WIDE; k++)
    {
        bool has = t.prior[k] > 0.0;
        float light = luminance_rec2020(t.light[k]) + least;
        // What differs by more than the noise is other light, such as a shadow's edge.
        float off = has && others ? abs(light - middle) / (2.0 * noise * middle) : 0.0;
        // Not which of the two is brighter, for the same reason.
        t.x[k] = half(has ? min(abs(0.5 * log2(light / middle)), 1.0) : 0.0);
        t.x[WIDE + k] = half(t.prior[k]);
        t.x[2 * WIDE + k] = half(off / (1.0 + off));
        t.prior[k] *= exp(-min(off, 10.0));
    }
    t.x[12] = half(frames / (frames + 4.0));
    t.x[13] = half(r.level == 1 ? 1.0 : 0.0);
    t.x[14] = half(r.level == 2 ? 1.0 : 0.0);
    t.x[15] = half(nr.w);
    t.x[16] = half(luminance_rec2020(r.specular_albedo.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb) / luminance_rec2020(t.albedo));
    t.x[17] = half(saturate(length(motion) * 0.125));
    t.x[18] = half(abs(n.z));
    t.x[19] = half(shown >= 0.0 ? min(abs(0.5 * log2((shown + least) / middle)), 1.0) : 0.0);
    return t;
}

/// Learns from what a pixel's own path brought how `widen` should mix the others.
public void learn_wide_body(FillRoot r, uint i)
{
    if ((r.mode & FILL_TAUGHT) != 0)
    {
        uint2 pixel;
        float3 light;
        if (lesson(r, i, pixel, light))
            learn_wide_at(r, pixel, light);
        return;
    }
    uint2 count = blocks(r);
    uint at = i * r.stride + pcg(i ^ pcg(r.frame ^ r.seed ^ (r.level + 1) * 0x9E3779B9)) % r.stride;
    if (at >= count.x * count.y)
        return;
    FillSample own = r.samples[at];
    if (!(own.z > 0.0))
        return;
    learn_wide_at(r, block_turn(r.frame, r.seed, r.side, uint2(at % count.x, at / count.x)), unpack_rgb9e5(own.light));
}

void learn_wide_at(FillRoot r, uint2 pixel, float3 light)
{
    WideTaps t = wide_taps(r, pixel);
    if ((r.mode & FILL_TAUGHT) != 0)
        t.light[WIDE] = t.with_own;
    float all = 0.0;
    for (int k = 0; k <= WIDE; k++)
        all += t.prior[k];
    if (!(t.z > 0.0) || all == 0.0)
        return;
    FillLoss<WIDE + 1, WIDE_O> loss = { t.light, t.prior, light, (r.mode & FILL_TAUGHT) != 0 ? 2.0 : 32.0 };
    net_learn<WIDE_I, FILL_H, FILL_L, WIDE_O, FillLoss<WIDE + 1, WIDE_O>>(r.learner, t.x, loss);
}

/// Mixes each pixel's light with that of pixels `wide_step` around it.
public void widen_body(FillRoot r, uint2 pixel)
{
    uint index = pixel.y * r.view.extent.x + pixel.x;
    WideTaps t = wide_taps(r, pixel);
    float z[WIDE_O];
    ask(r.net, t.x, (r.mode & FILL_WIDE_NETWORK) != 0, z);
    WidePixel o = WidePixel();
    if (t.z > 0.0)
    {
        if (t.prior[WIDE] == 0.0)
            t.prior[WIDE] = 1e-5;
        float w[WIDE + 1];
        shares(t.prior, z, w);
        t.light[WIDE] = t.with_own;
        float3 c = filled(t.light, w);
        o.light = pack_rgb9e5(c);
        float mixed = 0.0;
        for (int k = 0; k <= WIDE; k++)
            mixed += w[k] * w[k];
        o.own = pack_own(w[WIDE] * t.own, mixed * t.noise);
        if (r.level + 1 == FILL_LEVELS)
            show(r, pixel, c, t.albedo);
    }
    r.wider[index] = o;
    if (r.level + 1 == FILL_LEVELS)
        r.shown[index] = o.light;
}
