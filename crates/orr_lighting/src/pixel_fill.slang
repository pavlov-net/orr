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
/// Keeps apart the lights of leaves a little farther from each other and of the sides of a relief.
[Host] public static const uint FILL_LEAVES = 256;
/// With `FILL_GUIDED`, the network is told how far apart lights are and not which is brighter: told
/// that, it picks the darker ones, which hide noise, and the picture darkens.
[Host] public static const uint FILL_EVEN = 512;
/// A pixel goes by the samples of its own turns, as soon as it has had some, over its neighbors'.
[Host] public static const uint FILL_OWN = 1024;
/// What samples have beyond a limit goes to all pixels around, in place of glowing at theirs.
[Host] public static const uint FILL_SHARE = 2048;
/// A light is corrected for how its surface was turned before others take it, by how light goes with
/// the normal around it: a carved line keeps its shade.
[Host] public static const uint FILL_SLOPE = 4096;
/// The pixels on a side of a tile, for which `FILL_SHARE` and `FILL_SLOPE` gather what they go by.
[Host] public static const uint FILL_TILE = 16;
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

/// Sums over a tile's samples, a sixteenth less of them with every frame.
public struct TileSums
{
    float number;
    float light;              ///< luminance
    float3 normal;
    float3 squares;           ///< of the normal's x, y and z
    float3 products;          ///< of its x and y, x and z, y and z
    float3 bent;              ///< the normal times luminance
    float3 cut;               ///< light beyond the limit
}

/// What the samples of a tile and the 8 around it say.
public struct TileFit
{
    float4 slope;             ///< light over its mean is `x` plus the normal's product with `yzw`
    float3 cut;               ///< the mean of the light beyond the limit
    float light;              ///< the mean luminance of the rest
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
    float* last;              // luminance the last frame showed at each block's path, less than 0 for none; or null
    float* tuned;             // the constants of `fill_tuned_body`, or null
    NetGpu* net;
    NetLearnGpu* learner;
    uint* shown_before;       // what the last frame showed, as RGB9E5 over albedo, or null
    uint* shown;              // this frame's
    WidePixel* wide;          // what `fill` or the pass of `widen` before left
    WidePixel* wider;         // what this one leaves
    uint* limited;            // a block's sample's light up to its limit, as RGB9E5
    TileSums* tiles;
    TileFit* fits;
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
    uint reserved0;
    uint reserved1;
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
    uint index = block.y * blocks(r).x + block.x;
    r.samples[index] = s;
    if (r.last != nullptr)
    {
        Recalled l = {};
        if (s.z > 0.0)
            l = recall_at(r, pixel, surface_at(r, pixel), LEVEL);
        r.last[index] = l.known ? luminance_rec2020(l.light) : -1.0;
    }
}

// The `TileFit.slope` of light that doesn't go with the normal.
static const float4 LEVEL = float4(1.0, 0.0, 0.0, 0.0);
// How far a sample may be over what is known of its surface, in standard deviations.
static const float BEYOND = 10.0;
// How much brighter one sample may make its own pixel. Where few frames are behind a pixel, or many
// samples are rare and bright, the deviations alone let one leave a spot that takes frames to fade.
static const float LIFT = 0.5;

public uint2 tiles_of(FillRoot r)
{
    return (r.view.extent + FILL_TILE - 1) / FILL_TILE;
}

// How much of the light around falls on a surface with the normal `n`.
float lit(float4 slope, float3 n)
{
    return clamp(slope.x + dot(slope.yzw, n), 1.0 / 3.0, 3.0);
}

/// Limits the samples of a tile by what is known of their surfaces, and adds them to its sums.
public void tile_body(FillRoot r, uint2 tile)
{
    uint2 count = blocks(r);
    uint2 first = tile * (FILL_TILE / r.side);
    uint2 end = min(first + FILL_TILE / r.side, count);
    TileSums t = {};
    if (r.before != nullptr)
    {
        t = r.tiles[tile.y * tiles_of(r).x + tile.x];
        float kept = 15.0 / 16.0;
        float light = kept * since_last(r);
        t.number *= kept;
        t.light *= light;
        t.normal *= kept;
        t.squares *= kept;
        t.products *= kept;
        t.bent *= light;
        t.cut *= light;
    }
    for (uint y = first.y; y < end.y; y++)
    {
        for (uint x = first.x; x < end.x; x++)
        {
            uint index = y * count.x + x;
            FillSample s = r.samples[index];
            r.limited[index] = s.light;
            if (!(s.z > 0.0))
                continue;
            float3 light = unpack_rgb9e5(s.light);
            if ((r.mode & FILL_SHARE) != 0)
            {
                float around = 0.0;
                float number = 0.0;
                for (int k = 0; k < 9; k++)
                {
                    int2 at = int2(int(x), int(y)) + int2(k % 3, k / 3) - 1;
                    if (k == 4 || any(at < 0) || any(at >= int2(count)))
                        continue;
                    FillSample o = r.samples[at.y * int(count.x) + at.x];
                    around += o.z > 0.0 ? luminance_rec2020(unpack_rgb9e5(o.light)) : 0.0;
                    number += o.z > 0.0 ? 1.0 : 0.0;
                }
                uint2 pixel = block_turn(r.frame, r.seed, r.side, uint2(x, y));
                Recalled last = recall_at(r, pixel, surface_at(r, pixel), LEVEL);
                float level = max(luminance_rec2020(last.light), around / max(number, 1.0));
                if (level > 0.0)
                {
                    // As `finish` weighs it, beside neighbors that mostly agree.
                    float turns = last.past.frames / float(r.side * r.side);
                    float share = 1.0 / (1.0 + 6.0 / (1.0 + turns) + min(turns, 16.0));
                    float3 within = limited(light, level * (1.0 + min(BEYOND * sqrt(last.past.spread), LIFT / share)));
                    t.cut += light - within;
                    light = within;
                    r.limited[index] = pack_rgb9e5(light);
                }
            }
            float3 n = oct_decode_snorm16(s.normal);
            float l = luminance_rec2020(light);
            t.number += 1.0;
            t.light += l;
            t.normal += n;
            t.squares += n * n;
            t.products += n.xxy * n.yzz;
            t.bent += l * n;
        }
    }
    r.tiles[tile.y * tiles_of(r).x + tile.x] = t;
}

/// Finds how the light around a tile goes with the normal: the least squares of its samples, held
/// to not at all by as much as a few of them say.
public void fit_body(FillRoot r, uint2 tile)
{
    int2 count = int2(tiles_of(r));
    TileSums t = {};
    for (int k = 0; k < 9; k++)
    {
        int2 at = int2(tile) + int2(k % 3, k / 3) - 1;
        if (any(at < 0) || any(at >= count))
            continue;
        TileSums o = r.tiles[at.y * count.x + at.x];
        t.number += o.number;
        t.light += o.light;
        t.normal += o.normal;
        t.squares += o.squares;
        t.products += o.products;
        t.bent += o.bent;
        t.cut += o.cut;
    }
    TileFit f = { LEVEL, float3(0.0), 0.0 };
    if (t.number > 0.0 && t.light > 0.0)
    {
        float3 n = t.normal / t.number;
        f.light = t.light / t.number;
        f.cut = t.cut / t.number;
        if ((r.mode & FILL_SLOPE) != 0)
        {
            // The normal's covariance, a symmetric matrix, and its inverse by its cofactors.
            float3 d = max(t.squares - t.normal * n, 0.0) + SPREAD;
            float3 o = t.products - t.normal.xxy * n.yzz;
            float3 bent = t.bent / f.light - t.normal;
            float3 c = float3(d.y * d.z - o.z * o.z, o.y * o.z - o.x * d.z, o.x * o.z - o.y * d.y);
            float3 e = float3(d.x * d.z - o.y * o.y, o.x * o.y - d.x * o.z, d.x * d.y - o.x * o.x);
            float whole = d.x * c.x + o.x * c.y + o.y * c.z;
            float3 slope = float3(dot(c, bent), c.y * bent.x + e.x * bent.y + e.y * bent.z, c.z * bent.x + e.y * bent.y + e.z * bent.z) / whole;
            f.slope = float4(1.0 - dot(slope, n), slope);
        }
    }
    r.fits[tile.y * uint(count.x) + tile.x] = f;
}

// Between the middles of the tiles around a pixel.
TileFit fit_at(FillRoot r, uint2 pixel)
{
    TileFit f = { LEVEL, float3(0.0), 0.0 };
    if ((r.mode & (FILL_SHARE | FILL_SLOPE)) == 0)
        return f;
    f.slope = float4(0.0);
    int2 count = int2(tiles_of(r));
    float2 at = (float2(pixel) + 0.5) / float(FILL_TILE) - 0.5;
    int2 corner = int2(floor(at));
    float2 t = at - floor(at);
    for (int k = 0; k < 4; k++)
    {
        int2 tile = clamp(corner + int2(k & 1, k >> 1), int2(0), count - 1);
        float w = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k >> 1) != 0 ? t.y : 1.0 - t.y);
        TileFit o = r.fits[tile.y * count.x + tile.x];
        f.slope += w * o.slope;
        f.cut += w * o.cut;
        f.light += w * o.light;
    }
    return f;
}

// A block's sample's light, for others to take.
float3 light_of(FillRoot r, uint index, FillSample s)
{
    return unpack_rgb9e5((r.mode & FILL_SHARE) != 0 ? r.limited[index] : s.light);
}

// The spread of samples on a surface not seen before, until enough of them tell: a few that are all
// dark say nothing of their noise.
static const float SPREAD = 4.0;

// What a pixel is filled from: `M - 1` neighbors' light and the last frame's.
struct FillPixel<let M : int>
{
    float z;
    float3 albedo;
    float3 light[M];
    float weight[M];          // how well the surfaces agree; 0 for none
    Past past;                // of the last frame's light, the last of `light`
    float most;               // luminance a sample may have
    TileFit around;
}

// A pixel's surface.
struct Surface
{
    float z;                  // 0 for none
    float3 p;                 // in view space, as `n`
    float3 n;
    float3 world_n;
    float roughness;
    float texel;              // m a pixel spans there
}

Surface surface_at(FillRoot r, uint2 pixel)
{
    Surface s = {};
    ViewConstants* v = r.view;
    float2 extent = float2(v.extent);
    s.z = view_z(r, pixel);
    if (!(s.z > 0.0))
        return s;
    float4 nr = r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0));
    s.world_n = normalize(nr.xyz);
    s.n = normalize(mul((float3x3)v.view_from_world_rotation, s.world_n));
    s.p = view_position(v, (float2(pixel) + 0.5) / extent, v.clip_from_view[2][3] / s.z);
    s.roughness = nr.w;
    s.texel = 2.0 * s.z / (extent.y * abs(v.clip_from_view[1][1]));
    return s;
}

// A block's sample at its pixel `q`, with its surface.
Surface surface_of(FillRoot r, FillSample s, uint2 q)
{
    ViewConstants* v = r.view;
    Surface o = {};
    o.z = s.z;
    o.p = view_position(v, (float2(q) + 0.5) / float2(v.extent), v.clip_from_view[2][3] / s.z);
    o.n = mul((float3x3)v.view_from_world_rotation, oct_decode_snorm16(s.normal));
    return o;
}

float agreement(FillRoot r, float3 p, float3 n, float3 q, float3 m, float footprint)
{
    return exp(-abs(dot(n, q - p)) / footprint) * pow(saturate(dot(n, m)), (r.mode & FILL_LEAVES) != 0 ? 64.0 : 16.0);
}

// What the last frame showed at `at`, if it was the surface at `z` with the normal `n`.
FillSample kept(FillRoot r, int2 at, float z, float3 n, float slack)
{
    if (any(at < 0) || any(at >= int2(r.view.extent)))
        return FillSample();
    FillSample s = r.before[at.y * int(r.view.extent.x) + at.x];
    bool same = s.z > 0.0 && abs(s.z - z) < slack && dot(oct_decode_snorm16(s.normal), n) > ((r.mode & FILL_LEAVES) != 0 ? 0.95 : 0.8);
    return same ? s : FillSample();
}

// The last frame's light on a surface.
struct Recalled
{
    float3 light;
    Past past;
    bool known;
}

void recall(inout Recalled f, FillSample s, float4 slope, float w, inout float sum)
{
    if (!(s.z > 0.0))
        return;
    sum += w;
    f.light += w / lit(slope, oct_decode_snorm16(s.normal)) * unpack_rgb9e5(s.light);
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
void limit(inout FillPixel<NEAR + 1> f)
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

float2 motion_at(FillRoot r, uint2 pixel)
{
    return r.motion.get<Texture2D<float2>>().Load(int3(pixel, 0)) * float2(r.view.extent);
}

// The last frame's, from the four pixels around where the surface was, corrected by the `slope` of
// the light there.
Recalled recall_at(FillRoot r, uint2 pixel, Surface here, float4 slope)
{
    Recalled f = {};
    float2 was = float2(pixel) + motion_at(r, pixel);
    if (r.before != nullptr && here.z > 0.0 && (r.mode & FILL_SPATIAL) == 0 && all(was > -1.0) && all(was < float2(r.view.extent)))
    {
        int2 corner = int2(floor(was));
        float2 t = was - floor(was);
        // Leaves farther apart than this have light of their own.
        float slack = ((r.mode & FILL_LEAVES) != 0 ? 0.01 : 0.05) * here.z + 2.0 * here.texel / max(abs(here.n.z), 0.1);
        float sum = 0.0;
        for (int k = 0; k < 4; k++)
        {
            FillSample s = kept(r, corner + int2(k & 1, k >> 1), here.z, here.world_n, slack);
            float bilinear = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k >> 1) != 0 ? t.y : 1.0 - t.y);
            recall(f, s, slope, bilinear, sum);
        }
        // Along an edge the jitter shows one surface, then the other: what this one had is beside it.
        if (sum <= 0.01)
        {
            for (int k = 0; k < 16; k++)
                recall(f, kept(r, corner + int2(k & 3, k >> 2) - 1, here.z, here.world_n, slack), slope, 1.0, sum);
        }
        if (sum > 0.01)
        {
            f.light *= since_last(r) * lit(slope, here.world_n) / sum;
            f.past.frames /= sum;
            f.past.spread /= sum;
            f.past.noise /= sum;
            f.known = true;
        }
    }
    if (!f.known)
        f.past.spread = SPREAD;
    return f;
}

// Also what the network is told of it. The nearest neighbors come first.
FillPixel<NEAR + 1> fill_pixel(FillRoot r, uint2 pixel, bool skip_own, out half x[FILL_I])
{
    FillPixel<NEAR + 1> f = {};
    x = {};
    ViewConstants* v = r.view;
    float2 extent = float2(v.extent);
    Surface here = surface_at(r, pixel);
    f.z = here.z;
    if (!(f.z > 0.0))
        return f;
    f.albedo = albedo_at(r, pixel);
    f.around = fit_at(r, pixel);
    float facing = lit(f.around.slope, here.world_n);
    uint2 count = blocks(r);
    int2 block = int2(pixel / r.side);
    // By insertion.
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
        Surface there = surface_of(r, s, q);
        float w = agreement(r, here.p, here.n, there.p, there.n, here.texel * float(r.side));
        float3 c = facing / lit(f.around.slope, oct_decode_snorm16(s.normal)) * light_of(r, at.y * count.x + at.x, s);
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
            w = max(w, 1e-2 * pow(w, 1.0 / 16.0) * exp(-d2 / float(r.side * r.side)));
        f.weight[k] = max(w, (r.mode & FILL_LEAVES) != 0 ? 1e-7 : 1e-4);
        found++;
    }
    Recalled last = recall_at(r, pixel, here, f.around.slope);
    f.light[NEAR] = last.light;
    f.weight[NEAR] = last.known ? 1.0 : 0.0;
    f.past = last.past;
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
        x[k] = half(l);
        x[NEAR + 1 + k] = half(f.weight[k]);
        if (k < NEAR)
            x[2 * NEAR + 2 + k] = half(near2[k] < 1e29 ? 1.0 / (1.0 + near2[k] / float(r.side)) : 0.0);
    }
    float2 motion = motion_at(r, pixel);
    if ((r.mode & FILL_GUIDED) != 0)
    {
        float2 was = float2(pixel) + motion;
        bool known = f.weight[NEAR] > 0.0;
        float own = luminance_rec2020(f.light[NEAR]);
        float middle = own + 0.03 * mean;
        for (int k = 0; k < NEAR; k++)
        {
            int2 at = int2(floor(was + 0.5)) + from[k];
            float l = 0.0;
            if (known && f.weight[k] > 0.0 && all(at >= 0) && all(at < int2(extent)))
            {
                int index = at.y * int(v.extent.x) + at.x;
                FillSample s = r.before[index];
                uint light = (r.mode & FILL_WIDE) != 0 ? r.shown_before[index] : s.light;
                l = s.z > 0.0 ? clamp(0.5 * log2((since_last(r) * luminance_rec2020(unpack_rgb9e5(light)) + 0.03 * mean) / middle), -1.0, 1.0) : 1.0;
            }
            x[k] = half((r.mode & FILL_EVEN) != 0 ? abs(l) : l);
        }
        // Told whether its samples are brighter or darker than the last frame, a network would take
        // the one and leave the other, and the light would drift.
        x[NEAR] = half(0.0);
    }
    x[26] = half(f.past.frames / (f.past.frames + 4.0));
    x[27] = half(here.roughness);
    x[28] = half(specular_share(r, pixel));
    x[29] = half(saturate(length(motion) * 0.125));
    x[30] = half(abs(here.n.z));
    x[31] = half(0.0);
    return f;
}

// How much of a fill each light is before the network's say: how well its surface agrees, and for
// the last frame's more the more frames are behind it. Mixing in as much of the neighbors at every
// frame would blur it on and on.
void priors<let M : int>(FillRoot r, FillPixel<M> f, out float w[M])
{
    float age = min(f.past.frames, 32.0);
    // What a pixel has that its neighbors don't, such as a carved line, stays only as far as its own
    // samples outweigh theirs.
    float turns = (r.mode & FILL_OWN) != 0 ? min(f.past.frames / float(r.side * r.side), 8.0) : 0.0;
    for (int k = 0; k < M; k++)
        w[k] = f.weight[k] * (k == M - 1 ? (1.0 + age) * (1.0 + age / 8.0) * (1.0 + 0.5 * turns * turns) : 1.0);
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
    half x[FILL_I];
    FillPixel<NEAR + 1> f = fill_pixel(r, pixel, skip_own, x);
    float all = 0.0;
    for (int k = 0; k <= NEAR; k++)
        all += f.weight[k];
    if (!(f.z > 0.0) || all == 0.0)
        return;
    float prior[NEAR + 1];
    priors(r, f, prior);
    FillLoss<NEAR + 1, FILL_O> loss = { f.light, prior, light, (r.mode & FILL_TAUGHT) != 0 ? 2.0 : (r.mode & FILL_GUIDED) != 0 ? 32.0 : 8.0 };
    net_learn<FILL_I, FILL_H, FILL_L, FILL_O, FillLoss<NEAR + 1, FILL_O>>(r.learner, x, loss);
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

void ask<let I : int, let H : int, let L : int, let O : int>(NetGpu* net, half x[I], bool asks, out float z[O])
{
    half y[O] = {};
    if (asks)
        net_eval<I, H, L, O>(net, x, y);
    for (int k = 0; k < O; k++)
        z[k] = float(y[k]);
}

public void fill_body<let H : int, let L : int>(FillRoot r, uint2 pixel)
{
    half x[FILL_I];
    FillPixel<NEAR + 1> f = fill_pixel(r, pixel, is_turn(r, pixel), x);
    float z[FILL_O];
    ask<FILL_I, H, L, FILL_O>(r.net, x, (r.mode & FILL_NETWORK) != 0, z);
    finish(r, pixel, f, z);
}

/// Fixed weights whose constants (`FillRoot.tuned`) were fit outside a frame, in place of a network.
public void fill_tuned_body(FillRoot r, uint2 pixel)
{
    half x[FILL_I];
    FillPixel<NEAR + 1> f = fill_pixel(r, pixel, is_turn(r, pixel), x);
    float z[NEAR + 1];
    float apart = 0.0;
    for (int k = 0; k < NEAR; k++)
    {
        z[k] = r.tuned[0] * log2(max(float(x[NEAR + 1 + k]), 1e-4)) + r.tuned[1] * float(x[2 * NEAR + 2 + k]) + r.tuned[2] * abs(float(x[k]));
        apart += abs(float(x[k])) / float(NEAR);
    }
    z[NEAR] = r.tuned[3] + r.tuned[4] * float(x[26]) + r.tuned[5] * float(x[27]) + r.tuned[6] * float(x[28]) + r.tuned[7] * float(x[29]) + r.tuned[8] * apart;
    finish(r, pixel, f, z);
}

// How far apart two lights are, not which is brighter.
half apart(float a, float b, float level, float scale)
{
    return half(min(abs(log2((a + level) / (b + level))) * scale, 1.0));
}

/// Fills all `S` x `S` pixels of a block by one call of a network, from the traced pixels of the
/// `A` x `A` blocks around it, one fewer than `M`.
public void fill_block_body<let S : int, let A : int, let M : int, let I : int, let H : int, let L : int, let O : int>(FillRoot r, uint2 block)
{
    static const int N = M - 1;
    uint2 count = blocks(r);
    uint2 extent = r.view.extent;
    // The traced pixels around.
    FillSample from[M];
    Surface there[M];
    uint2 q[M];
    float brought[M];
    float last[M];            // luminance of what the last frame showed there, less than 0 for none
    bool inside = all(block < count);
    bool has = inside && r.samples[block.y * count.x + block.x].z > 0.0;
    for (int b = 0; b < N; b++)
    {
        int2 at = int2(block) + int2(b % A, b / A) - A / 2;
        from[b] = FillSample();
        there[b] = {};
        q[b] = uint2(0xFFFFFFFF);
        brought[b] = 0.0;
        last[b] = -1.0;
        if (!inside || any(at < 0) || any(at >= int2(count)))
            continue;
        uint index = uint(at.y) * count.x + uint(at.x);
        from[b] = r.samples[index];
        if (!(from[b].z > 0.0))
            continue;
        q[b] = block_turn(r.frame, r.seed, r.side, uint2(at));
        there[b] = surface_of(r, from[b], q[b]);
        brought[b] = luminance_rec2020(unpack_rgb9e5(from[b].light));
        last[b] = r.last[index];
    }
    static const int OWN = N / 2;
    float total = 0.0;
    float number = 0.0;
    bool had = has && last[OWN] >= 0.0;
    for (int b = 0; b < N && has; b++)
    {
        if (!(from[b].z > 0.0))
            continue;
        bool both = had && last[b] >= 0.0;
        total += brought[b] + (both ? last[b] : 0.0);
        number += both ? 2.0 : 1.0;
    }
    float level = 0.03 * total / max(number, 1.0) + 1e-6;
    // The block's own pixels.
    Surface here[S * S];
    Recalled held[S * S];
    float footprint = 2.0 * float(S) * 2.0 * there[OWN].z / (float(extent.y) * abs(r.view.clip_from_view[1][1]));
    half x[I] = {};
    for (int i = 0; i < S * S; i++)
    {
        uint2 pixel = block * S + uint2(i % S, i / S);
        here[i] = {};
        if (inside && all(pixel < extent))
            here[i] = surface_at(r, pixel);
        held[i] = recall_at(r, pixel, here[i], LEVEL);
        bool known = held[i].known;
        float frames = known ? held[i].past.frames : 0.0;
        static const int AT = 4 * N + 6;
        x[AT + i] = half(has && here[i].z > 0.0 ? agreement(r, there[OWN].p, there[OWN].n, here[i].p, here[i].n, footprint) : 0.0);
        x[AT + S * S + i] = half(known ? 1.0 : 0.0);
        x[AT + 2 * S * S + i] = half(frames / (frames + 4.0));
        x[AT + 3 * S * S + i] = known && had ? apart(luminance_rec2020(held[i].light), last[OWN], level, 0.5) : half(0.0);
        if (has && all(pixel == q[OWN]))
        {
            x[4 * N] = half(had ? 1.0 : 0.0);
            x[4 * N + 1] = half(frames / (frames + 4.0));
            x[4 * N + 2] = half(here[i].roughness);
            x[4 * N + 3] = half(specular_share(r, pixel));
            x[4 * N + 4] = half(abs(here[i].n.z));
            x[4 * N + 5] = half(saturate(0.1 * log2(held[i].past.spread + 1e-6) + 0.5));
        }
    }
    for (int b = 0; b < N; b++)
    {
        if (!has || !(from[b].z > 0.0))
            continue;
        x[b] = half(1.0);
        x[N + b] = half(agreement(r, there[OWN].p, there[OWN].n, there[b].p, there[b].n, footprint));
        x[2 * N + b] = apart(brought[b], brought[OWN], level, 0.25);
        x[3 * N + b] = had && last[b] >= 0.0 ? apart(last[b], last[OWN], level, 0.5) : half(0.0);
    }
    float z[O];
    ask<I, H, L, O>(r.net, x, (r.mode & FILL_NETWORK) != 0, z);
    for (int i = 0; i < S * S; i++)
    {
        uint2 pixel = block * S + uint2(i % S, i / S);
        if (!inside || any(pixel >= extent))
            continue;
        FillPixel<M> f = {};
        f.z = here[i].z;
        f.most = 1e30;
        float share[M];
        for (int b = 0; b < M; b++)
            share[b] = z[i * M + b];
        if (f.z > 0.0)
        {
            f.albedo = albedo_at(r, pixel);
            for (int b = 0; b < N; b++)
            {
                if (!(from[b].z > 0.0) || all(q[b] == pixel))
                    continue;
                f.light[b] = unpack_rgb9e5(from[b].light);
                f.weight[b] = max(agreement(r, here[i].p, here[i].n, there[b].p, there[b].n, here[i].texel * float(S)), 1e-4);
            }
            f.light[M - 1] = held[i].light;
            f.weight[M - 1] = held[i].known ? 1.0 : 0.0;
            f.past = held[i].past;
        }
        finish(r, pixel, f, share);
    }
}

// Whether the pixel ran its block's path, and it brought something.
bool is_turn(FillRoot r, uint2 pixel)
{
    uint2 block = pixel / r.side;
    return r.samples[block.y * blocks(r).x + block.x].z > 0.0 && all(block_turn(r.frame, r.seed, r.side, block) == pixel);
}

float specular_share(FillRoot r, uint2 pixel)
{
    return luminance_rec2020(r.specular_albedo.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb) / luminance_rec2020(albedo_at(r, pixel));
}

// Shows and keeps the pixel's light, its neighbors' weighed by what a network said, `z`.
void finish<let M : int, let O : int>(FillRoot r, uint2 pixel, FillPixel<M> f, float z[O])
{
    uint index = pixel.y * r.view.extent.x + pixel.x;
    FillSample s = FillSample();
    WidePixel wide = WidePixel();
    if (f.z > 0.0)
    {
        float prior[M];
        float w[M];
        priors(r, f, prior);
        shares(prior, z, w);
        float3 c = filled(f.light, w);
        float3 own;
        float share = 0.0;
        bool ran = own_light(r, pixel, f.albedo, own);
        if (ran)
        {
            uint2 block = pixel / r.side;
            if ((r.mode & FILL_SHARE) != 0 && is_turn(r, pixel))
                own = unpack_rgb9e5(r.limited[block.y * blocks(r).x + block.x]);
            if (luminance_rec2020(own) > f.most)
            {
                own = limited(own, f.most);
                // For `widen`, which takes it out again.
                show(r, pixel, own, f.albedo);
            }
            // Its own sample joins those of its turns before, and at first those of its neighbors.
            float others = 0.0;
            for (int k = 0; k < M - 1; k++)
                others += f.weight[k];
            float turns = f.past.frames / float(r.side * r.side);
            float held = (r.mode & FILL_OWN) != 0 ? others / (1.0 + turns * turns) + min(turns, 6.0) : others / (1.0 + turns) + min(turns, 16.0);
            share = dot(c, float3(1.0)) > 0.0 ? 1.0 / (1.0 + held) : 1.0;
            c = lerp(c, own, share);
        }
        float mean = luminance_rec2020(c);
        float2 spread = float2(0.0);
        for (int k = 0; k < M - 1; k++)
        {
            float off = (luminance_rec2020(f.light[k]) - mean) / (mean + 1e-6);
            spread += prior[k] * float2(off * off, 1.0);
        }
        Past past;
        past.frames = f.past.frames + 1.0;
        past.spread = lerp(f.past.spread, spread.y > 0.0 ? spread.x / spread.y : f.past.spread, 1.0 / (2.0 + min(f.past.frames, 30.0)));
        // Of lights that know nothing of each other the noise adds by the squares of their shares.
        past.noise = w[M - 1] * w[M - 1] * f.past.noise;
        for (int k = 0; k < M - 1; k++)
            past.noise += w[k] * w[k] * past.spread;
        past.noise = (1.0 - share) * (1.0 - share) * past.noise + share * share * past.spread;
        s.light = pack_rgb9e5(c);
        s.normal = oct_encode_snorm16(normalize(r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0)).xyz));
        s.z = f.z;
        s.more = pack_past(past);
        wide.light = s.light;
        wide.own = pack_own(share, past.noise);
        if ((r.mode & FILL_WIDE) == 0 && (!ran || (r.mode & (FILL_DENOISE | FILL_SHARE)) != 0))
        {
            float3 shown = ran && (r.mode & FILL_DENOISE) == 0 ? own : c;
            // By as much as the light there is of that around: a shadow gets little.
            if ((r.mode & FILL_SHARE) != 0 && f.around.light > 0.0)
                shown += f.around.cut * min(luminance_rec2020(c) / f.around.light, 4.0);
            show(r, pixel, shown, f.albedo);
        }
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
        t.prior[k] = max(agreement(r, p, n, op, on, texel * float(stride)), 1e-5);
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
    ask<WIDE_I, FILL_H, FILL_L, WIDE_O>(r.net, t.x, (r.mode & FILL_WIDE_NETWORK) != 0, z);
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
