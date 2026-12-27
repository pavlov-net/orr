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

// The neighbors of a filled pixel.
static const int NEAR = 8;
[Host] public static const int FILL_I = 32;
[Host] public static const int FILL_H = 32;
[Host] public static const int FILL_L = 2;
[Host] public static const int FILL_O = 12;

/// What a block's path brought, or what a pixel showed.
public struct FillSample
{
    uint light;      ///< RGB9E5, over the surface's albedo
    uint more;       ///< of a block, a bit for each pixel that ran a path; of a pixel, its frames as float bits
    uint normal;     ///< octahedral snorm16
    float z;         ///< m along the view axis; 0 for none
}

public struct FillRoot
{
    ViewConstants* view;
    FillSample* samples;      // a block each
    FillSample* before;       // the last frame's pixels, or null
    FillSample* after;        // this frame's
    NetGpu* net;
    NetLearnGpu* learner;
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

// What a pixel is filled from, sorted by distance, and what the network is told of it.
public struct FillPixel
{
    float z;
    float3 albedo;
    float3 light[NEAR + 1];
    float weight[NEAR + 1];   // how well the surfaces agree; 0 for none
    float frames;             // behind the last frame's light, the last of `light`
    half x[FILL_I];
}

float agreement(float3 p, float3 n, float3 q, float3 m, float footprint)
{
    return exp(-abs(dot(n, q - p)) / footprint) * pow(saturate(dot(n, m)), 16.0);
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
        f.weight[k] = max(w, 1e-4);
        found++;
    }
    // The last frame's, from the four pixels around where the surface was.
    float2 motion = r.motion.get<Texture2D<float2>>().Load(int3(pixel, 0));
    float2 was = ((float2(pixel) + 0.5) / extent + motion) * extent - 0.5;
    if (r.before != nullptr && (r.mode & FILL_SPATIAL) == 0 && all(was > -1.0) && all(was < extent))
    {
        int2 corner = int2(floor(was));
        float2 t = was - floor(was);
        float sum = 0.0;
        for (int k = 0; k < 4; k++)
        {
            int2 at = corner + int2(k & 1, k >> 1);
            if (any(at < 0) || any(at >= int2(extent)))
                continue;
            FillSample s = r.before[at.y * int(v.extent.x) + at.x];
            float bilinear = ((k & 1) != 0 ? t.x : 1.0 - t.x) * ((k >> 1) != 0 ? t.y : 1.0 - t.y);
            bool same = s.z > 0.0 && abs(s.z - f.z) < 0.05 * f.z + 2.0 * texel / max(abs(n.z), 0.1) && dot(oct_decode_snorm16(s.normal), world_n) > 0.8;
            if (!same)
                continue;
            sum += bilinear;
            f.light[NEAR] += bilinear * unpack_rgb9e5(s.light);
            f.frames += bilinear * asfloat(s.more);
        }
        if (sum > 0.01)
        {
            f.light[NEAR] /= sum;
            f.frames /= sum;
            f.weight[NEAR] = 1.0;
        }
    }
    // Told in logarithms about the mean, so that a change of exposure changes nothing.
    float mean = 0.0;
    float held = 0.0;
    for (int k = 0; k <= NEAR; k++)
    {
        float w = f.weight[k] > 0.0 ? 1.0 : 0.0;
        mean += w * luminance_rec2020(f.light[k]);
        held += w;
    }
    mean = mean / max(held, 1.0) + 1e-3;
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
                FillSample s = r.before[at.y * int(v.extent.x) + at.x];
                l = s.z > 0.0 ? clamp(0.5 * log2((luminance_rec2020(unpack_rgb9e5(s.light)) + 0.03 * mean) / here), -1.0, 1.0) : 1.0;
            }
            f.x[k] = half(l);
        }
        float around = (mean - 1e-3) * held - (known ? own : 0.0);
        around /= max(held - (known ? 1.0 : 0.0), 1.0);
        f.x[NEAR] = half(known ? clamp(0.25 * log2((around + 0.03 * mean) / here), -1.0, 1.0) : 0.0);
    }
    f.x[26] = half(f.frames / (f.frames + 4.0));
    f.x[27] = half(nr.w);
    f.x[28] = half(luminance_rec2020(r.specular_albedo.get<Texture2D<float4>>().Load(int3(pixel, 0)).rgb) / luminance_rec2020(f.albedo));
    f.x[29] = half(saturate(length(motion * extent) * 0.125));
    f.x[30] = half(abs(n.z));
    f.x[31] = half(0.0);
    return f;
}

// The shares of the pixel's lights: how well each agrees, the last frame's as many as the frames
// behind it, times e to the network's outputs.
void shares(FillPixel f, float z[FILL_O], out float w[NEAR + 1])
{
    float sum = 0.0;
    for (int k = 0; k <= NEAR; k++)
    {
        w[k] = f.weight[k] * (k == NEAR ? 1.0 + min(f.frames, 32.0) : 1.0) * exp(clamp(z[k], -8.0, 8.0));
        sum += w[k];
    }
    for (int k = 0; k <= NEAR; k++)
        w[k] = sum > 0.0 ? w[k] / sum : 0.0;
}

float3 filled(FillPixel f, float w[NEAR + 1])
{
    float3 c = float3(0.0);
    for (int k = 0; k <= NEAR; k++)
        c += w[k] * f.light[k];
    return c;
}

/// The squared error of the filled light against `target`, over the light itself.
public struct FillLoss : INetLoss<FILL_O>
{
    FillPixel f;
    float3 target;
    float most;    // of an error
    public float slopes(float y[FILL_O], out float dy[FILL_O])
    {
        float w[NEAR + 1];
        shares(f, y, w);
        float3 p = filled(f, w);
        float d = 1.0 / (luminance_rec2020(p) + 0.01);
        // A rare bright sample would swamp the batch.
        float3 e = clamp((p - target) * d, -most, most);
        for (int k = 0; k < FILL_O; k++)
            dy[k] = k <= NEAR ? 2.0 * d * w[k] * dot(e, f.light[k] - p) : 0.0;
        return dot(e, e);
    }
}

public void learn_body(FillRoot r, uint i)
{
    uint2 count = blocks(r);
    uint at = i * r.stride + pcg(i ^ pcg(r.frame ^ r.seed)) % r.stride;
    if (at >= count.x * count.y)
        return;
    uint2 block = uint2(at % count.x, at / count.x);
    FillSample own = r.samples[at];
    if (!(own.z > 0.0))
        return;
    FillPixel f = fill_pixel(r, block_turn(r.frame, r.seed, r.side, block), true);
    float all = 0.0;
    for (int k = 0; k <= NEAR; k++)
        all += f.weight[k];
    if (!(f.z > 0.0) || all == 0.0)
        return;
    FillLoss loss = { f, unpack_rgb9e5(own.light), (r.mode & FILL_GUIDED) != 0 ? 32.0 : 8.0 };
    net_learn<FILL_I, FILL_H, FILL_L, FILL_O, FillLoss>(r.learner, f.x, loss);
}

public void fill_body(FillRoot r, uint2 pixel)
{
    uint2 count = blocks(r);
    uint2 block = pixel / r.side;
    FillSample own = r.samples[block.y * count.x + block.x];
    uint2 in_block = pixel - block * r.side;
    bool ran = (own.more >> (in_block.y * r.side + in_block.x) & 1) != 0;
    bool turn = own.z > 0.0 && all(block_turn(r.frame, r.seed, r.side, block) == pixel);
    FillPixel f = fill_pixel(r, pixel, turn);
    half y[FILL_O] = {};
    float z[FILL_O];
    if ((r.mode & FILL_NETWORK) != 0)
        net_eval<FILL_I, FILL_H, FILL_L, FILL_O>(r.net, f.x, y);
    for (int k = 0; k < FILL_O; k++)
        z[k] = (r.mode & FILL_NETWORK) != 0 ? float(y[k]) : 0.0;
    FillSample s = FillSample();
    if (f.z > 0.0)
    {
        float w[NEAR + 1];
        shares(f, z, w);
        float3 c = filled(f, w);
        float frames = f.frames;
        if (turn)
        {
            // Its own sample joins what the others say of it, as one of their number.
            float have = 8.0 + min(f.frames, 24.0);
            c = lerp(c, unpack_rgb9e5(own.light), dot(c, float3(1.0)) > 0.0 ? 1.0 / have : 1.0);
        }
        s.light = pack_rgb9e5(c);
        s.normal = oct_encode_snorm16(normalize(r.normal_roughness.get<Texture2D<float4>>().Load(int3(pixel, 0)).xyz));
        s.z = f.z;
        s.more = asuint(min(frames + 1.0, 64.0));
        if (!ran || (turn && (r.mode & FILL_DENOISE) != 0))
            r.radiance_store.store(pixel, float4(quantize_half(apply_hdr_ceiling(c * f.albedo), 0.5), 1.0));
    }
    r.after[pixel.y * r.view.extent.x + pixel.x] = s;
}
