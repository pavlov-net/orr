// Experiment: a denoiser whose one exposure value sets where its curve bends gets a value per region.
// MetalFX averages under that curve, so noisy light comes out darker the further up the curve it
// lies: a low exposure keeps smooth surfaces clean and bright, and flattens leaves far away. `detail`
// finds how much of each tile is fine geometry, by the normals the denoiser reads, or moves fast,
// `spread` turns it into a factor per tile, blended with those around it, and `scale` multiplies an
// image by it, or divides by it.
//
// The denoiser's history holds light that earlier factors multiplied. A tile's factor so follows what
// it shows and changes slowly, and the denoised image is divided by what the history held of it.
#include "orr_root.h"
import orr_shaders.abi;

struct Root
{
    uint4 sizes;               // of the image to scale, then of the normals
    float* detail;             // per tile, rows of `columns`: the share of its pixels on fine geometry
    // Per tile, log2 of what its light is multiplied by, and of what the denoiser's history holds of
    // that; now and in the last frame.
    float2* factors;
    float2* last;
    uint columns;              // tiles across and down
    uint rows;
    TextureIndex normals;      // world-space normals, at the traced image's size
    RWImage2D<float4> image;
    float least;               // log2 of the factor of a tile with no fine geometry
    uint step;                 // SCALE, UNSCALE or RESTORE
    TextureIndex motion;       // previous UV minus current UV, at the traced image's size
    uint reset;                // nonzero where nothing of the last frame counts
    float follow;              // how much of the way to its new factor a tile goes in a frame
    float held;                // how much of a frame the denoiser's history takes on
    float fast;                // pixels a frame from which a pixel counts as fine geometry
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

static const uint TILE = 16;

// `Root.step`: multiply by the factor, divide by it, or divide by what the history held of it.
static const uint SCALE = 0;
static const uint UNSCALE = 1;

// The cosine between neighbors' normals below which they are fine geometry, and the shares of such
// pixels from which a tile counts as detailed, and wholly so.
static const float BENT = 0.8;
static const float SOME = 0.1;
static const float MOST = 0.4;

[shader("compute")]
[numthreads(4, 4, 1)]
void detail(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.columns || id.y >= root.rows)
        return;
    Texture2D<float4> normals = root.normals.get<Texture2D<float4>>();
    Texture2D<float2> motion = root.motion.get<Texture2D<float2>>();
    int2 last = int2(root.sizes.zw) - 1;
    float bent = 0.0;
    float seen = 0.0;
    for (uint y = 0; y < TILE; y += 2)
    {
        for (uint x = 0; x < TILE; x += 2)
        {
            int2 p = int2(id.xy * TILE + uint2(x, y));
            if (any(p > last))
                continue;
            float3 n = normals.Load(int3(p, 0)).xyz;
            float3 a = normals.Load(int3(min(p + int2(1, 0), last), 0)).xyz;
            float3 b = normals.Load(int3(min(p + int2(0, 1), last), 0)).xyz;
            // The sky's are 0, and so is their product with a leaf's before it.
            float same = dot(n, n) == 0.0 && dot(a, a) == 0.0 && dot(b, b) == 0.0 ? 1.0 : min(dot(n, a), dot(n, b));
            float speed = length(motion.Load(int3(p, 0)) * float2(root.sizes.zw));
            bent += same < BENT || speed > root.fast ? 1.0 : 0.0;
            seen += 1.0;
        }
    }
    root.detail[id.y * root.columns + id.x] = bent / max(seen, 1.0);
}

// The factors `of` at `uv`, blended between the tiles around it.
float2 blended(float2* of, float2 uv)
{
    float2 at = uv * float2(root.sizes.zw) / float(TILE) - 0.5;
    float2 base = floor(at);
    float2 f = at - base;
    int2 end = int2(root.columns, root.rows) - 1;
    uint2 a = uint2(clamp(int2(base), int2(0), end));
    uint2 b = uint2(clamp(int2(base) + 1, int2(0), end));
    return lerp(lerp(of[a.y * root.columns + a.x], of[a.y * root.columns + b.x], f.x),
                lerp(of[b.y * root.columns + a.x], of[b.y * root.columns + b.x], f.x), f.y);
}

[shader("compute")]
[numthreads(4, 4, 1)]
void spread(uint3 id: SV_DispatchThreadID)
{
    if (id.x >= root.columns || id.y >= root.rows)
        return;
    float sum = 0.0;
    float weights = 0.0;
    for (int y = -1; y <= 1; y++)
    {
        for (int x = -1; x <= 1; x++)
        {
            int2 t = clamp(int2(id.xy) + int2(x, y), int2(0), int2(root.columns, root.rows) - 1);
            float w = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
            sum += w * smoothstep(SOME, MOST, root.detail[uint(t.y) * root.columns + uint(t.x)]);
            weights += w;
        }
    }
    float now = root.least * (1.0 - sum / weights);

    // The place the tile's center shows was in another tile of the last frame.
    int2 center = min(int2(id.xy * TILE + TILE / 2), int2(root.sizes.zw) - 1);
    float2 previous = (float2(center) + 0.5) / float2(root.sizes.zw) + root.motion.get<Texture2D<float2>>().Load(int3(center, 0));
    float2 factor = float2(now);
    if (root.reset == 0 && all(previous >= 0.0) && all(previous < 1.0))
    {
        float2 was = blended(root.last, previous);
        factor.x = lerp(was.x, now, root.follow);
        factor.y = lerp(was.y, factor.x, root.held);
    }
    root.factors[id.y * root.columns + id.x] = factor;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void scale(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.sizes.xy))
        return;
    float2 factor = blended(root.factors, (float2(id.xy) + 0.5) / float2(root.sizes.xy));
    float k = root.step == SCALE ? factor.x : root.step == UNSCALE ? -factor.x : -factor.y;
    RWTexture2D<float4> image = root.image.get();
    float4 c = image[id.xy];
    image[id.xy] = float4(c.rgb * exp2(k), c.a);
}

// Replaces the image by the mean of a still camera's frames, kept in `factors` as two float2 a pixel:
// `least` is the weight of this frame.
[shader("compute")]
[numthreads(8, 8, 1)]
void mean(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.sizes.xy))
        return;
    RWTexture2D<float4> image = root.image.get();
    float4 c = image[id.xy];
    uint at = 2 * (id.y * root.sizes.x + id.x);
    if (root.reset == 0)
        c = lerp(float4(root.factors[at], root.factors[at + 1]), c, root.least);
    root.factors[at] = c.xy;
    root.factors[at + 1] = c.zw;
    image[id.xy] = c;
}
