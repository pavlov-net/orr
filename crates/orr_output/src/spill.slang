// Experiment: hands what a pixel has over its neighbors to them before a denoiser reads the image. MetalFX
// counts a rare bright pixel for less than its light, so a picture of rare bright pixels comes out dark;
// the same light spread over the surface around it keeps its brightness. `take` finds how much of each
// pixel is over `most` times the mean of those around it on the same surface, and `give` adds up what
// the pixels around each one hand out. What a pixel hands out adds up to what it had: weights are the
// same both ways, and light moves without the albedo it met.
#include "orr_root.h"
import orr_shaders.abi;
import orr_color.luminance;

struct Root
{
    uint4 size;                // across and down, then nothing
    float4* taken;             // per pixel: the light each neighbor gets, by its weight, and the share kept
    RWImage2D<float4> image;   // pre-exposed radiance
    TextureIndex diffuse;
    TextureIndex specular;
    TextureIndex normals;      // world-space normals, linear roughness in alpha
    TextureIndex depth;        // reverse-Z device depth, infinitely far at 0
    int radius;                // pixels
    float most;
    float over;                // pre-exposed luminance a pixel keeps over the mean at most, 0 for any
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

// Added to the albedo that light is divided by.
static const float LEAST_ALBEDO = 0.02;

struct Place
{
    float4 normal;
    float depth;
}

Place place(int2 p)
{
    Place a;
    a.normal = root.normals.get<Texture2D<float4>>().Load(int3(p, 0));
    a.depth = root.depth.get<Texture2D<float>>().Load(int3(p, 0));
    return a;
}

float3 albedo(int2 p)
{
    return root.diffuse.get<Texture2D<float4>>().Load(int3(p, 0)).rgb + root.specular.get<Texture2D<float4>>().Load(int3(p, 0)).rgb + LEAST_ALBEDO;
}

// Whether light of one moves to the other: the same both ways. The sky keeps its own.
bool alike(Place a, Place b)
{
    return min(a.depth, b.depth) > 0.0 && abs(a.depth - b.depth) < 0.1 * max(a.depth, b.depth)
        && dot(a.normal.xyz, b.normal.xyz) > 0.9 && abs(a.normal.w - b.normal.w) < 0.1;
}

bool inside(int2 p)
{
    return all(p >= 0) && all(p < int2(root.size.xy));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void take(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.size.xy))
        return;
    int2 p = int2(id.xy);
    RWTexture2D<float4> image = root.image.get();
    Place own = place(p);
    float3 light = image[p].rgb / albedo(p);
    float sum = 0.0;
    float count = 0.0;
    for (int y = -root.radius; y <= root.radius; y++)
    {
        for (int x = -root.radius; x <= root.radius; x++)
        {
            int2 q = p + int2(x, y);
            if ((x == 0 && y == 0) || !inside(q) || !alike(own, place(q)))
                continue;
            sum += luminance_rec2020(image[q].rgb / albedo(q));
            count += 1.0;
        }
    }
    float y = luminance_rec2020(light);
    float4 taken = float4(0.0, 0.0, 0.0, 1.0);
    float mean = sum / max(count, 1.0);
    float keeps = root.most * mean;
    if (root.over > 0.0)
        keeps = min(keeps, mean + root.over / luminance_rec2020(albedo(p)));
    if (count > 0.0 && y > keeps)
    {
        taken.w = keeps / y;
        // The pixel gets its own share of it too.
        taken.rgb = light * (1.0 - taken.w) / (count + 1.0);
    }
    root.taken[id.y * root.size.x + id.x] = taken;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void give(uint3 id: SV_DispatchThreadID)
{
    if (any(id.xy >= root.size.xy))
        return;
    int2 p = int2(id.xy);
    RWTexture2D<float4> image = root.image.get();
    Place own = place(p);
    float4 kept = root.taken[id.y * root.size.x + id.x];
    float3 light = kept.rgb;
    for (int y = -root.radius; y <= root.radius; y++)
    {
        for (int x = -root.radius; x <= root.radius; x++)
        {
            int2 q = p + int2(x, y);
            if ((x == 0 && y == 0) || !inside(q))
                continue;
            float3 from = root.taken[uint(q.y) * root.size.x + uint(q.x)].rgb;
            if (any(from != 0.0) && alike(own, place(q)))
                light += from;
        }
    }
    float4 c = image[p];
    image[p] = float4(c.rgb * kept.w + light * albedo(p), c.a);
}
