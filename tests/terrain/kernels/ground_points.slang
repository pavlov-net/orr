// What lies at points of the ground, each asked for by itself.
#include "orr_root.h"
import orr_shaders.abi;
import orr_terrain;
import orr_terrain.ground.layers;

struct Lies
{
    float4 shares; // of the first four layers, of 1
    float stone;   // how much of it a stone covers
    float stands;  // m: how far it stands off the land
    float water;   // m: y of the water's level
    float noise;   // how far the color of the first layer is off there
    float up;          // m: how far it stands above the land
    float grass_far;   // the density of the grass on it, as its surface has it
    float grass;       // and as a field there has it
    float grass_above; // m: how far above the land the field's is rooted
    float stones_apart; // m: how far apart the places are of the largest stones within ABOUT m of it
}

[Host] static const float ABOUT = 0.5;

struct Root
{
    GroundGpu* ground;
    float4* points; // xz and the step to read at in m, and how high over the land its noise is read
    Lies* out;
    uint64_t _pad;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    float4 at = root.points[id.x];
    Roughness rough;
    GroundPoint p = ground_point(root.ground, at.xy, at.z, rough);
    float4 s = p.cover.shares / dot(p.cover.shares, float4(1.0));
    Lies o = Lies();
    for (uint k = 0; k < 4; k++)
        o.shares += s[k] * float4(p.cover.layers[k] == uint4(0, 1, 2, 3));
    o.stone = p.stone;
    o.stands = p.stands;
    o.water = p.land.height + (p.stands + p.cover.water) * p.out.y;
    LandPoint over = p.land;
    over.height += at.w;
    o.noise = color_noise(root.ground, over, 0);
    o.up = p.stands * p.out.y;
    o.grass_far = p.cover.grass.density;
    Cover grass = ground_grass(root.ground, int2(root.ground.origin_x, root.ground.origin_z), at.xy, at.z);
    o.grass = grass.density;
    o.grass_above = grass.above;
    o.stones_apart = rough.stones_apart(root.ground, at.xy, ABOUT);
    root.out[id.x] = o;
}
