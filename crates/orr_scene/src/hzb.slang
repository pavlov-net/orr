// The HZB: mip 0 holds the visibility buffer's reverse-Z depth (written by `seed` between
// the raster passes and by the resolve's classify after them), or that of the point a linked
// surface shows behind its triangle (written by the resolve); each further mip holds the
// farthest depth (the smallest value) of the texels it covers, three wide where the finer
// mip has an odd size.
#include "orr_root.h"
import orr_scene.gbuffer;
import orr_scene.visibility;

ORR_ROOT(RasterRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void seed(uint3 id: SV_DispatchThreadID)
{
    RasterGpu* r = root.raster;
    if (any(id.xy >= r.gbuffer.extent))
        return;
    uint64_t w = r.gbuffer.visibility[id.y * r.gbuffer.extent.x + id.x];
    r.hzb[0].store(id.xy, visibility_depth(w));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void reduce(uint3 id: SV_DispatchThreadID)
{
    RasterGpu* r = root.raster;
    uint mip = root.value;
    uint2 fine = max(r.gbuffer.extent >> (mip - 1), 1);
    uint2 size = max(r.gbuffer.extent >> mip, 1);
    if (any(id.xy >= size))
        return;
    Texture2D<float> src = r.gbuffer.hzb.depths.get<Texture2D<float>>();
    uint2 base = id.xy * 2;
    uint2 last = min(base + 1 + (fine & 1) * uint2(id.xy == size - 1), fine - 1);
    float d = 1.0;
    for (uint y = base.y; y <= last.y; y++)
        for (uint x = base.x; x <= last.x; x++)
            d = min(d, src.Load(int3(x, y, mip - 1)));
    r.hzb[mip].store(id.xy, d);
}
