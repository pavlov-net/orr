// Bounced light reuse's shift pass (`bounce_reuse`): what each pixel's surface makes of the sample
// of each pixel it is paired with. A pair's two pixels link to each other, so that is all the spatial
// pass needs of either's surface (section 3 of the paper).
#include "orr_root.h"
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_color.luminance;
import orr_scene.gbuffer;
import orr_scene.surface;
import orr_scene.view;
import orr_lighting.bounce_record;
import orr_lighting.bounce_reuse;
import orr_lighting.bsdf;
import orr_lighting.light_sampling;
import orr_lighting.shadow;
import orr_lighting.path;
import orr_lighting.restir;
import orr_lighting.specialize;

extern struct Surface : ISurfaces = StandardSurface;
export static const bool PATH_SPECIALIZES = true;

ORR_ROOT_INLINE(BounceReuseRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id: SV_DispatchThreadID)
{
    BounceReuseRoot r = root;
    uint2 extent = r.gbuffer.extent;
    if (any(id.xy >= extent))
        return;
    uint index = id.y * r.width + id.x;
    SurfaceRecord record = r.surfaces[index];
    if (!has_surface(record) || r.neighbors == 0)
        return;
    BounceSurface s;
    bool surface = bounce_surface(r, id.xy, s);
    float3 eye = r.view.eye_render.xyz;
    for (uint k = 0; k < min(r.neighbors, BOUNCE_PAIRS); k++)
    {
        float3 response = float3(0.0);
        int2 at = bounce_partner(r, k, id.xy);
        if (surface && all(at >= 0) && all(at < int2(extent)))
        {
            uint j = uint(at.y) * r.width + uint(at.x);
            BounceReservoir y = r.temporal[j];
            if (y.weight > 0.0 && bounce_alike(record, r.surfaces[j]))
            {
                response = s.response(y.q + eye, oct_decode_snorm16(y.normal));
                if (any(response > 0.0))
                    response *= s.sees<Surface>(r, y.q + eye);
            }
        }
        r.shifts[index * BOUNCE_PAIRS + k] = pack_ratio(response);
    }
}
