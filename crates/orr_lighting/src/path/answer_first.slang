// Lights the first surfaces of a view's pixels by the neural cache (NEURAL_FIRST): all the light of the
// paths that ended there, and part of that of the ones that ran whole, which teach it.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.abi;
import orr_shaders.packing;
import orr_shaders.random;
import orr_scene.hit;
import orr_scene.view;
import orr_lighting.neural_cache;
import orr_lighting.neural_tables;
import orr_lighting.path;
import orr_lighting.path.common;

ORR_ROOT_INLINE(PathRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    PathRoot r = root;
    uint2 pixel = id.xy;
    uint2 extent = r.gbuffer.extent;
    // Every lane asks the network, as Metal's matrix unit needs them all.
    bool live = all(pixel < extent);
    FirstHit hit = {};
    if (live)
        hit = r.cache.neural.first_hits[pixel.y * extent.x + pixel.x];
    live = live && hit.frame == r.frame + 1;
    bool whole = live && (hit.kind & FIRST_LIT) != 0;
    ViewConstants* v = r.view;
    float pre_exposure = v.exposure[v.exposure_slot].pre_exposure;
    RWTexture2D<float4> radiance = r.radiance.get();
    float4 texel = live ? radiance[pixel] : float4(0.0);
    float3 through = hit.through;
    float3 before = whole ? pre_exposure * ((hit.kind & FIRST_PAST) != 0 ? hit.settled : hit.before) : texel.rgb;
    float3 sent = select(through > 1e-5, max(texel.rgb - before, 0.0) / (pre_exposure * max(through, 1e-5)), 0.0);
    float reach = 4.0 * float(CREASE_RING) * camera_cone(v).spread * length(hit.position - v.eye_render.xyz);
    float open = live ? neural_first_open(r.cache, hit, pixel, extent, max(reach, 1e-5)) : 1.0;
    float3 light = neural_first_light(r.cache, r.scene, hit, open, pcg3d(uint3(pixel, r.frame)).x, whole, sent);
    if (!live)
        return;
    float gain = neural_first_gain(r.cache, pixel);
    if (whole)
        neural_first_weigh(r.cache, pixel, luminance_rec2020(max(texel.rgb - before, 0.0)) / pre_exposure, luminance_rec2020(through * light));
    float3 answer = before + pre_exposure * gain * through * light;
    if (whole)
        answer = texel.rgb;
    radiance[pixel] = float4(quantize_half(apply_hdr_ceiling(max(answer, 0.0)), 0.5), texel.a);
}
