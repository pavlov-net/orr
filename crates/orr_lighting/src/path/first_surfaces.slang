// Adds the learned light (`learned_light`) of a view's first surfaces to what its paths wrote, which
// leaves out the light past them, and teaches the network what the whole paths found.
#include "orr_root.h"
import orr_color.luminance;
import orr_shaders.abi;
import orr_shaders.packing;
import orr_scene.view;
import orr_lighting.learned_light;
import orr_lighting.path;
import orr_lighting.path.common;

ORR_ROOT_INLINE(PathRoot);

[shader("compute")]
[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    PathRoot r = root;
    LearnedLightGpu* c = learned_data(r);
    uint2 pixel = id.xy;
    uint2 extent = r.gbuffer.extent;
    LearnedSurface hit = {};
    if (all(pixel < extent))
    {
        LearnedSurface* kept = c.surfaces + pixel.y * extent.x + pixel.x;
        hit = *kept;
        kept.state = 0;
    }
    bool live = (hit.state & LEARNED_KEPT) != 0;
    // Every lane of a SIMD-group asks the network where one needs it, as Metal's matrix unit takes them
    // all at once.
    if (WaveActiveMax(uint(live)) == 0)
        return;
    float3 through = unpack_rgb9e5(hit.through);
    float3 sent = select(through > 0.0, hit.light / max(through, 1e-10), 0.0);
    bool teaches = live && (hit.state & LEARNED_LIT) != 0 && full_at(r, pixel) && all(isfinite(sent));
    float far = length(hit.position - r.view.eye_render.xyz);
    float3 answer = through * learned_answer(c, r.scene, hit, far, pixel, r.frame, teaches, sent);
    if (!live)
        return;
    if (teaches)
        learned_weigh(c, pixel, luminance_rec2020(hit.light), luminance_rec2020(answer), luminance_rec2020(through * learned_albedo(hit)));
    if (learned_warms(c))
        return;
    float pre_exposure = r.view.exposure[r.view.exposure_slot].pre_exposure;
    float3 light = pre_exposure * learned_gain(c, pixel) * answer;
    add_radiance(r, pixel, light);
    if (frost_pass(r))
        *layer_background(r, pixel) += guide_luminance(light);
}
