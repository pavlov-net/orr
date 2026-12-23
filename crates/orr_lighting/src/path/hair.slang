// The path tracer's stages for strands that scatter as hair does (`HairBsdf`): the hit shader of
// one, and the callable of a path's first vertex on one of the G-buffer's.
// `path.plain` holds the other stages.
#include "orr_root.h"
import orr_shaders.pipeline;
import orr_shaders.trace;
import orr_lighting.bsdf;
import orr_lighting.environment;
import orr_lighting.media;
import orr_scene.surface;
import orr_scene.runs;
import orr_scene.hit;
import orr_lighting.path;
import orr_lighting.path.vertex;

extern struct Surface : ISurfaces = StandardSurface;
extern struct Medium : IMedium = NoMedium;
export static const bool PATH_SPECIALIZES = true;
export static const uint BSDF_CLASS = CLASS_HAIR;

ORR_ROOT_INLINE(PathRoot);

[shader("closesthit")]
void strand_hit(inout Payload p, TriangleAttributes a, uniform HitData data)
{
    BuiltInHit h = { a };
    path_hit<Surface, Medium, BuiltInHit, SectionGiven>(root, launch_index().x, p.words, section_given(data.material), h);
    // Tells the raygen a shader took the hit.
    p.words.x = 0;
}

[shader("callable")]
void first_vertex(inout Payload p)
{
    path_first<Medium>(root, launch_index().x, p.words);
}
