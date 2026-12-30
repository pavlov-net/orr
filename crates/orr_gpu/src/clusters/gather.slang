// Writes the corners and data of a run of a CLAS's triangles for the build of its cluster BLAS,
// one group a run.
#include "orr_root.h"

import orr_shaders.abi;
import orr_shaders.metal_triangle;
import orr_gpu.clusters.batch;
import orr_gpu.clusters.object;

struct Gather
{
    uint64_t clas;
    float* corners; // three positions a triangle
    uint* data;     // `data_words` a triangle
    uint range;     // as a `Run`'s
    uint data_words;
}

struct Root
{
    Gather* runs;
    uint count;
    uint pad;
}
ORR_ROOT_INLINE(Root);

// The words of a triangle's data that `Tlas.cluster_triangle` reads. On Metal it is
// METAL_TRIANGLE_WORDS, with a micromap where it has room for one.
[Host] static const uint TABLE_WORDS = 2;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint r = record_of(group);
    if (r >= root.count)
        return;
    Gather run = root.runs[r];
    uint* o = (uint*)run.clas;
    uint* vertices = o + HEADER_BYTES / 4;
    uint* triangles = vertices + 3 * o[5];
    uint words = o[7];
    uint first = run.range & 0xffff;
    uint count = run.range >> 16;
    for (uint i = thread; i < count; i += 64)
    {
        uint* t = triangles + (first + i) * words;
        uint3 corners = word_corners(t[0]);
        for (uint c = 0; c < 3; c++)
        {
            uint* v = vertices + 3 * corners[c];
            for (uint k = 0; k < 3; k++)
                run.corners[9 * i + 3 * c + k] = asfloat(v[k]);
        }
        uint* d = run.data + run.data_words * i;
        __target_switch
        {
        case metal:
        {
            bool micromap = run.data_words > METAL_TRIANGLE_WORDS;
            metal_cluster_triangle(d, (uint64_t)vertices, t[0], int(o[6]), (t[1] & METAL_MAX_GEOMETRY_INDEX) | (micromap ? METAL_MICROMAP_FOLLOWS : 0));
            if (micromap)
            {
                d[METAL_TRIANGLE_WORDS] = words > 2 ? t[2] : 0;
                d[METAL_TRIANGLE_WORDS + 1] = words > 2 ? t[3] : 0;
            }
        }
        default:
        {
            d[0] = o[6];
            d[1] = (t[0] >> 24) | ((t[1] & OPAQUE) != 0 ? CLUSTER_TRIANGLE_OPAQUE : 0);
        }
        }
    }
}
