// Writes the corners and data of a run of a CLAS's triangles for the build of its cluster BLAS,
// one group a run.
#include "orr_root.h"

import orr_shaders.abi;
import orr_gpu.clusters.batch;
import orr_gpu.clusters.object;

struct Gather
{
    uint64_t clas;
    float* corners; // three positions a triangle
    uint* data;     // TRIANGLE_WORDS a triangle
    uint first;
    uint count;
}

struct Root
{
    Gather* runs;
    uint count;
    uint pad;
}
ORR_ROOT_INLINE(Root);

// The words of a triangle's data: what `Tlas.cluster_triangle` reads, or on Metal what
// orr_shaders::abi::METAL_TRIANGLE_WORDS says.
[Host] static const uint TABLE_WORDS = 2;
[Host] static const uint METAL_WORDS = 14;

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
    for (uint i = thread; i < run.count; i += 64)
    {
        uint* t = triangles + (run.first + i) * words;
        uint3 corners = word_corners(t[0]);
        float3x3 p;
        for (uint c = 0; c < 3; c++)
        {
            uint* v = vertices + 3 * corners[c];
            p[c] = float3(asfloat(v[0]), asfloat(v[1]), asfloat(v[2]));
            for (uint k = 0; k < 3; k++)
                run.corners[9 * i + 3 * c + k] = p[c][k];
        }
        uint triangle = t[0] >> 24;
        __target_switch
        {
        case metal:
        {
            uint* d = run.data + METAL_WORDS * i;
            d[0] = o[6];
            d[1] = t[1];
            d[2] = triangle;
            for (uint c = 0; c < 3; c++)
                for (uint k = 0; k < 3; k++)
                    d[3 + 3 * c + k] = asuint(p[c][k]);
            d[12] = words > 2 ? t[2] : 0;
            d[13] = words > 2 ? t[3] : 0;
        }
        default:
        {
            uint* d = run.data + TABLE_WORDS * i;
            d[0] = o[6];
            d[1] = triangle | ((t[1] & OPAQUE) != 0 ? CLUSTER_TRIANGLE_OPAQUE : 0);
        }
        }
    }
}
