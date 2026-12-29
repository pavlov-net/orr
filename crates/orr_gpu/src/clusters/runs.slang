// Lists for the CPU the runs of triangles of the CLAS of each ClusterBlas record
// (`orr_gpu.rtas`), whose groups along z share its CLAS, and places the cluster BLAS.
#include "orr_root.h"

import orr_shaders.abi;
import orr_gpu.clusters.object;
import orr_gpu.clusters.batch;

// Triangles of one CLAS that share a geometry index and opacity.
struct Run
{
    uint64_t clas;
    uint blas;       // the record's index
    uint geometry;   // the triangles' geometry word, with MICROMAPS
    uint cluster_id;
    uint range;      // the first triangle, and from bit 16 how many
}

// In a run's geometry word: its triangles can have micromaps, which a run of opaque ones has none of.
[Host] static const uint MICROMAPS = 1u << 24;

struct Root
{
    uint* records;
    Batch* batch;
    uint64_t* destinations; // each cluster BLAS's address
    Run* runs;
    uint* used; // the runs so far, which can be more than `capacity`
    uint capacity;
    uint pad;
}
ORR_ROOT_INLINE(Root);

static const uint THREADS = 64;

void add(uint64_t clas, uint blas, uint geometry, uint cluster_id, uint first, uint count)
{
    uint i;
    InterlockedAdd(*root.used, 1u, i);
    if (i >= root.capacity)
        return;
    Run r;
    r.clas = clas;
    r.blas = blas;
    r.geometry = geometry;
    r.cluster_id = cluster_id;
    r.range = first | (count << 16);
    root.runs[i] = r;
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void main(uint3 group : SV_GroupID, uint thread : SV_GroupIndex)
{
    uint blas = record_of(group);
    if (blas >= root.batch.count)
        return;
    uint* record = root.records + 4 * blas;
    if (group.z == 0 && thread == 0)
    {
        uint64_t destination = place(root.batch, blas, HEADER_BYTES);
        if (root.batch.mode != PLACE_NONE)
            root.destinations[blas] = destination;
    }
    if (root.batch.mode == PLACE_NONE)
        return;
    uint64_t* clas = (uint64_t*)get64(record, 2);
    uint stride = THREADS * root.batch.groups.z;
    for (uint i = THREADS * group.z + thread; i < record[0]; i += stride)
    {
        uint* o = (uint*)clas[i];
        uint met = o[8];
        uint words = o[7];
        uint* triangles = o + HEADER_BYTES / 4 + 3 * o[5];
        uint first = 0;
        while (first < met)
        {
            uint geometry = triangles[first * words + 1];
            uint end = first + 1;
            if (o[9] != 0)
                end = met;
            while (end < met && triangles[end * words + 1] == geometry)
                end++;
            uint micromaps = words > 2 && (geometry & OPAQUE) == 0 ? MICROMAPS : 0;
            add(clas[i], blas, geometry | micromaps, o[6], first, end - first);
            first = end;
        }
    }
}
