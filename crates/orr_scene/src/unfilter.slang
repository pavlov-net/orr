// Archive filters undone on the loading queue after a GDeflate decompression
// (orr_pack::Filter::gpu_fields): a filtered chunk holds its whole blocks' bytes as fields, each
// a run of bytes of every block in order, and the bytes after the last whole block at the end.
// Group y is the chunk; each thread writes one dword of it.
#include "orr_root.h"

// A filtered chunk of `len` bytes at `src`, undone into `dst`.
struct UnfilterChunk
{
    uint8_t* src; // 4-aligned
    uint8_t* dst; // 4-aligned
    uint len;
    uint block_log2; // log2 of the block bytes
    // Per byte of a block: the bytes per block of the fields before its field (bits 0-7), its
    // field's bytes per block (bits 8-15) and its offset in the field (bits 16-23).
    uint fields[16];
}

struct UnfilterRoot
{
    UnfilterChunk* chunks;
    uint64_t _pad;
}
ORR_ROOT(UnfilterRoot);

[shader("compute")]
[numthreads(256, 1, 1)]
void unfilter(uint3 id: SV_DispatchThreadID)
{
    UnfilterChunk* c = root.chunks + id.y;
    uint len = c.len;
    uint at = id.x * 4;
    if (at >= len)
        return;
    uint log2 = c.block_log2;
    uint blocks = len >> log2;
    uint whole = blocks << log2;
    uint v = 0;
    for (uint j = 0; j < 4 && at + j < len; j++)
    {
        uint o = at + j;
        uint s = o;
        if (o < whole)
        {
            uint f = c.fields[o & ((1u << log2) - 1)];
            s = (f & 0xff) * blocks + (o >> log2) * ((f >> 8) & 0xff) + (f >> 16);
        }
        v |= uint(c.src[s]) << (8 * j);
    }
    if (at + 4 <= len)
        ((uint*)c.dst)[id.x] = v;
    else
    {
        for (uint j = 0; at + j < len; j++)
            c.dst[at + j] = uint8_t(v >> (8 * j));
    }
}
