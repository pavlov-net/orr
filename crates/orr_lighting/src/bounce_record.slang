// What a view's path leaves of its first bounce for its reuse across pixels and frames
// (`bounce_reuse`).
module bounce_record;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.pipeline;

// `BounceRecord.mark` less its frame: the pixel's surface shares bounced light, its path drew a
// bounce that may share, that bounce reached a surface, and the path ended.
public static const uint BOUNCE_SHARES = 1;
public static const uint BOUNCE_OPEN = 2;
public static const uint BOUNCE_ARRIVED = 3;
public static const uint BOUNCE_DONE = 4;
static const uint BOUNCE_STATE_BITS = 3;

// What a pixel's path left of its bounce, 64 B in four words, each written and read whole. The last
// is written only where paths walk through layers for their block.
public struct BounceRecord
{
    // x2, offset toward x1 as a ray leaves it, in render space.
    float3 point;
    // Octahedral snorm16 geometric normal there, facing x1.
    uint normal;
    // What the path had gathered once it met x2; from BOUNCE_DONE on the light that left x2 toward
    // x1 instead, each channel 0 where `through` is.
    float3 light;
    // The frame above BOUNCE_STATE_BITS, which spares a clear, and a BOUNCE_* state.
    uint mark;
    // The path's throughput as it left x1, as `pack_ratio` packs it.
    uint2 through;
    // The density of its direction there per sr, with the chance that it went on.
    float pdf;
    // The BSDF's density alone.
    float drawn_pdf;
    // What of `light` is each of its block's pixels' (`path_walked`).
    float3 walked;
    uint _pad;
}

// `v` of no negative channel, its largest channel apart.
public uint2 pack_ratio(float3 v)
{
    float most = max(v.x, max(v.y, v.z));
    if (!(most > 0.0) || !isfinite(most))
        return uint2(0);
    return uint2(pack_rgb9e5(v / most), asuint(most));
}

public float3 unpack_ratio(uint2 w)
{
    return unpack_rgb9e5(w.x) * asfloat(w.y);
}

public uint bounce_mark(uint frame, uint state)
{
    return (frame << BOUNCE_STATE_BITS) | state;
}

// The path-side writes, by the words of `BounceRecord`, which the path's stages hand each other.

// Marks that the surface of the pixel of record `at` shares bounced light in `frame`.
public void bounce_shares(BounceRecord* at, uint frame)
{
    store_coherent((uint4*)at + 1, uint4(0, 0, 0, bounce_mark(frame, BOUNCE_SHARES)));
}

// Opens record `at` for a bounce the path takes with throughput `through`, drawn at `drawn_pdf` per
// sr and with the chance to go on at `pdf`.
public void bounce_open(BounceRecord* at, uint frame, float3 through, float pdf, float drawn_pdf)
{
    uint4* words = (uint4*)at;
    store_coherent(words + 2, uint4(pack_ratio(through), asuint(pdf), asuint(drawn_pdf)));
    store_coherent(words + 1, uint4(0, 0, 0, bounce_mark(frame, BOUNCE_OPEN)));
}

// Where record `at` is open, notes that its bounce reached `point`, of geometric normal `n` facing
// the ray, when the path had gathered `before`, of it `walked` for its block where paths walk for
// their block at all (`walks`).
public void bounce_arrive(BounceRecord* at, uint frame, float3 point, float3 n, float3 before, bool walks, float3 walked)
{
    uint4* words = (uint4*)at;
    // A vertex may run twice, with what the path had before it both times.
    uint mark = load_coherent(words + 1).w;
    if (mark != bounce_mark(frame, BOUNCE_OPEN) && mark != bounce_mark(frame, BOUNCE_ARRIVED))
        return;
    store_coherent(words, uint4(asuint(point), oct_encode_snorm16(n)));
    store_coherent(words + 1, uint4(asuint(before), bounce_mark(frame, BOUNCE_ARRIVED)));
    if (walks)
        store_coherent(words + 3, uint4(asuint(walked), 0));
}

// Ends record `at` of a path that gathered `radiance` in all, of it `walked` for its block, and
// takes the bounce's light, which the reuse adds to the image, out of `radiance`.
public void bounce_finish(BounceRecord* at, uint frame, inout float3 radiance, bool walks, float3 walked)
{
    uint4* words = (uint4*)at;
    uint4 w1 = load_coherent(words + 1);
    if (w1.w != bounce_mark(frame, BOUNCE_ARRIVED))
        return;
    float3 through = unpack_ratio(load_coherent(words + 2).xy);
    float3 kept = asfloat(w1.xyz);
    if (walks)
        kept += walked - asfloat(load_coherent(words + 3).xyz);
    float3 light = select(through > 0.0, max(radiance - kept, 0.0) / through, float3(0.0));
    if (!all(isfinite(light)))
        return;
    radiance = kept;
    store_coherent(words + 1, uint4(asuint(light), bounce_mark(frame, BOUNCE_DONE)));
}
