// Which pixel of a block runs its path in a frame where the others are filled (`pixel_fill`).
module block_turn;

import orr_shaders.random;

static const uint FILL_STREAM = 0x3B1F0A77;

/// The pixel of block `block`, `side` pixels wide, that runs its path in frame `frame`: each
/// takes a turn, in an order drawn anew each time all have had one.
public uint2 block_turn(uint frame, uint seed, uint side, uint2 block)
{
    uint shift = firstbitlow(side);
    uint n = side * side;
    uint3 draw = pcg3d(uint3(block, (seed ^ FILL_STREAM) + (frame >> 2 * shift)));
    uint at = ((frame ^ draw.x) * (2 * draw.y + 1) + draw.z) & (n - 1);
    return block * side + uint2(at & (side - 1), at >> shift);
}
