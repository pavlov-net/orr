// The records of a cluster operation and where its results go. Each record has a group of the
// operation's kernel, or several along z, of which one places its result.
module batch;

import orr_shaders.abi;
import orr_gpu.clusters.object;

// How a batch's results get their addresses (`RtasMode`).
[Host] public static const uint PLACE_PACKED = 0;
[Host] public static const uint PLACE_GIVEN = 1;
// Only their sizes are written.
[Host] public static const uint PLACE_NONE = 2;

// Records along x of a dispatch of groups for each record; more go on along y.
[Host] public static const uint GROUP_ROW = 1 << 15;

public uint record_of(uint3 group)
{
    return group.y * GROUP_ROW + group.x;
}

// Threads of a group of a dispatch of one thread per item.
[Host] public static const uint ITEMS = 64;

public uint item_of(uint3 group, uint thread)
{
    return record_of(group) * ITEMS + thread;
}

// The groups of a dispatch of one thread per item of `items`.
public uint[3] grid(uint items)
{
    uint groups = (items + ITEMS - 1) / ITEMS;
    uint[3] g = { min(groups, GROUP_ROW), (groups + GROUP_ROW - 1) / GROUP_ROW, 1 };
    return g;
}

public struct Batch
{
    uint3 groups;        // the arguments of its dispatch
    uint count;          // records; the last row of groups can hold more
    uint used;           // the ALIGN-byte blocks its groups have claimed
    uint mode;           // PLACE_*
    uint64_t* addresses; // one a result: written when packed, read when given
    uint* sizes;         // one a result; null when not wanted
    uint64_t packed;     // where packed results start
}

// The offset of `bytes` bytes of their own in the batch's range.
public uint64_t claim(Batch* b, uint bytes)
{
    uint block;
    InterlockedAdd(b.used, (bytes + ALIGN - 1) / ALIGN, block);
    return uint64_t(block) * ALIGN;
}

// The address of result `i` of `bytes` bytes, whose size it writes. Once a result.
public uint64_t place(Batch* b, uint i, uint bytes)
{
    if (b.sizes != nullptr)
        b.sizes[i] = bytes;
    if (b.mode == PLACE_NONE)
        return 0;
    if (b.mode == PLACE_GIVEN)
        return b.addresses[i];
    uint64_t address = b.packed + claim(b, bytes);
    b.addresses[i] = address;
    return address;
}
