// What a kernel that writes a list for `sort.slang` needs of it.
import orr_shaders.abi;
import orr_scene.visibility;

/// The entries `sort_blocks` sorts at once, and the threads of a workgroup of `sort`'s kernels.
[Host]
public static const uint SORT_BLOCK = 128;
/// The sorted runs each `merge` makes one of: 1 << SORT_WAYS_LOG2.
[Host]
public static const uint SORT_WAYS_LOG2 = 3;
/// The most merges any list takes, one of 2^32 entries.
static const uint SORT_MERGES = 9;
/// Words `write_sort_grids` writes.
[Host]
public static const uint SORT_GRIDS = 3 + 3 * SORT_MERGES;

/// The merges that sort a list of `n` entries.
public uint sort_merges(uint n)
{
    uint blocks = (n + SORT_BLOCK - 1) / SORT_BLOCK;
    uint doublings = blocks > 1 ? firstbithigh(blocks - 1) + 1 : 0;
    return (doublings + SORT_WAYS_LOG2 - 1) / SORT_WAYS_LOG2;
}

/// The indirect dispatch arguments, at `args`, that sort a list of `n` entries: the grid of
/// `sort_blocks`, then the grid of each `merge`, empty past those the list takes.
public void write_sort_grids(uint* args, uint n)
{
    uint merges = sort_merges(n);
    for (uint pass = 0; pass <= SORT_MERGES; pass++)
        write_grid(args + 3 * pass, pass <= merges ? (n + SORT_BLOCK - 1) / SORT_BLOCK : 0);
}

/// The one of the two `lists` a sort of `n` entries leaves sorted. Lists that are not sorted are
/// one list twice.
public uint3* sorted_list(uint3* lists[2], uint n)
{
    return lists[sort_merges(n) % 2];
}
