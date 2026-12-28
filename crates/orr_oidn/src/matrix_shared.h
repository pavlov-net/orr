// The blocks' layers with matrices whose sums pass through shared memory, because which thread holds
// an element of a matrix is the driver's choice.

static const uint HEIGHT = 2;
static const uint THREADS = 64;
#include "matrix.h"

// The sums each subgroup is about to finish. A kernel says how few threads a subgroup may have.
groupshared int4 sums_of[SUM_ELEMENTS * (THREADS / LEAST_SUBGROUP) / 4];

// Shows a subgroup's writes to shared memory to its other threads.
void subgroup_barrier()
{
    spirv_asm { OpControlBarrier Subgroup Subgroup AcquireRelease|WorkgroupMemory; };
}

struct Matrices<let M : int, let N : int, let K : int> : ILayer
{
    typealias T = Turn<M, N, K>;

    static void run<let TAPS : int>(Convolution c, Kind kind, uint t, Tile from, uint outputs, Tile to)
    {
        // A subgroup without channels left still meets the others' barriers: Mesa's software Vulkan
        // has a whole workgroup wait at a subgroup's.
        uint subgroups = THREADS / WaveGetLaneCount();
        uint turns = to.blocks * 8 / T.WORDS;
        for (uint first = 0; first < turns; first += subgroups)
            multiply<TAPS>(c, kind, first + subgroup_index(), turns, from, to);
    }

    static void multiply<let TAPS : int>(Convolution c, Kind kind, uint turn, uint turns, Tile from, Tile to)
    {
        Sums<M, N> sums[T.PARTS];
        [ForceUnroll]
        for (int i = 0; i < T.PARTS; ++i)
            sums[i] = Sums<M, N>(0);
        bool busy = turn < turns;
        if (busy)
            T.sum<TAPS>(c, turn, from, to.blocks, sums);

        // Each thread finishes four channels of some of the pixels.
        uint own = subgroup_index() * (M * T.WORDS);
        uint thread = WaveGetLaneIndex();
        uint column = thread % T.WORDS;
        uint word = min(turn, turns - 1) * T.WORDS + column;
        Finish f = c.finish[word];
        [ForceUnroll]
        for (int part = 0; part < T.PARTS; ++part)
        {
            sums[part].Store<CoopMatMatrixLayout.RowMajor>(sums_of, own, T.WORDS);
            subgroup_barrier();
            for (uint row = thread / T.WORDS; busy && row < M; row += WaveGetLaneCount() / T.WORDS)
            {
                int4 sum = sums_of[own + row * T.WORDS + column];
                finish(kind, f, sum + f.correction, to.at(part % T.ACROSS * M + row, part / T.ACROSS, word));
            }
            subgroup_barrier();
        }
    }
}
