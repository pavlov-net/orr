// Multiplying with cooperative matrices (VK_KHR_cooperative_matrix) in a block of the network. A
// module may only name matrices of the sizes the device lists, so each size has a module of its own,
// `matrix_<rows>x<columns>x<inner size>.slang`.

static const uint WIDTH = 16;
#include "tile.h"

using namespace linalg;

// `M` pixels by `K` input channels, those by `N` output channels, and their product.
typealias Activations<let M : int, let K : int> = CoopMat<int8_t, MemoryScope.Subgroup, M, K, CoopMatMatrixUse.MatrixA>;
typealias Weights<let K : int, let N : int> = CoopMat<int8_t, MemoryScope.Subgroup, K, N, CoopMatMatrixUse.MatrixB>;
typealias Sums<let M : int, let N : int> = CoopMat<int, MemoryScope.Subgroup, M, N, CoopMatMatrixUse.MatrixAccumulator>;

uint subgroup_index()
{
    return spirv_asm {
        OpCapability GroupNonUniform;
        result: $$uint = OpLoad builtin(SubgroupId:uint);
    };
}

// What a subgroup sums at a time: `N` output channels of the tile.
struct Turn<let M : int, let N : int, let K : int>
{
    // Matrices of pixels across the tile, and in all of it.
    static const int ACROSS = 16 / M;
    static const int PARTS = HEIGHT * ACROSS;
    // Words of a pixel that a turn puts out.
    static const uint WORDS = N / 4;

    // Adds up a turn, by row and matrix of pixels.
    static void sum<let TAPS : int>(Convolution c, uint turn, Tile from, uint blocks, inout Sums<M, N> sums[PARTS])
    {
        uint row_bytes = blocks * 1024;
        int8_t* weights = (int8_t*)c.weights + turn * N * 32;
        if (TAPS == 3)
            add_terms<3>(c, 0, c.tall_count, weights, row_bytes, from, sums);
        add_terms<1>(c, c.tall_count, c.term_count, weights + c.tall_count * 3 * row_bytes, row_bytes, from, sums);
    }

    // Adds the products of the terms from `first` to `last`, each of `TAPS` rows of the kernel. Loading
    // a matrix costs more than multiplying it, so one of pixels serves every row of the tile it
    // reaches.
    static void add_terms<let TAPS : int>(
        Convolution c, uint first, uint last, int8_t* weights, uint row_bytes, Tile from, inout Sums<M, N> sums[PARTS])
    {
        for (uint t = first; t < last; ++t)
        {
            uint term = c.terms[t];
            int8_t* taps = weights + (t - first) * TAPS * row_bytes;
            for (int k = 0; k < 32; k += K)
            {
                Weights<K, N> w[TAPS];
                [ForceUnroll]
                for (int i = 0; i < TAPS; ++i)
                    w[i] = Weights<K, N>.Load<CoopMatMatrixLayout.ColumnMajor>(taps + i * int(row_bytes), k * N, K);
                [ForceUnroll]
                for (int y = 0; y < HEIGHT + TAPS - 1; ++y)
                {
                    [ForceUnroll]
                    for (int x = 0; x < ACROSS; ++x)
                    {
                        Activations<M, K> a = Activations<M, K>.Load<CoopMatMatrixLayout.RowMajor>(
                            words, from.at(x * M + (term & 3), y + ((term >> 2) & 3), (term >> 4) * 8) + k / 4, 8);
                        [ForceUnroll]
                        for (int tap = 0; tap < TAPS; ++tap)
                        {
                            int row = y - tap;
                            if (row < 0 || row >= HEIGHT)
                                continue;
                            int i = row * ACROSS + x;
                            sums[i] = coopMatMulAdd<int, false>(a, w[tap], sums[i]);
                        }
                    }
                }
            }
        }
    }
}
