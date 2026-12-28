// The blocks' layers with the matrices of NVIDIA's devices, whose threads finish the sums they hold
// themselves. `matrix_layout.slang` shows whether a driver has them hold the ones this takes.
#include "matrix.h"

struct HeldMatrices : ILayer
{
    typealias T = Turn<16, 16, 32>;

    static void run<let TAPS : int>(Convolution c, Kind kind, uint t, Tile from, uint outputs, Tile to)
    {
        for (uint turn = subgroup_index(); turn < to.blocks * 8 / T.WORDS; turn += THREADS / 32)
            multiply<TAPS>(c, kind, turn, from, to);
    }

    static void multiply<let TAPS : int>(Convolution c, Kind kind, uint turn, Tile from, Tile to)
    {
        Sums<16, 16> sums[T.PARTS];
        [ForceUnroll]
        for (int i = 0; i < T.PARTS; ++i)
            sums[i] = Sums<16, 16>(0);
        T.sum<TAPS>(c, turn, from, to.blocks, sums);

        // A thread holds four channels, which `Packed::convolution` puts beside each other, of two
        // of the pixels.
        uint thread = WaveGetLaneIndex();
        uint word = turn * T.WORDS + thread % 4;
        Finish f = c.finish[word];
        [ForceUnroll]
        for (int y = 0; y < HEIGHT; ++y)
        {
            Sums<16, 16> s = sums[y];
            finish(kind, f, int4(s[0], s[1], s[2], s[3]) + f.correction, to.at(thread / 4, y, word));
            finish(kind, f, int4(s[4], s[5], s[6], s[7]) + f.correction, to.at(thread / 4 + 8, y, word));
        }
    }
}
