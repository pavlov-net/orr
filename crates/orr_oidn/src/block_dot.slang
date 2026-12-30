// A block of the network with 8-bit dot products, which every device has.
#include "orr_root.h"
import orr_shaders.abi;
import orr_oidn.layers;
import orr_oidn.tensor;

[Host] static const uint WIDTH = 8;
[Host] static const uint HEIGHT = 4;
static const uint THREADS = 64;
#include "tile.h"

struct DotProducts : ILayer
{
    static void run<let TAPS : int>(Convolution c, Kind kind, uint t, Tile from, uint outputs, Tile to)
    {
        // A thread takes a row of the tile through four output channels at a time.
        for (uint i = t; i < outputs * HEIGHT; i += THREADS)
            convolve(c, kind, i / HEIGHT, i % HEIGHT, from, to);
    }

    static void convolve(Convolution c, Kind kind, uint word, uint row, Tile from, Tile to)
    {
        Finish f = c.finish[word];
        int4 sums[WIDTH];
        [ForceUnroll]
        for (uint x = 0; x < WIDTH; ++x)
            sums[x] = f.correction;
        for (uint t = 0; t < c.term_count; ++t)
        {
            uint term = c.terms[t];
            uint at = from.at(term & 3, row + ((term >> 2) & 3), (term >> 4) * 8);
            uint4* weights = c.weights + (t * to.blocks * 8 + word) * 8;
            [ForceUnroll]
            for (uint part = 0; part < 2; ++part)
            {
                uint4 w0 = weights[part];
                uint4 w1 = weights[2 + part];
                uint4 w2 = weights[4 + part];
                uint4 w3 = weights[6 + part];
                [ForceUnroll]
                for (uint x = 0; x < WIDTH; ++x)
                {
                    [ForceUnroll]
                    for (uint i = 0; i < 4; ++i)
                    {
                        uint codes = words[at + x * 8 + part * 4 + i];
                        sums[x].x = add_dot(sums[x].x, w0[i], codes);
                        sums[x].y = add_dot(sums[x].y, w1[i], codes);
                        sums[x].z = add_dot(sums[x].z, w2[i], codes);
                        sums[x].w = add_dot(sums[x].w, w3[i], codes);
                    }
                }
            }
        }
        [ForceUnroll]
        for (uint x = 0; x < WIDTH; ++x)
            finish(kind, f, sums[x], to.at(x, row, word));
    }
}

[shader("compute")]
[numthreads(THREADS, 1, 1)]
void block(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    run_block<DotProducts>(group.xy, t);
}
