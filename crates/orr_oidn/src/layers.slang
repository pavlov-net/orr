// What a block of the network reads: its layers' weights, and where its activations are.
module layers;

import orr_shaders.abi;

// What turns the sums of four output channels into codes.
public struct Finish
{
    float4 scale;
    float4 bias;
    // 128 times the sum of a channel's weights.
    int4 correction;
}

public struct Convolution
{
    // By term, output channel and 32 input channels, 4 bytes to a word. Where the multiplies are of
    // matrices, by term, row of the kernel, 32 output channels, and then matrix, column and row.
    uint4* weights;
    Finish* finish;
    // What the weights of a term multiply: pixel offset x + 1 in bits 0-1, y + 1 in 2-3 and the
    // block of 32 input channels from bit 4. Terms whose weights are all 0 are left out.
    uint* terms;
    uint term_count;
    // So many terms, the first ones, have weights for all three rows of the kernel.
    uint tall_count;
}

public struct Layers
{
    Convolution spatial;
    Convolution expand;
    Convolution project;
    Convolution feature;
    // What the projection adds the 3x3 convolution's codes by.
    float residual;
    uint _pad;
}

public struct BlockRoot
{
    uint4* source;
    uint4* skip;
    uint4* output;
    uint4* features;
    Layers* layers;
    uint width;
    uint height;
}
