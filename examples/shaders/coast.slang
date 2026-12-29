// What the earth example's land reads (`earth/land.slang`): heights over a square of a chart, and what
// lies there.
module coast;

import orr_terrain;

/// A land's heights, and the shares of the ground's first four layers beside each of them.
public struct Coast
{
    HeightMap heights;
    uint* shares; ///< 8 bits a layer, the first lowest, by rows as the heights are; null for bare ground
    int origin_x; ///< m: the origin of the space the kernels ask in, on the chart
    int origin_y; ///< m
    int origin_z; ///< m
    float grass_height; ///< of the grass, as `Cover.height`
    uint64_t ground;    ///< the frame's `GroundGpu` on the land; 0 where no grass grows on it
    float4 grass;       ///< how thick grass grows on each of the four layers, 0 to 1
}
