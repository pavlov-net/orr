// The primitive data every triangle of an acceleration structure has on Metal
// (`orr_shaders::abi::METAL_TRIANGLE_WORDS`).
module metal_triangle;

import orr_shaders.abi;

// Its words, and the bits of the last of them that say what follows (`METAL_TRIANGLE_BITS` there).
// Of a cluster's triangle they are
//   0 the low half of the address of its CLAS's vertices, a multiple of 64, with the low 6 bits of its
//     index in the cluster,
//   1 bits 32 to 47 of that address, then its first two corners' places among the vertices, a byte each,
//   2 its cluster ID,
//   3 its geometry index in 20 bits, two bits of what follows, its third corner's place, and the high 2
//     bits of its index,
// and of another triangle its index, 0, -1, and what follows: its corners.
[Host] public static const uint METAL_TRIANGLE_WORDS = 4;
[Host] public static const uint METAL_MICROMAP_FOLLOWS = 1u << 20;
[Host] public static const uint METAL_CORNERS_FOLLOW = 1u << 21;
[Host] public static const uint METAL_MAX_GEOMETRY_INDEX = METAL_MICROMAP_FOLLOWS - 1;

// Writes to `d` the words of a cluster's triangle, whose CLAS has its vertices at `vertices`: `corners` has
// its corners' places among them and its index in the cluster, a byte each, and `geometry` its geometry
// index with the bit of what follows.
public void metal_cluster_triangle(uint* d, uint64_t vertices, uint corners, int cluster, uint geometry)
{
    d[0] = uint(vertices) | ((corners >> 24) & 0x3f);
    d[1] = uint(vertices >> 32) | (corners << 16);
    d[2] = uint(cluster);
    d[3] = geometry | ((corners & 0xff0000) << 6) | (corners & 0xc0000000);
}

// These read the primitive data of a triangle: its index in its cluster, or outside clusters in its
// geometry; its cluster ID, -1 outside clusters; its geometry index; its corners in object space.
[ForceInline]
public uint metal_triangle_index(uint* d)
{
    return (d[3] & METAL_CORNERS_FOLLOW) != 0 ? d[0] : (d[0] & 0x3f) | ((d[3] >> 30) << 6);
}

[ForceInline]
public int metal_triangle_cluster(uint* d)
{
    return int(d[2]);
}

[ForceInline]
public uint metal_triangle_geometry(uint* d)
{
    return d[3] & METAL_MAX_GEOMETRY_INDEX;
}

public float3[3] metal_triangle_corners(uint* d)
{
    uint64_t vertices = uint64_t(d + METAL_TRIANGLE_WORDS);
    uint3 corners = uint3(0, 1, 2);
    if ((d[3] & METAL_CORNERS_FOLLOW) == 0)
    {
        vertices = uint64_t(d[0] & ~0x3fu) | (uint64_t(d[1] & 0xffff) << 32);
        corners = uint3(d[1] >> 16, d[1] >> 24, d[3] >> 22) & 0xff;
    }
    float3 p[3];
    for (uint c = 0; c < 3; c++)
    {
        float* v = (float*)vertices + 3 * corners[c];
        p[c] = float3(v[0], v[1], v[2]);
    }
    return p;
}
