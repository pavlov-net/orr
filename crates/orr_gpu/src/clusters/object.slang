// The memory layout of what stands in for cluster acceleration structures (mod.rs): each object
// starts with a header, whose words are, in a BLAS or TLAS,
//   1 a BLAS's size in bytes, the header's,
//   2-3 the structure standing in for it, as the backend's instances and traces name it,
//   10-11 a TLAS's instances, 12-13 its instance table or a BLAS's words,
//   14-15 the numbers a PTLAS gives a TLAS's instances, or 0,
// and in a CLAS or template
//   1 its size in bytes,
//   4 triangles, 5 vertices, 6 cluster ID,
//   7 words per triangle, 8 the triangles rays meet, which come before the others,
//   9 whether those are one run.
// A CLAS follows it with its vertices (three f32 each), then its triangles; a template has no
// vertices. A run is the triangles in a row that share a geometry index and opacity, in the order
// of `sort_key`. A triangle's words are its corners and place in the cluster (`corners_word`), its
// geometry index and flags (`rtas.geometry_index_and_flags`, with TRANSPARENT), and in a cluster
// with micromaps the two words that name the triangle's (`orr_shaders::abi::METAL_TRACE`).
module object;

import orr_shaders.abi;

[Host] public static const uint HEADER_BYTES = 64;
// Set in the address of a classic BLAS, whose other bits are what header words 2-3 hold.
[Host] public static const uint64_t CLASSIC_TAG = 1ull << 63;

// Triangles and vertices of a cluster at most.
[Host] public static const uint MAX_TRIANGLES = 256;
[Host] public static const uint MAX_VERTICES = 256;
// Results packed into one range start at multiples of it.
[Host] public static const uint ALIGN = 64;

// In a triangle's geometry word: rays don't meet it.
public static const uint TRANSPARENT = 1u << 28;
public static const uint OPAQUE = 1u << 31;

public uint64_t get64(uint* p, uint word)
{
    return uint64_t(p[word]) | (uint64_t(p[word + 1]) << 32);
}

public uint object_bytes(uint tris, uint verts, uint triangle_words)
{
    return (HEADER_BYTES + 12 * verts + 4 * triangle_words * tris + 15) & ~15u;
}

public uint corners_word(uint3 corners, uint triangle)
{
    return corners.x | (corners.y << 8) | (corners.z << 16) | (triangle << 24);
}

public uint3 word_corners(uint w)
{
    return uint3(w, w >> 8, w >> 16) & 0xff;
}

// Orders a cluster's triangles into its runs.
public uint sort_key(uint geometry)
{
    return ((geometry & TRANSPARENT) << 3) | ((geometry & 0xffffff) << 1) | (~geometry >> 31);
}
