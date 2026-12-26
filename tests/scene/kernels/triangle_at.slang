// `triangle_geometry` at one point of a facing triangle with corners at (0, 0, 0), (edge, 0, 0)
// and (0, edge, 0), under `diag(-size, size, size)`.
#include "orr_root.h"
import orr_pack.mesh;
import orr_shaders.packing;
import orr_scene.hit;

struct Root
{
    SceneRoot* scene;
    float4* out;              // the vertex color, the geometric and vertex normals, the side's material and whether it bounds an interior, the tangents of the base and the coat, then their frame normals
    float4 view;              // the ray's direction, then the section's material
    float4 color0;
    float4 color1;
    float4 color2;
    float4 point;             // barycentrics of corners 1 and 2, then the size and the edge
    uint tangents;            // with 1 + s, the mesh has tangents that follow uv set s, and normals that lean apart
    uint shows;               // the material the hit shows by `SurfaceInput.show`, or its side's for MATERIAL_NONE
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Root);

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    Corners t = Corners();
    t.position[1] = float3(root.point.w, 0.0, 0.0);
    t.position[2] = float3(0.0, root.point.w, 0.0);
    t.attributes[0].packed_color = pack_half4x16(root.color0);
    t.attributes[1].packed_color = pack_half4x16(root.color1);
    t.attributes[2].packed_color = pack_half4x16(root.color2);
    for (uint c = 0; c < 3; c++)
        t.attributes[c].packed_normal = oct_encode_snorm16(float3(0.0, 0.0, 1.0));
    if (root.tangents != 0)
    {
        t.tangent_set = root.tangents - 1;
        t.attributes[1].packed_normal = oct_encode_snorm16(normalize(float3(0.5, 0.0, 1.0)));
        t.attributes[2].packed_normal = oct_encode_snorm16(normalize(float3(0.0, -0.5, 1.0)));
        for (uint k = 0; k < 3; k++)
            t.attributes[k].packed_tangent = oct_encode_tangent(float3(0.6, 0.8, 0.0), -1.0);
    }
    // Uv set 1 is set 0 with its axes swapped.
    t.attributes[1].uv[0] = float2(1.0, 0.0);
    t.attributes[2].uv[0] = float2(0.0, 1.0);
    t.attributes[1].uv[1] = float2(0.0, 1.0);
    t.attributes[2].uv[1] = float2(1.0, 0.0);
    Placement pl = Placement();
    float size = root.point.z;
    pl.linear = float3x3(-size, 0.0, 0.0, 0.0, size, 0.0, 0.0, 0.0, size);
    SurfaceInput i = SurfaceInput();
    uint material = uint(root.view.w);
    triangle_geometry(i, t, root.tangents != 0 ? MESH_TANGENT : 0, root.scene, material, pl, root.point.xy, float2(0.0), float2(0.0), root.view.xyz, 1.0);
    root.out[0] = i.vertex_color;
    root.out[1] = float4(i.geometric_normal, 0.0);
    root.out[2] = float4(i.normal, 0.0);
    uint side = side_material(root.scene, material, i);
    root.out[3] = float4(float(side), crosses_interior(root.scene, material) ? 1.0 : 0.0, 0.0, 0.0);
    i.scene = root.scene;
    if (root.shows != MATERIAL_NONE)
        i.show(root.shows);
    root.out[4] = i.tangent;
    root.out[5] = i.coat_tangent;
    root.out[6] = float4(i.frame_normal, 0.0);
    root.out[7] = float4(i.coat_frame_normal, 0.0);
}
