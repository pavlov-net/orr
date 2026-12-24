// Jolt's debug geometry over a view: raster into a color and a depth target of the painter's own,
// then a compute pass that puts it on the view's display-linear image where the scene lets it show.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;

// Positions are relative to the camera. Colors are sRGB-encoded.
struct Triangle
{
    float3 vertices[3];
    uint color;
}

struct Line
{
    float3 ends[2];
    uint color;
}

struct Draw
{
    float4x4 clip_from_world;
    Triangle* triangles;
    Line* lines;
    // The target's extent, pixels.
    float width;
    float height;
    uint _pad0;
    uint _pad1;
}
ORR_ROOT(Draw);

struct Vertex
{
    float4 position : SV_Position;
    nointerpolation float4 color : COLOR0;
}

static const float SHAPE_OPACITY = 0.5;
static const float LINE_WIDTH = 2.0; // pixels

[shader("vertex")]
Vertex triangle_vertex(uint id : SV_VertexID)
{
    Triangle t = root.triangles[id / 3];
    float3 at = t.vertices[id % 3];
    // Lit from the camera, so that faces stand apart.
    float3 normal = cross(t.vertices[1] - t.vertices[0], t.vertices[2] - t.vertices[0]);
    float facing = abs(dot(unit_direction(normal), unit_direction(at)));
    Vertex v;
    v.position = mul(root.clip_from_world, float4(at, 1.0));
    v.color = float4(unpack_unorm4x8(t.color).rgb * lerp(0.4, 1.0, facing), SHAPE_OPACITY);
    return v;
}

// Two triangles along each line, as wide on the screen at any distance.
[shader("vertex")]
Vertex line_vertex(uint id : SV_VertexID)
{
    static const float2 CORNERS[6] = {
        float2(0.0, -1.0), float2(1.0, -1.0), float2(0.0, 1.0),
        float2(0.0, 1.0), float2(1.0, -1.0), float2(1.0, 1.0),
    };
    Line l = root.lines[id / 6];
    float2 corner = CORNERS[id % 6];
    float4 a = mul(root.clip_from_world, float4(l.ends[0], 1.0));
    float4 b = mul(root.clip_from_world, float4(l.ends[1], 1.0));
    // z is the near plane's distance at every point, w the point's.
    float near = a.z;
    float4 near_a = a.w < near ? lerp(a, b, saturate((near - a.w) / (b.w - a.w))) : a;
    float4 near_b = b.w < near ? lerp(b, a, saturate((near - b.w) / (a.w - b.w))) : b;
    Vertex v;
    v.color = float4(unpack_unorm4x8(l.color).rgb, 1.0);
    if (max(a.w, b.w) < near)
    {
        v.position = float4(0.0, 0.0, 0.0, 1.0);
        return v;
    }
    float2 extent = float2(root.width, root.height);
    float2 along = (near_b.xy / near_b.w - near_a.xy / near_a.w) * extent;
    float2 side = float2(-along.y, along.x) / max(length(along), 1e-6);
    v.position = corner.x == 0.0 ? near_a : near_b;
    v.position.xy += corner.y * side * (LINE_WIDTH / extent) * v.position.w;
    return v;
}

[shader("pixel")]
float4 pixel(Vertex v) : SV_Target
{
    return v.color;
}
