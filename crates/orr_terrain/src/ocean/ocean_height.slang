// The ocean's displacement: moves the flat patches (`patches.slang`) onto the water.
module ocean_height;

import orr_scene.displacement;
import orr_shaders.math;
import orr_terrain.ocean.waves;

// How much longer than the finest the segments are at least, and how far the water may be off what they
// draw, over the longest they are where it is rough. A hit finds the waves' own normals whatever the
// triangles are, so they only have to be fine enough for the water's outlines.
static const float SHADED = 1.5;
static const float STRAYS = 0.25;

// m: the longest segments that draw the water where the screen asks for `error`.
float water_segment(OceanGpu* o, float error)
{
    precise float shaded = SHADED * error;
    precise float smooth = ocean_segment(o, STRAYS * error);
    return max(shaded, smooth);
}

/// The ocean as a displacement: links at `LinkPoint::Displacement`, for the patches of an
/// `OceanPatches` entry, whose uv is their chart point, m from the viewer's, and whose
/// material's consumer data is `OceanState::data`. Each generated vertex lies on the curved rest
/// surface, which its flat patch only comes near, moved by the cascades at the level its spacing
/// resolves.
public struct OceanDisplacement : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        float2 at = i.uv[0].uv;
        return moved(i, o, at, ocean_offset(o, at, water_segment(o, i.segment), i.previous != 0));
    }

    override static DisplacedPoint displaced_point(DisplacementInput i)
    {
        OceanGpu* o = (OceanGpu*)i.data;
        float2 at = i.uv[0].uv;
        OceanPoint p = ocean_point(o, at, water_segment(o, i.segment));
        ChartPoint r = chart_rest(o.center, o.curvature, at);
        float3 n = ocean_normal(p);
        DisplacedPoint d = DisplacedPoint();
        d.offset = moved(i, o, at, p.offset);
        d.normal = safe_normalize(r.along_x * n.x + r.up * n.y + r.along_z * n.z, r.up);
        return d;
    }

    override static float longest_segment(SegmentInput i)
    {
        return water_segment((OceanGpu*)i.data, i.error);
    }

    // From the patch to the surface point that rests at chart point `at`, `offset` m of the chart from there.
    static float3 moved(DisplacementInput i, OceanGpu* o, float2 at, float3 offset)
    {
        ChartPoint r = chart_rest(o.center, o.curvature, at);
        float3 d = offset * r.scale;
        float3 p = r.position + r.along_x * d.x + r.up * d.y + r.along_z * d.z;
        if (i.previous != 0)
            p = mul(o.before, float4(p, 1.0));
        return p - i.position;
    }
}
