// The ground's displacement: moves the flat patches (`patches.slang`) onto the land's surface and what
// stands off it, and by the relief of what lies there.
module ground_height;

import orr_scene;
import orr_shaders.math;
import orr_terrain.ground.detail;
import orr_terrain.ground.layers;

public struct GroundHeight : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        GroundGpu* g = (GroundGpu*)i.data;
        GroundPoint p = ground_point(g, i.position.xz, spacing(i));
        // Segments are longer on the sides of blocks.
        float3 px, py;
        orthonormal_basis(p.out, px, py);
        px = p.over(p.land.step * px);
        py = p.over(p.land.step * py);
        Softness soft = ground_softness(g, p);
        Contest contest = Contest(-1.0);
        enter_layers(g, i.scene, p, px, py, soft, true, false, contest);
        float relief = max(contest.surface(soft), p.cover.water);
        return p.at + relief * p.out - i.position;
    }

    override static float longest_segment(SegmentInput i)
    {
        precise float2 middle = 0.5 * (i.from.xz + i.to.xz);
        precise float along = length(i.from.xz - i.to.xz);
        precise float shaded = SHADED * i.error;
        // Of a length along x and z.
        precise float smooth = detail_segment((GroundGpu*)i.data, middle, along, i.error);
        precise float stretched = length(i.from - i.to) / along;
        precise float land = smooth * stretched;
        return max(shaded, land);
    }

    // Without the layers' relief: their normal maps hold all of it.
    override static bool displaced_normal(DisplacementInput i, out float3 normal)
    {
        normal = ground_point((GroundGpu*)i.data, i.position.xz, spacing(i)).normal;
        return true;
    }

    override static bool displaced_sphere(SegmentInput i, inout float3 center, inout float radius)
    {
        GroundGpu* g = (GroundGpu*)i.data;
        GroundPoint p = ground_point(g, center.xz, radius);
        float highest = 0.0;
        for (uint k = 0; k < LAND_LAYERS; k++)
        {
            if (p.cover.shares[k] > 0.0)
                highest = max(highest, float(HIGHEST) * g.layers[p.cover.layers[k]].spread);
        }
        float2 slope = land_slope(p.land);
        // What a segment that long may be off by to each side of it, but no farther than the sides of
        // blocks and stones rise over it.
        precise float strays = min(2.0 * detail_error(g, center.xz, 2.0 * radius), STEEPEST * radius);
        center = p.at;
        radius = radius * sqrt(1.0 + dot(slope, slope)) + strays + max(highest, p.cover.water);
        return true;
    }
}

// How much longer than the finest the segments are at least. A hit finds the ground's own normals and
// layers whatever the triangles are, so they only have to be fine enough for its outlines and shadows.
static const float SHADED = 1.5;
// The most that the sides of blocks and stones rise off the land per m along it, but for the few
// places where those of several sizes meet.
static const float STEEPEST = 3.0;

// m: how far apart the vertices about one are. What is finer than that would only throw them up and
// down in turn.
float spacing(DisplacementInput i)
{
    return max(SHADED * i.segment, detail_segment((GroundGpu*)i.data, i.position.xz, 0.0, i.segment));
}

// How much the land rises per m along x and z.
float2 land_slope(LandPoint p)
{
    return -p.normal.xz / p.normal.y;
}
