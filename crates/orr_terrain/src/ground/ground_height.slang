// The ground's displacement: moves the flat patches (`patches.slang`) onto the land's surface and what
// stands off it, and by the relief of what lies there. The patches stay flat around a planet too, whose
// curve is part of what moves them.
module ground_height;

import orr_scene;
import orr_shaders.math;
import orr_terrain.ground.detail;
import orr_terrain.ground.layers;

public struct GroundHeight : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        return displaced_point(i).offset;
    }

    // The normal is without the layers' relief: their normal maps hold all of it.
    override static DisplacedPoint displaced_point(DisplacementInput i)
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
        enter_layers(g, i.scene, p, Steps(px, py), soft, true, false, true, contest);
        float relief = max(contest.surface(soft), p.cover.water);
        float3 to = p.at + relief * p.out;
        float3 normal = p.normal;
        if (g.bent != 0)
        {
            ChartPoint r = ground_rest(g, to.xz);
            to = chart_raised(r, float(g.origin_y), to.y);
            normal = bent_direction(r, normal);
        }
        return { to - i.position, normal, kept_point(p, relief) };
    }

    override static float longest_segment(SegmentInput i)
    {
        precise float2 middle = 0.5 * (i.from.xz + i.to.xz);
        precise float along = length(i.from.xz - i.to.xz);
        precise float shaded = SHADED * i.error;
        // Of a length along x and z.
        precise float smooth = detail_segment((GroundGpu*)i.data, middle, along, STRAYS * i.error);
        precise float stretched = length(i.from - i.to) / along;
        precise float land = smooth * stretched;
        return max(shaded, land);
    }

    override static bool displaced_sphere(SegmentInput i, inout float3 center, inout float radius)
    {
        GroundGpu* g = (GroundGpu*)i.data;
        float water;
        GroundPoint p = ground_place(g, center.xz, radius, water);
        // What a segment that long may be off by to each side of it, but no farther than the sides of
        // blocks and stones rise over it.
        precise float strays = min(2.0 * detail_error(g, center.xz, 2.0 * radius), STEEPEST * radius);
        center = g.bent != 0 ? chart_raised(ground_rest(g, p.at.xz), float(g.origin_y), p.at.y) : p.at;
        radius = radius / p.land.normal.y + strays + max(g.relief, water);
        return true;
    }
}

// The most that the sides of blocks and stones rise off the land per m along it, but for the few
// places where those of several sizes meet.
static const float STEEPEST = 3.0;

// m: how far apart the vertices about one are. What is finer than that would only throw them up and
// down in turn.
float spacing(DisplacementInput i)
{
    return max(SHADED * i.segment, detail_segment((GroundGpu*)i.data, i.position.xz, 0.0, STRAYS * i.segment));
}
