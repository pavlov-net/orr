// Lifts everything by more than its entry's reach, and says how long the segments may be, where
// points go and what their normals are: displacement id 3 in the suite's linked kernels, `lifted`
// in the tessellation tests. Segments of an entry with a user tag are as long as a curved surface
// allows.
import orr_scene.displacement;

public struct Lifted : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        return float3(0.0, 3.0, 0.0);
    }

    override static float longest_segment(SegmentInput i)
    {
        return i.user_tag != 0 ? sqrt(0.1 * i.error) : 0.22;
    }

    override static DisplacedPoint displaced_point(DisplacementInput i)
    {
        return { displace(i), float3(0.6, 0.8, 0.0), uint4(0) };
    }

    override static bool displaced_sphere(SegmentInput i, inout float3 center, inout float radius)
    {
        center.y += 3.0;
        return true;
    }
}
