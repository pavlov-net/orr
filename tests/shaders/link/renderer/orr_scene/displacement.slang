// The displacement link point, cut down to what the tests read.
module displacement;

public struct DisplacementInput
{
    float3 position;
    uint displacement;
    float3 normal;
    uint material;
}

public struct DisplacedPoint
{
    float3 offset;
    float3 normal;
    uint4 words;
}

public struct SegmentInput
{
    uint displacement;
    float error;
}

public interface IDisplacement
{
    static float3 displace(DisplacementInput i);
    static float longest_segment(SegmentInput i)
    {
        return i.error;
    }
    static DisplacedPoint displaced_point(DisplacementInput i)
    {
        DisplacedPoint p = DisplacedPoint();
        p.offset = displace(i);
        return p;
    }
    static bool displaced_sphere(SegmentInput i, inout float3 center, inout float radius)
    {
        return false;
    }
}

public struct TextureDisplacement : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        return i.normal * 0.5;
    }
}
