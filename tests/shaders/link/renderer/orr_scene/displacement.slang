// The displacement link point, cut down to what the tests read.
module displacement;

public struct DisplacementInput
{
    float3 position;
    uint displacement;
    float3 normal;
    uint material;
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
    static bool displaced_normal(DisplacementInput i, out float3 normal)
    {
        normal = float3(0.0);
        return false;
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
