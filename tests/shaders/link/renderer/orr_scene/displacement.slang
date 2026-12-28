// The displacement link point, cut down to what the tests read.
module displacement;

public struct DisplacementInput
{
    float3 position;
    uint displacement;
    float3 normal;
    uint material;
}

public interface IDisplacement
{
    static float3 displace(DisplacementInput i);
}

public struct TextureDisplacement : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        return i.normal * 0.5;
    }
}
