// Ripples along the normal as a function of uv, whose vertices keep the uv they were displaced at:
// displacement id 1 in the suite's linked kernels, `ripple` in the tessellation tests.
import orr_scene.displacement;

public struct Ripple : IDisplacement
{
    static float3 displace(DisplacementInput i)
    {
        float h = 0.05 * sin(9.0 * i.uv[0].uv.x) * cos(7.0 * i.uv[0].uv.y);
        return i.normal * h;
    }

    override static DisplacedPoint displaced_point(DisplacementInput i)
    {
        return { displace(i), float3(0.0), uint4(asuint(i.uv[0].uv), i.material, 1) };
    }
}
