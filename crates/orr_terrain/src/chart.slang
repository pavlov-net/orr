/// A flat chart of the surface that water rests at, a plane or a planet's sphere (`orr_terrain::Chart`):
/// where its points lie, and which way its axes and the zenith run there.
module chart;

import orr_shaders.fft;

/// The rest surface at a point of a chart, in a space whose origin lies on it at the chart's point the
/// others are relative to, with x and z along the chart's there and y the zenith.
public struct ChartPoint
{
    float3 position; ///< m
    float3 along_x;  ///< the unit direction the chart's x runs in there
    float3 up;       ///< the zenith there
    float3 along_z;  ///< the unit direction the chart's z runs in there
    float scale;     ///< m of the surface per m of the chart
}

// The complex quotient `a / b`.
float2 complex_div(float2 a, float2 b)
{
    return cmul(a, float2(b.x, -b.y)) / dot(b, b);
}

/// The rest surface at `at`, m from a point of the chart that lies at `center` times one over the
/// sphere's diameter, `curvature`; 0 for a plane.
///
/// A rotation of the sphere is a Moebius transform of its stereographic chart. The one that
/// brings the viewer's point $c$ to 0 takes $c + d$ to
/// $d / (1 + |c|^2 + \bar{c} d)$ in units of the diameter, which subtracts nothing.
public ChartPoint chart_rest(float2 center, float curvature, float2 at)
{
    float size = 1.0 + dot(center, center);
    float2 under = float2(size, 0.0) + cmul(float2(center.x, -center.y), at * curvature);
    // Where the point lies in the chart around the viewer's point.
    float2 w = complex_div(at, under);
    float2 c = w * curvature;
    float m = 1.0 + dot(c, c);
    ChartPoint r;
    r.position = float3(w.x, -curvature * dot(w, w), w.y) / m;
    r.up = float3(2.0 * c.x, 2.0 - m, 2.0 * c.y) / m;
    // The rotation that takes the viewer's zenith to this one's the short way.
    float3 both = r.up + float3(0.0, 1.0, 0.0);
    float3 x = float3(1.0, 0.0, 0.0) - both * c.x;
    float3 z = float3(0.0, 0.0, 1.0) - both * c.y;
    // The derivative of w turns the axes by its angle.
    float2 slope = complex_div(float2(size, 0.0), cmul(under, under));
    float stretch = length(slope);
    float2 turn = slope / stretch;
    r.along_x = x * turn.x + z * turn.y;
    r.along_z = z * turn.x - x * turn.y;
    r.scale = stretch / m;
    return r;
}

/// The chart's point, m from the one at `center`, whose place in the chart around that one is `w`, m:
/// what `chart_rest` undoes.
public float2 chart_from(float2 center, float curvature, float2 w)
{
    float size = 1.0 + dot(center, center);
    float2 under = float2(1.0, 0.0) - cmul(float2(center.x, -center.y), w * curvature);
    return complex_div(w * size, under);
}

/// The point `height` m over `level` m above the rest surface at `r`, in a space as `r`'s whose origin
/// lies `level` m above it.
public float3 chart_raised(ChartPoint r, float level, float height)
{
    // The two heights nearly cancel in y, so what is left is summed by itself.
    float3 lean = r.up - float3(0.0, 1.0, 0.0);
    lean.y = -0.5 * dot(lean, lean);
    return r.position + float3(0.0, height, 0.0) + lean * (level + height);
}

/// The chart's point under `p` of such a space, m from its origin's along the chart's x and z, and in y
/// the height of `p` over `level` m: what `chart_raised` at `chart_rest` undoes.
public float3 chart_lowered(float2 center, float curvature, float level, float3 p)
{
    // In the sphere's radii.
    float inverse = 2.0 * curvature;
    float y = p.y + level;
    float side = dot(p.xz, p.xz) * inverse;
    float up = 1.0 + y * inverse;
    float out = sqrt(up * up + side * inverse);
    float2 at = chart_from(center, curvature, p.xz * (2.0 / (out + up)));
    return float3(at.x, p.y + side / (out + up), at.y);
}

/// The zenith at `p` of such a space.
public float3 chart_up(float curvature, float level, float3 p)
{
    float inverse = 2.0 * curvature;
    return normalize(float3(p.x * inverse, 1.0 + (p.y + level) * inverse, p.z * inverse));
}
