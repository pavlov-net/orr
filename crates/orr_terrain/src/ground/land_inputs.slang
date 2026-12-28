/// What the ground takes from an app: its height and what lies on it. The app writes a type that
/// implements `ILand` and links it from its build script as `LinkPoint::Land`, into the ground's
/// kernels and those its surface and displacement are linked into. Without one the ground is level,
/// and its first layer lies all over it.
///
/// A point is its x and z in the ground's space: m from the ground's origin, a world point the
/// ground reports each frame. `data` is the address the app gave the frame.
module land_inputs;

import orr_terrain.grass.inputs;

/// The most layers that lie at one point.
public static const uint LAND_LAYERS = 4;

/// The ground's surface at a point, without the relief of what lies on it.
public struct LandHeight
{
    float height; ///< m: y in the ground's space
    float2 slope; ///< how much it rises per m along x and z

    /// The unit normal, its up side.
    float3 normal()
    {
        return normalize(float3(-slope.x, 1.0, -slope.y));
    }
}

/// A point on the ground.
public struct LandPoint
{
    float2 xz;     ///< in the ground's space
    float height;  ///< m: y in the ground's space, of the land without the stones and blocks on it
    float3 normal; ///< unit, the way the ground faces there: the land, or a side of what stands on it
    float step;    ///< m: what is finer than this does not show
}

/// What lies at a point: some of the layers the ground was made with.
public struct LandCover
{
    vector<uint, LAND_LAYERS> layers;  ///< by index in the ground's table
    vector<float, LAND_LAYERS> shares; ///< how much of each, relative to the others; 0 for none
    float3 tint;                       ///< a factor on their base color, linear Rec.2020
    float wet;                 ///< how damp the ground is, 0 to 1
    float water;               ///< m: how high water stands over `LandPoint.height`; it is level, and shows where nothing reaches out of it
    Cover grass;               ///< what grows there, where a field of `orr_terrain.grass` grows on the land: `GrownGroundSurface` shows it where the field draws no blades
}

/// The land an app shows.
public interface ILand
{
    /// The surface at `xz`, read no finer than `step` m.
    static LandHeight height(uint64_t data, float2 xz, float step);

    /// How far the land's slopes about `xz` stray from `slope`, squared and averaged over about `step`
    /// m: those too fine to show there roughen the ground instead, as rocks and gullies do a far
    /// mountain. 0, as here, for a land whose `height` leaves nothing out.
    static float strays(uint64_t data, float2 xz, float step, float2 slope)
    {
        return 0.0;
    }

    /// What lies at `p`.
    static LandCover cover(uint64_t data, LandPoint p);

    /// Whether there is any land over the square `lo` to `hi`. The ground leaves out the patches
    /// that have none.
    static bool present(uint64_t data, float2 lo, float2 hi)
    {
        return true;
    }
}

/// The point of the land `L` at `xz`, read no finer than `step` m.
public LandPoint land_point<L : ILand>(uint64_t data, float2 xz, float step)
{
    LandHeight h = L.height(data, xz, step);
    LandPoint p = { xz, h.height, h.normal(), step };
    return p;
}

/// Dry and untinted ground with nothing on it: what a `cover` starts from.
public LandCover bare_cover()
{
    LandCover c = LandCover();
    c.tint = float3(1.0);
    c.water = -1e30;
    return c;
}
