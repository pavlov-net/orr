/// What a field takes from an app about the ground it grows on. The app writes a type that
/// implements `ISite` and links it from its build script as `LinkPoint::Site`, into the field's
/// kernels and those its geometry and surfaces are linked into. Without one the ground is level,
/// and grown all over.
///
/// A point is its x and z in the field's space: m from the field's origin, a world point the
/// field reports each frame. `data` is the address the app gave the frame.
module inputs;

/// What grows at a point.
public struct Cover
{
    public float density; ///< 0 to 1: the share of the candidate blades that stand
    public float height; ///< a factor on blade height, at most the field's `cover_height_max`
    public float palette; ///< the palette table's entry, from 0 to its last, continuous: a blade takes one of the two around it, the upper by the fraction
    public float dryness; ///< of the ground: 0 wet, 0.5 neutral, 1 dry
    public float above; ///< m: how far over `height` it is rooted, as on what lies on the ground; within `height_span`
}

/// The ground a field grows on.
public interface ISite
{
    /// The ground's height at `xz`: y in the field's space.
    static float height(uint64_t data, float2 xz);

    /// The lowest and the highest blades are rooted over the square `lo` to `hi`, as x and y:
    /// bounds, not samples. A tile's blades are culled by the box they give, so blades rooted
    /// outside them drop from view.
    static float2 height_span(uint64_t data, float2 lo, float2 hi);

    /// The ground's unit normal at `xz`, its up side. Read where grass takes the look of the stand about it.
    static float3 normal(uint64_t data, float2 xz);

    /// What grows at `xz`.
    static Cover cover(uint64_t data, float2 xz);

    /// An upper bound on `cover`'s density over the square `lo` to `hi`. A tile lists only
    /// the share of its candidates that the bound leaves, and none at 0, so a tight bound
    /// saves the work of blades that would not stand; 1 is always right.
    static float most(uint64_t data, float2 lo, float2 hi);
}
