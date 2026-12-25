/// What a field takes from an app about the ground it grows on. The app writes a module `site`
/// with a type `Site` that implements `ISite`, and builds the field's kernels and the kernels its
/// blades' surface is linked into with that module's folder as the import root `orr_terrain_site`.
///
/// A point is its x and z in the field's space: m from the field's origin, a world point the
/// field reports each frame. `data` is the address the app gave the frame.
module inputs;

/// What grows at a point.
public struct Cover
{
    public float density; ///< 0 to 1: the share of the blades that stand
    public float height; ///< a factor on blade height
    public float palette; ///< the palette table's entry, from 0 to its last, continuous: a blade takes one of the two around it, the upper by the fraction
    public float dryness; ///< of the ground: 0 wet, 0.5 neutral, 1 dry
}

/// The ground a field grows on.
public interface ISite
{
    /// The ground's height at `xz`: y in the field's space.
    static float height(uint64_t data, float2 xz);

    /// What grows at `xz`. Every ray that meets a blade asks it at the blade's root.
    static Cover cover(uint64_t data, float2 xz);

    /// A lower and an upper bound on `cover`'s density over the square `lo` to `hi`, as x and y.
    /// Where the upper is 0 no patch of blades is placed. Where the two are close a patch stands
    /// with the share of its blades that the cover has at its middle. Where they are more than half
    /// apart, as at the edge of a path, each blade a ray meets is tested against the cover at its
    /// root, which costs the ray more. 0 and 1 are always right.
    static float2 density_span(uint64_t data, float2 lo, float2 hi);
}
