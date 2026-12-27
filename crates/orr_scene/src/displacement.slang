/// The displacement link point. A consumer displacement is a type implementing
/// `IDisplacement`, linked at build time into the tessellate kernel, the only kernel that
/// displaces. `TextureDisplacement` moves points along their normal by the material's
/// displacement texture and serves id 0 and every id nothing links.
module displacement;

import orr_shaders.abi;
import orr_shaders.math;
__exported import orr_scene.material;
__exported import orr_scene.tables;

/// One point of a tessellated patch before displacement. Positions and normals are in the
/// entry's space.
public struct DisplacementInput
{
    float3 position;      ///< the undisplaced point, in the entry's space
    uint displacement;    ///< linked IDisplacement id; 0 = TextureDisplacement
    float3 normal;        ///< unit: interpolated from the patch's corners, or a subdivision copy's limit normal
    uint material;        ///< MaterialId
    float3x3 linear;      ///< what places the entry, last frame with `previous`
    float3x3 frame;       ///< with `framed`: what the heights pass through, `orr_pack::mesh::Frame` (symmetric)
    float3 tangent;       ///< unit: where u of the set the displacement texture reads grows, in the surface
    float3 bitangent;     ///< unit: where that set's t grows, in the surface
    UvFootprint uv[2];    ///< per uv set: uv and its change over `segment`; hardware filtering
    uint user;            ///< the patch's cluster word
    uint user_tag;        ///< the entry's
    uint previous;        ///< 1: last frame's surface, for motion
    uint framed;          ///< 1: the cook baked a transform into the points, `frame`
    float segment;        ///< the length the screen asks for there, in the entry's space: what is finer than it does not show
    SceneRoot* scene;     ///< the scene
    uint64_t data;        ///< the material's consumer data, else the scene's
}

/// A point of the displaced surface.
public struct DisplacedPoint
{
    float3 offset; ///< moves the undisplaced point onto it
    float3 normal; ///< the surface's unit normal there, in the entry's space, or zero where the type doesn't know it
    uint4 words;   ///< what the type leaves for the surface of the hits about it (`displaced_words`)
}

/// An edge of a tessellated patch before displacement. Its ends are in the entry's space.
public struct SegmentInput
{
    float3 from;       ///< one end
    uint displacement; ///< linked IDisplacement id; 0 = TextureDisplacement
    float3 to;         ///< the other
    uint user_tag;     ///< the entry's
    float error;       ///< how far off the displaced surface it may be drawn there, in the entry's space
    uint _pad;         ///< zero
    SceneRoot* scene;  ///< the scene
    uint64_t data;     ///< the material's consumer data, else the scene's
}

/// A consumer displacement, linked into the tessellate kernel.
public interface IDisplacement
{
    /// The offset that moves the point onto the displaced surface.
    static float3 displace(DisplacementInput i);

    /// How long the segments along an edge may be before their ends are displaced, in the entry's
    /// space, for what is drawn to lie within `error` of the displaced surface: above 0, and `error`
    /// itself by default. Longer where the surface is smooth, and shorter where the displacement
    /// pulls their ends apart.
    ///
    /// The patches on both sides of an edge ask, each with the ends in its own order and with its
    /// own material's `data`, and must get the same to the bit, or the surface has a crack there.
    static float longest_segment(SegmentInput i)
    {
        return i.error;
    }

    /// The point a vertex goes to: moved as `displace` moves it, with the surface's normal and words
    /// for its hits, where the type knows them. By default it knows neither, and the normal comes from
    /// the surface at four points around, each of which costs as much as the point itself.
    static DisplacedPoint displaced_point(DisplacementInput i)
    {
        DisplacedPoint p = DisplacedPoint();
        p.offset = displace(i);
        return p;
    }

    /// Makes the sphere of `radius` about `center`, in the entry's space, hold what the undisplaced
    /// points in it are moved to, where the type knows it. By default it doesn't, and the radius grows
    /// by the entry's `displacement_reach`. `i` is the edge the points lie about, or for those about a
    /// vertex, both its ends are there.
    ///
    /// orr dices what lies out of sight coarser, so the closer the sphere, the fewer triangles go to
    /// what isn't seen. As with `longest_segment`, every patch that asks must get the same to the bit.
    static bool displaced_sphere(SegmentInput i, inout float3 center, inout float radius)
    {
        return false;
    }
}

/// The material's displacement texture along the normal:
/// $\mathit{displacement\_scale} \times \mathit{texel} + \mathit{displacement\_offset}$, nothing
/// for materials without DISPLACED. MATERIAL_DISPLACED_TANGENT adds a height along the tangent and
/// one along the bitangent, read the same way. Heights are lengths of the entry's space, or with
/// `framed` of the space before the transform the cook baked into its points, which they pass
/// through `frame` from.
public struct TextureDisplacement : IDisplacement
{
    /// The material's displacement texture's offset at `i`, in the entry's space.
    static float3 displace(DisplacementInput i)
    {
        MaterialGpu* m = i.scene.materials + i.material;
        if ((m.flags & MATERIAL_DISPLACED) == 0)
            return float3(0.0);
        float h = material_texture(m, TEXTURE_DISPLACEMENT, i.uv, float4(0.0)).x;
        float height = m.displacement_scale * h + m.displacement_offset;
        float u = 0.0;
        float v = 0.0;
        bool across = (m.flags & MATERIAL_DISPLACED_TANGENT) != 0;
        if (across)
        {
            u = m.displacement_tangent[0] * material_texture(m, TEXTURE_DISPLACEMENT_U, i.uv, float4(0.0)).x + m.displacement_tangent[1];
            v = m.displacement_tangent[2] * material_texture(m, TEXTURE_DISPLACEMENT_V, i.uv, float4(0.0)).x + m.displacement_tangent[3];
        }
        if (i.framed == 0)
            return i.normal * height + i.tangent * u + i.bitangent * v;
        // `V unit(V n) h`; `V` is symmetric, so its rows are its columns.
        float3 move = mul(i.frame, unit_direction(mul(i.frame, i.normal), float3(0.0))) * height;
        if (across)
        {
            float3x3 inverse = linear_inverse(i.frame);
            move += framed_tangent(inverse, i.tangent, u) + framed_tangent(inverse, i.bitangent, v);
        }
        return move;
    }
}

// A height `h` along unit tangent `t` under a frame of inverse `inverse`: `t h / |inverse t|`.
// Uvs that span no surface leave `t` 0, which moves nothing, as does a frame that collapses an
// axis, which has no inverse.
float3 framed_tangent(float3x3 inverse, float3 t, float h)
{
    float k = length(mul(inverse, t));
    float3 move = t * (h / k);
    return k > 0.0 && all(isfinite(move)) ? move : float3(0.0);
}
