/// The drawn link point. A drawn producer entry's opaque raster is not its batch: the consumer's
/// task and mesh stages derive triangles and draw them into a view's visibility buffer from the
/// view's opaque hook (`orr_scene.drawn_raster`), with nothing stored per triangle. A pixel
/// names its triangle by the word the stages gave its visible record and the triangle's index
/// in the record. The material resolve hands both to the entry's linked `IDrawn`, which derives
/// the triangle again, and shades it as it shades a producer cluster's triangle: through the
/// material's linked surface, with motion from where last frame drew the triangle. Rays never
/// meet drawn triangles; they meet the clusters the entry's kernel emits into its batch.
module drawn;

import orr_scene.tables;
import orr_scene.view;

/// The triangle a linked `IDrawn` derives.
public struct DrawnInput
{
    uint drawn;          ///< the entry's linked id
    uint entry;          ///< the producer entry
    uint user_tag;       ///< the entry's
    uint word;           ///< the visible record's, from `drawn_visible`
    uint primitive;      ///< the triangle in the record, below 128
    SceneRoot* scene;    ///< the scene
    ViewConstants* view; ///< the view the record was drawn for
    uint64_t data;       ///< the record's material's consumer data, else the scene's
}

/// One triangle a linked `IDrawn` derives, as its entry's mesh stage drew it.
public struct DrawnTriangle
{
    float3 position[3];  ///< relative to the entry's transform
    float3 previous[3];  ///< where last frame's draw placed the corners
    float3 normal[3];    ///< unit; a hit holds it as `oct_encode_snorm16` rounds it, as every normal of a mesh is
    float2 uv[3];        ///< per corner; both uv sets read it
    uint cluster_user;   ///< what a producer cluster's word is to the surface
    uint3 vertex_user;   ///< per corner
    /// m, entry space: how far the triangle lies from what rays trace of the entry at most; 0
    /// where the entry's clusters hold the same triangle. Rays leaving it start that far off
    /// it under `OriginPolicy::Default`.
    float error;
}

/// A consumer's drawn geometry, linked into the kernels that resolve drawn triangles.
public interface IDrawn
{
    /// Triangle `i.primitive` of the visible record with word `i.word`: the corners the mesh
    /// stage gave that primitive, in its order, and where it gave them last frame.
    static DrawnTriangle triangle(DrawnInput i);
}

/// Serves id 0 and every id nothing links.
public struct NoDrawn : IDrawn
{
    /// A zeroed triangle.
    static DrawnTriangle triangle(DrawnInput i)
    {
        return DrawnTriangle();
    }
}
