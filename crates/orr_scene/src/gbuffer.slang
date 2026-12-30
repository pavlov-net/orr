/// The G-buffer: what the material resolve writes per pixel, its packing, and
/// `load_gsurface`, which is how every later pass reads it.
///
/// Core targets: `a` RGBA32_UINT, `b` RG32_UINT, depth D32 (reverse Z, 0 = no geometry) and
/// motion RG16F (previous uv minus current uv, unjittered). The extended target `x`
/// (RGBA32_UINT) holds subsurface and lobe scalars where `GBUFFER_EXTENDED` is set, and `y`
/// (RGBA32_UINT) the coat, fuzz and thin film beside them where `GBUFFER_LAYERS` is.
module gbuffer;

import orr_shaders.abi;
import orr_color.transfer;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.turn;
import orr_pack.mesh;
import orr_scene.material;
import orr_scene.scene_may;
import orr_scene.tables;
import orr_scene.view;

/// `BsdfParams.flags`.
public static const uint BSDF_THIN_WALLED = 1 << 0;
public static const uint BSDF_COAT = 1 << 1;      ///< the coat lobe is on
public static const uint BSDF_FUZZ = 1 << 2;      ///< the fuzz lobe is on
public static const uint BSDF_THIN_FILM = 1 << 3; ///< the thin film is on
/// the specular lobe reads `specular_anisotropy`
public static const uint BSDF_ANISOTROPY = 1 << 4;
/// Set by `bsdf_collapse`.
public static const uint BSDF_COLLAPSED = 1 << 5;
/// The coat has a frame of its own: `coat_normal` and `coat_tangent_angle`.
public static const uint BSDF_COAT_FRAME = 1 << 6;

/// OpenPBR inputs at a shading point, linear Rec.2020 and absolute units.
public struct BsdfParams
{
    float3 base_color;           ///< $\mathit{base\_weight} \times \mathit{base\_color}$
    float metalness;             ///< 0 dielectric to 1 metal
    float3 specular_color;       ///< F0 tint of the specular lobe
    float specular_weight;       ///< scales the specular lobe
    float specular_roughness;    ///< 0 to 1
    float specular_anisotropy;   ///< 0 isotropic to 1
    float specular_ior;          ///< the dielectric's index of refraction
    float tangent_angle;         ///< rad: the anisotropy direction, from orthonormal_basis(n)'s tangent toward its bitangent
    float diffuse_roughness;     ///< 0 to 1
    float transmission_weight;   ///< 0 to 1: the share of the dielectric base that transmits
    float3 transmission_color;   ///< tint applied at the surface: thin-walled or zero depth; 1 when the interior medium carries the color
    /// 0 to 1: the share of the dielectric base that scatters below the surface
    float subsurface_weight;
    float3 subsurface_color;     ///< the subsurface albedo
    float subsurface_anisotropy; ///< Henyey-Greenstein g of the subsurface medium
    /// m, mean free path per channel ($\mathit{radius} \times \mathit{radius\_scale}$)
    float3 subsurface_radius;
    float coat_weight;           ///< 0 to 1, with BSDF_COAT
    float3 coat_color;           ///< the coat's transmission tint
    float coat_roughness;        ///< 0 to 1
    float coat_ior;              ///< the coat's index of refraction
    float coat_darkening;  ///< 0 to 1: how much the coat's internal reflection darkens the base
    float coat_anisotropy;       ///< 0 isotropic to 1
    float coat_tangent_angle;    ///< rad: as `tangent_angle`, from orthonormal_basis(coat_normal)'s tangent
    float3 coat_normal;          ///< unit, with BSDF_COAT_FRAME
    float fuzz_weight;           ///< 0 to 1, with BSDF_FUZZ
    float3 fuzz_color;           ///< the fuzz albedo
    float fuzz_roughness;        ///< 0 to 1
    float thin_film_weight;      ///< 0 to 1, with BSDF_THIN_FILM
    float thin_film_thickness;   ///< nm
    float thin_film_ior;         ///< the film's index of refraction
    float3 emission;             ///< any units; `Bsdf.emission_layer` attenuates it by the coat and fuzz
    uint flags;                  ///< BSDF_*: the lobes that are on and thin-walled geometry
}

/// `GSurface.flags`, stored in `a.w`'s top byte.
public static const uint GBUFFER_THIN_TWO_SIDED = 1 << 0;
public static const uint GBUFFER_UNLIT = 1 << 1;  ///< shows its emission only; paths end here
/// target `x` holds this pixel's subsurface and lobe scalars
public static const uint GBUFFER_EXTENDED = 1 << 2;
public static const uint GBUFFER_SUBSURFACE = 1 << 3;  ///< the pixel scatters below its surface
/// target `y` holds this pixel's coat, fuzz and thin film
public static const uint GBUFFER_LAYERS = 1 << 4;
[Host] public static const uint GBUFFER_ORIGIN_SHIFT = 5;     ///< the bit where the ORIGIN_* policy starts
public static const uint GBUFFER_ORIGIN_MASK = 3 << 5; ///< the ORIGIN_* policy's bits
/// a strand whose material scatters as hair (`MaterialGpu.hair`): `GSurface.strand` is its axis
public static const uint GBUFFER_HAIR = 1 << 7;

/// Ray origin policies, in `GSurface.flags` at GBUFFER_ORIGIN_SHIFT.
public static const uint ORIGIN_DEFAULT = 0;
public static const uint ORIGIN_SURFACE = 1;   ///< raster and traced geometry coincide
public static const uint ORIGIN_TRIANGLE = 2;  ///< offset from the visible triangle's plane
/// A strand's round surface, which rays and pixels meet where it is, whatever its entry and its
/// material ask for: hair is too thin for the others' clearance.
[Host] public static const uint ORIGIN_STRAND = 3;

/// One shaded pixel.
public struct GSurface
{
    BsdfParams bsdf;         ///< the material's inputs at this point
    float3 position;         ///< render space, any depth offset applied
    float3 normal;           ///< unit shading normal, toward the viewer's side
    float3 geometric_normal; ///< unit, on the shading normal's side
    float raster_error;      ///< m: an upper bound on the raster LOD error; 0 = none
    uint flags;              ///< GBUFFER_* and the origin policy
    uint instance;           ///< the visible triangle: instance slot,
    uint cluster;            ///< its id in `SceneRoot.clusters`, a producer entry's cluster (at a ray's hit on a strand the segment), or NO_CLUSTER on a drawn triangle,
    uint element;            ///< the element of the copy's mesh that places the cluster, NO_ELEMENT for others,
    uint primitive;          ///< triangle in the cluster
    uint material;           ///< its MaterialId, or MATERIAL_NONE
    float4 medium_point;     ///< uv sets 0 and 1, where a medium entered here reads: `material_medium`
    /// With GBUFFER_HAIR, along the strand from its root to its tip, as long as its radius here, m
    float3 strand;
}

/// A cluster the raster drew this view, or what a pixel's camera ray hit: the visibility buffer
/// names it by its index in `GBufferGpu.clusters`. `load_visible` reads it.
public struct VisibleClusterGpu
{
    uint instance;           ///< the slot copy or the producer entry's PTLAS index; with VISIBLE_TRACED the PTLAS instance hit
    uint cluster;            ///< its id in `SceneRoot.clusters`; a producer entry's cluster, splat or group of strands; a drawn record's word
    uint material;           ///< its MaterialId in the bits of VISIBLE_MATERIAL, and VISIBLE_* flags
    uint element;            ///< the element of its copy's mesh that places it, a shape's cluster; NO_ELEMENT for others, and for a splat its light (`splat_blend`) as rgb9e5
}

/// The bits of `VisibleClusterGpu.material` that hold the MaterialId.
[Host] public static const uint VISIBLE_MATERIAL = (1u << 27) - 1;
/// Of a producer cluster: both raster paths draw it, the software raster its triangles whose screen
/// rect fits `software_limit` and the hardware path the others.
[Host] public static const uint VISIBLE_BY_SIZE = 1u << 27;
/// A drawn entry's record (`orr_scene.drawn_raster`): no cluster of its batch.
public static const uint VISIBLE_DRAWN = 1u << 28;
/// A strand cluster wide enough on screen that its ribbons keep only the pixels whose rays meet the
/// strand, each at the depth it meets it at.
public static const uint VISIBLE_WIDE = 1u << 29;
/// A camera ray's hit, on the record rays trace of its copy.
[Host] public static const uint VISIBLE_TRACED = 1u << 30;
/// With VISIBLE_TRACED: the PTLAS instance hit holds the cluster posed.
public static const uint VISIBLE_POSED = 1u << 31;

/// The visible cluster `cluster` of `instance`, with VISIBLE_* `flags`.
public VisibleClusterGpu visible_cluster(uint instance, uint cluster, uint material, uint element, uint flags)
{
    VisibleClusterGpu c;
    c.instance = instance;
    c.cluster = cluster;
    c.material = (material & VISIBLE_MATERIAL) | flags;
    c.element = element;
    return c;
}

/// The slot copy of visible cluster `c`, or its producer entry's PTLAS index.
public uint visible_instance(SceneRoot* s, VisibleClusterGpu c)
{
    uint copy = c.instance;
    if ((c.material & VISIBLE_TRACED) != 0)
        hit_copy(s, c.instance, copy);
    return copy;
}

/// The MaterialId of visible cluster `c`.
public uint visible_material(VisibleClusterGpu c)
{
    return c.material & VISIBLE_MATERIAL;
}

/// `GSurface.cluster` of a drawn triangle, which no cluster holds.
public static const uint NO_CLUSTER = 0xffffffffu;

/// Visibility buffer words: reverse-Z f32 depth in the high word, and in the low one the triangle
/// (7 bits) below what the pixel shows (25 bits). From VISIBILITY_DRAWN on that is a visible cluster
/// the raster drew, by its place among the drawn ones. Below, it is what the pixel's own camera ray
/// hit, whose visible cluster is the pixel's, by the surface bins of the front and the back of its
/// material (8 bits each). 0 = no geometry.
[Host] static const uint VISIBLE_CLUSTER_SHIFT = 7;
/// The 25 bits of the first visible cluster the raster drew: above every camera ray's, so that a
/// drawn cluster wins a pixel from a ray's hit at the same depth.
[Host] static const uint VISIBILITY_DRAWN = 1u << 16;
/// How many of a view's drawn visible clusters the words can name.
[Host] public static const uint VISIBLE_DRAWN_MAX = (1u << 25) - VISIBILITY_DRAWN;

uint64_t depth_word(float depth, uint shown)
{
    return (uint64_t(asuint(depth)) << 32) | uint64_t(shown);
}

/// The first visible cluster the raster draws in a view of G-buffer `g`: the ones before it are a
/// traced view's pixels'.
public uint first_drawn(GBufferGpu g)
{
    return g.traced != 0 ? g.extent.x * g.extent.y : 0;
}

/// The visibility word of a pixel at reverse-Z `depth` showing triangle `triangle` of the view's
/// drawn visible cluster `drawn`, counted from `first_drawn`.
public uint64_t visibility_word(float depth, uint drawn, uint triangle)
{
    return depth_word(depth, ((VISIBILITY_DRAWN + drawn) << VISIBLE_CLUSTER_SHIFT) | triangle);
}

/// The visibility word of a pixel whose camera ray hit triangle `triangle` of the pixel's own visible
/// cluster at reverse-Z `depth`, on a material whose front and back show surfaces of bins `bins`.
public uint64_t camera_word(float depth, uint triangle, uint2 bins)
{
    return depth_word(depth, (((bins.y << 8) | bins.x) << VISIBLE_CLUSTER_SHIFT) | triangle);
}

/// The surface bins of the front and the back of the material that visibility word `w` shows; false
/// where the raster drew it, whose visible cluster names the material.
public bool visibility_bins(uint64_t w, out uint2 bins)
{
    uint shown = uint(w) >> VISIBLE_CLUSTER_SHIFT;
    bins = uint2(shown, shown >> 8) & 0xff;
    return shown < VISIBILITY_DRAWN;
}

/// The reverse-Z depth of visibility word `w`.
public float visibility_depth(uint64_t w)
{
    return asfloat(uint(w >> 32));
}

/// The visible cluster, in `g.clusters`, of `w`, the visibility word of the pixel at `index` in rows
/// of `g.extent.x`.
public uint visibility_cluster(GBufferGpu g, uint index, uint64_t w)
{
    uint shown = uint(w) >> VISIBLE_CLUSTER_SHIFT;
    return shown < VISIBILITY_DRAWN ? index : first_drawn(g) + shown - VISIBILITY_DRAWN;
}

/// The triangle, in its visible cluster, of visibility word `w`.
public uint visibility_triangle(uint64_t w)
{
    return uint(w) & 127;
}

/// A depth pyramid, as kernels that test against it read it.
public struct Hzb
{
    TextureIndex depths; ///< R32F: farthest reverse-Z depth per texel; IMAGE_NONE for none
    uint mips;           ///< mips of `depths`
}

/// One view's G-buffer for later passes.
public struct GBufferGpu
{
    uint64_t* visibility;    ///< one word per pixel in rows of extent.x
    VisibleClusterGpu* clusters; ///< the visible clusters `visibility` words name
    uint* origins;           ///< `origin_word` per pixel in rows of extent.x, where it has geometry
    TextureIndex depth;      ///< D32, sampled
    TextureIndex a;           ///< core target `a`, RGBA32_UINT
    TextureIndex b;           ///< core target `b`, RG32_UINT
    TextureIndex x;          ///< IMAGE_NONE while no resident material needs it
    TextureIndex y;          ///< with `x`
    TextureIndex motion;      ///< RG16F: previous uv minus current uv, unjittered
    Hzb hzb;                 ///< the view's, mip 0 at extent
    uint2 extent;             ///< pixels
    /// Per LAYER_TILE pixel tile in rows of extent.x / LAYER_TILE rounded up: nonzero where a
    /// dielectric or presence cluster lies in front of the opaque depth. Then one word,
    /// nonzero when such a cluster may lie between the eye and the near plane. Null where
    /// nothing marked them.
    uint* layer_tiles;
    /// 1 where the view traced its camera rays (`camera.slang`), so its surfaces are those rays
    /// meet: its first visible clusters are its pixels', one each in rows of `extent.x`, and its
    /// raster's lists hold particle and smoke clusters alone.
    uint traced;
    /// R16F: the linear depth in m that what a pixel shows had in the last frame's view, less its
    /// depth now; 0 for the sky. IMAGE_NONE for a view that keeps none.
    WImage2D<float> depth_change;
    /// RGBA32_UINT: `pack_turn` of the path of what a pixel shows, in view space and in units of its
    /// view depth, where `turning` says that path bends while the shutter is open; nothing elsewhere.
    /// IMAGE_NONE for a view without motion blur.
    WImage2D<uint4> turns;
    uint _pad;                ///< zero
    /// The pixels of `turns` that hold a turn: a word above 0 where any does, then a bit for each in rows
    /// of `extent.x` (`turning_word`). Null without `turns`.
    uint* turning;
}

/// The word of `GBufferGpu.turning` that holds the bit of the pixel at `index`, its row times the
/// extent's width plus its column, which is bit `index % 32`.
public uint turning_word(uint index)
{
    return 1 + index / 32;
}

/// Whether the `GBufferGpu.turning` of a view `width` pixels wide says that `pixel` holds a turn.
public bool holds_turn(uint* turning, uint width, uint2 pixel)
{
    uint index = pixel.y * width + pixel.x;
    return (turning[turning_word(index)] & (1u << (index % 32))) != 0;
}

/// Says there that `pixel` holds a turn.
public void mark_turn(uint* turning, uint width, uint2 pixel)
{
    uint index = pixel.y * width + pixel.x;
    InterlockedOr(turning[turning_word(index)], 1u << (index % 32));
    if (turning[0] == 0)
        InterlockedOr(turning[0], 1u);
}

/// Says there that `pixel` holds none.
public void drop_turn(uint* turning, uint width, uint2 pixel)
{
    uint index = pixel.y * width + pixel.x;
    InterlockedAnd(turning[turning_word(index)], ~(1u << (index % 32)));
}

/// Stores `turn`, a packed turn or 0 for none, as `pixel`'s in `g.turns`, which held none.
public void store_turn(GBufferGpu g, uint2 pixel, uint4 turn)
{
    if (!turns(turn))
        return;
    g.turns.store(pixel, turn);
    mark_turn(g.turning, g.extent.x, pixel);
}

/// Stores `turn` in place of the one `pixel` may hold.
public void replace_turn(GBufferGpu g, uint2 pixel, uint4 turn)
{
    if (turns(turn))
        store_turn(g, pixel, turn);
    else if (g.turning[0] != 0)
        drop_turn(g.turning, g.extent.x, pixel);
}

/// Pixels per side of a `GBufferGpu.layer_tiles` tile.
public static const uint LAYER_TILE = 8;

/// The tiles in a row of `GBufferGpu.layer_tiles` at `extent`.
public uint layer_tile_columns(uint2 extent)
{
    return (extent.x + LAYER_TILE - 1) / LAYER_TILE;
}

/// The tiles of `GBufferGpu.layer_tiles` at `extent`.
public uint layer_tile_count(uint2 extent)
{
    return layer_tile_columns(extent) * ((extent.y + LAYER_TILE - 1) / LAYER_TILE);
}

/// The index of the tile holding `pixel`.
public uint layer_tile(uint2 extent, uint2 pixel)
{
    return (pixel.y / LAYER_TILE) * layer_tile_columns(extent) + pixel.x / LAYER_TILE;
}

/// A pixel's G-buffer words, as `GBufferGpu`'s `a`, `b`, `x` and `y` hold them.
public struct GBufferWords
{
    uint4 a; ///< core target `a`
    uint2 b; ///< core target `b`
    uint4 x; ///< extended target `x`, with GBUFFER_EXTENDED
    uint4 y; ///< layers target `y`, with GBUFFER_LAYERS
}

/// Whether `s` is a strand that scatters as hair does, by its material's `MaterialGpu.hair` in
/// place of `GSurface.bsdf`, of which hair takes the base color and the emission.
public bool gsurface_hair(GSurface s)
{
    return may2(MAY2_HAIR) && (s.flags & GBUFFER_HAIR) != 0;
}

uint rgb8(float3 c)
{
    float3 e = srgb_encode(saturate(c));
    return pack_unorm8(e.x) | (pack_unorm8(e.y) << 8) | (pack_unorm8(e.z) << 16);
}

float3 from_rgb8(uint v)
{
    return srgb_decode(float3(unpack_unorm8(v), unpack_unorm8(v >> 8), unpack_unorm8(v >> 16)));
}

// The base color: 10 bits of each channel's cube root. Saturated 8-bit Rec.709 colors put
// their minor Rec.2020 channels in the darks, where the root's steps are fine enough that no
// two levels of such a color share a code.
uint base_color_code(float3 c)
{
    uint3 q = uint3(round(pow(saturate(c), 1.0 / 3.0) * 1023.0));
    return q.x | (q.y << 10) | (q.z << 20);
}

float3 base_color_from_code(uint v)
{
    float3 r = float3(uint3(v, v >> 10, v >> 20) & 1023) / 1023.0;
    return r * r * r;
}

// 8 bits of t = (n - 1) / (n + 1), sqrt(F0) from air with its sign, over every IOR: Fresnel
// reaches 1 toward both 0 and infinity. Codes 16 to 201 hold IOR 1 to 3, finest, and the rest
// IOR 0 to 1 and 3 up. The steps put IOR 1.5, the usual default, exactly on code 90.
uint ior_code(float ior)
{
    float t = 1.0 - 2.0 / (max(ior, 0.0) + 1.0);
    return uint(round(t < 0.0 ? 16.0 * (t + 1.0) : t < 0.5 ? 16.0 + 370.0 * t : 201.0 + 108.0 * (t - 0.5))) & 255;
}

float ior_from_code(uint code)
{
    float c = float(code & 255);
    float t = c < 16.0 ? c / 16.0 - 1.0 : c < 201.0 ? (c - 16.0) / 370.0 : 0.5 + (c - 201.0) / 108.0;
    return (1.0 + t) / max(1.0 - t, 1e-4);
}

// The power of two a specular weight stores under: OpenPBR limits it only by 1 / F0. A weight
// up to 1 has exponent 0.
uint weight_exponent(float weight)
{
    return weight > 1.0 ? uint(min(ceil(log2(weight)), 31.0)) : 0;
}

// 5 bits: 0 = none, else the error is at most 2^(e - 21) m.
uint raster_error_code(float error)
{
    if (!(error > 0.0))
        return 0;
    return uint(clamp(ceil(log2(error)) + 21.0, 1.0, 31.0));
}

float raster_error_from_code(uint e)
{
    return e == 0 ? 0.0 : exp2(float(e) - 21.0);
}

/// A pixel's origin word: in the low 8 bits the `coordinate_scale` of its visible primitive, as
/// the power of two at or above it, 0 for none; in the high 24 the depth offset, m along the
/// pixel's ray from the primitive's plane to the surface the depth target holds, rounded to 15
/// mantissa bits.
public uint origin_word(float scale, float depth_offset)
{
    uint code = scale > 0.0 ? uint(clamp(ceil(log2(scale)) + 128.0, 1.0, 255.0)) : 0;
    return ((asuint(depth_offset) + 0x80u) & 0xffffff00u) | code;
}

/// The coordinate scale origin word `w` holds; 0 for none.
public float origin_word_scale(uint w)
{
    uint code = w & 255;
    return code == 0 ? 0.0 : exp2(float(code) - 128.0);
}

/// The depth offset origin word `w` holds, m.
public float origin_word_offset(uint w)
{
    return asfloat(w & 0xffffff00u);
}

// The anisotropy direction is symmetric under a half turn: 8 bits over [0, pi).
uint angle_code(float a)
{
    return uint(round(frac(a / PI) * 256.0)) & 255;
}

float angle_from_code(uint c)
{
    return float(c & 255) / 256.0 * PI;
}

// 12 bits per axis of `n` in octahedral form, codes 1 to 4095 for -1 to 1 with 0 on 2048, so
// every axis direction is exact. No axis takes code 0, which leaves 0 to say there is no
// such normal.
uint oct_code(float3 n)
{
    uint2 q = uint2(int2(round(oct_wrap(n) * 2047.0)) + 2048);
    return q.x | (q.y << 12);
}

float3 oct_from_code(uint c)
{
    return oct_unwrap((float2(c & 4095, (c >> 12) & 4095) - 2048.0) / 2047.0);
}

// 8 bits of a GGX roughness's square root, so that steps in alpha = roughness^2 shrink with
// it where the lobe is sharp.
uint roughness_code(float r)
{
    return pack_unorm8(sqrt(saturate(r)));
}

float roughness_from_code(uint c)
{
    float s = unpack_unorm8(c);
    return s * s;
}

// Whether `s` holds a coat, fuzz or thin film.
bool gsurface_layered(GSurface s)
{
    BsdfParams p = s.bsdf;
    return p.coat_weight > 0.0 || p.fuzz_weight > 0.0 || p.thin_film_weight > 0.0;
}

/// Whether `s` needs the extended targets.
bool gsurface_extended(GSurface s)
{
    BsdfParams p = s.bsdf;
    return p.subsurface_weight > 0.0 || gsurface_layered(s) || p.specular_anisotropy > 0.0;
}

/// Packs `s`. Emission is stored as given (the resolve pre-exposes it). `extended` false
/// drops what only the extended targets hold.
public GBufferWords encode_gsurface(GSurface s, bool extended)
{
    BsdfParams p = s.bsdf;
    uint flags = s.flags & (GBUFFER_UNLIT | GBUFFER_ORIGIN_MASK | GBUFFER_HAIR);
    bool hair = gsurface_hair(s);
    bool thin = (p.flags & BSDF_THIN_WALLED) != 0;
    if (thin)
        flags |= GBUFFER_THIN_TWO_SIDED;
    bool sss = p.subsurface_weight > 0.0;
    if (extended && gsurface_extended(s))
    {
        flags |= GBUFFER_EXTENDED;
        if (sss && !thin)
            flags |= GBUFFER_SUBSURFACE;
        if (gsurface_layered(s))
            flags |= GBUFFER_LAYERS;
    }
    GBufferWords w;
    w.a.x = base_color_code(p.base_color);
    w.a.y = oct_encode_snorm16(s.normal);
    w.a.z = pack_rgb9e5(max(p.emission, 0.0));
    uint exponent = weight_exponent(p.specular_weight);
    w.a.w = pack_unorm8(p.metalness) | (pack_unorm8(p.specular_weight * exp2(-float(exponent))) << 8) | (ior_code(p.specular_ior) << 16) | (flags << 24);
    float3 sc = srgb_encode(saturate(p.specular_color));
    uint3 s7 = uint3(round(sc * 127.0));
    w.b.x = s7.x | (s7.y << 7) | (s7.z << 14) | (raster_error_code(s.raster_error) << 21) | (exponent << 26);
    // Hair reads none of the lobes: the strand's direction takes the bits of two weights, as its
    // angle about the normal as stored, and its radius the specular color's and the exponent's. Rays
    // start across the strand by the radius, so it keeps 20 significant bits.
    if (hair)
    {
        uint radius = (asuint(length(s.strand)) + 8) >> 4;
        float3 tangent;
        float3 bitangent;
        orthonormal_basis(oct_decode_snorm16(w.a.y), tangent, bitangent);
        float turns = atan2(dot(s.strand, bitangent), dot(s.strand, tangent)) * INV_TWO_PI;
        w.a.w = (uint(round(frac(turns) * 65536.0)) & 0xffff) | (flags << 24);
        w.b.x = (radius & 0x1fffff) | (raster_error_code(s.raster_error) << 21) | ((radius >> 21) << 26);
    }
    w.b.y = (oct_encode_snorm8(s.geometric_normal) & 0xffff) | (pack_unorm8(p.diffuse_roughness) << 16) | (roughness_code(p.specular_roughness) << 24);
    w.x = uint4(0);
    w.y = uint4(0);
    if ((flags & GBUFFER_EXTENDED) != 0)
    {
        w.x.x = rgb8(p.subsurface_color) | (pack_snorm8(p.subsurface_anisotropy) << 24);
        w.x.y = pack_rgb9e5(max(p.subsurface_radius, 0.0));
        w.x.z = pack_unorm8(p.coat_weight) | (roughness_code(p.coat_roughness) << 8) | (ior_code(p.coat_ior) << 16) | (pack_unorm8(p.fuzz_weight) << 24);
        w.x.w = pack_unorm8(p.fuzz_roughness) | (pack_unorm8(p.specular_anisotropy) << 8) | (angle_code(p.tangent_angle) << 16) | (pack_unorm8(p.subsurface_weight) << 24);
    }
    if ((flags & GBUFFER_LAYERS) != 0)
    {
        w.y.x = rgb8(p.coat_color) | (pack_unorm8(p.coat_darkening) << 24);
        w.y.y = rgb8(p.fuzz_color) | (pack_unorm8(p.coat_anisotropy) << 24);
        if ((p.flags & BSDF_COAT_FRAME) != 0)
            w.y.z = oct_code(p.coat_normal) | (angle_code(p.coat_tangent_angle) << 24);
        // The top half of a float, which holds any thickness a film can state.
        uint thickness = pack_top16(p.thin_film_thickness);
        w.y.w = pack_unorm8(p.thin_film_weight) | (ior_code(p.thin_film_ior) << 8) | (thickness << 16);
    }
    return w;
}

/// Unpacks what the words hold. Position, the visible triangle and the material are left 0.
public GSurface decode_gsurface(GBufferWords w)
{
    GSurface s;
    BsdfParams p;
    uint flags = w.a.w >> 24;
    s.flags = flags;
    p.base_color = base_color_from_code(w.a.x);
    p.specular_roughness = roughness_from_code(w.b.y >> 24);
    s.normal = oct_decode_snorm16(w.a.y);
    p.emission = unpack_rgb9e5(w.a.z);
    p.metalness = unpack_unorm8(w.a.w);
    p.specular_weight = unpack_unorm8(w.a.w >> 8) * exp2(float((w.b.x >> 26) & 31));
    p.specular_ior = ior_from_code(w.a.w >> 16);
    p.specular_color = srgb_decode(float3(uint3(w.b.x, w.b.x >> 7, w.b.x >> 14) & 127) / 127.0);
    s.raster_error = raster_error_from_code((w.b.x >> 21) & 31);
    s.geometric_normal = oct_decode_snorm8(w.b.y & 0xffff);
    p.diffuse_roughness = unpack_unorm8(w.b.y >> 16);
    p.transmission_weight = 0.0;
    p.transmission_color = float3(1.0);
    bool thin = (flags & GBUFFER_THIN_TWO_SIDED) != 0;
    p.flags = thin ? BSDF_THIN_WALLED : 0;
    p.subsurface_weight = 0.0;
    p.subsurface_color = float3(0.0);
    p.subsurface_anisotropy = 0.0;
    p.subsurface_radius = float3(0.0);
    p.coat_weight = 0.0;
    p.coat_roughness = 0.0;
    p.coat_ior = 1.5;
    p.fuzz_weight = 0.0;
    p.fuzz_roughness = 0.5;
    p.specular_anisotropy = 0.0;
    p.tangent_angle = 0.0;
    p.coat_color = float3(1.0);
    p.fuzz_color = float3(1.0);
    p.coat_darkening = 1.0;
    p.coat_anisotropy = 0.0;
    p.coat_tangent_angle = 0.0;
    p.coat_normal = s.normal;
    p.thin_film_weight = 0.0;
    p.thin_film_thickness = 0.0;
    p.thin_film_ior = 1.4;
    if ((flags & GBUFFER_EXTENDED) != 0)
    {
        p.coat_weight = unpack_unorm8(w.x.z);
        p.coat_roughness = roughness_from_code(w.x.z >> 8);
        p.coat_ior = ior_from_code(w.x.z >> 16);
        p.fuzz_weight = unpack_unorm8(w.x.z >> 24);
        p.fuzz_roughness = unpack_unorm8(w.x.w);
        p.specular_anisotropy = unpack_unorm8(w.x.w >> 8);
        p.tangent_angle = angle_from_code(w.x.w >> 16);
        p.subsurface_weight = unpack_unorm8(w.x.w >> 24);
        p.subsurface_anisotropy = unpack_snorm8(w.x.x >> 24);
        p.subsurface_color = p.subsurface_weight > 0.0 ? from_rgb8(w.x.x) : float3(0.0);
        p.subsurface_radius = unpack_rgb9e5(w.x.y);
        if (p.coat_weight > 0.0)
            p.flags |= BSDF_COAT;
        if (p.fuzz_weight > 0.0)
            p.flags |= BSDF_FUZZ;
        if (p.specular_anisotropy > 0.0)
            p.flags |= BSDF_ANISOTROPY;
    }
    if ((flags & GBUFFER_LAYERS) != 0)
    {
        p.coat_color = from_rgb8(w.y.x);
        p.coat_darkening = unpack_unorm8(w.y.x >> 24);
        p.fuzz_color = from_rgb8(w.y.y);
        p.coat_anisotropy = unpack_unorm8(w.y.y >> 24);
        if ((w.y.z & 0xffffff) != 0)
        {
            p.coat_normal = oct_from_code(w.y.z);
            p.coat_tangent_angle = angle_from_code(w.y.z >> 24);
            p.flags |= BSDF_COAT_FRAME;
        }
        p.thin_film_weight = unpack_unorm8(w.y.w);
        p.thin_film_ior = ior_from_code(w.y.w >> 8);
        p.thin_film_thickness = unpack_top16(w.y.w >> 16);
        if (p.thin_film_weight > 0.0)
            p.flags |= BSDF_THIN_FILM;
    }
    s.strand = float3(0.0);
    if (gsurface_hair(s))
    {
        float3 tangent;
        float3 bitangent;
        orthonormal_basis(s.normal, tangent, bitangent);
        float angle = float(w.a.w & 0xffff) / 65536.0 * TWO_PI;
        float radius = asfloat(((w.b.x & 0x1fffff) | ((w.b.x >> 26) << 21)) << 4);
        s.strand = radius * normalize(cos(angle) * tangent + sin(angle) * bitangent);
        // A strand is as round as its normal says.
        s.geometric_normal = s.normal;
        p.metalness = 0.0;
        p.specular_weight = 1.0;
        p.specular_ior = 1.5;
        p.specular_color = float3(1.0);
    }
    s.bsdf = p;
    s.position = float3(0.0);
    s.instance = 0;
    s.cluster = 0;
    s.element = 0;
    s.primitive = 0;
    s.material = 0;
    s.medium_point = NO_MEDIUM_POINT;
    return s;
}

/// The origin policy of `s`: ORIGIN_*.
public uint gsurface_origin(GSurface s)
{
    return (s.flags & GBUFFER_ORIGIN_MASK) >> GBUFFER_ORIGIN_SHIFT;
}

/// `n` turned toward unit `v` until $n \cdot v \ge 0.01$.
public float3 lean_normal(float3 n, float3 v)
{
    float nv = dot(n, v);
    if (nv >= 0.01)
        return n;
    float3 t = n - nv * v;
    float l = length(t);
    return l > 1e-6 ? 0.01 * v + sqrt(1.0 - 1e-4) * (t / l) : v;
}

/// The pixel's surface: render-space position from the depth target, the shading normal
/// leaned so that $N \cdot V \ge 0.01$ unless it is hair's, the visible triangle and its material.
/// A pixel with no geometry (depth 0) returns a surface whose material is MATERIAL_NONE. `scene` is
/// the view's.
public GSurface load_gsurface(SceneRoot* scene, ViewConstants* view, GBufferGpu* g, uint2 pixel)
{
    GBufferWords w;
    GSurface s = GSurface();
    if (!load_gwords(scene, view, g, pixel, w, s))
    {
        s.material = MATERIAL_NONE;
        return s;
    }
    GSurface d = decode_gsurface(w);
    d.position = s.position;
    if (!gsurface_hair(d))
        d.normal = lean_normal(d.normal, normalize(view.eye_render.xyz - d.position));
    d.instance = s.instance;
    d.cluster = s.cluster;
    d.element = s.element;
    d.primitive = s.primitive;
    d.material = s.material;
    return d;
}

/// The words the G-buffer's targets hold at `pixel`, zero where a target holds none.
public GBufferWords gbuffer_words(GBufferGpu g, uint2 pixel)
{
    GBufferWords w = GBufferWords();
    w.a = g.a.get<Texture2D<uint4>>().Load(int3(pixel, 0));
    w.b = g.b.get<Texture2D<uint2>>().Load(int3(pixel, 0));
    uint flags = w.a.w >> 24;
    if ((flags & GBUFFER_EXTENDED) != 0 && g.x.index != IMAGE_NONE)
        w.x = g.x.get<Texture2D<uint4>>().Load(int3(pixel, 0));
    if ((flags & GBUFFER_LAYERS) != 0 && g.y.index != IMAGE_NONE)
        w.y = g.y.get<Texture2D<uint4>>().Load(int3(pixel, 0));
    return w;
}

/// Whether `pixel`'s surface is a strand of hair (`gsurface_hair`), where it has a surface.
public bool gbuffer_hair(GBufferGpu g, uint2 pixel)
{
    return may2(MAY2_HAIR) && ((g.a.get<Texture2D<uint4>>().Load(int3(pixel, 0)).w >> 24) & GBUFFER_HAIR) != 0;
}

/// The words of `pixel`'s G-buffer surface, and in `at` its render-space position from the depth
/// target, its visible triangle and material; false for a pixel with no geometry.
bool load_gwords(SceneRoot* scene, ViewConstants* view, GBufferGpu* g, uint2 pixel, out GBufferWords w, out GSurface at)
{
    w = GBufferWords();
    at = GSurface();
    uint index = pixel.y * g.extent.x + pixel.x;
    uint64_t vis = g.visibility[index];
    if (vis == 0)
        return false;
    VisibleClusterGpu c = g.clusters[visibility_cluster(*g, index, vis)];
    w = gbuffer_words(*g, pixel);
    float depth = g.depth.get<Texture2D<float>>().Load(int3(pixel, 0));
    float2 uv = (float2(pixel) + 0.5) / float2(g.extent);
    at.position = render_from_view(view, view_position(view, uv, depth));
    at.instance = visible_instance(scene, c);
    at.cluster = (c.material & VISIBLE_DRAWN) != 0 ? NO_CLUSTER : c.cluster;
    at.element = c.element;
    at.primitive = visibility_triangle(vis);
    at.material = visible_material(c);
    return true;
}
