/// The global material table's record: OpenPBR parameters in linear Rec.2020 and absolute
/// units.
module material;

import orr_shaders.abi;
import orr_shaders.features;
import orr_shaders.trace;
import orr_color.primaries;
__exported import orr_scene.neural_texture;
import orr_scene.scene_may;

/// `MaterialGpu.flags`.
public static const uint MATERIAL_ALPHA_TESTED = 1 << 0;
public static const uint MATERIAL_DOUBLE_SIDED = 1 << 1; ///< both sides draw and emit
public static const uint MATERIAL_THIN_WALLED = 1 << 2;  ///< a thin wall with no interior
/// drawn and traced by dielectric rays only
public static const uint MATERIAL_DIELECTRIC = 1 << 3;
/// as MATERIAL_DIELECTRIC, its coverage the presence
public static const uint MATERIAL_PRESENCE = 1 << 4;
public static const uint MATERIAL_EMISSIVE = 1 << 5;    ///< it emits
public static const uint MATERIAL_UNLIT = 1 << 6;       ///< shows its emission only
public static const uint MATERIAL_SUBSURFACE = 1 << 7;  ///< it scatters below its surface
public static const uint MATERIAL_DISPLACED = 1 << 8;   ///< its mesh is displaced
public static const uint MATERIAL_COAT = 1 << 9;        ///< it has a coat
public static const uint MATERIAL_FUZZ = 1 << 10;       ///< it has fuzz
public static const uint MATERIAL_THIN_FILM = 1 << 11;  ///< it has a thin film
public static const uint MATERIAL_ANISOTROPY = 1 << 12; ///< the specular lobe is anisotropic
/// Ray origin policy (gbuffer ORIGIN_*), 2 bits.
public static const uint MATERIAL_ORIGIN_SHIFT = 13;
public static const uint MATERIAL_ORIGIN_MASK = 3 << 13;  ///< the ray origin policy's bits
/// `MaterialGpu.lobes` (`orr_scene::material_lobes`): what the material's surface may show beyond
/// the plain part, by the weights of its record and of those its surface may pick (`ISurface.pick`)
/// where the standard surface shades it and by what its linked surface type declares.
public static const uint MATERIAL_LOBE_TRANSMISSION = 1 << 0;
public static const uint MATERIAL_LOBE_SUBSURFACE = 1 << 1; ///< subsurface scattering
public static const uint MATERIAL_LOBE_COAT = 1 << 2;       ///< a coat
public static const uint MATERIAL_LOBE_FUZZ = 1 << 3;       ///< fuzz
public static const uint MATERIAL_LOBE_THIN_FILM = 1 << 4;  ///< a thin film
public static const uint MATERIAL_LOBE_EMISSION = 1 << 5;   ///< emission
public static const uint MATERIAL_LOBE_ANISOTROPY = 1 << 6; ///< anisotropic specular
public static const uint MATERIAL_LOBE_UNLIT = 1 << 7;      ///< its emission alone (`MATERIAL_UNLIT`)
/// The lobes a path's rich stages hold.
public static const uint MATERIAL_LOBES_RICH = MATERIAL_LOBE_SUBSURFACE | MATERIAL_LOBE_COAT | MATERIAL_LOBE_FUZZ | MATERIAL_LOBE_THIN_FILM;
/// A slot reads the vertex color stream.
public static const uint MATERIAL_VERTEX = 1 << 24;
/// The normal map, or the coat's, holds mesh space directions (`object_normal_decode`).
public static const uint MATERIAL_OBJECT_NORMAL = 1 << 25;
/// the coat's normal map holds mesh space directions
public static const uint MATERIAL_OBJECT_COAT_NORMAL = 1 << 26;
/// `MaterialGpu.back` is the material of the surface's back.
public static const uint MATERIAL_HAS_BACK = 1 << 28;
/// Light leaves the surface as a caustic where its roughness falls below CHAIN_ROUGHNESS.
public static const uint MATERIAL_CASTER = 1 << 29;
/// `orr_pack::material::CHAIN_ROUGHNESS`: a lobe smoother than this carries light on as a caustic.
public static const float CHAIN_ROUGHNESS = 0.1;
/// Displacement reads TEXTURE_DISPLACEMENT_U and TEXTURE_DISPLACEMENT_V too.
public static const uint MATERIAL_DISPLACED_TANGENT = 1 << 30;
/// `material_medium` reads textures.
public static const uint MATERIAL_MEDIUM_TEXTURED = 1u << 31;
/// It binds a slot past TEXTURE_TRANSMISSION, which hits on other materials don't look at.
public static const uint MATERIAL_MORE_TEXTURES = 1 << 22;
/// Its strands scatter light as hair does (`MaterialGpu.hair`), their color its base color. No
/// material of a linked surface has it.
public static const uint MATERIAL_HAIR = 1 << 23;
/// Its surface may have hits show another material (`ISurface.pick`); orr sets it.
public static const uint MATERIAL_PICKS = 1 << 27;

/// `MaterialGpu.textures` slots.
public static const uint TEXTURE_BASE_COLOR = 0;
public static const uint TEXTURE_OPACITY = 1;             ///< the slot of `geometry_opacity`
public static const uint TEXTURE_NORMAL = 2;              ///< the slot of the normal map
public static const uint TEXTURE_METALNESS = 3;           ///< the slot of `metalness`
public static const uint TEXTURE_ROUGHNESS = 4;           ///< the slot of `specular_roughness`
public static const uint TEXTURE_EMISSION = 5;            ///< the slot of `emission_color`
public static const uint TEXTURE_SPECULAR_WEIGHT = 6;     ///< the slot of `specular_weight`
public static const uint TEXTURE_SUBSURFACE_COLOR = 7;    ///< the slot of `subsurface_color`
public static const uint TEXTURE_DISPLACEMENT = 8;        ///< the slot of the displacement height
public static const uint TEXTURE_COAT = 9;                ///< the slot of `coat_weight`
public static const uint TEXTURE_TRANSMISSION = 10;       ///< the slot of `transmission_weight`
public static const uint TEXTURE_SPECULAR_COLOR = 11;     ///< the slot of `specular_color`
public static const uint TEXTURE_SPECULAR_IOR = 12;       ///< the slot of `specular_ior`
public static const uint TEXTURE_BASE_WEIGHT = 13;        ///< the slot of `base_weight`
public static const uint TEXTURE_DIFFUSE_ROUGHNESS = 14;  ///< the slot of `diffuse_roughness`
public static const uint TEXTURE_ANISOTROPY = 15;         ///< the slot of `specular_anisotropy`
public static const uint TEXTURE_TANGENT = 16;            ///< the slot of the tangent direction map
public static const uint TEXTURE_TRANSMISSION_COLOR = 17; ///< the slot of `transmission_color`
public static const uint TEXTURE_SUBSURFACE_WEIGHT = 18;  ///< the slot of `subsurface_weight`
public static const uint TEXTURE_SUBSURFACE_RADIUS = 19;  ///< the slot of `subsurface_radius`
/// the slot of `subsurface_radius_scale`
public static const uint TEXTURE_SUBSURFACE_RADIUS_SCALE = 20;
/// the slot of `subsurface_scatter_anisotropy`
public static const uint TEXTURE_SUBSURFACE_ANISOTROPY = 21;
public static const uint TEXTURE_FUZZ_WEIGHT = 22;     ///< the slot of `fuzz_weight`
public static const uint TEXTURE_FUZZ_COLOR = 23;      ///< the slot of `fuzz_color`
public static const uint TEXTURE_FUZZ_ROUGHNESS = 24;  ///< the slot of `fuzz_roughness`
public static const uint TEXTURE_COAT_COLOR = 25;      ///< the slot of `coat_color`
public static const uint TEXTURE_COAT_ROUGHNESS = 26;  ///< the slot of `coat_roughness`
public static const uint TEXTURE_COAT_IOR = 27;        ///< the slot of `coat_ior`
public static const uint TEXTURE_COAT_DARKENING = 28;  ///< the slot of `coat_darkening`
public static const uint TEXTURE_COAT_ANISOTROPY = 29; ///< the slot of `coat_anisotropy`
public static const uint TEXTURE_COAT_NORMAL = 30;     ///< the slot of the coat's normal map
/// the slot of the coat's tangent direction map
public static const uint TEXTURE_COAT_TANGENT = 31;
public static const uint TEXTURE_THIN_FILM_WEIGHT = 32;     ///< the slot of `thin_film_weight`
public static const uint TEXTURE_THIN_FILM_THICKNESS = 33;  ///< the slot of `thin_film_thickness`
public static const uint TEXTURE_THIN_FILM_IOR = 34;        ///< the slot of `thin_film_ior`
public static const uint TEXTURE_EMISSION_LUMINANCE = 35;   ///< the slot of `emission_luminance`
public static const uint TEXTURE_DISPLACEMENT_U = 36;  ///< the slot of the displacement along u
public static const uint TEXTURE_DISPLACEMENT_V = 37;  ///< the slot of the displacement along v
public static const uint TEXTURE_TRANSMISSION_DEPTH = 38;   ///< the slot of `transmission_depth`
public static const uint TEXTURE_TRANSMISSION_SCATTER = 39; ///< the slot of `transmission_scatter`
/// the slot of `transmission_scatter_anisotropy`
public static const uint TEXTURE_TRANSMISSION_SCATTER_ANISOTROPY = 40;
/// the slot of `transmission_dispersion_scale`
public static const uint TEXTURE_DISPERSION_SCALE = 41;
/// the slot of `transmission_dispersion_abbe_number`
public static const uint TEXTURE_DISPERSION_ABBE = 42;
public static const uint TEXTURE_SLOTS = 43;  ///< texture slots per material

/// `TextureSamplerGpu.modes`: what u and v read past 0..1, 3 bits each
/// (`orr_pack::material::wrap`), then the filter's bits (`orr_pack::material::filter`).
public static const uint TEXTURE_REPEAT = 0;
public static const uint TEXTURE_CLAMP = 1;            ///< clamps to the edge
public static const uint TEXTURE_MIRROR = 2;           ///< mirrors
public static const uint TEXTURE_BORDER = 3;           ///< reads the border color
public static const uint TEXTURE_CONSTANT = 4;  ///< reads the slot's `MaterialGpu.outside` value
public static const uint TEXTURE_WRAP_MASK = 7;        ///< one axis's wrap bits
public static const uint TEXTURE_V_SHIFT = 3;          ///< where v's wrap bits start
public static const uint TEXTURE_MAG_NEAREST = 1 << 6; ///< nearest magnification filter
public static const uint TEXTURE_MIN_NEAREST = 1 << 7; ///< nearest minification filter
public static const uint TEXTURE_MIP_NEAREST = 1 << 8; ///< nearest mip filter
public static const uint TEXTURE_ONE_MIP = 1 << 9;     ///< reads mip 0 only
/// The slot reads a tile set through `MaterialGpu.tiles`.
public static const uint TEXTURE_TILED = 1 << 10;
/// The uv set it reads, its first channel and its texture's primaries (0 Rec.709, 1 Display P3,
/// 2 Rec.2020).
public static const uint TEXTURE_UV_SET = 1 << 11;
public static const uint TEXTURE_CHANNEL_SHIFT = 12;   ///< where the first channel starts
public static const uint TEXTURE_CHANNEL_MASK = 15;    ///< the first channel's bits
public static const uint TEXTURE_PRIMARIES_SHIFT = 16; ///< where the primaries start
public static const uint TEXTURE_PRIMARIES_MASK = 3;   ///< the primaries' bits
/// `orr_pack::material::TextureBinding::vertex`.
public static const uint TEXTURE_VERTEX_SHIFT = 18;
/// the vertex color binding's bits, at TEXTURE_VERTEX_SHIFT
public static const uint TEXTURE_VERTEX_MASK = 7;
/// `orr_pack::material::TextureBinding::vertex_complement`.
public static const uint TEXTURE_VERTEX_COMPLEMENT_SHIFT = 21;
/// the complement binding's bits, at TEXTURE_VERTEX_COMPLEMENT_SHIFT
public static const uint TEXTURE_VERTEX_COMPLEMENT_MASK = 255;
// orr_pack::tiles::HEADER_WORDS.
static const uint TEXTURE_TILES_HEADER = 16;

/// A material id that names no material.
public static const uint MATERIAL_NONE = 0xffffffff;

/// Where a frame's texture feedback goes. A cell holds `frame << 8 | 255 - mip` for the
/// finest mip a tap wanted in it during `frame`. Each raise counts in the frame's count, and
/// raise `first` and the `capacity - 1` after it each leave a record of the cell and its new
/// value.
public struct TextureFeedbackGpu
{
    uint* cells;                     ///< per cell, `frame << 8 | 255 - mip`
    uint2* records;                  ///< the frame's
    uint* counts;                    ///< per frame in flight
    uint capacity;                   ///< records per frame
    uint first;                      ///< the first raise that leaves a record
    uint frame;                      ///< the frame index's low 24 bits
    uint slot;                       ///< the frame's slot in counts
}

/// A streamed texture's residency. Per tile of mip 0 in each layer, `map` holds the finest
/// mip resident under it and its eight neighbors; mips from `tail_mip` on are always
/// resident. `map` is null for a texture that does not stream but has a record for
/// `neural`: the neural set that stands in for it.
public struct TextureStreamGpu
{
    TextureFeedbackGpu* feedback;    ///< where its feedback goes
    uint first_cell;                 ///< of layer 0 in the feedback cells
    uint tail_mip;                   ///< the first mip that is always resident
    NeuralTextureGpu* neural;        ///< null when no set stands in for the texture
}

/// What a tap of a texture needs to know of its stream, by the texture's heap index: all zero
/// where the texture neither streams nor has a neural set. The tap finds its residency map from
/// here alone, without a load of the record.
public struct TextureStreamEntry
{
    /// The record. The residency map follows it: per mip 0 tile, the finest mip resident under it
    /// and its neighbors, as `uint`s, layer after layer.
    TextureStreamGpu* record;
    uint cells;  ///< mip 0 tiles per axis, x in the low half; 0 where the texture does not stream
    uint size;   ///< the streamed texture's mip 0 size in texels, the width in the low half
}

/// The channels of a neural set that stand in for a texture: `count` of them (1 to 4) from
/// `first` on.
public struct NeuralTextureGpu
{
    NeuralSetGpu* set; ///< the neural set
    uint first;        ///< its first channel
    uint count;        ///< channels, 1 to 4
}

/// How a texture reads: its hardware sampler and what kernels do beside it. `sampler` holds the
/// address modes and filters `modes` says, and clamps for TEXTURE_CONSTANT.
public struct TextureSamplerGpu
{
    SamplerIndex sampler; ///< the hardware sampler
    uint modes;           ///< TEXTURE_* wrap and filter bits
}

/// How the strands of a hair material scatter light, as dielectric cylinders that absorb inside
/// (`orr_pack::material::Hair`): what MaterialX's `chiang_hair_bsdf` takes. A strand of color
/// $C$ absorbs $\mathit{absorption} \ln^2 C$ over its radius.
public struct HairGpu
{
    float3 tint_r;        ///< scales the light a strand reflects
    float ior;            ///< the strand's index of refraction
    float3 tint_tt;       ///< scales the light that passes through a strand
    float tilt;           ///< rad: the angle of the strand's scales
    float3 tint_trt;      ///< scales the light a strand reflects inside
    float absorption;     ///< of the strand's color, over its radius
    float2 roughness_r;   ///< of `tint_r`'s light, along the strand and around it
    float2 roughness_tt;  ///< of `tint_tt`'s light
    float2 roughness_trt; ///< of `tint_trt`'s light
}

/// One material of the global material table: its OpenPBR parameters, its texture slots, and
/// what its surface may show (`flags`, `lobes`).
public struct MaterialGpu
{
    float3 base_color;                           ///< OpenPBR `base_color`
    float base_weight;                           ///< OpenPBR `base_weight`
    float3 specular_color;                       ///< OpenPBR `specular_color`
    float specular_weight;                       ///< OpenPBR `specular_weight`
    float3 emission_color;                       ///< OpenPBR `emission_color`
    float emission_luminance;        ///< nits, unexposed
    float3 transmission_color;                   ///< OpenPBR `transmission_color`
    float transmission_depth;        ///< m
    float3 transmission_scatter;                 ///< OpenPBR `transmission_scatter`
    float transmission_scatter_anisotropy;       ///< OpenPBR `transmission_scatter_anisotropy`
    float3 subsurface_color;                     ///< OpenPBR `subsurface_color`
    float subsurface_weight;                     ///< OpenPBR `subsurface_weight`
    float3 subsurface_radius_scale;              ///< OpenPBR `subsurface_radius_scale`
    float subsurface_radius;         ///< m
    float3 coat_color;                           ///< OpenPBR `coat_color`
    float coat_weight;                           ///< OpenPBR `coat_weight`
    float3 fuzz_color;                           ///< OpenPBR `fuzz_color`
    float fuzz_weight;                           ///< OpenPBR `fuzz_weight`
    float specular_roughness;                    ///< OpenPBR `specular_roughness`
    float specular_ior;                          ///< OpenPBR `specular_ior`
    float specular_anisotropy;                   ///< OpenPBR `specular_anisotropy`
    float specular_rotation;                     ///< rad, from the tangent toward the bitangent
    float metalness;                             ///< OpenPBR `metalness`
    float diffuse_roughness;                     ///< OpenPBR `diffuse_roughness`
    float transmission_weight;                   ///< OpenPBR `transmission_weight`
    float subsurface_scatter_anisotropy;         ///< OpenPBR `subsurface_scatter_anisotropy`
    float coat_roughness;                        ///< OpenPBR `coat_roughness`
    float coat_ior;                              ///< OpenPBR `coat_ior`
    float coat_darkening;                        ///< OpenPBR `coat_darkening`
    float coat_anisotropy;                       ///< OpenPBR `coat_anisotropy`
    float coat_rotation;                         ///< rad, as `specular_rotation`
    float fuzz_roughness;                        ///< OpenPBR `fuzz_roughness`
    float thin_film_weight;                      ///< OpenPBR `thin_film_weight`
    float thin_film_thickness;       ///< nm
    float thin_film_ior;                         ///< OpenPBR `thin_film_ior`
    float geometry_opacity;                      ///< OpenPBR `geometry_opacity`
    float alpha_cutoff;              ///< coverage below which an alpha-tested surface is cut out
    uint flags;                      ///< MATERIAL_*
    float displacement_scale;        ///< m
    float displacement_offset;                   ///< m, added to the scaled height
    float object_frame[9];           ///< rows, from the identity: mesh space from an object space map's
    float displacement_tangent[4];   ///< scale and offset along u, then along v, as above
    TextureIndex textures[TEXTURE_SLOTS];  ///< per TEXTURE_* slot, its texture; IMAGE_NONE for none
    TextureSamplerGpu samplers[TEXTURE_SLOTS];   ///< per TEXTURE_* slot, how it reads
    uint surface;                    ///< linked surface id; 0 = StandardSurface
    uint tangent_set;                ///< the uv set its tangent frame follows; TANGENT_SET_OTHER: neither
    uint back;                       ///< with MATERIAL_HAS_BACK, the material of the surface's back
    float transmission_dispersion_scale;         ///< OpenPBR `transmission_dispersion_scale`
    float transmission_dispersion_abbe_number;   ///< OpenPBR `transmission_dispersion_abbe_number`
    uint coat_tangent_set;           ///< what the coat's normal map and tangent follow, as `tangent_set`
    uint lobes;                      ///< MATERIAL_LOBE_*: what its surface may show beyond the plain part; orr sets it
    float picked_light;              ///< with MATERIAL_PICKS, the luminance in nits of the brightest emission its hits may show; orr sets it
    uint2 surface_slots;             ///< texture or vertex inputs in surface evaluation order; orr sets it
    uint2 shared_slots;              ///< those of `surface_slots` that read the texel of the one before them; orr sets it
    uint64_t data;                   ///< consumer data for the linked surface; 0 = the scene's
    TextureStreamEntry* texture_streams; ///< by heap index; orr sets it
    uint* tiles[TEXTURE_SLOTS];                  ///< per slot of TEXTURE_TILED, its table: `texture_tile`
    float uv_transforms[TEXTURE_SLOTS * 6];      ///< per slot $a - 1$ $b$ $c$ $d$ $e - 1$ $f$: $u' = a u + b v + c$, $v' = d u + e v + f$; 0 = identity
    float outside[TEXTURE_SLOTS * 4];            ///< per slot, what it reads past TEXTURE_CONSTANT and where a tile set has no tile
    HairGpu hair;                                ///< with MATERIAL_HAIR, how its strands scatter light
}

/// Whether taps report the level they want to the texture feedback. A kernel whose taps drive
/// texture streaming exports `TEXTURE_FEEDBACK = true`; taps of other kernels only clamp,
/// which keeps the code inlined at every tap of the large ray-tracing kernels small.
public extern static const bool TEXTURE_FEEDBACK = false;

/// Whether kernels decode the neural sets that stand in for textures. A kernel that exports
/// `NEURAL_TEXTURES = true` decodes them in `texture_prepare` (or `material_prepare`), which
/// holds the decoder once, wherever MAY2_NEURAL_TEXTURES is set; its later taps of those textures
/// at the prepared uv read the decoded values. Every other tap reads the texture's own entry, so
/// the decoder stays out of the tap sites of large kernels.
public extern static const bool NEURAL_TEXTURES = false;

/// The entry of heap index `t` in `streams`: its `cells` are 0 where the texture doesn't stream, and
/// its record null where no neural set stands in for it either.
public TextureStreamEntry texture_stream(TextureStreamEntry* streams, TextureIndex t)
{
    TextureStreamEntry e = TextureStreamEntry();
    if (streams != nullptr && t.index != IMAGE_NONE)
        e = streams[t.index];
    if (!may2(MAY2_STREAMS))
        e.cells = 0;
    return e;
}

/// `v`'s low and high halves.
public uint2 unpacked_halves(uint v)
{
    return uint2(v & 0xffff, v >> 16);
}

// `x` under address mode `mode`, in 0..1; past a TEXTURE_BORDER or TEXTURE_CONSTANT edge, that
// edge.
float texture_wrapped(float x, uint mode)
{
    if (mode == TEXTURE_REPEAT)
        return frac(x);
    if (mode == TEXTURE_MIRROR)
        return 1.0 - abs(1.0 - (x - 2.0 * floor(0.5 * x)));
    return saturate(x);
}

/// Where in 0..1 `uv` reads under `modes`.
public float2 texture_place(float2 uv, uint modes)
{
    return float2(texture_wrapped(uv.x, modes & TEXTURE_WRAP_MASK),
                  texture_wrapped(uv.y, (modes >> TEXTURE_V_SHIFT) & TEXTURE_WRAP_MASK));
}

// Whether `uv` lies past 0..1 on an axis of TEXTURE_CONSTANT under `modes`.
bool texture_outside(float2 uv, uint modes)
{
    bool u = (modes & TEXTURE_WRAP_MASK) == TEXTURE_CONSTANT && (uv.x < 0.0 || uv.x > 1.0);
    bool v = ((modes >> TEXTURE_V_SHIFT) & TEXTURE_WRAP_MASK) == TEXTURE_CONSTANT && (uv.y < 0.0 || uv.y > 1.0);
    return u || v;
}

// The tile of a set under `uv`, or IMAGE_NONE where the set has none, with `uv` moved to its place
// in 0..1 of that square. `tiles` holds a multiplier and a shift, padding to TEXTURE_TILES_HEADER,
// then buckets of eight entries of a key `row << 16 | column` and a heap index, IMAGE_NONE where
// empty (orr_pack::tiles). Keys in a bucket differ, so at most one entry adds a heap index. Row 1
// lies above row 0, so it covers v from -1 to 0. A point within a few f32 steps of a cell's edge
// lies on it, and belongs to the cell `inward` (`UvFootprint.inward`) points into, which a read by
// its uv alone can't tell from the cell across the edge. A point on a cell's lower edge lies on
// the cells before it too, and reads one of those where its own cell has no tile: a surface ending
// on a tile's edge has its last points there, and rounding puts others there.
TextureIndex texture_tile(uint* tiles, inout float2 uv, float2 inward)
{
    float slack = 4.0 * 1.1920929e-7 * max(1.0, max(abs(uv.x), abs(uv.y)));
    float2 edge = round(uv);
    float2 side = select(uv + inward < edge, edge - 1.0, edge);
    float2 cell = select(abs(uv - edge) < slack, side, floor(uv));
    float2 place = uv - cell;
    uint edges = (place.x < slack ? 1 : 0) | (place.y < slack ? 2 : 0);
    uv = place;
    TextureIndex t = { IMAGE_NONE };
    for (uint before = 0; before < 4 && t.index == IMAGE_NONE; before++)
    {
        if ((before & ~edges) != 0)
            continue;
        float2 back = float2(before & 1, before >> 1);
        float2 at = float2(cell.x - back.x, back.y - cell.y);
        if (!all(and(at >= 0.0, at < 65536.0)))
            continue;
        uint key = uint(at.y) << 16 | uint(at.x);
        uint bucket = (key * tiles[0]) >> tiles[1];
        uint4* entries = (uint4*)(tiles + TEXTURE_TILES_HEADER) + 4 * bucket;
        for (uint i = 0; i < 4; i++)
        {
            uint4 e = entries[i];
            t.index |= (e.x == key ? e.y : IMAGE_NONE) | (e.z == key ? e.w : IMAGE_NONE);
        }
        if (t.index != IMAGE_NONE)
            uv = place + back;
    }
    return t;
}

// `cell` of an axis of `n` cells, or the cell across the seam from it under TEXTURE_REPEAT.
uint texture_stream_across(uint cell, uint n, uint mode)
{
    if (mode != TEXTURE_REPEAT)
        return cell;
    return cell == 0 ? n - 1 : cell == n - 1 ? 0 : cell;
}

// Reports to the frame's feedback that a read wants level `lod` of cell `at` of streamed texture
// `s`: a mip above its tail finer than any wanted there this frame raises the cell, which
// counts, and records the raise where it falls in the frame's run of records.
void texture_stream_report(TextureStreamGpu* s, uint at, float lod)
{
    uint wanted = uint(clamp(floor(lod), 0.0, float(s.tail_mip)));
    if (wanted >= s.tail_mip)
        return;
    TextureFeedbackGpu* fb = s.feedback;
    uint v = fb.frame << 8 | (255 - wanted);
    uint cell_at = s.first_cell + at;
    if (fb.cells[cell_at] < v)
    {
        uint old;
        InterlockedMax(fb.cells[cell_at], v, old);
        if (old < v)
        {
            uint n;
            InterlockedAdd(fb.counts[fb.slot], 1, n);
            // Raises before `first` wrap past the capacity.
            uint i = n - fb.first;
            if (i < fb.capacity)
                fb.records[i] = uint2(cell_at, v);
        }
    }
}

/// The finest mip resident at `place` in 0..1 (`texture_place`) of `layer` of streamed texture
/// `e` read under `modes`, after reporting `lod` (the level a tap there wants) to the frame's
/// feedback with `TEXTURE_FEEDBACK`. Filtering at a repeating edge reads the cells across the
/// seam, which `map` does not hold, so they count, and load, with the cell at `place`.
public float texture_stream_clamp(TextureStreamEntry e, float2 place, uint modes, uint layer, float lod)
{
    uint2 cells = unpacked_halves(e.cells);
    uint* map = (uint*)(e.record + 1);
    uint2 cell = min(uint2(place * float2(cells)), cells - 1);
    uint2 across = uint2(texture_stream_across(cell.x, cells.x, modes & TEXTURE_WRAP_MASK),
                         texture_stream_across(cell.y, cells.y, (modes >> TEXTURE_V_SHIFT) & TEXTURE_WRAP_MASK));
    uint resident = 0;
    uint reads = all(across == cell) ? 1 : 4;
    for (uint k = 0; k < reads; k++)
    {
        uint2 c = uint2((k & 1) != 0 ? across.x : cell.x, (k & 2) != 0 ? across.y : cell.y);
        uint at = layer * cells.x * cells.y + c.y * cells.x + c.x;
        if (TEXTURE_FEEDBACK)
            texture_stream_report(e.record, at, lod);
        resident = max(resident, map[at]);
    }
    return float(resident);
}

// Reports `lod` at `place` of `layer` of streamed texture `e` read under `modes` to the frame's
// feedback, for the cells `texture_stream_clamp` reads, whatever the kernel exports as
// `TEXTURE_FEEDBACK`. Its walk of the cells is the clamp's: sharing one function grows every
// tap of the large kernels, which inline the clamp.
void texture_stream_feedback(TextureStreamEntry e, float2 place, uint modes, uint layer, float lod)
{
    uint2 cells = unpacked_halves(e.cells);
    uint2 cell = min(uint2(place * float2(cells)), cells - 1);
    uint2 across = uint2(texture_stream_across(cell.x, cells.x, modes & TEXTURE_WRAP_MASK),
                         texture_stream_across(cell.y, cells.y, (modes >> TEXTURE_V_SHIFT) & TEXTURE_WRAP_MASK));
    uint reads = all(across == cell) ? 1 : 4;
    for (uint k = 0; k < reads; k++)
    {
        uint2 c = uint2((k & 1) != 0 ? across.x : cell.x, (k & 2) != 0 ? across.y : cell.y);
        texture_stream_report(e.record, layer * cells.x * cells.y + c.y * cells.x + c.x, lod);
    }
}

// The level of detail anisotropic filtering of up to 16 taps reads for footprint `f` on a
// mip 0 of `size` texels.
float footprint_lod(UvFootprint f, float2 size)
{
    float2 dx = f.dx * size;
    float2 dy = f.dy * size;
    float a = length(dx);
    float b = length(dy);
    float major = max(a, b);
    float minor = min(a, b);
    return log2(max(max(major / 16.0, minor), 1e-8));
}

/// The candidate class of material `m`.
public uint material_class(MaterialGpu* m)
{
    if ((m.flags & MATERIAL_DIELECTRIC) != 0)
        return CLASS_DIELECTRIC;
    return (m.flags & MATERIAL_PRESENCE) != 0 ? CLASS_PRESENCE : CLASS_OPAQUE;
}

/// Emitted radiance of `m` in nits: $\mathit{emission\_color} \times \mathit{emission\_luminance}$
/// with MATERIAL_EMISSIVE, else 0.
public float3 material_emission(MaterialGpu* m)
{
    return (m.flags & MATERIAL_EMISSIVE) != 0 ? m.emission_color * m.emission_luminance : float3(0.0);
}

/// Whether a hit on `m` may emit: `m` does, or a material its surface may pick, where the standard
/// surface shades it, or its linked surface type has an emission of its own.
public bool material_emits(MaterialGpu* m)
{
    return (m.lobes & MATERIAL_LOBE_EMISSION) != 0;
}

/// Whether a surface of `m` may pick what its hits show (`ISurface.pick`), where one that does may
/// show a material that emits.
public bool picks_light(MaterialGpu* m)
{
    return may2(MAY2_PICKED_LIGHT) && (m.flags & MATERIAL_PICKS) != 0;
}

/// What `m` emits as a light, in nits: `material_emission`, times `geometry_opacity` for
/// presence materials, which rays see in that share. Where its surface picks what a hit shows
/// (`ISurface.pick`), white of the brightest it may show. 0 where no hit emits (`material_emits`).
public float3 material_light_emission(MaterialGpu* m)
{
    if (!material_emits(m))
        return float3(0.0);
    float3 e = picks_light(m) ? float3(m.picked_light) : material_emission(m);
    return (m.flags & MATERIAL_PRESENCE) != 0 ? e * saturate(m.geometry_opacity) : e;
}

/// Where a texture lookup reads: uv and its change per render pixel along x and y, with any
/// level-of-detail bias already applied, and the two uniforms in [0, 1) that pick the
/// stochastic filter's texel. A negative `tap.x` takes hardware filtering only, or as one of
/// TEXTURE_TAP_* the whole filter under magnification.
public struct UvFootprint
{
    float2 uv;       ///< texture coordinates
    float2 dx;       ///< uv change per render pixel along x
    float2 dy;       ///< uv change per render pixel along y
    float2 tap;      ///< the stochastic filter's uniforms; negative x for hardware filtering only
    float2 inward;   ///< from `uv` into the surface it lies on, 0 off any: `texture_tile`
}

/// `UvFootprint.tap.x` of a read that sums every texel of its filter under magnification, in full
/// precision: hardware filters step their weights in 1/256 of a texel, so a normal map read through
/// one is a staircase, and one stochastic texel a facet, where a manifold walk needs the normal's
/// own derivative. TEXTURE_TAP_LINEAR sums the bilinear filter's.
public static const float TEXTURE_TAP_LINEAR = -2.0;
/// Sums the cubic B-spline's, which the stochastic filter's texels average to.
public static const float TEXTURE_TAP_CUBIC = -3.0;

// The cubic B-spline's weights at fraction `f` of the texels -1 to 2 from the one below a sample.
float4 bspline_weights(float f)
{
    float g = 1.0 - f;
    return float4(g * g * g, 4.0 - 6.0 * f * f + 3.0 * f * f * f, 4.0 - 6.0 * g * g + 3.0 * g * g * g, f * f * f) / 6.0;
}

// The offset from the texel below a sample, -1 to 2, that the cubic B-spline weights at
// fraction `f` give to uniform `u`.
int bspline_offset(float f, float u)
{
    float4 w = bspline_weights(f);
    return u < w.x ? -1 : u < w.x + w.y ? 0 : u < 1.0 - w.w ? 1 : 2;
}

// The share of footprint `f` on a mip 0 of `size` texels that the stochastic filter takes
// bicubic: 1 where the footprint is under half a texel along both of its axes, falling to 0
// at one texel.
float bicubic_share(UvFootprint f, float2 size)
{
    float2 dx = f.dx * size;
    float2 dy = f.dy * size;
    float major = sqrt(max(dot(dx, dx), dot(dy, dy)));
    return saturate(2.0 - 2.0 * major);
}

// The stochastic filter's texel for footprint `f` on a mip 0 of `size` texels: true, with
// `texel_uv` at the center of the texel `f.tap` picks, where the filter takes one texel in
// place of hardware filtering. Its expected value is the cubic B-spline filtered texture
// where the footprint is under half a texel along both of its axes, blending to hardware
// bilinear at one texel; larger footprints keep hardware trilinear and anisotropic
// filtering.
bool stochastic_texel(UvFootprint f, float2 size, out float2 texel_uv)
{
    texel_uv = f.uv;
    if (f.tap.x < 0.0)
        return false;
    float share = bicubic_share(f, size);
    if (f.tap.x >= share)
        return false;
    float2 x = f.uv * size - 0.5;
    float2 below = floor(x);
    float2 t = x - below;
    float2 k = float2(bspline_offset(t.x, f.tap.x / share), bspline_offset(t.y, f.tap.y));
    texel_uv = (below + k + 0.5) / size;
    return true;
}

// The first color mip of neural set `n` whose latents are at or coarser than latent mip
// `latent`, else its last.
uint neural_finest_mip(NeuralSetGpu* n, uint latent)
{
    for (uint m = 0; m + 1 < n.mips; m++)
    {
        if (n.color_mips[m].latent_mip >= int(latent))
            return m;
    }
    return n.mips - 1;
}

// Texel `i` of an axis of `n` texels under address mode `mode`; -1 past a TEXTURE_BORDER edge.
int texel_wrapped(int i, int n, uint mode)
{
    // Texels counted out from the edge on i's side, texel -1 - k being k out, so each mode
    // takes one unsigned remainder; REPEAT counts a negative i's result back from n - 1.
    uint away = uint(i < 0 ? -1 - i : i);
    if (mode == TEXTURE_REPEAT)
    {
        int r = int(away % uint(n));
        return i < 0 ? n - 1 - r : r;
    }
    if (mode == TEXTURE_MIRROR)
    {
        int m = int(away % uint(2 * n));
        return m < n ? m : 2 * n - 1 - m;
    }
    if (mode == TEXTURE_BORDER && (i < 0 || i >= n))
        return -1;
    return clamp(i, 0, n - 1);
}

// The texture neural set `t.set` stands in for, over footprint `f`, read as `modes` says. Each
// texel read runs the decoder: with a tap, one texel, the one `stochastic_texel` picks under
// magnification, else one picked by the trilinear weights of the footprint's longer axis;
// without, the bilinear weights of four texels of the nearest mip; under a nearest filter, the
// texel at `f.uv`. Mips read no finer than the latents' resident tiles (their record in
// `streams`).
float4 neural_footprint(NeuralTextureGpu* t, uint modes, UvFootprint f, TextureStreamEntry* streams)
{
    NeuralSetGpu* n = t.set;
    float2 size = float2(n.size);
    float2 dx = f.dx * size;
    float2 dy = f.dy * size;
    float top = (modes & TEXTURE_ONE_MIP) != 0 ? 0.0 : float(n.mips - 1);
    float wanted = 0.5 * log2(max(max(dot(dx, dx), dot(dy, dy)), 1e-16));
    float lod = clamp(wanted, 0.0, top);
    if ((modes & TEXTURE_MIP_NEAREST) != 0)
        lod = floor(lod + 0.5);
    uint finest = 0;
    TextureStreamEntry latents = texture_stream(streams, n.latents);
    if (latents.cells != 0)
    {
        float want = float(n.color_mips[uint(lod)].latent_mip);
        float resident = 0.0;
        for (uint layer = 0; layer < n.latent_layers; layer++)
            resident = max(resident, texture_stream_clamp(latents, texture_place(f.uv, modes), 0, layer, want));
        finest = neural_finest_mip(n, uint(resident));
    }
    // Up to four texels and their weights, decoded in one loop.
    int2 texel;
    uint mip;
    float2 w = float2(0.0);
    uint taps = 1;
    float2 texel_uv;
    if ((modes & (wanted > 0.0 ? TEXTURE_MIN_NEAREST : TEXTURE_MAG_NEAREST)) != 0)
    {
        mip = max(uint(lod + 0.5), finest);
        texel = int2(floor(f.uv * float2(max(n.size >> mip, uint2(1)))));
    }
    else if (f.tap.x < 0.0)
    {
        mip = max(uint(lod + 0.5), finest);
        float2 x = f.uv * float2(max(n.size >> mip, uint2(1))) - 0.5;
        float2 below = floor(x);
        texel = int2(below);
        w = x - below;
        taps = 4;
    }
    else if (finest == 0 && stochastic_texel(f, size, texel_uv))
    {
        mip = 0;
        texel = int2(floor(texel_uv * size));
    }
    else
    {
        // The tap's x past the bicubic share picks the mip by the level's fraction, then
        // both uniforms pick the texel by the mip's bilinear weights.
        float2 u = f.tap;
        float share = finest == 0 ? bicubic_share(f, size) : 0.0;
        u.x = (u.x - share) / (1.0 - share);
        mip = uint(lod);
        float step = lod - float(mip);
        if (u.x < step)
        {
            mip = min(mip + 1, n.mips - 1);
            u.x = u.x / step;
        }
        else
        {
            u.x = (u.x - step) / (1.0 - step);
        }
        mip = max(mip, finest);
        float2 x = f.uv * float2(max(n.size >> mip, uint2(1))) - 0.5;
        float2 below = floor(x);
        texel = int2(below) + int2(u.x < x.x - below.x ? 1 : 0, u.y < x.y - below.y ? 1 : 0);
    }
    float4 v = float4(0.0);
    int2 mip_size = int2(max(n.size >> mip, uint2(1)));
    for (uint k = 0; k < taps; k++)
    {
        int2 o = int2(k & 1, k >> 1);
        float2 b = select(o == 1, w, 1.0 - w);
        float weight = taps == 1 ? 1.0 : b.x * b.y;
        int2 at = int2(texel_wrapped(texel.x + o.x, mip_size.x, modes & TEXTURE_WRAP_MASK),
                       texel_wrapped(texel.y + o.y, mip_size.y, (modes >> TEXTURE_V_SHIFT) & TEXTURE_WRAP_MASK));
        if (at.x >= 0 && at.y >= 0)
            v += weight * neural_texel(n, uint2(at), mip, t.first, t.count);
    }
    return v;
}

// Texture slots this invocation decoded with `texture_prepare`: heap index, uv and value. Only
// the first `prepared_count` entries are read, each after `texture_prepare` wrote it, so the
// arrays take no initializer: one would write every entry at the start of every invocation.
static const uint PREPARED_MAX = TEXTURE_SLOTS;
static uint prepared_count = 0;
static uint prepared_index[PREPARED_MAX];
static float2 prepared_uv[PREPARED_MAX];
static float4 prepared_value[PREPARED_MAX];

/// Forgets what `texture_prepare` decoded.
public void texture_unprepare()
{
    prepared_count = 0;
}

/// With `NEURAL_TEXTURES`, in builds with cooperative vectors: decodes `t` over `f` as `modes` says
/// when a neural set stands in for it (`neural_footprint`), for this invocation's later
/// `texture_footprint` taps of `t` at `f.uv`, up to PREPARED_MAX textures.
public void texture_prepare(TextureIndex t, uint modes, UvFootprint f, TextureStreamEntry* streams)
{
    if (!COOPERATIVE_VECTORS || !NEURAL_TEXTURES || !may2(MAY2_NEURAL_TEXTURES))
        return;
    // Only SPIR-V has cooperative vectors, and the decoder must type-check for every target.
    __target_switch
    {
    case spirv:
        TextureStreamGpu* record = texture_stream(streams, t).record;
        if (record == nullptr || record.neural == nullptr || prepared_count == PREPARED_MAX)
            return;
        prepared_index[prepared_count] = t.index;
        prepared_uv[prepared_count] = f.uv;
        prepared_value[prepared_count] = neural_footprint(record.neural, modes, f, streams);
        prepared_count++;
    default:
        break;
    }
}

/// The level a read under `modes` over footprint `f` on a mip 0 of `size` texels wants of a
/// streamed texture: 0 for a sampler of one mip.
public float texture_wanted_lod(uint modes, UvFootprint f, float2 size)
{
    return (modes & TEXTURE_ONE_MIP) != 0 ? 0.0 : footprint_lod(f, size);
}

/// Reports to the frame's feedback the level `texture_footprint` wants of `t` through sampler
/// `s` over footprint `f` where `t` streams (`streams`), without reading it. With `point` the
/// read is of `f.uv` with no extent, which wants mip 0 whatever the texture's size: a call site
/// that passes true carries no size query or level arithmetic.
public void texture_feedback(TextureIndex t, TextureSamplerGpu s, UvFootprint f, TextureStreamEntry* streams, bool point = false)
{
    if (!may2(MAY2_STREAMS))
        return;
    TextureStreamEntry stream = texture_stream(streams, t);
    if (stream.cells == 0)
        return;
    float lod = point ? 0.0 : texture_wanted_lod(s.modes, f, float2(unpacked_halves(stream.size)));
    texture_stream_feedback(stream, texture_place(f.uv, s.modes), s.modes, 0, lod);
}

/// `t` read through sampler `s` over footprint `f`: one stochastic texel under magnification,
/// unless the sampler magnifies nearest, else the sampler's filtering. Streamed textures
/// (`streams`, from `MaterialGpu.texture_streams`; null for none) read no finer than their
/// resident tiles and, with `TEXTURE_FEEDBACK`, report the level they want. A texture this
/// invocation prepared at `f.uv` (`texture_prepare`) reads its decoded value.
public float4 texture_footprint(TextureIndex t, TextureSamplerGpu s, UvFootprint f, TextureStreamEntry* streams)
{
    if (COOPERATIVE_VECTORS && NEURAL_TEXTURES && may2(MAY2_NEURAL_TEXTURES))
    {
        for (uint k = 0; k < prepared_count; k++)
        {
            if (prepared_index[k] == t.index && all(prepared_uv[k] == f.uv))
                return prepared_value[k];
        }
    }
    TextureStreamEntry stream = texture_stream(streams, t);
    Texture2D<float4> texture = t.get_nonuniform<Texture2D<float4>>();
    bool one_mip = (s.modes & TEXTURE_ONE_MIP) != 0;
    float min_lod = 0.0;
    bool streamed = may2(MAY2_STREAMS) && stream.cells != 0;
    // Only a hit on solid glass where manifold walks run asks for the whole filter.
    bool whole = may2(MAY2_MANIFOLDS) && f.tap.x < -1.0;
    if (f.tap.x >= 0.0 || whole || streamed || one_mip)
    {
        float2 size;
        if (streamed)
        {
            size = float2(unpacked_halves(stream.size));
            float lod = TEXTURE_FEEDBACK ? texture_wanted_lod(s.modes, f, size) : 0.0;
            min_lod = texture_stream_clamp(stream, texture_place(f.uv, s.modes), s.modes, 0, lod);
        }
        else
        {
            uint width;
            uint height;
            texture.GetDimensions(width, height);
            size = float2(width, height);
        }
        if (whole && min_lod == 0.0 && (s.modes & TEXTURE_MAG_NEAREST) == 0 && bicubic_share(f, size) == 1.0)
            return texture_whole(texture, s.sampler.get_nonuniform(), f.uv, size, f.tap.x);
        float2 texel_uv;
        if (min_lod == 0.0 && (s.modes & TEXTURE_MAG_NEAREST) == 0 && stochastic_texel(f, size, texel_uv))
            return texture.SampleLevel(s.sampler.get_nonuniform(), texel_uv, 0.0);
        if (one_mip)
        {
            // A level above 0 takes the min filter, and the sampler's nearest mip filter rounds
            // this one to 0. A sampler LOD clamp can't do this: it would undercut `min_lod`,
            // which keeps the read on resident tiles.
            float2 dx = f.dx * size;
            float2 dy = f.dy * size;
            float minified = max(dot(dx, dx), dot(dy, dy)) > 1.0 ? 0.25 : 0.0;
            return texture.SampleLevel(s.sampler.get_nonuniform(), f.uv, max(minified, min_lod));
        }
    }
    return texture.SampleGrad(s.sampler.get_nonuniform(), f.uv, f.dx, f.dy, int2(0), min_lod);
}

// The sum of the texels of `t`'s mip 0, of `size` texels, by the filter TEXTURE_TAP_* `filter` names
// at `uv`, each read through sampler `s` at its center, which its address modes place.
float4 texture_whole(Texture2D<float4> t, SamplerState s, float2 uv, float2 size, float filter)
{
    float2 x = uv * size - 0.5;
    float2 below = floor(x);
    float2 f = x - below;
    bool cubic = filter == TEXTURE_TAP_CUBIC;
    float4 u = cubic ? bspline_weights(f.x) : float4(0.0, 1.0 - f.x, f.x, 0.0);
    float4 v = cubic ? bspline_weights(f.y) : float4(0.0, 1.0 - f.y, f.y, 0.0);
    float4 sum = float4(0.0);
    [loop]
    for (uint k = 0; k < 16; k++)
    {
        uint2 o = uint2(k & 3, k >> 2);
        float w = u[o.x] * v[o.y];
        if (w > 0.0)
            sum += w * t.SampleLevel(s, (below + float2(o) - 0.5) / size, 0.0);
    }
    return sum;
}

/// Whether `m` may bind a slot past TEXTURE_TRANSMISSION (MATERIAL_MORE_TEXTURES).
public bool material_more(MaterialGpu* m)
{
    return may2(MAY2_MORE_TEXTURES) && (m.flags & MATERIAL_MORE_TEXTURES) != 0;
}

/// Whether material `m` binds a texture to slot `slot`.
public bool material_bound(MaterialGpu* m, uint slot)
{
    return m.textures[slot].index != IMAGE_NONE;
}

/// Footprint `f` mapped by `slot`'s uv transform.
public UvFootprint material_footprint(MaterialGpu* m, uint slot, UvFootprint f)
{
    uint k = 6 * slot;
    float2 x = float2(1.0 + m.uv_transforms[k], m.uv_transforms[k + 1]);
    float2 y = float2(m.uv_transforms[k + 3], 1.0 + m.uv_transforms[k + 4]);
    UvFootprint g = f;
    g.uv = float2(dot(x, f.uv) + m.uv_transforms[k + 2], dot(y, f.uv) + m.uv_transforms[k + 5]);
    g.dx = float2(dot(x, f.dx), dot(y, f.dx));
    g.dy = float2(dot(x, f.dy), dot(y, f.dy));
    g.inward = float2(dot(x, f.inward), dot(y, f.inward));
    return g;
}

/// The tangent-space normal `v` read from `slot`'s texture, turned into the mesh uv's frame:
/// the texture's u and v axes are the columns of the inverse of the slot's uv transform.
public float3 material_normal_frame(MaterialGpu* m, uint slot, float3 v)
{
    uint k = 6 * slot;
    float a = 1.0 + m.uv_transforms[k];
    float b = m.uv_transforms[k + 1];
    float d = m.uv_transforms[k + 3];
    float e = 1.0 + m.uv_transforms[k + 4];
    float det = a * e - b * d;
    if (det == 0.0)
        return v;
    float s = det < 0.0 ? -1.0 : 1.0;
    float2 u_axis = normalize(float2(e, -d)) * s;
    float2 v_axis = normalize(float2(-b, a)) * s;
    return float3(u_axis * v.x + v_axis * v.y, v.z);
}

/// `MaterialGpu.tangent_set` of a frame that follows uvs a mesh doesn't carry.
public static const uint TANGENT_SET_OTHER = 2;

/// The uv set `slot` reads, 0 or 1.
public uint material_uv_set(MaterialGpu* m, uint slot)
{
    return (m.samplers[slot].modes & TEXTURE_UV_SET) != 0 ? 1 : 0;
}

/// Whether `slot`, a bound one, reads a texture at `f.uv`, that texture being `t`. A tile set moves
/// `t` to the tile there and `f` into it.
public bool material_reads(MaterialGpu* m, uint slot, uint modes, inout TextureIndex t, inout UvFootprint f)
{
    if (!may2(MAY2_TILES) || (modes & TEXTURE_TILED) == 0)
        return !texture_outside(f.uv, modes);
    t = texture_tile(m.tiles[slot], f.uv, f.inward);
    return t.index != IMAGE_NONE;
}

/// The texture footprint function: `slot`'s texture filtered over the footprint of the uv set
/// it reads, mapped by the slot's uv transform (`texture_footprint`), its channels from the
/// slot's first one on in xyzw, or `MaterialGpu.outside` past an axis of TEXTURE_CONSTANT and where
/// a tile set has no tile. Color slots come back in their texture's primaries; `material_color`
/// multiplies them by a factor. An unbound slot reads `fallback`.
public float4 material_texture(MaterialGpu* m, uint slot, UvFootprint uv[2], float4 fallback)
{
    float4 texel = float4(0.0);
    return material_shared_texture(m, slot, uv, fallback, false, texel);
}

/// `material_texture`, which leaves the texel it read in `texel`, all channels in place. A slot of
/// `MaterialGpu.shared_slots`, `shared`, takes its channels from the one there instead.
public float4 material_shared_texture(MaterialGpu* m, uint slot, UvFootprint uv[2], float4 fallback, bool shared, inout float4 texel)
{
    TextureSamplerGpu s = m.samplers[slot];
    if (!shared)
    {
        TextureIndex t = m.textures[slot];
        if (t.index == IMAGE_NONE)
            return fallback;
        UvFootprint f = material_footprint(m, slot, material_uv_set(m, slot) == 1 ? uv[1] : uv[0]);
        if (!material_reads(m, slot, s.modes, t, f))
        {
            uint k = 4 * slot;
            return float4(m.outside[k], m.outside[k + 1], m.outside[k + 2], m.outside[k + 3]);
        }
        texel = texture_footprint(t, s, f, m.texture_streams);
    }
    float4 v = texel;
    uint c = (s.modes >> TEXTURE_CHANNEL_SHIFT) & TEXTURE_CHANNEL_MASK;
    return c == 0 ? v : c == 1 ? float4(v.yzw, 1.0) : c == 2 ? float4(v.zw, 0.0, 1.0) : float4(v.w, 0.0, 0.0, 1.0);
}

/// Reports to the frame's feedback the level `material_texture` of `slot` over footprints `uv`
/// wants of the texture it reads there, where that streams, without reading it; with `point`,
/// over the footprints' uv with no extent (`texture_feedback`).
public void material_feedback(MaterialGpu* m, uint slot, UvFootprint uv[2], bool point = false)
{
    TextureIndex t = m.textures[slot];
    if (t.index == IMAGE_NONE)
        return;
    UvFootprint f = material_footprint(m, slot, material_uv_set(m, slot) == 1 ? uv[1] : uv[0]);
    TextureSamplerGpu s = m.samplers[slot];
    if (material_reads(m, slot, s.modes, t, f))
        texture_feedback(t, s, f, m.texture_streams, point);
}

/// What scalar slot `slot`, one past TEXTURE_TRANSMISSION, reads: 1 unbound.
public float material_scale(MaterialGpu* m, uint slot, UvFootprint uv[2])
{
    return material_more(m) ? material_texture(m, slot, uv, float4(1.0)).x : 1.0;
}

/// `material_color` of `slot`, one past TEXTURE_TRANSMISSION.
float3 material_more_color(MaterialGpu* m, uint slot, UvFootprint uv[2], float3 factor)
{
    return material_more(m) ? material_color(m, slot, uv, factor) : factor;
}

/// The direction in the tangent plane of `slot`, one past TEXTURE_TRANSMISSION, as an angle from
/// the mesh uv's u axis: 0 unbound.
float material_direction(MaterialGpu* m, uint slot, UvFootprint uv[2])
{
    if (!material_more(m) || !material_bound(m, slot))
        return 0.0;
    return material_texel_direction(m, slot, material_texture(m, slot, uv, float4(1.0, 0.0, 0.0, 1.0)).xy);
}

/// `material_direction` of bound slot `slot` from its texel's first two channels `v`, the
/// direction's components.
public float material_texel_direction(MaterialGpu* m, uint slot, float2 v)
{
    float3 d = material_normal_frame(m, slot, float3(v, 0.0));
    return dot(d.xy, d.xy) > 0.0 ? atan2(d.y, d.x) : 0.0;
}

/// Prepares (`texture_prepare`) every slot of `m` that a neural set stands in for over the
/// footprint of the uv set it reads, for the taps of one surface evaluation.
public void material_prepare(MaterialGpu* m, UvFootprint uv[2])
{
    texture_unprepare();
    if (!NEURAL_TEXTURES || !may2(MAY2_NEURAL_TEXTURES))
        return;
    for (uint slot = 0; slot < TEXTURE_SLOTS; slot++)
    {
        TextureIndex t = m.textures[slot];
        if (t.index == IMAGE_NONE)
            continue;
        UvFootprint f = material_footprint(m, slot, material_uv_set(m, slot) == 1 ? uv[1] : uv[0]);
        uint modes = m.samplers[slot].modes;
        if (material_reads(m, slot, modes, t, f))
            texture_prepare(t, modes, f, m.texture_streams);
    }
}

/// A surface point a medium's textures read at: uv sets 0 and 1 in xy and zw.
public static const float4 NO_MEDIUM_POINT = float4(-3.0e38);

/// What describes `m`'s interior medium, at `point` where that names one, else its factors.
public struct MediumParams
{
    float3 color;           ///< OpenPBR `transmission_color`
    float depth;            ///< m, OpenPBR `transmission_depth`
    float3 scatter;         ///< OpenPBR `transmission_scatter`
    float anisotropy;       ///< Henyey-Greenstein g of the scatter
}

float4 medium_texture(MaterialGpu* m, uint slot, float4 point)
{
    UvFootprint uv[2] = {
        { point.xy, float2(0.0), float2(0.0), float2(-1.0), float2(0.0) },
        { point.zw, float2(0.0), float2(0.0), float2(-1.0), float2(0.0) },
    };
    return material_texture(m, slot, uv, float4(1.0));
}

/// The dispersion scale and Abbe number at the point where the ray entered the medium.
public float2 material_dispersion(MaterialGpu* m, float4 point)
{
    float2 factors = float2(m.transmission_dispersion_scale, m.transmission_dispersion_abbe_number);
    if (!may2(MAY2_MEDIUM_TEXTURES) || (m.flags & MATERIAL_MEDIUM_TEXTURED) == 0 || point.x == NO_MEDIUM_POINT.x)
        return factors;
    float2 texels = float2(1.0);
    [loop]
    for (uint slot = TEXTURE_DISPERSION_SCALE; slot <= TEXTURE_DISPERSION_ABBE; slot++)
        texels[slot - TEXTURE_DISPERSION_SCALE] = medium_texture(m, slot, point).x;
    return factors * texels;
}

/// The interior medium of material `m` at `point`, as `MediumParams` describes it.
public MediumParams material_medium(MaterialGpu* m, float4 point)
{
    MediumParams p;
    p.color = m.transmission_color;
    p.depth = m.transmission_depth;
    p.scatter = m.transmission_scatter;
    p.anisotropy = m.transmission_scatter_anisotropy;
    if (!may2(MAY2_MEDIUM_TEXTURES) || (m.flags & MATERIAL_MEDIUM_TEXTURED) == 0 || point.x == NO_MEDIUM_POINT.x)
        return p;
    float depth = 1.0;
    float anisotropy = 1.0;
    // The transmission color, then depth, scattering and anisotropy share one texture read.
    [loop]
    for (uint k = 0; k < 4; k++)
    {
        uint slot = k == 0 ? TEXTURE_TRANSMISSION_COLOR : TEXTURE_TRANSMISSION_DEPTH + k - 1;
        if (!material_bound(m, slot))
            continue;
        float4 v = medium_texture(m, slot, point);
        switch (slot)
        {
        case TEXTURE_TRANSMISSION_COLOR: p.color = material_tint(m, slot, v.rgb, p.color); break;
        case TEXTURE_TRANSMISSION_DEPTH: depth = v.x; break;
        case TEXTURE_TRANSMISSION_SCATTER: p.scatter = material_tint(m, slot, v.rgb, p.scatter); break;
        case TEXTURE_TRANSMISSION_SCATTER_ANISOTROPY: anisotropy = v.x; break;
        }
    }
    p.depth *= depth;
    p.anisotropy *= anisotropy;
    return p;
}

/// Linear Rec.2020 `factor` times color slot `slot`'s texel over footprints `uv`, in linear
/// Rec.2020. The product is taken in the texture's primaries, so a factor tints a texel as it
/// would in the space the texel was authored in. An unbound slot returns `factor`.
public float3 material_color(MaterialGpu* m, uint slot, UvFootprint uv[2], float3 factor)
{
    if (!material_bound(m, slot))
        return factor;
    return material_tint(m, slot, material_texture(m, slot, uv, float4(1.0)).rgb, factor);
}

/// Linear Rec.2020 `factor` times `texel`, color slot `slot`'s texel, in linear Rec.2020: the
/// product `material_color` takes, in the texture's primaries.
public float3 material_tint(MaterialGpu* m, uint slot, float3 texel, float3 factor)
{
    uint primaries = (m.samplers[slot].modes >> TEXTURE_PRIMARIES_SHIFT) & TEXTURE_PRIMARIES_MASK;
    if (primaries == PRIMARIES_REC709)
        return mul(REC709_TO_REC2020, mul(REC2020_TO_REC709, factor) * texel);
    if (primaries == PRIMARIES_DISPLAY_P3)
        return mul(P3_TO_REC2020, mul(REC2020_TO_P3, factor) * texel);
    return factor * texel;
}
