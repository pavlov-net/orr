// What a path of every source takes from its root (`path.slang`): its source and the root's
// predicates, its pixel, sampler and start, and a view path's light feedback.
module common;

import orr_shaders.packing;
import orr_shaders.abi;
import orr_shaders.math;
import orr_color.luminance;
import orr_shaders.random;
import orr_shaders.sampling;
import orr_shaders.trace;
import orr_shaders.hits;
import orr_pack.mesh;
import orr_scene.hit;
import orr_scene.visibility;
import orr_lighting.bsdf;
import orr_lighting.media;
import orr_lighting.environment;
import orr_scene.lights;
import orr_lighting.light_sampling;
import orr_lighting.learned_light;
import orr_shaders.pipeline;
import orr_lighting.world_cache;
import orr_lighting.subsurface;
import orr_lighting.shadow;
import orr_lighting.openpbr;
import orr_lighting.interiors;
import orr_lighting.froxels;
import orr_lighting.spectrum;
import orr_lighting.caustics;
import orr_lighting.guides;
import orr_lighting.path;
import orr_lighting.path.state;
import orr_lighting.specialize;

// `PathRoot.source`: which paths a root runs.
[Host] static const uint PATH_SOURCE_VIEW = 0;
[Host] static const uint PATH_SOURCE_BACKGROUND = 1;
[Host] static const uint PATH_SOURCE_UPDATE = 2;
[Host] static const uint PATH_SOURCE_PHOTON = 3;
// The froxels' jobs whose light comes through the surfaces of solid glass, which the view's
// pipeline walks in a launch of their own before its paths (`froxel_walks`).
[Host] static const uint PATH_SOURCE_FROXEL = 4;

// A view launch runs its pixels' paths or their companion wavelengths.
[Host] static const uint COMPANIONS_NONE = 0;
[Host] static const uint COMPANIONS_RUN = 1;
// Or its groups may leave their last paths (`leaves_paths`), and a launch over those takes them on.
[Host] public static const uint PATHS_LEFT = 2;
[Host] public static const uint PATHS_RESUMED = 3;

// A companion entry's first word (`CompanionList`): its hero's item (bits 0-28), whether it is its
// pixel's first (bit 29), and its pixel's companions, less one (bits 30-31).
public uint companion_word(uint item, bool first, uint companions)
{
    return item | (first ? 1u << 29 : 0u) | ((companions - 1) << 30);
}
public uint companion_item(uint word) { return word & 0x1FFFFFFFu; }
public bool companion_first(uint word) { return (word & (1u << 29)) != 0; }
public uint companion_count(uint word) { return (word >> 30) + 1; }

// A companion entry's second word: its hero's snapshot (bits 2-31) and which of the four
// wavelengths it is, 1-3 (bits 0-1).
public uint companion_start(uint snapshot, uint k) { return (snapshot << 2) | k; }
public uint start_snapshot(uint start) { return start >> 2; }
public uint start_wavelength(uint start) { return start & 0x3u; }

// The `index`th hero's snapshot in `list`.
public uint4* companion_snapshot(CompanionList* list, uint index)
{
    return list.snapshots + index * SNAPSHOT_WORDS;
}

// The word of its hero's snapshot that is the own one of the companion of `start`: its direction
// and value until its run, then the pre-exposed light it gathered, and in the last lane what of it
// the full path of a block takes for the block's other pixels too (`pack_signed9e5`).
public uint4* companion_own(CompanionList* list, uint start)
{
    return companion_snapshot(list, start_snapshot(start)) + (SNAPSHOT_COMPANIONS - 1) + start_wavelength(start);
}

// What the full path of a block took of the light that is each of the block's pixels'
// (LIGHT_WALKS_APART), pre-exposed: as much as one of them takes, and the `guide_luminance` of what
// it adds to `LayerGuide.background`. The path's own pixel holds its own share of both.
public struct BlockLight
{
    float3 light;
    float background;
}

uint2* block_light_words(PathRoot r, uint2 pixel)
{
    uint2 block = pixel >> firstbitlow(r.block);
    return r.launch.block_light + block.y * path_blocks(r).x + block.x;
}

// That of the block that holds `pixel`.
public BlockLight block_light(PathRoot r, uint2 pixel)
{
    uint2 words = *block_light_words(r, pixel);
    float2 rg = unpack_half2x16(words.x);
    float2 b = unpack_half2x16(words.y);
    return { float3(rg, b.x), b.y };
}

public void store_block_light(PathRoot r, uint2 pixel, BlockLight kept)
{
    float4 v = quantize_half(float4(apply_hdr_ceiling(kept.light), kept.background), 0.5);
    *block_light_words(r, pixel) = uint2(pack_half2x16(v.xy), pack_half2x16(v.zw));
}

// The first surface of `pixel` under learned light (`LearnedSurface`), in the words the stages of a
// path hand on to each other.
uint4* learned_words(PathRoot r, uint2 pixel)
{
    return (uint4*)(learned_data(r).surfaces + pixel.y * r.gbuffer.extent.x + pixel.x);
}

public void store_learned(PathRoot r, uint2 pixel, LearnedSurface hit)
{
    uint4* words = learned_words(r, pixel);
    store_coherent(words, uint4(asuint(hit.position), hit.normal));
    store_coherent(words + 1, uint4(asuint(hit.light), hit.view));
    store_coherent(words + 2, uint4(hit.through, hit.diffuse, hit.specular, hit.state));
}

// LEARNED_* bits.
public uint learned_state(PathRoot r, uint2 pixel)
{
    return load_coherent(learned_words(r, pixel) + 2).w;
}

public void add_learned_state(PathRoot r, uint2 pixel, uint bits)
{
    uint4* at = learned_words(r, pixel) + 2;
    uint4 w = load_coherent(at);
    store_coherent(at, uint4(w.xyz, w.w | bits));
}

public float3 load_learned_light(PathRoot r, uint2 pixel)
{
    return asfloat(load_coherent(learned_words(r, pixel) + 1).xyz);
}

public void store_learned_light(PathRoot r, uint2 pixel, float3 light)
{
    uint4* at = learned_words(r, pixel) + 1;
    store_coherent(at, uint4(asuint(light), load_coherent(at).w));
}

// What of the light a whole path finds past a surface whose reflections it traces came by the other
// lobes.
public float3 load_learned_matte(PathRoot r, uint2 pixel)
{
    return unpack_rgb9e5(load_coherent(learned_words(r, pixel) + 2).z);
}

public void store_learned_matte(PathRoot r, uint2 pixel, float3 matte)
{
    uint4* at = learned_words(r, pixel) + 2;
    uint4 w = load_coherent(at);
    store_coherent(at, uint4(w.xy, pack_rgb9e5(matte), w.w));
}

// Adds pre-exposed `light` to the texel the view's paths wrote of `pixel`, up to the HDR ceiling:
// what the texel then holds.
public float3 add_radiance(PathRoot r, uint2 pixel, float3 light)
{
    RWTexture2D<float4> radiance = r.radiance.get();
    float4 texel = radiance[pixel];
    texel.rgb = quantize_half(apply_hdr_ceiling(texel.rgb + light), 0.5);
    radiance[pixel] = texel;
    return texel.rgb;
}

// Whether `pixel`, whose path starts on a G-buffer surface where `surface`, runs a second path for
// the frosted-glass term behind its layers: where it has a blur, however narrow, and the term may
// read it, for its own or for a neighbor's wider one. Every other pixel keeps its own luminance
// there.
public bool frosted_twice(PathRoot r, uint2 pixel, bool surface)
{
    uint2 extent = r.gbuffer.extent;
    uint read = TILE_TRACED | TILE_BLURRED;
    return surface && frost_pass(r) && (pixel_tile_bits(r.layers, extent, pixel) & read) == read
        && r.layers[pixel.y * extent.x + pixel.x].frost != 0;
}

// `r.mode`, which is PATH_FULL in a pipeline that shows no debug view.
public uint path_mode(PathRoot r)
{
    return may(MAY_DEBUG) ? r.mode : PATH_FULL;
}

// Whether the view of `r` has a frosted-glass pass, camera rays traced through a lens (the
// reference's, whose aperture of 0 is a pinhole), froxels.
public bool frost_pass(PathRoot r) { return may(MAY_FROST) && (r.dielectric_flags & DIELECTRIC_FROST) != 0; }
public bool thin_lens(PathRoot r) { return from_view(r) && path_reference(r); }
public bool has_froxels(PathRoot r) { return may(MAY_FROXELS) && r.froxels != nullptr; }

// Whether a pipeline made for the source of bit `bit` runs no other source's paths, so its root's
// source is known where it is made. A view's pipeline may run the froxel source too.
public bool sole_source(uint bit)
{
    uint others = (MAY_VIEW | MAY_BACKGROUND | MAY_UPDATE | MAY_PHOTON) & ~bit;
    return PATH_SPECIALIZES && may(bit) && !may_any(others) && !(bit == MAY_VIEW && froxel_source_may());
}

// Whether the pipeline may run the froxel source: a view's whose paths read froxels and may take
// manifold walks.
public bool froxel_source_may()
{
    return may(MAY_VIEW) && may(MAY_FROXELS) && may2(MAY2_MANIFOLDS);
}

// Whether the paths of `r` are of `source`, which the pipeline may not run at all, or may run
// alone.
public bool from_view(PathRoot r) { return may(MAY_VIEW) && (sole_source(MAY_VIEW) || r.source == PATH_SOURCE_VIEW); }
public bool from_background(PathRoot r) { return may(MAY_BACKGROUND) && (sole_source(MAY_BACKGROUND) || r.source == PATH_SOURCE_BACKGROUND); }
public bool from_update(PathRoot r) { return may(MAY_UPDATE) && (sole_source(MAY_UPDATE) || r.source == PATH_SOURCE_UPDATE); }
public bool from_photon(PathRoot r) { return may(MAY_PHOTON) && (sole_source(MAY_PHOTON) || r.source == PATH_SOURCE_PHOTON); }
public bool from_froxel(PathRoot r) { return froxel_source_may() && r.source == PATH_SOURCE_FROXEL; }

// Whether the root's view leaves light to a network (`ViewLighting::learned_light`).
public bool learned_light(PathRoot r)
{
    return may3(MAY3_LEARNED_LIGHT) && from_view(r) && r.source_data != nullptr;
}

// What it keeps for that, where it does.
public LearnedLightGpu* learned_data(PathRoot r)
{
    return (LearnedLightGpu*)r.source_data;
}

// Whether the root's paths note what they find of a pixel's first surface for the network: its first
// path does, not a companion or one that runs again.
public bool notes_learned(PathRoot r)
{
    return learned_light(r) && !companion_launch(r) && !replays_paths(r);
}

// Whether the path of `pixel` runs whole under learned light.
public bool learned_whole(PathRoot r, uint2 pixel)
{
    return learned_warms(learned_data(r)) || full_at(r, pixel);
}

// Whether the root's camera rays are a thin lens's, traced from a point of the lens: a view's
// through the reference's lens, and every background layer's path.
public bool lens_paths(PathRoot r)
{
    return thin_lens(r) || from_background(r);
}

// Whether `r`'s launch runs a view's companions (`CompanionList`).
public bool companion_launch(PathRoot r) { return may(MAY_DISPERSION) && r.launched == COMPANIONS_RUN; }

// Rows of the strips a view's items run through.
static const uint PATH_TILE = 8;

// The pixel of the path of item `index` of the root's source: a photon's place in its rows, an
// update block's pixel, or a view's pixel. A view's items take the pixels in strips of PATH_TILE
// rows, column by column within one, so that the threads of a group start on pixels near each
// other.
public uint2 item_pixel(PathRoot r, uint index)
{
    if (from_photon(r))
        return uint2(index % PHOTON_ROW, index / PHOTON_ROW);
    if (from_update(r))
    {
        uint columns = path_blocks(r).x;
        return block_pixel(r, uint2(index % columns, index / columns), UPDATE_STREAM);
    }
    uint y = uint((uint64_t(index) * r.width_multiplier) >> (31 + firstbithigh(r.width)));
    return strip_place(index, y, r.width, r.gbuffer.extent.y);
}

// The place of item `index` in a grid of `rows` rows `columns` wide, whose items run through strips
// of PATH_TILE rows, column by column within one; `y` is its row counted row by row. The rows past
// the last whole strip come one by one.
uint2 strip_place(uint index, uint y, uint columns, uint rows)
{
    uint row = y & ~(PATH_TILE - 1);
    if (row + PATH_TILE > rows)
        return uint2(index - y * columns, y);
    uint along = index - row * columns;
    return uint2(along / PATH_TILE, row + along % PATH_TILE);
}

// The pixel of the full path of item `index` of a launch of a view's full paths
// (LIGHT_FULL_PATHS), whose items take the view's blocks as a view's take its pixels.
public uint2 full_pixel(PathRoot r, uint index)
{
    uint2 blocks = path_blocks(r);
    return block_pixel(r, strip_place(index, index / blocks.x, blocks.x, blocks.y));
}

// The view item whose pixel is `pixel`: `item_pixel`'s inverse over a view's strips.
public uint view_item(PathRoot r, uint2 pixel)
{
    uint row = pixel.y & ~(PATH_TILE - 1);
    if (row + PATH_TILE > r.gbuffer.extent.y)
        return pixel.y * r.width + pixel.x;
    return row * r.width + pixel.x * PATH_TILE + (pixel.y - row);
}

// The stream of the sampler a path of the root's source draws from.
public uint path_stream(PathRoot r)
{
    return r.seed ^ (from_background(r) ? DOF_STREAM : from_update(r) ? UPDATE_STREAM : from_photon(r) ? PHOTON_STREAM : 0u);
}

// The sampler a path of `pixel` of the root's source starts with. The grid's photons number their
// samples by the frames they run in, so the frames between leave no gaps in their sequences.
public Sampler path_sampler(PathRoot r, uint2 pixel)
{
    bool shots = from_photon(r) && !maps_photons(r.caustics);
    return Sampler(pixel, shots ? r.caustics.source.shots : r.frame, path_stream(r));
}

// The jitter `pixel`'s environment marches with.
public float sky_jitter(PathRoot r, uint2 pixel)
{
    Sampler rng = Sampler(pixel, r.frame, path_stream(r) ^ SKY_STREAM);
    return rng.next();
}

// Whether `pixel` lies on a tile the view's layer guides traced.
public bool pixel_traced(PathRoot r, uint2 pixel)
{
    return (pixel_tile_bits(r.layers, r.gbuffer.extent, pixel) & TILE_TRACED) != 0;
}

// Whether the root's mode is a debug view of the first vertex alone, which a view's start writes.
public bool first_vertex_mode(PathRoot r)
{
    uint mode = path_mode(r);
    return mode == PATH_CACHE || mode == PATH_CACHE_LOD || mode == PATH_ORIGIN_BIAS || mode == PATH_CAUSTICS;
}

// The start of the background layer's path of `pixel` with its sampler `rng`, on a marked pixel:
// its lens ray past the mask's depth. Elsewhere false, with the pixel's texel (0, 0, 0, -1)
// written.
public bool background_path_start(PathRoot r, uint2 pixel, inout Sampler rng, out PathStart start)
{
    start = PathStart();
    float mask = r.dof_mask.get<Texture2D<float>>().Load(int3(pixel, 0));
    if (!(mask > 0.0))
    {
        r.dof_background.store(pixel, float4(0.0, 0.0, 0.0, -1.0));
        return false;
    }
    float near = r.view.clip_from_view[2][3];
    start = lens_start(r, pixel, r.dof_aperture, *r.dof_focus, near / mask, rng);
    return true;
}

// What a view path's record keeps of its light feedback.
public struct StoredViewLights
{
    uint feedback;
    float total;
    // A random state, in whose FED_BITS lies what the path's first vertex took of the directional
    // light (`fed_word`).
    uint state;
    float first_distance;
}

// Whether light that added `contribution` of luminance takes part in a view's light feedback.
public bool view_light_counts(float contribution)
{
    return contribution > 0.0 && isfinite(contribution);
}

// A view's light feedback once light `id` added `contribution` of luminance, which
// `view_light_counts`: one of the lights, chosen in proportion to what each added.
public void view_light(inout StoredViewLights p, uint id, float contribution)
{
    p.total += contribution;
    uint drawn = pcg(p.state & ~FED_BITS);
    p.state = (p.state & FED_BITS) | (drawn & ~FED_BITS);
    if (unit_float(drawn) * p.total < contribution)
        p.feedback = id;
}

// ---------------------------------------------------------------------------------------------
// What a path's shaders derive from it

public bool has(uint flags, uint bit)
{
    return (flags & bit) != 0;
}

// Whether a path with `throughput` goes on: it carries light, and finite light.
public bool carries(float3 throughput)
{
    return any(throughput > 0.0) && all(isfinite(throughput));
}
