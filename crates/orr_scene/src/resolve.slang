// The material resolve. `classify` runs one workgroup per 8 x 8 tile: it writes sky pixels
// and the HZB's finest mip, and lists the tile in every surface bin its pixels use. With
// device-generated commands `sequences` then writes one sequence per bin with tiles.
// `resolve` runs once per bin over the bin's tiles with the bin's surface id uniform: each
// pixel's surface through the linked `Surface` switch, a drawn pixel's triangle through the
// linked `Drawn` switch, the depth offset applied to depth, position and motion, and the
// G-buffer written.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_pack.mesh;
import orr_scene.producer;
import orr_scene.scene_may;
import orr_scene.splats;
import orr_gpu.sequence;
import orr_scene.surface;
import orr_scene.hit;
import orr_scene.tables;
import orr_scene.visibility;

// Its taps drive texture streaming and decode the neural sets that stand in for textures.
export static const bool TEXTURE_FEEDBACK = true;
export static const bool NEURAL_TEXTURES = true;
// Its pipelines are made for what a scene's surfaces and hits may meet (`path_may2`, `path_may3`).
export static const bool PATH_SPECIALIZES = true;

extern struct Surface : ISurfaces = StandardSurface;
extern struct Drawn : IDrawn = NoDrawn;

ORR_ROOT(RasterRoot);

groupshared uint bins_used[8];

[shader("compute")]
[numthreads(64, 1, 1)]
void classify(uint3 group: SV_GroupID, uint t: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    RasterGpu* r = root.raster;
    if (t < 8)
        bins_used[t] = 0;
    GroupMemoryBarrierWithGroupSync();
    uint tile = grid_index(group);
    uint2 pixel = tile_pixel(tile, r.tiles_x, t);
    if (all(pixel < r.gbuffer.extent))
    {
        uint index = pixel.y * r.gbuffer.extent.x + pixel.x;
        uint64_t w = r.gbuffer.visibility[index];
        r.hzb[0].store(pixel, visibility_depth(w));
        if (w == 0)
        {
            float2 uv = (float2(pixel) + 0.5) / float2(r.gbuffer.extent);
            float3 d = render_direction(v, view_direction(v, uv));
            r.a.store(pixel, uint4(0));
            r.b.store(pixel, uint2(0));
            r.motion.store(pixel, sky_motion(v, d));
            if (r.gbuffer.depth_change.index != IMAGE_NONE)
                r.gbuffer.depth_change.store(pixel, 0.0);
            if (r.gbuffer.turns.index != IMAGE_NONE)
                store_turn(r.gbuffer, pixel, still_turn(v, d, 0.0));
            r.depth[index] = 0.0;
        }
        else
        {
            uint2 bins;
            if (!visibility_bins(w, bins))
                bins = material_bins(s, r, visible_material(r.gbuffer.clusters[visibility_cluster(r.gbuffer, index, w)]));
            InterlockedOr(bins_used[bins.x >> 5], 1u << (bins.x & 31));
            InterlockedOr(bins_used[bins.y >> 5], 1u << (bins.y & 31));
        }
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint bin = t; bin < r.bins; bin += 64)
    {
        if ((bins_used[bin >> 5] & (1u << (bin & 31))) != 0)
        {
            uint slot;
            InterlockedAdd(r.bin_args[3 * bin], 1, slot);
            r.bin_tiles[bin * r.tile_capacity + slot] = tile;
        }
    }
}

// One thread per bin: a sequence running the resolve set's one pipeline over the bin's
// tiles with the bin's root, for bins with tiles only.
[shader("compute")]
[numthreads(64, 1, 1)]
void sequences(uint3 id: SV_DispatchThreadID)
{
    RasterGpu* r = root.raster;
    uint bin = id.x;
    if (bin >= r.bins)
        return;
    uint tiles = r.bin_args[3 * bin];
    if (tiles == 0)
        return;
    uint slot;
    InterlockedAdd(r.bin_args[3 * r.bins], 1, slot);
    Sequence q;
    q.pipeline = 0;
    q.root = r.bin_roots + uint64_t(bin) * BIN_ROOT_STRIDE;
    q.groups = uint3(tiles, 1, 1);
    store(r.sequences, slot, q);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void resolve(uint group: SV_GroupID, uint t: SV_GroupThreadID)
{
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    RasterGpu* r = root.raster;
    uint bin = root.value;
    uint2 pixel = tile_pixel(r.bin_tiles[bin * r.tile_capacity + group], r.tiles_x, t);
    if (any(pixel >= r.gbuffer.extent))
        return;
    uint index = pixel.y * r.gbuffer.extent.x + pixel.x;
    uint64_t w = r.gbuffer.visibility[index];
    // The record a camera ray left the pixel is read with the word, not after it.
    VisibleClusterGpu c = VisibleClusterGpu();
    if (r.gbuffer.traced != 0 && index < r.visible_capacity)
        c = r.gbuffer.clusters[index];
    if (w == 0)
        return;
    uint2 bins;
    if (!visibility_bins(w, bins))
    {
        c = r.gbuffer.clusters[visibility_cluster(r.gbuffer, index, w)];
        bins = material_bins(s, r, visible_material(c));
    }
    if (all(bins != bin))
        return;

    VisibleCluster vc = load_visible(s, c);
    PrimaryHit hit = primary_hit<Drawn>(s, v, vc, visibility_triangle(w), float2(pixel) + 0.5);
    if (surface_bin(r, s.materials[hit.input.material].surface) != bin)
        return;
    uint entry;
    if (may2(MAY2_PIXEL_CHAINS) && !visible_producer(s, vc, entry))
    {
        // The camera ray that hit it counted it.
        if (!visible_traced(vc))
            count_drawn_pixel(s, vc.instance, pixel);
    }
    float offset = 0.0;
    GSurface g;
    if (may2(MAY2_SPLATS) && visible_producer(s, vc, entry) && s.batches[entry].splats != nullptr)
    {
        g = splat_surface(s.batches[entry], vc.cluster, hit.placement, splat_eye(hit.placement, float3(0.0)), unpack_rgb9e5(vc.element));
    }
    else
    {
        g = hit_surface<Surface>(s, hit.input, visible_drawn(vc) ? NO_CLUSTER : vc.id, hit.origin, false, offset);
    }

    float3 relative = hit.relative + hit.direction * offset;
    g.position = relative + v.eye_render.xyz;
    g.raster_error = hit.error;
    g.instance = vc.instance;
    ExposureState* exposure = v.exposure + v.exposure_slot;
    g.bsdf.emission = apply_hdr_ceiling(g.bsdf.emission * exposure.pre_exposure);

    // The surface is written before motion is found, so none of it is held across that.
    GBufferWords words = encode_gsurface(g, may2(MAY2_EXTENDED) && r.x.index != IMAGE_NONE);
    uint flags = words.a.w >> 24;
    r.a.store(pixel, words.a);
    r.b.store(pixel, words.b);
    if ((flags & GBUFFER_EXTENDED) != 0)
        r.x.store(pixel, words.x);
    if ((flags & GBUFFER_LAYERS) != 0)
        r.y.store(pixel, words.y);

    // Depth and motion of the offset point.
    float3 view_pos = view_from_relative(v, relative);
    float4 clip = mul(v.clip_from_view_jittered, float4(view_pos, 1.0));
    float depth_change;
    Moved moved;
    float2 motion = visible_motion(s, v, vc, hit, visibility_triangle(w), relative, depth_change, moved);
    r.motion.store(pixel, motion);
    if (r.gbuffer.depth_change.index != IMAGE_NONE)
        r.gbuffer.depth_change.store(pixel, depth_change);
    if (r.gbuffer.turns.index != IMAGE_NONE)
        store_turn(r.gbuffer, pixel, visible_turn(s, v, vc, hit, visibility_triangle(w), relative, moved));
    r.gbuffer.origins[index] = origin_word(hit.origin_scale, offset);
    float depth = clip.z / clip.w;
    r.depth[index] = depth;
    // What lies between the triangle and the point it shows is in sight.
    if (offset > 0.0)
        r.hzb[0].store(pixel, depth);
}
