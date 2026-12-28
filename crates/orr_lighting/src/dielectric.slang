// Dielectric and presence layers before the view dispatch. The tiles the layers rastered into,
// and the tiles beside them, are the view's traced tiles, whose paths look for a first layer. Per pixel of the traced tiles, a camera ray up to
// the opaque depth finds the first layer, whose guide the guide resolve blends into ray
// reconstruction's guides, and, for the frosted-glass term, how far its lobes blur what lies
// behind it. The guide also names the interior at the pixel's near-plane point.
module dielectric;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_color.luminance;
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.visibility;
import orr_lighting.bsdf;
import orr_lighting.media;
import orr_lighting.path;
import orr_lighting.shadow;
import orr_lighting.interiors;
import orr_lighting.guides;

// `LayerTilesRoot.flags`.
static const uint LAYER_TILES_EVERYWHERE = 1 << 0;
static const uint LAYER_TILES_NONE = 1 << 1;

// What picks the tiles the view's paths look for layers in.
public struct LayerTilesRoot
{
    GBufferGpu* gbuffer;
    LayerGuide* layers;          // the view's layer memory (`layer_tile_bits`)
    uint flags;                  // LAYER_TILES_*
    uint _pad0;
    uint _pad1;
    uint _pad2;
}

// One thread per tile: a tile is traced when it or one beside it holds a layer, or everywhere
// when a layer may lie before the near plane, the eye lies in a medium or the G-buffer has no
// layer tiles. Traced tiles join the list.
public void layer_tiles_body(LayerTilesRoot r, uint2 tile)
{
    uint2 extent = r.gbuffer.extent;
    uint columns = layer_tile_columns(extent);
    uint count = layer_tile_count(extent);
    uint rows = count / columns;
    if (tile.x >= columns || tile.y >= rows)
        return;
    uint index = tile.y * columns + tile.x;
    // No guides are written, even when the G-buffer has no marks.
    if ((r.flags & LAYER_TILES_NONE) != 0)
    {
        layer_tile_bits(r.layers, extent)[index] = 0;
        return;
    }
    uint* marks = r.gbuffer.layer_tiles;
    bool traced = marks == nullptr || (r.flags & LAYER_TILES_EVERYWHERE) != 0 || marks[count] != 0;
    for (int dy = -1; dy <= 1 && !traced; dy++)
    {
        for (int dx = -1; dx <= 1 && !traced; dx++)
        {
            int2 t = int2(tile) + int2(dx, dy);
            if (all(t >= 0) && t.x < int(columns) && t.y < int(rows))
                traced = marks[uint(t.y) * columns + uint(t.x)] != 0;
        }
    }
    layer_tile_bits(r.layers, extent)[index] = traced ? TILE_TRACED : 0;
    if (traced)
    {
        uint at;
        InterlockedAdd(layer_tile_args(r.layers, extent)[0], 1, at);
        layer_tile_list(r.layers, extent)[at] = index;
    }
}

// Sizes the layer guides' dispatch over the listed tiles: two 8 x 4 workgroups per tile.
public void layer_args_body(LayerTilesRoot r)
{
    uint* args = layer_tile_args(r.layers, r.gbuffer.extent);
    write_grid(args + 1, 2 * args[0]);
}

// The guides, in `g`, of a pixel whose first layer is hit `h`, with triangle corners `positions` and
// context `context`, of its camera `ray` with `interior` the eye's list; `primary` is the
// context its candidates took. False where the hit has no surface. Presence layers give their own
// guides at their opacity. A dielectric gives its `LayerChain`; the dominant one of its reflection
// and its chain gives depth and motion: the hit's own where reflection carries more, the
// virtual point of the chain otherwise. Diffuse albedo holds emission. Specular motion follows
// the mirror reflection's virtual point. Where transmission dominates, `frost` gets the blur
// the chain's rough interfaces give what it reaches, the widths adding in quadrature.
// `front` is the layer's overlay front word where the dominant layer lies behind it, else 0.
bool layer_guides<S : ISurfaces>(PathRoot r, Hit h, float3 positions[3], HitContext context, RayDesc ray, Interior interior, HitContext primary, out LayerGuide g, out uint64_t front)
{
    SceneRoot* s = r.scene;
    ViewConstants* v = r.view;
    float exposure = v.exposure[v.exposure_slot].pre_exposure;
    g = LayerGuide();
    front = 0;
    float3 dir = ray.Direction;
    RayCone cone = camera_cone(v);
    float spread = cone.spread;
    float own_depth = 0.0;
    float2 own_motion = float2(0.0);
    float3 camera = float3(0.0);
    PathVertex x = PathVertex();
    LayerWalk walk = LayerWalk();
    // The camera's ray, then those of the layer's refraction chain.
    for (uint k = 0; k <= r.dielectric_depth; k++)
    {
        float3 along = dir;
        Interior list = interior;
        if (k > 0)
        {
            along = walk.dir;
            list = walk.list;
            uint kind = seen_kind(v, cone);
            LayerAccept<S> ta = { s, v, along, hit_context(kind, k, cone, 0.0), 0, PRESENCE_ANY };
            ray = path_ray(vertex_origin(x, along), along, positive_infinity());
            h = trace_closest_boxes(scene_traced(s), ray, MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, ta, positions);
            walk.absorb(s, h);
            if (!h.hit)
                break;
            cone = cone_after_hit(cone, h.t, 0.0);
            context = hit_context(kind, k, cone, 0.0);
        }
        GuideHit m;
        if (!shade_guide_hit<S>(s, v, h, positions, context, ray.Origin, along, list, k > 1, exposure, m))
        {
            if (k == 0)
                return false;
            break;
        }
        x = m.vertex.x;
        if (k > 0)
        {
            if (!walk.meet(s, m, h.t, cone))
                break;
            continue;
        }

        float3 previous;
        if (!hit_previous_position(s, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, previous))
            previous = x.surface.position;
        camera = x.surface.position - v.eye_render.xyz;
        own_depth = device_depth(v, x.surface.position);
        own_motion = moved_motion(v, camera, previous - v.eye_render.xyz, 1.0);
        cone.width = cone_width(cone, eye_distance(v, x));

        // The mirror reflection's virtual point, along a ray of the path's kind and cone there.
        float3 reflected = reflect(dir, m.bsdf.facing());
        RayCone mirrored = { cone.width, cone.spread + m.bsdf.mirror_spread() };
        LayerAccept<S> ra = { s, v, reflected, hit_context(seen_kind(v, mirrored), 1, mirrored, 0.0), 0, PRESENCE_ANY };
        Hit rh = trace_closest_boxes(scene_traced(s), path_ray(vertex_origin(x, reflected), reflected, positive_infinity()), MASK_OPAQUE | MASK_DIELECTRIC, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, ra);
        g.specular_motion = rh.hit ? reprojected_motion(v, dir * (length(camera) + rh.t), 1.0) : reprojected_motion(v, dir, 0.0);
        g.specular_distance = rh.hit ? rh.t : positive_infinity();

        if (h.class_id == CLASS_PRESENCE)
        {
            float coverage = resolve_coverage<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, primary);
            g.diffuse = m.guides.diffuse + m.guides.emission;
            g.specular = m.guides.specular;
            g.normal = m.vertex.front ? x.surface.normal : -x.surface.normal;
            g.roughness = m.guides.roughness;
            g.weight = coverage;
            g.dominant = coverage >= 0.5 ? 1 : 0;
            g.depth = own_depth;
            g.motion = own_motion;
            front = g.dominant == 0 ? overlay_front_word(own_depth, own_motion, coverage) : 0;
            return true;
        }
        if (!walk.begin(s, m, dir, interior, cone))
            break;
    }

    LayerChain c = walk.end();
    float wr = c.reflected;
    float wt = c.transmitted;
    g.diffuse = c.guides.diffuse;
    g.specular = c.guides.specular;
    g.normal = c.guides.normal;
    g.roughness = c.guides.roughness;
    g.weight = 1.0;
    g.dominant = 1;
    front = wr < wt ? overlay_front_word(own_depth, own_motion, wr / (wr + wt)) : 0;
    float traveled = c.traveled;
    if (wr >= wt)
    {
        g.depth = own_depth;
        g.motion = own_motion;
    }
    else if (isfinite(traveled))
    {
        float3 q = dir * (length(camera) + traveled);
        g.depth = device_depth(v, q + v.eye_render.xyz);
        g.motion = reprojected_motion(v, q, 1.0);
    }
    else
    {
        g.depth = 0.0;
        g.motion = reprojected_motion(v, dir, 0.0);
    }
    float3 blur = c.blur;
    if ((r.dielectric_flags & DIELECTRIC_FROST) != 0 && wt > wr && blur.x > 0.0)
    {
        // The blur's radius over the width of a pixel where the chain ends; the angle alone
        // toward the sky.
        float radius = isfinite(traveled)
            ? sqrt(max(traveled * traveled * blur.x - 2.0 * traveled * blur.y + blur.z, 0.0)) / (spread * (length(camera) + traveled))
            : sqrt(blur.x) / spread;
        g.frost = pack_half(min(radius, FROST_MAX_RADIUS)) | (pack_half(guide_luminance(c.through)) << 16);
    }
    return true;
}

// The layer guide dispatch's body for `pixel`, in a traced tile: `camera_medium`, flipped at each
// surface between the eye and the near-plane point where a layer may lie there, so a near plane
// straddling a surface works; the camera ray up to the opaque depth; and the guide of its first
// layer, past opaque geometry of models that mix classes. Returns the guide's `frost`.
public uint layer_guide_body<S : ISurfaces>(PathRoot r, uint2 pixel)
{
    SceneRoot* s = r.scene;
    ViewConstants* v = r.view;
    uint2 extent = r.gbuffer.extent;
    uint index = pixel.y * extent.x + pixel.x;
    PathStart start = pinhole_start(v, r.gbuffer, pixel, true);
    Interior interior = Interior();
    if (r.camera_medium != MATERIAL_NONE)
        interior.cross(r.camera_medium, true);
    uint* marks = r.gbuffer.layer_tiles;
    if (marks == nullptr || marks[layer_tile_count(extent)] != 0 || r.camera_medium != MATERIAL_NONE)
        surface_crossings<S>(s, v, v.eye_render.xyz, start.dir, start.offset, interior);
    RayCone cone = camera_cone(v);
    float3 dir = start.dir;
    HitContext primary = hit_context(HIT_PRIMARY, 0, cone, 0.0);
    LayerAccept<S> a = { s, v, dir, primary, 0, PRESENCE_ANY };
    float3 positions[3];
    // Micromaps forced to two states, as the path's camera ray reads them, so both find the same
    // layers.
    RayDesc ray = path_ray(start.origin, dir, start.t_max);
    Hit h;
    for (;;)
    {
        h = trace_closest(scene_traced(s), ray, start.mask, RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, a, positions);
        if (!h.hit || is_layer(h))
            break;
        ray.TMin = past(h.t);
    }
    LayerGuide guide = LayerGuide();
    if (is_layer(h))
    {
        HitContext context = hit_context(HIT_PRIMARY, 0, cone, h.t);
        context.chance = pick_chance(pixel, r.frame, r.seed, 0);
        uint64_t front;
        if (layer_guides<S>(r, h, positions, context, ray, interior, primary, guide, front) && r.overlay_front != nullptr)
            r.overlay_front[index] = front;
    }
    guide.near_interior = EyeInterior(interior);
    r.layers[index] = guide;
    return guide.frost;
}
