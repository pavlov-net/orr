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

// What a pixel keeps while its chain's hits shade: what its guides take from its first layer itself,
// and its near-plane interiors, written before a layer is known.
struct FirstLayer
{
    Guides guides;
    float2 motion;
    float depth;
    float depth_change;        // `GBufferGpu.depth_change`
    float distance;            // m from the eye
    float reflection_distance; // m to what its mirror reflection hits
    float2 specular_motion;
    EyeInterior near_interior; // `LayerGuide.near_interior`
}

// Each thread's, by its index in the workgroup. In shared memory, so that no register holds it
// while the chain's hits shade.
static groupshared FirstLayer first_layers[LAYER_GROUP_X * LAYER_GROUP_Y];

// The guides, in `g`, of a pixel whose first layer is hit `h`, with triangle corners `positions`
// and context `context`, of its camera `ray` with `interior` the eye's list, which its chain
// changes. False where the hit has no surface. Presence layers give their own guides at their
// opacity. A dielectric gives its `LayerChain`; the dominant one of its reflection and its chain
// gives depth and motion: the hit's own where reflection carries more, the virtual point of the
// chain otherwise. Diffuse albedo holds emission. Specular motion follows what the mirror reflection
// shows. Where transmission dominates, `frost` gets the blur the chain's rough interfaces
// give what it reaches, the widths adding in quadrature. `front` is the layer's overlay front
// word. `depth_change` is `GBufferGpu.depth_change` of what gives depth and motion.
bool layer_guides<S : ISurfaces>(PathRoot r, Hit h, float3 positions[3], HitContext context, RayDesc ray, inout Interior interior, uint thread, out LayerGuide g, out uint64_t front, out float depth_change)
{
    SceneRoot* s = r.scene;
    ViewConstants* v = r.view;
    float exposure = v.exposure[v.exposure_slot].pre_exposure;
    g = LayerGuide();
    front = 0;
    depth_change = 0.0;
    float3 dir = ray.Direction;
    RayCone cone = camera_cone(v);
    LayerWalk walk = LayerWalk();
    // The chain's direction.
    float3 along = dir;
    // The layer's hit, then those of its refraction chain. Each turn ends in the chain's next ray,
    // which then holds nothing of the hit it leaves.
    for (uint k = 0;; k++)
    {
        GuideHit m;
        if (!shade_guide_hit<S>(s, v, h, positions, context, ray, interior, k > 1, exposure, m))
        {
            if (k == 0)
                return false;
            break;
        }
        bool goes_on;
        if (k > 0)
        {
            if (!is_layer(h))
            {
                walk.arrive(m, h.t);
                break;
            }
            goes_on = walk.meet(s, m, h.t, along, interior, cone);
        }
        else
        {
            PathVertex x = m.vertex.x;
            float3 previous;
            if (!hit_previous_position(s, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, previous))
                previous = x.surface.position;
            float3 camera = x.surface.position - v.eye_render.xyz;
            float distance = length(camera);
            float own_depth = device_depth(v, x.surface.position);
            float2 own_motion = moved_motion(v, camera, previous - v.eye_render.xyz, 1.0);
            float own_depth_change = moved_depth_change(v, camera, previous - v.eye_render.xyz);
            cone.width = cone_width(cone, distance);

            Guides own = layer_own_guides(m);
            bool presence = h.class_id == CLASS_PRESENCE;
            float coverage = 1.0;
            if (presence)
            {
                HitContext primary = hit_context(HIT_PRIMARY, 0, camera_cone(v), 0.0);
                coverage = resolve_coverage<S>(s, v, dir, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics, primary);
            }

            // What the mirror reflection shows, along a ray of the path's kind and cone there.
            // The walk begins ahead of the trace, which then holds none of the hit's shading.
            float3 facing = m.bsdf.facing();
            float3 reflected = reflect(dir, facing);
            RayCone mirrored = { cone.width, cone.spread + m.bsdf.mirror_spread() };
            goes_on = !presence && walk.begin(s, m, along, interior, cone);
            RayDesc mirror_ray;
            float3 mirror_positions[3];
            HitContext mirror_context;
            if (!presence)
            {
                first_layers[thread].guides = own;
                first_layers[thread].motion = own_motion;
                first_layers[thread].depth = own_depth;
                first_layers[thread].depth_change = own_depth_change;
                first_layers[thread].distance = distance;
            }
            Hit rh = trace_guide_ray<S>(s, v, vertex_origin(x, reflected), reflected, 1, PRESENCE_ANY, mirrored, mirror_ray, mirror_positions, mirror_context);
            float reflection_distance = rh.hit ? rh.t : positive_infinity();
            TracedTriangle tri;
            float3x3 change = traced_triangle(s, h.instance_index, uint(h.cluster_id), h.primitive_index, false, tri) ? facing_normal_change(tri, facing) : float3x3(0.0);
            float2 specular_motion = mirrored_motion(v, dir, facing, change, distance, reflection_distance);
            if (presence)
            {
                g.diffuse = own.diffuse;
                g.specular = own.specular;
                g.normal = own.normal;
                g.roughness = own.roughness;
                g.weight = coverage;
                g.dominant = coverage >= 0.5 ? 1 : 0;
                g.depth = own_depth;
                g.motion = own_motion;
                depth_change = own_depth_change;
                g.specular_motion = specular_motion;
                g.specular_distance = reflection_distance;
                front = overlay_front_word(own_depth, own_motion, coverage);
                return true;
            }
            first_layers[thread].reflection_distance = reflection_distance;
            first_layers[thread].specular_motion = specular_motion;
        }
        if (!goes_on || k >= r.dielectric_depth)
            break;
        h = trace_guide_ray<S>(s, v, vertex_origin(m.vertex.x, along), along, k + 1, PRESENCE_ANY, cone, ray, positions, context);
        first_layers[thread].guides.diffuse += walk.absorb(s, h, interior);
        if (!h.hit)
            break;
    }

    FirstLayer first = first_layers[thread];
    LayerChain c = walk.end(first.guides);
    float wr = c.reflected;
    float wt = c.transmitted;
    g.diffuse = c.guides.diffuse;
    g.specular = c.guides.specular;
    g.normal = c.guides.normal;
    g.roughness = c.guides.roughness;
    g.weight = 1.0;
    g.dominant = 1;
    front = overlay_front_word(first.depth, first.motion, wt > 0.0 ? wr / (wr + wt) : 1.0);
    float traveled = c.traveled;
    g.specular_motion = first.specular_motion;
    g.specular_distance = first.reflection_distance;
    if (wr >= wt)
    {
        g.depth = first.depth;
        g.motion = first.motion;
        depth_change = first.depth_change;
    }
    else
    {
        float3 q = dir * (first.distance + traveled);
        g.depth = isfinite(traveled) ? device_depth(v, q + v.eye_render.xyz) : 0.0;
        depth_change = isfinite(traveled) ? moved_depth_change(v, q, q) : 0.0;
        g.motion = seen_motion(v, dir, first.distance + traveled);
    }
    float3 blur = c.blur;
    if ((r.dielectric_flags & DIELECTRIC_FROST) != 0 && wt > wr && blur.x > 0.0)
    {
        float spread = camera_cone(v).spread;
        // The blur's radius over the width of a pixel where the chain ends; the angle alone
        // toward the sky.
        float radius = isfinite(traveled)
            ? sqrt(max(traveled * traveled * blur.x - 2.0 * traveled * blur.y + blur.z, 0.0)) / (spread * (first.distance + traveled))
            : sqrt(blur.x) / spread;
        g.frost = pack_half(min(radius, FROST_MAX_RADIUS)) | (pack_half(guide_luminance(c.through)) << 16);
    }
    return true;
}

// The layer guide dispatch's body for `pixel`, in a traced tile: `camera_medium`, flipped at each
// surface between the eye and the near-plane point where a layer may lie there, so a near plane
// straddling a surface works; the camera ray up to the opaque depth; and the guide of its first
// layer, past opaque geometry of models that mix classes. Returns the guide's `frost`.
public uint layer_guide_body<S : ISurfaces>(PathRoot r, uint2 pixel, uint thread)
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
    first_layers[thread].near_interior = EyeInterior(interior);
    if (is_layer(h))
    {
        HitContext context = hit_context(HIT_PRIMARY, 0, cone, h.t);
        context.chance = pick_chance(pixel, r.frame, r.seed, 0);
        uint64_t front;
        float depth_change;
        if (layer_guides<S>(r, h, positions, context, ray, interior, thread, guide, front, depth_change))
        {
            if (r.gbuffer.turns.index != IMAGE_NONE && overlay_front_weight(front) >= 0.5)
                replace_turn(*r.gbuffer, pixel, hit_turn(s, v, h.instance_index, uint(h.cluster_id), h.primitive_index, h.barycentrics));
            if (guide.dominant != 0 && r.gbuffer.depth_change.index != IMAGE_NONE)
                r.gbuffer.depth_change.store(pixel, depth_change);
            if (r.overlay_front != nullptr)
                r.overlay_front[index] = front;
        }
    }
    guide.near_interior = first_layers[thread].near_interior;
    r.layers[index] = guide;
    return guide.frost;
}
