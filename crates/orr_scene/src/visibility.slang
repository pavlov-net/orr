/// One view's raster state, shared by the culling, raster, resolve and HZB kernels, and the
/// geometry helpers they share.
module visibility;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.turn;
import orr_pack.mesh;
import orr_pack.splats;
import orr_scene.producer;
import orr_scene.scene_may;
import orr_scene.splats;
__exported import orr_scene.drawn;
__exported import orr_scene.hit;

/// `RasterGpu.counts` entries.
public static const uint COUNT_VISIBLE = 0;          ///< visible clusters asked for, past capacity too
public static const uint COUNT_VISIBLE_DROPPED = 1;  ///< visible clusters past capacity
public static const uint COUNT_WORK_DROPPED = 2;     ///< second-pass work past capacity
public static const uint COUNT_DRAWS = 3;            ///< 1: the draw count of the indirect draws
public static const uint COUNT_WORK = 4;             ///< second-pass work items asked for
public static const uint COUNT_OPAQUE = 5;           ///< hardware opaque draws
public static const uint COUNT_ALPHA = 6;            ///< hardware alpha draws
public static const uint COUNT_SOFTWARE = 7;         ///< clusters the software raster draws
public static const uint COUNT_PARTICLES = 8;        ///< visible particle clusters
public static const uint COUNT_OCCLUDED_INSTANCES = 9; ///< instances the first pass found occluded
public static const uint COUNT_OCCLUDED_CLUSTERS = 10; ///< clusters the first pass found occluded
public static const uint COUNT_SECOND_PASS = 11;     ///< clusters drawn by the second pass
public static const uint COUNT_HIDDEN = 12;          ///< clusters both passes found occluded
public static const uint COUNT_OPAQUE_BASE = 13;     ///< list entries the first pass drew
/// list entries of alpha draws the first pass drew
public static const uint COUNT_ALPHA_BASE = 14;
/// list entries of the software raster the first pass drew
public static const uint COUNT_SOFTWARE_BASE = 15;
public static const uint COUNT_COVERAGE = 16;        ///< visible dielectric and presence clusters
public static const uint COUNT_SMOKE = 17;          ///< visible smoke clusters
public static const uint COUNTS = 18;                ///< how many COUNT_* entries there are

/// `RasterGpu.flags`.
public static const uint RASTER_OCCLUSION = 1; // the first pass tests the previous frame's HZB

/// `RasterGpu.slot_visibility`, per instance slot.
public static const uint SLOT_CULLED = 0;
public static const uint SLOT_VISIBLE = 1;    ///< the first pass draws its clusters
public static const uint SLOT_OCCLUDED = 2;   ///< the first pass found it occluded
public static const uint SLOT_REVEALED = 3;   ///< the second pass draws its clusters

// The software raster's largest screen rect, in pixels: its edge functions stay in 32 bits
// up to here.
static const float SOFTWARE_MAX_PIXELS = 128.0;

/// A view's raster passes: what they write and read.
public struct RasterGpu
{
    GBufferGpu gbuffer;       ///< what later passes read
    ClusterWork* candidates;  ///< the scene's raster candidate cut, which the first pass culls; null in a traced view
    ClusterWork* work;        ///< what the second pass retests
    uint* args;               ///< workgroups x, y, z: work, software, smoke
    uint* draw_args;          ///< per DRAW_* list, each of its `draws` mesh draws' workgroups x, y, z
    uint* opaque;             ///< visible clusters with opaque triangles, hardware path
    uint* alpha;              ///< visible clusters with alpha-tested triangles, hardware path
    uint* software;           ///< visible clusters of the software raster
    uint* particles;          ///< visible clusters of particle entries, for the transparency point
    uint* coverage;           ///< visible dielectric and presence clusters, for the layer tiles
    uint* smoke;              ///< visible clusters of smoke entries, for the froxels
    uint* counts;             ///< COUNT_*
    uint* slot_visibility;    ///< per instance slot: SLOT_*; null in a traced view
    uint* bin_args;           ///< per surface bin: x, y, z; then the resolve's sequence count
    uint* bin_tiles;          ///< per bin: tile_capacity tile indices
    uint64_t sequences;       ///< the resolve's device-generated sequences, one per bin at most
    uint64_t bin_roots;       ///< per bin: its resolve root, BIN_ROOT_STRIDE bytes apart
    float* depth;             ///< per pixel: resolved reverse-Z depth
    WImage2D<uint4> a;         ///< the visibility buffer's first target
    WImage2D<uint2> b;         ///< the visibility buffer's second target
    WImage2D<uint4> x;         ///< index IMAGE_NONE without the extended targets
    WImage2D<uint4> y;         ///< with `x`
    WImage2D<float2> motion;   ///< per pixel motion
    WImage2D<float> hzb[16];   ///< `gbuffer.hzb`, per mip
    uint tiles_x;             ///< $8 \times 8$ tiles per row
    uint tile_capacity;        ///< tiles each bin's list holds
    uint candidate_capacity;   ///< entries of `candidates`
    uint work_capacity;        ///< second-pass work items the list holds
    uint visible_capacity;     ///< visible clusters the list holds
    uint bins;                ///< surface bins: linked surfaces + 1
    float software_pixels;    ///< longest screen-rect side the software raster takes; 0 off
    uint flags;               ///< RASTER_*
    uint slots;               ///< instance slots to walk
    uint draws;               ///< mesh draws over each DRAW_* list
    uint draw_groups;         ///< list entries one of them covers at most, whole rows of GRID_X
    uint draw_first;          ///< in the record a mesh draw takes: the first list entry it covers
    uint _pad;                ///< zero
}

/// `RasterGpu.args` offsets.
public static const uint ARGS_WORK = 0;
public static const uint ARGS_SOFTWARE = 3; ///< the software raster's dispatch
public static const uint ARGS_SMOKE = 6;    ///< the smoke clusters' dispatch
static const uint ARGS = 9;

/// The lists mesh draws take, by their place in `RasterGpu.draw_args`. A mesh draw launches a
/// bounded number of workgroups, so each list takes `RasterGpu.draws` draws of up to
/// `draw_groups` entries.
public static const uint DRAW_OPAQUE = 0;
public static const uint DRAW_ALPHA = 1;     ///< alpha-tested clusters
public static const uint DRAW_COVERAGE = 2;  ///< dielectric and presence clusters
public static const uint DRAW_PARTICLES = 3; ///< particle clusters
public static const uint DRAW_LISTS = 4;     ///< the lists

/// Share of its depth a dielectric or presence surface may lie behind the opaque surface of a pixel
/// and still mark the pixel's layer tile, which keeps one resting on an opaque surface.
public static const float LAYER_DEPTH_SLACK = 1e-3;

/// The width of the rows a grid of workgroups covers what it reads in: the smallest maximum Vulkan
/// allows. Every row is full, so a workgroup checks `grid_index` against the count of what it reads.
[Host] public static const uint GRID_X = 65535;

/// The width and height of a grid of `n` workgroups in rows of the largest width Vulkan allows;
/// workgroups past `n` check `grid_index`.
public uint2 grid_size(uint n)
{
    return uint2(min(n, GRID_X), (n + GRID_X - 1) / GRID_X);
}

/// The indirect dispatch arguments, at `args`, of a grid of `n` workgroups (`grid_size`).
public void write_grid(uint* args, uint n)
{
    uint2 size = grid_size(n);
    args[0] = size.x;
    args[1] = size.y;
    args[2] = 1;
}

/// The index of workgroup `group` of a grid `write_grid` laid out.
public uint grid_index(uint3 group)
{
    return group.y * GRID_X + group.x;
}

/// The index of dispatched thread `id` of such a grid, of workgroups of 64 threads along x.
public uint grid_thread(uint3 id)
{
    return id.y * (64 * GRID_X) + id.x;
}

/// The instance slot that dispatched thread `id` takes of the scene's awake blocks and lone slots, in a
/// kernel over them (BLOCK_ARGS); false past the last of the scene's `slots`. The thread's index is
/// the slot's `awake_place`.
public bool awake_slot(SceneRoot* s, uint3 id, uint slots, out uint slot)
{
    uint t = grid_thread(id);
    uint walked = s.blocks[BLOCK_LISTED] * SLOT_BLOCK;
    bool any = t < walked + s.blocks[BLOCK_LONE_LISTED];
    slot = any ? placed_slot(s, t) : 0;
    // The block of a lone slot may have woken since, and lists the slot itself.
    if (t >= walked)
        any = any && (*block_state(s, slot / SLOT_BLOCK) & BLOCK_STATE) == BLOCK_LONE;
    return any && slot < slots;
}

/// Sizes the mesh draws over list `list`'s `n` entries: draw $i$ takes them from
/// $i \cdot \mathit{draw\_groups}$.
public void write_draws(RasterGpu* r, uint list, uint n)
{
    for (uint i = 0; i < r.draws; i++)
    {
        uint first = min(n, i * r.draw_groups);
        write_grid(r.draw_args + 3 * (list * r.draws + i), min(n - first, r.draw_groups));
    }
}

/// The index of a new visible cluster, or false past capacity.
public bool add_visible(RasterGpu* r, VisibleClusterGpu vc, out uint visible)
{
    InterlockedAdd(r.counts[COUNT_VISIBLE], 1, visible);
    if (visible >= r.visible_capacity)
    {
        InterlockedAdd(r.counts[COUNT_VISIBLE_DROPPED], 1);
        return false;
    }
    r.gbuffer.clusters[visible] = vc;
    return true;
}

/// The bin whose resolve takes linked surface `surface`.
public uint surface_bin(RasterGpu* r, uint surface)
{
    return may2(MAY2_LINKED) && surface < r.bins ? surface : 0;
}

/// The bins of the front of material `material` and of its back, which a pixel's hit may turn out to
/// show: the front's where it has none.
public uint2 material_bins(SceneRoot* s, RasterGpu* r, uint material)
{
    MaterialGpu* m = s.materials + material;
    return uint2(surface_bin(r, m.surface), surface_bin(r, (m.flags & MATERIAL_HAS_BACK) != 0 ? s.materials[m.back].surface : m.surface));
}

/// Bytes between the bins' roots: the largest uniform buffer offset alignment Vulkan allows.
public static const uint BIN_ROOT_STRIDE = 256;

/// What every raster dispatch and draw takes.
public struct RasterRoot
{
    SceneRoot* scene;         ///< the scene
    ViewConstants* view;      ///< the view
    RasterGpu* raster;        ///< the view's raster record
    uint value;               ///< the dispatch's bin, HZB mip or producer entry
    uint _pad;                ///< zero
}

/// The current or `previous` transform of `index` in `group` relative to the eye. False when the
/// group hides the instance.
public bool placement(GroupGpu* g, uint frame, uint index, ViewConstants* v, out Placement p)
{
    return placement(g, frame, index, v.eye_cell.xyz, v.eye_offset.xyz, uint(v.eye_cell.w), p);
}

/// The instance's current placement.
public bool instance_placement(SceneRoot* s, InstanceGpu inst, ViewConstants* v, out Placement p)
{
    GroupGpu* g = s.groups + inst.group;
    return placement(g, false, inst.group_index, v, p);
}

/// A view-space point from an eye-relative render-space one.
public float3 view_from_relative(ViewConstants* v, float3 x)
{
    return mul(v.view_from_world_rotation, float4(x, 0.0));
}

/// Previous uv minus current uv of a direction `d` at infinity.
public float2 sky_motion(ViewConstants* v, float3 d)
{
    float4 cur = mul(v.clip_from_view, float4(view_from_relative(v, d), 0.0));
    float4 prev = mul(v.prev_clip_from_view, float4(mul(v.prev_view_from_world_rotation, float4(d, 0.0)), 0.0));
    return motion_between(prev, cur);
}

/// Previous uv minus current uv of a point `relative` to the eye that did not move.
public float2 still_motion(ViewConstants* v, float3 relative)
{
    float4 current = mul(v.clip_from_view, float4(view_from_relative(v, relative), 1.0));
    float3 prev_relative = relative + v.eye_motion.xyz;
    float4 previous = mul(v.prev_clip_from_view, float4(mul(v.prev_view_from_world_rotation, float4(prev_relative, 0.0)), 1.0));
    return motion_between(previous, current);
}

/// Reverse-Z device depth of render-space point `p`, as the jittered projection places it.
public float device_depth(ViewConstants* v, float3 p)
{
    return relative_depth(v, p - v.eye_render.xyz);
}

/// `device_depth` of eye-relative point `x`.
public float relative_depth(ViewConstants* v, float3 x)
{
    float4 clip = mul(v.clip_from_view_jittered, float4(view_from_relative(v, x), 1.0));
    return clip.z / clip.w;
}

/// Render pixels per radian where the camera looks.
public float pixels_per_radian(ViewConstants* v)
{
    return 0.5 * float(v.extent.y) * abs(v.clip_from_view[1][1]);
}

/// `size` (m) at the nearest point of the sphere at eye-relative `center` of `radius` m, in
/// render pixels.
public float projected_length(ViewConstants* v, float3 center, float radius, float size)
{
    float near = v.clip_from_view[2][3];
    float d = max(length(center) - radius, near);
    return size / d * pixels_per_radian(v);
}

// The `exact_` functions do arithmetic that two kernels, or two sites of one, must round
// alike: each operation is a scalar instruction in a `precise` variable's own initializer,
// which marks it as one a driver may not contract with another. The mark reaches neither the
// arguments of a call nor `mul`, `dot` and `length`, which are one instruction each.

/// `place(p, x)`.
public float3 exact_place(Placement p, float3 x)
{
    float3x3 l = p.linear;
    float3 t = p.translation;
    precise float a = l[0].x * x.x + l[0].y * x.y + l[0].z * x.z + t.x;
    precise float b = l[1].x * x.x + l[1].y * x.y + l[1].z * x.z + t.y;
    precise float c = l[2].x * x.x + l[2].y * x.y + l[2].z * x.z + t.z;
    return float3(a, b, c);
}

/// `mul(m, float4(x, 0.0))`: `view_from_relative` by `m`.
public float3 exact_rotate(float3x4 m, float3 x)
{
    precise float a = m[0].x * x.x + m[0].y * x.y + m[0].z * x.z;
    precise float b = m[1].x * x.x + m[1].y * x.y + m[1].z * x.z;
    precise float c = m[2].x * x.x + m[2].y * x.y + m[2].z * x.z;
    return float3(a, b, c);
}

/// `placed_after(p, m)`.
public Placement exact_placed_after(Placement p, float3x4 m)
{
    float3x4 l = affine(p.linear, float3(0.0));
    float3 a = exact_rotate(l, float3(m[0].x, m[1].x, m[2].x));
    float3 b = exact_rotate(l, float3(m[0].y, m[1].y, m[2].y));
    float3 c = exact_rotate(l, float3(m[0].z, m[1].z, m[2].z));
    Placement o;
    o.linear = float3x3(float3(a.x, b.x, c.x), float3(a.y, b.y, c.y), float3(a.z, b.z, c.z));
    o.translation = exact_place(p, affine_translation(m));
    o.scale = largest_scale(o.linear);
    o.frame = p.frame + max_component(abs(o.translation - p.translation));
    return o;
}

/// `mul(m, float4(x, 1.0))`.
public float4 exact_project(float4x4 m, float3 x)
{
    precise float a = m[0].x * x.x + m[0].y * x.y + m[0].z * x.z + m[0].w;
    precise float b = m[1].x * x.x + m[1].y * x.y + m[1].z * x.z + m[1].w;
    precise float c = m[2].x * x.x + m[2].y * x.y + m[2].z * x.z + m[2].w;
    precise float d = m[3].x * x.x + m[3].y * x.y + m[3].z * x.z + m[3].w;
    return float4(a, b, c, d);
}

// `length(x)`.
float exact_length(float3 x)
{
    precise float q = x.x * x.x + x.y * x.y + x.z * x.z;
    return sqrt(q);
}

/// Distances from a focus clamp here, so a sphere around a focus takes its finest
/// clusters.
public static const float FOCUS_NEAR = 0.01;

/// The sphere around the model's bounds, in mesh space.
public float4 model_sphere(ModelGpu* model)
{
    return float4(0.5 * (model.bounds_min + model.bounds_max), 0.5 * length(model.bounds_max - model.bounds_min));
}

/// Whether the DAG mesh has a merged stage: roots past the part stage's, one per part and
/// section.
public bool mesh_has_merged_stage(MeshGpu* mesh)
{
    return mesh.root_count > mesh.part_count * mesh.section_count;
}

/// `error` (m, mesh space) over `sphere` placed by `p` relative to a focus, the sphere taken
/// `slack` m nearer, in pixels at `pixels_per_radian`: the projection the traversal tests its
/// thresholds with.
public float focus_pixels(Placement p, float4 sphere, float error, float pixels_per_radian, float slack = 0.0)
{
    float3 c = exact_place(p, sphere.xyz);
    precise float gap = exact_length(c) - sphere.w * p.scale - slack;
    float d = max(gap, FOCUS_NEAR);
    precise float e = error * p.scale / d * pixels_per_radian;
    return e;
}

/// `pixel_from_clip(v, clip)`.
public float2 exact_pixel(ViewConstants* v, float4 clip)
{
    precise float2 ndc = clip.xy / clip.w;
    precise float2 unit = ndc * 0.5 + 0.5;
    precise float2 xy = unit * float2(v.extent);
    return xy;
}

/// False when the sphere at eye-relative `center` lies wholly outside the view frustum.
public bool sphere_visible(ViewConstants* v, float3 center, float radius)
{
    float3 c = exact_rotate(v.view_from_world_rotation, center);
    float4x4 m = v.clip_from_view_jittered;
    precise float4 left = m[3] + m[0];
    precise float4 right = m[3] - m[0];
    precise float4 bottom = m[3] + m[1];
    precise float4 top = m[3] - m[1];
    precise float4 far = m[3] - m[2];
    float4 planes[5] = { left, right, bottom, top, far };
    for (uint i = 0; i < 5; i++)
    {
        float4 q = planes[i];
        precise float d = q.x * c.x + q.y * c.y + q.z * c.z + q.w;
        precise float reach = -radius * exact_length(q.xyz);
        if (d < reach)
            return false;
    }
    return true;
}

/// Whether the sphere at eye-relative `center` of `radius` reaches the space between the eye
/// and the near plane, which the frustum test leaves out.
public bool near_eye(ViewConstants* v, float3 center, float radius)
{
    precise float gap = exact_length(center) - radius;
    return gap < near_reach(v);
}

// How far from the eye the space between it and the near plane reaches, with a margin.
float near_reach(ViewConstants* v)
{
    float4x4 m = v.clip_from_view;
    float near = m[2][3];
    // The slopes of the image's farther edges.
    precise float2 edge = (1.0 + abs(float2(m[0][2], m[1][2]))) / float2(m[0][0], m[1][1]);
    precise float corner2 = 1.0 + edge.x * edge.x + edge.y * edge.y;
    precise float limit = 1.01 * near * sqrt(corner2);
    return limit;
}

/// Whether the box `lo..hi` placed by `p` may reach the space between the eye and the near plane,
/// tested against the slab between each pair of its faces. A flat or long box's sphere can hold
/// the eye far from the box, which these slabs leave out.
public bool box_near_eye(ViewConstants* v, Placement p, float3 lo, float3 hi)
{
    precise float limit = near_reach(v);
    float3 center = exact_place(p, 0.5 * (lo + hi));
    float3 half_size = 0.5 * (hi - lo);
    float3x3 l = p.linear;
    float3 axes[3] = { float3(l[0].x, l[1].x, l[2].x), float3(l[0].y, l[1].y, l[2].y), float3(l[0].z, l[1].z, l[2].z) };
    [unroll]
    for (uint i = 0; i < 3; i++)
    {
        float3 n = cross(axes[(i + 1) % 3], axes[(i + 2) % 3]);
        precise float gap = abs(n.x * center.x + n.y * center.y + n.z * center.z);
        precise float reach = abs(dot(n, axes[i])) * half_size[i] + limit * exact_length(n);
        if (gap > reach)
            return false;
    }
    return true;
}

/// A view's last render of a scene, for kernels outside its raster that test what it saw: where
/// that render placed the scene's copies.
public struct SeenView
{
    ViewConstants* view; ///< the view's constants
    Hzb hzb;             ///< its HZB (`GBufferGpu.hzb`) while that still holds the render, else none
    uint current;        ///< nonzero for a render of this frame, which places copies as the frame does; else it placed them at their previous transforms
    uint _pad;           ///< padding
    /// Where the view's camera is in this frame's render, if it said so before the update, else null:
    /// the constants that `hidden_from_views` reads, the others 0.
    ViewConstants* next;
}

/// Whether render `seen` saw none of the sphere at eye-relative `center` of `radius` m: it
/// lies outside the frustum or, where the render's HZB is left, its box lies behind the depth
/// the render drew. A sphere holding dielectric or presence clusters (`layer`) is seen wherever
/// it reaches between the eye and the near plane, as the culling's frustum test takes it. The
/// tests grow with the sphere, so a sphere inside another is unseen wherever the other is, and
/// their arithmetic is exact (`exact_place`), so every site that tests a sphere finds the same.
public bool sphere_unseen(SeenView* seen, bool layer, float3 center, float radius)
{
    precise float3 lo = center - radius;
    precise float3 hi = center + radius;
    return box_unseen(seen, layer, center, radius, eye_placement(), lo, hi);
}

/// `sphere_unseen` of the box `lo..hi` placed by `p`, in the sphere at eye-relative `center` of
/// `radius` m: the frustum is tested with the sphere and the depth with the box.
public bool box_unseen(SeenView* seen, bool layer, float3 center, float radius, Placement p, float3 lo, float3 hi)
{
    ViewConstants* v = seen.view;
    if (layer && near_eye(v, center, radius))
        return false;
    if (!sphere_visible(v, center, radius))
        return true;
    return seen.hzb.depths.index != IMAGE_NONE && box_occluded(v, seen.hzb, p, lo, hi, false);
}

/// The placement of what is already in eye-relative render space.
public Placement eye_placement()
{
    Placement here = Placement();
    here.linear = float3x3(1, 0, 0, 0, 1, 0, 0, 0, 1);
    here.scale = 1.0;
    return here;
}

/// Whether no view of the `count` at `views` sees the box `lo..hi`, made `slack` times as large and
/// placed by entry `index` of `g`. `shift` is how far the box has moved in the entry's space since
/// the views last rendered. Three things tell: a view's last render saw none of the box where it was
/// then, nor where it is now, and the view doesn't turn to it. What lay whole in a view's frustum
/// behind what was drawn stays hidden, so once nothing covers it anymore it is seen a frame late.
/// A box that had no placement counts as seen.
public bool hidden_from_views(SeenView* views, uint count, GroupGpu* g, uint index, bool layer, float3 lo, float3 hi, float3 shift, float slack)
{
    float3 before = 0.5 * (lo + hi);
    float3 middle = before + shift;
    float3 reach = 0.5 * slack * (hi - lo);
    for (uint i = 0; i < count; i++)
    {
        SeenView* seen = views + i;
        Placement p;
        if (!placement(g, seen.current == 0, index, seen.view, p)
            || !box_unseen(seen, layer, exact_place(p, before), length(reach) * p.scale, p, before - reach, before + reach))
            return false;
        if (!placement(g, false, index, seen.view, p))
            continue;
        float3 center = exact_place(p, middle);
        float radius = length(reach) * p.scale;
        if (!box_unseen(seen, layer, center, radius, p, middle - reach, middle + reach))
            return false;
        // A radius below 0 asks whether the frustum holds the sphere whole.
        if (seen.next == nullptr || sphere_visible(seen.view, center, -radius) || !placement(g, false, index, seen.next, p))
            continue;
        center = exact_place(p, middle);
        radius = length(reach) * p.scale;
        if (sphere_visible(seen.next, center, radius) || (layer && near_eye(seen.next, center, radius)))
            return false;
    }
    return true;
}

/// Pixel coordinates of clip-space `clip`, as the viewport places them.
public float2 pixel_from_clip(ViewConstants* v, float4 clip)
{
    return (clip.xy / clip.w * 0.5 + 0.5) * float2(v.extent);
}

/// The longer side in pixels of the screen rect of the box `lo..hi`, placed by `p`; false
/// unless the box lies in front of the near plane.
public bool screen_size(ViewConstants* v, Placement p, float3 lo, float3 hi, out float size)
{
    size = 0.0;
    float2 rect_min = float2(1e30);
    float2 rect_max = float2(-1e30);
    for (uint i = 0; i < 8; i++)
    {
        float3 corner = float3((i & 1) != 0 ? hi.x : lo.x, (i & 2) != 0 ? hi.y : lo.y, (i & 4) != 0 ? hi.z : lo.z);
        float4 clip = mul(v.clip_from_view_jittered, float4(view_from_relative(v, place(p, corner)), 1.0));
        if (!(clip.w > 0.0 && clip.z < clip.w))
            return false;
        float2 xy = pixel_from_clip(v, clip);
        rect_min = min(rect_min, xy);
        rect_max = max(rect_max, xy);
    }
    float2 sides = rect_max - rect_min;
    size = max(sides.x, sides.y);
    return true;
}

/// The longest screen-rect side the software raster takes, from `RasterGpu.software_pixels`.
public float software_limit(RasterGpu* r)
{
    return min(r.software_pixels, SOFTWARE_MAX_PIXELS);
}

/// True when the software raster takes the box `lo..hi`, placed by `p`: it lies in front of
/// the near plane and its screen rect's longer side is at most `software_limit`.
public bool small_on_screen(ViewConstants* v, Placement p, float3 lo, float3 hi, RasterGpu* r)
{
    float size;
    return r.software_pixels > 0.0 && screen_size(v, p, lo, hi, size) && size <= software_limit(r);
}

/// Whether the box `lo..hi`, placed by `p` relative to this frame's eye, lies behind the
/// farthest depth of `hzb`, an HZB of view `v`'s extent, over its screen rect: through this view,
/// or with `previous` through the previous frame's camera (the HZB still holding the previous
/// frame). False when the box reaches the near plane.
public bool box_occluded(ViewConstants* v, Hzb hzb, Placement p, float3 lo, float3 hi, bool previous)
{
    float2 rect_min = float2(1e30);
    float2 rect_max = float2(-1e30);
    float nearest = 0.0;
    for (uint i = 0; i < 8; i++)
    {
        float3 corner = float3((i & 1) != 0 ? hi.x : lo.x, (i & 2) != 0 ? hi.y : lo.y, (i & 4) != 0 ? hi.z : lo.z);
        float3 x = exact_place(p, corner);
        precise float3 moved = x + v.eye_motion.xyz;
        float3 view = exact_rotate(previous ? v.prev_view_from_world_rotation : v.view_from_world_rotation, previous ? moved : x);
        float4 clip = exact_project(previous ? v.prev_clip_from_view : v.clip_from_view_jittered, view);
        if (!(clip.w > 0.0 && clip.z < clip.w))
            return false;
        float2 xy = exact_pixel(v, clip);
        rect_min = min(rect_min, xy);
        rect_max = max(rect_max, xy);
        precise float depth = clip.z / clip.w;
        nearest = max(nearest, depth);
    }
    // A pixel more on each side covers the jitter between the frames.
    precise float2 before = rect_min - 1.0;
    precise float2 after = rect_max + 1.0;
    return nearest < farthest_depth(v, hzb, before, after);
}

/// The farthest depth of `hzb`, an HZB of view `v`'s extent, over the pixels of the rect
/// `rect_min..rect_max`, and maybe over some around those: 0 where the image shows sky there, or
/// where the rect lies off it.
public float farthest_depth(ViewConstants* v, Hzb hzb, float2 rect_min, float2 rect_max)
{
    precise float2 last = float2(v.extent) - 1.0;
    rect_min = max(rect_min, 0.0);
    rect_max = min(rect_max, last);
    if (any(rect_min > rect_max))
        return 0.0;
    // A mip whose texels are half the rect's longer side: at most 3 x 3 texels cover it.
    precise float2 size = rect_max - rect_min;
    precise float level = ceil(log2(max(max(size.x, size.y), 1.0))) - 1.0;
    uint mip = min(uint(max(level, 0.0)), hzb.mips - 1);
    uint2 top = max(v.extent >> mip, 1) - 1;
    uint2 a = min(uint2(rect_min) >> mip, top);
    uint2 b = min(uint2(rect_max) >> mip, top);
    Texture2D<float> depths = hzb.depths.get_nonuniform<Texture2D<float>>();
    float farthest = 1.0;
    for (uint y = a.y; y <= b.y; y++)
        for (uint x = a.x; x <= b.x; x++)
            farthest = min(farthest, depths.Load(int3(x, y, mip)));
    return farthest;
}

/// The triangles of cluster `c` of slot copy `copy`, of material `m`, the alpha bin draws: from the
/// returned index to `tri_count`. Linked surfaces with an alpha test run their coverage on every triangle, and
/// a fading copy and a cluster of cards, whose micromap holds its leaves whatever its material,
/// go through the alpha bin whole.
public uint alpha_start(SceneRoot* s, uint copy, MaterialGpu* m, Cluster c)
{
    if (copy_fading(s, copy) || (may2(MAY2_CARDS) && (c.flags & CLUSTER_CARDS) != 0))
        return 0;
    if ((m.flags & MATERIAL_ALPHA_TESTED) == 0)
        return c.tri_count;
    return m.surface != 0 ? 0 : c.alpha_first;
}

/// Pixel `t` of an $8 \times 8$ tile.
public uint2 tile_pixel(uint tile, uint tiles_x, uint t)
{
    return uint2(tile % tiles_x, tile / tiles_x) * 8 + uint2(t & 7, t >> 3);
}

/// A render-space direction from a view-space one.
public float3 render_direction(ViewConstants* v, float3 d)
{
    float3x4 r = v.view_from_world_rotation;
    return mul(transpose(float3x3(r[0].xyz, r[1].xyz, r[2].xyz)), d);
}

// Where the ray along `d` from the eye meets the plane of the triangle with eye-relative
// corner `q0` and edges `e1` and `e2`: the weights of corners 1 and 2 in xy, the distance along
// `d` in z. Zeros, with `crosses` false, where the ray runs along the plane.
float3 ray_barycentrics(float3 d, float3 q0, float3 e1, float3 e2, out bool crosses)
{
    // At unit size, since the determinant multiplies two edge lengths.
    float size = unit_factor(max(abs(e1), abs(e2)));
    e1 *= size;
    e2 *= size;
    float3 pv = cross(d, e2);
    float det = dot(e1, pv);
    crosses = abs(det) > 1e-30;
    float inv = crosses ? 1.0 / det : 0.0;
    float3 tv = -q0;
    float3 qv = cross(tv, e1);
    return float3(dot(tv, pv) * size, dot(d, qv) * size, dot(e2, qv)) * inv;
}

// The weights of corners 1 and 2 at the point of that triangle nearest the line from the eye
// along unit `d`, a line that passes outside it: a point of one of its edges.
float2 nearest_barycentrics(float3 d, float3 q0, float3 e1, float3 e2)
{
    // At unit size, since an edge's squared length divides.
    float size = unit_factor(max(abs(e1), abs(e2)));
    float3 from[3] = { q0, q0, q0 + e1 };
    float3 along[3] = { e1 * size, e2 * size, (e2 - e1) * size };
    float nearest = 0.0;
    float2 b = float2(0.0);
    for (uint k = 0; k < 3; k++)
    {
        // Across the line: a vector less its part along `d`.
        float3 p = from[k] - d * dot(from[k], d);
        float3 s = along[k] - d * dot(along[k], d);
        float l = dot(s, s);
        float u = l > 0.0 ? saturate(-dot(p, s) / l * size) : 0.0;
        float3 across = p + s * (u / size);
        float distance = dot(across, across);
        if (k == 0 || distance < nearest)
        {
            nearest = distance;
            b = k == 0 ? float2(u, 0.0) : k == 1 ? float2(0.0, u) : float2(1.0 - u, u);
        }
    }
    return b;
}

/// The point of the triangle with eye-relative corner `q0` and edges `e1` and `e2` that the ray
/// from the eye along unit `d` shows: the weights of corners 1 and 2 in xy and its distance along
/// `d` in z, the point in `at`, and in `plane` what `ray_barycentrics` gives. The raster draws
/// the pixels whose centers its snapped corners hold, so the ray through one can pass outside
/// the triangle, far outside in weights where the triangle is thin; it shows the triangle's
/// point nearest it.
public float3 triangle_point(float3 d, float3 q0, float3 e1, float3 e2, out float3 at, out float3 plane)
{
    bool crosses;
    plane = ray_barycentrics(d, q0, e1, e2, crosses);
    at = plane.z * d;
    if (crosses && all(float3(1.0 - plane.x - plane.y, plane.xy) >= 0.0))
        return plane;
    float2 b = nearest_barycentrics(d, q0, e1, e2);
    at = q0 + b.x * e1 + b.y * e2;
    return float3(b, dot(at, d));
}

/// The pixel ray's hit on a visible triangle, and the surface input at it.
public struct PrimaryHit
{
    SurfaceInput input;  ///< the surface input at the hit
    float3 relative;    ///< eye-relative render-space position; beside the pixel ray where that misses the triangle
    float3 direction;   ///< unit pixel ray, render space
    float distance;     ///< m along the ray
    Placement placement; ///< the hit instance's placement relative to the eye
    float3 object;      ///< the hit in mesh or entry space
    float error;        ///< m: the cluster's LOD error, or a drawn triangle's or a tube's (`tube_error`), times the instance scale; 0 on producer clusters and where a camera ray hit a copy
    float3 previous[3]; ///< a drawn triangle's corners last frame, in the entry's space
    uint origin;        ///< a producer entry's origin policy or ORIGIN_TUBE, else ORIGIN_DEFAULT
    float origin_scale; ///< m: `coordinate_scale` of the triangle or strand segment
    /// What of the pixel the hit covers, which a particle draw multiplies its opacity by: 1 but on
    /// a point's disc (`point_coverage`).
    float coverage;
}

/// A visible cluster as kernels take it (`load_visible`).
public struct VisibleCluster
{
    uint instance;           ///< the slot copy, or the producer entry's PTLAS index
    uint id;                 ///< a copy's: its id in `SceneRoot.clusters`
    uint cluster;            ///< mesh cluster index; a producer entry's cluster, splat or group of strands; a drawn record's word
    uint8_t* page;           ///< a copy's: its resident page
    uint local;              ///< a copy's: its index in the page
    uint material;           ///< its MaterialId
    uint element;            ///< `VisibleClusterGpu.element`
    uint flags;              ///< VISIBLE_*
    uint pool;               ///< with VISIBLE_POSED the index in the pool of the PTLAS instance hit, else NO_POOL
}

/// Visible cluster `visible` of the view of scene `s` whose G-buffer is `g`.
public VisibleCluster load_visible(SceneRoot* s, GBufferGpu g, uint visible)
{
    return load_visible(s, g.clusters[visible]);
}

/// The visible cluster of record `c` of a view of scene `s`.
public VisibleCluster load_visible(SceneRoot* s, VisibleClusterGpu c)
{
    VisibleCluster vc;
    vc.instance = visible_instance(s, c);
    vc.id = c.cluster;
    vc.cluster = c.cluster;
    vc.page = nullptr;
    vc.local = 0;
    vc.material = visible_material(c);
    vc.element = c.element;
    vc.flags = c.material & ~VISIBLE_MATERIAL;
    vc.pool = (vc.flags & VISIBLE_POSED) != 0 ? c.instance - s.part_base : NO_POOL;
    uint entry;
    // By the index in the record, which waits for no `part_slots`.
    if (!hit_producer(s, c.instance, entry))
    {
        ClusterRef r = s.clusters[c.cluster];
        vc.cluster = r.mesh_cluster;
        vc.page = r.page;
        vc.local = r.local;
    }
    return vc;
}

/// The producer entry a visible cluster names, by a cluster of its batch or a drawn record;
/// false for cooked clusters.
public bool visible_producer(SceneRoot* s, VisibleCluster vc, out uint entry)
{
    return hit_producer(s, vc.instance, entry);
}

/// Whether `vc` is a drawn entry's record.
public bool visible_drawn(VisibleCluster vc)
{
    return (vc.flags & VISIBLE_DRAWN) != 0;
}

/// Whether `vc` is a strand cluster whose ribbons test each pixel.
public bool visible_wide(VisibleCluster vc)
{
    return (vc.flags & VISIBLE_WIDE) != 0;
}

/// Whether visible cluster `vc` is what a camera ray hit, not one the raster drew.
public bool visible_traced(VisibleCluster vc)
{
    return (vc.flags & VISIBLE_TRACED) != 0;
}

/// The record of the copy visible cluster `vc` is of, as the camera saw it: what rays trace of the
/// copy where a camera ray hit it, else what the raster draws of it.
public InstanceGpu visible_record(SceneRoot* s, VisibleCluster vc)
{
    return visible_traced(vc) ? traced_record(s, vc.instance) : copy_record(s, vc.instance);
}

/// The view-relative placement of visible cluster `vc`, current or previous; false when its
/// group or pose hides it.
public bool visible_placement(SceneRoot* s, ViewConstants* v, VisibleCluster vc, uint frame, out Placement p)
{
    uint entry;
    if (visible_producer(s, vc, entry))
        return producer_placement(s, s.producers[entry], frame, v.eye_cell.xyz, v.eye_offset.xyz, uint(v.eye_cell.w), p);
    InstanceGpu inst = visible_record(s, vc);
    Placement copy;
    p = Placement();
    if (!copy_placement(s, vc.instance, inst, frame, v.eye_cell.xyz, v.eye_offset.xyz, uint(v.eye_cell.w), copy))
        return false;
    Cluster c = load_cluster(vc.page, vc.local);
    bool posed = visible_traced(vc)
        ? traced_posed(s, vc.instance, vc.element, vc.pool != NO_POOL, frame != FRAME_NOW)
        : drawn_posed(s, vc.instance, c, vc.element, frame != FRAME_NOW);
    p = copy;
    uint part;
    return posed_placement(s, inst, s.meshes + s.models[inst.model].mesh, c.part, vc.element, posed, vc.pool, frame, p, part);
}

// Triangle `triangle` of drawn record `vc` of entry `entry`, as the linked `D` derives it.
DrawnTriangle drawn_triangle<D : IDrawn>(SceneRoot* s, ViewConstants* v, VisibleCluster vc, uint entry, uint triangle)
{
    ProducerGpu p = s.producers[entry];
    MaterialGpu* m = s.materials + vc.material;
    DrawnInput i;
    i.drawn = p.drawn;
    i.entry = entry;
    i.user_tag = p.user_tag;
    i.word = vc.cluster;
    i.primitive = triangle;
    i.scene = s;
    i.view = v;
    i.data = consumer_data(s, m);
    return D.triangle(i);
}

// The corners of a drawn triangle as a producer cluster's: one uv set, no tangents or colors.
Corners drawn_corners(DrawnTriangle t)
{
    Corners c;
    c.tangent_set = 0;
    for (uint j = 0; j < 3; j++)
    {
        c.position[j] = t.position[j];
        VertexAttributes a = VertexAttributes();
        a.packed_normal = oct_encode_snorm16(t.normal[j]);
        a.uv[0] = t.uv[j];
        a.uv[1] = t.uv[j];
        a.packed_tangent = OCT_TANGENT_X;
        a.packed_color = HALF4_ONE;
        c.attributes[j] = a;
    }
    return c;
}

/// The smallest radius the raster draws a point's disc at, in render pixels: about a pixel across.
public static const float POINT_MIN_PIXELS = 0.5;

// The point of a point entry's raster cluster `cluster` that disc triangle `triangle` draws.
uint disc_point(uint cluster, uint triangle)
{
    return cluster * POINT_GROUP + triangle / 2;
}

/// How the raster draws a point: the point as its entry holds it, its eye-relative render-space
/// center, the unit direction to it, the angle its sphere subtends and the one it is drawn at, at
/// least POINT_MIN_PIXELS, in render pixels at `pixels` per radian, and the sine of the half angle
/// it is drawn at. False where the eye is inside it.
public struct PointDraw
{
    Point point;        ///< the point as its entry holds it
    float3 center;      ///< eye-relative render-space center
    float3 axis;        ///< unit direction from the eye to the center
    float true_pixels;  ///< the angle its sphere subtends, render pixels
    float drawn_pixels; ///< the angle it is drawn at, render pixels
    float drawn_sin;    ///< the sine of half the angle it is drawn at
}

/// How point `point` of batch `b`, placed by `pl`, draws at `pixels` per radian, as `PointDraw`
/// describes; false where the eye is inside it.
public bool point_draw(ProducerBatch b, Placement pl, uint point, float pixels, out PointDraw p)
{
    p = PointDraw();
    if (!load_point(b, point, false, p.point))
        return false;
    float radius = placed_point(pl, p.point, p.center);
    PointCone k;
    if (!point_cone(p.center, radius, float3(0.0), k))
        return false;
    p.axis = k.axis;
    p.true_pixels = asin(k.sin_max) * pixels;
    p.drawn_pixels = max(p.true_pixels, POINT_MIN_PIXELS);
    p.drawn_sin = sin(p.drawn_pixels / pixels);
    return true;
}

/// The eye-relative corner `corner` (0 to 3, counter-clockwise) of the square that holds the disc
/// a point is drawn as: in the plane through its center at right angles to the view of it, wide
/// enough for the drawn angle and the half pixel its edge's ramp reaches past it
/// (`point_coverage`). Corners 0, 1, 2 and 0, 2, 3 are its two triangles.
public float3 point_corner(PointDraw p, float pixels, uint corner)
{
    float3 u, w;
    orthonormal_basis(p.axis, u, w);
    float angle = min((p.drawn_pixels + 0.5) / pixels, 1.5);
    float h = length(p.center) * tan(angle);
    float2 at = float2(corner == 1 || corner == 2 ? 1.0 : -1.0, corner >= 2 ? 1.0 : -1.0);
    return p.center + h * (at.x * u + at.y * w);
}

// What the pixel ray along unit `d` covers of point `p`'s drawn disc at `pixels` per radian: a
// ramp one pixel wide across its edge, scaled so the disc's total over the image is the sphere's
// projected area at any size: true² / (drawn² + 1/12), with the ramp's total π (drawn² + 1/12).
// In `q` the ray's place in the drawn disc, kept inside it, which the point's look reads.
float point_coverage(PointDraw p, float3 d, float pixels, out float2 q)
{
    float3 u, w;
    orthonormal_basis(p.axis, u, w);
    float2 s = float2(dot(d, u), dot(d, w));
    float off = dot(d, p.axis) > 0.0 ? asin(min(length(s), 1.0)) * pixels : p.drawn_pixels + 1.0;
    q = s / p.drawn_sin;
    q /= max(length(q), 1.0);
    float scale = p.true_pixels * p.true_pixels / (p.drawn_pixels * p.drawn_pixels + 1.0 / 12.0);
    return saturate(p.drawn_pixels - off + 0.5) * scale;
}

/// The segment of a strand entry's raster cluster `cluster` that ribbon triangle `triangle`
/// draws.
public uint ribbon_segment(uint cluster, uint triangle)
{
    return cluster * STRAND_GROUP + triangle / 2;
}

// Where the unit ray from the eye along `d` first meets the strand around segment `segment`
// of `b` placed by `pl`: the swept spheres of the segment and of the segments joined to its
// ends, so a ribbon reaching past its segment resolves on the strand's surface. Gives `t`
// and the segment hit, or where all three miss, false and the point nearest the segment's axis.
bool strand_ray(ProducerBatch b, Placement pl, float3 d, inout uint segment, out float t)
{
    Segment g;
    bool valid = load_segment(b, segment, false, g);
    float best = 1e30;
    uint nearest = segment;
    for (int k = -1; k <= 1; k++)
    {
        Segment n = g;
        uint s = segment + uint(k);
        if (k == 0 ? !valid : (k < 0 && segment == 0) || !load_segment(b, s, false, n) || n.vertex != g.vertex + uint(k))
            continue;
        float along;
        float3 normal;
        if (swept_intersect(float3(0.0), d, place(pl, n.a), place(pl, n.b), n.ra * pl.scale, n.rb * pl.scale, along, normal) && along < best)
        {
            best = along;
            nearest = s;
        }
    }
    segment = nearest;
    bool met = best < 1e30;
    t = met ? best : ray_axis_closest(float3(0.0), d, place(pl, g.a), place(pl, g.b));
    return met;
}

/// Whether the ray through `pixel_center` (render pixels) meets the strand that ribbon triangle
/// `triangle` of `vc`, a strand entry's cluster, covers, and the `depth` there.
public bool ribbon_meets(SceneRoot* s, ViewConstants* v, VisibleCluster vc, uint triangle, float2 pixel_center, out float depth)
{
    Placement pl;
    visible_placement(s, v, vc, false, pl);
    float3 d = render_direction(v, view_direction(v, pixel_center / float2(v.extent)));
    uint segment = ribbon_segment(vc.cluster, triangle);
    uint entry;
    visible_producer(s, vc, entry);
    float t;
    bool met = strand_ray(s.batches[entry], pl, d, segment, t);
    depth = relative_depth(v, t * d);
    return met;
}

/// The surface input where the ray through `pixel_center` (render pixels) meets triangle
/// `triangle` of `vc`: barycentrics and their screen gradients from the ray and its
/// one-pixel neighbors, uv footprint with the view's mip bias and texture tap, normals and
/// tangent frame in render space (back faces turned to the viewer, as `triangle_geometry`
/// turns them), and the world cell. Without mesh tangents the tangent follows the triangle's uv.
/// On a strand entry's ribbon the ray meets the strand's swept spheres instead
/// (`strand_ray`); the input is a strand hit's (`strand_geometry`). On a point entry's disc the
/// hit is at the ray's nearest approach to the point's center and the input faces the eye, with
/// the uv and coverage of the drawn disc (`point_coverage`). On a splat it is on the plane through
/// its center that faces the camera (`splat_distance`), and the input holds no surface. A drawn record's triangle is
/// the one `D` derives, and the hit's error and previous corners that triangle's.
public PrimaryHit primary_hit<D : IDrawn>(SceneRoot* s, ViewConstants* v, VisibleCluster vc, uint triangle, float2 pixel_center)
{
    PrimaryHit hit = PrimaryHit();
    SurfaceInput i = SurfaceInput();
    uint material = vc.material;
    visible_placement(s, v, vc, false, hit.placement);
    Placement pl = hit.placement;
    float2 extent = float2(v.extent);
    float3 d = render_direction(v, view_direction(v, pixel_center / extent));
    float spread = 1.0 / pixels_per_radian(v);
    float bias = exp2(v.mip_bias);
    uint entry;
    bool producer = visible_producer(s, vc, entry);
    hit.coverage = 1.0;
    if (may2(MAY2_POINTS) && producer && s.batches[entry].points != 0)
    {
        ProducerBatch b = s.batches[entry];
        uint point = disc_point(vc.cluster, triangle);
        float pixels = pixels_per_radian(v);
        PointDraw p;
        float2 q = float2(0.0);
        hit.coverage = 0.0;
        if (point_draw(b, pl, point, pixels, p))
            hit.coverage = point_coverage(p, d, pixels, q);
        hit.distance = max(dot(p.center, d), 0.0);
        hit.relative = hit.distance * d;
        hit.object = mul(linear_inverse(pl.linear), hit.relative - pl.translation);
        hit.origin_scale = coordinate_scale(pl, abs(p.point.center) + p.point.radius);
        // The drawn disc's uv steps over a pixel, the same along both of its axes.
        float step = 0.5 * spread / max(p.drawn_sin, 1e-30) * bias;
        i.uv[0].uv = point_uv(q);
        i.uv[0].dx = float2(step, 0.0);
        i.uv[0].dy = float2(0.0, step);
        i.uv[0].inward = float2(0.0);
        i.uv[1] = i.uv[0];
        float3 t, w;
        orthonormal_basis(-d, t, w);
        i.geometric_normal = -d;
        i.normal = -d;
        i.set_frame(-d, float4(t, 1.0));
        point_input(i, s, entry, point, p.point, pl);
        i.object_position = hit.object;
        i.object_normal = unit_direction(mul(transpose(pl.linear), -d));
        i.vertex_color = producer_vertex_color(b, point);
        hit.origin = s.producers[entry].origin;
    }
    else if (may2(MAY2_SPLATS) && producer && s.batches[entry].splats != nullptr)
    {
        SplatGpu g = s.batches[entry].splats[vc.cluster];
        hit.distance = splat_distance(g, v, pl.linear, -mul(linear_inverse(pl.linear), pl.translation), d);
        hit.relative = hit.distance * d;
        hit.origin_scale = coordinate_scale(pl, abs(g.position));
    }
    else if (may2(MAY2_STRANDS) && producer && s.producers[entry].strands != 0)
    {
        ProducerBatch b = s.batches[entry];
        uint segment = ribbon_segment(vc.cluster, triangle);
        float t;
        strand_ray(b, pl, d, segment, t);
        hit.distance = t;
        hit.relative = t * d;
        hit.object = mul(linear_inverse(pl.linear), t * d - pl.translation);
        float3 vmax = float3(0.0);
        Segment g;
        if (load_segment(b, segment, false, g))
        {
            strand_geometry(i, b, segment, g, hit.object, pl, false, t * spread * bias, vmax);
            if (s.producers[entry].strands == STRANDS_TUBES)
                hit.error = tube_error(g) * pl.scale;
        }
        hit.origin_scale = coordinate_scale(pl, vmax);
        i.user_tag = s.producers[entry].user_tag;
        hit.origin = s.producers[entry].origin;
    }
    else
    {
        Corners c;
        uint attributes = 0;
        bool drawn = producer && visible_drawn(vc);
        if (drawn)
        {
            DrawnTriangle t = drawn_triangle<D>(s, v, vc, entry, triangle);
            c = drawn_corners(t);
            hit.previous = t.previous;
            i.user_tag = s.producers[entry].user_tag;
            i.cluster_user = t.cluster_user;
            i.vertex_user = t.vertex_user;
            hit.origin = s.producers[entry].origin;
            hit.error = t.error * pl.scale;
        }
        else if (producer)
        {
            ProducerBatch b = s.batches[entry];
            ProducerTriangle pt = producer_triangle(b, b.clusters[vc.cluster], triangle, false);
            c = pt.corners;
            i.user_tag = s.producers[entry].user_tag;
            i.cluster_user = pt.cluster_user;
            i.vertex_user = pt.vertex_user;
            hit.origin = s.producers[entry].origin;
        }
        else
        {
            InstanceGpu inst = visible_record(s, vc);
            ModelGpu* model = s.models + inst.model;
            MeshGpu* mesh = s.meshes + model.mesh;
            ClusterMesh cm = cluster_mesh(s, model, vc.element);
            Cluster k = load_cluster(vc.page, vc.local);
            c = load_corners(vc.page, k, triangle, cm.mesh);
            SkinnedGpu sk;
            if (copy_skin(s, inst, sk))
            {
                skinned_corners(sk, mesh, vc.page, k, vc.cluster, triangle, false, c);
                pl.frame = 0.0;
            }
            attributes = cm.mesh.attributes;
            // Rays meet the clusters a camera ray hit.
            hit.error = visible_traced(vc) ? 0.0 : k.self_error * pl.scale;
            i.part = may2(MAY2_ELEMENTS) && vc.element != NO_ELEMENT ? element_part(mesh_element(s, mesh, vc.element)) : k.part;
            i.user_tag = inst.user_tag;
        }
        float3 q0 = place(pl, c.position[0]);
        float3 e1 = mul(pl.linear, c.position[1] - c.position[0]);
        float3 e2 = mul(pl.linear, c.position[2] - c.position[0]);
        float3 dx = render_direction(v, view_direction(v, (pixel_center + float2(1, 0)) / extent));
        float3 dy = render_direction(v, view_direction(v, (pixel_center + float2(0, 1)) / extent));
        float3 plane;
        float3 b = triangle_point(d, q0, e1, e2, hit.relative, plane);
        bool crosses;
        float2 bx = ray_barycentrics(dx, q0, e1, e2, crosses).xy - plane.xy;
        float2 by = ray_barycentrics(dy, q0, e1, e2, crosses).xy - plane.xy;
        triangle_geometry(i, c, attributes, s, vc.material, pl, b.xy, bx, by, d, bias);
        if (may2(MAY2_CARDS) && !producer)
        {
            Cluster k = load_cluster(vc.page, vc.local);
            if ((k.flags & CLUSTER_CARDS) != 0)
            {
                InstanceGpu inst = visible_record(s, vc);
                uint card;
                CardSetGpu* set = cluster_card(s, inst, vc.page, k, triangle, card);
                card_input(s, inst, set, card, c, pl, b.xy, d, i, material);
            }
        }
        hit.distance = b.z;
        hit.object = (1.0 - b.x - b.y) * c.position[0] + b.x * c.position[1] + b.y * c.position[2];
        hit.origin_scale = coordinate_scale(pl, max(abs(c.position[0]), max(abs(c.position[1]), abs(c.position[2]))));
        i.cluster = drawn ? NO_CLUSTER : vc.cluster;
        i.primitive = triangle;
        i.barycentrics = b.xy;
    }
    hit.direction = d;
    i.context.kind = HIT_PRIMARY;
    i.context.depth = 0;
    i.context.cone_width = hit.distance * spread;
    i.context.cone_spread = spread;
    // A 2x2 quad shares its tap, so neighbors under magnification read the same texel
    // offset and the resolve's normal variance across the quad sees little filter noise.
    i.context.tap = texture_tap(v, uint2(pixel_center) / 2, v.sample_index, v.seed, 0);
    i.uv[0].tap = i.uv[1].tap = i.context.tap;
    i.context.chance = pick_chance(uint2(pixel_center), v.sample_index, v.seed, 0);
    i.instance = vc.instance;
    i.element = vc.element;
    i.material = side_material(s, material, i);
    i.swapped = i.material != material;
    MaterialGpu* m = s.materials + i.material;
    i.surface = m.surface;
    i.position = hit.relative + v.eye_render.xyz;
    world_cell(v.eye_cell.xyz, v.eye_offset.xyz, hit.relative, uint(v.eye_cell.w), i.cell, i.offset);
    i.view_direction = d;
    i.scene = s;
    i.view = v;
    i.data = consumer_data(s, m);
    hit.input = i;
    return hit;
}

/// `primary_hit` of a cluster no drawn entry's record names.
public PrimaryHit primary_hit(SceneRoot* s, ViewConstants* v, VisibleCluster vc, uint triangle, float2 pixel_center)
{
    return primary_hit<NoDrawn>(s, v, vc, triangle, pixel_center);
}

/// `facing_normal_change` of triangle `triangle` of visible cluster `vc`; 0 on points, splats,
/// strands and drawn clusters, whose triangles are made up for the view or by a pass.
public float3x3 visible_normal_change(SceneRoot* s, ViewConstants* v, VisibleCluster vc, uint triangle, float3 facing)
{
    TracedTriangle tri = TracedTriangle();
    if (!visible_placement(s, v, vc, false, tri.placement))
        return float3x3(0.0);
    uint entry;
    if (visible_producer(s, vc, entry))
    {
        ProducerBatch b = s.batches[entry];
        if ((may2(MAY2_POINTS) && b.points != 0) || (may2(MAY2_SPLATS) && b.splats != nullptr)
            || (may2(MAY2_STRANDS) && s.producers[entry].strands != 0) || visible_drawn(vc))
            return float3x3(0.0);
        tri.corners = producer_triangle(b, b.clusters[vc.cluster], triangle, false).corners;
    }
    else
    {
        InstanceGpu inst = visible_record(s, vc);
        ModelGpu* model = s.models + inst.model;
        Cluster k = load_cluster(vc.page, vc.local);
        tri.corners = load_corners(vc.page, k, triangle, cluster_mesh(s, model, vc.element).mesh);
        SkinnedGpu sk;
        if (copy_skin(s, inst, sk))
            skinned_corners(sk, s.meshes + model.mesh, vc.page, k, vc.cluster, triangle, false, tri.corners);
    }
    return facing_normal_change(tri, facing);
}

/// Where what `visible_motion` moved was last frame.
public struct Moved
{
    Placement last;   ///< its placement, this frame's where it had none
    bool known;       ///< it had one
    bool vertices;    ///< its vertices moved in their mesh, by a skeleton or a producer's own
}

/// Previous uv minus current uv, unjittered, of the point at eye-relative `relative` near `hit`
/// on triangle `triangle` of visible cluster `vc`: its previous position comes from the previous
/// transform of the same mesh-space point. A producer batch with previous positions, a skinned
/// copy skinned by last frame's palette, or an edit whose vertices a kernel moved, moves the
/// point by its vertices' motion too, as does a drawn triangle, by the corners `hit` holds of
/// last frame's draw. `depth_change` gets its linear depth then less that now, and `moved` what
/// `visible_turn` takes of it.
public float2 visible_motion(SceneRoot* s, ViewConstants* v, VisibleCluster vc, PrimaryHit hit, uint triangle, float3 relative, out float depth_change, out Moved moved)
{
    float4 current = mul(v.clip_from_view, float4(view_from_relative(v, relative), 1.0));
    Placement p = hit.placement;
    float3 object = mul(linear_inverse(p.linear), relative - p.translation);
    Placement prev;
    moved.known = visible_placement(s, v, vc, true, prev);
    if (!moved.known)
        prev = p;
    moved.last = prev;
    moved.vertices = false;
    uint entry;
    bool deformed = false;
    Corners c = Corners();
    SkinnedGpu k;
    bool producer = visible_producer(s, vc, entry);
    if (may2(MAY2_POINTS) && producer && s.batches[entry].points != 0)
    {
        ProducerBatch pb = s.batches[entry];
        uint point = disc_point(vc.cluster, triangle);
        Point now, last;
        if (pb.previous != nullptr && load_point(pb, point, false, now) && load_point(pb, point, true, last))
            object += last.center - now.center;
    }
    else if (may2(MAY2_STRANDS) && producer && s.producers[entry].strands != 0)
    {
        object += strand_motion(s.batches[entry], hit.input.cluster, hit.input.barycentrics.x);
    }
    else if (producer && visible_drawn(vc))
    {
        deformed = true;
        c.position = hit.previous;
    }
    else if (producer)
    {
        ProducerBatch pb = s.batches[entry];
        deformed = pb.previous != nullptr;
        moved.vertices = deformed;
        if (deformed)
            c = producer_triangle(pb, pb.clusters[vc.cluster], triangle, true).corners;
    }
    else
    {
        InstanceGpu inst = visible_record(s, vc);
        ModelGpu* model = s.models + inst.model;
        MeshGpu* mesh = s.meshes + model.mesh;
        deformed = copy_skin(s, inst, k);
        moved.vertices = deformed;
        if (deformed)
            skinned_corners(k, mesh, vc.page, load_cluster(vc.page, vc.local), vc.cluster, triangle, true, c);
        else
            deformed = edited_corners(cluster_mesh(s, model, vc.element).mesh, vc.page, vc.local, triangle, c);
    }
    if (deformed)
    {
        float2 bc = hit.input.barycentrics;
        object += (1.0 - bc.x - bc.y) * c.position[0] + bc.x * c.position[1] + bc.y * c.position[2] - hit.object;
    }
    float3 prev_relative = place(prev, object) + v.eye_motion.xyz;
    float4 previous = mul(v.prev_clip_from_view, float4(mul(v.prev_view_from_world_rotation, float4(prev_relative, 0.0)), 1.0));
    depth_change = previous.w - current.w;
    return motion_between(previous, current);
}

// Paths that bend while the shutter is open, for motion blur.

// A path that leaves its chord by less than this many render pixels is taken as straight.
static const float BEND_PIXELS = 0.25;
// One that leaves it by less than this share of its length is too.
static const float BEND_SHARE = 0.04;
// The largest change of the turn from one frame to the next, as a share of it, for which the three
// frames place the pivot.
static const float STEADY_SHARE = 0.25;

// `t`, of the point now at view-space `x`, packed in units of its depth if its path bends.
uint4 pack_bent(ViewConstants* v, Turn t, float3 x)
{
    float unit = -1.0 / x.z;
    if (!(unit > 0.0))
        return uint4(0);
    t.arm *= unit;
    t.drift *= unit;
    // A quarter turn each way shows any bend.
    float time = min(v.open_half, 0.5 * PI / length(t.rate));
    float3 at = x * unit;
    float3 a = at + turn_offset(t, -time);
    float3 b = at + turn_offset(t, time);
    float2 pixels = 0.5 * float2(v.extent) * float2(v.clip_from_view[0][0], v.clip_from_view[1][1]);
    // Behind the camera, a path has no image: the chord of the motion ends it off screen.
    if (a.z >= 0.0 || b.z >= 0.0)
        return uint4(0);
    float2 sa = a.xy / -a.z, sb = b.xy / -b.z;
    float bend = length((0.5 * (sa + sb) - at.xy) * pixels);
    float chord = length(0.5 * (sb - sa) * pixels);
    return bend > BEND_PIXELS && bend > BEND_SHARE * chord ? pack_turn(t) : uint4(0);
}

// The packed turn (`GBufferGpu.turns`) of a point of a rigid body from where it is now, was last
// frame and the frame before (`x`, relative to each frame's eye) and what took the body's space to the
// world then (`linear`). Without `known` the frame before last is not known, and the body is taken to
// turn about an axis that only slides along itself.
uint4 body_turn(ViewConstants* v, float3x3 linear[3], float3 x[3], bool known)
{
    float3x3 now = mul(affine_linear(v.view_from_world_rotation), linear[0]);
    float3x3 last = mul(affine_linear(v.prev_view_from_world_rotation), linear[1]);
    float3 rate = rotation_vector(mul(now, linear_inverse(last)));
    if (all(rate == 0.0))
        return uint4(0);
    float3 p = view_from_relative(v, x[0]);
    float3 q = mul(v.prev_view_from_world_rotation, float4(x[1], 0.0));
    if (known)
    {
        float3x3 before = mul(affine_linear(v.before_view_from_world_rotation), linear[2]);
        float3 rate_before = rotation_vector(mul(last, linear_inverse(before))) / v.step_ratio;
        if (length(rate - rate_before) <= STEADY_SHARE * length(rate))
        {
            float3 r = mul(v.before_view_from_world_rotation, float4(x[2], 0.0));
            return pack_bent(v, turn_through(p - q, q - r, rate, v.step_ratio), p);
        }
    }
    return pack_bent(v, turn_about_axis(p - q, rate), p);
}

// The packed turn of the point now at `x`, relative to the eye, on a body whose pivot is at `pivot`
// now and was at `pivot_last` last frame, relative to each frame's eye, and which turns by the
// view-space rotation vector `rate` per frame.
uint4 pivot_turn(ViewConstants* v, float3 x, float3 pivot, float3 pivot_last, float3 rate)
{
    if (all(rate == 0.0))
        return uint4(0);
    float3 p = view_from_relative(v, x);
    float3 c = view_from_relative(v, pivot);
    float3 c_last = mul(v.prev_view_from_world_rotation, float4(pivot_last, 0.0));
    return pack_bent(v, turn_about_pivot(p - c, c - c_last, rate), p);
}

// The view-space rotation vector per frame of still points, as the camera turns.
float3 camera_rate(ViewConstants* v)
{
    return rotation_vector(mul(affine_linear(v.view_from_world_rotation), transpose(affine_linear(v.prev_view_from_world_rotation))));
}

/// The packed turn of a still point at `x` from the eye, or where `w` is 0 of the sky in that direction.
public uint4 still_turn(ViewConstants* v, float3 x, float w)
{
    if (v.camera_turns == 0)
        return uint4(0);
    float3 last = x + w * v.eye_motion.xyz;
    float3x3 none = float3x3(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0);
    float3x3 linear[3] = { none, none, none };
    float3 at[3] = { x, last, last + w * v.eye_motion_before.xyz };
    return body_turn(v, linear, at, true);
}

// How the triangle with these corners lies in its mesh: its edges and a normal as long as they are.
float3x3 corner_frame(float3 position[3])
{
    float3 a = position[1] - position[0];
    float3 b = position[2] - position[0];
    float3 n = cross(a, b);
    return transpose(float3x3(a, b, n / sqrt(max(length(n), F32_MIN_NORMAL))));
}

// Whether the corners of a triangle that were at `last` have turned about a pivot in their mesh faster
// than their mesh turned, and that `pivot` now and `pivot_last` last frame, in mesh space; `now` holds
// the corners now and `object` and `object_last` the point's places.
bool turned_in_mesh(float3 now[3], float3 last[3], float3 object, float3 object_last, float3x3 linear, float3x3 linear_last, out float3 pivot, out float3 pivot_last)
{
    pivot = 0.0;
    pivot_last = 0.0;
    float3 rate = rotation_vector(mul(corner_frame(now), linear_inverse(corner_frame(last))));
    float3 mesh_rate = rotation_vector(mul(linear, linear_inverse(linear_last)));
    if (length(rate) <= length(mesh_rate))
        return false;
    Turn t = turn_about_axis(object - object_last, rate);
    pivot = object - t.arm;
    pivot_last = pivot - t.drift;
    return true;
}

// The spin of entry `index` of group `g`; false where none says how fast it turns.
bool group_spin(GroupGpu* g, uint index, out SpinGpu spin)
{
    spin = SpinGpu();
    if (g.spins == nullptr || index >= g.count)
        return false;
    spin = g.spins[index];
    return any(spin.rate != 0.0);
}

// The turn that `spins` of the group that places what `relative` is on, by its entry `index`, or for a
// copy `inst` whose part `part` is `posed`, of its pose group say; false where neither does.
bool told_turn(SceneRoot* s, ViewConstants* v, uint group, uint index, InstanceGpu inst, bool posed, uint part, float3 relative, out uint4 turn)
{
    turn = 0;
    if (s.spins == 0)
        return false;
    GroupGpu* placing = s.groups + group;
    GroupGpu* posing = s.groups + inst.pose_group;
    posed = posed && posing.spins != nullptr;
    if (placing.spins == nullptr && !posed)
        return false;
    Placement now, last;
    if (!placement(placing, FRAME_NOW, index, v, now) || !placement(placing, FRAME_LAST, index, v, last))
        return false;
    SpinGpu spin;
    float3 rate;
    float3 pivot, pivot_last;
    float3x4 pose, pose_last;
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    if (group_spin(placing, index, spin))
    {
        rate = spin.rate;
        pivot = pivot_last = spin.pivot;
    }
    else if (posed && group_spin(posing, pose_entry(inst, mesh, part), spin)
        && part_pose(s, inst, mesh, part, FRAME_NOW, pose) && part_pose(s, inst, mesh, part, FRAME_LAST, pose_last))
    {
        rate = mul(now.linear, spin.rate) / now.scale;
        pivot = transform_point(pose, spin.pivot);
        pivot_last = transform_point(pose_last, spin.pivot);
    }
    else
    {
        return false;
    }
    turn = pivot_turn(v, relative, place(now, pivot), place(last, pivot_last) + v.eye_motion.xyz, view_from_relative(v, rate) * v.delta_time + camera_rate(v));
    return true;
}

// The packed turn of the point at `relative`, placed by `p` now, by `last` last frame and, where
// `known`, by `before` the frame before, all relative to this frame's eye. On a mesh whose vertices
// move (`deformed`) `now` and `then` are the corners of its triangle now and last frame, else it lay at
// `object`, mesh space, all along.
uint4 placed_turn(ViewConstants* v, Placement p, Placement last, Placement before, bool known, bool deformed, float3 now[3], float3 then[3], float2 bary, float3 relative)
{
    float3 object = mul(linear_inverse(p.linear), relative - p.translation);
    float3 object_last = object;
    if (deformed)
    {
        float3 moved = (1.0 - bary.x - bary.y) * (then[0] - now[0]) + bary.x * (then[1] - now[1]) + bary.y * (then[2] - now[2]);
        object_last += moved;
        float3 pivot, pivot_last;
        if (turned_in_mesh(now, then, object, object_last, p.linear, last.linear, pivot, pivot_last))
        {
            float3x3 a = mul(affine_linear(v.view_from_world_rotation), mul(p.linear, corner_frame(now)));
            float3x3 b = mul(affine_linear(v.prev_view_from_world_rotation), mul(last.linear, corner_frame(then)));
            return pivot_turn(v, relative, place(p, pivot), place(last, pivot_last) + v.eye_motion.xyz, rotation_vector(mul(a, linear_inverse(b))));
        }
    }
    float3x3 linear[3] = { p.linear, last.linear, before.linear };
    float3 x[3] = { relative, place(last, object_last) + v.eye_motion.xyz, place(before, object_last) + v.eye_motion.xyz + v.eye_motion_before.xyz };
    return body_turn(v, linear, x, known);
}

// Whether the linear parts of `a` and `b` are the same.
bool same_linear(Placement a, Placement b)
{
    return all(a.linear[0] == b.linear[0]) && all(a.linear[1] == b.linear[1]) && all(a.linear[2] == b.linear[2]);
}

/// The packed turn (`GBufferGpu.turns`) of what `visible_motion` gave the motion of and `moved`. A drawn
/// entry's triangles, points and strands turn with their entry alone, whatever moves them in it.
public uint4 visible_turn(SceneRoot* s, ViewConstants* v, VisibleCluster vc, PrimaryHit hit, uint triangle, float3 relative, Moved moved)
{
    bool still = v.camera_turns == 0 && !moved.vertices && same_linear(hit.placement, moved.last);
    if (still && s.spins == 0)
        return uint4(0);
    if (!moved.known)
        return still_turn(v, relative, 1.0);
    uint entry;
    uint4 turn;
    Corners now = Corners();
    Corners then = Corners();
    if (visible_producer(s, vc, entry))
    {
        ProducerGpu p = s.producers[entry];
        if (told_turn(s, v, p.group, p.group_index, InstanceGpu(), false, 0, relative, turn))
            return turn;
        if (moved.vertices)
        {
            ProducerBatch b = s.batches[entry];
            now = producer_triangle(b, b.clusters[vc.cluster], triangle, false).corners;
            then = producer_triangle(b, b.clusters[vc.cluster], triangle, true).corners;
        }
    }
    else
    {
        InstanceGpu inst = visible_record(s, vc);
        Cluster k = load_cluster(vc.page, vc.local);
        bool posed = !moved.vertices && s.spins != 0 && drawn_posed(s, vc.instance, k, vc.element, true);
        if (told_turn(s, v, inst.group, inst.group_index, inst, posed, hit.input.part, relative, turn))
            return turn;
        SkinnedGpu sk;
        if (moved.vertices && copy_skin(s, inst, sk))
        {
            MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
            skinned_corners(sk, mesh, vc.page, k, vc.cluster, triangle, false, now);
            skinned_corners(sk, mesh, vc.page, k, vc.cluster, triangle, true, then);
        }
    }
    if (still)
        return uint4(0);
    Placement before;
    bool known = visible_placement(s, v, vc, FRAME_BEFORE, before);
    return placed_turn(v, hit.placement, moved.last, before, known, moved.vertices, now.position, then.position, hit.input.barycentrics, relative);
}

/// The packed turn (`GBufferGpu.turns`) of the point a ray met at `bary` on triangle `primitive` of
/// cluster `cluster_id` of PTLAS instance `instance_index`; 0 on a strand.
public uint4 hit_turn(SceneRoot* s, ViewConstants* v, uint instance_index, uint cluster_id, uint primitive, float2 bary)
{
    TracedTriangle now, last, before;
    if (!traced_triangle(s, instance_index, cluster_id, primitive, FRAME_NOW, now))
        return uint4(0);
    float3 relative = traced_point(now, bary) - v.eye_render.xyz;
    if (!traced_triangle(s, instance_index, cluster_id, primitive, FRAME_LAST, last))
        return still_turn(v, relative, 1.0);
    uint entry;
    uint4 turn;
    bool deformed;
    if (hit_producer(s, instance_index, entry))
    {
        ProducerGpu p = s.producers[entry];
        if (told_turn(s, v, p.group, p.group_index, InstanceGpu(), false, 0, relative, turn))
            return turn;
        deformed = s.batches[entry].previous != nullptr;
    }
    else
    {
        InstanceGpu inst = traced_record(s, now.instance);
        deformed = now.deformed;
        bool posed = !deformed && inst.pose_group != 0 && copy_posed(s, now.instance, true);
        if (told_turn(s, v, inst.group, inst.group_index, inst, posed, now.part, relative, turn))
            return turn;
    }
    if (!deformed && v.camera_turns == 0 && same_linear(now.placement, last.placement))
        return uint4(0);
    bool known = traced_triangle(s, instance_index, cluster_id, primitive, FRAME_BEFORE, before);
    now.placement.translation -= v.eye_render.xyz;
    last.placement.translation -= v.eye_render.xyz;
    before.placement.translation -= v.eye_render.xyz;
    return placed_turn(v, now.placement, last.placement, before.placement, known, deformed, now.corners.position, last.corners.position, bary, relative);
}
