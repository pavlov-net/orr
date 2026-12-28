/// Hit resolution for ray tracing: `resolve_hit` and `resolve_alpha` turn a traced hit on a
/// scene's PTLAS into the surface the G-buffer would show there, through the kernel's linked
/// surface. Also the instance placement and per-triangle surface input the material resolve
/// shares, and ray-cone helpers for the `HitContext` callers pass.
module hit;

import orr_shaders.abi;
import orr_shaders.math;
import orr_shaders.packing;
import orr_shaders.random;
import orr_pack.mesh;
import orr_shaders.trace;
import orr_scene.producer;
import orr_scene.scene_may;
__exported import orr_scene.surface;

/// An instance's transform as hits and the raster use it: mesh space to a frame centered
/// on an eye or on the render origin.
public struct Placement
{
    float3x3 linear;          ///< mesh space to the frame: rotation and scale
    float3 translation;       ///< the mesh origin in the frame
    float scale;              ///< bounds the stretch of a mesh-space length
    /// m: the largest component of the translation in the frame the PTLAS places the copy in: from
    /// the group anchor's cell, as cell partitions do, or a zone copy's from its partition's anchor
    /// (`copy_placement`); 0 for producer entries and skinned copies, which it places in render
    /// space.
    float frame;
}

// Clearance per meter of `Placement.frame`, as a coordinate scale: the PTLAS rounds a copy's
// vertices at about 2^-20 of that translation (`F32_PRECISION`), 1/16 of the 2^-16 per meter of
// coordinate scale a ray origin clears.
static const float FRAME_SCALE = 1.0 / 16.0;

/// The transform of `index` in `group` of `frame` (FRAME_*), relative to the point at `cell` +
/// `offset`. False when the group hides it. The translation sums the cells between the anchor and
/// the point, the two offsets and the entry's own translation, which cancel where the entry lies
/// near the point however far the anchor is: summed exactly and rounded once, it rounds at its own
/// magnitude, so frames relative to different points place the entry alike. Its `frame` is the
/// group's: `copy_placement` places a copy for rays to leave.
public bool placement(GroupGpu* g, uint frame, uint index, int3 cell, float3 offset, uint cell_log2, out Placement p)
{
    p = Placement();
    if (frame_transforms(g, frame) == nullptr || index >= g.count)
        return false;
    float3x4 m = group_entry(g, frame, index);
    if (all(m[0] == 0.0) && all(m[1] == 0.0) && all(m[2] == 0.0))
        return false;
    p.linear = affine_linear(m);
    p.translation = rebased(affine_translation(m), g.anchor_cell - cell, cell_log2, g.anchor_offset, offset);
    p.scale = largest_scale(p.linear);
    p.frame = max_component(abs(g.anchor_offset + affine_translation(m)));
    return true;
}

/// `placement` of slot copy `copy` (record `inst`), with the frame the PTLAS places it in, which
/// rays leaving it clear: a zone partition's anchor may lie as far from the copy as the zone tree's
/// largest node is wide.
public bool copy_placement(SceneRoot* s, uint copy, InstanceGpu inst, uint frame, int3 cell, float3 offset, uint cell_log2, out Placement p)
{
    bool placed = placement(s.groups + inst.group, frame, inst.group_index, cell, offset, cell_log2, p);
    float zone_frame = may2(MAY2_ZONES) && s.zone_frames != nullptr ? s.zone_frames[copy_slot(copy)] : 0.0;
    if (zone_frame != 0.0)
        p.frame = zone_frame;
    return placed;
}

/// Point `x` placed by `p`.
public float3 place(Placement p, float3 x)
{
    return mul(p.linear, x) + p.translation;
}

/// The coordinate scale whose rounding a point placed by `pl` from mesh-space coordinates up to
/// `vmax` (componentwise, $\ge 0$) carries, beside its own magnitude: the largest render-space
/// coordinate `pl`'s linear part makes of them, which with the point's magnitude bounds the
/// translation too, and the PTLAS's rounding in the frame it places the copy in.
public float coordinate_scale(Placement pl, float3 vmax)
{
    float3x3 a = float3x3(abs(pl.linear[0]), abs(pl.linear[1]), abs(pl.linear[2]));
    return max(max_component(mul(a, vmax)), pl.frame * FRAME_SCALE);
}

/// `p` applied after the mesh-space transform `m`.
public Placement placed_after(Placement p, float3x4 m)
{
    Placement o;
    o.linear = mul(p.linear, affine_linear(m));
    float3 moved = mul(p.linear, affine_translation(m));
    o.translation = moved + p.translation;
    o.scale = largest_scale(o.linear);
    o.frame = p.frame + max_component(abs(moved));
    return o;
}

/// The entry of the copy's pose group that poses its part `part`.
public uint pose_entry(InstanceGpu inst, MeshGpu* mesh, uint part)
{
    uint variant = min(inst.variant & 0xff, max(uint(inst.pose_variants), 1u) - 1);
    uint block = inst.pose_index + inst.group_index * uint(inst.pose_stride) + variant;
    return block * mesh.part_count + part;
}

/// Transform `part` of the copy's pose block, from the pose group's transforms of `frame`
/// (FRAME_*): `group[(pose_index + group_index * stride + variant) * parts + part]`, the pose
/// variant from the copy's variant word, below `pose_variants`. False when the entry is
/// outside the group or all zero: the pose hides the part.
public bool part_pose(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint part, uint frame, out float3x4 pose)
{
    pose = float3x4(0.0);
    if (inst.pose_group == 0)
        return false;
    GroupGpu* g = s.groups + inst.pose_group;
    uint8_t* transforms = frame_transforms(g, frame);
    uint index = pose_entry(inst, mesh, part);
    if (transforms == nullptr || index >= g.count)
        return false;
    pose = ((float3x4*)transforms)[index];
    return !palette_unset(pose);
}

/// Whether the raster poses cluster `c` of slot copy `copy` this frame, or with `previous` in
/// the previous one: an animated part's cluster of a copy inside its animation range. A far
/// chain step is never posed.
public bool cluster_posed(SceneRoot* s, uint copy, Cluster c, bool previous)
{
    return (c.flags & CLUSTER_ANIMATED_PART) != 0 && copy_posed(s, copy, previous);
}

/// Whether the raster poses slot copy `copy` this frame, or with `previous` in the previous
/// one: a copy inside its animation range. A far chain step is never posed.
public bool copy_posed(SceneRoot* s, uint copy, bool previous)
{
    return (copy & COPY_FAR) == 0 && (s.slot_state[copy].rt_flags & (previous ? RT_WAS_ANIMATED : RT_ANIMATED)) != 0;
}

/// The mesh part element `e` moves with, as `SurfaceInput.part` names it: 0 for the body.
public uint element_part(ElementGpu e)
{
    return e.part == ELEMENT_BODY ? 0 : e.part;
}

/// The raster's placement of cluster `c` of slot copy `copy` (record `inst`), from the copy's
/// placement: a shape's cluster where `element` places it, posed by its part's transform when
/// the copy is inside its animation range; another posed by its part's transform when
/// `cluster_posed`. False when the pose hides the part.
public bool cluster_placement(SceneRoot* s, uint copy, InstanceGpu inst, Cluster c, uint element, Placement placed, bool previous, out Placement p)
{
    p = placed;
    uint part;
    return posed_placement(s, inst, s.meshes + s.models[inst.model].mesh, c.part, element, drawn_posed(s, copy, c, element, previous), NO_POOL, previous, p, part);
}

/// Whether the raster poses cluster `c` of slot copy `copy`, placed by `element` or its mesh's own,
/// as `cluster_placement` says.
public bool drawn_posed(SceneRoot* s, uint copy, Cluster c, uint element, bool previous)
{
    return may2(MAY2_ELEMENTS) && element != NO_ELEMENT ? copy_posed(s, copy, previous) : cluster_posed(s, copy, c, previous);
}

/// Whether what an instance that is `posed` traces of slot copy `copy`, on element `e`, takes a
/// pose. In the previous frame an element takes the one the raster drew it with.
public bool traced_posed(SceneRoot* s, uint copy, uint e, bool posed, bool previous)
{
    return previous ? (posed || e != NO_ELEMENT) && copy_posed(s, copy, true) : posed;
}

/// The pool index of what no pool instance poses.
public static const uint NO_POOL = 0xffffffffu;

/// The pose of part `part` that pool instance `pool` traces, or traced in the earlier `frame`
/// (FRAME_*, `SceneRoot.part_poses`), and for NO_POOL its pose group's (`part_pose`). False
/// when the pose hides the part.
public bool traced_pose(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint part, uint pool, uint frame, out float3x4 pose)
{
    if (pool == NO_POOL)
        return part_pose(s, inst, mesh, part, frame, pose);
    HeldPoseGpu* held = s.part_poses + pool;
    // Held since `held.frame`, the poses stand that many frames nearer now.
    uint poses = max(frame, s.frame_index - held.frame) - (s.frame_index - held.frame);
    pose = poses == FRAME_NOW ? held.pose : poses == FRAME_LAST ? held.previous : held.before;
    return !palette_unset(pose);
}

/// Moves `pl`, the placement of a copy (record `inst`, of mesh `mesh`), to that of a cluster of
/// its part `own`: where element `e` places it, or its mesh's own, with the pose of the part it moves
/// with where `posed` (`traced_pose` of `pool`). In `part` that part. False where the pose hides it.
public bool posed_placement(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, uint own, uint e, bool posed, uint pool, uint frame, inout Placement pl, out uint part)
{
    part = own;
    if (may2(MAY2_ELEMENTS) && e != NO_ELEMENT)
    {
        ElementGpu el = element_row(s, mesh, e, frame != FRAME_NOW);
        part = element_part(el);
        return element_placement(s, inst, mesh, el, posed, pool, frame, pl, pl);
    }
    if (!posed)
        return true;
    float3x4 pose;
    if (!traced_pose(s, inst, mesh, own, pool, frame, pose))
        return false;
    pl = placed_after(pl, pose);
    return true;
}

/// Element `e` of `mesh` where it places its shape for a copy placed by `placed` (record
/// `inst`): by its placement and, where `posed` and a part moves it, that part's pose
/// (`traced_pose` of `pool`). False when the pose hides the part.
public bool element_placement(SceneRoot* s, InstanceGpu inst, MeshGpu* mesh, ElementGpu e, bool posed, uint pool, uint frame, Placement placed, out Placement p)
{
    p = placed;
    if (posed && e.part != ELEMENT_BODY)
    {
        float3x4 pose;
        if (!traced_pose(s, inst, mesh, e.part, pool, frame, pose))
            return false;
        p = placed_after(p, pose);
    }
    p = placed_after(p, e.placement);
    return true;
}

/// The element of `mesh`, the mesh of slot copy `copy`'s traced record, that PTLAS instance
/// `index` traces on cluster id `cluster`, and in `pool` the instance's index in the pool where it
/// poses what it traces, else NO_POOL. A run's element instance does where the run was written posed
/// (`RUN_POSED`), a part instance on an edit's placed element clusters, and one of the copy's near
/// run on any other cluster. NO_ELEMENT for a slot's own instance but on a placed element cluster, a
/// run's body and a part instance past the run's elements.
public uint traced_element(SceneRoot* s, uint index, uint cluster, uint copy, MeshGpu* mesh, out uint pool)
{
    uint at = index >= s.part_base ? index - s.part_base : NO_POOL;
    pool = (copy & COPY_FAR) == 0 ? at : NO_POOL;
    if (!may2(MAY2_ELEMENTS) || mesh.element_count == 0)
        return NO_ELEMENT;
    if (mesh.edit != nullptr)
    {
        uint placed = placed_element(mesh, cluster);
        if (placed != NO_ELEMENT)
        {
            pool = at;
            return placed;
        }
    }
    if (at == NO_POOL)
        return NO_ELEMENT;
    HeldRun r = held_run(s, s.slot_state[copy_slot(copy)], (copy & COPY_FAR) != 0 ? RUN_FAR : RUN_NEAR);
    uint j = at - (r.start & RUN_START) - run_body(r);
    if (j >= held_elements(mesh, r.flags))
        return NO_ELEMENT;
    pool = (r.flags & RUN_POSED) != 0 ? at : NO_POOL;
    return j;
}

/// Places a hit on PTLAS instance `index` of slot copy `copy` (record `inst`, whose mesh is
/// `mesh`) on cluster `c` of cluster id `cluster`, from the copy's placement in `pl`: a part
/// instance traces its part posed and an element instance or an edit's placed element cluster its
/// element. In `part` the mesh part the instance moves with. False where the pose hides it.
public bool traced_placement(SceneRoot* s, uint index, uint cluster, uint copy, InstanceGpu inst, MeshGpu* mesh, Cluster c, bool previous, inout Placement pl, out uint part)
{
    uint pool;
    uint e = traced_element(s, index, cluster, copy, mesh, pool);
    return element_traced_placement(s, copy, inst, mesh, c, e, pool, previous, pl, part);
}

/// `traced_placement` of a hit whose instance traces element `e` and poses it as pool instance
/// `pool`, as `traced_element` gives both.
public bool element_traced_placement(SceneRoot* s, uint copy, InstanceGpu inst, MeshGpu* mesh, Cluster c, uint e, uint pool, uint frame, inout Placement pl, out uint part)
{
    return posed_placement(s, inst, mesh, c.part, e, traced_posed(s, copy, e, pool != NO_POOL, frame != FRAME_NOW), pool, frame, pl, part);
}

/// The PTLAS instance that traces cluster `c` of slot `slot`'s copy (traced record `inst`, of
/// mesh `mesh`), a cluster of the mesh itself: the part instance of its near run where the run
/// holds the cluster's animated part posed, else the slot's own. `traced_placement` decodes the
/// instances this names.
public uint cluster_instance(SceneRoot* s, uint slot, InstanceGpu inst, MeshGpu* mesh, Cluster c)
{
    SlotStateGpu st = s.slot_state[slot];
    HeldRun run = held_run(s, st, RUN_NEAR);
    if ((c.flags & CLUSTER_ANIMATED_PART) == 0 || (run.flags & RUN_POSED) == 0 || c.part < mesh.first_animated)
        return slot;
    return s.part_base + (run.start & RUN_START) + run_position(s, mesh, st, c.part - mesh.first_animated, hidden_sections(inst));
}

/// The producer entry of PTLAS instance or visible-cluster index `index`; false for slots
/// and part instances.
public bool hit_producer(SceneRoot* s, uint index, out uint entry)
{
    entry = index - s.producer_base;
    return may2(MAY2_PRODUCERS) && index >= s.producer_base && index < s.proxy_base;
}

/// The scene's PTLAS, its candidates classed as the scene built them: a copy's cluster by the class
/// its section cooked with, a producer entry's cluster by the entry's class or, with
/// PRODUCER_SECTIONS, by its material's.
public struct SceneTraced : ITraced
{
    SceneRoot* scene;  ///< the scene

    /// The scene's PTLAS.
    Tlas tlas()
    {
        return scene.tlas;
    }

    /// The class of cluster `cluster_id` of the copy or producer entry at instance
    /// `instance_index`.
    uint cluster_class(uint instance_index, uint cluster_id)
    {
        uint entry;
        if (hit_producer(scene, instance_index, entry))
        {
            ProducerGpu* p = scene.producers + entry;
            if (p.opacity != PRODUCER_SECTIONS)
                return p.class_id;
            // The build refuses a cluster whose material is past the entry's.
            return material_class(scene.materials + p.materials[scene.batches[entry].clusters[cluster_id].material]);
        }
        ClusterRef* r = scene.clusters + cluster_id;
        return cluster_class_at(r.page, r.local);
    }
}

/// The scene's PTLAS with its candidates classed, for the traces of `orr_shaders.trace`.
public SceneTraced scene_traced(SceneRoot* s)
{
    SceneTraced t = { s };
    return t;
}

/// The transform of producer entry `p` of `frame` (FRAME_*), relative to the point at
/// `cell` + `offset`. False when its group hides it.
public bool producer_placement(SceneRoot* s, ProducerGpu p, uint frame, int3 cell, float3 offset, uint cell_log2, out Placement pl)
{
    GroupGpu* g = s.groups + p.group;
    bool placed = placement(g, frame, p.group_index, cell, offset, cell_log2, pl);
    pl.frame = 0.0;
    return placed;
}

/// The render-space placement of producer entry `p`; false when its group hides it.
public bool producer_render_placement(SceneRoot* s, ProducerGpu p, out Placement pl)
{
    return producer_placement(s, p, false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl);
}

/// The current placement of entry `index` of `g` relative to the scene's focus `k`; false when the
/// group hides it. Relative to each focus it rounds as a scene with only that focus places it.
public bool focus_placement(SceneRoot* s, GroupGpu* g, uint index, uint k, out Placement p)
{
    FocusGpu f = scene_focus(s, k);
    return placement(g, false, index, f.cell.xyz, f.offset.xyz, uint(s.origin_cell.w), p);
}

/// The translation `focus_placement` gives entry `index` of `g` relative to focus `k`: the only
/// part of its placement that changes from one focus to another.
public float3 focus_translation(SceneRoot* s, GroupGpu* g, uint index, uint k)
{
    FocusGpu f = scene_focus(s, k);
    float3 t = affine_translation(group_entry(g, false, index));
    return rebased(t, g.anchor_cell - f.cell.xyz, uint(s.origin_cell.w), g.anchor_offset, f.offset.xyz);
}

/// How far a sphere of `radius` m around `center`, relative to the scene's first focus, lies from
/// the focus set, 0 where a focus is inside: x the m to the nearest focus, y the least over the
/// foci of that focus's distance times its `FocusGpu.render.w`, the distance at which the set's
/// largest pixels per radian (`SceneRoot.focus_pixels`) projects the sphere as large as its
/// largest projection at any focus. Both 0 without a focus; for one focus both are its distance.
/// Unlike the error tests, which place each copy relative to each focus, these take the other foci
/// in the first focus's render space and through the detail scale, so a choice they make (a range,
/// a merge, a cached or skinned cut's level, an admission key) can differ from a scene with only
/// that focus where it is within float rounding of its threshold.
public float2 focus_distances(SceneRoot* s, float3 center, float radius)
{
    if (s.focus_count == 0)
        return float2(0.0);
    float d = max(length(center) - radius, 0.0);
    float2 o = float2(d, d * s.foci[0].render.w);
    float3 first = s.foci[0].render.xyz;
    for (uint k = 1; k < s.focus_count; k++)
    {
        FocusGpu f = s.foci[k];
        d = max(length(center + (first - f.render.xyz)) - radius, 0.0);
        o = min(o, float2(d, d * f.render.w));
    }
    return o;
}

/// Whether a cluster of entry `p` with material `m` takes the alpha test.
public bool producer_tested(ProducerGpu p, MaterialGpu* m)
{
    return (p.opacity == PRODUCER_ALPHA_TESTED || p.opacity == PRODUCER_SECTIONS) && (m.flags & MATERIAL_ALPHA_TESTED) != 0;
}

/// The material of an emitted cluster, MATERIAL_NONE outside the entry's materials.
public uint producer_material(ProducerGpu p, ProducerClusterGpu k)
{
    return uint(k.material) < p.material_count ? p.materials[k.material] : MATERIAL_NONE;
}

/// What section material `material` emits per channel as a light (`material_light_emission`),
/// with its back's where it has one.
public float3 sides_light_emission(SceneRoot* s, uint material)
{
    MaterialGpu* m = s.materials + material;
    float3 e = material_light_emission(m);
    if ((m.flags & MATERIAL_HAS_BACK) != 0)
        e += material_light_emission(s.materials + m.back);
    return e;
}

// `sides_light_emission` at a point whose vertex color stream is `c` (`streamed_light_emission`).
float3 sides_light_emission(SceneRoot* s, uint material, float4 c)
{
    MaterialGpu* m = s.materials + material;
    float3 e = streamed_light_emission(m, c);
    if ((m.flags & MATERIAL_HAS_BACK) != 0)
        e += streamed_light_emission(s.materials + m.back, c);
    return e;
}

// Whether a side of section material `material` reads the vertex color stream.
bool sides_stream(SceneRoot* s, uint material)
{
    MaterialGpu* m = s.materials + material;
    uint flags = m.flags | ((m.flags & MATERIAL_HAS_BACK) != 0 ? s.materials[m.back].flags : 0u);
    return may2(MAY2_VERTEX_COLORS) && (flags & MATERIAL_VERTEX) != 0;
}

/// The light that cluster `k` of batch `b`, of section material `material`, emits as light
/// sampling weighs it (`sides_light_emission`): per triangle its area through `linear` times the
/// mean over its edge midpoints of that light at their interpolated vertex colors, summed. The
/// midpoint rule is exact for a light that is the product of two interpolated channels (a tint
/// faded by another channel) and close for more, and a triangle whose inside emits rarely weighs
/// 0. Its area through `linear` in `area`.
public float3 cluster_light(SceneRoot* s, ProducerBatch b, ProducerClusterGpu k, uint material, float3x3 linear, out float area)
{
    area = 0.0;
    float3 unit = sides_light_emission(s, material);
    if (!any(unit != 0.0))
        return float3(0.0);
    if (!sides_stream(s, material))
    {
        area = cluster_area(b, k, linear);
        return unit * area;
    }
    float3 light = float3(0.0);
    for (uint i = 0; i < k.tri_count; i++)
    {
        uint3 c = cluster_corners(k, i) + k.first_vertex;
        float a = triangle_area(linear, b.positions[c.x], b.positions[c.y], b.positions[c.z]);
        area += a;
        float4 color[3];
        for (uint j = 0; j < 3; j++)
            color[j] = producer_vertex_color(b, c[j]);
        float3 mean = float3(0.0);
        for (uint j = 0; j < 3; j++)
            mean += sides_light_emission(s, material, 0.5 * (color[j] + color[(j + 1) % 3]));
        light += a * mean / 3.0;
    }
    return light;
}

/// The material of a strand entry's segments: its first.
public uint strand_material(ProducerGpu p)
{
    return p.material_count > 0 ? p.materials[0] : MATERIAL_NONE;
}

// `Hit.cluster_id` of a swept-sphere hit, as a uint.
static const uint SWEPT_CLUSTER = 0xffffffffu;

/// The segment of strand entry hit `cluster_id`, `primitive`: a swept-sphere hit names it, a
/// tube hit names a triangle of a tube cluster.
public uint strand_segment(uint cluster_id, uint primitive)
{
    return cluster_id == SWEPT_CLUSTER ? primitive : cluster_id * TUBE_SEGMENTS + primitive / TUBE_SEGMENT_TRIANGLES;
}

/// The geometry of `i` at the entry-relative point `object` on segment `segment` of strand
/// batch `b`, loaded as `g`, placed by `pl`: the swept sphere's normal there, the tangent along
/// the strand and `SurfaceInput.strand`, the uv along the segment and its steps across a footprint
/// `width` m wide (along the segment only), the segment's and its vertices' words, the vertex
/// color stream between its vertices, and in `barycentrics.x` where along the segment the point
/// lies. The point moves onto the swept surface along that normal: a ray's hit point rounds with
/// the ray's length, the surface's point with the segment's coordinates, whose componentwise
/// largest magnitude `vmax` gives. With `previous` the point moves with the segment's vertices to
/// last frame's, where the batch keeps them.
public void strand_geometry(inout SurfaceInput i, ProducerBatch b, uint segment, Segment g, float3 object, Placement pl, bool previous, float width, out float3 vmax)
{
    float u;
    float3 n_obj = swept_normal(g.a, g.b, g.ra, g.rb, object, u);
    float3 out_obj = lerp(g.ra, g.rb, u) * n_obj;
    object = lerp(g.a, g.b, u) + out_obj;
    vmax = max(abs(g.a) + g.ra, abs(g.b) + g.rb);
    if (previous)
        object += strand_motion(b, segment, u);
    float3 n = unit_direction(mul(normal_matrix(pl.linear), n_obj));
    float size = unit_factor(pl.linear);
    float3 axis = mul(pl.linear * size, g.b - g.a);
    float3 t = unit_direction(axis, perpendicular(n));
    float2 uv0 = producer_uv(b.attrs[g.vertex]);
    float2 uv1 = producer_uv(b.attrs[g.vertex + 1]);
    i.uv[0].uv = lerp(uv0, uv1, u);
    i.uv[0].dx = (uv1 - uv0) * (width / max(unit_length(axis), 1e-30)) * size;
    i.uv[0].dy = float2(0.0);
    i.uv[0].inward = float2(0.0);
    i.uv[1] = i.uv[0];
    i.geometric_normal = n;
    i.normal = n;
    i.set_frame(n, float4(t, 1.0));
    i.strand = length(mul(pl.linear, out_obj)) * t;
    i.object_position = object;
    i.object_normal = n_obj;
    i.object_to_render = pl.linear;
    i.barycentrics = float2(u, 0.0);
    i.cluster = segment;
    i.primitive = 0;
    i.cluster_user = b.segment_user[segment];
    i.vertex_user = b.vertex_user != nullptr ? uint3(b.vertex_user[g.vertex], b.vertex_user[g.vertex + 1], 0) : uint3(0);
    i.vertex_color = lerp(producer_vertex_color(b, g.vertex), producer_vertex_color(b, g.vertex + 1), u);
}

/// How far the point `u` along segment `segment` of strand batch `b` moved since last frame,
/// in the entry's space: zero where the batch keeps no previous positions.
public float3 strand_motion(ProducerBatch b, uint segment, float u)
{
    Segment g, last;
    if (b.previous == nullptr || !load_segment(b, segment, false, g))
        return float3(0.0);
    load_segment(b, segment, true, last);
    return lerp(last.a - g.a, last.b - g.b, u);
}

/// The `origin` of an entry of strands that trace as tubes, which reaches past the strand's
/// surface: rays clear that error (ORIGIN_DEFAULT), whatever the entry and its material ask for.
[Host] public static const uint ORIGIN_TUBE = 4;

/// The origin policy of a hit on material `m`: a producer entry's own unless it is the
/// default, else the material's.
public uint hit_origin(MaterialGpu* m, uint producer_origin)
{
    if (may2(MAY2_STRAND_TUBES) && producer_origin == ORIGIN_TUBE)
        return ORIGIN_DEFAULT;
    uint material = (m.flags & MATERIAL_ORIGIN_MASK) >> MATERIAL_ORIGIN_SHIFT;
    return producer_origin != ORIGIN_DEFAULT ? producer_origin : material;
}

/// One triangle of an emitted cluster: entry-relative corners, last frame's with `previous`
/// where the batch keeps them, attributes, and the cluster's and vertices' user words.
public struct ProducerTriangle
{
    Corners corners;   ///< the triangle's corners
    uint cluster_user; ///< the cluster's user word
    uint3 vertex_user; ///< per corner, the vertex's user word
}

/// Triangle `triangle` of cluster `k` of batch `b`, with `previous` at last frame's corners.
public ProducerTriangle producer_triangle(ProducerBatch b, ProducerClusterGpu k, uint triangle, bool previous)
{
    uint3 c = cluster_corners(k, triangle) + k.first_vertex;
    float3* positions = previous && b.previous != nullptr ? b.previous : b.positions;
    ProducerTriangle t;
    t.corners.tangent_set = 0;
    for (uint j = 0; j < 3; j++)
    {
        uint v = c[j];
        t.corners.position[j] = positions[v];
        VertexAttributes a = VertexAttributes();
        a.packed_normal = producer_packed_normal(b.attrs[v]);
        a.uv[0] = producer_uv(b.attrs[v]);
        a.uv[1] = producer_uv1(b, v, a.uv[0]);
        a.packed_tangent = OCT_TANGENT_X;
        a.packed_color = producer_packed_color(b, v);
        t.corners.attributes[j] = a;
        t.vertex_user[j] = b.vertex_user != nullptr ? b.vertex_user[v] : 0;
    }
    t.cluster_user = k.user;
    return t;
}

/// What the displacement left at each corner of the triangle that `i` hit (`DisplacedPoint.words`):
/// false, with zeros, where its entry keeps none (`ProducerDesc::displaced_words`).
public bool displaced_words(SurfaceInput i, out uint4 words[3])
{
    words = {};
    uint entry;
    if (!hit_producer(i.scene, i.instance, entry))
        return false;
    ProducerBatch* b = i.scene.batches + entry;
    uint4* kept = b.displaced_words;
    if (kept == nullptr)
        return false;
    ProducerClusterGpu k = b.clusters[i.cluster];
    uint3 c = cluster_corners(k, i.primitive) + k.first_vertex;
    for (uint j = 0; j < 3; j++)
        words[j] = kept[c[j]];
    return true;
}

/// The material of a cluster's section for one copy.
public uint section_material(SceneRoot* s, InstanceGpu inst, ModelGpu* model, uint section)
{
    if (section >= model.section_count)
        return MATERIAL_NONE;
    if (inst.material_base == NO_MATERIAL_SET)
        return s.model_materials[model.materials + section];
    uint at = ((inst.variant >> 8) & 0xff) * model.section_count + section;
    if ((inst.material_base & PAGE_MATERIAL_SET) != 0)
        return s.page_material_sets[(inst.material_base & ~PAGE_MATERIAL_SET) + at];
    return s.material_sets[inst.material_base + at];
}

// Separates the chain fade's draws from a pixel's or ray's other draws.
static const uint CHAIN_FADE_STREAM = 0x3c6ef372u;

/// The chain fade's uniform draw at `pixel` in frame `frame`, shared by both steps of slot
/// `slot`.
public float fade_draw_pixel(uint2 pixel, uint frame, uint slot)
{
    return unit_float(pcg3d(uint3(pixel.x ^ CHAIN_FADE_STREAM, pixel.y ^ (slot * 0x9e3779b9u), frame)).x);
}

// The chain fade's uniform draw for a ray along `d` in frame `frame`, shared by both steps
// of slot `slot`.
float fade_draw_ray(float3 d, uint frame, uint slot)
{
    return unit_float(pcg3d(uint3(asuint(d.x) ^ (slot * 0x9e3779b9u), asuint(d.y) ^ CHAIN_FADE_STREAM, asuint(d.z) ^ frame)).x);
}

/// Whether the copy's section mask hides `section`.
public bool section_hidden(InstanceGpu inst, uint section)
{
    return section < 16 && ((hidden_sections(inst) >> section) & 1) != 0;
}

/// The corners of one triangle of a resident cluster: mesh-space positions and attributes.
public struct Corners
{
    float3 position[3];             ///< mesh-space positions
    VertexAttributes attributes[3]; ///< per corner
    uint tangent_set;       ///< what the mesh's tangents here follow
}

/// The corners of triangle `triangle` of resident cluster `c` on page `page` of mesh `mesh`.
public Corners load_corners(uint8_t* page, Cluster c, uint triangle, MeshGpu* mesh)
{
    PageHeader h = load_page_header(page);
    uint3 k = load_triangle(page, h, c, triangle);
    Corners t;
    t.position[0] = load_position(page, h, c, k.x, mesh.position_step);
    t.position[1] = load_position(page, h, c, k.y, mesh.position_step);
    t.position[2] = load_position(page, h, c, k.z, mesh.position_step);
    t.attributes[0] = load_attributes(page, h, c, k.x, mesh.attributes);
    t.attributes[1] = load_attributes(page, h, c, k.y, mesh.attributes);
    t.attributes[2] = load_attributes(page, h, c, k.z, mesh.attributes);
    t.tangent_set = (uint(c.flags) >> CLUSTER_TANGENT_SET_SHIFT) & 3;
    return t;
}

/// Where u grows and where v shrinks, up the image, on a triangle of edges `e1` and `e2` along which
/// the uv changes by `uv1` and `uv2`, at no set size: 0 where its uvs span no surface.
public void uv_directions(float3 e1, float3 e2, float2 uv1, float2 uv2, out float3 along, out float3 across)
{
    float r = uv1.x * uv2.y - uv2.x * uv1.y;
    along = r != 0.0 ? (e1 * uv2.y - e2 * uv1.y) / r : float3(0.0);
    across = r != 0.0 ? (e1 * uv2.x - e2 * uv1.x) / r : float3(0.0);
}

// The mesh's tangent on triangle `t` at weights `w`, as `SurfaceInput.tangent`, where the placement
// turns directions by `unit` and mirrors by `mirror`.
float4 mesh_tangent(Corners t, float3 w, float3x3 unit, float mirror)
{
    float3 tangent = float3(0.0);
    [ForceUnroll]
    for (uint c = 0; c < 3; c++)
        tangent += w[c] * unit_direction(mul(unit, t.attributes[c].tangent().xyz), float3(1, 0, 0));
    return float4(tangent, t.attributes[0].tangent().w * mirror);
}

// The tangent across normal `n` along uv set `set` of triangle `t`, whose edges are `e1` and `e2`.
float4 uv_tangent(Corners t, uint set, float3 e1, float3 e2, float3 n)
{
    float2 uv1 = t.attributes[1].uv[set] - t.attributes[0].uv[set];
    float2 uv2 = t.attributes[2].uv[set] - t.attributes[0].uv[set];
    // Uv v runs down the image and a normal map's y up it.
    float3 tt, bt;
    uv_directions(e1, e2, uv1, uv2, tt, bt);
    if (dot(tt, tt) == 0.0)
    {
        float3 tb;
        orthonormal_basis(n, tt, tb);
        bt = tb;
    }
    tt = safe_normalize(tt - n * dot(n, tt), float3(1, 0, 0));
    return float4(tt, dot(cross(n, tt), bt) < 0.0 ? -1.0 : 1.0);
}

/// The geometry of `i` at barycentrics `b` of triangle `t` placed by `pl`, with `attributes`
/// the mesh's MESH_* flags: both uv sets and their footprints from the barycentric steps `bx` and `by` of one footprint width, normals and
/// tangent frame in render space (back faces turned toward the ray `d`, but for a dielectric's,
/// which stay on its front so a ray knows the way it crosses),
/// and the object-space position and normal. `material` is the section's, and the frame follows
/// the material of the side `d` meets. Without mesh tangents on the uvs that frame follows, as
/// where a copy's material replaces the section's, the tangent follows the triangle's uv in
/// that set, as a coat's frame of its own does when the mesh's tangents follow the base's.
public void triangle_geometry(inout SurfaceInput i, Corners t, uint attributes, SceneRoot* scene, uint material, Placement pl, float2 b, float2 bx, float2 by, float3 d, float bias)
{
    VertexAttributes a0 = t.attributes[0];
    VertexAttributes a1 = t.attributes[1];
    VertexAttributes a2 = t.attributes[2];
    float3 w = float3(1.0 - b.x - b.y, b.x, b.y);
    // Only the directions of what the placement gives are read, so its size stays out of them.
    float3x3 unit = unit_linear(pl.linear);
    float3 e1 = mul(unit, t.position[1] - t.position[0]);
    float3 e2 = mul(unit, t.position[2] - t.position[0]);
    float size = unit_factor(max(abs(e1), abs(e2)));
    e1 *= size;
    e2 *= size;

    for (uint s = 0; s < 2; s++)
    {
        float2 along1 = a1.uv[s] - a0.uv[s];
        float2 along2 = a2.uv[s] - a0.uv[s];
        i.uv[s].uv = a0.uv[s] + b.x * along1 + b.y * along2;
        i.uv[s].inward = a0.uv[s] + (along1 + along2) / 3.0 - i.uv[s].uv;
        i.uv[s].dx = (bx.x * along1 + bx.y * along2) * bias;
        i.uv[s].dy = (by.x * along1 + by.y * along2) * bias;
    }

    float3x3 normals = normal_matrix(pl.linear);
    float mirror = linear_mirror(pl.linear);
    float3 ng = unit_direction(cross(e1, e2)) * mirror;
    float3 face = cross(t.position[1] - t.position[0], t.position[2] - t.position[0]);
    float3 n_obj = float3(0.0);
    // Placed per vertex and interpolated as they stand, the frame normal maps are baked in.
    float3 frame = float3(0.0);
    [ForceUnroll]
    for (uint c = 0; c < 3; c++)
    {
        float3 corner = t.attributes[c].normal();
        n_obj += w[c] * corner;
        frame += w[c] * unit_direction(mul(normals, corner), ng);
    }
    n_obj = safe_normalize(n_obj, safe_normalize(face));
    float3 n = safe_normalize(frame, ng);
    i.back_face = dot(ng, d) > 0.0;
    MaterialGpu* side = scene.materials + side_material(scene, material, i);
    HitFrames f = {};
    f.mesh_sets = (attributes & MESH_TANGENT) != 0 ? 1u << t.tangent_set | 1u << TANGENT_SET_OTHER : 0;
    uint follows = may2(MAY2_PICKS) && (side.flags & MATERIAL_PICKS) != 0 ? 7 : 1u << side.tangent_set | 1u << side.coat_tangent_set;
    uint uvs = follows & ~f.mesh_sets;
    if ((follows & f.mesh_sets) != 0)
        f.mesh = mesh_tangent(t, w, unit, mirror);
    // Uvs that neither the mesh nor its tangents have leave the frame to set 0.
    if ((uvs & ~2u) != 0)
        f.uv0 = uv_tangent(t, 0, e1, e2, n);
    if ((uvs & 2) != 0)
        f.uv1 = uv_tangent(t, 1, e1, e2, n);
    f.mesh_normal = frame;
    // A back is the same sheet seen from its other side, so the whole frame reverses: a normal
    // map then turns the back's normal opposite the front's, as an object-space map does.
    if (i.back_face && (side.flags & MATERIAL_DIELECTRIC) == 0)
    {
        ng = -ng;
        n = -n;
        f.mesh = -f.mesh;
        f.uv0 = -f.uv0;
        f.uv1 = -f.uv1;
        f.mesh_normal = -f.mesh_normal;
    }
    i.geometric_normal = ng;
    i.normal = n;
    i.frames = f;
    i.follow(side);
    i.object_position = w.x * t.position[0] + w.y * t.position[1] + w.z * t.position[2];
    i.object_normal = n_obj;
    i.object_to_render = pl.linear;
    i.vertex_color = may2(MAY2_VERTEX_COLORS) ? w.x * a0.color() + w.y * a1.color() + w.z * a2.color() : float4(1.0);
}

/// The consumer data of a surface of `m`: the material's own, else the scene's.
public uint64_t consumer_data(SceneRoot* s, MaterialGpu* m)
{
    return m.data != 0 ? m.data : s.surface_data;
}

/// The material shading the side of `material` that `i` shows: its back's on a back face.
public uint side_material(SceneRoot* s, uint material, SurfaceInput i)
{
    MaterialGpu* m = s.materials + material;
    return i.back_face && (m.flags & MATERIAL_HAS_BACK) != 0 ? m.back : material;
}

/// Whether a surface of section material `material` bounds an interior, which only a solid
/// dielectric has. One surface has one interior, the section material's, so a ray leaves it
/// through whichever side it meets.
public bool crosses_interior(SceneRoot* s, uint material)
{
    return bounds_interior(s.materials + material);
}

/// The skinned copy `inst` names; false for copies not from `add_skinned`.
public bool copy_skin(SceneRoot* s, InstanceGpu inst, out SkinnedGpu k)
{
    k = SkinnedGpu();
    if (!may2(MAY2_SKINNING) || (inst.flags & INSTANCE_SKINNED) == 0 || inst.pose_index >= s.skinned_capacity)
        return false;
    k = s.skinned[inst.pose_index];
    return k.positions != nullptr;
}

/// The copy's mesh-space bounds this frame: those of its skinned clusters, else its model's
/// rest bounds. False for a skinned copy that skinned nothing this frame.
public bool copy_bounds(SceneRoot* s, InstanceGpu inst, out float3 lo, out float3 hi)
{
    ModelGpu* model = s.models + inst.model;
    lo = model.bounds_min;
    hi = model.bounds_max;
    if (!may2(MAY2_SKINNING) || (inst.flags & INSTANCE_SKINNED) == 0)
        return true;
    if (inst.pose_index >= s.skinned_capacity)
        return false;
    SkinStateGpu st = s.skin_state[inst.pose_index];
    lo = float3(unordered(st.lo.x), unordered(st.lo.y), unordered(st.lo.z));
    hi = float3(unordered(st.hi.x), unordered(st.hi.y), unordered(st.hi.z));
    return st.clusters > 0 && all(lo <= hi);
}

/// A box that holds what a hit on TLAS instance `index`, cluster id `cluster` and part `part`
/// (`SurfaceHit.part`) lies on, and the render-space placement `pl` that takes the box there: the
/// element's where the instance traces one, else the copy's, posed as the hit is. False for a
/// producer entry, which has none.
public bool traced_bounds(SceneRoot* s, uint index, uint cluster, uint part, out Placement pl, out float3 lo, out float3 hi)
{
    pl = Placement();
    lo = float3(0.0);
    hi = float3(0.0);
    uint copy;
    if (!hit_copy(s, index, copy))
        return false;
    InstanceGpu inst = traced_record(s, copy);
    if (!copy_placement(s, copy, inst, false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl) || !copy_bounds(s, inst, lo, hi))
        return false;
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    uint pool;
    uint e = traced_element(s, index, cluster, copy, mesh, pool);
    bool posed = pool != NO_POOL;
    if (may2(MAY2_ELEMENTS) && e != NO_ELEMENT)
    {
        ElementGpu el = mesh_element(s, mesh, e);
        MeshGpu* shape = s.meshes + el.mesh;
        if (shape.edit != nullptr)
        {
            // An edit moves its shapes' vertices within the copy's bounds, not the shapes' own.
            posed = posed && el.part != ELEMENT_BODY;
            e = NO_ELEMENT;
        }
        else
        {
            lo = float3(shape.bounds[0], shape.bounds[1], shape.bounds[2]);
            hi = float3(shape.bounds[3], shape.bounds[4], shape.bounds[5]);
        }
    }
    uint moved;
    return posed_placement(s, inst, mesh, part, e, posed, pool, false, pl, moved);
}

/// The mesh-space box a skinned copy's vertices stay in whatever its pose: its model's rest
/// bounds grown by its mesh's deformation bound. False when the mesh is unbounded, so only
/// this frame's skinned bounds hold.
public bool skinned_reach(SceneRoot* s, InstanceGpu inst, out float3 lo, out float3 hi)
{
    ModelGpu* model = s.models + inst.model;
    float bound = s.meshes[model.mesh].skin.bound;
    lo = model.bounds_min - bound;
    hi = model.bounds_max + bound;
    return bound > 0.0;
}

/// The mesh-space box of mesh cluster `mesh_cluster`'s skinned vertices this frame.
public void skinned_box(SkinnedGpu k, uint mesh_cluster, out float3 lo, out float3 hi)
{
    float* b = k.boxes + 6 * mesh_cluster;
    lo = float3(b[0], b[1], b[2]);
    hi = float3(b[3], b[4], b[5]);
}

/// Gives the corners of triangle `triangle` of cluster `c` (mesh cluster `mesh_cluster`) of
/// `page` the copy's skinned positions, last frame's with `previous`, and its skinned normals
/// and tangents.
public void skinned_corners(SkinnedGpu k, MeshGpu* mesh, uint8_t* page, Cluster c, uint mesh_cluster, uint triangle, bool previous, inout Corners t)
{
    uint3 v = load_triangle(page, load_page_header(page), c, triangle) + mesh.skin.vertex_first[mesh_cluster];
    float3* p = previous ? k.previous : k.positions;
    for (uint j = 0; j < 3; j++)
    {
        t.position[j] = p[v[j]];
        t.attributes[j].packed_normal = k.normals[v[j]];
        if ((mesh.attributes & MESH_TANGENT) != 0)
            t.attributes[j].packed_tangent = k.tangents[v[j]];
    }
}

/// Gives the corners of triangle `triangle` of cluster `local` of `page`, a page of `mesh`, their
/// positions before this frame's kernels, when `page` is one of its edited pages; false for any
/// other page.
public bool edited_corners(MeshGpu* mesh, uint8_t* page, uint local, uint triangle, inout Corners t)
{
    uint8_t* before = previous_page(mesh, page);
    if (before == page)
        return false;
    PageHeader h = load_page_header(before);
    Cluster was = load_cluster(before, local);
    uint3 v = load_triangle(page, load_page_header(page), load_cluster(page, local), triangle);
    for (uint j = 0; j < 3; j++)
        t.position[j] = load_position(before, h, was, v[j], mesh.position_step);
    return true;
}

/// A ray cone: its width at the ray origin (m) and its spread angle (rad).
public struct RayCone
{
    float width;  ///< m, at the ray origin
    float spread; ///< rad
}

/// The camera's cone through a pixel: width 0 at the eye, one pixel of spread.
public RayCone camera_cone(ViewConstants* v)
{
    RayCone c;
    c.width = 0.0;
    c.spread = 2.0 / (float(v.extent.y) * abs(v.clip_from_view[1][1]));
    return c;
}

// The GGX roughness of one interface past which the camera no longer sees what lies beyond it as
// finely as what it sees directly. A path's glossy scatter spreads its ray cone by twice its
// roughness squared, so the interfaces before a hit may together spread it by SEEN_SPREAD, 1/32
// rad: about 30 pixels of a 1080p view 60 degrees high, a blur through which the hit's texture
// still shows. Smooth water of roughness 0.05 crossed or reflected once spreads it by a sixth of
// that, and a 0.05 mirror seen through 0.05 water by a third. The hit's footprint follows its
// cone, so a wider bound costs slot reads, not aliasing.
static const float SEEN_ROUGHNESS = 0.125;
static const float SEEN_SPREAD = 2.0 * SEEN_ROUGHNESS * SEEN_ROUGHNESS;

/// The kind of the hit of a ray the camera sees along past its camera ray, of cone `c` at its
/// origin: HIT_THROUGH while the interfaces before it spread the cone by no more than SEEN_SPREAD
/// past the camera's own, else HIT_SECONDARY. A diffuse bounce or a scatter in a medium spreads it
/// by 1 rad, which ends the chain.
public uint seen_kind(ViewConstants* v, RayCone c)
{
    return c.spread <= camera_cone(v).spread + SEEN_SPREAD ? HIT_THROUGH : HIT_SECONDARY;
}

/// The cone's width `t` m along its ray.
public float cone_width(RayCone c, float t)
{
    return c.width + c.spread * t;
}

/// The cone of a ray leaving the hit `t` m along `c`, its spread widened by `spread_change`
/// rad (0 at a flat mirror).
public RayCone cone_after_hit(RayCone c, float t, float spread_change)
{
    RayCone o;
    o.width = cone_width(c, t);
    o.spread = c.spread + spread_change;
    return o;
}

/// The context of a hit `t` m along cone `c` whose stochastic texture filter draws `tap`
/// (`texture_tap`; negative x: hardware filtering or TEXTURE_TAP_*), reporting texture feedback with `feedback`
/// (`texture_feedback_drawn`), its light weighed against light sampling's with `weighed`.
public HitContext hit_context(uint kind, uint depth, RayCone c, float t, float2 tap = float2(-1.0), bool feedback = false, bool weighed = false)
{
    HitContext h;
    h.kind = kind;
    h.depth = depth;
    h.cone_width = cone_width(c, t);
    h.cone_spread = c.spread;
    h.tap = tap;
    h.chance = -1.0;
    h.feedback = feedback;
    h.weighed = weighed;
    h.mips = MIPS_FOOTPRINT;
    return h;
}

// Pixels per side of the squares whose paths report texture feedback together, and the frames
// between a square's reports. A square reports in one frame of each FEEDBACK_PERIOD, well within
// the HOLD_FRAMES (orr_scene::residency) a touch keeps a tile, so reports cost an eighth of what
// every path's would where the lanes that report run together.
static const uint FEEDBACK_SQUARE = 8;
static const uint FEEDBACK_PERIOD = 8;

/// Whether the hits of the paths through `pixel` in frame `frame` report texture feedback
/// (`HitContext.feedback`): each square of pixels in its own frame of the period, so a frame's
/// reports spread over the view.
public bool texture_feedback_drawn(uint2 pixel, uint frame)
{
    uint2 square = pixel / FEEDBACK_SQUARE;
    return (pcg(square.x | square.y << 16) + frame) % FEEDBACK_PERIOD == 0;
}

// Separates the stochastic texture filter's samples from a pixel's other sample streams.
static const uint TEXTURE_TAP_STREAM = 0x7e47a9u;

/// The stochastic texture filter's uniforms for the hit at `depth` on the path through
/// `pixel` in sample `frame` of stream `seed`, from their own sample stream; negative where
/// `v` takes hardware filtering.
public float2 texture_tap(ViewConstants* v, uint2 pixel, uint frame, uint seed, uint depth)
{
    if (v.texture_filter != TEXTURE_FILTER_STOCHASTIC)
        return float2(-1.0);
    Sampler rng = Sampler(pixel, frame, seed ^ TEXTURE_TAP_STREAM);
    rng.dimension = depth;
    return rng.next2();
}

// Separates what surfaces pick materials by from a pixel's other sample streams.
static const uint PICK_CHANCE_STREAM = 0x91c4b3u;

/// `HitContext.chance` of the hit at `depth` on the path through `pixel` in sample `frame` of stream
/// `seed`, from its own sample stream; negative where no surface of the scene picks its material.
public float pick_chance(uint2 pixel, uint frame, uint seed, uint depth)
{
    if (!may2(MAY2_PICKS))
        return -1.0;
    Sampler rng = Sampler(pixel, frame, seed ^ PICK_CHANCE_STREAM);
    rng.dimension = depth;
    return rng.next();
}

/// The `UvFootprint.tap` of a hit whose surface manifold walks cross in view `v`: the whole of the
/// filter the view's texture reads take (TEXTURE_TAP_*).
public float2 texture_whole_tap(ViewConstants* v)
{
    return float2(v.texture_filter == TEXTURE_FILTER_STOCHASTIC ? TEXTURE_TAP_CUBIC : TEXTURE_TAP_LINEAR);
}

/// A resolved ray hit.
public struct SurfaceHit
{
    GSurface surface;      ///< position includes the surface's depth offset
    UvFootprint uv[2];     ///< per uv set
    uint user_tag;         ///< the copy's or entry's
    uint part;             ///< the part a part instance hit, as `SurfaceInput.part`
    uint cluster_user;     ///< producer words, 0 on cooked clusters
    uint3 vertex_user;     ///< per corner
    float geometric_error; ///< m: the hit cluster's LOD error, or how far a strand's tube reaches past its surface, times the instance scale
    float origin_scale;    ///< m: `coordinate_scale` of the hit's primitive
    float depth_offset;    ///< m, along the ray
    bool swapped;          ///< `surface.material` is the section material's back
    uint section;          ///< the section's material, which owns the surface's interior
    bool valid;            ///< false for hits on entries this module does not resolve
}

/// The triangle a hit met as light sampling reads it (`traced_area`, `traced_point`): its
/// render-space area, unit front-face normal and the point hit, without the surface's depth
/// offset. An area of 0 off a triangle.
public struct HitTriangle
{
    float area;      ///< render-space area, $\mathrm{m^2}$; 0 off a triangle
    float3 normal;   ///< unit front-face normal
    float3 position; ///< the point hit, render space
}

/// Whether the camera sees a surface of material `material`, on its back where `back`: a single-sided
/// one shows its front alone.
public bool side_shown(SceneRoot* s, uint material, bool back)
{
    return material != MATERIAL_NONE && (!back || (s.materials[material].flags & MATERIAL_DOUBLE_SIDED) != 0);
}

/// Whether the camera sees the hit on PTLAS instance `index`, on a surface of material `material`: a
/// layer's where `layer`, else opaque, on its back where `back`. The camera sees a drawn entry as its
/// hook draws it.
public bool camera_sees(SceneRoot* s, uint index, uint material, bool layer, bool back)
{
    uint flags;
    uint entry;
    uint copy;
    if (hit_producer(s, index, entry))
        flags = s.producers[entry].flags;
    else if (hit_copy(s, index, copy))
        flags = ranged_flags(copy_record(s, copy).flags, s.slot_state[copy_slot(copy)].rt_flags);
    else
        return false;
    return layer ? layer_traced(flags) : opaque_rastered(flags) && side_shown(s, material, back);
}

// Share of a hidden back's distance within which a front may lie at the same place: a sheet made of
// two single-sided triangles, one turned over.
static const float SAME_PLACE = 1e-6;

/// How a camera ray's search goes on past hits the camera does not see.
public struct CameraSearch
{
    /// Flags the next trace adds.
    public uint flags = 0;
    float hidden = 0.0; ///< m along the ray: the back that `flags` has the ray look beside
    float t_max = 0.0;  ///< m: the ray's own reach meanwhile

    /// Sets `ray` to go on from a trace that found nothing the camera sees; `hit` where it met
    /// something, `t` along the ray, `back` where that is a triangle's back. False at the search's
    /// end.
    [mutating]
    public bool next(inout RayDesc ray, bool hit, float t, bool back)
    {
        if (flags != 0)
        {
            flags = 0;
            ray.TMin = past(hidden);
            ray.TMax = t_max;
            return true;
        }
        if (hit && back)
        {
            flags = RAY_FLAG_CULL_BACK_FACING_TRIANGLES;
            hidden = t;
            t_max = ray.TMax;
            ray.TMin = t * (1.0 - SAME_PLACE);
            ray.TMax = t * (1.0 + SAME_PLACE);
        }
        else if (hit)
        {
            ray.TMin = past(t);
        }
        return hit;
    }
}

/// The smallest distance past `t` along a ray that is a normal number: a GPU may take a smaller one
/// for 0, where the search would find the same hit again.
public float past(float t)
{
    return asfloat(max(asuint(t) + 1, 0x00800000u));
}

/// The slot copy of PTLAS instance `index`: slot instances name themselves, the instances of a
/// near run their copy's slot, and those of a fading copy's far run its slot with COPY_FAR.
/// False for producer entries (`hit_producer`).
public bool hit_copy(SceneRoot* s, uint index, out uint copy)
{
    copy = index;
    if (index < s.part_base)
        return true;
    if (index < s.producer_base)
    {
        copy = s.part_slots[index - s.part_base];
        return true;
    }
    return false;
}

// Counts a camera ray's or first bounce's hit at `pixel` on slot copy `copy` towards its pixels,
// where its chain is a pixel chain: 4 for each pixel with even coordinates. Its slot state, or null
// where it counts none.
SlotStateGpu* count_copy_pixel(SceneRoot* s, uint copy, uint2 pixel)
{
    uint slot = copy_slot(copy);
    if (((pixel.x | pixel.y) & 1) != 0 || (s.models[s.instances[slot].model].chain_flags & CHAIN_PIXELS) == 0)
        return nullptr;
    SlotStateGpu* st = s.slot_state + slot;
    if ((st.pixels & PIXELS_COUNT) < PIXELS_MAX)
        InterlockedAdd(st.pixels, 4);
    return st;
}

/// Counts the raster's camera ray hit at `pixel` on slot copy `copy` towards its pixels, as
/// `count_traced_pixel`, marking them PIXELS_DRAWN.
public void count_drawn_pixel(SceneRoot* s, uint copy, uint2 pixel)
{
    SlotStateGpu* st = count_copy_pixel(s, copy, pixel);
    if (st != nullptr && (st.pixels & PIXELS_DRAWN) == 0)
        InterlockedOr(st.pixels, PIXELS_DRAWN);
}

/// Counts a traced camera ray's or first bounce's hit at `pixel` on PTLAS instance `index` towards
/// its copy's pixels where the copy's chain is a pixel chain, and towards the instance's own where
/// it is one of the copy's near run; the hit that brings the instance to COVERAGE_PIXELS marks the
/// copy MARK_SEEN.
public void count_traced_pixel(SceneRoot* s, uint index, uint2 pixel)
{
    uint copy;
    if (!hit_copy(s, index, copy))
        return;
    SlotStateGpu* st = count_copy_pixel(s, copy, pixel);
    if (st == nullptr || index < s.part_base || (copy & COPY_FAR) != 0)
        return;
    uint part = index - s.part_base;
    if (s.part_pixels[part] >= PIXELS_MAX)
        return;
    uint was;
    InterlockedAdd(s.part_pixels[part], 4, was);
    if (was < COVERAGE_PIXELS && was + 4 >= COVERAGE_PIXELS)
        InterlockedOr(st.marks, MARK_SEEN);
}

/// The material of the hit on cluster `cluster_id` of PTLAS instance `instance_index`, or
/// MATERIAL_NONE where it names none.
public uint traced_material(SceneRoot* s, uint instance_index, uint cluster_id)
{
    uint entry;
    if (hit_producer(s, instance_index, entry))
    {
        ProducerGpu p = s.producers[entry];
        if (may2(MAY2_STRANDS) && p.strands != 0)
            return strand_material(p);
        ProducerBatch b = s.batches[entry];
        if (cluster_id >= emitted_clusters(b))
            return MATERIAL_NONE;
        return producer_material(p, b.clusters[cluster_id]);
    }
    uint copy;
    if (!hit_copy(s, instance_index, copy))
        return MATERIAL_NONE;
    ClusterRef r;
    uint element;
    uint pool;
    return traced_cluster(s, instance_index, cluster_id, copy, r, element, pool);
}

/// The material of the hit on cluster `cluster_id` of PTLAS instance `instance_index`, which traces
/// slot copy `copy`, or MATERIAL_NONE where the copy hides its section. In `r` the cluster, and in
/// `element` and `pool` what `traced_element` says of it.
public uint traced_cluster(SceneRoot* s, uint instance_index, uint cluster_id, uint copy, out ClusterRef r, out uint element, out uint pool)
{
    InstanceGpu inst = traced_record(s, copy);
    ModelGpu* model = s.models + inst.model;
    element = traced_element(s, instance_index, cluster_id, copy, s.meshes + model.mesh, pool);
    r = s.clusters[cluster_id];
    uint section = cluster_mesh(s, model, element).section(load_cluster(r.page, r.local).section);
    return section_material(s, inst, model, section);
}

// What `resolve_hit` and `resolve_alpha` share: the surface input of a hit and its cluster.
struct HitInput
{
    SurfaceInput input;
    Placement placement;
    float error;       // m, mesh space: the cluster's LOD error, or a tube's (`tube_error`); 0 for producer clusters
    float origin_scale;// m: `coordinate_scale` of the hit's primitive
    uint origin;       // a producer entry's origin policy or ORIGIN_TUBE, else ORIGIN_DEFAULT
    uint section;      // the section's material
}

/// A triangle of a producer entry's emitted cluster or of a copy's cluster as rays trace it:
/// its corners (a skinned copy's skinned positions, last frame's with `previous` where the
/// batch or edit keeps them), its placement relative to the render origin (posed for a part
/// instance) and its section's material. Hits and light sampling read triangles through it.
public struct TracedTriangle
{
    Corners corners;      ///< the triangle's corners
    Placement placement;  ///< relative to the render origin
    uint material;        ///< the section's, or the producer cluster's
    uint attributes;      ///< orr_pack.mesh MESH_*
    bool deformed;        ///< the corners move apart from the placement
    /// an edit's placed element cluster, whose CLAS holds the corners placed by their element: the
    /// positions a hit fetches are in the edit's mesh space, not the corners'
    bool placed;
    uint instance;        ///< what `SurfaceInput.instance` names
    uint cluster;         ///< what `SurfaceInput.cluster` names
    uint part;            ///< what `SurfaceInput.part` names
    uint element;         ///< what `SurfaceInput.element` names
    uint user_tag;        ///< the copy's or entry's
    uint cluster_user;    ///< the producer cluster's user word; 0 on cooked clusters
    uint3 vertex_user;    ///< per corner, the vertex's user word
    float error;          ///< m, mesh space: the cluster's LOD error; 0 for producer clusters
    uint origin;          ///< a producer entry's origin policy, else ORIGIN_DEFAULT
    CardSetGpu* card_set; ///< on a card triangle its cluster's card set, else null
    uint card;            ///< with `card_set`, the triangle's card in it
}

/// Where a hit's reconstruction takes its triangle's section material from.
public interface ISectionMaterial
{
    /// Of section `section` of copy record `inst` of `model`.
    uint copy(SceneRoot* s, InstanceGpu inst, ModelGpu* model, uint section);
    /// Of cluster `k` of producer entry `p`.
    uint producer(ProducerGpu p, ProducerClusterGpu k);
}

/// The copy's or the entry's tables: what a hit with nothing else to go by reads.
struct SectionLookup : ISectionMaterial
{
    uint copy(SceneRoot* s, InstanceGpu inst, ModelGpu* model, uint section)
    {
        return section_material(s, inst, model, section);
    }

    uint producer(ProducerGpu p, ProducerClusterGpu k)
    {
        return producer_material(p, k);
    }
}

/// A material the caller has, as a hit record's data names it (`orr_scene.runs`' `HitData`).
public struct SectionGiven : ISectionMaterial
{
    uint material;  ///< the material

    /// `material`.
    uint copy(SceneRoot* s, InstanceGpu inst, ModelGpu* model, uint section)
    {
        return material;
    }

    /// `material`.
    uint producer(ProducerGpu p, ProducerClusterGpu k)
    {
        return material;
    }
}

/// A section material lookup that gives `material` for every section.
public SectionGiven section_given(uint material)
{
    SectionGiven g = { material };
    return g;
}

/// Triangle `primitive` of cluster `cluster_id` on PTLAS instance `instance_index`, placed as in
/// `frame` (FRAME_*); false for a strand entry, an index outside the batch, a hidden group or pose, and a material outside
/// the entry's.
public bool traced_triangle(SceneRoot* s, uint instance_index, uint cluster_id, uint primitive, uint frame, out TracedTriangle t)
{
    SectionLookup lookup;
    return traced_triangle_by(s, instance_index, cluster_id, primitive, frame, lookup, t);
}

/// `traced_triangle` with its section material from `m`.
bool traced_triangle_by<M : ISectionMaterial>(SceneRoot* s, uint instance_index, uint cluster_id, uint primitive, uint frame, M m, out TracedTriangle t)
{
    t = TracedTriangle();
    // Vertices are kept for this frame and last frame alone.
    bool previous = frame != FRAME_NOW;
    t.element = NO_ELEMENT;
    uint cell_log2 = uint(s.origin_cell.w);
    uint entry;
    if (hit_producer(s, instance_index, entry))
    {
        ProducerGpu p = s.producers[entry];
        ProducerBatch b = s.batches[entry];
        if ((may2(MAY2_STRANDS) && p.strands != 0) || cluster_id >= emitted_clusters(b))
            return false;
        ProducerClusterGpu k = b.clusters[cluster_id];
        if (!producer_placement(s, p, frame, s.origin_cell.xyz, float3(0.0), cell_log2, t.placement))
            return false;
        ProducerTriangle pt = producer_triangle(b, k, primitive, previous);
        t.corners = pt.corners;
        t.material = m.producer(p, k);
        t.instance = instance_index;
        t.cluster = cluster_id;
        t.user_tag = p.user_tag;
        t.cluster_user = pt.cluster_user;
        t.vertex_user = pt.vertex_user;
        t.origin = p.origin;
        return t.material != MATERIAL_NONE;
    }
    uint copy;
    if (!hit_copy(s, instance_index, copy))
        return false;
    InstanceGpu inst = traced_record(s, copy);
    ModelGpu* model = s.models + inst.model;
    MeshGpu* mesh = s.meshes + model.mesh;
    uint pool;
    t.element = traced_element(s, instance_index, cluster_id, copy, mesh, pool);
    t.placed = may2(MAY2_ELEMENTS) && t.element != NO_ELEMENT && mesh.edit != nullptr && placed_element(mesh, cluster_id) != NO_ELEMENT;
    ClusterMesh cm = cluster_mesh(s, model, t.element);
    ClusterRef r = s.clusters[cluster_id];
    Cluster c = load_cluster(r.page, r.local);
    t.corners = load_corners(r.page, c, primitive, cm.mesh);
    SkinnedGpu k;
    bool skinned = copy_skin(s, inst, k);
    t.deformed = skinned;
    if (skinned)
        skinned_corners(k, mesh, r.page, c, r.mesh_cluster, primitive, previous, t.corners);
    else if (previous)
        t.deformed = edited_corners(cm.mesh, r.page, r.local, primitive, t.corners);
    t.material = m.copy(s, inst, model, cm.section(c.section));
    t.attributes = cm.mesh.attributes;
    if (!copy_placement(s, copy, inst, frame, s.origin_cell.xyz, float3(0.0), cell_log2, t.placement))
        return false;
    if (skinned)
        t.placement.frame = 0.0;
    if (!element_traced_placement(s, copy, inst, mesh, c, t.element, pool, frame, t.placement, t.part))
        return false;
    t.instance = copy;
    t.cluster = r.mesh_cluster;
    if (may2(MAY2_CARDS) && (c.flags & CLUSTER_CARDS) != 0)
        t.card_set = cluster_card(s, inst, r.page, c, primitive, t.card);
    t.user_tag = inst.user_tag;
    t.error = c.self_error;
    t.origin = ORIGIN_DEFAULT;
    return t.material != MATERIAL_NONE;
}

/// The render-space area of triangle `t` and its unit front-face normal (counter-clockwise
/// corners, turned by a mirroring placement, as `triangle_geometry`'s), from its edges at unit
/// size, since a small transform's cross product underflows first. Light sampling and the hits
/// it weighs both take a triangle's area from here.
public float traced_area(TracedTriangle t, out float3 normal)
{
    float3 e1 = mul(t.placement.linear, t.corners.position[1] - t.corners.position[0]);
    float3 e2 = mul(t.placement.linear, t.corners.position[2] - t.corners.position[0]);
    float size = unit_factor(max(abs(e1), abs(e2)));
    float3 n = cross(e1 * size, e2 * size);
    normal = unit_direction(n) * linear_mirror(t.placement.linear);
    return 0.5 * unit_length(n) / size / size;
}

/// The render-space point of `t` at barycentrics `bary` (weights of corners 1 and 2).
public float3 traced_point(TracedTriangle t, float2 bary)
{
    float3 o = (1.0 - bary.x - bary.y) * t.corners.position[0] + bary.x * t.corners.position[1] + bary.y * t.corners.position[2];
    return place(t.placement, o);
}

/// The coordinate scale (`coordinate_scale`) of `t`'s corners, whose rounding a ray that leaves it clears.
public float traced_scale(TracedTriangle t)
{
    float3 vmax = max(abs(t.corners.position[0]), max(abs(t.corners.position[1]), abs(t.corners.position[2])));
    return coordinate_scale(t.placement, vmax);
}

// The rest of a hit's input past its geometry: the side shown, the material and the
// render-space position.
void finish_input(SceneRoot* s, ViewConstants* v, float3 d, uint material, Placement pl, bool sided, HitContext context, SurfaceInput i, inout HitInput h)
{
    uint cell_log2 = uint(s.origin_cell.w);
    h.section = material;
    if (sided)
    {
        material = side_material(s, material, i);
        i.swapped = material != h.section;
    }
    MaterialGpu* m = s.materials + material;
    i.uv[0].tap = i.uv[1].tap = context.tap;
    i.context = context;
    i.material = material;
    i.surface = hit_surface_id(m.surface);
    i.position = place(pl, i.object_position);
    world_cell(s.origin_cell.xyz, float3(0.0), i.position, cell_log2, i.cell, i.offset);
    i.view_direction = d;
    i.scene = s;
    i.view = v;
    i.data = consumer_data(s, m);
    h.input = i;
    h.placement = pl;
}

// The surface input of `tri` at `bary` seen along `d`, the fetched positions `t` replacing its
// corners' where they are this frame's; with `sided` that of the side `d` meets, else of the
// section's material.
void triangle_input(SceneRoot* s, ViewConstants* v, float3 d, TracedTriangle tri, uint primitive, float2 bary, Corners t, bool fetched, bool previous, bool sided, HitContext context, out HitInput h)
{
    h = HitInput();
    float bias = footprint_bias(context, v);
    SurfaceInput i = SurfaceInput();
    i.instance = tri.instance;
    i.cluster = tri.cluster;
    i.part = tri.part;
    i.element = tri.element;
    i.user_tag = tri.user_tag;
    i.cluster_user = tri.cluster_user;
    i.vertex_user = tri.vertex_user;
    float3 vmax = hit_triangle(i, v, d, tri.corners, t, fetched && !tri.placed, tri.deformed, previous, tri.attributes, s, tri.material, tri.placement, primitive, bary, context, bias);
    h.error = tri.error;
    h.origin_scale = coordinate_scale(tri.placement, vmax);
    h.origin = tri.origin;
    uint material = tri.material;
    if (may2(MAY2_CARDS) && tri.card_set != nullptr)
        card_input(s, traced_record(s, tri.instance), tri.card_set, tri.card, tri.corners, tri.placement, bary, d, i, material);
    finish_input(s, v, d, material, tri.placement, sided, context, i, h);
}

/// The card set of card cluster `c` (CLUSTER_CARDS) in `page`, a cluster of copy record `inst`'s
/// mesh, and in `card` the card of its triangle `t` there.
public CardSetGpu* cluster_card(SceneRoot* s, InstanceGpu inst, uint8_t* page, Cluster c, uint t, out uint card)
{
    card = uint(load_omm_index(page, load_page_header(page), c, t));
    MeshGpu* mesh = s.meshes + s.models[inst.model].mesh;
    return s.card_sets + mesh.card_sets + c.card_set;
}

/// What a card triangle with `corners`, the corners of card `card` of card set `set` in order, on
/// copy record `inst` placed by `pl`, shows at `bary` seen along `d`, of the source it stands for:
/// the material of the section its record names, the source's uv there, and its shading normal
/// nudged toward the viewer against the bias the projection onto cards gives the normals seen (van
/// Antwerpen et al. 2026, §6.2). A fragment whose block holds no record, which a hit can meet where
/// its micro-triangle rounds otherwise than the bake's, shows the least section of the card's group
/// at uv (0.5, 0.5) with the card's own normal.
public void card_input(SceneRoot* s, InstanceGpu inst, CardSetGpu* set, uint card, Corners corners, Placement pl, float2 bary, float3 d, inout SurfaceInput i, inout uint material)
{
    CardShade cs;
    bool card_back = i.back_face;
    bool recorded = load_card(set.region, set.cards, card, bary, !card_back, cs);
    if (!recorded)
        cs.uv = float2(0.5);
    uint m = section_material(s, inst, s.models + inst.model, set.sections[cs.section + cs.section_offset]);
    if (m == MATERIAL_NONE)
        return;
    material = m;
    for (uint k = 0; k < 2; k++)
    {
        i.uv[k].uv = cs.uv;
        i.uv[k].inward = float2(0.0);
    }
    // The card's own frame, which a material of any uv set takes where the record has no normal.
    i.frames = one_frame(i.frame_normal, i.tangent);
    if (!recorded)
        return;
    // The source's side the record saw picks a two-sided material's side.
    i.back_face = cs.source_back;
    if (!cs.has_normal)
        return;
    // The card's frame from its corners, placed.
    float3 p[3] = corners.position;
    float3x3 normals = normal_matrix(pl.linear);
    float3 face = unit_direction(mul(normals, cross(p[1] - p[0], p[2] - p[0])));
    float3 along = unit_direction(mul(pl.linear, p[1] - p[0]));
    along = unit_direction(along - face * dot(along, face));
    float3 across = cross(face, along);
    // The record's frame is the card's turned over on its back.
    float side = card_back ? -1.0 : 1.0;
    float3 n = unit_direction(side * (cs.normal.x * along + cs.normal.y * across + cs.normal.z * face), i.normal);
    // The source's normal, turned toward the ray and nudged toward the viewer by the paper's
    // weight, stands for the card's surface, its geometric normal too.
    if (dot(n, d) > 0.0)
        n = -n;
    float mu = -dot(n, d);
    float w = (-0.231 * mu + 0.293) * mu + 0.127;
    n = normalize((1.0 - w) * n - w * d);
    i.geometric_normal = n;
    i.normal = n;
    float3 t = unit_direction(i.tangent.xyz - n * dot(i.tangent.xyz, n), along);
    i.set_frame(n, float4(t, i.tangent.w));
}

/// The surface input of `t` at `bary` on the side that `d` meets, or without `sided` of the
/// section's material, as a ray past the camera along `d` resolves it with no footprint and hardware
/// filtering: what light sampling reads of an emitter's point.
public SurfaceInput emitter_input(SceneRoot* s, TracedTriangle t, uint primitive, float2 bary, float3 d, bool sided = true)
{
    HitInput h;
    triangle_input(s, nullptr, d, t, primitive, bary, Corners(), false, false, sided, unseen_context(), h);
    return h.input;
}

// With `sided` the input is that of the side `d` meets, else of the section's material.
bool hit_input(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, Corners t, bool fetched, bool previous, bool sided, HitContext context, out HitInput h)
{
    SectionLookup lookup;
    HitTriangle traced;
    return hit_input_by<SectionLookup, false>(s, v, d, instance_index, cluster_id, primitive, bary, t, fetched, previous, sided, context, lookup, h, traced);
}

// `hit_input` with the section material from `m`, and with `TRACED` its triangle as light
// sampling reads it in `traced`, which is an area of 0 without.
bool hit_input_by<M : ISectionMaterial, let TRACED : bool>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, Corners t, bool fetched, bool previous, bool sided, HitContext context, M m, out HitInput h, out HitTriangle traced)
{
    h = HitInput();
    traced = HitTriangle();
    uint entry;
    if (hit_strand(s, instance_index, entry))
        return strand_input(s, v, d, instance_index, entry, cluster_id, primitive, bary, t, fetched, previous, sided, context, h);
    TracedTriangle tri;
    if (!traced_triangle_by(s, instance_index, cluster_id, primitive, previous, m, tri))
        return false;
    triangle_input(s, v, d, tri, primitive, bary, t, fetched, previous, sided, context, h);
    if (TRACED)
    {
        traced.area = traced_area(tri, traced.normal);
        traced.position = traced_point(tri, bary);
    }
    return true;
}

// `hit_input_by`, and the triangle it met in `tri`, none on a strand: what a face question
// resolves by.
bool hit_input_tri<M : ISectionMaterial, let TRACED : bool>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, Corners t, bool fetched, bool previous, bool sided, HitContext context, M m, out HitInput h, out HitTriangle traced, out TracedTriangle tri)
{
    h = HitInput();
    traced = HitTriangle();
    uint entry;
    if (hit_strand(s, instance_index, entry))
    {
        tri = TracedTriangle();
        return strand_input(s, v, d, instance_index, entry, cluster_id, primitive, bary, t, fetched, previous, sided, context, h);
    }
    if (!traced_triangle_by(s, instance_index, cluster_id, primitive, previous, m, tri))
        return false;
    triangle_input(s, v, d, tri, primitive, bary, t, fetched, previous, sided, context, h);
    if (TRACED)
    {
        traced.area = traced_area(tri, traced.normal);
        traced.position = traced_point(tri, bary);
    }
    return true;
}

/// How the shading normal and alpha of material `m` change across a triangle, as `surface_change`
/// takes them: CHANGE_PLAIN where it shades by its interpolated vertex normal and a specular
/// roughness of its own alone, CHANGE_RESOLVED otherwise: with a normal map, of a linked surface
/// type, with a roughness texture, a vertex color stream or displacement, or in a scene that lists
/// a decal.
public static const uint CHANGE_PLAIN = 0;
public static const uint CHANGE_RESOLVED = 2;  ///< resolves of the surface give the change

/// How material `m` of scene `s` changes across a triangle: CHANGE_PLAIN or CHANGE_RESOLVED.
public uint change_kind(SceneRoot* s, uint m)
{
    MaterialGpu* g = s.materials + m;
    if (g.surface != 0 || (g.flags & (MATERIAL_VERTEX | MATERIAL_DISPLACED)) != 0 || material_bound(g, TEXTURE_ROUGHNESS)
        || s.decal_globals != 0 || s.decal_bin_slots != 0 || material_bound(g, TEXTURE_NORMAL))
        return CHANGE_RESOLVED;
    return CHANGE_PLAIN;
}

// The barycentric step along each axis of triangle `tri` over which the uv that normal slot
// `slot` of material `m` reads moves by TEXEL_SHIFT of a texel of its texture, at most
// MANIFOLD_SHIFT: a walk's hit reads the map by its whole filter (`texture_whole_tap`), so the
// normal is smooth across the step, and a step near a texel would take the next one's change.
static const float TEXEL_SHIFT = 1.0 / 16.0;
float2 texel_steps(MaterialGpu* m, uint slot, TracedTriangle tri)
{
    uint width, height;
    m.textures[slot].get_nonuniform<Texture2D<float4>>().GetDimensions(width, height);
    float2 size = float2(width, height);
    bool second = material_uv_set(m, slot) == 1;
    Corners k = tri.corners;
    float2 uv0 = second ? k.attributes[0].uv[1] : k.attributes[0].uv[0];
    float2 along1 = ((second ? k.attributes[1].uv[1] : k.attributes[1].uv[0]) - uv0) * size;
    float2 along2 = ((second ? k.attributes[2].uv[1] : k.attributes[2].uv[0]) - uv0) * size;
    float2 texels = float2(max(abs(along1.x), abs(along1.y)), max(abs(along2.x), abs(along2.y)));
    return min(float2(MANIFOLD_SHIFT), TEXEL_SHIFT / max(texels, float2(TEXEL_SHIFT)));
}

/// Whether PTLAS instance `instance_index` is a producer entry of strands, `entry`.
public bool hit_strand(SceneRoot* s, uint instance_index, out uint entry)
{
    return may2(MAY2_STRANDS) && hit_producer(s, instance_index, entry) && s.producers[entry].strands != 0;
}

// Whether a swept-sphere hit's distance can be off by more than a hair's radius, as Metal's is on
// the spheres at a segment's ends.
bool swept_hits_stray()
{
    __target_switch
    {
    case metal:
        return true;
    default:
        return false;
    }
}

// The surface input of a hit on strand entry `entry`, PTLAS instance `instance_index`, into `h`,
// which its caller cleared, as `hit_input_by` takes it.
bool strand_input(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint entry, uint cluster_id, uint primitive, float2 bary, Corners t, bool fetched, bool previous, bool sided, HitContext context, inout HitInput h)
{
    // Strands are opaque, so only closest hits with their hit point have an input.
    uint cell_log2 = uint(s.origin_cell.w);
    float bias = footprint_bias(context, v);
    SurfaceInput i = SurfaceInput();
    Placement pl;
    ProducerGpu p = s.producers[entry];
    ProducerBatch b = s.batches[entry];
    if (!fetched || !producer_placement(s, p, previous, s.origin_cell.xyz, float3(0.0), cell_log2, pl))
        return false;
    uint segment = strand_segment(cluster_id, primitive);
    float3 object = cluster_id == SWEPT_CLUSTER ? t.position[0]
        : (1.0 - bary.x - bary.y) * t.position[0] + bary.x * t.position[1] + bary.y * t.position[2];
    Segment g;
    if (!load_segment(b, segment, false, g))
        return false;
    h.origin = p.origin;
    bool tube = may2(MAY2_STRAND_TUBES) && cluster_id != SWEPT_CLUSTER;
    if (tube || swept_hits_stray())
    {
        // The point where the ray meets the swept surface, or comes nearest its axis where it meets
        // only a tube's corners: `strand_ray` places the raster's so. The ray starts outside the
        // surface, however far off `object` is.
        float3 dir = unit_direction(mul(linear_inverse(pl.linear), d));
        float reach = length(g.b - g.a) + 2.0 * max(g.ra, g.rb);
        float3 start = object + (line_axis_closest(object, dir, g.a, g.b) - reach) * dir;
        float along;
        float3 n;
        if (!swept_intersect(start, dir, g.a, g.b, g.ra, g.rb, along, n))
            along = reach;
        object = start + along * dir;
    }
    if (tube)
        h.error = tube_error(g);
    float3 vmax;
    strand_geometry(i, b, segment, g, object, pl, previous, context.cone_width * bias, vmax);
    uint material = strand_material(p);
    if (material == MATERIAL_NONE)
        return false;
    i.instance = instance_index;
    i.element = NO_ELEMENT;
    i.user_tag = p.user_tag;
    h.origin_scale = coordinate_scale(pl, vmax);
    finish_input(s, v, d, material, pl, sided, context, i, h);
    return true;
}

// The triangle geometry of a hit at barycentrics `bary` of triangle `primitive` with
// `corners`, the fetched positions `t` replacing theirs where they are this frame's, its
// footprint a camera ray's pixel in view `v` where it `takes_pixel`.
// Gives the componentwise largest magnitude of the corners it took.
float3 hit_triangle(inout SurfaceInput i, ViewConstants* v, float3 d, Corners corners, Corners t, bool fetched, bool deformed, bool previous, uint attributes, SceneRoot* s, uint material, Placement pl, uint primitive, float2 bary, HitContext context, float bias)
{
    // A deformed copy's fetched positions are this frame's.
    if (fetched && !(deformed && previous))
        corners.position = t.position;

    // Barycentric steps of the footprint: a camera ray's pixel, else two steps across the ray
    // the cone's width apart, carried along it onto the triangle's plane.
    float3 e1 = mul(pl.linear, corners.position[1] - corners.position[0]);
    float3 e2 = mul(pl.linear, corners.position[2] - corners.position[0]);
    // At unit size, since the steps multiply four edge lengths.
    float size = unit_factor(max(abs(e1), abs(e2)));
    e1 *= size;
    e2 *= size;
    float3 n = cross(e1, e2);
    float nn = max(dot(n, n), 1e-30);
    float w = context.cone_width;
    float3 fx;
    float3 fy;
    if (takes_pixel(context, v))
    {
        pixel_steps(v, d, w, fx, fy);
    }
    else
    {
        float3 across = cross(d, n);
        float3 x = dot(across, across) > 1e-12 * nn ? normalize(across) : float3(0.0);
        if (all(x == 0.0))
        {
            float3 y0;
            orthonormal_basis(d, x, y0);
        }
        fx = x * w;
        fy = cross(x, d) * w;
    }
    float dn = dot(d, n);
    dn = abs(dn) < 1e-6 * sqrt(nn) ? (dn < 0.0 ? -1e-6 : 1e-6) * sqrt(nn) : dn;
    fx -= d * (dot(fx, n) / dn);
    fy -= d * (dot(fy, n) / dn);
    float2 bx = float2(dot(cross(fx, e2), n), dot(cross(e1, fx), n)) / nn * size;
    float2 by = float2(dot(cross(fy, e2), n), dot(cross(e1, fy), n)) / nn * size;

    triangle_geometry(i, corners, attributes, s, material, pl, bary, bx, by, d, bias);
    i.primitive = primitive;
    i.barycentrics = bary;
    return max(abs(corners.position[0]), max(abs(corners.position[1]), abs(corners.position[2])));
}

/// The surface at hit input `i` through `S`, with its depth offset (m along the view ray, at
/// least 0): the surface evaluation the material resolve and every ray hit share, with the
/// origin policy of material `i.material` and producer policy `origin` and the visible triangle
/// set. Position and raster error are the caller's.
public GSurface hit_surface<S : ISurfaces>(SceneRoot* s, SurfaceInput i, uint origin, bool report, out float depth_offset)
{
    GSurface g = S.surface(i, depth_offset, report);
    depth_offset = max(depth_offset, 0.0);
    MaterialGpu* m = s.materials + i.material;
    g.flags = (g.flags & ~GBUFFER_ORIGIN_MASK) | (hit_origin(m, origin) << GBUFFER_ORIGIN_SHIFT);
    g.instance = i.instance;
    g.cluster = i.cluster;
    g.element = i.element;
    g.primitive = i.primitive;
    g.material = i.material;
    return g;
}

/// The surface at a ray hit through linked surface `S` (the kernel's `Surface`): the
/// committed hit's instance index, cluster id, primitive, barycentrics and fetched
/// object-space positions (`orr_shaders.trace`'s: on a swept-sphere hit the first is the hit point),
/// the unit render-space ray direction `d`, and the caller's context. `previous` places the
/// hit with the previous frame's transforms. `v` is passed on to the surface and may be null.
/// On a strand entry the surface's `cluster` is the segment and its `primitive` 0.
public SurfaceHit resolve_hit<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 object_positions[3], bool previous, HitContext context)
{
    SectionLookup lookup;
    return resolve_hit_by<S>(s, v, d, instance_index, cluster_id, primitive, bary, object_positions, previous, context, lookup);
}

/// `resolve_hit` with the section material from `m`: a hit shader's, `section_given` the material
/// its record names, reads no section table.
SurfaceHit resolve_hit_by<S : ISurfaces, M : ISectionMaterial>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 object_positions[3], bool previous, HitContext context, M m)
{
    HitTriangle traced;
    return resolve_hit_traced<S, M, false>(s, v, d, instance_index, cluster_id, primitive, bary, object_positions, previous, context, m, traced);
}

/// `resolve_hit_by`, and with `TRACED` the triangle it met in `traced`, which is an area of 0
/// without.
public SurfaceHit resolve_hit_traced<S : ISurfaces, M : ISectionMaterial, let TRACED : bool>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 object_positions[3], bool previous, HitContext context, M m, out HitTriangle traced)
{
    SurfaceHit hit = SurfaceHit();
    Corners t;
    t.position = object_positions;
    HitInput h;
    if (!hit_input_by<M, TRACED>(s, v, d, instance_index, cluster_id, primitive, bary, t, true, previous, true, context, m, h, traced))
        return hit;
    float offset;
    GSurface g = hit_surface<S>(s, h.input, h.origin, false, offset);
    // The back of a single-sided material emits nothing.
    if (h.input.back_face && (s.materials[h.section].flags & MATERIAL_DOUBLE_SIDED) == 0)
        g.bsdf.emission = float3(0.0);
    g.position = h.input.position + d * offset;
    g.raster_error = 0.0;
    g.medium_point = float4(h.input.uv[0].uv, h.input.uv[1].uv);
    hit.surface = g;
    hit.uv = h.input.uv;
    hit.user_tag = h.input.user_tag;
    hit.part = h.input.part;
    hit.geometric_error = h.error * h.placement.scale;
    hit.origin_scale = h.origin_scale;
    hit.cluster_user = h.input.cluster_user;
    hit.vertex_user = h.input.vertex_user;
    hit.depth_offset = offset;
    hit.swapped = h.input.swapped;
    hit.section = h.section;
    hit.valid = true;
    return hit;
}

/// `resolve_hit_traced`, and the triangle it met in `tri`, none on a strand: what a face question
/// resolves by.
public SurfaceHit resolve_hit_input<S : ISurfaces, M : ISectionMaterial, let TRACED : bool>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 object_positions[3], bool previous, HitContext context, M m, out HitTriangle traced, out TracedTriangle tri)
{
    SurfaceHit hit = SurfaceHit();
    Corners t;
    t.position = object_positions;
    HitInput h;
    if (!hit_input_tri<M, TRACED>(s, v, d, instance_index, cluster_id, primitive, bary, t, true, previous, true, context, m, h, traced, tri))
        return hit;
    float offset;
    GSurface g = hit_surface<S>(s, h.input, h.origin, false, offset);
    // The back of a single-sided material emits nothing.
    if (h.input.back_face && (s.materials[h.section].flags & MATERIAL_DOUBLE_SIDED) == 0)
        g.bsdf.emission = float3(0.0);
    g.position = h.input.position + d * offset;
    g.raster_error = 0.0;
    g.medium_point = float4(h.input.uv[0].uv, h.input.uv[1].uv);
    hit.surface = g;
    hit.uv = h.input.uv;
    hit.user_tag = h.input.user_tag;
    hit.part = h.input.part;
    hit.geometric_error = h.error * h.placement.scale;
    hit.origin_scale = h.origin_scale;
    hit.cluster_user = h.input.cluster_user;
    hit.vertex_user = h.input.vertex_user;
    hit.depth_offset = offset;
    hit.swapped = h.input.swapped;
    hit.section = h.section;
    hit.valid = true;
    return hit;
}

/// How a hit's shading normal and specular alpha change across its surface, the model a manifold
/// walk refracts by about the hit: the normal at the hit, not always unit, whose normalized linear
/// sum with its changes along the basis of the geometric normal (`orthonormal_basis`) times the
/// moves along them is the normal there, and the alpha's changes. On a triangle whose material
/// shades by its interpolated vertex normal and an alpha of its own alone (`change_kind`) that
/// sum is the interpolation of the corners' normals, exact across the triangle; on any other it is
/// the derivative that two more resolves of the surface give, at barycentric shifts of
/// MANIFOLD_SHIFT or less (`resolve_shifts`). Where the model is exact it holds the hit's barycentrics and their changes,
/// first's along each axis then second's, which bound the triangle it is exact across; zeros
/// elsewhere.
public struct SurfaceChange
{
    float3 normal;   ///< the shading normal at the hit, not always unit
    float3 normal_t; ///< its change along the geometric normal's tangent
    float3 normal_b; ///< its change along the geometric normal's bitangent
    float alpha_t;   ///< the alpha's change along the tangent
    float alpha_b;   ///< the alpha's change along the bitangent
    float2 bary;     ///< the hit's barycentrics where the model is exact, else zero
    /// their changes along each axis, first's then second's; zero where inexact
    float4 bary_change;
}

// The barycentric shift between the resolves of a surface whose change they give, and the most
// a normal map's texel step takes.
static const float MANIFOLD_SHIFT = 0.01;

/// The barycentric shifts of the two more resolves of a surface whose change they give
/// (CHANGE_RESOLVED), from a hit at `bary` on triangle `tri`: inward of the triangle along each
/// axis, by MANIFOLD_SHIFT, or by less where a share of a texel of the material's normal map
/// (`texel_steps`) or the step its linked surface names (`ISurface.normal_step`) is less.
public float2 resolve_shifts<S : ISurfaces>(SceneRoot* s, ViewConstants* v, TracedTriangle tri, float2 bary)
{
    MaterialGpu* m = s.materials + tri.material;
    float2 step = material_bound(m, TEXTURE_NORMAL) ? texel_steps(m, TEXTURE_NORMAL, tri) : float2(MANIFOLD_SHIFT);
    uint surface = hit_surface_id(m.surface);
    if (surface != 0)
    {
        SurfaceInput i = SurfaceInput();
        i.surface = surface;
        i.material = tri.material;
        i.data = m.data != 0 ? m.data : s.surface_data;
        i.scene = s;
        i.view = v;
        float width = S.normal_step(i);
        if (width > 0.0)
        {
            Corners k = tri.corners;
            float2 uv0 = k.attributes[0].uv[0];
            float2 edges = float2(length(k.attributes[1].uv[0] - uv0), length(k.attributes[2].uv[0] - uv0));
            step = min(step, width / max(edges, float2(width)));
        }
    }
    float w = 1.0 - bary.x - bary.y;
    return float2(w >= step.x ? step.x : -step.x, w >= step.y ? step.y : -step.y);
}

/// The render-space unit vertex normals of triangle `tri`'s corners, `fallback` for a corner with
/// none.
public float3[3] corner_normals(TracedTriangle tri, float3 fallback)
{
    float3x3 normals = normal_matrix(tri.placement.linear);
    float3 n[3];
    for (uint c = 0; c < 3; c++)
        n[c] = unit_direction(mul(normals, tri.corners.attributes[c].normal()), fallback);
    return n;
}

/// The matrix that takes a step along triangle `tri` to the change of its interpolated vertex
/// normal, whose corners' are `n` (`corner_normals`), before it is made unit: 1/m, and 0 on a
/// triangle with no area.
public float3x3 normal_change(TracedTriangle tri, float3 n[3])
{
    float3 d1 = mul(tri.placement.linear, tri.corners.position[1] - tri.corners.position[0]);
    float3 d2 = mul(tri.placement.linear, tri.corners.position[2] - tri.corners.position[0]);
    float g11 = dot(d1, d1);
    float g12 = dot(d1, d2);
    float g22 = dot(d2, d2);
    // The Gram determinant, from the cross product, which keeps a sliver's.
    float3 area = cross(d1, d2);
    float det = dot(area, area);
    // A normal det keeps 1 / det finite.
    if (!(det >= F32_MIN_NORMAL))
        return float3x3(0.0);
    // The edges' dual basis, from the inverse of their Gram matrix.
    float3 b1 = (g22 * d1 - g12 * d2) / det;
    float3 b2 = (g11 * d2 - g12 * d1) / det;
    float3 e1 = n[1] - n[0];
    float3 e2 = n[2] - n[0];
    return float3x3(e1.x * b1 + e2.x * b2, e1.y * b1 + e2.y * b2, e1.z * b1 + e2.z * b2);
}

/// `normal_change` of the surface that `tri`'s vertex normals describe, on the side unit normal
/// `facing` is on.
public float3x3 facing_normal_change(TracedTriangle tri, float3 facing)
{
    float3 n[3] = corner_normals(tri, facing);
    return normal_change(tri, n) * (dot(n[0] + n[1] + n[2], facing) < 0.0 ? -1.0 : 1.0);
}

/// The mean curvature (1/m) of the surface that triangle `tri`'s interpolated vertex normals `n`
/// (`corner_normals`) describe: half the trace of `normal_change`, positive where convex.
public float mean_curvature(TracedTriangle tri, float3 n[3])
{
    float3x3 change = normal_change(tri, n);
    return 0.5 * (change[0][0] + change[1][1] + change[2][2]);
}

/// How the surface of solid glass that `resolve_hit_traced` resolved to `g` at `bary` on triangle
/// `tri` changes about the hit (`SurfaceChange`), its material's kind of change being `kind`
/// (`change_kind`): where that is CHANGE_RESOLVED from the two more resolves the hit's stage ran at
/// `resolve_shifts`, which moved the point by `moved` and the normal and alpha by `shifted`. A
/// dielectric's frame turns with no back face, so the corners' normals stand as the triangle's
/// geometry places them. Only a face question asks, so no other hit carries its work.
public SurfaceChange surface_change(SceneRoot* s, TracedTriangle tri, uint kind, float2 bary, float3 object_positions[3], bool previous, GSurface g, float3 moved[2], float4 shifted[2])
{
    SurfaceChange change = SurfaceChange();
    change.normal = g.normal;
    Corners t;
    t.position = object_positions;
    Corners k = tri.corners;
    if (!(tri.deformed && previous) && !tri.placed)
        k.position = t.position;
    bool plain = kind == CHANGE_PLAIN;
    float3 d1 = moved[0];
    float3 d2 = moved[1];
    float4 e1 = shifted[0];
    float4 e2 = shifted[1];
    if (plain)
    {
        float3 n[3] = corner_normals(tri, g.geometric_normal);
        change.normal = (1.0 - bary.x - bary.y) * n[0] + bary.x * n[1] + bary.y * n[2];
        d1 = mul(tri.placement.linear, k.position[1] - k.position[0]);
        d2 = mul(tri.placement.linear, k.position[2] - k.position[0]);
        e1 = float4(n[1] - n[0], 0.0);
        e2 = float4(n[2] - n[0], 0.0);
    }
    float3 tx, bx;
    orthonormal_basis(g.geometric_normal, tx, bx);
    float a1 = dot(d1, tx);
    float b1 = dot(d1, bx);
    float a2 = dot(d2, tx);
    float b2 = dot(d2, bx);
    float det = a1 * b2 - a2 * b1;
    // A normal det keeps 1 / det finite, so a zero numerator stays 0.
    if (abs(det) >= F32_MIN_NORMAL)
    {
        float inv = 1.0 / det;
        float4 ct = (e1 * b2 - e2 * b1) * inv;
        float4 cb = (e2 * a1 - e1 * a2) * inv;
        change.normal_t = ct.xyz;
        change.normal_b = cb.xyz;
        change.alpha_t = ct.w;
        change.alpha_b = cb.w;
        if (plain)
        {
            change.bary = bary;
            change.bary_change = float4(b2, -a2, -b1, a1) * inv;
        }
    }
    return change;
}

// Whether a fading copy's step is present for the ray along `d`; true for every other hit.
bool fade_present(SceneRoot* s, float3 d, uint instance_index)
{
    uint copy;
    if (!hit_copy(s, instance_index, copy))
        return true;
    return copy_present(s, copy, fade_draw_ray(d, s.frame_index, copy_slot(copy)));
}

/// The sample a ray's stochastic choices draw by: the view's sample of its seed, or the scene's
/// frame for a ray of no view, such as a scene pass's.
public uint ray_sample(SceneRoot* s, ViewConstants* v)
{
    return v != nullptr ? hash_combine(v.seed, v.sample_index) : s.frame_index;
}

/// `resolve_alpha` as 1 or 0 with `alpha`, else `resolve_coverage`. A candidate handler that
/// takes both calls this once with the choice, so its kernel holds one copy of the hit's
/// reconstruction.
public float resolve_presence<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, HitContext context, bool alpha)
{
    uint section;
    return resolve_presence_section<S>(s, v, d, instance_index, cluster_id, primitive, bary, context, alpha, section);
}

/// Whether a copy's triangle candidate is a card's where its micromap holds it transparent: the
/// test a trace without micromaps leaves to the candidate's any-hit.
bool card_absent(SceneRoot* s, uint instance_index, uint cluster_id, uint primitive, float2 bary)
{
    uint entry;
    if (!may2(MAY2_CARDS) || hit_producer(s, instance_index, entry))
        return false;
    ClusterRef r = s.clusters[cluster_id];
    Cluster c = load_cluster(r.page, r.local);
    uint copy;
    if ((c.flags & CLUSTER_CARDS) == 0 || !hit_copy(s, instance_index, copy))
        return false;
    uint card;
    CardSetGpu* set = cluster_card(s, traced_record(s, copy), r.page, c, primitive, card);
    return !card_present(set.region, card, bary);
}

/// `resolve_presence`, and in `section` the material of the triangle's section, MATERIAL_NONE
/// where nothing is present.
public float resolve_presence_section<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, HitContext context, bool alpha, out uint section)
{
    section = MATERIAL_NONE;
    if (!fade_present(s, d, instance_index))
        return 0.0;
    // Apart from the fade: NVIDIA's compiler drops this test from a condition of both.
    if (card_absent(s, instance_index, cluster_id, primitive, bary))
        return 0.0;
    uint entry;
    if (hit_strand(s, instance_index, entry))
    {
        section = strand_material(s.producers[entry]);
        return section != MATERIAL_NONE ? 1.0 : 0.0;
    }
    Corners t = Corners();
    HitInput h;
    if (!hit_input(s, v, d, instance_index, cluster_id, primitive, bary, t, false, false, false, context, h))
        return 0.0;
    section = h.section;
    uint flags = s.materials[h.input.material].flags;
    // A fading copy's triangles of materials without an alpha test are candidates only for
    // the fade.
    if (alpha && (flags & MATERIAL_ALPHA_TESTED) == 0)
        return 1.0;
    float coverage = S.coverage(h.input, !alpha && (flags & MATERIAL_PRESENCE) != 0, false);
    if (!alpha)
        return coverage;
    uint4 key = uint4(asuint(bary.x) ^ (instance_index * 0x9E3779B9u), asuint(bary.y) ^ (primitive * 0x85EBCA6Bu), cluster_id, ray_sample(s, v));
    return coverage > unit_float(pcg4d(key).x) ? 1.0 : 0.0;
}

/// `resolve_presence` of a triangle candidate whose hit record names its section material
/// `material`, `tested` where that takes the alpha test, and on a copy's cluster its mesh's MESH_*
/// vertex `attributes`: the pipeline's any-hit shaders' decision, which reads no instance, model or
/// section table, and for a material that takes no alpha test nothing of the triangle. The inline
/// handlers keep `resolve_presence`.
public float record_presence<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, HitContext context, uint material, uint attributes, bool tested, bool alpha, CandidateRay ray)
{
    if (material == MATERIAL_NONE || !fade_present(s, d, instance_index))
        return 0.0;
    if (card_absent(s, instance_index, cluster_id, primitive, bary))
        return 0.0;
    if (alpha && !tested)
        return 1.0;
    SurfaceInput i;
    if (!coverage_input<S>(s, v, d, instance_index, cluster_id, primitive, bary, context, material, attributes, ray, i))
        return 0.0;
    uint flags = s.materials[material].flags;
    float coverage = S.coverage(i, !alpha && (flags & MATERIAL_PRESENCE) != 0, false);
    if (!alpha)
        return coverage;
    uint4 key = uint4(asuint(bary.x) ^ (instance_index * 0x9E3779B9u), asuint(bary.y) ^ (primitive * 0x85EBCA6Bu), cluster_id, ray_sample(s, v));
    return coverage > unit_float(pcg4d(key).x) ? 1.0 : 0.0;
}

/// A candidate's ray as its any-hit shader has it: its origin, the distance to the candidate and
/// the candidate triangle's corners in object space.
public struct CandidateRay
{
    float3 origin;     ///< object space
    float t;           ///< the distance to the candidate
    float3 corners[3]; ///< the candidate triangle's corners, object space
}

// The placement of the copy or producer entry of TLAS instance `instance_index`, with the pose
// of its part on cluster `cluster_id` where it is a part instance, as `traced_triangle_by` places
// it; false where it is hidden.
bool candidate_placement(SceneRoot* s, uint instance_index, uint cluster_id, out Placement pl)
{
    pl = Placement();
    uint cell_log2 = uint(s.origin_cell.w);
    uint entry;
    if (hit_producer(s, instance_index, entry))
        return producer_placement(s, s.producers[entry], false, s.origin_cell.xyz, float3(0.0), cell_log2, pl);
    uint copy;
    if (!hit_copy(s, instance_index, copy))
        return false;
    InstanceGpu inst = traced_record(s, copy);
    if (!copy_placement(s, copy, inst, false, s.origin_cell.xyz, float3(0.0), cell_log2, pl))
        return false;
    ClusterRef r = s.clusters[cluster_id];
    uint part;
    return traced_placement(s, instance_index, cluster_id, copy, inst, s.meshes + s.models[inst.model].mesh, load_cluster(r.page, r.local), false, pl, part);
}

// What a coverage reads of a triangle candidate of section material `material`, its copy's mesh's
// vertex `attributes` on a copy's cluster. The standard surface's, a material's opacity, reads the
// uvs and with a vertex stream the vertex color, interpolated here from the triangle's corners.
// A material of a linked surface id takes what its type's coverage says it reads
// (`ISurface.coverage_reads`): that much of the input, or the whole of it, which is false where
// that names nothing to resolve, as `hit_input` is.
bool coverage_input<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, HitContext context, uint material, uint attributes, CandidateRay ray, out SurfaceInput i)
{
    MaterialGpu* m = s.materials + material;
    uint surface = hit_surface_id(m.surface);
    uint reads = COVERAGE_UV | COVERAGE_COLOR;
    if (surface != 0)
    {
        SurfaceInput asked = SurfaceInput();
        asked.surface = surface;
        reads = S.coverage_reads(asked);
        if (reads == COVERAGE_WHOLE)
        {
            HitInput h;
            HitTriangle traced;
            bool found = hit_input_by<SectionGiven, false>(s, v, d, instance_index, cluster_id, primitive, bary, Corners(), false, false, false, context, section_given(material), h, traced);
            i = h.input;
            i.ray_origin = ray.origin;
            i.ray_distance = ray.t;
            return found;
        }
    }
    i = SurfaceInput();
    // A linked coverage that leaves a candidate to the material's alpha test reads the vertex
    // stream where the material has one, whatever it reads itself.
    bool colored = may2(MAY2_VERTEX_COLORS) && ((m.flags & MATERIAL_VERTEX) != 0 || (surface != 0 && (reads & COVERAGE_COLOR) != 0));
    float2 uv[3][2];
    float4 color[3];
    for (uint k = 0; k < 3; k++)
    {
        uv[k][0] = uv[k][1] = float2(0.0);
        color[k] = float4(1.0);
    }
    uint entry;
    if (hit_producer(s, instance_index, entry))
    {
        i.instance = instance_index;
        i.cluster = cluster_id;
        i.element = NO_ELEMENT;
        i.user_tag = s.producers[entry].user_tag;
        if ((reads & (COVERAGE_UV | COVERAGE_COLOR)) != 0)
        {
            ProducerBatch b = s.batches[entry];
            VertexAttributes a[3] = producer_triangle(b, b.clusters[cluster_id], primitive, false).corners.attributes;
            for (uint k = 0; k < 3; k++)
            {
                uv[k] = a[k].uv;
                if (colored)
                    color[k] = a[k].color();
            }
        }
    }
    else
    {
        if (surface != 0)
        {
            uint copy;
            if (!hit_copy(s, instance_index, copy))
                return false;
            InstanceGpu inst = traced_record(s, copy);
            uint pool;
            i.instance = copy;
            i.cluster = s.clusters[cluster_id].mesh_cluster;
            i.element = traced_element(s, instance_index, cluster_id, copy, s.meshes + s.models[inst.model].mesh, pool);
            i.user_tag = inst.user_tag;
        }
        else
            i.instance = instance_index;
        if ((reads & (COVERAGE_UV | COVERAGE_COLOR)) != 0)
        {
            ClusterRef r = s.clusters[cluster_id];
            Cluster c = load_cluster(r.page, r.local);
            PageHeader h = load_page_header(r.page);
            uint3 corners = load_triangle(r.page, h, c, primitive);
            for (uint k = 0; k < 3; k++)
                load_coverage_attributes(r.page, h, c, corners[k], attributes, colored, uv[k], color[k]);
        }
    }
    float3 w = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
    for (uint set = 0; set < 2; set++)
    {
        float2 along1 = uv[1][set] - uv[0][set];
        float2 along2 = uv[2][set] - uv[0][set];
        i.uv[set].uv = uv[0][set] + bary.x * along1 + bary.y * along2;
        i.uv[set].inward = uv[0][set] + (along1 + along2) / 3.0 - i.uv[set].uv;
        i.uv[set].tap = context.tap;
    }
    i.vertex_color = w.x * color[0] + w.y * color[1] + w.z * color[2];
    if ((reads & (COVERAGE_PLACE | COVERAGE_FACE)) != 0)
    {
        Placement pl;
        if (!candidate_placement(s, instance_index, cluster_id, pl))
            return false;
        i.object_position = w.x * ray.corners[0] + w.y * ray.corners[1] + w.z * ray.corners[2];
        i.object_to_render = pl.linear;
        i.position = place(pl, i.object_position);
        world_cell(s.origin_cell.xyz, float3(0.0), i.position, uint(s.origin_cell.w), i.cell, i.offset);
        // The side shown, as `traced_area` and the hit's geometry turn the triangle's normal.
        float3 e1 = mul(pl.linear, ray.corners[1] - ray.corners[0]);
        float3 e2 = mul(pl.linear, ray.corners[2] - ray.corners[0]);
        float size = unit_factor(max(abs(e1), abs(e2)));
        i.back_face = dot(cross(e1 * size, e2 * size), d) * linear_mirror(pl.linear) > 0.0;
    }
    if ((reads & COVERAGE_RAY) != 0)
    {
        i.ray_origin = ray.origin;
        i.ray_distance = ray.t;
    }
    i.context = context;
    i.primitive = primitive;
    i.barycentrics = bary;
    i.material = material;
    i.surface = surface;
    i.data = consumer_data(s, m);
    i.scene = s;
    i.view = v;
    i.view_direction = d;
    return true;
}

/// Whether a non-opaque triangle candidate is present: on a fading copy's step, by its share
/// of the fade against a draw both steps share; then for alpha-tested materials with
/// probability the surface's coverage (the material's alpha test unless a linked surface has
/// its own), against a draw hashed from the candidate and the frame. Coverage is the section
/// material's on both sides, as the raster's alpha test and the opacity micromaps are.
public bool resolve_alpha<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, HitContext context)
{
    return resolve_presence<S>(s, v, d, instance_index, cluster_id, primitive, bary, context, true) > 0.0;
}

/// How much of a non-opaque triangle candidate is present, 0 to 1: a presence material's
/// opacity, else the linked surface's coverage or the material's alpha
/// test. Presence layers pass rays through by it.
public float resolve_coverage<S : ISurfaces>(SceneRoot* s, ViewConstants* v, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, HitContext context)
{
    return resolve_presence<S>(s, v, d, instance_index, cluster_id, primitive, bary, context, false);
}

/// What a triangle candidate of a particle producer entry shows rays along `d` that take
/// particles by their emission alone: its section material, its unit render-space front-face
/// normal, the emission there in nits of the side `d` meets, unexposed (`shown_emission`; a
/// back of its own where `d` meets the back of a material with one), and its opacity
/// (`material_opacity`, the section material's on both sides), both at the hit's uv and vertex
/// color stream from the entry's batch. False for any other candidate.
public bool resolve_particle<S : ISurfaces>(SceneRoot* s, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 d, out uint material, out float3 normal, out float3 emission, out float opacity)
{
    material = MATERIAL_NONE;
    normal = float3(0.0);
    emission = float3(0.0);
    opacity = 0.0;
    uint entry;
    SurfaceInput i;
    float scale;
    if (!hit_producer(s, instance_index, entry) || !particle_candidate(s, entry, cluster_id, primitive, bary, material, normal, scale, i))
        return false;
    opacity = material_opacity(i);
    MaterialGpu* m = s.materials + material;
    if ((m.flags & MATERIAL_HAS_BACK) != 0 && dot(normal, d) >= 0.0)
        i.material = m.back;
    // What a surface shows it may pick by all there is to know of its hit.
    TracedTriangle t;
    if (picks_light(s.materials + i.material) && traced_triangle(s, instance_index, cluster_id, primitive, false, t))
        i = emitter_input(s, t, primitive, bary, d);
    emission = shown_emission<S>(i);
    return true;
}

/// Point `v` of point entry `entry` in render space, its center and radius, with last frame's
/// position and transform where `previous` (`placed_point`). False for an entry that is not
/// points, a point it does not hold, or one its group hides.
public bool render_point(SceneRoot* s, uint entry, uint v, bool previous, out float3 center, out float radius)
{
    center = float3(0.0);
    radius = 0.0;
    ProducerBatch b = s.batches[entry];
    Point p;
    Placement pl;
    if (!may2(MAY2_POINTS) || b.points == 0 || !load_point(b, v, previous, p)
        || !producer_placement(s, s.producers[entry], previous, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl))
        return false;
    radius = placed_point(pl, p, center);
    return radius > 0.0;
}

/// The render-space radius of point `p` placed by `pl`, its center in `center`: the entry-space
/// radius times the transform's `sphere_scale`, so the sphere lies in the image of the entry-space
/// ball its box holds.
public float placed_point(Placement pl, Point p, out float3 center)
{
    center = place(pl, p.center);
    return p.radius * sphere_scale(pl.linear);
}

/// Where the render-space ray from `o` along unit `d` that ends at `t_max` meets point `v` of the
/// point entry of PTLAS instance `instance_index`: its distance `t` to the ray's nearest approach to
/// the center, before the end, and its place `q` in the disc facing the ray (`point_disc`); in
/// `entry` the entry. False on a miss, for an origin inside the sphere, for a finite end inside it
/// and for any other instance: a point covers nothing inside it, as it covers no ray from inside it.
/// A shadow ray toward a point's own light sample ends inside it, at the sample's place in the disc
/// facing the surface, but starts off the surface, so it meets that disc a little early. Where
/// `shadow`, the ray ends short of its target as `trace_shadow` stops it, and the end stands for
/// the target.
public bool point_box(SceneRoot* s, uint instance_index, uint v, float3 o, float3 d, float t_max, bool shadow, out uint entry, out float t, out float2 q)
{
    t = 0.0;
    q = float2(0.0);
    float3 c;
    float r;
    if (!hit_producer(s, instance_index, entry) || !render_point(s, entry, v, false, c, r))
        return false;
    // The end's rounding, and a shadow ray's shortening: 1e-4 of its length or its target's
    // rounding, whichever is more (`trace_shadow`).
    float3 end = o + d * t_max;
    float rounding = 2.0 * max(abs(end.x), max(abs(end.y), abs(end.z))) * F32_PRECISION;
    float slack = shadow ? max(1.001e-4 * t_max, rounding) : rounding;
    if (isfinite(t_max) && length(end - c) <= r + slack)
        return false;
    return point_disc(c, r, o, d, t, q) && t < t_max;
}

/// The opacity (`material_opacity`) of point `v` of point entry `entry` at place `q` of its disc, at
/// `point_uv(q)` and the point's vertex color stream. A point looks the same from every side, so its
/// material's back takes no part.
public float point_opacity(SceneRoot* s, uint entry, uint v, float2 q)
{
    uint material = strand_material(s.producers[entry]);
    if (material == MATERIAL_NONE)
        return 0.0;
    return saturate(material_opacity(particle_input(s, material, point_uv(q), producer_vertex_color(s.batches[entry], v))));
}

/// Tells `i` which point it is on, `p` as point `v` of point entry `entry` is in its space, placed by
/// `pl`: what `ISurface.pick` may read of it, the same for the camera as for light sampling.
public void point_input(inout SurfaceInput i, SceneRoot* s, uint entry, uint v, Point p, Placement pl)
{
    ProducerBatch b = s.batches[entry];
    i.on_point = true;
    i.point_center = p.center;
    i.object_to_render = pl.linear;
    i.vertex_user = b.vertex_user != nullptr ? uint3(b.vertex_user[v], 0, 0) : uint3(0);
    i.cluster = NO_CLUSTER;
    i.primitive = v;
    i.user_tag = s.producers[entry].user_tag;
}

/// What such a point emits there in nits, unexposed (`shown_emission`), whichever way a ray meets it.
public float3 point_emission<S : ISurfaces>(SceneRoot* s, uint entry, uint v, float2 q)
{
    uint material = strand_material(s.producers[entry]);
    if (material == MATERIAL_NONE)
        return float3(0.0);
    ProducerBatch b = s.batches[entry];
    SurfaceInput i = particle_input(s, material, point_uv(q), producer_vertex_color(b, v));
    Point p;
    Placement pl;
    if (picks_light(s.materials + material) && load_point(b, v, false, p)
        && producer_placement(s, s.producers[entry], false, s.origin_cell.xyz, float3(0.0), uint(s.origin_cell.w), pl))
    {
        i.instance = s.producer_base + entry;
        i.element = NO_ELEMENT;
        point_input(i, s, entry, v, p, pl);
        i.object_position = p.center;
        HitInput h = HitInput();
        finish_input(s, nullptr, float3(0.0), material, pl, false, unseen_context(), i, h);
        i = h.input;
    }
    return shown_emission<S>(i);
}

/// The light point `v` of point entry `entry` sends out, as light sampling weighs it, and in `area`
/// its sphere's render-space area: its front's light emission (`streamed_light_emission`) over that
/// area, as a surface's over its own, as `cluster_light` gives a cluster's. 0 for a point it does
/// not hold or its group hides.
public float3 point_light(SceneRoot* s, uint entry, uint v, out float area)
{
    area = 0.0;
    uint material = strand_material(s.producers[entry]);
    float3 center;
    float radius;
    if (material == MATERIAL_NONE || !render_point(s, entry, v, false, center, radius))
        return float3(0.0);
    area = 4.0 * PI * radius * radius;
    return streamed_light_emission(s.materials + material, producer_vertex_color(s.batches[entry], v)) * area;
}

// The material, unit render-space front-face normal, `coordinate_scale` and surface input of a
// triangle candidate of producer entry `entry` (`particle_input`), from its batch. False unless the entry holds
// particles or smoke.
bool particle_candidate(SceneRoot* s, uint entry, uint cluster_id, uint primitive, float2 bary, out uint material, out float3 normal, out float scale, out SurfaceInput i)
{
    material = MATERIAL_NONE;
    normal = float3(0.0);
    scale = 0.0;
    i = SurfaceInput();
    ProducerGpu p = s.producers[entry];
    ProducerBatch b = s.batches[entry];
    if ((p.opacity != PRODUCER_PARTICLE && p.opacity != PRODUCER_SMOKE) || cluster_id >= emitted_clusters(b))
        return false;
    ProducerClusterGpu k = b.clusters[cluster_id];
    material = producer_material(p, k);
    if (material == MATERIAL_NONE)
        return false;
    Placement pl;
    if (!producer_render_placement(s, p, pl))
        return false;
    Corners t = producer_triangle(b, k, primitive, false).corners;
    float3x3 unit = unit_linear(pl.linear);
    float3 e1 = mul(unit, t.position[1] - t.position[0]);
    float3 e2 = mul(unit, t.position[2] - t.position[0]);
    float size = unit_factor(max(abs(e1), abs(e2)));
    normal = unit_direction(cross(e1 * size, e2 * size)) * linear_mirror(pl.linear);
    scale = coordinate_scale(pl, max(abs(t.position[0]), max(abs(t.position[1]), abs(t.position[2]))));
    float3 w = float3(1.0 - bary.x - bary.y, bary.x, bary.y);
    float2 uv = w.x * t.attributes[0].uv[0] + w.y * t.attributes[1].uv[0] + w.z * t.attributes[2].uv[0];
    float4 color = w.x * t.attributes[0].color() + w.y * t.attributes[1].color() + w.z * t.attributes[2].color();
    i = particle_input(s, material, uv, color);
    i.uv[0].inward = (t.attributes[0].uv[0] + t.attributes[1].uv[0] + t.attributes[2].uv[0]) / 3.0 - uv;
    i.uv[1].inward = i.uv[0].inward;
    return true;
}

/// What a particle's material reads at `uv`, with no filter footprint, and vertex color stream
/// value `color`.
public SurfaceInput particle_input(SceneRoot* s, uint material, float2 uv, float4 color)
{
    SurfaceInput i = SurfaceInput();
    i.scene = s;
    i.material = material;
    i.vertex_color = color;
    i.uv[0].uv = uv;
    i.uv[0].tap = float2(-1.0);
    i.uv[1] = i.uv[0];
    return i;
}

/// What `smoke_look` takes of a smoke entry's triangle `primitive` of cluster `cluster_id` on PTLAS
/// instance `instance_index` at `bary`: `i`, and where the surface of its material picks what it
/// shows, all else there is to know of the hit there, seen along `d`.
public SurfaceInput smoke_input(SceneRoot* s, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 d, SurfaceInput i)
{
    TracedTriangle t;
    if (!may2(MAY2_PICKS) || (s.materials[i.material].flags & MATERIAL_PICKS) == 0 || !traced_triangle(s, instance_index, cluster_id, primitive, false, t))
        return i;
    SurfaceInput whole = emitter_input(s, t, primitive, bary, d, false);
    whole.uv = i.uv;
    whole.vertex_color = i.vertex_color;
    return whole;
}

/// A smoke particle's base color, emission in nits, opacity and Henyey-Greenstein anisotropy at
/// input `i` (`smoke_input`), as the standard surface reads them of the material its surface picks,
/// but for the opacity, its own's: the anisotropy is the material's subsurface scatter anisotropy,
/// the phase function's of the medium under its surface.
public void smoke_look<S : ISurfaces>(SurfaceInput i, out float3 albedo, out float3 emission, out float opacity, out float anisotropy)
{
    opacity = saturate(material_opacity(i));
    bool emits = material_emits(i.scene.materials + i.material);
    if (may2(MAY2_PICKS) && (i.scene.materials[i.material].flags & MATERIAL_PICKS) != 0)
        S.pick(i);
    MaterialGpu* m = i.scene.materials + i.material;
    // The base weight's and the anisotropy's texels, through one texture read.
    float scales[2] = { 1.0, 1.0 };
    if (material_more(m))
    {
        [loop]
        for (uint k = 0; k < 2; k++)
            scales[k] = material_texture(m, k == 0 ? TEXTURE_BASE_WEIGHT : TEXTURE_SUBSURFACE_ANISOTROPY, i.uv, float4(1.0)).x;
    }
    // A stream outside the material color's gamut, or a negative one, can make either negative,
    // which smoke can't take: its froxel words only add and its phase mean weighs by albedo.
    albedo = max(m.base_weight * scales[0] * surface_vertex(i, m, TEXTURE_BASE_WEIGHT).x * surface_color(i, m, TEXTURE_BASE_COLOR, m.base_color), 0.0);
    emission = emits ? max(surface_emission(i, m), 0.0) : float3(0.0);
    anisotropy = particle_anisotropy(m.subsurface_scatter_anisotropy * scales[1]);
}

/// A particle's Henyey-Greenstein anisotropy from its material's `g`, kept off $\pm 1$, where the
/// phase function is a delta (0/0 at its peak). OpenPBR allows the whole range, and a texture
/// factor can leave it.
public float particle_anisotropy(float g)
{
    return clamp(g, -0.99, 0.99);
}

/// The look of a triangle candidate of a smoke entry at its hit by a ray along `d`, with the
/// triangle's unit render-space normal and `coordinate_scale`; false for any other candidate.
public bool resolve_smoke<S : ISurfaces>(SceneRoot* s, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 d, out float3 albedo, out float3 emission, out float opacity, out float anisotropy, out float3 normal, out float scale)
{
    albedo = float3(0.0);
    emission = float3(0.0);
    opacity = 0.0;
    anisotropy = 0.0;
    normal = float3(0.0);
    scale = 0.0;
    uint entry;
    if (!hit_producer(s, instance_index, entry) || s.producers[entry].opacity != PRODUCER_SMOKE)
        return false;
    uint material;
    SurfaceInput i;
    if (!particle_candidate(s, entry, cluster_id, primitive, bary, material, normal, scale, i))
        return false;
    smoke_look<S>(smoke_input(s, instance_index, cluster_id, primitive, bary, d, i), albedo, emission, opacity, anisotropy);
    return true;
}

/// The render-space position last frame of the point a ray hit: the previous transform for
/// rigid content, the previous positions of producer batches that keep them, of skinned copies
/// and of the vertices kernels move in an edit. False where the hit does not resolve.
public bool hit_previous_position(SceneRoot* s, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, out float3 position)
{
    position = float3(0.0);
    Corners t = Corners();
    HitInput h;
    HitContext context = HitContext();
    if (!hit_input(s, nullptr, d, instance_index, cluster_id, primitive, bary, t, false, true, false, context, h))
        return false;
    position = h.input.position;
    return true;
}

/// The geometric normal (the triangle's front face, turned toward the ray where
/// `triangle_geometry` turns it) and the section material of a ray hit, without shading it. False where the hit does not resolve.
public bool hit_geometry(SceneRoot* s, float3 d, uint instance_index, uint cluster_id, uint primitive, float2 bary, float3 object_positions[3], out float3 normal, out uint material)
{
    normal = float3(0.0);
    material = MATERIAL_NONE;
    Corners t = Corners();
    t.position = object_positions;
    HitInput h;
    HitContext context = HitContext();
    if (!hit_input(s, nullptr, d, instance_index, cluster_id, primitive, bary, t, true, false, true, context, h))
        return false;
    normal = h.input.geometric_normal;
    material = h.section;
    return true;
}
