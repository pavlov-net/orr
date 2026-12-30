// The pixel probe: what one pixel of a view drew and why, read from the buffers the frame's
// raster, resolve and traversal wrote. `probe` runs one thread after the material resolve and
// writes a `ProbeGpu`; `lists` then finds the visible cluster in the raster's lists, which say
// which path drew it. The projected errors are the traversal's over the focus set, with the
// thresholds the frame's traversal ran with.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.packing;
import orr_pack.mesh;
import orr_scene.producer;
import orr_scene.gbuffer;
import orr_scene.material;
import orr_scene.tables;
import orr_scene.visibility;

// `ProbeGpu.flags`.
[Host] static const uint PROBE_GEOMETRY = 1;   // the pixel shows geometry
[Host] static const uint PROBE_PRODUCER = 2;   // a producer entry's cluster
[Host] static const uint PROBE_FOCUS = 4;      // the scene has a focus
[Host] static const uint PROBE_PLACED = 8;     // the copy has a placement at the first focus
[Host] static const uint PROBE_EDIT = 16;      // the copy's mesh is an edit
[Host] static const uint PROBE_DAG = 32;       // the mesh is a cluster DAG, not discrete levels
[Host] static const uint PROBE_FROM_GROUP = 64; // the cluster was simplified from a group
[Host] static const uint PROBE_FADING = 128;   // the copy fades between chain steps
[Host] static const uint PROBE_MERGED_STAGE = 256;  // the mesh has a merged stage
[Host] static const uint PROBE_MERGED_RASTER = 512; // the raster cut takes it: `takes_merged`
[Host] static const uint PROBE_RT_MERGED_STAGE = 1024; // the mesh of the slot's nearer step has a merged stage
[Host] static const uint PROBE_RAY = 4096;       // the view's camera ray found the cluster
[Host] static const uint PROBE_RT_LEVELS = 2048;  // the mesh of the slot's nearer step has discrete levels

// `ProbeGpu.lists`: the raster lists holding the visible cluster, first pass in the low bits
// and second pass shifted by PROBE_LIST_SECOND.
[Host] static const uint PROBE_LIST_OPAQUE = 1;
[Host] static const uint PROBE_LIST_ALPHA = 2;
[Host] static const uint PROBE_LIST_SOFTWARE = 4;
[Host] static const uint PROBE_LIST_SECOND = 8;

// `ProbeGpu.page_bits` for the cluster's page (low nibble) and its from group's (shifted by 4):
// the traversal read it, wanted it, and its request is among those the frame's feedback kept.
[Host] static const uint PROBE_PAGE_READ = 1;
[Host] static const uint PROBE_PAGE_WANTED = 2;
[Host] static const uint PROBE_PAGE_KEPT = 4;
[Host] static const uint PROBE_PAGE_STREAMS = 8;

// `ProbeTexture.flags`.
[Host] static const uint PROBE_TEXTURE_STREAMED = 1;  // it streams: `resident` and the cell hold
[Host] static const uint PROBE_TEXTURE_NEURAL = 2;    // a neural set stands in for it
[Host] static const uint PROBE_TEXTURE_OUTSIDE = 4;   // the slot reads no texture there
[Host] static const uint PROBE_TEXTURE_TILED = 8;     // the slot reads a tile of a tile set
[Host] static const uint PROBE_TEXTURE_RECORDED = 16; // the cell's raise this frame left a record

/// One texture slot the pixel's material binds, as the resolve's tap of it saw it.
struct ProbeTexture
{
    uint slot; ///< the material slot (TEXTURE_*)
    uint texture;        ///< heap index read; a tile set's tile
    uint flags;          ///< PROBE_TEXTURE_*
    uint size;           ///< mip 0: width | height << 16
    float2 uv;           ///< where it reads, in 0..1
    float wanted;        ///< the level the tap wants, the view's mip bias in it
    float resident;      ///< the finest mip resident over the cell
    uint tail_mip; ///< the stream's `tail_mip`: mips from it on stay resident
    uint cell;           ///< its feedback cell
    uint feedback;       ///< the cell's value: frame << 8 | 255 - the finest mip wanted
    uint _pad; ///< padding
}

/// What the probed pixel drew and why, as `probe` and `lists` write it.
struct ProbeGpu
{
    uint flags;              ///< PROBE_*
    uint visible;            ///< the visible cluster index
    uint triangle; ///< the triangle within the cluster
    uint copy;               ///< the slot of VisibleCluster.instance, COPY_FAR on a far step; a producer's entry
    uint64_t word;           ///< the visibility buffer word
    uint cluster;            ///< mesh cluster index, or a producer's cluster
    uint local; ///< the cluster's index in its page
    uint section_material;   ///< VisibleCluster.material
    uint material;           ///< the material of the side the pixel shows
    uint model; ///< the copy's model
    uint mesh; ///< the model's mesh
    uint element;            ///< VisibleCluster.element: the element placing the cluster, NO_ELEMENT for the mesh's own
    uint shape_mesh;         ///< the element's shape mesh, which holds the cluster; `mesh` without an element
    uint step;               ///< the chain step drawn
    uint section; ///< the copy's section the cluster shows
    uint cluster_flags; ///< the cluster's CLUSTER_* flags
    uint tri_count; ///< the cluster's triangles
    uint alpha_first; ///< its first alpha-tested triangle
    uint from_group; ///< `Cluster.from_group`
    uint mesh_page;          ///< the page holding the cluster
    uint cluster_id;         ///< its resident cluster id
    uint64_t page_address;   ///< where the page is resident this frame
    uint page_count; ///< the pages of the mesh holding the cluster
    uint pinned_pages; ///< pages resident from mount (`MeshGpu.pinned_pages`)
    uint level_count; ///< its discrete levels; 0 for a cluster DAG
    float self_error;        ///< m, mesh space
    float parent_error; ///< m, mesh space: the error of the group the cluster simplifies into
    float self_pixels;       ///< the largest over the foci, debug scale in
    float parent_pixels; ///< px: that error over the foci, likewise
    float merged_pixels;     ///< the merged stage's error over the model sphere, likewise
    float placement_scale; ///< the copy's placement scale at the first focus
    float debug_scale; ///< the copy's debug LOD scale on errors; 1 without one
    int debug_level;         ///< -1 none
    uint seen;               ///< a view drew the copy last frame
    float raster_threshold;  ///< px: the traversal's raster threshold
    float rt_cached;         ///< px: the cached cuts' threshold of the slot
    float rt_gathered;       ///< px: its gathered cut's
    uint from_page;          ///< the page of `from_group`
    uint64_t from_address;   ///< its resident address this frame, 0 absent
    float from_error;        ///< the from group's error, m
    float from_pixels;       ///< px: what its page's request carries
    uint page_bits;          ///< PROBE_PAGE_*, the cluster's page then the from page's
    float page_wanted_error; ///< px: the wanted error the traversal reported for the from page
    uint feedback_kept;      ///< CUT_FEEDBACK
    uint feedback_requests;  ///< CUT_REQUESTS
    uint slot_visibility;    ///< SLOT_*, in a view that draws the scene
    uint lists;              ///< PROBE_LIST_*
    InstanceGpu instance; ///< the copy's slot record
    SlotStateGpu state; ///< the copy's slot state
    SlotCutGpu cut; ///< the slot's cut, as the traversal chose it this frame
    uint model_cut;          ///< the model's merged cut this frame
    uint rt_cut_count; ///< the cached cuts of the nearer step's mesh
    uint fine_cuts; ///< its cached cuts that need streamed pages
    uint admitted;           ///< CUT_ADMITTED
    uint rt_lost;            ///< CUT_LOST
    float rt_cut_error;      ///< m, mesh space: the chosen cached cut's
    float rt_cut_pixels;     ///< px at the detail distance
    float held_cut_error;    ///< the cut the PTLAS instance holds
    uint page_entries;       ///< the first entry of the cluster's mesh in the mesh page table
    uint rt_step;            ///< the nearer chain step
    uint64_t rt_cut_blas; ///< the chosen cached cut's BLAS
    uint64_t held_blas; ///< the BLAS the PTLAS instance holds, 0 while null-written
    uint64_t far_cut_blas; ///< this frame's far cut's BLAS
    float merge_error;       ///< m, mesh space
    float model_pixels;      ///< px: the nearer step's model's bounding radius, the largest over the foci
    float merge_pixels;      ///< px: below it a copy traces its model's merged cut
    float gather_scale; ///< the traversal's scale from the cached cuts' threshold to the gathered cut's
    // The ray-tracing fields from `cut` on describe the slot's nearer step, as the traversal
    // does, and the far ones its farther step while it fades.
    uint rt_model;           ///< the nearer step's model
    uint held_step;          ///< the step its PTLAS instance holds
    uint far_step; ///< the farther chain step
    uint far_model; ///< its model
    uint far_cut_count; ///< the cached cuts of its mesh
    uint far_held_cut;       ///< the cut its far run holds
    float far_cut_error;     ///< m, mesh space: this frame's far cut's
    float far_cut_pixels;    ///< px at `far_distance`
    float far_held_error; ///< m, mesh space: the error of the cut its far run holds
    float far_distance;      ///< the far model's bounds' detail distance from the focus set (`focus_distances`)
    uint far_run_count;      ///< the instances its far run traces; 0: none held
    uint far_run_start;      ///< its far run's first pool instance and size class
    uint far_run_model;      ///< the model its far run was written with
    uint _pad1;              ///< padding
    // The G-buffer.
    uint4 a; ///< G-buffer word `a`
    uint4 x; ///< G-buffer word `x`, 0 without GBUFFER_EXTENDED
    uint4 y; ///< G-buffer word `y`, 0 without GBUFFER_LAYERS
    uint2 b; ///< G-buffer word `b`
    float depth; ///< the depth buffer's value
    float distance;          ///< m along the pixel ray
    float4 relative;         ///< the hit, eye-relative render space
    float4 placement[3];     ///< rows [L | t] of the drawn placement, t eye-relative
    float4 base_color;       ///< w: specular roughness
    float4 specular_color;   ///< w: specular weight
    float4 emission;         ///< w: metalness
    float4 normal;           ///< w: specular IOR
    float4 geometric_normal; ///< w: diffuse roughness
    float4 layers;           ///< coat, fuzz, subsurface weights, specular anisotropy
    float4 transmission;     ///< the material's transmission weight, geometry opacity, alpha cutoff, raster error (m)
    uint gbuffer_flags; ///< the G-buffer's GBUFFER_* flags
    uint material_flags; ///< the material's MATERIAL_* flags
    uint texture_count; ///< the entries of `textures`
    uint texture_raises;     ///< the frame's feedback raises so far
    uint texture_capacity; ///< the feedback records a frame keeps
    uint texture_first; ///< the first raise that leaves a record
    uint frame; ///< the view's frame index, which its feedback cells hold
    float built_error;       ///< m, mesh space: the largest self error of the built cut it traces
    ProbeTexture textures[TEXTURE_SLOTS]; ///< the texture slots the material binds, the first `texture_count`
}

struct ProbeRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    RasterGpu* raster;
    ProbeGpu* out;
    uint pixel_x;
    uint pixel_y;
    float raster_pixels;
    float rt_pixels;
    float culled_scale;
    float gather_scale;
    float merge_pixels;
    uint _pad;
}
extern struct Drawn : IDrawn = NoDrawn;

ORR_ROOT(ProbeRoot);

bool has_focus()
{
    return root.scene.focus_count != 0;
}

// `error` (m, mesh space) over `sphere` of copy `copy` (record `inst`), placed as its cluster
// `cl` with `posed`, else unposed, in pixels: the traversal's `focus_error`, the largest over
// the foci.
float focus_error(uint copy, InstanceGpu inst, Cluster cl, uint element, bool posed, float4 sphere, float error)
{
    SceneRoot* s = root.scene;
    if (!has_focus())
        return error > 0.0 ? asfloat(0x7f800000u) : 0.0;
    float e = 0.0;
    for (uint k = 0; k < s.focus_count; k++)
    {
        Placement placed;
        if (!focus_placement(s, s.groups + inst.group, inst.group_index, k, placed))
            continue;
        Placement p = placed;
        if (posed && !cluster_placement(s, copy, inst, cl, element, placed, false, p))
            continue;
        e = max(e, focus_pixels(p, sphere, error, s.foci[k].offset.w));
    }
    return e;
}

uint page_bits(CutGpu* cut, uint entry, bool streams)
{
    uint bit = 1u << (entry % 32);
    uint b = streams ? PROBE_PAGE_STREAMS : 0;
    if (!streams)
        return b;
    if ((cut.touched[entry / 32] & bit) != 0)
        b |= PROBE_PAGE_READ;
    if ((cut.wanted[entry / 32] & bit) != 0)
        b |= PROBE_PAGE_WANTED;
    return b;
}

void probe_cluster(SceneRoot* s, inout ProbeGpu o, VisibleCluster vc)
{
    InstanceGpu inst = visible_record(s, vc);
    uint slot = copy_slot(vc.instance);
    o.instance = slot_record(s, slot);
    o.state = s.slot_state[slot];
    o.held_blas = s.slot_ptlas[slot].blas;
    o.step = copy_step(s, vc.instance);
    if (copy_fading(s, vc.instance))
        o.flags |= PROBE_FADING;
    ModelGpu* model = s.models + inst.model;
    MeshGpu* own = s.meshes + model.mesh;
    ClusterMesh cm = cluster_mesh(s, model, vc.element);
    MeshGpu* mesh = cm.mesh;
    o.model = inst.model;
    o.mesh = model.mesh;
    o.element = vc.element;
    o.shape_mesh = vc.element != NO_ELEMENT ? mesh_element(s, own, vc.element).mesh : model.mesh;
    o.page_count = mesh.page_count;
    o.pinned_pages = mesh.pinned_pages;
    o.level_count = own.level_count;
    o.merge_error = own.merge_error;
    bool staged = mesh_has_merged_stage(own);
    if (staged)
        o.flags |= PROBE_MERGED_STAGE;
    if (own.edit != nullptr)
        o.flags |= PROBE_EDIT;
    if (own.level_count == 0)
        o.flags |= PROBE_DAG;
    Cluster cl = load_cluster(vc.page, vc.local);
    o.section = cm.section(cl.section);
    o.cluster_flags = cl.flags;
    o.tri_count = cl.tri_count;
    o.alpha_first = cl.alpha_first;
    o.from_group = cl.from_group;
    o.self_error = cl.self_error;
    o.parent_error = cl.parent_error;
    o.mesh_page = cluster_page(mesh, vc.cluster);
    o.page_address = mesh_page(s, mesh, o.mesh_page);
    o.cluster_id = vc.id;

    // The thresholds as the traversal's `slot_lod` takes them.
    uint d = own.edit != nullptr ? 0 : inst.debug_lod;
    o.debug_level = (d & DEBUG_LOD_LEVEL) != 0 ? int(d & 0xff) : -1;
    o.debug_scale = (d & DEBUG_LOD_LEVEL) == 0 && d != 0 ? 1.0 / unpack_half(d) : 1.0;
    SlotStateGpu st = o.state;
    o.seen = st.last_visible_frame + 1 >= s.frame_index && st.last_visible_frame != 0 ? 1 : 0;
    o.raster_threshold = root.raster_pixels;
    o.rt_cached = root.rt_pixels * (o.seen != 0 ? 1.0 : root.culled_scale);
    o.rt_gathered = o.rt_cached * root.gather_scale;
    o.gather_scale = root.gather_scale;
    o.merge_pixels = root.merge_pixels;

    Placement placed;
    GroupGpu* g = s.groups + inst.group;
    if (has_focus())
        o.flags |= PROBE_FOCUS;
    Placement p = Placement();
    // Every chain step of a copy takes its transform.
    bool at_focus = focus_placement(s, g, inst.group_index, 0, placed);
    if (at_focus && cluster_placement(s, vc.instance, inst, cl, vc.element, placed, false, p))
    {
        o.flags |= PROBE_PLACED;
        o.placement_scale = p.scale;
        o.self_pixels = focus_error(vc.instance, inst, cl, vc.element, true, cl.self_sphere, cl.self_error * o.debug_scale);
        o.parent_pixels = focus_error(vc.instance, inst, cl, vc.element, true, cl.parent_sphere, cl.parent_error * o.debug_scale);
        float4 sphere = model_sphere(model);
        o.merged_pixels = focus_error(vc.instance, inst, cl, vc.element, false, sphere, own.merge_error * o.debug_scale);
        if (staged && o.debug_level < 0 && o.merged_pixels <= o.raster_threshold)
            o.flags |= PROBE_MERGED_RASTER;
    }

    CutGpu* cut = s.cut;
    bool streams = mesh.pinned_pages != mesh.page_count;
    o.page_entries = mesh.pages;
    o.page_bits = page_bits(cut, mesh.pages + o.mesh_page, streams && o.mesh_page >= mesh.pinned_pages);
    o.from_page = 0xffffffff;
    if (mesh.level_count == 0 && cl.from_group != CLUSTER_SOURCE && mesh.groups != nullptr)
    {
        o.flags |= PROBE_FROM_GROUP;
        Group from = ((Group*)mesh.groups)[cl.from_group];
        o.from_page = from.page;
        o.from_address = mesh_page(s, mesh, from.page);
        o.from_error = from.error;
        if ((o.flags & PROBE_PLACED) != 0)
            o.from_pixels = focus_error(vc.instance, inst, cl, vc.element, true, from.simplified, from.error * o.debug_scale);
        uint entry = mesh.pages + from.page;
        o.page_bits |= page_bits(cut, entry, streams && from.page >= mesh.pinned_pages) << 4;
        o.page_wanted_error = asfloat(cut.wanted_errors[entry]);
    }
    o.admitted = cut.counters[CUT_ADMITTED];
    o.rt_lost = cut.counters[CUT_LOST];

    // The ray-tracing side: this frame's choice for the slot's nearer step and what its PTLAS
    // instance holds, and while it fades its farther step's.
    InstanceGpu base = o.instance;
    uint near = chain_near(st);
    InstanceGpu rt = traced_step_record(s, base, near);
    ModelGpu* rt_model = s.models + rt.model;
    MeshGpu* rt_mesh = s.meshes + rt_model.mesh;
    o.rt_step = near;
    o.rt_model = rt.model;
    if (mesh_has_merged_stage(rt_mesh))
        o.flags |= PROBE_RT_MERGED_STAGE;
    if (rt_mesh.level_count > 0)
        o.flags |= PROBE_RT_LEVELS;
    o.cut = *slot_cut(s, slot);
    o.built_error = asfloat(s.cut.slots[o.cut.owner].rt_error);
    // For the reader, the slot that holds it.
    o.cut.owner = placed_slot(s, o.cut.owner);
    o.model_cut = cut.model_cut[rt.model];
    o.rt_cut_count = rt_mesh.rt_cut_count;
    o.fine_cuts = rt_mesh.fine_cuts;
    o.model_pixels = asfloat(0x7f800000u);
    if (at_focus && has_focus())
    {
        float4 sphere = model_sphere(rt_model);
        float distance = max(focus_distances(s, place(placed, sphere.xyz), sphere.w * placed.scale).y, FOCUS_NEAR);
        o.model_pixels = sphere.w * placed.scale * s.focus_pixels / distance;
    }
    if (rt_mesh.rt_cut_count > 0 && o.cut.rt_cut != RT_CUT_BUILT)
    {
        RtCutGpu c = rt_mesh.rt_cuts[o.cut.rt_cut];
        o.rt_cut_error = c.error;
        o.rt_cut_blas = c.blas;
        if (has_focus())
            o.rt_cut_pixels = c.error * o.cut.rt_scale / max(o.cut.rt_detail, 1e-3) * s.focus_pixels;
    }
    // An instance whose update waits (`rt_age`) can hold a step or a model the copy has since
    // left.
    o.held_step = (st.rt_flags >> RT_STEP_SHIFT) & CHAIN_STEP_MASK;
    if ((st.rt_flags & RT_WRITTEN) != 0 && st.rt_lod != RT_CUT_BUILT)
        o.held_cut_error = s.meshes[s.models[st.rt_model].mesh].rt_cuts[st.rt_lod].error;
    if (st.fade != 0)
    {
        o.far_step = chain_far(st);
        InstanceGpu far = traced_step_record(s, base, o.far_step);
        ModelGpu* far_model = s.models + far.model;
        MeshGpu* far_mesh = s.meshes + far_model.mesh;
        o.far_model = far.model;
        o.far_cut_count = far_mesh.rt_cut_count;
        HeldRun run = held_run(s, st, RUN_FAR);
        o.far_held_cut = run_cut(run);
        o.far_run_count = run.count;
        o.far_run_start = run.start;
        o.far_run_model = run.model;
        if (at_focus && has_focus())
        {
            float4 sphere = model_sphere(far_model);
            o.far_distance = focus_distances(s, place(placed, sphere.xyz), sphere.w * placed.scale).y;
        }
        if (far_mesh.rt_cut_count > 0)
        {
            RtCutGpu c = far_mesh.rt_cuts[o.cut.far_cut];
            o.far_cut_error = c.error;
            o.far_cut_blas = c.blas;
            if (has_focus())
                o.far_cut_pixels = c.error * o.cut.rt_scale / max(o.far_distance, 1e-3) * s.focus_pixels;
        }
        if (run.count != 0)
            o.far_held_error = s.meshes[s.models[run.model].mesh].rt_cuts[o.far_held_cut].error;
    }
}

// The resolve's tap of slot `slot` of `m` over footprints `uv`, as `material_texture` reads it.
// A streamed texture's tap also gives `probe` the frame's feedback figures.
ProbeTexture probe_texture(MaterialGpu* m, uint slot, UvFootprint uv[2], inout ProbeGpu probe)
{
    ProbeTexture o = ProbeTexture();
    o.slot = slot;
    TextureIndex t = m.textures[slot];
    UvFootprint f = material_footprint(m, slot, material_uv_set(m, slot) == 1 ? uv[1] : uv[0]);
    TextureSamplerGpu smp = m.samplers[slot];
    if ((smp.modes & TEXTURE_TILED) != 0)
        o.flags |= PROBE_TEXTURE_TILED;
    if (!material_reads(m, slot, smp.modes, t, f))
    {
        o.flags |= PROBE_TEXTURE_OUTSIDE;
        o.texture = t.index;
        return o;
    }
    o.texture = t.index;
    uint width;
    uint height;
    t.get<Texture2D<float4>>().GetDimensions(width, height);
    o.size = width | (height << 16);
    float2 place = texture_place(f.uv, smp.modes);
    o.uv = place;
    o.wanted = texture_wanted_lod(smp.modes, f, float2(width, height));
    TextureStreamEntry entry = texture_stream(m.texture_streams, t);
    TextureStreamGpu* stream = entry.record;
    if (stream != nullptr && stream.neural != nullptr)
        o.flags |= PROBE_TEXTURE_NEURAL;
    if (entry.cells == 0)
        return o;
    o.flags |= PROBE_TEXTURE_STREAMED;
    o.tail_mip = stream.tail_mip;
    o.resident = texture_stream_clamp(entry, place, smp.modes, 0, o.wanted);
    uint2 cells = unpacked_halves(entry.cells);
    uint2 cell = min(uint2(place * float2(cells)), cells - 1);
    o.cell = stream.first_cell + cell.y * cells.x + cell.x;
    TextureFeedbackGpu* fb = stream.feedback;
    o.feedback = fb.cells[o.cell];
    uint raises = fb.counts[fb.slot];
    probe.texture_raises = raises;
    probe.texture_capacity = fb.capacity;
    probe.texture_first = fb.first;
    uint kept = raises > fb.first ? min(raises - fb.first, fb.capacity) : 0;
    for (uint i = 0; i < kept; i++)
    {
        uint2 r = fb.records[i];
        if (r.x == o.cell && r.y == o.feedback)
            o.flags |= PROBE_TEXTURE_RECORDED;
    }
    return o;
}

[shader("compute")]
[numthreads(1, 1, 1)]
void probe(uint3 id: SV_DispatchThreadID)
{
    SceneRoot* s = root.scene;
    ViewConstants* v = root.view;
    RasterGpu* r = root.raster;
    ProbeGpu o = ProbeGpu();
    uint2 pixel = uint2(root.pixel_x, root.pixel_y);
    o.frame = v.frame_index;
    uint index = pixel.y * r.gbuffer.extent.x + pixel.x;
    uint64_t w = all(pixel < r.gbuffer.extent) ? r.gbuffer.visibility[index] : 0;
    o.word = w;
    if (w == 0)
    {
        *root.out = o;
        return;
    }
    o.flags |= PROBE_GEOMETRY;
    o.visible = visibility_cluster(r.gbuffer, index, w);
    o.triangle = visibility_triangle(w);
    VisibleCluster vc = load_visible(s, r.gbuffer, o.visible);
    o.copy = vc.instance;
    o.cluster = vc.cluster;
    o.local = vc.local;
    o.section_material = vc.material;
    uint entry;
    if (visible_producer(s, vc, entry))
    {
        // Its entry, not its index past `producer_base`, which moves as the PTLAS grows.
        o.flags |= PROBE_PRODUCER;
        o.copy = entry;
    }
    else
    {
        if (r.gbuffer.traced == 0)
            o.slot_visibility = r.slot_visibility[copy_slot(vc.instance)];
        probe_cluster(s, o, vc);
    }

    if (visible_traced(vc))
        o.flags |= PROBE_RAY;
    PrimaryHit hit = primary_hit<Drawn>(s, v, vc, o.triangle, float2(pixel) + 0.5);
    o.material = hit.input.material;
    o.distance = hit.distance;
    o.relative = float4(hit.relative, 0.0);
    Placement pl = hit.placement;
    for (uint k = 0; k < 3; k++)
        o.placement[k] = float4(pl.linear[k], pl.translation[k]);
    o.depth = r.depth[index];
    MaterialGpu* m = s.materials + hit.input.material;
    o.material_flags = m.flags;

    GBufferWords words = gbuffer_words(r.gbuffer, pixel);
    o.a = words.a;
    o.b = words.b;
    o.x = words.x;
    o.y = words.y;
    GSurface g = decode_gsurface(words);
    BsdfParams p = g.bsdf;
    o.gbuffer_flags = g.flags;
    o.base_color = float4(p.base_color, p.specular_roughness);
    o.specular_color = float4(p.specular_color, p.specular_weight);
    o.emission = float4(p.emission, p.metalness);
    o.normal = float4(g.normal, p.specular_ior);
    o.geometric_normal = float4(g.geometric_normal, p.diffuse_roughness);
    o.layers = float4(p.coat_weight, p.fuzz_weight, p.subsurface_weight, p.specular_anisotropy);
    o.transmission = float4(m.transmission_weight, m.geometry_opacity, m.alpha_cutoff, g.raster_error);

    for (uint slot = 0; slot < TEXTURE_SLOTS; slot++)
    {
        if (m.textures[slot].index == IMAGE_NONE || (slot > TEXTURE_TRANSMISSION && slot < TEXTURE_DISPLACEMENT_U && !material_more(m)))
            continue;
        o.textures[o.texture_count] = probe_texture(m, slot, hit.input.uv, o);
        o.texture_count++;
    }
    *root.out = o;
}

// What the frame's feedback, written after its last view, kept of the probed cluster's requests.
[shader("compute")]
[numthreads(1, 1, 1)]
void requests(uint3 id: SV_DispatchThreadID)
{
    CutGpu* cut = root.scene.cut;
    ProbeGpu* o = root.out;
    if ((o.flags & (PROBE_GEOMETRY | PROBE_PRODUCER)) != PROBE_GEOMETRY)
        return;
    o.feedback_requests = cut.counters[CUT_REQUESTS];
    o.feedback_kept = cut.counters[CUT_FEEDBACK];
    uint bits = 0;
    for (uint i = 0; i < o.feedback_kept; i++)
    {
        uint entry = cut.feedback[i].entry;
        if (entry == o.page_entries + o.mesh_page)
            bits |= PROBE_PAGE_KEPT;
        if ((o.flags & PROBE_FROM_GROUP) != 0 && entry == o.page_entries + o.from_page)
            bits |= PROBE_PAGE_KEPT << 4;
    }
    o.page_bits |= bits;
}

// One thread per entry of the longest raster list: marks the lists holding the probed cluster.
[shader("compute")]
[numthreads(64, 1, 1)]
void lists(uint3 group: SV_GroupID, uint thread: SV_GroupThreadID)
{
    RasterGpu* r = root.raster;
    ProbeGpu* o = root.out;
    if ((o.flags & PROBE_GEOMETRY) == 0)
        return;
    uint i = grid_index(group) * 64 + thread;
    uint visible = o.visible;
    uint bits = 0;
    if (i < min(r.counts[COUNT_OPAQUE], r.visible_capacity) && r.opaque[i] == visible)
        bits |= PROBE_LIST_OPAQUE << (i >= r.counts[COUNT_OPAQUE_BASE] ? 3 : 0);
    if (i < min(r.counts[COUNT_ALPHA], r.visible_capacity) && r.alpha[i] == visible)
        bits |= PROBE_LIST_ALPHA << (i >= r.counts[COUNT_ALPHA_BASE] ? 3 : 0);
    if (i < min(r.counts[COUNT_SOFTWARE], r.visible_capacity) && r.software[i] == visible)
        bits |= PROBE_LIST_SOFTWARE << (i >= r.counts[COUNT_SOFTWARE_BASE] ? 3 : 0);
    if (bits != 0)
        InterlockedOr(o.lists, bits);
}
