/// The surface link point. A consumer surface is a type implementing `ISurface`, linked
/// at build time into every kernel that shades hits: the material resolve for primary hits and
/// ray hit shading for every other. `StandardSurface` shades from `MaterialGpu` and serves
/// surface id 0, every id nothing links and every hit a linked surface leaves to it.
///
/// A hit's context says how the camera sees it (`HitContext.kind`). A primary hit is the surface
/// a pixel shows. A hit the camera sees through smooth interfaces, in a mirror or under clear
/// water, lands on screen pixels too: it shades as finely as a primary one, with the same slots,
/// the view's mip bias and its ray cone's footprint (`camera_sees`). Its emission reads with that
/// footprint too, but where light sampling weighs its light against a sample of the emitter's
/// point (`HitContext.weighed`, `filtered_emission`), which reads the point. Every other hit only
/// lights what the camera sees, and a surface may shade it more coarsely.
module surface;

import orr_shaders.abi;
import orr_color.primaries;
import orr_shaders.math;
import orr_pack.normal_map;
__exported import orr_scene.gbuffer;
__exported import orr_scene.material;
__exported import orr_scene.tables;
__exported import orr_scene.view;
import orr_scene.scene_may;

/// `HitContext.kind`.
public static const uint HIT_PRIMARY = 0;   // the material resolve's and a camera ray's, its layers' among them
public static const uint HIT_SECONDARY = 1; ///< every other ray hit
/// A hit of a view path's ray past its camera ray that the camera sees through the smooth
/// reflections and refractions before it (`seen_kind`).
public static const uint HIT_THROUGH = 2;

/// Whether the camera sees a hit of kind `kind`, directly or through smooth interfaces: it lands on
/// screen pixels, so it shades as a primary hit does.
public bool camera_sees(uint kind)
{
    return kind != HIT_SECONDARY;
}

/// Whether a hit of context `c` reads its emission with its footprint: where the camera sees it,
/// but where light sampling weighs its light, whose sample reads an emitter's point, it reads the
/// point too, so both techniques take the same light.
bool filtered_emission(HitContext c)
{
    return camera_sees(c.kind) && !c.weighed;
}

/// `HitContext.mips`, which mips the hit's textures read: its footprint's.
public static const uint MIPS_FOOTPRINT = 0;
/// Those of a 64th of its footprint, where they are resident, while the hit asks texture streaming
/// for its footprint's.
public static const uint MIPS_FINER = 1;
/// The finest that are resident, while the hit asks texture streaming for its footprint's.
public static const uint MIPS_RESIDENT = 2;
/// The finest, which the hit asks texture streaming for.
public static const uint MIPS_FINEST = 3;

// What scales a hit's footprint for MIPS_FINER, 6 mips: a power of two, so that it divides out
// again. A normal map of glossy gold keeps its reflections' contrast there as at mip 0, for less
// time, and loses some at 4 mips.
static const float BOUNCE_SCALE = 1.0 / 64.0;
// The same for MIPS_RESIDENT: a footprint a million texels wide becomes one.
static const float RESIDENT_SCALE = 1.0 / 1048576.0;

/// What the texture footprint of a hit of context `c` in view `v` is scaled by: the view's mip bias
/// at hits the camera sees, and what `HitContext.mips` asks for.
public float footprint_bias(HitContext c, ViewConstants* v)
{
    if (c.mips != MIPS_FOOTPRINT)
        return c.mips == MIPS_FINEST ? 0.0 : c.mips == MIPS_FINER ? BOUNCE_SCALE : RESIDENT_SCALE;
    return camera_sees(c.kind) && v != nullptr ? exp2(v.mip_bias) : 1.0;
}

/// Whether a hit of context `c` takes its pixel's footprint (`pixel_steps`): a camera ray's hit
/// in view `v`.
public bool takes_pixel(HitContext c, ViewConstants* v)
{
    return c.kind == HIT_PRIMARY && v != nullptr;
}

/// The footprint of view `v`'s camera ray at its hit along `d`, where its cone is `width` m wide:
/// one pixel along each of the image's axes, `x` and `y`, at the hit's depth along the view axis,
/// as the raster's neighboring rays give it, before they are carried onto the surface. The cone's
/// one-pixel spread is the center pixel's, so off the view axis, at angle $a$, the cone overstates
/// the pixel by $1/\cos(a)$ across the ray and $1/\cos(a)^2$ away from the view's center, which in
/// a wide view reads a coarser mip.
public void pixel_steps(ViewConstants* v, float3 d, float width, out float3 x, out float3 y)
{
    float3x4 r = v.view_from_world_rotation;
    float pixel = width * max(-dot(d, r[2].xyz), 0.0);
    x = r[0].xyz * pixel;
    y = r[1].xyz * pixel;
}

/// What a linked surface knows of the hit it shades: how it is seen, the ray cone there and the
/// hit's geometry.
public struct HitContext
{
    uint kind;          ///< HIT_*: how the camera sees the hit
    uint depth;         ///< path depth, 0 at primary hits
    float cone_width;   ///< m: the ray cone's width at the hit
    float cone_spread;  ///< rad: the ray cone's spread angle
    float2 tap;         ///< the hit's `UvFootprint.tap`: negative x for hardware filtering
    float chance;       ///< a uniform number for `ISurface.pick` alone, from 0 to 1; negative where every look at the point has to pick alike
    bool feedback;      ///< the hit reports the texture levels it reads (`FeedbackSurface`, `CoverageFeedback`)
    /// HIT_THROUGH's: the light the hit emits is weighed against light sampling's, as the hit of a
    /// ray drawn from a lobe that light sampling serves too (`filtered_emission`).
    bool weighed;
    uint mips;          ///< MIPS_*: which mips the hit's textures read
}

/// The context of a hit that no camera sees, with no footprint: what light sampling reads of a point.
public HitContext unseen_context()
{
    HitContext c = HitContext();
    c.kind = HIT_SECONDARY;
    c.tap = float2(-1.0);
    c.chance = -1.0;
    return c;
}

/// The tangent frames a hit has to offer, one for each uv set a material's may follow.
public struct HitFrames
{
    float4 mesh;          ///< the mesh's own tangent, as `SurfaceInput.tangent`
    float4 uv0;           ///< the tangent along uv set 0
    float4 uv1;           ///< the tangent along uv set 1
    float3 mesh_normal;   ///< `SurfaceInput.frame_normal` of the frame of `mesh`
    uint mesh_sets;       ///< bit s: a frame that follows set s (`MaterialGpu.tangent_set`) is the mesh's

    /// The frame that follows `set` where the vertex normal is `n`.
    void following(uint set, float3 n, out float3 normal, out float4 tangent)
    {
        bool own = ((mesh_sets >> set) & 1) != 0;
        normal = own ? mesh_normal : n;
        tangent = own ? mesh : set == 1 ? uv1 : uv0;
    }
}

/// The frames of a hit whose tangent is `tangent` at normal `n` whatever uv set a material follows.
public HitFrames one_frame(float3 n, float4 tangent)
{
    HitFrames f = {};
    f.mesh = tangent;
    f.mesh_normal = n;
    f.mesh_sets = 7;
    return f;
}

/// Everything a surface knows about its hit. Directions and normals are unit vectors in
/// render space unless named object.
public struct SurfaceInput
{
    HitContext context;        ///< what the hit is shaded for
    uint instance;           ///< instance slot or producer entry
    uint cluster;            ///< mesh cluster index; NO_CLUSTER on a drawn triangle and a point
    uint part;                 ///< the mesh part
    uint element;            ///< the element of the copy's mesh that places the cluster, whose `cluster` is then its shape mesh's; NO_ELEMENT for others
    uint primitive;          ///< triangle in the cluster; of a point entry, the point
    float2 barycentrics;     ///< weights of corners 1 and 2
    float4 vertex_color;     ///< the mesh's color stream here; 1 without one, or where no material or linked surface reads one
    uint user_tag;           ///< the copy's or entry's
    uint cluster_user;       ///< producer cluster word; 0 on cooked clusters
    uint3 vertex_user;       ///< producer vertex words per corner; 0 on cooked clusters
    uint material;             ///< its MaterialId
    uint surface;            ///< linked surface id; 0 = StandardSurface
    UvFootprint uv[2];       ///< per uv set; producer and patch geometry give both its one uv, but for a subdivision copy holding uv set 1
    float3 geometric_normal; ///< the triangle's, turned toward the ray on a back face but for a dielectric's
    float3 normal;           ///< interpolated vertex normal, unit
    float3 frame_normal;     ///< `normal` before normalizing, not always unit
    float4 tangent;          ///< xyz as interpolated, not always unit; w bitangent sign
    float3 coat_frame_normal; ///< `frame_normal` of the frame the coat follows
    float4 coat_tangent;     ///< `tangent` of the frame the coat follows
    HitFrames frames;        ///< of a material that may pick others, what `show` takes theirs from
    float3 object_position;    ///< object space
    float3 object_normal;      ///< object space, unit
    float3x3 object_to_render; ///< the instance's linear transform
    float3 position;         ///< render space
    int3 cell;               ///< world position as cell and offset in the cell
    float3 offset;             ///< m, with `cell`
    float3 view_direction;   ///< from the eye toward the hit
    float3 point_center;     ///< with `on_point`, the point's center in object space, where `pick` is asked
    float3 strand;           ///< on a strand, along it from its root to its tip, as long as its radius here, m; zero elsewhere
    /// The origin of the ray and the distance along it, of a ray tracing pipeline's candidate
    /// whose coverage reads them (COVERAGE_RAY); zero elsewhere.
    float3 ray_origin;
    float ray_distance;      ///< with `ray_origin`
    SceneRoot* scene;        ///< the scene
    ViewConstants* view;     ///< the view; null where light sampling asks
    uint64_t data;           ///< the material's consumer data, else the scene's
    /// Last: Apple's Metal compiler (macOS 27.2) fails to lower the three-byte copy it makes of
    /// the padding after these between the float3s, which kills the compiler service.
    bool back_face;          // the ray met the triangle's back
    bool swapped;            ///< `material` is the section material's back
    bool on_point;           ///< the hit is on point `primitive` of a point entry

    /// Has the hit show material `id`, in the frames its maps follow (`ISurface.pick`).
    [mutating]
    void show(uint id)
    {
        material = id;
        follow(scene.materials + id);
    }

    /// Takes the frames that the maps of `m` follow from `frames`.
    [mutating]
    void follow(MaterialGpu* m)
    {
        frames.following(m.tangent_set, normal, frame_normal, tangent);
        frames.following(m.coat_tangent_set, normal, coat_frame_normal, coat_tangent);
    }

    /// Gives the hit the one frame of normal `n` and tangent `t`, whatever uv set a material follows.
    [mutating]
    void set_frame(float3 n, float4 t)
    {
        frame_normal = n;
        tangent = t;
        coat_frame_normal = n;
        coat_tangent = t;
        frames = one_frame(n, t);
    }
}

/// The world cell and the offset in it of the point `relative` from `cell` + `offset`.
public void world_cell(int3 cell, float3 offset, float3 relative, uint cell_log2, out int3 out_cell, out float3 out_offset)
{
    float size = float(1u << cell_log2);
    float3 o = offset + relative;
    float3 cells = floor(o / size);
    out_cell = cell + int3(cells);
    out_offset = o - cells * size;
}

/// What a coverage reads of its candidate's input beside the scene, the view, the ray's direction
/// and context, the material, its surface id and data, the copy's slot or the producer's entry
/// (`instance`), its `user_tag`, the triangle and the barycentrics, which every candidate has.
public static const uint COVERAGE_UV = 1 << 0;       // the uv sets, at no footprint
public static const uint COVERAGE_COLOR = 1 << 1;    ///< the vertex color
public static const uint COVERAGE_PLACE = 1 << 2;    ///< the object and render positions, the world cell and `object_to_render`
public static const uint COVERAGE_FACE = 1 << 3;     ///< `back_face`
public static const uint COVERAGE_RAY = 1 << 4;      ///< the ray's origin and the distance to the candidate
public static const uint COVERAGE_WHOLE = 0xffffffffu; ///< all of the hit's input

/// The plain part of a shaded surface: a diffuse base under a specular layer, on its shading
/// frame. What a linked type gives of a hit it shades and may change of one the standard surface
/// shades; each further lobe is a method of its own (`ISurface`).
public struct PlainSurface
{
    float3 base_color;       ///< $\mathit{base\_weight} \times \mathit{base\_color}$
    float metalness;          ///< as `BsdfParams.metalness`
    float3 specular_color;    ///< as `BsdfParams.specular_color`
    float specular_weight;    ///< as `BsdfParams.specular_weight`
    float specular_roughness; ///< as `BsdfParams.specular_roughness`
    float specular_ior;       ///< as `BsdfParams.specular_ior`
    float diffuse_roughness;  ///< as `BsdfParams.diffuse_roughness`
    float3 normal;           ///< unit shading normal, toward the viewer's side
    float3 geometric_normal; ///< unit, on the shading normal's side
    float4 own;              ///< the type's own, from its `surface`, `pick` or `adjust` to its lobe methods at the hit
}

/// The parameters of each further lobe, as `BsdfParams` documents them.
public struct TransmissionLobe
{
    float weight; ///< as `BsdfParams.transmission_weight`
    float3 color; ///< as `BsdfParams.transmission_color`
}

/// The subsurface lobe's parameters.
public struct SubsurfaceLobe
{
    float weight;            ///< as `BsdfParams.subsurface_weight`
    float3 color;            ///< as `BsdfParams.subsurface_color`
    float anisotropy;        ///< as `BsdfParams.subsurface_anisotropy`
    float3 radius;           ///< m
}

/// The coat lobe's parameters.
public struct CoatLobe
{
    float weight;            ///< as `BsdfParams.coat_weight`
    float3 color;            ///< as `BsdfParams.coat_color`
    float roughness;         ///< as `BsdfParams.coat_roughness`
    float ior;               ///< as `BsdfParams.coat_ior`
    float darkening;         ///< as `BsdfParams.coat_darkening`
    float anisotropy;        ///< as `BsdfParams.coat_anisotropy`
    float tangent_angle;     ///< rad
    float3 normal;           ///< unit
}

/// The fuzz lobe's parameters.
public struct FuzzLobe
{
    float weight;    ///< as `BsdfParams.fuzz_weight`
    float3 color;    ///< as `BsdfParams.fuzz_color`
    float roughness; ///< as `BsdfParams.fuzz_roughness`
}

/// The thin film's parameters.
public struct ThinFilmLobe
{
    float weight;            ///< as `BsdfParams.thin_film_weight`
    float thickness;         ///< nm
    float ior;               ///< as `BsdfParams.thin_film_ior`
}

/// The surface's emission, linear Rec.2020 nits.
public struct EmissionLobe
{
    float3 emission;         ///< linear Rec.2020 nits
    bool unlit;              ///< the surface shows its emission alone, beside the lit base color of a decal over it
}

/// The specular layer's anisotropy.
public struct AnisotropyLobe
{
    float anisotropy;        ///< as `BsdfParams.specular_anisotropy`
    float tangent_angle;     ///< rad
}

/// What a linked surface type implements. Every method is optional: what a type leaves out, or
/// declines at a hit, the standard surface does, from `MaterialGpu` and its textures. A kernel
/// holds one copy of the standard surface per site however many types link (`Surfaces`), so a
/// type that leaves shading to it and adjusts the result costs its own code alone, where one
/// that computes the standard surface itself adds a whole copy at every site of every kernel.
/// Light sampling draws an emitter's points by the emission of the material each shows (`pick`,
/// `surface_emission`) and the decals over its triangle, whatever else a linked surface makes of it.
/// Decals are written over a type's plain surface, before its lobe methods but `emission` get it, and
/// over its emission, at the point and on the plane the type shows.
///
/// A type declares what its materials may show by the methods it has. One with a lobe method
/// (`transmission` to `anisotropy`) may show that lobe, and the build counts its materials for
/// it; one without shows the lobe only where the standard surface shades a hit and the record of
/// its material, or of one it picks, has it. The build calls a lobe method only on the types whose
/// source declares it, so no type shows a lobe the host does not know of.
public interface ISurface
{
    /// Has a hit show another material than its own (`SurfaceInput.show`), or another place of one,
    /// by the uv sets and the shading frame it leaves in `i`. One that makes the frames itself sets
    /// both, the coat's too, after `show` or with `i.material` in place of it. It comes before the
    /// other methods that shade the hit, which see it so. What it leaves in `own` is
    /// `PlainSurface.own` where `surface` declines. With `report` it reports to the frame's texture
    /// feedback the levels it reads itself (`material_feedback`).
    ///
    /// The hit's own material still says what its walls, its interior and its coverage are, whether
    /// it casts caustics and whether its strands are hair, so only a dielectric may show another. The
    /// host names those it may be beside the hit's own (`MaterialWriter::set_picks`), by which the
    /// build keeps the lobes they need and light sampling looks for what they emit.
    ///
    /// Light sampling and the rays that meet what it draws ask it with no footprint and no view, as
    /// of a hit no camera sees, and have to be told the same: where a material it may show emits, it
    /// goes by neither the direction nor the side the hit is seen from. A side that emits otherwise
    /// has a material of its own (`MaterialGpu.back`). A point of a point entry is asked at its
    /// center and has no normal but the direction it is seen from. Smoke in the froxels is asked
    /// once per triangle, or in the middle of the edge that two share.
    ///
    /// Where several materials share a point, a type picks one by chance with `HitContext.chance`, and
    /// the likeliest where that is negative.
    static void pick(inout SurfaceInput i, inout float4 own, bool report)
    {
    }

    /// The plain surface and a depth offset in m (non-negative, along the view ray) that
    /// moves the visible point behind the triangle, in place of the standard surface: true
    /// where `s` and `depth_offset` hold them. Thin walls and the Fresnel and metal models
    /// stay the material record's.
    static bool surface(SurfaceInput i, out PlainSurface s, out float depth_offset)
    {
        s = PlainSurface();
        depth_offset = 0.0;
        return false;
    }

    /// Changes the standard surface's plain part `s` and its depth offset at a hit where
    /// `surface` declined.
    static void adjust(SurfaceInput i, inout PlainSurface s, inout float depth_offset)
    {
    }

    /// Each lobe of the hit whose plain surface is `s`. It comes in off, at weight 0, where
    /// `surface` shaded the hit, and as the standard surface has it where `surface` declined.
    static void transmission(SurfaceInput i, PlainSurface s, inout TransmissionLobe lobe)
    {
    }

    /// The subsurface lobe of the hit whose plain surface is `s`, as `transmission`.
    static void subsurface(SurfaceInput i, PlainSurface s, inout SubsurfaceLobe lobe)
    {
    }

    /// The coat of the hit whose plain surface is `s`, as `transmission`.
    static void coat(SurfaceInput i, PlainSurface s, inout CoatLobe lobe)
    {
    }

    /// The fuzz of the hit whose plain surface is `s`, as `transmission`.
    static void fuzz(SurfaceInput i, PlainSurface s, inout FuzzLobe lobe)
    {
    }

    /// The thin film of the hit whose plain surface is `s`, as `transmission`.
    static void thin_film(SurfaceInput i, PlainSurface s, inout ThinFilmLobe lobe)
    {
    }

    /// The emission of the hit whose plain surface is `s` without the decals over it, as
    /// `transmission`.
    static void emission(SurfaceInput i, PlainSurface s, inout EmissionLobe lobe)
    {
    }

    /// The specular anisotropy of the hit whose plain surface is `s`, as `transmission`.
    static void anisotropy(SurfaceInput i, PlainSurface s, inout AnisotropyLobe lobe)
    {
    }

    /// A type has this where a material of it may share a triangle with a material of another
    /// surface id, as the front of one that is its back or as that back (`MaterialGpu.back`).
    /// Hit shaders made for one type cannot shade such a triangle: the build keeps the ones
    /// that serve any type while a linked type has this, and the material table refuses such a
    /// pair that neither type has it for. Nothing calls it.
    static void other_side()
    {
    }

    /// A type has this where `surface` shades every hit it is asked for and never leaves one to
    /// the standard surface: its materials' own lobe weights and emission then never show, and
    /// the build makes no stage richer for them. It has `surface` too. Nothing calls it.
    static void always_shades()
    {
    }

    /// How much of the triangle at the hit is present, 0 to 1: true where `coverage` holds it,
    /// false where the material's alpha test (`material_coverage`) applies.
    static bool coverage(SurfaceInput i, out float coverage)
    {
        coverage = 0.0;
        return false;
    }

    /// Reports to the frame's texture feedback the level each streamed texture `surface` and
    /// `adjust` read at the hit wants (`material_feedback`), for hits whose context asks. What
    /// `pick` and the standard surface read reports itself.
    static void feedback(SurfaceInput i)
    {
    }

    /// `feedback` of what `coverage` reads, at hits where it answered.
    static void coverage_feedback(SurfaceInput i)
    {
    }

    /// What `coverage` and `coverage_feedback` read of their input beside what every candidate
    /// has (COVERAGE_*): a ray tracing pipeline's any-hit shader resolves that much of a
    /// candidate and leaves the rest as an empty input holds it. A type with a `coverage` says
    /// what it reads, which the build checks; one without reads what the material's alpha test
    /// does.
    static uint coverage_reads(SurfaceInput i)
    {
        return COVERAGE_UV | COVERAGE_COLOR;
    }

    /// How far apart in uv set 0, above 0, two reads of the normal and roughness that `surface`
    /// or `adjust` give show how they change at a point: within the detail of the maps they come
    /// from, as a quarter of a texel is, and no closer than a sampler's filter weights tell
    /// apart. Refraction toward the sun is solved for by that change (`resolve_shifts`), and
    /// does not converge on ripples finer than the step. 0, as here, goes by the triangle, for a
    /// type whose normal changes no faster than its corners' do. `i` holds `surface`, `material`,
    /// `data`, `scene` and `view` alone.
    static float normal_step(SurfaceInput i)
    {
        return 0.0;
    }
}

/// A linked surface that leaves every hit to the standard surface: surface id 0's and that of
/// every id nothing links.
public struct NoSurface : ISurface
{
}

/// What a kernel shades hits with: the linked surfaces by id (`Surfaces`), or a wrapper of them.
public interface ISurfaces
{
    /// The shaded surface and its depth offset (`ISurface.surface`). With `report`, reports what
    /// it reads to the frame's texture feedback.
    static GSurface surface(SurfaceInput i, out float depth_offset, bool report);

    /// Has the hit show the material its surface picks (`ISurface.pick`), with no feedback.
    static void pick(inout SurfaceInput i);

    /// `surface` of an emitter's point whose material may show a coat or fuzz over its emission
    /// (`MaterialGpu.lobes`), with no feedback: it holds only the linked types whose materials
    /// may, where `surface` holds them all.
    static GSurface emitter_surface(SurfaceInput i);

    /// How much of the triangle at the hit is present, 0 to 1: with `presence`, for a presence
    /// layer, its material's opacity (`material_opacity`), which no linked surface changes;
    /// else the surface's coverage. With `report`, reports what it reads to the frame's texture
    /// feedback.
    static float coverage(SurfaceInput i, bool presence, bool report);

    /// `ISurface.coverage_reads` of the surface of `i.surface`.
    static uint coverage_reads(SurfaceInput i);

    /// `ISurface.normal_step` of the surface of `i.surface`.
    static float normal_step(SurfaceInput i);
}

// Moves a hit on a point to the point's center.
void to_center(inout SurfaceInput i)
{
    float3 by = mul(i.object_to_render, i.point_center - i.object_position);
    i.object_position = i.point_center;
    i.position += by;
    world_cell(i.cell, i.offset, by, uint(i.scene.origin_cell.w), i.cell, i.offset);
}

/// The kernel's surfaces over linked surface `L`, the build's switch over the linked types by
/// id: one call to each part of the standard surface serves every type that leaves a hit to it.
/// `E` is the switch over the linked types whose materials may show a coat or fuzz over their
/// emission alone, with `L`'s cases for those.
public struct Surfaces<L : ISurface, E : ISurface> : ISurfaces
{
    /// `ISurfaces.surface`.
    static GSurface surface(SurfaceInput i, out float depth_offset, bool report)
    {
        MaterialGpu* hit = i.scene.materials + i.material;
        float4 kept = float4(0.0);
        Unpicked unpicked = Unpicked();
        if (may2(MAY2_PICKS) && i.surface != 0)
        {
            if (report)
                interior_feedback(hit, i.uv);
            if (may2(MAY2_PICKING_GLASS))
                unpicked.bend(i, hit);
            SurfaceInput met = i;
            bool point = may2(MAY2_POINTS) && i.on_point;
            if (point)
                to_center(i);
            if (picks_light(hit) && !filtered_emission(i.context))
            {
                unpicked.weighed = true;
                unpicked.light = shown_emission<Surfaces<L, E>>(i, report);
            }
            L.pick(i, kept, report);
            if (point)
            {
                i.object_position = met.object_position;
                i.position = met.position;
                i.cell = met.cell;
                i.offset = met.offset;
            }
        }
        if (NEURAL_TEXTURES)
            material_prepare(i.scene.materials + i.material, i.uv);
        PlainSurface s;
        bool own = L.surface(i, s, depth_offset);
        if (report)
            L.feedback(i);
        GSurface g;
        if (own)
        {
            g = unlobed_surface(i, hit);
        }
        else
        {
            g = standard_surface(i, hit, unpicked, depth_offset, report);
            s = plain_surface(g);
            s.own = kept;
            L.adjust(i, s, depth_offset);
        }
        EmissionLobe emission = { g.bsdf.emission, (g.flags & GBUFFER_UNLIT) != 0 };
        L.emission(i, s, emission);
        bool unlit = emission.unlit;
        if (may2(MAY2_DECALS))
        {
            DecalLayer decals = surface_decals(shown_input(i, s, depth_offset), report);
            // Paint on an unlit surface is lit, over a black one whose specular layer, OpenPBR's
            // default, comes in with the paint. A strand of hair stays unlit: it reflects by its
            // material's `hair` alone, which no decal writes.
            if (unlit && decals.base_color_cover > 0.0 && !gsurface_hair(g))
            {
                emission.unlit = false;
                s.base_color = float3(0.0);
                s.metalness = 0.0;
                s.specular_color = float3(1.0);
                s.specular_weight = decals.base_color_cover;
                s.specular_roughness = 0.3;
                s.specular_ior = 1.5;
                s.diffuse_roughness = 0.0;
            }
            apply_decals(decals, s);
            emission.emission = decal_emission(decals, emission.emission);
        }
        set_plain_surface(g, s);
        g.bsdf.emission = emission.emission;
        g.flags = (g.flags & ~GBUFFER_UNLIT) | (emission.unlit ? GBUFFER_UNLIT : 0);
        // A microfacet lobe about as wide along the strand as what the strand reflects, for what
        // reads one number: a facet turns light by twice its own tilt.
        if (gsurface_hair(g))
            g.bsdf.specular_roughness = sqrt(sqrt(0.5 * hit.hair.roughness_r.x));
        if (!own && (g.bsdf.flags & BSDF_ANISOTROPY) != 0)
            g.bsdf.tangent_angle = surface_tangent_angle(i.tangent, s.normal, g.bsdf.tangent_angle);

        TransmissionLobe transmission = { g.bsdf.transmission_weight, g.bsdf.transmission_color };
        L.transmission(i, s, transmission);
        g.bsdf.transmission_weight = transmission.weight;
        g.bsdf.transmission_color = transmission.color;

        SubsurfaceLobe subsurface = { g.bsdf.subsurface_weight, g.bsdf.subsurface_color, g.bsdf.subsurface_anisotropy, g.bsdf.subsurface_radius };
        L.subsurface(i, s, subsurface);
        g.bsdf.subsurface_weight = subsurface.weight;
        g.bsdf.subsurface_color = subsurface.color;
        g.bsdf.subsurface_anisotropy = subsurface.anisotropy;
        g.bsdf.subsurface_radius = subsurface.radius;

        CoatLobe coat = { g.bsdf.coat_weight, g.bsdf.coat_color, g.bsdf.coat_roughness, g.bsdf.coat_ior, g.bsdf.coat_darkening, g.bsdf.coat_anisotropy, g.bsdf.coat_tangent_angle, g.bsdf.coat_normal };
        L.coat(i, s, coat);
        g.bsdf.coat_weight = coat.weight;
        g.bsdf.coat_color = coat.color;
        g.bsdf.coat_roughness = coat.roughness;
        g.bsdf.coat_ior = coat.ior;
        g.bsdf.coat_darkening = coat.darkening;
        g.bsdf.coat_anisotropy = coat.anisotropy;
        g.bsdf.coat_tangent_angle = coat.tangent_angle;
        g.bsdf.coat_normal = coat.normal;

        FuzzLobe fuzz = { g.bsdf.fuzz_weight, g.bsdf.fuzz_color, g.bsdf.fuzz_roughness };
        L.fuzz(i, s, fuzz);
        g.bsdf.fuzz_weight = fuzz.weight;
        g.bsdf.fuzz_color = fuzz.color;
        g.bsdf.fuzz_roughness = fuzz.roughness;

        ThinFilmLobe film = { g.bsdf.thin_film_weight, g.bsdf.thin_film_thickness, g.bsdf.thin_film_ior };
        L.thin_film(i, s, film);
        g.bsdf.thin_film_weight = film.weight;
        g.bsdf.thin_film_thickness = film.thickness;
        g.bsdf.thin_film_ior = film.ior;

        // Nothing over an unlit surface dims its emission.
        if (unlit)
        {
            g.bsdf.transmission_weight = 0.0;
            g.bsdf.subsurface_weight = 0.0;
            g.bsdf.coat_weight = 0.0;
            g.bsdf.fuzz_weight = 0.0;
            g.bsdf.thin_film_weight = 0.0;
        }

        AnisotropyLobe anisotropy = { g.bsdf.specular_anisotropy, g.bsdf.tangent_angle };
        L.anisotropy(i, s, anisotropy);
        g.bsdf.specular_anisotropy = anisotropy.anisotropy;
        g.bsdf.tangent_angle = anisotropy.tangent_angle;
        if (anisotropy.anisotropy > 0.0)
            g.bsdf.flags |= BSDF_ANISOTROPY;

        surface_lobes(g);
        return g;
    }

    /// `ISurfaces.pick`.
    static void pick(inout SurfaceInput i)
    {
        float4 own = float4(0.0);
        L.pick(i, own, false);
    }

    /// `ISurfaces.emitter_surface`.
    static GSurface emitter_surface(SurfaceInput i)
    {
        float depth_offset;
        return Surfaces<E, E>.surface(i, depth_offset, false);
    }

    /// `ISurfaces.coverage`.
    static float coverage(SurfaceInput i, bool presence, bool report)
    {
        if (!presence)
        {
            float coverage;
            if (L.coverage(i, coverage))
            {
                if (report)
                    L.coverage_feedback(i);
                return coverage;
            }
        }
        if (report)
            material_opacity_feedback(i);
        float opacity = material_opacity(i);
        if (presence)
            return opacity;
        return opacity >= i.scene.materials[i.material].alpha_cutoff ? 1.0 : 0.0;
    }

    /// `ISurfaces.coverage_reads`.
    static uint coverage_reads(SurfaceInput i)
    {
        return L.coverage_reads(i);
    }

    /// `ISurfaces.normal_step`.
    static float normal_step(SurfaceInput i)
    {
        return L.normal_step(i);
    }
}

/// The surfaces with no linked type: OpenPBR from the hit's `MaterialGpu` and its textures,
/// with the decals over the hit written over the material's parameters.
public typealias StandardSurface = Surfaces<NoSurface, NoSurface>;

// Footprint `f` with no extent, read bilinearly from mip 0.
UvFootprint finest_footprint(UvFootprint f)
{
    f.dx = float2(0.0);
    f.dy = float2(0.0);
    f.tap = float2(-1.0);
    return f;
}

// The footprint whose level a read over `f` at a hit of context `c` reports to the texture feedback:
// mip 0's where it reads a `point`.
UvFootprint reported_footprint(HitContext c, UvFootprint f, bool point)
{
    if (point)
        return finest_footprint(f);
    if (c.mips == MIPS_FINER || c.mips == MIPS_RESIDENT)
    {
        float scale = c.mips == MIPS_FINER ? BOUNCE_SCALE : RESIDENT_SCALE;
        f.dx /= scale;
        f.dy /= scale;
    }
    return f;
}

// The slot `material_opacity`, `blend_decal` and `material_opacity_feedback` read opacity
// from: the opacity slot where it is bound, else the base color slot, whose alpha they read.
uint opacity_slot(MaterialGpu* m)
{
    return material_bound(m, TEXTURE_OPACITY) ? TEXTURE_OPACITY : TEXTURE_BASE_COLOR;
}

/// The material's opacity at the hit: the opacity slot, else the base color slot's alpha,
/// times `geometry_opacity`, read bilinearly from mip 0 whatever the footprint; 1 for a
/// material that is neither alpha-tested nor a presence layer, whose alpha is not read.
public float material_opacity(SurfaceInput i)
{
    MaterialGpu* m = i.scene.materials + i.material;
    if ((m.flags & (MATERIAL_ALPHA_TESTED | MATERIAL_PRESENCE)) == 0)
        return 1.0;
    UvFootprint finest[2] = { finest_footprint(i.uv[0]), finest_footprint(i.uv[1]) };
    float opacity = m.geometry_opacity * surface_vertex(i, m, TEXTURE_OPACITY).x;
    // One read of whichever slot holds the opacity.
    uint slot = opacity_slot(m);
    if (material_bound(m, slot))
    {
        float4 texel = material_texture(m, slot, finest, float4(1.0));
        opacity *= slot == TEXTURE_OPACITY ? texel.x : texel.w;
    }
    return opacity;
}

/// The linked surface id the hit of `i` shades by, as the linked types' switch reads it: a scalar
/// that a stage made for one id folds, which the input's field is not.
public uint surface_id(SurfaceInput i)
{
    return hit_surface_id(i.surface);
}

/// What the vertex color stream multiplies `slot` by at the hit (`vertex_scale`).
public float3 surface_vertex(SurfaceInput i, MaterialGpu* m, uint slot)
{
    if (!may2(MAY2_VERTEX_COLORS) || (m.flags & MATERIAL_VERTEX) == 0)
        return float3(1.0);
    return vertex_scale(m, slot, i.vertex_color);
}

/// Whether `slot` of `m` reads a channel of the vertex color stream.
bool slot_streams(MaterialGpu* m, uint slot)
{
    return ((m.samplers[slot].modes >> TEXTURE_VERTEX_SHIFT) & TEXTURE_VERTEX_MASK) != 0;
}

/// What vertex color stream value `c` multiplies `slot` of `m` by: from the slot's first channel
/// on in xyz, or the complement of that for a slot that reads one, and 1 for a slot that reads
/// none.
float3 vertex_scale(MaterialGpu* m, uint slot, float4 c)
{
    uint modes = m.samplers[slot].modes;
    uint first = (modes >> TEXTURE_VERTEX_SHIFT) & TEXTURE_VERTEX_MASK;
    float3 v = first == 0 ? float3(1.0) : first == 1 ? c.xyz : first == 2 ? c.yzw : first == 3 ? float3(c.zw, 1.0) : float3(c.w, 1.0, 1.0);
    uint complement = (modes >> TEXTURE_VERTEX_COMPLEMENT_SHIFT) & TEXTURE_VERTEX_COMPLEMENT_MASK;
    return complement != 0 ? saturate(1.0 - exp2(float(complement - 1)) * v) : v;
}

/// Scalar slot `slot` at the hit, times the vertex color stream's value for it.
float surface_scale(SurfaceInput i, MaterialGpu* m, uint slot)
{
    return material_scale(m, slot, i.uv) * surface_vertex(i, m, slot).x;
}

/// `material_color` of `slot` at the hit, times the vertex color stream's value for it
/// (`streamed_color`).
public float3 surface_color(SurfaceInput i, MaterialGpu* m, uint slot, float3 factor)
{
    float3 c = material_color(m, slot, i.uv, factor);
    if (may2(MAY2_VERTEX_COLORS) && (m.flags & MATERIAL_VERTEX) != 0 && slot_streams(m, slot))
        c = streamed_color(c, surface_vertex(i, m, slot));
    return c;
}

// Linear Rec.2020 `color` times `stream`, a value of the vertex color stream, channel by channel
// in linear Rec.709, the stream's space. It multiplies what the slot reads, after the factor has
// tinted the texel in the texture's primaries.
float3 streamed_color(float3 color, float3 stream)
{
    return mul(REC709_TO_REC2020, mul(REC2020_TO_REC709, color) * stream);
}

// `material_more_color` of `slot`, with `surface_color`'s vertex color.
float3 surface_more_color(SurfaceInput i, MaterialGpu* m, uint slot, float3 factor)
{
    if (!material_more(m) && !(may2(MAY2_VERTEX_COLORS) && (m.flags & MATERIAL_VERTEX) != 0))
        return factor;
    return surface_color(i, m, slot, factor);
}

/// What the surface emits at the hit, in nits: `material_emission` through the emission and
/// luminance textures, with the vertex color stream on both slots. It reads with no footprint, as light sampling reads an emitter's
/// point, but where the hit's emission is filtered (`filtered_emission`), so a ray that meets a
/// light sees what a sample drawn there carries.
public float3 surface_emission(SurfaceInput i, MaterialGpu* m)
{
    if (!filtered_emission(i.context))
    {
        i.uv[0] = finest_footprint(i.uv[0]);
        i.uv[1] = finest_footprint(i.uv[1]);
    }
    return surface_scale(i, m, TEXTURE_EMISSION_LUMINANCE) * surface_color(i, m, TEXTURE_EMISSION, material_emission(m));
}

/// `surface_emission` of the material that the hit's surface shows there (`ISurface.pick`), which it
/// picks with no footprint, as of a hit no camera sees; 0 where it never shows it
/// (`material_emits`). With `report` it reports what it reads of a picked one to the frame's
/// texture feedback.
public float3 shown_emission<S : ISurfaces>(SurfaceInput i, bool report = false)
{
    if (!material_emits(i.scene.materials + i.material))
        return float3(0.0);
    if (picks_light(i.scene.materials + i.material))
    {
        i.context = unseen_context();
        i.uv[0] = finest_footprint(i.uv[0]);
        i.uv[1] = finest_footprint(i.uv[1]);
        i.view = nullptr;
        S.pick(i);
        UvFootprint finest[2] = { finest_footprint(i.uv[0]), finest_footprint(i.uv[1]) };
        for (uint k = 0; report && k < 2; k++)
        {
            uint slot = k == 0 ? TEXTURE_EMISSION : TEXTURE_EMISSION_LUMINANCE;
            if (material_bound(i.scene.materials + i.material, slot))
                material_feedback(i.scene.materials + i.material, slot, finest);
        }
    }
    return surface_emission(i, i.scene.materials + i.material);
}

/// What `m` emits as a light (`material_light_emission`) at a point whose vertex color stream is
/// `c`, with the stream on the slots that read it: its emission and emission luminance, and a
/// presence layer's opacity. Textures are left out, as `material_light_emission` leaves them.
public float3 streamed_light_emission(MaterialGpu* m, float4 c)
{
    if (!may2(MAY2_VERTEX_COLORS) || (m.flags & MATERIAL_VERTEX) == 0 || picks_light(m) || !material_emits(m))
        return material_light_emission(m);
    float3 e = material_emission(m) * vertex_scale(m, TEXTURE_EMISSION_LUMINANCE, c).x;
    if (slot_streams(m, TEXTURE_EMISSION))
        e = streamed_color(e, vertex_scale(m, TEXTURE_EMISSION, c));
    if ((m.flags & MATERIAL_PRESENCE) != 0)
        e *= saturate(m.geometry_opacity * vertex_scale(m, TEXTURE_OPACITY, c).x);
    return e;
}

/// The material's alpha test at the hit: 1 where `material_opacity` is at or above the
/// cutoff, else 0: the test the cook's opaque triangles and opacity micromaps follow, so the
/// raster, ray candidates and micromaps agree.
float material_coverage(SurfaceInput i)
{
    return material_opacity(i) >= i.scene.materials[i.material].alpha_cutoff ? 1.0 : 0.0;
}

/// Reports to the frame's texture feedback what `material_opacity` reads at the hit: the slot
/// `opacity_slot` picks, at mip 0.
void material_opacity_feedback(SurfaceInput i)
{
    MaterialGpu* m = i.scene.materials + i.material;
    if ((m.flags & (MATERIAL_ALPHA_TESTED | MATERIAL_PRESENCE)) == 0)
        return;
    material_feedback(m, opacity_slot(m), i.uv, true);
}

/// The shading frame: the vertex normal, turned by the material's normal map in `slot`.
/// MikkTSpace's bakers invert this transform: the interpolated normal and tangent as they stand,
/// neither unit nor perpendicular. A map of mesh space directions takes the material's
/// `object_frame`, then the placement's normal transform, and the side `i.normal` faces where a
/// back face turned it.
float3 material_normal(SurfaceInput i, MaterialGpu* m, uint slot = TEXTURE_NORMAL)
{
    if (!material_bound(m, slot))
        return i.normal;
    return material_texel_normal(i, m, slot, material_texture(m, slot, i.uv, float4(0.0, 0.0, 1.0, 1.0)));
}

/// `material_normal` of bound normal slot `slot` from its texel `texel`.
public float3 material_texel_normal(SurfaceInput i, MaterialGpu* m, uint slot, float4 texel)
{
    if (may2(MAY2_OBJECT_NORMALS) && (m.flags & (slot == TEXTURE_NORMAL ? MATERIAL_OBJECT_NORMAL : MATERIAL_OBJECT_COAT_NORMAL)) != 0)
    {
        float3x3 c = normal_matrix(i.object_to_render);
        float side = dot(mul(c, i.object_normal), i.normal) < 0.0 ? -1.0 : 1.0;
        float3 v = object_normal_decode(texel.xyz);
        float3x3 frame = float3x3(m.object_frame[0], m.object_frame[1], m.object_frame[2], m.object_frame[3], m.object_frame[4], m.object_frame[5], m.object_frame[6], m.object_frame[7], m.object_frame[8]);
        float3 baked = v + mul(frame, v);
        return safe_normalize(mul(c, baked) * side, i.normal);
    }
    float3 v = material_normal_frame(m, slot, normal_decode(texel.xy));
    bool coat = slot == TEXTURE_COAT_NORMAL;
    float3 n = coat ? i.coat_frame_normal : i.frame_normal;
    float4 tangent = coat ? i.coat_tangent : i.tangent;
    float3 t = tangent.xyz;
    float3 b = cross(n, t) * tangent.w;
    return safe_normalize(t * v.x + b * v.y + n * v.z, i.normal);
}

/// What the decals over a hit write: per parameter the sum of each decal's value times its
/// share, blended in (order, id) order, later over earlier, and how much of the surface's own
/// value they cover, 0 to 1.
public struct DecalLayer
{
    float3 base_color;      ///< linear Rec.2020
    float base_color_cover; ///< 0 to 1
    float3 normal;          ///< render space
    float normal_cover;     ///< 0 to 1
    float3 emission;        ///< nits, unexposed
    float emission_cover;   ///< 0 to 1
    float roughness;        ///< specular roughness
    float roughness_cover;  ///< 0 to 1
    float metalness;        ///< metalness
    float metalness_cover;  ///< 0 to 1
}

void decal_over(inout float3 sum, inout float cover, float3 value, float share)
{
    sum = sum * (1.0 - share) + value * share;
    cover += share - cover * share;
}

void decal_over(inout float sum, inout float cover, float value, float share)
{
    sum = sum * (1.0 - share) + value * share;
    cover += share - cover * share;
}

// Where decal `d` lies over hit `i`, `relative` from the decal's center, with the hit's
// footprint `px`, `py` (m, on the surface): its share before its material's opacity, and the
// footprint of the one uv it projects, which every slot reads. False where it does not cover
// the hit.
bool decal_place(SurfaceInput i, DecalGpu* d, float3 relative, float3 px, float3 py, out float share, out UvFootprint f)
{
    share = 0.0;
    f = UvFootprint();
    float3 axis_x = d.axis_x;
    float3 axis_y = d.axis_y;
    float3 local = float3(dot(relative, axis_x) * d.inv_half_x, dot(relative, axis_y) * d.inv_half_y, dot(relative, d.axis_z) * d.inv_half_z);
    if (any(abs(local) > 1.0))
        return false;
    float facing = dot(i.geometric_normal, d.axis_z);
    share = d.opacity * saturate((facing - d.cos_none) / max(d.cos_full - d.cos_none, 1e-6));
    if (d.depth_fade > 0.0)
        share *= saturate((1.0 - abs(local.z)) / d.depth_fade);
    if (share <= 0.0)
        return false;
    float2 scale = float2(0.5 * d.inv_half_x, -0.5 * d.inv_half_y);
    f.uv = float2(0.5, 0.5) + local.xy * float2(0.5, -0.5);
    f.dx = float2(dot(px, axis_x), dot(px, axis_y)) * scale;
    f.dy = float2(dot(py, axis_x), dot(py, axis_y)) * scale;
    f.tap = i.uv[0].tap;
    f.inward = float2(0.0);
    return true;
}

// Decal `d` blended over `layer` at hit `i`, `relative` from the decal's center, with the
// hit's footprint `px`, `py` (m, on the surface).
void blend_decal(inout DecalLayer layer, SurfaceInput i, DecalGpu* d, float3 relative, float3 px, float3 py)
{
    float share;
    UvFootprint f;
    if (!decal_place(i, d, relative, px, py, share, f))
        return;
    MaterialGpu* m = i.scene.materials + d.material;
    share *= m.geometry_opacity;
    uint c = d.channels;
    bool emits = (c & DECAL_EMISSION) != 0;
    // A decal's light reads with no footprint where `surface_emission` does.
    bool filtered = filtered_emission(i.context);
    UvFootprint e = filtered ? f : finest_footprint(f);
    uint cover = opacity_slot(m);
    float coverage = 1.0;
    float lit_coverage = 1.0;
    float luminance = 1.0;
    float3 emission = material_emission(m);
    float3 base_color = m.base_color;
    float roughness = 1.0;
    float metalness = 1.0;
    float4 normal_texel = float4(0.0);
    // Every slot the decal reads goes through one texture read, as `StandardSurface` reads its
    // slots: its coverage, its light's coverage, luminance and color, then the channels it
    // writes over the surface, which a decal that covers nothing leaves unread.
    [loop]
    for (uint k = 0; k < 8; k++)
    {
        float lit = share * (filtered ? coverage : lit_coverage);
        bool covers = !(share * coverage <= 0.0);
        uint slot;
        bool read;
        switch (k)
        {
        case 0: slot = cover; read = true; break;
        case 1: slot = cover; read = emits && !filtered; break;
        case 2: slot = TEXTURE_EMISSION_LUMINANCE; read = emits && lit > 0.0 && material_more(m); break;
        case 3: slot = TEXTURE_EMISSION; read = emits && lit > 0.0; break;
        case 4: slot = TEXTURE_BASE_COLOR; read = covers && (c & DECAL_BASE_COLOR) != 0; break;
        case 5: slot = TEXTURE_ROUGHNESS; read = covers && (c & DECAL_ROUGHNESS) != 0; break;
        case 6: slot = TEXTURE_METALNESS; read = covers && (c & DECAL_METALNESS) != 0; break;
        default: slot = TEXTURE_NORMAL; read = covers && (c & DECAL_NORMAL) != 0; break;
        }
        if (!read || !material_bound(m, slot))
            continue;
        // A decal projects one uv, which every slot reads.
        UvFootprint g = k >= 1 && k <= 3 ? e : f;
        UvFootprint at[2] = { g, g };
        float4 v = material_texture(m, slot, at, float4(1.0));
        switch (k)
        {
        case 0: coverage = cover == TEXTURE_OPACITY ? v.x : v.w; break;
        case 1: lit_coverage = cover == TEXTURE_OPACITY ? v.x : v.w; break;
        case 2: luminance = v.x; break;
        case 3: emission = material_tint(m, slot, v.rgb, emission); break;
        case 4: base_color = material_tint(m, slot, v.rgb, base_color); break;
        case 5: roughness = v.x; break;
        case 6: metalness = v.x; break;
        default: normal_texel = v; break;
        }
    }
    if (emits)
    {
        float lit = share * (filtered ? coverage : lit_coverage);
        if (lit > 0.0)
            decal_over(layer.emission, layer.emission_cover, luminance * emission, lit);
    }
    share *= coverage;
    if (share <= 0.0)
        return;

    if ((c & DECAL_BASE_COLOR) != 0)
        decal_over(layer.base_color, layer.base_color_cover, m.base_weight * base_color, share);
    if ((c & DECAL_ROUGHNESS) != 0)
        decal_over(layer.roughness, layer.roughness_cover, m.specular_roughness * roughness, share);
    if ((c & DECAL_METALNESS) != 0)
        decal_over(layer.metalness, layer.metalness_cover, m.metalness * metalness, share);
    if ((c & DECAL_NORMAL) != 0)
    {
        // The decal's tangent frame on the surface: its x axis, and up its y axis, against
        // its uv's v, as on a mesh whose uv runs like the decal's. A surface past 90 degrees
        // from +z sees the projection mirrored.
        float3 n = i.normal;
        float3 axis_x = d.axis_x;
        float3 axis_y = d.axis_y;
        float3 t = safe_normalize(axis_x - n * dot(n, axis_x), cross(n, axis_y));
        float3 b = cross(n, t);
        b = dot(b, axis_y) < 0.0 ? -b : b;
        float3 normal = n;
        if (material_bound(m, TEXTURE_NORMAL))
        {
            float4 texel = normal_texel;
            if (may2(MAY2_OBJECT_NORMALS) && (m.flags & MATERIAL_OBJECT_NORMAL) != 0)
            {
                // A decal has no mesh: its box stands for the space the map states.
                float3 v = object_normal_decode(texel.xyz);
                normal = axis_x * v.x + axis_y * v.y + d.axis_z * v.z;
            }
            else
            {
                float3 v = material_normal_frame(m, TEXTURE_NORMAL, normal_decode(texel.xy));
                normal = t * v.x + b * v.y + n * v.z;
            }
        }
        decal_over(layer.normal, layer.normal_cover, safe_normalize(normal, n), share);
    }
}

// Reports to the frame's texture feedback what `blend_decal` of decal `d` reads at hit `i`: its
// coverage, then its channels' slots, emission's at mip 0 where `surface_emission` reads it there,
// with the coverage there too. The coverage is a texel this does not
// read, so where it is 0 the channels report what the blend skips. One read site serves every
// slot, which keeps the code small.
void decal_feedback(SurfaceInput i, DecalGpu* d, float3 relative, float3 px, float3 py)
{
    float share;
    UvFootprint f;
    if (!decal_place(i, d, relative, px, py, share, f))
        return;
    MaterialGpu* m = i.scene.materials + d.material;
    uint c = d.channels;
    bool past = !filtered_emission(i.context);
    bool shown = share * m.geometry_opacity > 0.0;
    // Read 0 is the coverage's, of the slot `opacity_slot` picks.
    static const uint SLOTS[7] = { TEXTURE_OPACITY, TEXTURE_EMISSION, TEXTURE_EMISSION_LUMINANCE, TEXTURE_BASE_COLOR, TEXTURE_ROUGHNESS, TEXTURE_METALNESS, TEXTURE_NORMAL };
    static const uint CHANNELS[7] = { 0, DECAL_EMISSION, DECAL_EMISSION, DECAL_BASE_COLOR, DECAL_ROUGHNESS, DECAL_METALNESS, DECAL_NORMAL };
    for (uint k = 0; k < 7; k++)
    {
        if (k > 0 && !(shown && (c & CHANNELS[k]) != 0))
            continue;
        uint slot = k == 0 ? opacity_slot(m) : SLOTS[k];
        UvFootprint g = reported_footprint(i.context, f, past && k <= 2 && (c & DECAL_EMISSION) != 0);
        UvFootprint gs[2] = { g, g };
        material_feedback(m, slot, gs);
    }
}

// What takes each decal over a hit in turn (`surface_decals_each`).
interface IDecalVisit
{
    // Decal `d` over hit `i`, `relative` from its center, with the hit's footprint `px`, `py`
    // (m, on the surface).
    [mutating]
    void decal(SurfaceInput i, DecalGpu* d, float3 relative, float3 px, float3 py);
}

// Blends each decal, and with `report` reports its texture feedback in the same visit.
struct DecalBlend : IDecalVisit
{
    DecalLayer layer;
    bool report;

    [mutating]
    void decal(SurfaceInput i, DecalGpu* d, float3 relative, float3 px, float3 py)
    {
        if (report)
            decal_feedback(i, d, relative, px, py);
        blend_decal(layer, i, d, relative, px, py);
    }
}

struct DecalFeedback : IDecalVisit
{
    [mutating]
    void decal(SurfaceInput i, DecalGpu* d, float3 relative, float3 px, float3 py)
    {
        decal_feedback(i, d, relative, px, py);
    }
}

/// What one pixel of the view covers around hit `i`, as steps `px` and `py` in m along the plane of
/// its triangle: a camera ray's pixel, else two directions across the ray the width of its cone
/// apart, with the view's mip bias at hits the camera sees.
public void hit_footprint(SurfaceInput i, out float3 px, out float3 py)
{
    float3 d = i.view_direction;
    float3 ng = i.geometric_normal;
    float3 x, y;
    float width = i.context.cone_width * footprint_bias(i.context, i.view);
    if (takes_pixel(i.context, i.view))
    {
        pixel_steps(i.view, d, width, x, y);
    }
    else
    {
        orthonormal_basis(d, x, y);
        x *= width;
        y *= width;
    }
    // Carried along the ray onto the triangle's plane.
    float dn = dot(d, ng);
    dn = abs(dn) < 1e-6 ? (dn < 0.0 ? -1e-6 : 1e-6) : dn;
    px = x - d * (dot(x, ng) / dn);
    py = y - d * (dot(y, ng) / dn);
}

// The decals over hit `i`, each handed to `v` with the hit's footprint (`hit_footprint`): those of
// the bin of world space holding it and the scene's global ones, merged in (order, id) order by
// their ranks.
void surface_decals_each<V : IDecalVisit>(SurfaceInput i, inout V v)
{
    SceneRoot* s = i.scene;
    uint globals = s.decal_globals;
    if (!may2(MAY2_DECALS) || (globals == 0 && s.decal_bin_slots == 0))
        return;
    uint cell_log2 = uint(s.origin_cell.w);
    int3 bin = (i.cell << (cell_log2 - s.decal_bin_log2)) + int3(floor(i.offset * exp2(-float(s.decal_bin_log2))));
    uint run = decal_bin_run(s.decal_bins, s.decal_bin_slots, bin);
    uint count = run != DECAL_BIN_EMPTY ? s.decal_refs[run] : 0;
    if (globals == 0 && count == 0)
        return;

    float3 px, py;
    hit_footprint(i, px, py);

    uint a = 0;
    uint b = 0;
    while (a < globals || b < count)
    {
        uint ga = a < globals ? s.decal_refs[2 * a] : 0xffffffff;
        uint gb = b < count ? s.decal_refs[run + 1 + 2 * b] : 0xffffffff;
        uint id;
        if (ga < gb)
            id = s.decal_refs[2 * a++ + 1];
        else
            id = s.decal_refs[run + 2 + 2 * b++];
        DecalGpu* dc = s.decals + id;
        v.decal(i, dc, view_relative(i.cell, i.offset, dc.cell, dc.offset, cell_log2), px, py);
    }
}

// Hit `i` as the decals over it take it, where its surface `s` shows: `depth_offset` m past the
// triangle, its vertex normal turned with the plane where a linked type gives another than the
// triangle's.
SurfaceInput shown_input(SurfaceInput i, PlainSurface s, float depth_offset)
{
    // The standard surface shows on its triangle.
    bool linked = surface_id(i) != 0;
    if (linked)
    {
        i.offset += i.view_direction * depth_offset;
        i.context.cone_width += i.context.cone_spread * depth_offset;
    }
    float3 from = i.geometric_normal;
    float3 to = s.geometric_normal;
    if (linked && any(from != to))
    {
        // On a dielectric's back face the triangle's faces away from the viewer, and a type's
        // toward them. Decals lie on the side the triangle's faces, and their normals follow the
        // type's.
        float side = dot(from, to) < 0.0 ? -1.0 : 1.0;
        i.normal = turned(side * i.normal, side * from, to);
        i.geometric_normal = side * to;
    }
    return i;
}

/// The decals over hit `i` (`surface_decals_each`) blended in (order, id) order.
public DecalLayer surface_decals(SurfaceInput i)
{
    return surface_decals(i, false);
}

// As above, reporting each decal's texture feedback with `report`.
DecalLayer surface_decals(SurfaceInput i, bool report)
{
    DecalBlend b = { DecalLayer(), report };
    surface_decals_each(i, b);
    return b.layer;
}

/// Emission `emission` with `layer` written over it.
public float3 decal_emission(DecalLayer layer, float3 emission)
{
    return emission * (1.0 - layer.emission_cover) + layer.emission;
}

// `layer` written over plain surface `s`.
void apply_decals(DecalLayer layer, inout PlainSurface s)
{
    s.base_color = s.base_color * (1.0 - layer.base_color_cover) + layer.base_color;
    s.specular_roughness = s.specular_roughness * (1.0 - layer.roughness_cover) + layer.roughness;
    s.metalness = s.metalness * (1.0 - layer.metalness_cover) + layer.metalness;
    if (layer.normal_cover > 0.0)
        s.normal = safe_normalize(s.normal * (1.0 - layer.normal_cover) + layer.normal, s.normal);
}

// The direction `rotation` turns from `tangent` about `normal`, measured from
// orthonormal_basis(normal). A `tangent` zero or parallel to `normal` takes that basis's tangent
// instead, as OpenPBR allows any unit vector orthogonal to the normal there.
float surface_tangent_angle(float4 tangent, float3 normal, float rotation)
{
    float3 t0, b0;
    orthonormal_basis(normal, t0, b0);
    float3 t = safe_normalize(tangent.xyz - normal * dot(normal, tangent.xyz), t0);
    float3 b = cross(normal, t) * tangent.w;
    float3 d = cos(rotation) * t + sin(rotation) * b;
    return atan2(dot(d, b0), dot(d, t0));
}

// Whether `StandardSurface` reads bound slot `slot` of `m` at the footprint of a hit, whose
// emission reads with it with `filtered` (`filtered_emission`). Opacity is the alpha test's, at
// mip 0 (`material_opacity_feedback`), displacement the tessellation's and the medium's slots
// `material_medium`'s; emission reads at mip 0 elsewhere (`surface_reads_point`).
bool surface_reads(MaterialGpu* m, bool thin, uint slot, bool filtered)
{
    switch (slot)
    {
    case TEXTURE_OPACITY:
    case TEXTURE_DISPLACEMENT:
    case TEXTURE_DISPLACEMENT_U:
    case TEXTURE_DISPLACEMENT_V:
    case TEXTURE_TRANSMISSION_SCATTER:
    case TEXTURE_TRANSMISSION_SCATTER_ANISOTROPY:
    case TEXTURE_DISPERSION_SCALE:
    case TEXTURE_DISPERSION_ABBE:
        return false;
    case TEXTURE_EMISSION:
    case TEXTURE_EMISSION_LUMINANCE:
        return filtered;
    case TEXTURE_ANISOTROPY:
    case TEXTURE_TANGENT:
        return (m.flags & MATERIAL_ANISOTROPY) != 0;
    case TEXTURE_COAT_TANGENT:
        return m.coat_weight > 0.0 && m.coat_anisotropy > 0.0;
    case TEXTURE_TRANSMISSION_COLOR:
        // A depth texel of 0 reads it too.
        return thin || m.transmission_depth == 0.0 || material_bound(m, TEXTURE_TRANSMISSION_DEPTH);
    default:
        return true;
    }
}

// Whether a hit on `m` reads bound slot `slot` at mip 0 at its uv: emission where it reads with no
// footprint (`surface_emission`) and with MATERIAL_MEDIUM_TEXTURED, the interior medium's slots
// (`material_medium`, at the point the path enters it). A slot read here wants no coarser mip
// where `surface_reads` reads it too.
bool surface_reads_point(MaterialGpu* m, uint slot, bool filtered)
{
    switch (slot)
    {
    case TEXTURE_EMISSION:
    case TEXTURE_EMISSION_LUMINANCE:
        return !filtered;
    case TEXTURE_TRANSMISSION_COLOR:
    case TEXTURE_TRANSMISSION_DEPTH:
    case TEXTURE_TRANSMISSION_SCATTER:
    case TEXTURE_TRANSMISSION_SCATTER_ANISOTROPY:
    case TEXTURE_DISPERSION_SCALE:
    case TEXTURE_DISPERSION_ABBE:
        return (m.flags & MATERIAL_MEDIUM_TEXTURED) != 0;
    default:
        return false;
    }
}

/// Whether light that meets a surface of `m` enters an interior, which only a solid dielectric has.
public bool bounds_interior(MaterialGpu* m)
{
    return (m.flags & (MATERIAL_DIELECTRIC | MATERIAL_THIN_WALLED)) == MATERIAL_DIELECTRIC;
}

/// What a hit has whatever its surface picks (`ISurface.pick`).
public struct Unpicked
{
    bool solid;   ///< the hit's own material bounds an interior
    float ior;    ///< with `solid`, that material's specular IOR, which light enters it by
    float weight; ///< with `solid`, its specular weight, which changes that IOR
    bool weighed; ///< light sampling draws the hit's light too
    float3 light; ///< with `weighed`, what it draws there, nits

    /// Reads what bends light into the interior that `hit`, the material of `i`, bounds, if any.
    [mutating]
    void bend(SurfaceInput i, MaterialGpu* hit)
    {
        solid = (hit.flags & MATERIAL_PICKS) != 0 && bounds_interior(hit);
        if (!solid)
            return;
        ior = hit.specular_ior;
        weight = hit.specular_weight;
        [loop]
        for (uint k = 0; k < 2; k++)
        {
            uint slot = k == 0 ? TEXTURE_SPECULAR_IOR : TEXTURE_SPECULAR_WEIGHT;
            float scale = surface_vertex(i, hit, slot).x;
            if (may2(MAY2_SURFACE_TEXTURES))
                scale *= material_texture(hit, slot, i.uv, float4(1.0)).x;
            if (k == 0)
                ior *= scale;
            else
                weight *= scale;
        }
    }
}

// Reports to the frame's texture feedback what a hit reads of its own material `m` at its uvs `uv`
// where its surface may show another: what the medium inside `m` does, and `Unpicked.bend`.
void interior_feedback(MaterialGpu* m, UvFootprint uv[2])
{
    if (!may2(MAY2_MEDIUM_TEXTURES | MAY2_PICKING_GLASS) || (m.flags & MATERIAL_PICKS) == 0)
        return;
    UvFootprint finest[2] = { finest_footprint(uv[0]), finest_footprint(uv[1]) };
    for (uint slot = 0; slot < TEXTURE_SLOTS; slot++)
    {
        bool point = may2(MAY2_MEDIUM_TEXTURES) && surface_reads_point(m, slot, true);
        bool bends = may2(MAY2_PICKING_GLASS) && bounds_interior(m) && (slot == TEXTURE_SPECULAR_IOR || slot == TEXTURE_SPECULAR_WEIGHT);
        if (!(point || bends) || !material_bound(m, slot))
            continue;
        UvFootprint at[2] = { point ? finest[0] : uv[0], point ? finest[1] : uv[1] };
        material_feedback(m, slot, at);
    }
}

/// `S` whose hits report their texture feedback, where their context asks. A kernel resolves
/// through it only the hits that may report, so the others carry none of the code.
public struct FeedbackSurface<S : ISurfaces> : ISurfaces
{
    /// `S.surface`, reporting where the hit's context asks.
    static GSurface surface(SurfaceInput i, out float depth_offset, bool report)
    {
        return S.surface(i, depth_offset, report || (may2(MAY2_STREAMS) && i.context.feedback));
    }

    /// `S.pick`.
    static void pick(inout SurfaceInput i)
    {
        S.pick(i);
    }

    /// `S.emitter_surface`.
    static GSurface emitter_surface(SurfaceInput i)
    {
        return S.emitter_surface(i);
    }

    /// `S.coverage`.
    static float coverage(SurfaceInput i, bool presence, bool report)
    {
        return S.coverage(i, presence, report);
    }

    /// `S.coverage_reads`.
    static uint coverage_reads(SurfaceInput i)
    {
        return S.coverage_reads(i);
    }

    /// `S.normal_step`.
    static float normal_step(SurfaceInput i)
    {
        return S.normal_step(i);
    }
}

/// `S` whose alpha tests and presence layers' opacity report their texture feedback where their
/// context asks; its hits shade as `S`'s do. A kernel tests through it only the candidates and
/// pixels that may report, so the others carry none of the code.
public struct CoverageFeedback<S : ISurfaces> : ISurfaces
{
    /// `S.surface`.
    static GSurface surface(SurfaceInput i, out float depth_offset, bool report)
    {
        return S.surface(i, depth_offset, report);
    }

    /// `S.pick`.
    static void pick(inout SurfaceInput i)
    {
        S.pick(i);
    }

    /// `S.emitter_surface`.
    static GSurface emitter_surface(SurfaceInput i)
    {
        return S.emitter_surface(i);
    }

    /// `S.coverage`, reporting where the hit's context asks.
    static float coverage(SurfaceInput i, bool presence, bool report)
    {
        return S.coverage(i, presence, report || (may2(MAY2_STREAMS) && i.context.feedback));
    }

    /// `S.coverage_reads`.
    static uint coverage_reads(SurfaceInput i)
    {
        return S.coverage_reads(i);
    }

    /// `S.normal_step`.
    static float normal_step(SurfaceInput i)
    {
        return S.normal_step(i);
    }
}

// Color slot `slot`'s color from its factor `factor`: tinted by its texel `texel` where one was
// read, then times the vertex color stream's value `stream` where the slot reads the stream
// (`streamed`), as `surface_color` does.
float3 slot_color(MaterialGpu* m, uint slot, bool read, float3 texel, bool streamed, float3 stream, float3 factor)
{
    float3 c = read ? material_tint(m, slot, texel, factor) : factor;
    return streamed ? streamed_color(c, stream) : c;
}

// The standard surface: OpenPBR from the hit's `MaterialGpu` and its textures, but the flags of the
// lobes its weights turn on (`surface_lobes`) and the decals over the hit. Its `tangent_angle` is
// still measured from the hit's tangent: `Surfaces.surface` measures it on the final normal. `hit` is
// the hit's own material, which decides the wall and the hair whatever material the hit shows
// (`ISurface.pick`), and `unpicked` what else it keeps.
// With `report` it reports to the frame's texture feedback the level each streamed texture of the
// material wants where it is read, and those of the medium inside it at the point a path enters it.
// Slots a factor of 0 leaves unread report nothing, and slots a texel of 0 leaves unread report all
// the same.
GSurface standard_surface(SurfaceInput i, MaterialGpu* hit, Unpicked unpicked, out float depth_offset, bool report)
{
    depth_offset = 0.0;
    MaterialGpu* m = i.scene.materials + i.material;
    bool more = may2(MAY2_SURFACE_TEXTURES) && material_more(m);
    bool thin = (hit.flags & MATERIAL_THIN_WALLED) != 0;
    bool anisotropic = (m.flags & MATERIAL_ANISOTROPY) != 0;
    // Each scalar slot's texel, 1 where unbound as `material_texture` falls back to, and each
    // color slot's color: its factor, tinted by its texel where bound (`material_color`).
    float base_weight = 1.0, metalness = 1.0, specular_ior = 1.0, specular_weight = 1.0;
    float roughness = 1.0, diffuse_roughness = 1.0, transmission = 1.0, transmission_depth = 1.0;
    float subsurface_weight = 1.0, subsurface_radius = 1.0, coat = 1.0, coat_roughness = 1.0;
    float coat_ior = 1.0, coat_darkening = 1.0, coat_anisotropy = 1.0, fuzz_weight = 1.0;
    float fuzz_roughness = 1.0, thin_film_weight = 1.0, thin_film_thickness = 1.0;
    float thin_film_ior = 1.0, emission_luminance = 1.0, specular_anisotropy = 1.0;
    float subsurface_anisotropy = 1.0;
    float3 base_color = m.base_color;
    float3 specular_color = m.specular_color;
    float3 transmission_color = m.transmission_color;
    float3 subsurface_color = m.subsurface_color;
    float3 subsurface_radius_scale = m.subsurface_radius_scale;
    float3 coat_color = m.coat_color;
    float3 fuzz_color = m.fuzz_color;
    float3 emission = material_emission(m);
    float4 normal = float4(0.0);
    float4 coat_normal = float4(0.0);
    float2 tangent = float2(0.0);
    float2 coat_tangent = float2(0.0);
    // The emission slots read with no footprint where `surface_emission` does.
    UvFootprint finest[2] = { finest_footprint(i.uv[0]), finest_footprint(i.uv[1]) };
    // What light sampling draws stands for the emission read here, which then wants no more than the
    // hit's footprint.
    bool filtered = filtered_emission(i.context) || (may2(MAY2_PICKED_LIGHT) && unpicked.weighed);
    bool emission_finest = !filtered;

    // The mask lists only slots with a texture or vertex input. Bit zero is transmission
    // depth, which determines whether transmission color reads a texel.
    bool vertex = may2(MAY2_VERTEX_COLORS) && (m.flags & MATERIAL_VERTEX) != 0;
    // Without `more` or `vertex` the slot is transmission depth or one up to
    // TEXTURE_TRANSMISSION, so the cases past those are tested apart, where both fold away.
    bool wide = more || vertex;
    uint2 slots = m.surface_slots;
    uint2 shared = m.shared_slots;
    float4 texel = float4(0.0);
    [loop]
    while ((may2(MAY2_SURFACE_TEXTURES) || vertex) && any(slots != 0))
    {
        bool low = slots.x != 0;
        uint k = firstbitlow(low ? slots.x : slots.y) + (low ? 0 : 32);
        slots &= slots - uint2(low, !low);
        bool again = ((low ? shared.x : shared.y) >> (k & 31) & 1) != 0;
        uint slot = k == 0 ? TEXTURE_TRANSMISSION_DEPTH : k - 1;
        // What the vertex color stream multiplies the slot by, and whether it reads the stream.
        float3 stream = float3(1.0);
        bool streamed = false;
        if (vertex)
        {
            stream = surface_vertex(i, m, slot);
            streamed = slot_streams(m, slot);
        }
        bool bound = may2(MAY2_SURFACE_TEXTURES) && (more || k <= TEXTURE_TRANSMISSION + 1) && (!vertex || material_bound(m, slot));
        if (!bound && !vertex)
            continue;
        if (report && bound && !again)
        {
            bool point = surface_reads_point(m, slot, filtered);
            if (point || surface_reads(m, thin, slot, filtered))
            {
                UvFootprint wanted[2] = { reported_footprint(i.context, i.uv[0], point), reported_footprint(i.context, i.uv[1], point) };
                material_feedback(m, slot, wanted);
            }
        }
        bool read = slot != TEXTURE_OPACITY && slot != TEXTURE_DISPLACEMENT;
        if (wide)
        switch (slot)
        {
        case TEXTURE_DISPLACEMENT_U:
        case TEXTURE_DISPLACEMENT_V:
        case TEXTURE_TRANSMISSION_SCATTER:
        case TEXTURE_TRANSMISSION_SCATTER_ANISOTROPY:
        case TEXTURE_DISPERSION_SCALE:
        case TEXTURE_DISPERSION_ABBE:
            read = false;
            break;
        case TEXTURE_TRANSMISSION_COLOR:
            read = thin || m.transmission_depth * transmission_depth == 0.0;
            break;
        case TEXTURE_ANISOTROPY:
        case TEXTURE_TANGENT:
            read = anisotropic;
            break;
        case TEXTURE_COAT_TANGENT:
            read = m.coat_weight * coat > 0.0 && m.coat_anisotropy * coat_anisotropy > 0.0;
            break;
        default:
            break;
        }
        read = read && bound;
        if (!read && !vertex)
            continue;
        bool lit = slot == TEXTURE_EMISSION || slot == TEXTURE_EMISSION_LUMINANCE;
        float4 v = float4(1.0);
        if (read)
            v = material_shared_texture(m, slot, lit && emission_finest ? finest : i.uv, float4(1.0), again, texel);
        // A scalar the stream multiplies takes its texel, 1 where it reads none, times the stream.
        float scaled = v.x * stream.x;
        switch (slot)
        {
        case TEXTURE_BASE_COLOR: base_color = slot_color(m, slot, read, v.rgb, streamed, stream, base_color); break;
        case TEXTURE_METALNESS: metalness = scaled; break;
        case TEXTURE_SPECULAR_WEIGHT: specular_weight = scaled; break;
        case TEXTURE_ROUGHNESS: roughness = scaled; break;
        case TEXTURE_TRANSMISSION: transmission = scaled; break;
        case TEXTURE_TRANSMISSION_DEPTH: if (read) transmission_depth = v.x; break;
        case TEXTURE_SUBSURFACE_COLOR: subsurface_color = slot_color(m, slot, read, v.rgb, streamed, stream, subsurface_color); break;
        case TEXTURE_COAT: coat = scaled; break;
        case TEXTURE_EMISSION: emission = slot_color(m, slot, read, v.rgb, streamed, stream, emission); break;
        case TEXTURE_NORMAL: if (read) normal = v; break;
        default: break;
        }
        if (wide)
        switch (slot)
        {
        case TEXTURE_BASE_WEIGHT: base_weight = scaled; break;
        case TEXTURE_SPECULAR_IOR: specular_ior = scaled; break;
        case TEXTURE_SPECULAR_COLOR: specular_color = slot_color(m, slot, read, v.rgb, streamed, stream, specular_color); break;
        case TEXTURE_DIFFUSE_ROUGHNESS: diffuse_roughness = scaled; break;
        case TEXTURE_TRANSMISSION_COLOR: transmission_color = slot_color(m, slot, read, v.rgb, streamed, stream, transmission_color); break;
        case TEXTURE_SUBSURFACE_WEIGHT: subsurface_weight = scaled; break;
        case TEXTURE_SUBSURFACE_RADIUS: subsurface_radius = scaled; break;
        case TEXTURE_SUBSURFACE_RADIUS_SCALE: if (read) subsurface_radius_scale = material_tint(m, slot, v.rgb, subsurface_radius_scale); break;
        case TEXTURE_SUBSURFACE_ANISOTROPY: if (read) subsurface_anisotropy = v.x; break;
        case TEXTURE_COAT_COLOR: coat_color = slot_color(m, slot, read, v.rgb, streamed, stream, coat_color); break;
        case TEXTURE_COAT_ROUGHNESS: coat_roughness = scaled; break;
        case TEXTURE_COAT_IOR: coat_ior = scaled; break;
        case TEXTURE_COAT_DARKENING: coat_darkening = scaled; break;
        case TEXTURE_COAT_ANISOTROPY: coat_anisotropy = scaled; break;
        case TEXTURE_FUZZ_WEIGHT: fuzz_weight = scaled; break;
        case TEXTURE_FUZZ_COLOR: fuzz_color = slot_color(m, slot, read, v.rgb, streamed, stream, fuzz_color); break;
        case TEXTURE_FUZZ_ROUGHNESS: fuzz_roughness = scaled; break;
        case TEXTURE_THIN_FILM_WEIGHT: thin_film_weight = scaled; break;
        case TEXTURE_THIN_FILM_THICKNESS: thin_film_thickness = scaled; break;
        case TEXTURE_THIN_FILM_IOR: thin_film_ior = scaled; break;
        case TEXTURE_EMISSION_LUMINANCE: emission_luminance = scaled; break;
        case TEXTURE_ANISOTROPY: specular_anisotropy = scaled; break;
        case TEXTURE_COAT_NORMAL: if (read) coat_normal = v; break;
        case TEXTURE_TANGENT: if (read) tangent = v.xy; break;
        case TEXTURE_COAT_TANGENT: if (read) coat_tangent = v.xy; break;
        default: break;
        }
    }

    BsdfParams p;
    p.base_color = m.base_weight * base_weight * base_color;
    p.metalness = m.metalness * metalness;
    p.specular_ior = m.specular_ior * specular_ior;
    p.specular_color = specular_color;
    p.specular_weight = m.specular_weight * specular_weight;
    // The weight changes the IOR that light bends by.
    if (may2(MAY2_PICKING_GLASS) && unpicked.solid)
    {
        p.specular_ior = unpicked.ior;
        p.specular_weight = unpicked.weight;
    }
    p.specular_roughness = m.specular_roughness * roughness;
    p.diffuse_roughness = m.diffuse_roughness * diffuse_roughness;
    p.transmission_weight = m.transmission_weight * transmission;
    // OpenPBR: at a depth of 0 the color "acts as a constant (on-surface) transmission tint".
    float depth = m.transmission_depth * transmission_depth;
    p.transmission_color = thin || depth == 0.0 ? transmission_color : float3(1.0);
    p.subsurface_weight = m.subsurface_weight * subsurface_weight;
    p.subsurface_color = subsurface_color;
    p.subsurface_anisotropy = m.subsurface_scatter_anisotropy * subsurface_anisotropy;
    p.subsurface_radius = m.subsurface_radius * subsurface_radius * subsurface_radius_scale;
    p.coat_weight = m.coat_weight * coat;
    p.coat_color = coat_color;
    p.coat_roughness = m.coat_roughness * coat_roughness;
    p.coat_ior = m.coat_ior * coat_ior;
    p.coat_darkening = m.coat_darkening * coat_darkening;
    p.fuzz_weight = m.fuzz_weight * fuzz_weight;
    p.fuzz_color = fuzz_color;
    p.fuzz_roughness = m.fuzz_roughness * fuzz_roughness;
    p.thin_film_weight = m.thin_film_weight * thin_film_weight;
    p.thin_film_thickness = m.thin_film_thickness * thin_film_thickness;
    p.thin_film_ior = m.thin_film_ior * thin_film_ior;
    p.emission = emission_luminance * emission;
    if (may2(MAY2_PICKED_LIGHT) && unpicked.weighed)
        p.emission = unpicked.light;

    GSurface s = GSurface();
    s.normal = may2(MAY2_SURFACE_TEXTURES) && material_bound(m, TEXTURE_NORMAL) ? material_texel_normal(i, m, TEXTURE_NORMAL, normal) : i.normal;
    s.geometric_normal = i.geometric_normal;
    p.specular_anisotropy = 0.0;
    p.tangent_angle = 0.0;
    p.flags = thin ? BSDF_THIN_WALLED : 0;
    if (anisotropic)
    {
        p.specular_anisotropy = m.specular_anisotropy * specular_anisotropy;
        float direction = more && material_bound(m, TEXTURE_TANGENT) ? material_texel_direction(m, TEXTURE_TANGENT, tangent) : 0.0;
        p.tangent_angle = m.specular_rotation + direction;
        p.flags |= BSDF_ANISOTROPY;
    }
    p.coat_normal = i.normal;
    if (more && material_bound(m, TEXTURE_COAT_NORMAL))
        p.coat_normal = material_texel_normal(i, m, TEXTURE_COAT_NORMAL, coat_normal);
    p.coat_anisotropy = m.coat_anisotropy * coat_anisotropy;
    p.coat_tangent_angle = 0.0;
    if (p.coat_weight > 0.0 && p.coat_anisotropy > 0.0)
    {
        float direction = more && material_bound(m, TEXTURE_COAT_TANGENT) ? material_texel_direction(m, TEXTURE_COAT_TANGENT, coat_tangent) : 0.0;
        p.coat_tangent_angle = surface_tangent_angle(i.coat_tangent, p.coat_normal, m.coat_rotation + direction);
    }
    s.flags = (m.flags & MATERIAL_UNLIT) != 0 ? GBUFFER_UNLIT : 0;
    if (may2(MAY2_STRANDS) && may2(MAY2_HAIR) && (hit.flags & MATERIAL_HAIR) != 0 && any(i.strand != 0.0))
    {
        s.flags |= GBUFFER_HAIR;
        s.strand = i.strand;
    }
    s.bsdf = p;
    return s;
}

// The plain part of `g`.
PlainSurface plain_surface(GSurface g)
{
    PlainSurface s;
    s.base_color = g.bsdf.base_color;
    s.metalness = g.bsdf.metalness;
    s.specular_color = g.bsdf.specular_color;
    s.specular_weight = g.bsdf.specular_weight;
    s.specular_roughness = g.bsdf.specular_roughness;
    s.specular_ior = g.bsdf.specular_ior;
    s.diffuse_roughness = g.bsdf.diffuse_roughness;
    s.normal = g.normal;
    s.geometric_normal = g.geometric_normal;
    s.own = float4(0.0);
    return s;
}

void set_plain_surface(inout GSurface g, PlainSurface s)
{
    g.bsdf.base_color = s.base_color;
    g.bsdf.metalness = s.metalness;
    g.bsdf.specular_color = s.specular_color;
    g.bsdf.specular_weight = s.specular_weight;
    g.bsdf.specular_roughness = s.specular_roughness;
    g.bsdf.specular_ior = s.specular_ior;
    g.bsdf.diffuse_roughness = s.diffuse_roughness;
    g.normal = s.normal;
    g.geometric_normal = s.geometric_normal;
}

// The surface of a hit that a linked type shades, before its plain part and its lobes: every
// lobe off, with the thin wall of the hit's own material `hit`.
GSurface unlobed_surface(SurfaceInput i, MaterialGpu* hit)
{
    GSurface g = GSurface();
    g.bsdf.transmission_color = float3(1.0);
    g.bsdf.coat_color = float3(1.0);
    g.bsdf.coat_ior = 1.5;
    g.bsdf.coat_normal = i.normal;
    if ((hit.flags & MATERIAL_THIN_WALLED) != 0)
        g.bsdf.flags |= BSDF_THIN_WALLED;
    return g;
}

// Sets the flags of the lobes `g`'s weights turn on and clears the others': the coat, with a
// frame of its own where it is anisotropic or its normal is not the surface's, fuzz and thin
// film.
void surface_lobes(inout GSurface g)
{
    uint flags = g.bsdf.flags & ~(BSDF_COAT | BSDF_COAT_FRAME | BSDF_FUZZ | BSDF_THIN_FILM);
    if (g.bsdf.coat_weight > 0.0)
    {
        flags |= BSDF_COAT;
        if (g.bsdf.coat_anisotropy > 0.0 || any(g.bsdf.coat_normal != g.normal))
            flags |= BSDF_COAT_FRAME;
    }
    if (g.bsdf.fuzz_weight > 0.0)
        flags |= BSDF_FUZZ;
    if (g.bsdf.thin_film_weight > 0.0)
        flags |= BSDF_THIN_FILM;
    g.bsdf.flags = flags;
}
