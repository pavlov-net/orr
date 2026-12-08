// What `hit_inline` and `hit_records` share: the rays both trace and what each found.
module hit_rays;

import orr_shaders.abi;
import orr_shaders.trace;
import orr_scene.hit;
import orr_scene.candidates;

// One ray: a path ray under `policy` or a shadow ray in `mode`.
public struct RayIn
{
    float3 origin;
    float t_max;
    float3 dir;                 // unit
    uint mask;                  // a path ray's in the low byte, a shadow ray's in the next
    uint policy;                // COVER_*
    uint presence;              // PRESENCE_*
    uint seed;
    uint mode;                  // SHADOW_*
    uint flags;                 // a shadow ray's ray flags; a path ray takes their micromap bit
    uint _pad0;
    uint _pad1;
    uint _pad2;
}

// A path ray's committed hit.
public struct PathOut
{
    uint hit;
    float t;
    uint instance;
    uint primitive;
    uint geometry;
    uint class_id;              // the record's or the inline hit's
    // Of a triangle hit under a policy other than COVER_STACK: its section material and its
    // geometric normal, as `hit_geometry` gives them inline and the boundary step from the hit
    // object; MATERIAL_NONE and 0 otherwise.
    uint material;
    uint _pad0;
    float3 normal;
    uint _pad1;
}

// With the inline handler's SHADOW_* flags: the ray counts more candidates than an inline shadow
// trace takes (SHADOW_CANDIDATES).
[Host] public static const uint SHADOW_DEEP = 1 << 15;

// What a shadow ray lets through: the product, SHADOW_* flags as the pipeline sets them, and the
// hit the AS committed.
public struct ShadowOut
{
    float3 product;
    uint flags;
    uint committed_class;       // ~0 for none
    float committed_t;
    uint crossed;               // the inline handler's dielectric crossings
    uint _pad0;
}

public struct HitRaysRoot
{
    SceneRoot* scene;
    ViewConstants* view;
    RayIn* rays;
    PathOut* paths;
    ShadowOut* shadows;
    uint count;
    uint depth;                 // the hit context's
    float cone_width;
    float cone_spread;
    uint _pad0;
    uint _pad1;
}

public HitContext context(HitRaysRoot root)
{
    RayCone cone = { root.cone_width, root.cone_spread };
    return hit_context(HIT_SECONDARY, root.depth, cone, 0.0);
}

// A shadow ray's state as the path pipeline's shadow rays start it, whose candidates take a
// shadow ray's context at the root's depth.
public ShadowCover shadow_cover_of(HitRaysRoot root, RayIn r)
{
    return shadow_cover(r.mode, shadow_mask(r), root.depth, false);
}

public RayDesc ray_of(RayIn r)
{
    RayDesc d;
    d.Origin = r.origin;
    d.Direction = r.dir;
    d.TMin = 0.0;
    d.TMax = r.t_max;
    return d;
}

public uint path_mask(RayIn r)
{
    return r.mask & 0xff;
}

public uint path_flags(RayIn r)
{
    return r.flags & RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE;
}

public uint shadow_mask(RayIn r)
{
    return (r.mask >> 8) & 0xff;
}

public PathCover path_cover_of(HitRaysRoot root, RayIn r)
{
    return new_path_cover(path_mask(r), r.policy, r.presence, r.seed, context(root));
}

public PathOut path_out(Hit h)
{
    PathOut o = PathOut();
    o.hit = h.hit ? 1 : 0;
    o.t = h.hit ? h.t : 0.0;
    o.instance = h.instance_index;
    o.primitive = h.primitive_index;
    o.geometry = h.geometry_index;
    o.class_id = h.class_id;
    o.material = MATERIAL_NONE;
    return o;
}

