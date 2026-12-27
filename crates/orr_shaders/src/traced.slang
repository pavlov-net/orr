// What hit shaders read of a hit that `orr_shaders.pipeline` hands them in memory, in the forms of
// it whose hits are plain data.
module traced;

import orr_shaders.hits;

/// The kinds `orr_shaders.pipeline` keeps in place of a hit's, which is 0 to 127 for a procedural hit,
/// HIT_KIND_TRIANGLE_FRONT_FACE or HIT_KIND_TRIANGLE_BACK_FACE for a triangle, and 0x82 for a linear
/// swept sphere.
public static const uint TRACED_MISS = 0x80;
public static const uint TRACED_NOTHING = 0x81;

/// A hit as a form of `orr_shaders.pipeline` keeps it.
public interface ITracedHit
{
    /// The launch index of the running shader.
    static uint3 launch();
    uint instance_index();
    uint custom_index();
    uint geometry_index();
    uint primitive_index();
    /// -1 outside cluster geometry.
    int cluster_id();
    uint hit_kind();
    float t();
    /// The first 8 bytes of the attributes: a triangle hit's barycentrics.
    float2 barycentrics();
    float3 world_origin();
    float3 world_direction();
    float3 object_origin();
    float3 object_direction();
    float3[3] corners();
    float3x3 object_to_world();
}

/// The attributes of a triangle hit: its barycentrics, and the hit, which `TracedTriangle` reads.
public struct TracedAttributes<H : ITracedHit>
{
    public H hit;

    public property float2 barycentrics
    {
        get
        {
            return hit.barycentrics();
        }
    }
}

/// A hit as a closest-hit or any-hit shader of a triangle group reads it: on a triangle, or where
/// `SWEPT` on a linear swept sphere too.
public struct TracedTriangle<H : ITracedHit, let SWEPT : bool> : IHit
{
    public TracedAttributes<H> attributes;

    public bool triangle()
    {
        uint kind = attributes.hit.hit_kind();
        return !SWEPT || kind == HIT_KIND_TRIANGLE_FRONT_FACE || kind == HIT_KIND_TRIANGLE_BACK_FACE;
    }

    public uint3 launch()
    {
        return H.launch();
    }

    public uint instance_index()
    {
        return attributes.hit.instance_index();
    }

    public uint custom_index()
    {
        return attributes.hit.custom_index();
    }

    public uint geometry_index()
    {
        return attributes.hit.geometry_index();
    }

    public uint primitive_index()
    {
        return attributes.hit.primitive_index();
    }

    public int cluster_id()
    {
        return attributes.hit.cluster_id();
    }

    public float t()
    {
        return attributes.hit.t();
    }

    public float2 barycentrics()
    {
        return triangle() ? attributes.hit.barycentrics() : float2(0.0);
    }

    public bool front_face()
    {
        return attributes.hit.hit_kind() == HIT_KIND_TRIANGLE_FRONT_FACE;
    }

    public float3 world_origin()
    {
        return attributes.hit.world_origin();
    }

    public float3 world_direction()
    {
        return attributes.hit.world_direction();
    }

    public float3 object_origin()
    {
        return attributes.hit.object_origin();
    }

    public float3 object_direction()
    {
        return attributes.hit.object_direction();
    }

    public float3 corner(uint i)
    {
        if (triangle())
            return attributes.hit.corners()[i];
        return i == 0 ? object_origin() + t() * object_direction() : float3(0.0);
    }

    public float3x3 object_to_world()
    {
        return attributes.hit.object_to_world();
    }
}

/// What an intersection shader, and the any-hit and closest-hit shaders of a group with one, read
/// of the ray and of the candidate or hit. `t` is the candidate's distance in an any-hit shader, the
/// hit's in a closest-hit shader and the nearest hit's so far in an intersection shader.
public struct TracedRay<H : ITracedHit>
{
    H hit;
    float nearest; // the ray's TMin, in an any-hit or intersection

    public __init(H hit, float t_min)
    {
        this.hit = hit;
        this.nearest = t_min;
    }

    public uint3 launch()
    {
        return H.launch();
    }

    public uint instance_index()
    {
        return hit.instance_index();
    }

    public uint custom_index()
    {
        return hit.custom_index();
    }

    public uint geometry_index()
    {
        return hit.geometry_index();
    }

    public uint primitive_index()
    {
        return hit.primitive_index();
    }

    public float t_min()
    {
        return nearest;
    }

    public float t()
    {
        return hit.t();
    }

    public float3 world_origin()
    {
        return hit.world_origin();
    }

    public float3 world_direction()
    {
        return hit.world_direction();
    }

    public float3 object_origin()
    {
        return hit.object_origin();
    }

    public float3 object_direction()
    {
        return hit.object_direction();
    }
}
