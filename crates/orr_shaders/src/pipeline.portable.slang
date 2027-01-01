// The form of `orr_shaders.pipeline` (`pipeline.slang`, whose comments cover what the forms share)
// for Vulkan devices without `CLUSTER_STRUCTURES`, which are taken to have no hit objects either.
//
// A trace's closest-hit shader only writes the hit down, as a `Traced` in the ray's payload, and its
// miss shader that it missed. Invoking a `Traced` traces a ray that misses everything, whose miss
// shader is the hit's own: the build makes a miss shader of each closest-hit entry. As a miss shader
// it may trace in turn, which a callable may not. The build wraps the other entries too
// (`orr_shaders::build`'s portable templates), which lets them and the rays of a pipeline share one
// payload type, `Carried`, and has any-hit shaders asked about the triangles their geometry's
// opacity leaves to them. What wrappers, `orr_gpu` and this module agree on:
//
// - Miss record 0 is the one that writes a miss down, `orr_record_miss`. The pipeline's own misses
//   follow it, and then its closest-hits.
// - A hit record's handle is the group's, then HIT_HANDLE_WORDS words whose first is the miss record
//   of its closest-hit, 0 for none. The group's closest-hit shader is `orr_record_hit`, and its
//   any-hit shader `orr_decide` where it has none of its own. A triangle's record that runs no
//   shader has the handle of a group of those two, as one of zeros would not write the hit down.
// - A raygen's record data starts with the launch's `PipelineTables`.
module pipeline;

import orr_shaders.abi;
import orr_shaders.debug;
import orr_shaders.features;
import orr_shaders.math;
import orr_shaders.trace;
import orr_shaders.traced;
__exported import orr_shaders.hits;
__exported import orr_shaders.payload;

static const uint HANDLE_BYTES = 32;
static const uint HIT_HANDLE_WORDS = 4;
static const uint RECORD_MISS = 0;

/// What the device hands the wrappers of any-hit and closest-hit shaders.
public typealias DeviceAttributes = BuiltInTriangleIntersectionAttributes;
/// The attributes of a triangle hit.
public typealias TriangleAttributes = TracedAttributes<Traced>;

/// The attributes a triangle group's entries take for `hit`.
public TriangleAttributes triangle_attributes(Traced hit)
{
    TriangleAttributes a = { hit };
    return a;
}

/// Where a launch's records are.
public struct PipelineTables
{
    uint64_t hits;
    uint64_t misses;
    uint hit_stride;
    uint miss_stride;
    Tlas nothing; ///< an empty structure
    uint miss_count; ///< of the pipeline's own misses
    uint reserved0;
    PipelineTables* address; ///< its own
}

/// The payload of every ray.
public struct Carried
{
    uint4 words; ///< the `Payload` the caller of the trace or invoke passes
    uint flags;  ///< the trace's
    Traced hit;
    uint64_t tables; ///< a `PipelineTables`: NVIDIA's compiler crashes on a pointer in a payload
}

public struct Traced : ITracedHit
{
    uint index; // the hit or miss record's
    float distance;
    uint instance;
    uint custom; // 24 bits, with the kind (TRACED_* or a hit kind) in the top byte
    uint2 attribute_words;
    uint geometry;
    uint primitive;
    int cluster;
    float3 origin;
    float3 direction;
    float3 instance_origin;
    float3 instance_direction;
    float3 triangle_corners[3];
    uint64_t tlas;

    static uint3 launch()
    {
        return DispatchRaysIndex();
    }

    uint kind()
    {
        return custom >> 24;
    }

    bool hit()
    {
        return kind() < TRACED_MISS || kind() > TRACED_NOTHING;
    }

    bool miss()
    {
        return kind() == TRACED_MISS;
    }

    bool empty()
    {
        return kind() == TRACED_NOTHING;
    }

    float t()
    {
        return distance;
    }

    uint instance_index()
    {
        Tlas t = { tlas };
        return t.ptlas_instance(instance);
    }

    uint custom_index()
    {
        return custom & 0xffffff;
    }

    uint geometry_index()
    {
        return geometry;
    }

    uint primitive_index()
    {
        return primitive;
    }

    int cluster_id()
    {
        return cluster;
    }

    uint hit_kind()
    {
        return kind();
    }

    float2 barycentrics()
    {
        return asfloat(attribute_words);
    }

    // A procedural hit's attributes, as its intersection reported them.
    A attributes<A>()
    {
        return reinterpret<A>(attribute_words);
    }

    float3[3] corners()
    {
        return triangle_corners;
    }

    float3 world_origin()
    {
        return origin;
    }

    float3 world_direction()
    {
        return direction;
    }

    float3 object_origin()
    {
        return instance_origin;
    }

    float3 object_direction()
    {
        return instance_direction;
    }

    float3x3 object_to_world()
    {
        float4* rows = (float4*)instance_record(tlas, instance);
        return float3x3(rows[0].xyz, rows[1].xyz, rows[2].xyz);
    }

    uint record_index()
    {
        return index;
    }

    [mutating]
    void set_record_index(uint index)
    {
        this.index = index;
    }

    T record<T>()
    {
        return *(T*)(miss() ? record_address() + HANDLE_BYTES : pipeline_record_data(record_address()));
    }

    uint64_t record_address()
    {
        PipelineTables t = orr_tables;
        if (miss())
            return t.misses + uint64_t(miss_record(index)) * t.miss_stride;
        return t.hits + uint64_t(index) * t.hit_stride;
    }

    // The miss record `invoke` runs, RECORD_MISS for none.
    uint shader()
    {
        if (empty())
            return RECORD_MISS;
        if (miss())
            return index < orr_tables.miss_count ? miss_record(index) : RECORD_MISS;
        return *(uint*)(record_address() + HANDLE_BYTES);
    }

    // Nothing here: threads run where they are.
    void reorder()
    {
    }

    void reorder(uint hint, uint bits)
    {
    }

    void invoke<P>(inout P payload)
    {
        payload_fits<P>();
        uint runs = shader();
        if (runs == RECORD_MISS)
            return;
        RayDesc ray;
        ray.Origin = origin;
        ray.Direction = direction;
        ray.TMin = 0.0;
        ray.TMax = distance;
        Carried c = carry(payload);
        c.hit = this;
        TraceRay(orr_tables.nothing.get(), RAY_FLAG_NONE, 0, 0, 0, runs, ray, c);
        payload = c.payload<P>();
    }
}

uint miss_record(uint index)
{
    return 1 + index;
}

// Instance `instance` of the TLAS at `tlas`, a VkAccelerationStructureInstanceKHR.
uint* instance_record(uint64_t tlas, uint instance)
{
    return (uint*)(*(uint64_t*)(tlas + 40) + 64 * uint64_t(instance));
}

// The launch's tables, in a stage that may trace or invoke.
static PipelineTables orr_tables;
// The hit `RayBuiltIns` reads: the candidate of an any-hit, the hit of a closest-hit.
static Traced orr_hit;
// The ray's TMin, in an any-hit.
static float orr_t_min = 0;
// An any-hit's decision (ANY_HIT_*).
static uint orr_decision = ANY_HIT_ACCEPT;

public extension Carried
{
    /// The caller's payload.
    public P payload<P>()
    {
        return reinterpret<P>(words);
    }

    /// Hands the caller its payload back as `payload`.
    [mutating]
    public void keep<P>(P payload)
    {
        words = reinterpret<uint4>(payload);
    }
}

Carried carry<P>(P payload)
{
    Carried c;
    c.keep(payload);
    c.flags = 0;
    c.tables = uint64_t(orr_tables.address);
    return c;
}

// Coherent uint4 accesses require 16-byte alignment. Path buffers keep that
// alignment at every word offset, including across shader calls.
[ForceInline]
public uint4 load_coherent(uint4* p)
{
    return spirv_asm {
        OpCapability VulkanMemoryModelDeviceScope;
        result : $$uint4 = OpLoad $p Aligned|MakePointerVisible|NonPrivatePointer !16 $(1u);
    };
}

[ForceInline]
public void store_coherent(uint4* p, uint4 v)
{
    spirv_asm {
        OpCapability VulkanMemoryModelDeviceScope;
        OpStore $p $v Aligned|MakePointerAvailable|NonPrivatePointer !16 $(1u);
    };
}

[ForceInline]
public T load_coherent<T>(T* p)
{
    return spirv_asm {
        OpCapability VulkanMemoryModelDeviceScope;
        result : $$T = OpLoad $p Aligned|MakePointerVisible|NonPrivatePointer !4 $(1u);
    };
}

[ForceInline]
public void store_coherent<T>(T* p, T v)
{
    spirv_asm {
        OpCapability VulkanMemoryModelDeviceScope;
        OpStore $p $v Aligned|MakePointerAvailable|NonPrivatePointer !4 $(1u);
    };
}

public uint3 launch_index()
{
    return DispatchRaysIndex();
}

public uint3 launch_size()
{
    return DispatchRaysDimensions();
}

public bool launch_inside()
{
    return true;
}

// These set what the wrapper does once its entry returns, so each is its shader's last act.
public void any_hit_decides(uint d)
{
    orr_decision = d;
}

public void ignore_hit()
{
    orr_decision = ANY_HIT_IGNORE;
}

public void report_hit<A>(float t, uint kind, A a)
{
    DeviceAttributes words;
    words.barycentrics = asfloat(reinterpret<uint2>(a));
    ReportHit(t, kind, words);
}

public void trace<P>(Tlas tlas, uint flags, uint mask, uint ray_type, uint ray_types, uint miss, RayDesc ray, inout P payload)
{
    Traced h = trace_hit(tlas, flags, mask, ray_type, ray_types, miss, ray, payload);
    if ((flags & RAY_FLAG_SKIP_CLOSEST_HIT_SHADER) == 0 || h.miss())
        h.invoke(payload);
}

public Traced trace_hit<P>(Tlas tlas, uint flags, uint mask, uint ray_type, uint ray_types, uint miss, RayDesc ray, inout P payload)
{
    payload_fits<P>();
    Carried c = carry(payload);
    c.flags = flags;
    c.hit = traced_along(ray, tlas.address);
    // The closest-hit shader writes the hit down. An any-hit shader turns away what the culling flag
    // would, which the opacity of a cluster's geometry doesn't say (`any_hit_begin`).
    uint device_flags = flags & ~(RAY_FLAG_SKIP_CLOSEST_HIT_SHADER | RAY_FLAG_CULL_NON_OPAQUE);
    if (!MICROMAPS)
        device_flags &= ~RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE;
    TraceRay(tlas.get(), device_flags, mask, ray_type, ray_types, RECORD_MISS, ray, c);
    payload = c.payload<P>();
    Traced h = c.hit;
    if (h.miss())
        h.index = miss;
    else
        h.index = (instance_record(tlas.address, h.instance)[13] & 0xffffff) + h.geometry * (ray_types & 15) + (ray_type & 15);
    return h;
}

// A hit of `ray` through the structure at `tlas`, but for its place.
Traced traced_along(RayDesc ray, uint64_t tlas)
{
    Traced h = {};
    h.distance = ray.TMax;
    h.origin = ray.Origin;
    h.direction = ray.Direction;
    h.cluster = -1;
    h.tlas = tlas;
    return h;
}

public Traced traced_miss(uint miss, RayDesc ray)
{
    Traced h = traced_along(ray, 0);
    h.index = miss;
    h.custom = TRACED_MISS << 24;
    return h;
}

public Traced traced_nothing()
{
    Traced h = {};
    h.custom = TRACED_NOTHING << 24;
    return h;
}

public void call<D>(uint index, inout D data)
{
    CallShader(index, data);
}

// Nothing here: threads run where they are.
public void reorder(uint hint, uint bits)
{
}

public void reorder_invoke<P>(Traced h, inout P payload)
{
    h.invoke(payload);
}

public static const bool UNIFORM_REORDER = false;

public bool group_any(bool live)
{
    return live;
}

public uint group_count(bool live)
{
    return live ? 1 : 0;
}

// What only a form with UNIFORM_REORDER holds something in.
public struct KeptTraced
{
    uint4 w0;
    uint4 w1;
}

public KeptTraced keep_traced(Traced h)
{
    if (ASSERTS)
        abort("keep_traced without UNIFORM_REORDER");
    return KeptTraced();
}

public Traced kept_traced(Tlas tlas, RayDesc ray, KeptTraced k)
{
    if (ASSERTS)
        abort("kept_traced without UNIFORM_REORDER");
    return traced_nothing();
}

public void launch_as(uint3 index)
{
    if (ASSERTS)
        abort("launch_as without UNIFORM_REORDER");
}

// Such a device has no linear swept spheres.
public typealias TriangleHit = TracedTriangle<Traced, false>;
public typealias BuiltInHit = TracedTriangle<Traced, false>;
public typealias RayBuiltIns = TracedRay<Traced>;

public RayBuiltIns ray_builtins()
{
    return RayBuiltIns(orr_hit, orr_t_min);
}

// The other shaders have the structure from the payload, which an intersection shader can't read.
public RayBuiltIns intersection_builtins(Tlas tlas)
{
    Traced h = built_in_hit();
    h.tlas = tlas.address;
    return RayBuiltIns(h, RayTMin());
}

// The wrappers call these.

/// Before a raygen's entry.
public void raygen_begin(PipelineTables tables)
{
    orr_tables = tables;
}

/// Before a closest-hit's or miss shader's entry.
public Traced stage_begin(Carried c)
{
    orr_tables = *(PipelineTables*)c.tables;
    orr_hit = c.hit;
    return c.hit;
}

/// The address of the data of the hit record at `record`.
public uint64_t pipeline_record_data(uint64_t record)
{
    return record + HANDLE_BYTES + 4 * HIT_HANDLE_WORDS;
}

// What the built-ins say of the candidate or hit but its attributes and, for a triangle of a
// cluster, its place in it.
Traced built_in_hit()
{
    Traced h = {};
    h.distance = RayTCurrent();
    h.instance = InstanceIndex();
    h.custom = InstanceID();
    h.geometry = GeometryIndex();
    h.primitive = PrimitiveIndex();
    h.cluster = -1;
    h.origin = WorldRayOrigin();
    h.direction = WorldRayDirection();
    h.instance_origin = ObjectRayOrigin();
    h.instance_direction = ObjectRayDirection();
    return h;
}

// As above, with the attributes, for a ray of flags `flags` through the structure at `tlas`; `opaque`
// is whether a cluster's triangle is to it.
Traced built_in_hit(DeviceAttributes a, uint64_t tlas, uint flags, out bool opaque)
{
    uint kind = HitKind();
    Traced h = built_in_hit();
    h.custom |= kind << 24;
    h.attribute_words = asuint(a.barycentrics);
    h.tlas = tlas;
    opaque = false;
    if (kind == HIT_KIND_TRIANGLE_FRONT_FACE || kind == HIT_KIND_TRIANGLE_BACK_FACE)
    {
        Tlas structure = { tlas };
        ClusterTriangle at = structure.cluster_triangle(h.instance, h.geometry, h.primitive);
        h.cluster = at.cluster_id;
        h.primitive = at.triangle;
        opaque = at.opaque_to(flags);
        for (uint i = 0; i < 3; i++)
            h.triangle_corners[i] = HitTriangleVertexPosition(i);
    }
    return h;
}

/// Before an any-hit's entry: the candidate in `hit`, and whether it is the entry's to decide. A
/// cluster's opaque triangle may lie in a geometry that is not.
public bool any_hit_begin(Carried c, DeviceAttributes a, out Traced hit)
{
    bool opaque;
    hit = built_in_hit(a, c.hit.tlas, c.flags, opaque);
    orr_hit = hit;
    orr_t_min = RayTMin();
    if (opaque)
    {
        orr_decision = (c.flags & RAY_FLAG_CULL_OPAQUE) != 0 ? ANY_HIT_IGNORE : ANY_HIT_ACCEPT;
        return false;
    }
    orr_decision = (c.flags & RAY_FLAG_CULL_NON_OPAQUE) != 0 ? ANY_HIT_IGNORE : ANY_HIT_ACCEPT;
    return orr_decision == ANY_HIT_ACCEPT;
}

/// The last act of an any-hit's wrapper: what its entry decided.
[ForceInline]
public void any_hit_end()
{
    if (orr_decision == ANY_HIT_END)
        AcceptHitAndEndSearch();
    if (orr_decision == ANY_HIT_IGNORE)
        IgnoreHit();
}

/// The body of the closest-hit shader of every group.
public void write_hit(inout Carried c, DeviceAttributes a)
{
    bool opaque;
    c.hit = built_in_hit(a, c.hit.tlas, c.flags, opaque);
}

/// The body of miss record 0's shader.
public void write_miss(inout Carried c)
{
    c.hit.custom = TRACED_MISS << 24;
}
