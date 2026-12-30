// Ray tracing pipeline shaders. This is the only module that names `TraceRay`, `HitObject`,
// `CallShader`, `ReorderThread` and the other intrinsics of the pipeline's stages, as `trace` is
// for `RayQuery`. Two other forms, which declare the same public names, load in its place:
// `pipeline.metal.slang`, the compute form for Metal, which has no such pipelines; and
// `pipeline.portable.slang`, for Vulkan devices whose pipelines have no hit objects.
//
// Every stage of a pipeline declares its root with `ORR_ROOT_INLINE`, over one root type.
// A shader's record data is its entry's `uniform` parameters: Slang places them in the shader
// record after the group handle, and the build reports their extent as the entry's
// `record_bytes`. A raygen reads a traced hit's record data before invoking it with
// `Traced.record`.
//
// The trace's `ray_type` and `ray_types` are the hit record offset and stride a hit's record is
// chosen by, `instance contribution + geometry index * ray_types + ray_type`; only their low
// four bits count.
//
// Memory one shader writes and another reads after a trace, invoke, call or reorder between
// them goes through `load_coherent` and `store_coherent`, at device scope: on NVIDIA's driver
// a plain access, and one coherent at shader call scope (GLSL's `shadercallcoherent`), can
// read what the memory held before a store a callable made ahead of a reorder.
module pipeline;

import orr_shaders.abi;
import orr_shaders.debug;
import orr_shaders.features;
import orr_shaders.math;
import orr_shaders.trace;
__exported import orr_shaders.hits;
__exported import orr_shaders.payload;

/// The attributes of a triangle hit; an intersection shader reports its own type.
public typealias TriangleAttributes = BuiltInTriangleIntersectionAttributes;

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

/// Loads `*p` as another shader of the path stored it, made visible at device scope.
[ForceInline]
public T load_coherent<T>(T* p)
{
    return spirv_asm {
        OpCapability VulkanMemoryModelDeviceScope;
        result : $$T = OpLoad $p Aligned|MakePointerVisible|NonPrivatePointer !4 $(1u);
    };
}

/// Stores `v` to `*p` for the other shaders of the path, made available at device scope.
[ForceInline]
public void store_coherent<T>(T* p, T v)
{
    spirv_asm {
        OpCapability VulkanMemoryModelDeviceScope;
        OpStore $p $v Aligned|MakePointerAvailable|NonPrivatePointer !4 $(1u);
    };
}

// `flags` with `orr_shaders.trace`'s RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE, which pipelines see
// only when created for micromaps, and builds without micromaps drop.
[ForceInline]
uint ray_flags(uint flags)
{
    if (!MICROMAPS)
        return flags & ~RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE;
    if ((flags & RAY_FLAG_FORCE_OPACITY_MICROMAP_2_STATE) != 0)
    {
        spirv_asm
        {
            OpCapability RayTracingOpacityMicromapKHR;
            OpExtension "SPV_KHR_opacity_micromap"
        };
    }
    return flags;
}

/// The thread's index in the launch, in any shader of the pipeline.
[ForceInline]
public uint3 launch_index()
{
    return DispatchRaysIndex();
}

/// The launch's extent.
[ForceInline]
public uint3 launch_size()
{
    return DispatchRaysDimensions();
}

/// Whether the thread's launch index is inside the launch's extent: always, here.
[ForceInline]
public bool launch_inside()
{
    return true;
}

/// Ends an any-hit shader by its decision `d` (ANY_HIT_*): ignores the candidate, accepts it, or
/// accepts it and ends the search. The shader's last act; its payload writes stay whatever it
/// decides.
[ForceInline]
public void any_hit_decides(uint d)
{
    if (d == ANY_HIT_END)
        AcceptHitAndEndSearch();
    if (d == ANY_HIT_IGNORE)
        IgnoreHit();
}

/// Ends an any-hit shader ignoring its candidate, as `any_hit_decides(ANY_HIT_IGNORE)`.
[ForceInline]
public void ignore_hit()
{
    IgnoreHit();
}

/// Reports a hit of an intersection shader at `t` with hit kind `kind` (below 128) and attributes
/// `a`, of at most 8 bytes, which its group's any-hit and closest-hit shaders take. The shader's
/// last act: a hit outside the ray's span is not reported, and a shader reports one hit at most.
[ForceInline]
public void report_hit<A>(float t, uint kind, A a)
{
    ReportHit(t, kind, a);
}

/// Traces `ray` and runs the closest-hit or miss shader it finds, from a raygen, closest-hit or
/// miss shader.
[ForceInline]
public void trace<P>(Tlas tlas, uint flags, uint mask, uint ray_type, uint ray_types, uint miss, RayDesc ray, inout P payload)
{
    payload_fits<P>();
    TraceRay(tlas.get(), ray_flags(flags), mask, ray_type, ray_types, miss, ray, payload);
}

/// Runs callable shader `index` of the binding table's callable region.
[ForceInline]
public void call<D>(uint index, inout D data)
{
    CallShader(index, data);
}

/// Lets the system regroup this thread with others of equal `hint` (its low `bits` bits)
/// before it goes on. Raygen only.
[ForceInline]
public void reorder(uint hint, uint bits)
{
    ReorderThread(hint, bits);
}

// The record data a hit object names. The build decorates this type's instances as glslang
// decorates a `hitobjectshaderrecordext` buffer reference, which Slang has no syntax for: the
// driver reads the record only through a pointer to such a type.
struct HitObjectShaderRecordData<T>
{
    T value;
}

/// A traced hit or miss whose shader has not run, from `trace_hit`. Raygen only, where its
/// value lives across reorders and the invoke. It is the hit object itself: Slang drops the
/// copy of a struct that holds one, leaving the copy's hit object undefined.
public typealias Traced = HitObject;

public extension HitObject
{
    public bool hit()
    {
        return this.IsHit();
    }

    public bool miss()
    {
        return this.IsMiss();
    }

    /// Neither hit nor miss: invoking it runs nothing.
    public bool empty()
    {
        return this.IsNop();
    }

    /// The hit's distance; on a miss, the ray's TMax.
    public float t()
    {
        return this.GetRayDesc().TMax;
    }

    public uint instance_index()
    {
        return this.GetInstanceIndex();
    }

    public uint custom_index()
    {
        return this.GetInstanceID();
    }

    public uint geometry_index()
    {
        return this.GetGeometryIndex();
    }

    public uint primitive_index()
    {
        return this.GetPrimitiveIndex();
    }

    public uint hit_kind()
    {
        return this.GetHitKind();
    }

    /// A triangle hit's barycentrics.
    public float2 barycentrics()
    {
        return this.GetAttributes<TriangleAttributes>().barycentrics;
    }

    /// A triangle hit's corners in object space, as its acceleration structure holds them.
    public float3[3] corners()
    {
        return this.GetTriangleVertexPositions();
    }

    /// The linear part of a hit's object-to-world transform, which takes an object-space direction
    /// `v` to `mul(linear, v)`.
    public float3x3 object_to_world()
    {
        float4x3 m = this.GetObjectToWorld();
        return transpose(float3x3(m[0], m[1], m[2]));
    }

    /// The index of the hit or miss record `invoke` runs.
    public uint record_index()
    {
        return this.GetShaderTableIndex();
    }

    /// Makes `invoke` run hit record `index`, counted from the hit region's start, in place of
    /// the one traversal chose. A hit only.
    [mutating]
    public void set_record_index(uint index)
    {
        this.SetShaderTableIndex(index);
    }

    /// The record data of the record `invoke` runs, as type `T`. A hit or miss only.
    public T record<T>()
    {
        uint2 a = this.GetShaderRecordBufferHandle();
        let p = (HitObjectShaderRecordData<T>*)(uint64_t(a.x) | (uint64_t(a.y) << 32));
        return p.value;
    }

    /// Lets the system regroup this thread by the shader `invoke` runs, then where it hit.
    public void reorder()
    {
        ReorderThread(this);
    }

    /// As above, with `hint`'s low `bits` bits ranked between the shader and the place.
    public void reorder(uint hint, uint bits)
    {
        ReorderThread(this, hint, bits);
    }

    /// Runs the closest-hit or miss shader of the record, with `payload`.
    public void invoke<P>(inout P payload)
    {
        payload_fits<P>();
        HitObject::Invoke(this, payload);
    }

}

/// `h.reorder()` then `h.invoke(payload)` as the extension's one instruction, which Slang has no
/// name for: the driver keeps no hit object of the caller's across the regrouping.
[ForceInline]
public void reorder_invoke<P>(Traced h, inout P payload)
{
    payload_fits<P>();
    [__vulkanRayPayload]
    static P p;
    p = payload;
    spirv_asm
    {
        OpExtension "SPV_EXT_shader_invocation_reorder";
        OpCapability ShaderInvocationReorderEXT;
        OpHitObjectReorderExecuteShaderEXT &h &p
    };
    payload = p;
}

/// Whether every thread of a group reaches `group_any` and `reorder_invoke` in the same sequence,
/// as a form that reorders invokes across its group needs: a raygen loop that reorders runs while
/// `group_any` says any thread's work goes on and reaches one `reorder_invoke` an iteration, where
/// a thread with nothing to invoke, or whose work ended, passes `traced_nothing()`. Here the
/// system reorders, and each thread's loop ends where its own work does.
public static const bool UNIFORM_REORDER = false;

/// Whether `live` holds on any thread of the group, under UNIFORM_REORDER, where every thread calls
/// it together; here, `live`.
[ForceInline]
public bool group_any(bool live)
{
    return live;
}

/// How many threads of the group `live` holds on, under UNIFORM_REORDER, as `group_any` asks them;
/// here, whether it holds on this one.
[ForceInline]
public uint group_count(bool live)
{
    return live ? 1 : 0;
}

/// Traces `ray` running only intersection and any-hit shaders: what it found, to read, reorder
/// and invoke. Raygen only.
[ForceInline]
public Traced trace_hit<P>(Tlas tlas, uint flags, uint mask, uint ray_type, uint ray_types, uint miss, RayDesc ray, inout P payload)
{
    payload_fits<P>();
    return HitObject::TraceRay(tlas.get(), ray_flags(flags), mask, ray_type, ray_types, miss, ray, payload);
}

/// A miss of `ray` that runs miss record `miss` when invoked. Raygen only.
[ForceInline]
public Traced traced_miss(uint miss, RayDesc ray)
{
    return HitObject::MakeMiss(miss, ray);
}

/// Neither hit nor miss: reorders by hint alone and invokes nothing. Raygen only.
[ForceInline]
public Traced traced_nothing()
{
    return HitObject::MakeNop();
}

/// What a raygen keeps in memory of a trace's hit or miss for a later launch to invoke, beside the
/// ray and the structure it traced. Holds something only under UNIFORM_REORDER.
public struct KeptTraced
{
    uint4 w0;
    uint4 w1;
}

/// `h` as a later launch takes it back with `kept_traced`, under UNIFORM_REORDER.
public KeptTraced keep_traced(Traced h)
{
    if (ASSERTS)
        abort("keep_traced without UNIFORM_REORDER");
    return KeptTraced();
}

/// The hit or miss of `ray` through `tlas` that `keep_traced` gave `k` of, under UNIFORM_REORDER.
/// Raygen only.
public Traced kept_traced(Tlas tlas, RayDesc ray, KeptTraced k)
{
    if (ASSERTS)
        abort("kept_traced without UNIFORM_REORDER");
    return traced_nothing();
}

/// Runs the rest of the thread as the one of index `index` in the launch, under UNIFORM_REORDER:
/// every stage the thread runs from here on reads that as its launch index. Raygen only.
public void launch_as(uint3 index)
{
    if (ASSERTS)
        abort("launch_as without UNIFORM_REORDER");
}

/// The hit as built-ins give it in closest-hit and any-hit shaders: `TriangleHit` for geometry of
/// triangles only, `BuiltInHit` for geometry that is triangles or linear swept spheres. A
/// swept-sphere hit has no corners, cluster or barycentrics: its first corner is the hit point in
/// object space, the others and its barycentrics 0, and its cluster id -1, as `orr_shaders.trace`
/// gives an inline hit on one.
public struct BuiltIns<let SWEPT : bool> : IHit
{
    TriangleAttributes attributes;

    /// Whether the hit is on a triangle.
    bool triangle()
    {
        if (!SWEPT)
            return true;
        uint kind = HitKind();
        return kind == HIT_KIND_TRIANGLE_FRONT_FACE || kind == HIT_KIND_TRIANGLE_BACK_FACE;
    }

    uint3 launch()
    {
        return DispatchRaysIndex();
    }

    uint instance_index()
    {
        return InstanceIndex();
    }

    uint custom_index()
    {
        return InstanceID();
    }

    uint geometry_index()
    {
        return GeometryIndex();
    }

    uint primitive_index()
    {
        return PrimitiveIndex();
    }

    int cluster_id()
    {
        return triangle() ? GetClusterID() : -1;
    }

    float t()
    {
        return RayTCurrent();
    }

    float2 barycentrics()
    {
        return triangle() ? attributes.barycentrics : float2(0.0);
    }

    bool front_face()
    {
        return HitKind() == HIT_KIND_TRIANGLE_FRONT_FACE;
    }

    float3 world_origin()
    {
        return WorldRayOrigin();
    }

    float3 world_direction()
    {
        return WorldRayDirection();
    }

    float3 object_origin()
    {
        return ObjectRayOrigin();
    }

    float3 object_direction()
    {
        return ObjectRayDirection();
    }

    float3[3] corners()
    {
        float3 p[3] = { float3(0.0), float3(0.0), float3(0.0) };
        if (triangle())
        {
            for (uint i = 0; i < 3; i++)
                p[i] = HitTriangleVertexPosition(i);
        }
        else
            p[0] = ObjectRayOrigin() + RayTCurrent() * ObjectRayDirection();
        return p;
    }
}

/// `BuiltIns` for geometry of triangles only.
public typealias TriangleHit = BuiltIns<false>;
/// `BuiltIns` for geometry of triangles or linear swept spheres.
public typealias BuiltInHit = BuiltIns<true>;

/// What an intersection shader, and the any-hit and closest-hit shaders of a group with one, read of
/// the ray and of the candidate or hit, as built-ins give it. `t` is the candidate's distance in an
/// any-hit shader, the hit's in a closest-hit shader and the nearest hit's so far in an
/// intersection shader.
public struct RayBuiltIns
{
    uint3 launch()
    {
        return DispatchRaysIndex();
    }

    uint instance_index()
    {
        return InstanceIndex();
    }

    uint custom_index()
    {
        return InstanceID();
    }

    uint geometry_index()
    {
        return GeometryIndex();
    }

    uint primitive_index()
    {
        return PrimitiveIndex();
    }

    float t_min()
    {
        return RayTMin();
    }

    float t()
    {
        return RayTCurrent();
    }

    float3 world_origin()
    {
        return WorldRayOrigin();
    }

    float3 world_direction()
    {
        return WorldRayDirection();
    }

    float3 object_origin()
    {
        return ObjectRayOrigin();
    }

    float3 object_direction()
    {
        return ObjectRayDirection();
    }
}

/// The built-ins of the any-hit or closest-hit shader that calls it.
[ForceInline]
[require(spirv, raytracing_anyhit_closesthit)]
public RayBuiltIns ray_builtins()
{
    RayBuiltIns r = {};
    return r;
}

/// The built-ins of the intersection shader that calls it, whose rays trace `tlas`. A form whose
/// intersection shaders can't tell which structure that is needs it to number the instances.
[ForceInline]
[require(spirv, raytracing_intersection)]
public RayBuiltIns intersection_builtins(Tlas tlas)
{
    RayBuiltIns r = {};
    return r;
}
