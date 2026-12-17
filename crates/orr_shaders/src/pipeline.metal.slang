// The compute form of `orr_shaders.pipeline` (`pipeline.slang`, whose comments cover what both
// forms share), which Metal sessions load in its place.
module pipeline;

import orr_shaders.abi;
import orr_shaders.debug;
import orr_shaders.math;
import orr_shaders.trace;
__exported import orr_shaders.hits;
__exported import orr_shaders.payload;

// A target with no ray tracing pipeline (Metal) runs each raygen as a launch kernel of 64-thread
// groups, and its other stages as functions the build wraps: closest-hit, miss and callable stages
// as functions of a table the launch block names, indexed by their place in the pipeline's stages;
// any-hit and intersection stages as intersection functions the hit table names, which the
// traversal calls for each candidate. The build generates a body per stage that calls its entry
// with what it takes, and wraps each body in the target's signature (`orr_shaders::build`'s Metal
// templates); what the bodies and wrappers share with this module is laid out below:
//
// - A stage gets its payload or callable data by value and returns it as it leaves it, or past
//   PAYLOAD_BYTES by reference to a copy of the caller's, which the caller takes back when the
//   stage returns. Its hit is a `Traced`, by value, which a callable has none of: a triangle
//   group's entries take it as their `TriangleAttributes`, and the built-ins of `BuiltIns` and
//   `RayBuiltIns` read it. Ambient, per wrapper call, are the launch index the stage runs for, the
//   hit `RayBuiltIns` reads, an any-hit's decision and an intersection's report.
// - `report_hit`, `ignore_hit` and `any_hit_decides` set what their shader returns; they end
//   nothing, so each is its shader's last act. A procedural group's any-hit runs on the report
//   once its intersection returns.
// - A hit record starts with its 32-byte handle: the intersection function's resource ID (8
//   bytes), then the closest-hit, any-hit and intersection stage indices, each plus 1, 0 for none.
//   A miss or callable record's handle is its stage index plus 1. Record data follows the handle.

// Bytes of a record's handle, which its data follows.
static const uint HANDLE_BYTES = 32;

// The kinds a `Traced` holds in the top byte of its custom index word, past the hit kinds a hit
// has: 0 to 127 a procedural hit's, HIT_KIND_TRIANGLE_FRONT_FACE and HIT_KIND_TRIANGLE_BACK_FACE a
// triangle's.
static const uint TRACED_MISS = 0x80;
static const uint TRACED_NOTHING = 0x81;

// The attributes of a triangle hit: its barycentrics, and the hit, which `BuiltIns` reads.
public struct TriangleAttributes
{
    Traced hit;

    property float2 barycentrics
    {
        get
        {
            return hit.barycentrics();
        }
    }
}

/// The attributes a triangle group's entries take for `hit`.
public TriangleAttributes triangle_attributes(Traced hit)
{
    TriangleAttributes a = { hit };
    return a;
}

// A traced hit or miss, or nothing, in 64 bytes, as raygens keep it and stages are handed it. The
// Metal templates write these words, so their layout is fixed:
// - w0: record index (the hit or miss record), t (asuint; a miss's is the ray's TMax), instance
//   index, custom index (24 bits) with the kind (TRACED_* or a hit kind) in the top byte.
// - w1: a triangle hit's primitive data address (xy) and barycentrics (zw); a procedural hit's
//   geometry and primitive index (xy) and attributes (zw, up to 8 bytes).
// - w2, w3: the ray's world origin and direction, and the address of the `Tlas` it traced.
// A triangle's primitive data is what the backend gives every triangle (`orr_shaders.trace`): its
// cluster ID, geometry index and flags, triangle in the cluster and corners.
public struct Traced
{
    uint4 w0;
    uint4 w1;
    uint4 w2;
    uint4 w3;

    uint kind()
    {
        return w0.w >> 24;
    }

    bool hit()
    {
        return kind() < TRACED_MISS || kind() > TRACED_NOTHING;
    }

    bool miss()
    {
        return kind() == TRACED_MISS;
    }

    // Neither hit nor miss: invoking it runs nothing.
    bool empty()
    {
        return kind() == TRACED_NOTHING;
    }

    // A hit on a triangle rather than a procedural primitive.
    bool triangle()
    {
        return kind() == HIT_KIND_TRIANGLE_FRONT_FACE || kind() == HIT_KIND_TRIANGLE_BACK_FACE;
    }

    // The hit's distance; on a miss, the ray's TMax.
    float t()
    {
        return asfloat(w0.y);
    }

    uint instance_index()
    {
        return w0.z;
    }

    uint custom_index()
    {
        return w0.w & 0xffffff;
    }

    uint hit_kind()
    {
        return kind();
    }

    // A triangle's primitive data, as 32-bit words.
    uint* data()
    {
        return (uint*)(uint64_t(w1.x) | (uint64_t(w1.y) << 32));
    }

    uint geometry_index()
    {
        return triangle() ? data()[1] & 0xffffff : w1.x;
    }

    uint primitive_index()
    {
        return triangle() ? data()[2] : w1.y;
    }

    // -1 outside cluster geometry.
    int cluster_id()
    {
        return triangle() ? int(data()[0]) : -1;
    }

    // A triangle hit's barycentrics.
    float2 barycentrics()
    {
        return asfloat(w1.zw);
    }

    // A procedural hit's attributes, as its intersection reported them.
    A attributes<A>()
    {
        return reinterpret<A>(w1.zw);
    }

    // A triangle hit's corners in object space, from its primitive data.
    float3[3] corners()
    {
        float* f = (float*)(data() + 3);
        float3 p[3];
        for (uint c = 0; c < 3; c++)
            p[c] = float3(f[c * 3], f[c * 3 + 1], f[c * 3 + 2]);
        return p;
    }

    float3 world_origin()
    {
        return asfloat(w2.xyz);
    }

    float3 world_direction()
    {
        return asfloat(uint3(w2.w, w3.xy));
    }

    uint64_t tlas()
    {
        return uint64_t(w3.z) | (uint64_t(w3.w) << 32);
    }

    // The linear part of a hit's object-to-world transform, which takes an object-space direction
    // `v` to `mul(linear, v)`.
    float3x3 object_to_world()
    {
        return instance_linear(instance_descriptor(tlas(), instance_index()));
    }

    // The ray in the hit instance's object space.
    float3 object_origin()
    {
        uint64_t d = instance_descriptor(tlas(), instance_index());
        return mul(linear_inverse(instance_linear(d)), world_origin() - instance_column(d, 3));
    }

    float3 object_direction()
    {
        uint64_t d = instance_descriptor(tlas(), instance_index());
        return mul(linear_inverse(instance_linear(d)), world_direction());
    }

    // The index of the hit or miss record `invoke` runs.
    uint record_index()
    {
        return w0.x;
    }

    // Makes `invoke` run hit record `index`, counted from the hit region's start, in place of
    // the one traversal chose. A hit only.
    [mutating]
    void set_record_index(uint index)
    {
        w0.x = index;
    }

    // The address of the record `invoke` runs.
    uint64_t record_address()
    {
        PipelineLaunch l = metal_launch;
        if (miss())
            return l.misses + uint64_t(record_index()) * l.miss_stride;
        return l.hits + uint64_t(record_index()) * l.hit_stride;
    }

    // The record data of the record `invoke` runs, as type `T`. A hit or miss only.
    T record<T>()
    {
        return *(T*)(record_address() + HANDLE_BYTES);
    }

    // The stage `invoke` runs, plus 1; 0 for none.
    uint stage()
    {
        if (empty())
            return 0;
        uint* handle = (uint*)record_address();
        return miss() ? handle[0] : handle[2];
    }

    // Nothing here: a raygen regroups its threads with `reorder_invoke`.
    void reorder()
    {
    }

    void reorder(uint hint, uint bits)
    {
    }

    // Runs the closest-hit or miss shader of the record, with `payload`.
    void invoke<P>(inout P payload)
    {
        payload_fits<P>();
        invoke_as(this, orr_index, payload);
    }
}

// The Metal instance descriptor of instance `instance` of the TLAS at `tlas`, from the address
// and stride of its descriptors that every TLAS's header holds at bytes 48 and 56.
uint64_t instance_descriptor(uint64_t tlas, uint instance)
{
    uint64_t base = *(uint64_t*)(tlas + 48);
    uint stride = *(uint*)(tlas + 56);
    return base + uint64_t(instance) * stride;
}

// Column `c` of an instance descriptor's object-to-world transform: 3 the translation.
float3 instance_column(uint64_t descriptor, uint c)
{
    float* f = (float*)(descriptor + 12 * c);
    return float3(f[0], f[1], f[2]);
}

float3x3 instance_linear(uint64_t descriptor)
{
    return transpose(float3x3(instance_column(descriptor, 0), instance_column(descriptor, 1), instance_column(descriptor, 2)));
}

// The records a hit table holds before its record 0 (`abi::METAL_HIT_PREFIX`), which the build
// defines in the MSL.
uint metal_hit_prefix()
{
    __intrinsic_asm "uint(ORR_HIT_PREFIX)";
}

// The hit group contribution of an instance descriptor: its intersection function table offset,
// which the backend writes past the hit table's prefix.
uint instance_contribution(uint64_t descriptor)
{
    return *(uint*)(descriptor + 56) - metal_hit_prefix();
}

// The launch index the running stage works for; a launch kernel's thread's own, or the owner's of
// what it runs while a reorder has it run another thread's work.
static uint3 orr_index = 0;
// A launch kernel thread's index in its group.
static uint orr_lane = 0;
// The hit `RayBuiltIns` reads: the candidate of an any-hit or intersection, the hit of a
// closest-hit.
static Traced orr_hit = { 0, 0, 0, 0 };
// The ray's TMin, in an any-hit or intersection.
static float orr_t_min = 0;
// An any-hit's decision (ANY_HIT_*).
static uint orr_decision = 0;
// An intersection's report: x 1 plus its hit kind times 2, 0 for none; y its t; zw its attributes.
static uint4 orr_report = 0;

/// What a launch kernel sets before its raygen runs: the thread's launch index and its index in its
/// group.
public void pipeline_launch(uint3 index, uint lane)
{
    orr_index = index;
    orr_lane = lane;
}

// The thread's index in the launch, in any shader of the pipeline. A launch runs whole groups of 64
// threads: a raygen thread whose index is past the extent runs with nothing to do, and reaches its
// group's `group_any` and `reorder_invoke` with the others.
public uint3 launch_index()
{
    return orr_index;
}

// The launch's extent.
public uint3 launch_size()
{
    PipelineLaunch l = metal_launch;
    if (l.extent_address != 0)
        return *(uint3*)l.extent_address;
    return l.extent.xyz;
}

// Whether the thread's launch index is inside the launch's extent. A raygen that reaches no
// `group_any` returns at once where it is not.
public bool launch_inside()
{
    return all(orr_index < launch_size());
}

// Loads `*p` as another shader of the path stored it: a reorder or invoke between them orders the
// memory, which the stage's thread reaches through its group.
[ForceInline]
public T load_coherent<T>(T* p)
{
    return *p;
}

[ForceInline]
public void store_coherent<T>(T* p, T v)
{
    *p = v;
}

// Ends an any-hit shader by its decision `d` (ANY_HIT_*): ignores the candidate, accepts it, or
// accepts it and ends the search. The shader's last act; its payload writes stay whatever it
// decides.
public void any_hit_decides(uint d)
{
    orr_decision = d;
}

// Ends an any-hit shader ignoring its candidate, as `any_hit_decides(ANY_HIT_IGNORE)`.
public void ignore_hit()
{
    orr_decision = ANY_HIT_IGNORE;
}

// Reports a hit of an intersection shader at `t` with hit kind `kind` (below 128) and attributes
// `a`, of at most 8 bytes, which its group's any-hit and closest-hit shaders take. The shader's
// last act: a hit outside the ray's span is not reported, and a shader reports one hit at most.
public void report_hit<A>(float t, uint kind, A a)
{
    orr_report = uint4(1 + (kind << 1), asuint(t), reinterpret<uint2>(a));
}

// Traces `ray` and runs the closest-hit or miss shader it finds, from a raygen, closest-hit or
// miss shader.
public void trace<P>(Tlas tlas, uint flags, uint mask, uint ray_type, uint ray_types, uint miss, RayDesc ray, inout P payload)
{
    Traced h = trace_hit(tlas, flags, mask, ray_type, ray_types, miss, ray, payload);
    if ((flags & RAY_FLAG_SKIP_CLOSEST_HIT_SHADER) == 0 || h.miss())
        invoke_as(h, orr_index, payload);
}

// Traces `ray` running only intersection and any-hit shaders: what it found, to read, reorder
// and invoke. Raygen only.
public Traced trace_hit<P>(Tlas tlas, uint flags, uint mask, uint ray_type, uint ray_types, uint miss, RayDesc ray, inout P payload)
{
    payload_fits<P>();
    PipelineLaunch l = metal_launch;
    Traced h = traced_along(ray, tlas.address);
    uint function_id = 0;
    bool found = metal_trace(tlas.metal_id(), tlas.address, flags, mask, ray_type, ray_types, ray.Origin, ray.Direction, ray.TMin, ray.TMax, payload, l.hits, l.hit_stride, l.hit_count, orr_index, metal_root, metal_texture_pool, metal_samplers, metal_launch, h.w0, h.w1, function_id);
    if (!found)
    {
        h.w0 = uint4(miss, asuint(ray.TMax), 0, TRACED_MISS << 24);
        h.w1 = 0;
        return h;
    }
    // Metal adds the last instancing level's offset alone: past the prefix by the record index
    // for an instance over a BLAS, the prefix record of the ray type for an instance over an
    // instance structure, whose offsets are 0, where the record comes from the instance's
    // contribution. `ASSERTS` builds take every record from the contribution and check the
    // function ID against it.
    uint prefix = metal_hit_prefix();
    if (!ASSERTS && function_id >= prefix)
    {
        h.w0.x = function_id - prefix;
        return h;
    }
    uint64_t d = instance_descriptor(tlas.address, h.instance_index());
    h.w0.x = instance_contribution(d) + h.geometry_index() * (ray_types & 15) + (ray_type & 15);
    uint metal = function_id < prefix ? ray_type & 15 : h.w0.x + prefix;
    if (ASSERTS && function_id != metal)
        pipeline_check_failed(PIPELINE_CHECK_FUNCTION_ID);
    return h;
}

// What a trace of `ray` through the structure at `tlas` finds, before its hit or miss is in it.
Traced traced_along(RayDesc ray, uint64_t tlas)
{
    Traced h;
    h.w0 = 0;
    h.w1 = 0;
    h.w2 = uint4(asuint(ray.Origin), asuint(ray.Direction.x));
    h.w3 = uint4(asuint(ray.Direction.yz), uint(tlas), uint(tlas >> 32));
    return h;
}

// A miss of `ray` that runs miss record `miss` when invoked. Raygen only.
public Traced traced_miss(uint miss, RayDesc ray)
{
    Traced h = traced_along(ray, 0);
    h.w0 = uint4(miss, asuint(ray.TMax), 0, TRACED_MISS << 24);
    return h;
}

// Neither hit nor miss: reorders by hint alone and invokes nothing. Raygen only.
public Traced traced_nothing()
{
    Traced h;
    h.w0 = uint4(0, 0, 0, TRACED_NOTHING << 24);
    h.w1 = 0;
    h.w2 = 0;
    h.w3 = 0;
    return h;
}

// Runs the closest-hit or miss stage of `h`'s record with `payload`, for launch index `index`.
void invoke_as<P>(Traced h, uint3 index, inout P payload)
{
    invoke_stage(h, h.stage(), index, payload);
}

// The build reads what a stage runs from the code by this function's name and `call`'s
// (`orr_shaders::build`'s `Functions`): a table call under neither may run any stage.
void invoke_stage<P>(Traced h, uint stage, uint3 index, inout P payload)
{
    if (stage != 0 && table_holds(stage - 1))
        payload = metal_table_call(stage - 1, payload, h, h.record_address(), index, metal_root, metal_texture_pool, metal_samplers, metal_launch);
}

// Runs callable shader `index` of the binding table's callable region.
public void call<D>(uint index, inout D data)
{
    PipelineLaunch l = metal_launch;
    uint64_t record = l.callables + uint64_t(index) * l.callable_stride;
    uint stage = *(uint*)record;
    if (stage != 0 && table_holds(stage - 1))
        data = metal_callable(stage - 1, data, record, orr_index, metal_root, metal_texture_pool, metal_samplers, metal_launch);
}

// What a raygen keeps in memory of a trace's hit or miss for a later launch to invoke, beside the
// ray and the structure it traced.
public struct KeptTraced
{
    uint4 w0;
    uint4 w1;
}

public KeptTraced keep_traced(Traced h)
{
    KeptTraced k = { h.w0, h.w1 };
    return k;
}

// The hit or miss of `ray` through `tlas` that `keep_traced` gave `k` of. Raygen only.
public Traced kept_traced(Tlas tlas, RayDesc ray, KeptTraced k)
{
    Traced h = traced_along(ray, tlas.address);
    h.w0 = k.w0;
    h.w1 = k.w1;
    return h;
}

// Runs the rest of the thread as the one of index `index` in the launch, whose row may not hold
// it: every stage the thread runs from here on reads that as its launch index. Raygen only.
public void launch_as(uint3 index)
{
    orr_index = index;
}

// Nothing here: a raygen regroups its threads with `reorder_invoke`.
public void reorder(uint hint, uint bits)
{
}

// Whether every thread of a group reaches `group_any` and `reorder_invoke` in the same sequence,
// as a form that reorders invokes across its group needs: a raygen loop that reorders runs while
// `group_any` says any thread's work goes on and reaches one `reorder_invoke` an iteration, where
// a thread with nothing to invoke, or whose work ended, passes `traced_nothing()`. Here the
// group's threads sort their invokes by the stage each runs.
public static const bool UNIFORM_REORDER = true;

static const uint GROUP = 64;

static uint orr_any_round = 0;
// One writer per lane. The next vote's barrier retires readers of the previous bank.
groupshared uint orr_votes[2 * GROUP];

// Each SIMD group scans the whole threadgroup, including a partial SIMD group's share.
// The active ranks are independent of the assignment of threadgroup lanes to SIMD groups.
public bool group_any(bool live)
{
    uint base = orr_any_round;
    orr_any_round = GROUP - base;
    orr_votes[base + orr_lane] = live ? 1 : 0;
    GroupMemoryBarrierWithGroupSync();
    uint stride = WaveActiveSum(1u);
    uint any_live = 0;
    for (uint i = WavePrefixSum(1u); i < GROUP; i += stride)
        any_live |= orr_votes[base + i];
    return WaveActiveMax(any_live) != 0;
}

// `reorder_invoke`'s exchange: each thread's sort key and work by its lane, and the lane whose
// work each sorted place runs.
groupshared uint orr_keys[GROUP];
groupshared uint orr_order[GROUP];
groupshared Traced orr_work[GROUP];
groupshared uint4 orr_payloads[GROUP];
groupshared uint orr_indices[GROUP];

// `h.reorder()` then `h.invoke(payload)`, as one step every thread of the group takes together
// (UNIFORM_REORDER): the group's work is sorted by the stage it runs, and each thread runs the
// work at its place in that order for the thread whose work it is, which gets its payload back.
// The payload is at most 16 bytes, as `Payload`. The group's launch indices lie in one row.
public void reorder_invoke<P>(Traced h, inout P payload)
{
    payload_fits<P>();
    uint lane = orr_lane;
    uint key = h.stage();
    orr_keys[lane] = key;
    orr_indices[lane] = orr_index.x;
    orr_work[lane] = h;
    orr_payloads[lane] = reinterpret<uint4>(payload);
    // The owner's stores to its path's memory reach the thread that runs its work past this.
    AllMemoryBarrierWithGroupSync();
    // Each SIMD group sees the same test, so either all threads rank or none do.
    uint stride = WaveActiveSum(1u);
    uint different = 0;
    for (uint i = WavePrefixSum(1u); i < GROUP; i += stride)
        different |= orr_keys[i] ^ orr_keys[0];
    uint owner = lane;
    if (WaveActiveMax(different) != 0)
    {
        uint place = 0;
        for (uint i = 0; i < GROUP; i++)
        {
            uint k = orr_keys[i];
            place += k < key || (k == key && i < lane) ? 1 : 0;
        }
        orr_order[place] = lane;
        GroupMemoryBarrierWithGroupSync();
        owner = orr_order[lane];
    }
    uint3 index = uint3(orr_indices[owner], orr_index.yz);
    P p = reinterpret<P>(orr_payloads[owner]);
    invoke_stage(orr_work[owner], orr_keys[owner], index, p);
    orr_payloads[owner] = reinterpret<uint4>(p);
    // The stage's stores, made on the owner's behalf, reach the owner past this.
    AllMemoryBarrierWithGroupSync();
    payload = reinterpret<P>(orr_payloads[lane]);
}

// The hit as a closest-hit or any-hit shader of a triangle group reads it: `TriangleHit` for
// geometry of triangles only, `BuiltInHit` for geometry that is triangles or linear swept
// spheres, which this target has none of.
public struct BuiltIns<let SWEPT : bool> : IHit
{
    TriangleAttributes attributes;

    bool triangle()
    {
        return true;
    }

    uint3 launch()
    {
        return orr_index;
    }

    uint instance_index()
    {
        return attributes.hit.instance_index();
    }

    uint custom_index()
    {
        return attributes.hit.custom_index();
    }

    uint geometry_index()
    {
        return attributes.hit.geometry_index();
    }

    uint primitive_index()
    {
        return attributes.hit.primitive_index();
    }

    int cluster_id()
    {
        return attributes.hit.cluster_id();
    }

    float t()
    {
        return attributes.hit.t();
    }

    float2 barycentrics()
    {
        return attributes.hit.barycentrics();
    }

    bool front_face()
    {
        return attributes.hit.hit_kind() == HIT_KIND_TRIANGLE_FRONT_FACE;
    }

    float3 world_origin()
    {
        return attributes.hit.world_origin();
    }

    float3 world_direction()
    {
        return attributes.hit.world_direction();
    }

    float3 object_origin()
    {
        return attributes.hit.object_origin();
    }

    float3 object_direction()
    {
        return attributes.hit.object_direction();
    }

    float3 corner(uint i)
    {
        return attributes.hit.corners()[i];
    }
}

public typealias TriangleHit = BuiltIns<false>;
public typealias BuiltInHit = BuiltIns<true>;

// What an intersection shader, and the any-hit and closest-hit shaders of a group with one, read of
// the ray and of the candidate or hit, as built-ins give it. `t` is the candidate's distance in an
// any-hit shader, the hit's in a closest-hit shader and the nearest hit's so far in an
// intersection shader.
public struct RayBuiltIns
{
    uint3 launch()
    {
        return orr_index;
    }

    uint instance_index()
    {
        return orr_hit.instance_index();
    }

    uint custom_index()
    {
        return orr_hit.custom_index();
    }

    uint geometry_index()
    {
        return orr_hit.geometry_index();
    }

    uint primitive_index()
    {
        return orr_hit.primitive_index();
    }

    float t_min()
    {
        return orr_t_min;
    }

    float t()
    {
        return orr_hit.t();
    }

    float3 world_origin()
    {
        return orr_hit.world_origin();
    }

    float3 world_direction()
    {
        return orr_hit.world_direction();
    }

    float3 object_origin()
    {
        return orr_hit.object_origin();
    }

    float3 object_direction()
    {
        return orr_hit.object_direction();
    }
}

// The built-ins of the shader that calls it.
public RayBuiltIns ray_builtins()
{
    RayBuiltIns r = {};
    return r;
}

// Checks of `ASSERTS` builds that the device counts (`PipelineLaunch.checks`), where the target
// cannot abort.
static const uint PIPELINE_CHECK_FUNCTION_ID = 1;
static const uint PIPELINE_CHECK_UNLINKED = 2;

void pipeline_check_failed(uint check)
{
    uint64_t at = metal_launch.checks;
    if (at != 0)
        InterlockedOr(*(uint*)at, check);
}

// The bodies and wrappers the build generates call these.

/// The address of the launch's raygen record, whose data follows the handle.
public uint64_t pipeline_raygen_record()
{
    return metal_launch.raygen;
}

/// The address of the data of the record at `record`.
public uint64_t pipeline_record_data(uint64_t record)
{
    return record + HANDLE_BYTES;
}

/// What an any-hit body returns: whether its candidate is accepted and whether the search goes on.
public uint2 any_hit_result()
{
    return uint2(orr_decision != ANY_HIT_IGNORE ? 1 : 0, orr_decision != ANY_HIT_END ? 1 : 0);
}

/// Clears an any-hit's decision to accept, before its entry runs.
public void any_hit_begin()
{
    orr_decision = ANY_HIT_ACCEPT;
}

/// Clears an intersection's report, before its entry runs.
public void intersection_begin()
{
    orr_report = 0;
}

/// The intersection's report: x 1 plus its hit kind times 2, 0 for none; y its t; zw its
/// attributes.
public uint4 intersection_report()
{
    return orr_report;
}

// Whether the launch's table holds stage `stage`: builds without `ASSERTS` take it as given.
bool table_holds(uint stage)
{
    if (ASSERTS && (((uint*)metal_launch.linked)[stage / 32] >> (stage % 32) & 1) == 0)
    {
        pipeline_check_failed(PIPELINE_CHECK_UNLINKED);
        return false;
    }
    return true;
}

// The definitions the Metal intrinsics below and the build's wrappers share, once a program: the
// build's stage program has it through `pipeline_prelude`. Every intersector and intersection
// function of a pipeline has the tags `ORR_INTERSECTION_TAGS`, which the build defines atop each
// program from `orr_shaders::abi::METAL_INTERSECTION_TAGS`.
static const String METAL_PRELUDE = R"(
// A trace's ray data holds its payload in this, PAYLOAD_BYTES long, so the triangle dispatcher can
// carry any payload; a function that knows the trace's payload type declares it in its place.
struct orr_payload
{
    uint4 words;
};
template <typename To, typename From>
To orr_pun(From from)
{
    union
    {
        From from;
        To to;
    } both;
    both.from = from;
    return both.to;
}
// A stage function, which takes the data, the hit where the stage has one, the record's address,
// the launch index, the root, the texture pool base, the samplers and the launch block. The hit
// goes by value, and so does data no larger than a payload, which the function returns: a pointer
// would keep them on the stack of every thread of the caller. Larger data stays in the caller's
// memory, since Metal's compiler can lose words of an answer that a local of the stage carries
// past its returns.
template <typename D>
constexpr constant bool orr_by_value = sizeof(D) <= sizeof(orr_payload);
template <typename D>
using orr_stage_data = metal::conditional_t<orr_by_value<D>, orr_payload, thread void*>;
template <typename D>
using orr_stage_result = metal::conditional_t<orr_by_value<D>, orr_payload, void>;
template <typename D, typename... H>
using orr_stage_fn = orr_stage_result<D>(orr_stage_data<D>, H..., ulong, uint3, constant void*, constant ulong*, const device void*, constant void*);
// A stage function's data in memory, `own` where it came by value, and what the function returns.
template <typename D>
thread D* orr_stage_open(orr_payload data, thread D& own)
{
    own = orr_pun<D>(data);
    return &own;
}
template <typename D>
thread D* orr_stage_open(thread void* data, thread D& own)
{
    return reinterpret_cast<thread D*>(data);
}
template <typename D>
orr_stage_result<D> orr_stage_close(thread const D* data)
{
    if constexpr (orr_by_value<D>)
        return orr_pun<orr_payload>(*data);
}
// Calls stage `stage` of the launch's table. The launch block starts with the table's resource ID,
// which is how an argument buffer holds a visible function table.
// The build inlines this, as every function, into the kernel or stage that calls: Metal reserves
// stack for that function's frame and one frame for each level of indirect calls, and none for a
// function between the two.
template <typename D, typename... H>
D orr_table_call(uint stage, D data, ulong record, uint3 index, constant void* root, constant ulong* pool, const device void* samplers, constant void* launch, H... hit)
{
    using table = metal::visible_function_table<orr_stage_fn<D, H...>>;
    constant table& stages = *reinterpret_cast<constant table*>(launch);
    if constexpr (orr_by_value<D>)
        return orr_pun<D>(stages[stage](orr_pun<orr_payload>(data), hit..., record, index, root, pool, samplers, launch));
    else
    {
        stages[stage](reinterpret_cast<thread void*>(&data), hit..., record, index, root, pool, samplers, launch);
        return data;
    }
}
// The ray data of a trace, whose head `orr_shaders::abi::METAL_TRACE` declares.
template <typename P>
struct orr_ray_data
{
    orr_ray_head head;
    P payload;
};
// What the triangle dispatcher hands a record's any-hit: the payload, the minimum distance, and
// room for the any-hit's decision.
struct orr_any_call
{
    orr_payload payload;
    float t_min;
    uint pad;
    uint2 decision;
};
// What an any-hit's and an intersection's functions return.
struct orr_any_result
{
    bool accept [[accept_intersection]];
    bool more [[continue_search]];
};
struct orr_box_result
{
    bool accept [[accept_intersection]];
    bool more [[continue_search]];
    float distance [[distance]];
};
template <typename T>
T orr_from_id(ulong id)
{
    return *reinterpret_cast<thread T*>(&id);
}
)";

// Calls stage `stage` of the launch's table, which returns the data as it leaves it.
D metal_table_call<D>(uint stage, D data, Traced hit, uint64_t record, uint3 index, ConstantBuffer<MetalRoot> root, ConstantBuffer<uint64_t> pool, StructuredBuffer<MetalSampler> samplers, ConstantBuffer<PipelineLaunch> launch)
{
    __requirePrelude(METAL_PRELUDE);
    __intrinsic_asm "orr_table_call($0, $1, $3, $4, $5, $6, $7, $8, $2)";
}

// As `metal_table_call`, for a callable, which has no hit.
D metal_callable<D>(uint stage, D data, uint64_t record, uint3 index, ConstantBuffer<MetalRoot> root, ConstantBuffer<uint64_t> pool, StructuredBuffer<MetalSampler> samplers, ConstantBuffer<PipelineLaunch> launch)
{
    __requirePrelude(METAL_PRELUDE);
    __intrinsic_asm "orr_table_call($0, $1, $2, $3, $4, $5, $6, $7)";
}

// Traces with an intersector over the hit table as intersection function buffer, from its prefix:
// false for a miss; for a hit, `w0` (but its record index) and `w1` of its `Traced`, and the index
// of the function buffer entry Metal chose for it.
bool metal_trace<P>(uint64_t id, uint64_t tlas, uint flags, uint mask, uint ray_type, uint ray_types, float3 origin, float3 direction, float t_min, float t_max, inout P payload, uint64_t hits, uint hit_stride, uint hit_count, uint3 index, ConstantBuffer<MetalRoot> root, ConstantBuffer<uint64_t> pool, StructuredBuffer<MetalSampler> samplers, ConstantBuffer<PipelineLaunch> launch, inout uint4 w0, inout uint4 w1, inout uint function_id)
{
    __requirePrelude(METAL_PRELUDE);
    __requirePrelude(R"(
template <typename P>
struct orr_traced
{
    P payload;
    uint4 w0;
    uint4 w1;
    uint function_id;
    bool found;
};
// Inlined as `orr_table_call` is, with the result read where the traversal left it.
template <typename P>
orr_traced<P> orr_trace_by_value(ulong id, ulong tlas, uint flags, uint mask, uint ray_type, uint ray_types, float3 origin, float3 direction, float t_min, float t_max, P payload, ulong hits, uint hit_stride, uint hit_count, uint3 index, constant void* root, constant ulong* pool, const device void* samplers, constant void* launch)
{
    using namespace metal::raytracing;
    intersector<ORR_INTERSECTION_TAGS> i;
    i.set_base_id(ray_type);
    i.set_geometry_multiplier(ray_types);
    orr_ray_set_flags(i, flags);
    // The function buffer starts at the table's prefix.
    ulong prefix = hits - ulong(ORR_HIT_PREFIX) * hit_stride;
    intersection_function_buffer_arguments ifb;
    ifb.intersection_function_buffer = reinterpret_cast<const device void*>(prefix);
    ifb.intersection_function_buffer_size = size_t(hit_count + ORR_HIT_PREFIX) * hit_stride;
    ifb.intersection_function_stride = hit_stride;
    orr_ray_data<orr_payload> rd;
    *reinterpret_cast<thread P*>(&rd.payload) = payload;
    rd.head.root = root;
    rd.head.pool = pool;
    rd.head.samplers = samplers;
    rd.head.launch = launch;
    rd.head.tlas = tlas;
    rd.head.hits = prefix;
    rd.head.hit_stride = hit_stride;
    rd.head.index_x = index.x;
    rd.head.index_y = index.y;
    rd.head.index_z = index.z;
    rd.head.kind = 0;
    rd.head.attribute_x = 0;
    rd.head.attribute_y = 0;
    rd.head.types = ORR_RAY_TYPES(ray_type, ray_types, flags);
    acceleration_structure<instancing> as = orr_from_id<acceleration_structure<instancing>>(id);
    orr_traced<P> o = {};
    i.intersect(ray(origin, direction, t_min, t_max), as, mask, ifb, rd, [&](intersection_result_ref<ORR_INTERSECTION_TAGS> r, const ray_data orr_ray_data<orr_payload>& left)
    {
        orr_payload words = left.payload;
        o.payload = *reinterpret_cast<thread P*>(&words);
        intersection_type type = r.get_type();
        if (type == intersection_type::none)
            return;
        bool tri = type == intersection_type::triangle;
        uint kind = tri ? (r.is_triangle_front_facing() ? 0xfeu : 0xffu) : left.head.kind;
        o.w0 = uint4(0, as_type<uint>(r.get_distance()), r.get_instance_id(0), (r.get_user_instance_id(0) & 0xffffffu) | (kind << 24));
        ulong data = reinterpret_cast<ulong>(r.get_primitive_data());
        o.w1 = tri ? uint4(uint(data), uint(data >> 32), as_type<uint2>(r.get_triangle_barycentric_coord()))
                   : uint4(r.get_geometry_id(), r.get_primitive_id(), left.head.attribute_x, left.head.attribute_y);
        o.function_id = r.get_function_id();
        o.found = true;
    });
    return o;
}
template <typename P>
inline bool orr_trace(ulong id, ulong tlas, uint flags, uint mask, uint ray_type, uint ray_types, float3 origin, float3 direction, float t_min, float t_max, thread P* payload, ulong hits, uint hit_stride, uint hit_count, uint3 index, constant void* root, constant ulong* pool, const device void* samplers, constant void* launch, thread uint4* w0, thread uint4* w1, thread uint* function_id)
{
    orr_traced<P> o = orr_trace_by_value(id, tlas, flags, mask, ray_type, ray_types, origin, direction, t_min, t_max, *payload, hits, hit_stride, hit_count, index, root, pool, samplers, launch);
    *payload = o.payload;
    *w0 = o.w0;
    *w1 = o.w1;
    *function_id = o.function_id;
    return o.found;
}
)");
    __intrinsic_asm "orr_trace($0, $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16, $17, $18, $19, $20, $21)";
}

/// Brings the prelude into a program that has none of the intrinsics above, as the build's stage
/// program, whose wrappers use it.
public void pipeline_prelude()
{
    __requirePrelude(METAL_PRELUDE);
    __intrinsic_asm "";
}
