/// The types kernels share with Rust: heap slots and the TLAS address. Every heap and
/// acceleration-structure access goes through this module.
///
/// Mesh-shader kernels: task (`amplification`), mesh and pixel entries live in one file and
/// pass a groupshared payload to `DispatchMesh`. On Metal every thread that calls it stores the
/// whole payload, without the barrier it implies elsewhere, so there one thread calls it, after a
/// barrier. Mesh outputs are written as whole structs,
/// never field by field. Pixel entries read per-primitive data through `SV_PrimitiveID`
/// lookups (the mesh entry writes it as a per-primitive output) or flat per-vertex
/// attributes, not per-primitive inputs. Workgroup sizes are literals.
module abi;

import orr_shaders.debug;
import orr_shaders.features;

/// Marks a module-scope integer or `float` `static const` whose value the build hands the Rust of
/// every crate whose kernels load its module as a `const` of its name, in the generated module of its
/// Slang module (`shaders::path::state` for the crate's own `path/state.slang`, `shaders::orr_scene::hit`
/// for `orr_scene.hit`): a table or layout that host code shares with shaders takes its numbers
/// from the shader alone.
[__AttributeUsage(_AttributeTargets.Var)]
public struct HostAttribute
{
};

/// The slot index of no image, in `TextureIndex` and the storage image types. The heap never
/// hands out slot 0, so a zeroed record names no image.
public static const uint IMAGE_NONE = 0;

/// A sampled image view in the resource heap. Sampled and storage views share one slot
/// space.
public struct TextureIndex
{
    uint index;  ///< the view's slot in the resource heap; IMAGE_NONE for none

    /// The view as `T`: `Texture2D<float4>`, `Texture2DArray<float>`, `TextureCube<float4>`, ...
    [ForceInline]
    T get<T : IOpaqueDescriptor>()
    {
        return heap_view<T>(index);
    }

    /// `get` for an index that can differ between the invocations that read it.
    [ForceInline]
    T get_nonuniform<T : IOpaqueDescriptor>()
    {
        return heap_view<T>(index, true);
    }
}

/// A 2D storage image of `T` texels, for a record whose kernels only write it: the slot of its view
/// in the resource heap, in the slot space of `TextureIndex`, as Rust's `StorageImageIndex`. A kernel
/// reads an image it doesn't write through the image's `TextureIndex`, and one it also writes
/// through `RWImage2D`. A record holding both slots of an image `x` names them `x` and `x_store`.
public struct WImage2D<T : ITexelElement>
{
    uint index;  ///< the view's slot in the resource heap; IMAGE_NONE for none

    /// Writes `value` to `texel`.
    [ForceInline]
    void store(uint2 texel, T value)
    {
        heap_view<WTexture2D<T>>(index).Store(texel, value);
    }
}

/// `WImage2D` of a 2D array image.
public struct WImage2DArray<T : ITexelElement>
{
    uint index;  ///< the view's slot in the resource heap; IMAGE_NONE for none

    /// Writes `value` to texel `texel.xy` of layer `texel.z`.
    [ForceInline]
    void store(uint3 texel, T value)
    {
        heap_view<WTexture2DArray<T>>(index).Store(texel, value);
    }
}

/// `WImage2D` of a 3D image.
public struct WImage3D<T : ITexelElement>
{
    uint index;  ///< the view's slot in the resource heap; IMAGE_NONE for none

    /// Writes `value` to `texel`.
    [ForceInline]
    void store(uint3 texel, T value)
    {
        heap_view<WTexture3D<T>>(index).Store(texel, value);
    }
}

/// `WImage2D` for a record with a kernel that changes the image in place.
public struct RWImage2D<T : ITexelElement>
{
    uint index;  ///< the view's slot in the resource heap; IMAGE_NONE for none

    /// The read-write view, for a kernel that changes the image in place: Metal lets a kernel both
    /// read and write a mip only through one view, so it does both through this and neither
    /// through `store` or the image's `TextureIndex`. Slang fences every write through it on Metal,
    /// which is slow, so a kernel that only writes uses `store`.
    [ForceInline]
    RWTexture2D<T> get()
    {
        return heap_view<RWTexture2D<T>>(index);
    }

    /// Writes `value` to `texel`, in a kernel that reads none of the image.
    [ForceInline]
    void store(uint2 texel, T value)
    {
        heap_view<WTexture2D<T>>(index).Store(texel, value);
    }
}

/// A sampler in the sampler heap.
public struct SamplerIndex
{
    uint index;  ///< the sampler's slot in the sampler heap

    /// The sampler. The index must be the same in every invocation that reads it; see
    /// `get_nonuniform`.
    [ForceInline]
    SamplerState get()
    {
        return heap_sampler(index);
    }

    /// `get` for an index that can differ between the invocations that read it.
    [ForceInline]
    SamplerState get_nonuniform()
    {
        return heap_sampler(index, true);
    }
}

/// A triangle's place in its cluster, as `Tlas.cluster_triangle` finds it.
public struct ClusterTriangle
{
    int cluster_id;      ///< -1 outside clusters
    uint triangle;       ///< the triangle in its cluster, or in its geometry outside clusters
    bool opaque;         ///< a cluster's opaque triangle, whose geometry may hold others that are not
    uint instance_flags; ///< the instance's flags, as `ClassicInstance` has them

    /// Whether the triangle is opaque to a ray of flags `ray_flags` that a structure's traversal
    /// hands it to as a candidate, which it does with none that the ray or the instance forces
    /// opaque.
    bool opaque_to(uint ray_flags)
    {
        return opaque && (ray_flags & RAY_FLAG_FORCE_NON_OPAQUE) == 0 && (instance_flags & INSTANCE_NON_OPAQUE) == 0;
    }
}

// The bit of `ClusterTriangle.instance_flags` that makes every triangle non-opaque.
static const uint INSTANCE_NON_OPAQUE = 8;

/// Where the instance's flags start in an instance table's entry, above the address of its
/// cluster BLAS's words, which is 0 for another BLAS.
[Host] public static const uint CLUSTER_TABLE_FLAGS_SHIFT = 56;
/// Bytes of a Metal instance descriptor.
public static const uint METAL_INSTANCE_STRIDE = 72;
/// The bit of an opaque triangle in the second word of a cluster BLAS's triangle, above its index
/// in its cluster.
[Host] public static const uint CLUSTER_TRIANGLE_OPAQUE = 1u << 31;

/// A TLAS or PTLAS device address. Traced only through `orr_shaders.trace`.
public struct Tlas
{
    uint64_t address;  ///< the structure's device address; 0 for none

    /// Address 0 is not a valid acceleration structure; with `ASSERTS` it aborts.
    [ForceInline]
    RaytracingAccelerationStructure get()
    {
        __target_switch
        {
        case metal:
            return metal_resource<RaytracingAccelerationStructure>(metal_id());
        default:
            if (ASSERTS && address == 0)
                abort("Tlas.get() on address 0");
            if (CLUSTER_STRUCTURES)
                return RaytracingAccelerationStructure(address);
            return RaytracingAccelerationStructure(*(uint64_t*)(address + 8));
        }
    }

    /// Without `CLUSTER_STRUCTURES`, what a hit's or candidate's cluster structure would say of the
    /// triangle a query names by its place in the structure standing in for it. The address is then
    /// a header: at byte 8 the structure's own address, at byte 40 its instances', as the device
    /// builds from them, and at byte 48 its instance table's, with a `CLUSTER_TABLE_*` word per
    /// instance. A cluster BLAS's words start with where each geometry's
    /// triangles do, two words a triangle.
    [ForceInline]
    ClusterTriangle cluster_triangle(uint instance, uint geometry, uint primitive)
    {
        uint64_t entry = (*(uint64_t**)(address + 48))[instance];
        ClusterTriangle t = { -1, primitive, false, uint(entry >> CLUSTER_TABLE_FLAGS_SHIFT) };
        uint* words = (uint*)(entry & ((1ull << CLUSTER_TABLE_FLAGS_SHIFT) - 1));
        if (words == nullptr)
            return t;
        uint* triangle = words + words[geometry] + 2 * primitive;
        t.cluster_id = int(triangle[0]);
        t.triangle = triangle[1] & ~CLUSTER_TRIANGLE_OPAQUE;
        t.opaque = (triangle[1] & CLUSTER_TRIANGLE_OPAQUE) != 0;
        return t;
    }

    /// The PTLAS instance that instance `built` of the structure standing in for a PTLAS on Metal is,
    /// which is built from its instances with a BLAS alone, and whose header holds the address of
    /// their numbers at byte 48: 0 where it has them all, as for a TLAS.
    [ForceInline]
    uint metal_instance(uint built)
    {
        uint* numbers = *(uint**)(address + 48);
        return numbers != nullptr ? numbers[built] : built;
    }

    /// The Metal resource ID of the structure. A classic BLAS's address is its resource ID tagged
    /// in bit 63; a TLAS's, a cluster BLAS's or a PTLAS's is memory whose header holds the ID at
    /// byte 8, and a TLAS's header the address of its Metal instance descriptors at byte 40.
    [ForceInline]
    uint64_t metal_id()
    {
        return (address >> 63) != 0 ? (address & 0x7fffffffffffffffull) : *(uint64_t*)(address + 8);
    }
}

/// Metal: the root is at argument-table buffer 0, the texture view pool's base resource ID
/// at 1 and the sampler resource IDs at 2; a ray tracing pipeline's launch kernel has its launch
/// block at 3, which the root follows and which `orr_shaders.pipeline` hands its stages, as
/// they reach none of these. SPIR-V never uses these.
[[vk::binding(1, 0)]] public ConstantBuffer<uint64_t> metal_texture_pool;
/// A sampler's resource ID, as `metal_samplers` holds it.
public struct MetalSampler
{
    uint64_t id;  ///< the sampler's Metal resource ID
}
/// The sampler resource IDs, at argument-table buffer 2.
[[vk::binding(2, 0)]] public StructuredBuffer<MetalSampler> metal_samplers;

/// What a launch of a ray tracing pipeline's compute form reads (`orr_shaders.pipeline`): the
/// function table of its closest-hit, miss and callable stages by resource ID, its records'
/// addresses, strides and counts, its extent, inline or at an address, and what argument-table
/// buffers 1 and 2 hold, for its stages. The launch kernel's root follows it. What intersection
/// functions read comes first.
public struct PipelineLaunch
{
    uint64_t table;    ///< the function table of the closest-hit, miss and callable stages
    uint64_t hits;     ///< the first hit group record's address
    uint64_t pool;     ///< the texture view pool's base resource ID, as buffer 1 holds it
    uint64_t samplers; ///< the address of the sampler resource IDs buffer 2 holds
    uint hit_stride;   ///< bytes from one hit group record to the next
    uint hit_count;    ///< hit group records
    uint64_t raygen;   ///< the raygen record's address
    uint64_t misses;   ///< the first miss record's address
    uint64_t callables; ///< the first callable record's address
    /// The extent's address, as `trace_rays_indirect` reads it; 0 for `extent`.
    uint64_t extent_address;
    /// A word whose bits `ASSERTS` builds set where a check fails; 0 for none.
    uint64_t checks;
    uint64_t linked;      ///< the address of the table's bits: one a stage, set where it holds it
    uint miss_stride;     ///< bytes from one miss record to the next
    uint miss_count;      ///< miss records
    uint callable_stride; ///< bytes from one callable record to the next
    uint callable_count;  ///< callable records
    uint reserved0; ///< zero
    uint reserved1; ///< zero
    uint4 extent;   ///< the launch's width, height and depth in xyz, when `extent_address` is 0
}
/// A launch kernel's launch block, at argument-table buffer 3.
[[vk::binding(3, 0)]] public ConstantBuffer<PipelineLaunch> metal_launch : register(b3);

// The view of type `T` in resource heap slot `index`; `varying` when invocations can read
// different slots. An undecorated heap access is non-uniform, and Slang emits no decoration
// for `nonuniform` on a heap handle, so the mark changes no SPIR-V: it names the accesses
// that must stay non-uniform should the compiler decorate the others Uniform.
[ForceInline]
T heap_view<T : IOpaqueDescriptor>(uint index, bool varying = false)
{
    __target_switch
    {
    case metal:
        return metal_resource<T>(metal_texture_pool + uint64_t(index));
    default:
        DescriptorHandle<T> handle = DescriptorHandle<T>(uint2(index, 0));
        if (varying)
            return getDescriptorFromHandle(nonuniform(handle));
        return getDescriptorFromHandle(handle);
    }
}

// The sampler in sampler heap slot `index`, marked as `heap_view` marks views.
[ForceInline]
SamplerState heap_sampler(uint index, bool varying = false)
{
    __target_switch
    {
    case metal:
        return metal_sampler(metal_samplers, index);
    default:
        DescriptorHandle<SamplerState> handle = DescriptorHandle<SamplerState>(uint2(index, 0));
        if (varying)
            return getDescriptorFromHandle(nonuniform(handle));
        return getDescriptorFromHandle(handle);
    }
}

// A resource of type `T` from its Metal resource ID.
T metal_resource<T>(uint64_t id)
{
    __requirePrelude(R"(template<typename T> T orr_resource_from_id(ulong id) { return *reinterpret_cast<thread T*>(&id); })");
    __intrinsic_asm "orr_resource_from_id<$TR>($0)";
}

// Entry `index` of the sampler table, read in place as a sampler: one made from its resource
// ID in thread memory ignores its mip filter.
SamplerState metal_sampler(StructuredBuffer<MetalSampler> table, uint index)
{
    __intrinsic_asm "(((device sampler*)($0))[$1])";
}

/// Record `index` of the records `stride` bytes apart at `list`, as 32-bit words.
public uint* record(uint64_t list, uint index, uint stride)
{
    return (uint*)(list + uint64_t(index) * stride);
}

/// Writes `v` to words `word` and `word + 1` of a record.
public void put64(uint* p, uint word, uint64_t v)
{
    p[word] = uint(v);
    p[word + 1] = uint(v >> 32);
}
