// Heap slots and the TLAS address, as named structs so reflection keeps their kind.
public struct TextureIndex
{
    uint index;
    [ForceInline] T get<T : IOpaqueDescriptor>() { return getDescriptorFromHandle(DescriptorHandle<T>(uint2(index, 0))); }
}

public struct StorageImageIndex
{
    uint index;
    [ForceInline] T get<T : IOpaqueDescriptor>() { return getDescriptorFromHandle(DescriptorHandle<T>(uint2(index, 0))); }
}

public struct SamplerIndex
{
    uint index;
    [ForceInline] SamplerState get() { return getDescriptorFromHandle(DescriptorHandle<SamplerState>(uint2(index, 0))); }
}

public struct Tlas
{
    uint64_t address;
    [ForceInline] RaytracingAccelerationStructure get() { return RaytracingAccelerationStructure(address); }
}
