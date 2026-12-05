// orr_lighting's tables on the GPU, in consecutive heap slots from specialization constant 104
// (by default `orr_shaders::abi::LIGHTING_TABLE_SLOT`): the eight OpenPBR tables in
// `OpenPBR_LutId` order, then the spectral one (`orr_lighting::BsdfTables` uploads them). Kernels
// load texels and filter them themselves, so no sampler is involved.
module tables;

import orr_shaders.abi;

[vk::constant_id(104)] const uint lighting_table_slot = 1;

// The spectral table's offset from the first slot (`orr_lighting.spectrum`).
[Host] public static const uint SPECTRAL_TABLE = 8;

public float4 table_texel_2d(uint id, int2 p)
{
    TextureIndex t;
    t.index = lighting_table_slot + id;
    return t.get<Texture2D<float4>>().Load(int3(p, 0));
}

public float4 table_texel_3d(uint id, int3 p)
{
    TextureIndex t;
    t.index = lighting_table_slot + id;
    return t.get<Texture3D<float4>>().Load(int4(p, 0));
}
