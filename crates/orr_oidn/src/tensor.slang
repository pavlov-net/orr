// How the network's values lie in memory.
//
// Activations are 8-bit codes with zero at 0, in blocks of 32 channels: a block holds its 32 bytes of
// every pixel, row by row. Features are 16 one-byte floats (`feature_code`) to a pixel. Images are
// four half floats to a pixel.
module tensor;

import orr_shaders.packing;

// Where the 16 channels from `16 * part` on of pixel `p` are, in uint4.
public uint activation_index(uint2 extent, uint2 p, uint part)
{
    return ((((part >> 1) * extent.y + p.y) * extent.x + p.x) << 1) | (part & 1);
}

public uint pack_bytes(uint4 b)
{
    return b.x | (b.y << 8) | (b.z << 16) | (b.w << 24);
}

// The one-byte float nearest `v`, given in units of its smallest step, 1/32: a sign bit, 3 bits of
// exponent and 4 of significand, without infinities or NaN.
public uint feature_code(float v)
{
    float magnitude = min(abs(v), 1984.0);
    // How many bits the significand drops: one per binade from 32 on.
    uint shift = max(asuint(magnitude) >> 23, 131u) - 131u;
    // A significand that rounds up to the next binade carries into the exponent.
    uint code = (shift << 4) + uint(rint(ldexp(magnitude, -int(shift))));
    return code | ((asuint(v) >> 24) & 0x80);
}

// The values of four `feature_code`s.
public float4 feature_values(uint codes)
{
    uint4 c = (uint4(codes) >> uint4(0, 8, 16, 24)) & 0xFF;
    uint4 e = (c >> 4) & 7;
    uint4 m = c & 15;
    uint4 magnitude = select(e != 0, (m + 16) << (max(e, 1) - 1), m);
    return select((c & 128) != 0, -1.0 / 32.0, 1.0 / 32.0) * float4(magnitude);
}

// Four half floats, each the nearest to its value.
public uint2 pack_texel(float4 v)
{
    v = quantize_half(v, 0.5);
    return uint2(as_halves(v.xy), as_halves(v.zw));
}

public float4 unpack_texel(uint2 t)
{
    return float4(halves(t.x), halves(t.y));
}

// `sum` plus the products of the four signed bytes of `a` with those of `b`.
// `dot4add_i8packed` asks for shader model 6.4, which the build's SPIR-V profile isn't.
[ForceInline]
public int add_dot(int sum, uint a, uint b)
{
    __target_switch
    {
    case spirv:
        return spirv_asm {
            OpCapability DotProduct;
            OpCapability DotProductInput4x8BitPacked;
            %products = OpSDot $$int $a $b PackedVectorFormat4x8Bit;
            result: $$int = OpIAdd $sum %products;
        };
    default:
        int4 x = int4(a << uint4(24, 16, 8, 0)) >> 24;
        int4 y = int4(b << uint4(24, 16, 8, 0)) >> 24;
        return sum + dot(x, y);
    }
}
