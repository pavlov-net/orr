/// Hashes and sample sequences.
///
/// Stochastic choices draw from `Sampler`: an Owen-scrambled Sobol sequence indexed by the
/// frame and seeded by a hash of the pixel, padded by hashing the dimension, so every choice
/// takes its own dimension and no pattern is shared across the screen.
module random;

/// PCG hash (Jarzynski and Olano 2020).
public uint pcg(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

/// A 3D hash (Jarzynski and Olano 2020).
public uint3 pcg3d(uint3 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v ^= v >> 16u;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

/// A 4D hash (Jarzynski and Olano 2020).
public uint4 pcg4d(uint4 v)
{
    v = v * 1664525u + 1013904223u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    v ^= v >> 16u;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

/// Thomas Wang's integer hash.
public uint wang_hash(uint seed)
{
    seed = (seed ^ 61) ^ (seed >> 16);
    seed *= 9;
    seed = seed ^ (seed >> 4);
    seed *= 0x27d4eb2d;
    return seed ^ (seed >> 15);
}

/// `seed` and `v` hashed into one word.
public uint hash_combine(uint seed, uint v)
{
    return pcg(seed ^ pcg(v));
}

/// A float in [0, 1) from the top 24 bits.
public float unit_float(uint x)
{
    return float(x >> 8) * (1.0 / 16777216.0);
}

/// A float in [0, 1) hashed from `x`.
public float pcg_float(uint x)
{
    return unit_float(pcg(x));
}

/// Interleaved gradient noise (Jimenez 2014): a value in [0, 1) per pixel position.
public float interleaved_gradient_noise(float2 p)
{
    return frac(52.9829189 * frac(dot(p, float2(0.06711056, 0.00583715))));
}

/// The R2 sequence (Roberts 2018), exact in fixed point for every index.
public float2 r2(uint n)
{
    return float2(unit_float(n * 3242174889u + 2147483648u), unit_float(n * 2447445413u + 2147483648u));
}

/// Sobol point `index` in dimension `dim` (0-3) as 32-bit fixed point, with the direction numbers
/// of Joe and Kuo's new-joe-kuo-6.21201. None is read from memory: a table indexed at run time
/// costs a copy of it per lookup in thread-local memory.
public uint sobol(uint index, uint dim)
{
    if (dim == 0)
        return reversebits(index);
    if (dim == 1)
        return sobol1(index);
    return dim == 2 ? sobol2(index) : sobol3(index);
}

// Dimensions 1 to 3 of Sobol point `index`. With T the step from one direction number to the next,
// a dimension's recurrence says that its primitive polynomial P(T), mod 2, shifts a number down by
// P's degree. So with the index's bits as the coefficients of a polynomial in T, its digits in
// base P are the point's bits, a group per digit, and the first direction numbers map the bits
// within a digit. Dividing by P^16, P^8 and so on down to P finds the digits. Those powers have
// as few terms as P, so a line or two divide every field of `y` at once, leaving the quotient in
// the field's upper part and the remainder in its lower.

// P = T + 1.
uint sobol1(uint index)
{
    uint y = index;
    y ^= y >> 16;
    y ^= (y >> 8) & 0x00ff00ff;
    y ^= (y >> 4) & 0x0f0f0f0f;
    y ^= (y >> 2) & 0x33333333;
    y ^= (y >> 1) & 0x55555555;
    return reversebits(y);
}

// P = T^2 + T + 1. The last line divides by P and maps the digits.
uint sobol2(uint index)
{
    uint y = index;
    y ^= (y >> 8) & 0x00ffff00;
    y ^= (y >> 16) & 0x000000ff;
    y ^= (y >> 4) & 0x0ff00ff0;
    y ^= (y >> 8) & 0x000f000f;
    y ^= (y >> 2) & 0x3c3c3c3c;
    y ^= (y >> 4) & 0x03030303;
    return reversebits(y ^ ((y >> 1) & 0x33333333) ^ ((y >> 3) & 0x11111111));
}

// P = T^3 + T + 1. The last line maps the digits.
uint sobol3(uint index)
{
    uint y = index;
    y ^= (y >> 24) ^ ((y >> 24) << 8);
    y ^= (y >> 8) & 0x0f00f00f;
    y ^= ((y >> 8) ^ (y >> 12)) & 0xff000fff;
    y ^= (y >> 4) & 0xc30c30c3;
    y ^= ((y >> 4) ^ (y >> 6)) & 0x3f03f03f;
    y ^= (y >> 2) & 0x49249249;
    y ^= ((y >> 2) ^ (y >> 3)) & 0xc71c71c7;
    return reversebits(y ^ ((y >> 1) & 0x49249249));
}

/// Owen scrambling of 32-bit fixed point (Burley 2020, with Vegdahl's permutation): every
/// bit flips by a hash of the bits above it, so stratification over power-of-two intervals
/// survives.
public uint nested_uniform_scramble(uint x, uint seed)
{
    x = reversebits(x);
    x ^= x * 0x3d20adeau;
    x += seed;
    x *= (seed >> 16) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return reversebits(x);
}

/// Point `index` of a four-dimensional Owen-scrambled Sobol sequence, its order shuffled by
/// `seed` as well (Burley 2020).
public float4 owen_sobol4(uint index, uint seed)
{
    uint shuffled = nested_uniform_scramble(index, seed);
    return float4(owen_sobol(shuffled, 0, seed), owen_sobol(shuffled, 1, seed),
                  owen_sobol(shuffled, 2, seed), owen_sobol(shuffled, 3, seed));
}

// Dimension `dim` of a shuffled point, scrambled for `seed`, in [0, 1).
float owen_sobol(uint shuffled, uint dim, uint seed)
{
    return unit_float(nested_uniform_scramble(sobol(shuffled, dim), hash_combine(seed, dim)));
}

// The low 16 bits of `v` with a 0 above each.
uint spread_bits(uint v)
{
    v &= 0xffff;
    v = (v | (v << 8)) & 0x00ff00ff;
    v = (v | (v << 4)) & 0x0f0f0f0f;
    v = (v | (v << 2)) & 0x33333333;
    return (v | (v << 1)) & 0x55555555;
}

/// Samples for one pixel and frame. Each `next*` call takes the next dimension; its points
/// over the frames of one pixel are a scrambled Sobol sequence.
public struct Sampler
{
    uint index;     ///< the frame: the sample's index in the pixel's sequence
    uint seed;      ///< the scramble seed of the pixel and stream
    uint dimension; ///< how many dimensions the `next*` calls have taken
    /// 0, or the scramble seed that all pixels share (`share`).
    uint group;
    uint cell;      ///< the pixel's place in the order of `share`

    /// `stream` separates independent sample sets of one pixel and frame.
    __init(uint2 pixel, uint frame, uint stream = 0)
    {
        index = frame;
        seed = pcg3d(uint3(pixel, stream)).x;
        dimension = 0;
        group = 0;
        cell = 0;
    }

    /// Makes the pixels of every aligned square of a power of two on a side share one Sobol sequence in
    /// each frame, so that their mean is that of stratified samples. The points of one pixel over the
    /// frames stay a Sobol sequence of their own: each is the frame's point, XORed with the pixel's.
    [mutating]
    void share(uint2 pixel, uint stream)
    {
        group = pcg(stream) | 1;
        cell = spread_bits(pixel.x) | (spread_bits(pixel.y) << 1);
    }

    /// The next dimension of the sample, in [0, 1).
    [mutating]
    float next()
    {
        return unit_float(next_bits());
    }

    /// One dimension as 32 random bits, for picks that need the full fixed-point range.
    [mutating]
    uint next_bits()
    {
        uint s = next_seed();
        return point_bits(s, 0);
    }

    /// The next two dimensions of the sample, each in [0, 1).
    [mutating]
    float2 next2()
    {
        uint s = next_seed();
        return float2(unit_float(point_bits(s, 0)), unit_float(point_bits(s, 1)));
    }

    /// The next four dimensions of the sample, each in [0, 1).
    [mutating]
    float4 next4()
    {
        uint s = next_seed();
        return float4(unit_float(point_bits(s, 0)), unit_float(point_bits(s, 1)), unit_float(point_bits(s, 2)), unit_float(point_bits(s, 3)));
    }

    // Dimension `dim` of the sample's point of seed `s`.
    private uint point_bits(uint s, uint dim)
    {
        uint v = nested_uniform_scramble(sobol(nested_uniform_scramble(index, s), dim), hash_combine(s, dim));
        if (group != 0)
        {
            uint p = pcg(s);
            v ^= nested_uniform_scramble(sobol(nested_uniform_scramble(cell, p), dim), hash_combine(p, dim));
        }
        return v;
    }

    [mutating]
    private uint next_seed()
    {
        uint s = hash_combine(group != 0 ? group : seed, dimension);
        dimension += 1;
        return s;
    }
}
