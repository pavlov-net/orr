/// Complex arithmetic and the index math of radix-2 fast Fourier transforms.
module fft;

import orr_shaders.math;

/// The product of complex `a` and `b`, real part in x.
public float2 cmul(float2 a, float2 b)
{
    return float2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

/// The conjugate of complex `a`.
public float2 conj(float2 a)
{
    return float2(a.x, -a.y);
}

/// $e^{\mathit{sign}\,2\pi i k/n}$.
public float2 twiddle(uint k, uint n, float sign)
{
    float a = sign * TWO_PI * (float(k) / float(n));
    return float2(cos(a), sin(a));
}

/// The low `log2n` bits of `i` in reverse order.
public uint bit_reverse(uint i, uint log2n)
{
    return reversebits(i) >> (32 - log2n);
}
