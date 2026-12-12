// One cascade's frame: its Fourier amplitudes advanced by the frame's time and transformed
// into the surface's displacement, slopes and the displacement's derivatives over the
// cascade's periodic tile.
//
// `state` holds, per wavenumber, the complex amplitude $a(\mathbf{k}) = h_0(\mathbf{k})
// e^{-i \omega t}$ and $\omega$. The height's spectrum is $H(\mathbf{k}) = a(\mathbf{k}) +
// \overline{a(-\mathbf{k})}$, which is Hermitian, so every field below is real, and two of
// them share one complex transform as $A + iB$. A wave moves the surface sideways
// $\coth(k h)$ times as far as it lifts it; with $\hat{\mathbf{k}} = \coth(k h)\,\mathbf{k}/k$:
//
// - lane 0: $D_x = i \hat{k}_x H$ and the height $H$
// - lane 1: $D_z = i \hat{k}_z H$ and $\partial D_x/\partial z = -k_x \hat{k}_z H$
// - lane 2: the slopes $i k_x H$ and $i k_z H$
// - lane 3: $\partial D_x/\partial x = -k_x \hat{k}_x H$ and $\partial D_z/\partial z = -k_z \hat{k}_z H$
//
// `rows` advances the amplitudes and transforms each row of wavenumbers into `plane`;
// `columns` transforms each column of `plane` and writes the textures' level 0. Texel (i, j)
// is the surface at (i, j) tile / size.
#include "orr_root.h"
import orr_shaders.abi;
import orr_shaders.fft;
import orr_shaders.math;
import orr_ocean.ocean;

static const uint THREADS = 256;

struct Root
{
    // Per wavenumber, row by row in transform order: the amplitude, its angular frequency
    // in rad/s, and coth(k h).
    float4* state;
    // `state` as this frame leaves it.
    float4* next;
    // Per texel, the row transforms' real parts, then their imaginary parts.
    float4* plane;
    // Level 0 of the cascade's textures.
    StorageImageIndex displacement;
    StorageImageIndex gradient;
    StorageImageIndex moments;
    uint log2_size;
    // m
    float tile;
    // Seconds the amplitudes advance by.
    float dt;
    float choppiness;
    uint _pad0;
    uint _pad1;
    uint _pad2;
}
ORR_ROOT(Root);

static groupshared float4 re[OCEAN_MAX_SIZE];
static groupshared float4 im[OCEAN_MAX_SIZE];

// In-place radix-2 transform of the four lanes from bit-reversed order to natural order,
// with $e^{+2\pi i/n}$ and no 1/n.
void transform(uint tid, uint log2n)
{
    uint n = 1u << log2n;
    GroupMemoryBarrierWithGroupSync();
    for (uint s = 0; s < log2n; s++)
    {
        uint half = 1u << s;
        for (uint b = tid; b < n / 2; b += THREADS)
        {
            uint j = b & (half - 1);
            uint i0 = ((b >> s) << (s + 1)) + j;
            uint i1 = i0 + half;
            float2 w = twiddle(j, 2 * half, 1.0);
            float4 ar = re[i0];
            float4 ai = im[i0];
            float4 tr = w.x * re[i1] - w.y * im[i1];
            float4 ti = w.x * im[i1] + w.y * re[i1];
            re[i0] = ar + tr;
            im[i0] = ai + ti;
            re[i1] = ar - tr;
            im[i1] = ai - ti;
        }
        GroupMemoryBarrierWithGroupSync();
    }
}

// The signed wavenumber index of transform index `i` of `n`.
float wave_index(uint i, uint n)
{
    return i < n / 2 ? float(i) : float(i) - float(n);
}

// One group per row of wavenumbers.
[shader("compute")]
[numthreads(THREADS, 1, 1)]
void rows(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
    uint tid = thread.x;
    uint n = 1u << root.log2_size;
    uint j = group.x;
    uint mj = (n - j) & (n - 1);
    float dk = TWO_PI / root.tile;
    for (uint i = tid; i < n; i += THREADS)
    {
        uint mi = (n - i) & (n - 1);
        float4 s = root.state[j * n + i];
        float4 m = root.state[mj * n + mi];
        float phase = s.z * root.dt;
        float2 turn = float2(cos(phase), -sin(phase));
        float2 a = cmul(s.xy, turn);
        root.next[j * n + i] = float4(a, s.zw);
        float2 h = a + conj(cmul(m.xy, turn));
        float2 ih = float2(-h.y, h.x);
        float2 k = float2(wave_index(i, n), wave_index(j, n)) * dk;
        float len = length(k);
        float2 unit = len > 0.0 ? k * (s.w / len) : float2(0.0);
        // Each lane is A + iB of the two fields' spectra A and B.
        float2 l0 = unit.x * ih + float2(-h.y, h.x);
        float2 l1 = unit.y * ih - k.x * unit.y * ih;
        float2 l2 = k.x * ih + k.y * float2(-ih.y, ih.x);
        float2 l3 = -k.x * unit.x * h - k.y * unit.y * ih;
        uint r = bit_reverse(i, root.log2_size);
        re[r] = float4(l0.x, l1.x, l2.x, l3.x);
        im[r] = float4(l0.y, l1.y, l2.y, l3.y);
    }
    transform(tid, root.log2_size);
    for (uint i = tid; i < n; i += THREADS)
    {
        root.plane[2 * (j * n + i)] = re[i];
        root.plane[2 * (j * n + i) + 1] = im[i];
    }
}

// One group per column of texels.
[shader("compute")]
[numthreads(THREADS, 1, 1)]
void columns(uint3 group: SV_GroupID, uint3 thread: SV_GroupThreadID)
{
    uint tid = thread.x;
    uint n = 1u << root.log2_size;
    uint i = group.x;
    for (uint j = tid; j < n; j += THREADS)
    {
        uint r = bit_reverse(j, root.log2_size);
        re[r] = root.plane[2 * (j * n + i)];
        im[r] = root.plane[2 * (j * n + i) + 1];
    }
    transform(tid, root.log2_size);
    RWTexture2D<float4> displacement = root.displacement.get<RWTexture2D<float4>>();
    RWTexture2D<float4> gradient = root.gradient.get<RWTexture2D<float4>>();
    RWTexture2D<float2> moments = root.moments.get<RWTexture2D<float2>>();
    float c = root.choppiness;
    for (uint j = tid; j < n; j += THREADS)
    {
        float4 a = re[j];
        float4 b = im[j];
        displacement[uint2(i, j)] = float4(a.x, b.x, a.y, b.y);
        gradient[uint2(i, j)] = float4(a.z, b.z, a.w, b.w);
        float m = ocean_fold(float3(a.w, b.w, b.y) * c);
        moments[uint2(i, j)] = float2(m, m * m);
    }
}
